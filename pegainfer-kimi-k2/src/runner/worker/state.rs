use super::forward::*;
use super::prefill_buffers::KimiPrefillMoeBuffers;
use super::prefill_buffers::KimiPrefillPassBuffers;
use super::runtime::*;
use super::*;
use crate::config::KIMI_K2_VOCAB;

impl KimiRankThreadState {
    /// Collective: every rank's worker thread must execute this concurrently
    /// (the DeepEP context create blocks until all ranks join the NCCL
    /// communicator and register the symmetric window).
    pub(super) fn enable_deepep(&mut self, unique_id: &[u8; 128], num_ranks: usize) -> Result<()> {
        ensure!(
            self.deepep.is_none(),
            "Kimi rank {} DeepEP already enabled",
            self.sliced_load_plan.rank
        );
        ensure!(
            self.tp_comm.is_none(),
            "Kimi rank {} DeepEP is the TP1/DP8 EP path; TP8 uses the NCCL MoE backend",
            self.sliced_load_plan.rank
        );
        self.ctx.set_current()?;
        let rank = self.sliced_load_plan.rank;
        self.deepep = Some(crate::runner::moe_deepep::KimiMoeDeepEpState::new(
            &self.ctx.as_device_context(),
            unique_id,
            num_ranks,
            rank,
        )?);
        // The DeepEP decode path is host-quiet (no allocs, no D2H, no seq_len
        // mutations; persistent worst-case buffers), so it is graph-capturable
        // (#227): the decode step threads the EP state into the capture
        // closure and replays only at full arena occupancy.
        Ok(())
    }

    pub(super) fn init_tp_comm(&mut self, id: Id, world_size: usize) -> Result<()> {
        ensure!(
            self.tp_comm.is_none(),
            "Kimi rank {} TP comm already attached",
            self.sliced_load_plan.rank
        );
        self.ctx.set_current()?;
        let rank = self.sliced_load_plan.rank;
        let device_ctx = self.ctx.as_device_context();
        let comm = Comm::from_rank(Arc::clone(&device_ctx.stream), rank, world_size, id)
            .map_err(|err| anyhow::anyhow!("Kimi rank {rank} NCCL init failed: {err:?}"))?;
        if self.enable_cuda_graph {
            // Warm every TP8 decode bucket's all_reduce and reduce_scatter before
            // the bring-up free-VRAM probe and before any CUDA Graph capture:
            // NCCL >= 2.22 allocates ring buffers and connects P2P channels lazily
            // per collective/size-selected algorithm.
            warmup_tp_nccl_collectives(&device_ctx, &comm, world_size)
                .with_context(|| format!("Kimi rank {rank} TP NCCL graph warmup"))?;
        } else {
            // NCCL allocates its lazy ring/channel buffers on the first collective,
            // not at communicator creation. Warm one element before the bring-up
            // probes free VRAM, or the probe reports memory the first forward step
            // would then claim.
            let mut probe = device_ctx
                .stream
                .alloc_zeros::<half::bf16>(1)
                .with_context(|| format!("Kimi rank {rank} allocate NCCL warm-up probe"))?;
            comm.all_reduce_in_place(&mut probe, &ReduceOp::Sum)
                .map_err(|err| {
                    anyhow::anyhow!("Kimi rank {rank} NCCL warm-up all-reduce failed: {err:?}")
                })?;
            device_ctx
                .sync()
                .with_context(|| format!("Kimi rank {rank} sync after NCCL warm-up"))?;
        }
        self.tp_comm = Some(OwnedRankComm(comm));
        Ok(())
    }

    pub(super) fn probe_free_vram(&mut self) -> Result<usize> {
        self.ctx.free_vram_bytes()
    }

    pub(super) fn allocate_kv_pool(&mut self, kv_pool_pages: usize) -> Result<usize> {
        self.ctx.set_current()?;
        let device_ctx = self.ctx.as_device_context();
        let local_dims = self.local_dims;
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank weights must be loaded before KV pool allocation")
        })?;
        ensure!(
            loaded.kv_state.is_none(),
            "Kimi rank KV pool already allocated"
        );
        let rank = loaded.rank;
        let kv_pool_started = Instant::now();
        let kv_pool = KimiWorkerKvPool::new(&device_ctx, KIMI_K2_LAYERS, kv_pool_pages)
            .with_context(|| {
                format!("failed to allocate Kimi rank {rank} KV pool ({kv_pool_pages} pages)")
            })?;
        debug!(
            "rank {rank} KV pool ({kv_pool_pages} pages, {} tokens) alloc cost {:.2}s",
            kv_pool_pages * KIMI_KV_PAGE_SIZE,
            kv_pool_started.elapsed().as_secs_f64()
        );
        let decode_arenas = KimiWorkerDecodeArenas::new(
            loaded.one_token_cache.vocab_rows,
            &local_dims,
            kv_pool_pages,
        );
        loaded.kv_state = Some(KimiWorkerKvState {
            kv_pool,
            decode_arenas,
        });
        self.ctx.free_vram_bytes()
    }

    pub(super) fn load_sliced_weights(
        &mut self,
        model_path: &Path,
    ) -> Result<KimiRankWeightLoadReport> {
        let started = Instant::now();
        let rank = self.sliced_load_plan.rank;
        debug!("rank {rank} start rank weight init");
        let load_output = load_rank_sliced_weights_to_gpu(
            &self.ctx,
            model_path,
            &self.sliced_load_plan,
            &self.weight_names,
        )
        .with_context(|| {
            format!(
                "failed to load Kimi rank {} sliced weights to GPU",
                self.sliced_load_plan.rank
            )
        })?;
        let weights = load_output.weights;
        let expert_kernel_weights = load_output.expert_kernel_weights;
        let tensor_count = load_output.loaded_tensor_count;
        let total_bytes = load_output.loaded_total_bytes;
        debug!("rank {rank} start one-token forward cache build");
        let cache_started = Instant::now();
        let loaded_rank = weights.rank;
        let one_token_cache =
            KimiOneTokenForwardCache::from_gpu_weights(&self.ctx, weights, &self.weight_names)
                .with_context(|| {
                    format!(
                        "failed to build Kimi rank {} one-token forward cache",
                        self.sliced_load_plan.rank
                    )
                })?;
        debug!(
            "rank {rank} one-token forward cache build cost {:.2}s",
            cache_started.elapsed().as_secs_f64()
        );
        // Complete any pending copies and trim stream-ordered frees back to
        // the driver before collective setup (`ncclMemAlloc`) and the
        // free-VRAM probe.
        let (free_after_weights, pool_reserved, pool_used) =
            self.ctx.trim_and_query_vram().with_context(|| {
                format!("failed to trim Kimi rank {rank} mem pool after forward cache build")
            })?;
        debug!(
            "rank {rank} post-weight VRAM: free={}, mempool_reserved={}, mempool_used={}",
            ByteSize(free_after_weights as u64),
            ByteSize(pool_reserved as u64),
            ByteSize(pool_used as u64),
        );
        let device_ctx = self.ctx.as_device_context();
        // One shared YaRN table for every absolute position a request can
        // reach, uploaded once instead of rebuilt per prefill step.
        let (cos_host, sin_host) = build_yarn_rope_cache(KIMI_MAX_REQUEST_TOKENS);
        let rope_cos = device_ctx.stream.clone_htod(&cos_host)?;
        let rope_sin = device_ctx.stream.clone_htod(&sin_host)?;
        let report = KimiRankWeightLoadReport::from_loaded_weights(
            tensor_count,
            total_bytes,
            &expert_kernel_weights,
        );
        let loaded = KimiRankLoadedWeights {
            rank: loaded_rank,
            rope_cos,
            rope_sin,
            expert_kernels: expert_kernel_weights,
            one_token_cache,
            kv_state: None,
        };
        ensure!(
            loaded.rank == report.rank,
            "Kimi loaded rank {} does not match report rank {}",
            loaded.rank,
            report.rank
        );
        ensure!(
            loaded.expert_kernels.layers.len() == report.expert_kernel_layers,
            "Kimi expert kernel layer count {} does not match report count {}",
            loaded.expert_kernels.layers.len(),
            report.expert_kernel_layers
        );
        self.loaded = Some(loaded);
        debug!(
            "rank {rank} rank weight init cost {:.2}s: tensors={}, bytes={}, expert_layers={}",
            started.elapsed().as_secs_f64(),
            tensor_count,
            ByteSize(total_bytes as u64),
            report.expert_kernel_layers
        );
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prompt_next_token(
        &mut self,
        slot: usize,
        decode_batch_size: usize,
        input_ids: &[u32],
        cached_tokens: usize,
        ep_recv_tokens: usize,
        kv_pages: &KimiKvStepPages,
        row: Option<KimiRowOptions>,
        seed: u64,
    ) -> Result<KimiOneTokenForwardReport> {
        self.forward_prompt_next_token_inner(
            slot,
            decode_batch_size,
            input_ids,
            cached_tokens,
            ep_recv_tokens,
            kv_pages,
            row,
            seed,
        )
    }

    pub(super) fn ensure_decode_arena(&mut self, decode_batch_size: usize) -> Result<()> {
        self.ctx.set_current()?;
        let device_ctx = self.ctx.as_device_context();
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank weights must be loaded before decode arena allocation")
        })?;
        let kv_state = loaded.kv_state.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank KV pool must be allocated before decode arena allocation")
        })?;
        kv_state
            .decode_arenas
            .get_mut(&device_ctx, decode_batch_size)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_decode_batch_next_tokens(
        &mut self,
        token_ids: &[u32],
        append_positions: &[usize],
        decode_batch_size: usize,
        kv_pages: &KimiKvStepPages,
        rows: &[KimiRowOptions],
        seed: u64,
    ) -> Result<Vec<KimiOneTokenForwardReport>> {
        ensure!(!token_ids.is_empty(), "Kimi batch decode requires tokens");
        ensure!(
            token_ids.len() == append_positions.len(),
            "Kimi batch decode input length mismatch: tokens={}, positions={}",
            token_ids.len(),
            append_positions.len()
        );
        ensure!(
            rows.len() == token_ids.len(),
            "Kimi batch decode row options length mismatch: tokens={}, rows={}",
            token_ids.len(),
            rows.len()
        );
        self.ctx.set_current()?;
        let loaded = self.loaded.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank weights must be loaded before batch decode")
        })?;
        let tp_comm_ref = self.tp_comm.as_ref().map(super::OwnedRankComm::get);
        let device_ctx = self.ctx.as_device_context();
        let decode_aux_ctx = DeviceContext {
            ctx: Arc::clone(&self.decode_aux_ctx.ctx),
            stream: Arc::clone(&self.decode_aux_ctx.stream),
            device_ordinal: self.decode_aux_ctx.device_ordinal,
        };
        let KimiRankLoadedWeights {
            rank,
            rope_cos,
            rope_sin,
            expert_kernels,
            one_token_cache: cache,
            kv_state,
        } = loaded;
        let rank = *rank;
        let kv_state = kv_state.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank KV pool must be allocated before batch decode")
        })?;
        let KimiWorkerKvState {
            kv_pool,
            decode_arenas,
        } = kv_state;
        let active_len = token_ids.len();
        ensure!(
            (1..=KIMI_DECODE_MAX_BATCH).contains(&decode_batch_size),
            "Kimi decode batch size {decode_batch_size} must be in 1..={KIMI_DECODE_MAX_BATCH}"
        );
        ensure!(
            active_len <= decode_batch_size,
            "Kimi active decode rows {active_len} exceed decode batch size {decode_batch_size}"
        );
        let decode_arena = decode_arenas.get_mut(&device_ctx, decode_batch_size)?;
        decode_arena
            .configure_batch_decode(&device_ctx, append_positions, kv_pages)
            .with_context(|| format!("Kimi rank {rank} configure batch decode KV page table"))?;
        decode_arena
            .upload_batch_tokens(&device_ctx, token_ids)
            .with_context(|| format!("Kimi rank {rank} upload batch decode tokens"))?;

        let local_heads = self.local_dims.local_heads;
        let deepep = self.deepep.as_mut();
        let forward_result = match select_decode_execution_mode(
            self.enable_cuda_graph,
            deepep.is_some(),
            active_len,
            decode_arena.batch_size,
        ) {
            DecodeExecutionMode::GraphUnsynchronized => {
                // Full arena occupancy on DeepEP: no cross-rank host barrier —
                // DP ranks reach full occupancy on different steps, and peer
                // device-side spins resolve once our first graph launch runs.
                let mut graph = std::mem::take(&mut decode_arena.graph);
                let result = graph.run_or_capture(&device_ctx, || {
                    forward_decode_batch_next_token_kernels(
                        &device_ctx,
                        &decode_aux_ctx,
                        tp_comm_ref,
                        cache,
                        expert_kernels,
                        kv_pool,
                        decode_arena,
                        active_len,
                        local_heads,
                        rope_cos,
                        rope_sin,
                        deepep,
                    )
                });
                decode_arena.graph = graph;
                result
            }
            DecodeExecutionMode::GraphSynchronized => {
                let mut graph = std::mem::take(&mut decode_arena.graph);
                let graph_barrier = Arc::clone(&self.collective_barrier);
                let result = graph.run_or_capture_synchronized(
                    &device_ctx,
                    |_| {
                        graph_barrier.wait();
                    },
                    || {
                        forward_decode_batch_next_token_kernels(
                            &device_ctx,
                            &decode_aux_ctx,
                            tp_comm_ref,
                            cache,
                            expert_kernels,
                            kv_pool,
                            decode_arena,
                            active_len,
                            local_heads,
                            rope_cos,
                            rope_sin,
                            None,
                        )
                    },
                );
                decode_arena.graph = graph;
                result
            }
            DecodeExecutionMode::Eager => forward_decode_batch_next_token_kernels(
                &device_ctx,
                &decode_aux_ctx,
                tp_comm_ref,
                cache,
                expert_kernels,
                kv_pool,
                decode_arena,
                active_len,
                local_heads,
                rope_cos,
                rope_sin,
                deepep,
            ),
        };
        forward_result?;

        // Non-greedy rows: one batched FlashInfer sampling pass over the
        // logits arena (its own sync, in addition to the argmax read below).
        // All-greedy batches skip this entirely — the greedy path is unchanged.
        let sampling_rows: Vec<pegainfer_sample::BatchSamplingRow> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.sampling.is_greedy())
            .map(|(i, r)| pegainfer_sample::BatchSamplingRow {
                row: i,
                temperature: r.sampling.temperature,
                top_k: r.sampling.top_k,
                top_p: r.sampling.top_p,
                min_p: r.sampling.min_p,
            })
            .collect();
        let sampled = if sampling_rows.is_empty() {
            Vec::new()
        } else {
            ensure!(
                cache.vocab_start == 0 && cache.vocab_rows == KIMI_K2_VOCAB,
                "Kimi sampling requires an unsharded vocab (TP1); a vocab shard \
                 cannot sample the global distribution"
            );
            let scratch = decode_arena.scratch.sampling.batch_sampling(&device_ctx)?;
            pegainfer_sample::gpu_sample_batch_into(
                &device_ctx,
                decode_arena.logits.as_ref(),
                &sampling_rows,
                seed,
                scratch,
            )
            .with_context(|| format!("Kimi rank {rank} batched decode sampling"))?
        };

        let local_top1 = decode_arena.scratch.sampling.read_top1(
            &device_ctx,
            active_len,
            decode_arena.logits.hidden_dim,
        )?;
        let mut picks: Vec<(u32, f32)> = local_top1;
        for (sampling_row, token) in sampling_rows.iter().zip(&sampled) {
            // Keep the argmax logit as the reported top logit; the pick itself
            // is the sampled token.
            picks[sampling_row.row].0 = *token;
        }

        let host_logits = if rows.iter().any(|r| r.logprobs.is_some()) {
            ensure!(
                cache.vocab_start == 0 && cache.vocab_rows == KIMI_K2_VOCAB,
                "Kimi logprobs require an unsharded vocab (TP1); a vocab shard's \
                 logsumexp is not the global one (#236)"
            );
            Some(
                device_ctx
                    .stream
                    .clone_dtoh(&decode_arena.logits.data)
                    .with_context(|| format!("Kimi rank {rank} D2H decode logits for logprobs"))?,
            )
        } else {
            None
        };
        let mut reports = Vec::with_capacity(active_len);
        for (row, (local_next, local_top_logit_f32)) in picks.into_iter().enumerate() {
            let logprob = match (&host_logits, rows[row].logprobs) {
                (Some(host), Some(top_k)) => pegainfer_sample::token_logprob_from_row(
                    &host[row * cache.vocab_rows..(row + 1) * cache.vocab_rows],
                    local_next,
                    top_k,
                ),
                _ => None,
            };
            reports.push(KimiOneTokenForwardReport {
                rank,
                batch_row: row,
                input_token_id: token_ids[row],
                local_next_token_id: local_next,
                local_next_token_global_id: cache.vocab_start as u32 + local_next,
                local_top_logit_f32,
                vocab_start: cache.vocab_start,
                vocab_rows: cache.vocab_rows,
                dense_layers_executed: KIMI_K2_DENSE_LAYERS,
                moe_layers_executed: KIMI_K2_MOE_LAYERS,
                logprob,
            });
        }
        Ok(reports)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prompt_next_token_inner(
        &mut self,
        slot: usize,
        decode_batch_size: usize,
        input_ids: &[u32],
        cached_tokens: usize,
        ep_recv_tokens: usize,
        kv_pages: &KimiKvStepPages,
        row: Option<KimiRowOptions>,
        seed: u64,
    ) -> Result<KimiOneTokenForwardReport> {
        ensure!(!input_ids.is_empty(), "Kimi prompt forward requires tokens");
        self.ctx.set_current()?;
        let loaded = self
            .loaded
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Kimi rank weights must be loaded before forward"))?;
        let tp_comm_ref = self.tp_comm.as_ref().map(super::OwnedRankComm::get);
        let device_ctx = self.ctx.as_device_context();
        let KimiRankLoadedWeights {
            rank,
            rope_cos,
            rope_sin,
            expert_kernels,
            one_token_cache: cache,
            kv_state,
        } = loaded;
        let rank = *rank;
        let kv_state = kv_state.as_mut().ok_or_else(|| {
            anyhow::anyhow!("Kimi rank KV pool must be allocated before prompt forward")
        })?;
        let KimiWorkerKvState {
            kv_pool,
            decode_arenas,
        } = kv_state;
        let seq_len = input_ids.len();
        let input_token_id = *input_ids
            .last()
            .ok_or_else(|| anyhow::anyhow!("Kimi prompt ids unexpectedly empty"))?;
        let decode_arena = decode_arenas.get_mut(&device_ctx, decode_batch_size)?;
        let slot_pages_start = decode_arena
            .configure_slot_prefill(&device_ctx, slot, seq_len, cached_tokens, kv_pages)
            .with_context(|| {
                format!("Kimi rank {rank} configure slot {slot} prefill KV page table")
            })?;

        let mut hidden = GpuTensor::<KIMI_K2_HIDDEN>::zeros(&device_ctx, seq_len)?;
        let token_ids = device_ctx.stream.clone_htod(input_ids)?;
        typed_ops::embedding_vocab_shard_into(
            &device_ctx,
            &cache.token_embedding,
            &token_ids,
            &mut hidden,
            cache.vocab_start as u32,
        )?;
        self.collective_barrier.wait();
        if let Some(comm) = tp_comm_ref {
            device_ctx
                .sync()
                .with_context(|| format!("Kimi rank {} sync before first TP all-reduce", rank))?;
            comm.all_reduce_in_place(&mut hidden.data, &ReduceOp::Sum)
                .map_err(|err| {
                    anyhow::anyhow!("Kimi TP all-reduce bf16 hidden failed: status={:?}", err.0)
                })?;
        }

        // The rank-resident table covers every absolute position a request can
        // reach; a longer prefill would rotate its suffix against a shorter
        // table and silently write wrong positions.
        ensure!(
            cached_tokens + seq_len <= KIMI_MAX_REQUEST_TOKENS,
            "Kimi prefill total positions {} exceed cached RoPE table {}",
            cached_tokens + seq_len,
            KIMI_MAX_REQUEST_TOKENS
        );
        let mut normed = GpuTensor::<KIMI_K2_HIDDEN>::zeros(&device_ctx, seq_len)?;
        let mut next_hidden = GpuTensor::<KIMI_K2_HIDDEN>::zeros(&device_ctx, seq_len)?;
        let decode_aux_ctx = DeviceContext {
            ctx: Arc::clone(&self.decode_aux_ctx.ctx),
            stream: Arc::clone(&self.decode_aux_ctx.stream),
            device_ordinal: self.decode_aux_ctx.device_ordinal,
        };
        // One buffer set for the whole stack instead of a fresh set per layer.
        // `from_gpu_weights` pins the cache at `KIMI_K2_LAYERS` entries, so the
        // last layer supplies the rank-local `kv_b` width.
        let kv_b_out = cache.layers[KIMI_K2_LAYERS - 1].attention.kv_b_proj.rows;
        let mut pass_buffers = KimiPrefillPassBuffers::new(
            &device_ctx,
            seq_len,
            cached_tokens,
            &self.local_dims,
            kv_b_out,
        )?;

        let mut dense_layers_executed = 0usize;
        let mut moe_layers_executed = 0usize;
        for layer in &cache.layers {
            Self::forward_mla_prefill(
                &device_ctx,
                tp_comm_ref,
                layer.layer_idx,
                &layer.attention,
                rope_cos,
                rope_sin,
                kv_pool,
                decode_arena,
                &mut hidden,
                &mut normed,
                &mut next_hidden,
                &mut pass_buffers,
                cached_tokens,
                slot_pages_start,
                self.local_dims.local_heads,
            )
            .with_context(|| format!("Kimi MLA prefill layer {}", layer.layer_idx))?;
            match &layer.kind {
                KimiLayerForwardKindCache::Dense(dense) => {
                    Self::forward_dense_mlp(
                        &device_ctx,
                        tp_comm_ref,
                        dense,
                        &layer.attention.post_attention_norm,
                        &mut hidden,
                        &mut normed,
                        &mut next_hidden,
                        &mut pass_buffers.projected,
                    )
                    .with_context(|| format!("Kimi dense MLP layer {}", layer.layer_idx))?;
                    dense_layers_executed += 1;
                }
                KimiLayerForwardKindCache::Moe(moe) => {
                    if tp_comm_ref.is_none() && ep_recv_tokens > 0 {
                        let ep = self
                            .deepep
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow::anyhow!("Kimi rank {rank} TP1 prefill requires DeepEP")
                            })?
                            .ep();
                        let moe_bufs = KimiPrefillMoeBuffers::deepep(
                            &mut pass_buffers.moe,
                            &device_ctx,
                            &decode_aux_ctx,
                            seq_len,
                            ep_recv_tokens,
                            moe,
                        )?;
                        crate::runner::moe_deepep::forward_moe_layer_prefill_deepep(
                            &device_ctx,
                            &decode_aux_ctx,
                            ep,
                            layer.layer_idx,
                            moe,
                            &layer.attention.post_attention_norm,
                            expert_kernels,
                            &mut hidden,
                            &mut normed,
                            &mut next_hidden,
                            &mut pass_buffers.projected,
                            moe_bufs,
                        )
                        .with_context(|| {
                            format!("Kimi MoE DeepEP prefill layer {}", layer.layer_idx)
                        })?;
                    } else {
                        let moe_bufs = KimiPrefillMoeBuffers::nccl(
                            &mut pass_buffers.moe,
                            &device_ctx,
                            seq_len,
                            moe,
                        )?;
                        Self::forward_moe_layer(
                            &device_ctx,
                            tp_comm_ref,
                            layer.layer_idx,
                            moe,
                            &layer.attention.post_attention_norm,
                            expert_kernels,
                            &mut hidden,
                            &mut normed,
                            &mut next_hidden,
                            &mut pass_buffers.projected,
                            moe_bufs,
                        )
                        .with_context(|| format!("Kimi MoE layer {}", layer.layer_idx))?;
                    }
                    moe_layers_executed += 1;
                }
            }
        }

        // Every layer is done: release the reused MLA/MoE buffer set and the
        // ping-pong hidden scratch before the tail projection, so the 61-layer
        // peak is not still resident underneath the 1-row `lm_head`.
        drop(pass_buffers);
        drop(normed);
        drop(next_hidden);

        let Some(row) = row else {
            // Non-final prefill chunk or dummy padding rank: KV pages are
            // populated, so skip `lm_head`, sampling, and logprobs D2H.
            drop(hidden);
            device_ctx
                .sync()
                .with_context(|| format!("Kimi rank {rank} sync after prefill chunk"))?;
            return Ok(KimiOneTokenForwardReport {
                rank,
                batch_row: slot,
                input_token_id,
                local_next_token_id: 0,
                local_next_token_global_id: cache.vocab_start as u32,
                local_top_logit_f32: 0.0,
                vocab_start: cache.vocab_start,
                vocab_rows: cache.vocab_rows,
                dense_layers_executed,
                moe_layers_executed,
                logprob: None,
            });
        };

        let mut last_hidden = GpuTensor::<KIMI_K2_HIDDEN>::zeros(&device_ctx, 1)?;
        {
            let offset = (seq_len - 1) * KIMI_K2_HIDDEN;
            let last_row = hidden.data.slice(offset..offset + KIMI_K2_HIDDEN);
            device_ctx
                .stream
                .memcpy_dtod(&last_row, &mut last_hidden.data)?;
        }
        let mut last_normed = GpuTensor::<KIMI_K2_HIDDEN>::zeros(&device_ctx, 1)?;
        typed_ops::rms_norm_into(
            &device_ctx,
            &last_hidden,
            &cache.final_norm,
            KIMI_K2_RMS_NORM_EPS,
            &mut last_normed,
        )?;
        // Only the last row feeds sampling; projecting all `seq_len` rows would
        // compute `seq_len - 1` rows nobody reads.
        let mut logits_hidden = HiddenStates::zeros(&device_ctx, cache.vocab_rows, 1)?;
        typed_ops::gemm_runtime_out_into(
            &device_ctx,
            &cache.lm_head,
            &last_normed,
            &mut logits_hidden,
        )?;
        let logits = DeviceVec {
            data: logits_hidden.data,
            len: cache.vocab_rows,
        };
        let (mut local_next, local_top_logit_f32) =
            sample_local_top1_with_value(&device_ctx, &logits)?;
        if !row.sampling.is_greedy() {
            ensure!(
                cache.vocab_start == 0 && cache.vocab_rows == KIMI_K2_VOCAB,
                "Kimi sampling requires an unsharded vocab (TP1); a vocab shard \
                 cannot sample the global distribution"
            );
            let sampling_rows = [pegainfer_sample::BatchSamplingRow {
                row: 0,
                temperature: row.sampling.temperature,
                top_k: row.sampling.top_k,
                top_p: row.sampling.top_p,
                min_p: row.sampling.min_p,
            }];
            let scratch = decode_arena.scratch.sampling.batch_sampling(&device_ctx)?;
            let sampled = pegainfer_sample::gpu_sample_batch_into(
                &device_ctx,
                pegainfer_kernels::tensor::HiddenStatesRef {
                    data: &logits.data,
                    hidden_dim: logits.len,
                    seq_len: 1,
                },
                &sampling_rows,
                seed,
                scratch,
            )
            .with_context(|| format!("Kimi rank {rank} prefill sampling"))?;
            local_next = sampled[0];
        }
        let logprob = if let Some(top_k) = row.logprobs {
            ensure!(
                cache.vocab_start == 0 && cache.vocab_rows == KIMI_K2_VOCAB,
                "Kimi logprobs require an unsharded vocab (TP1); a vocab \
                 shard's logsumexp is not the global one (#236)"
            );
            let host = device_ctx
                .stream
                .clone_dtoh(&logits.data)
                .with_context(|| format!("Kimi rank {rank} D2H prefill logits"))?;
            pegainfer_sample::token_logprob_from_row(&host, local_next, top_k)
        } else {
            None
        };

        let report = KimiOneTokenForwardReport {
            rank,
            batch_row: slot,
            input_token_id,
            local_next_token_id: local_next,
            local_next_token_global_id: cache.vocab_start as u32 + local_next,
            local_top_logit_f32,
            vocab_start: cache.vocab_start,
            vocab_rows: cache.vocab_rows,
            dense_layers_executed,
            moe_layers_executed,
            logprob,
        };
        Ok(report)
    }

    /// One MLA prefill layer over the `seq_len`-token suffix. On a prefix
    /// cache hit (`cached_tokens > 0`) the cached latent is gathered from
    /// pool pages, decompressed through the same kv_b GEMM, and assembled
    /// into k/v rows `0..cached_tokens`; the suffix fills the rest and
    /// attends over all `cached_tokens + seq_len` rows.
    #[allow(clippy::too_many_arguments)]
    fn forward_mla_prefill(
        ctx: &DeviceContext,
        comm: Option<&Comm>,
        layer_idx: usize,
        attention: &KimiAttentionForwardCache,
        rope_cos: &CudaSlice<half::bf16>,
        rope_sin: &CudaSlice<half::bf16>,
        kv_pool: &mut KimiWorkerKvPool,
        decode_arena: &mut KimiWorkerDecodeArena,
        hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        normed: &mut GpuTensor<KIMI_K2_HIDDEN>,
        next_hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        pass: &mut KimiPrefillPassBuffers,
        cached_tokens: usize,
        slot_pages_start: usize,
        local_heads: usize,
    ) -> Result<()> {
        let seq_len = hidden.seq_len;
        let kv_len = cached_tokens + seq_len;
        let q_proj_out = local_heads * KIMI_K2_MLA_Q_HEAD_DIM;
        let kv_b_out = attention.kv_b_proj.rows;
        typed_ops::rms_norm_into(
            ctx,
            hidden,
            &attention.input_norm,
            KIMI_K2_RMS_NORM_EPS,
            normed,
        )?;
        typed_ops::gemm_into(
            ctx,
            &attention.fused_qkv_a_proj,
            normed,
            &mut pass.mla.qkv_a,
        )?;
        kimi_mla_split_qkv_a(
            ctx,
            &pass.mla.qkv_a,
            &mut pass.mla.q_a,
            &mut pass.mla.compressed_kv,
            &mut pass.mla.k_rope,
        )?;
        typed_ops::rms_norm_into(
            ctx,
            &pass.mla.q_a,
            &attention.q_a_norm,
            KIMI_K2_RMS_NORM_EPS,
            &mut pass.mla.q_a_normed,
        )?;
        typed_ops::gemm_dm_typed_to_hs(
            ctx,
            &attention.q_b_proj,
            &pass.mla.q_a_normed,
            &mut pass.mla.q_proj,
        )?;
        let mla = &mut pass.mla;
        typed_ops::rms_norm_into(
            ctx,
            &mla.compressed_kv,
            &attention.kv_a_norm,
            KIMI_K2_RMS_NORM_EPS,
            &mut mla.compressed_normed,
        )?;
        kimi_mla_rope_apply_kpe(
            ctx,
            &mla.k_rope,
            rope_cos,
            rope_sin,
            &decode_arena.positions_d,
            &mut mla.append_kpe,
        )?;
        decode_arena.append_prefill_layer_kv(
            ctx,
            kv_pool,
            layer_idx,
            &mla.compressed_normed,
            &mla.append_kpe,
        )?;
        debug_assert_eq!(
            mla.kv_b.hidden_dim, kv_b_out,
            "Kimi prefill kv_b buffer width must match this rank's kv_b projection"
        );
        typed_ops::gemm_dm_typed_to_hs(
            ctx,
            &attention.kv_b_proj,
            &mla.compressed_normed,
            &mut mla.kv_b,
        )?;
        debug_assert_eq!(
            mla.k_cache.len(),
            kv_len * local_heads * KIMI_K2_MLA_Q_HEAD_DIM,
            "Kimi prefill k_cache buffer must cover the whole sequence"
        );
        debug_assert_eq!(
            mla.v_cache.len(),
            kv_len * local_heads * KIMI_K2_MLA_V_HEAD_DIM,
            "Kimi prefill v_cache buffer must cover the whole sequence"
        );
        if let Some(cached) = mla.cached_kv.as_mut() {
            let layer_cache = kv_pool.layer_mut(layer_idx)?;
            kimi_mla_gather_cached_ckv_rt(
                ctx,
                &layer_cache.ckv_cache,
                &decode_arena.page_indices_d,
                slot_pages_start,
                &decode_arena.layout,
                &mut cached.ckv_gathered,
            )?;
            typed_ops::gemm_dm_typed_to_hs(
                ctx,
                &attention.kv_b_proj,
                &cached.ckv_gathered,
                &mut cached.kv_b_cached,
            )?;
            kimi_mla_assemble_cached_kv_rt(
                ctx,
                &cached.kv_b_cached,
                &layer_cache.kpe_cache,
                &decode_arena.page_indices_d,
                slot_pages_start,
                &decode_arena.layout,
                &mut mla.k_cache,
                &mut mla.v_cache,
                kv_len,
                local_heads,
            )?;
        }
        debug_assert_eq!(
            mla.q_attn.hidden_dim, q_proj_out,
            "Kimi prefill q_attn buffer width must match the rank-local query width"
        );
        kimi_mla_rope_assemble_prefill_rt(
            ctx,
            &mla.q_proj,
            &mla.k_rope,
            &mla.kv_b,
            rope_cos,
            rope_sin,
            &mut mla.q_attn,
            &mut mla.k_cache,
            &mut mla.v_cache,
            cached_tokens,
            local_heads,
        )?;

        let o_proj_in = local_heads * KIMI_K2_MLA_V_HEAD_DIM;
        debug_assert_eq!(
            mla.attn_out.hidden_dim, o_proj_in,
            "Kimi prefill attn_out buffer width must match the attention output width"
        );
        kimi_flashinfer_single_prefill_mla_rt(
            ctx,
            &mla.q_attn,
            &mla.k_cache,
            &mla.v_cache,
            &mut mla.attn_out,
            kimi_mla_softmax_scale(),
            kv_len,
            local_heads,
        )?;
        // The prefill `o_proj` result is consumed by the residual add below, so
        // it can reuse the pass buffer the MoE shared expert also writes.
        typed_ops::gemm_dm_hs_to_typed(ctx, &attention.o_proj, &mla.attn_out, &mut pass.projected)?;
        if let Some(comm) = comm {
            comm.all_reduce_in_place(&mut pass.projected.data, &ReduceOp::Sum)
                .map_err(|err| {
                    anyhow::anyhow!("Kimi TP all-reduce bf16 hidden failed: status={:?}", err.0)
                })?;
        }
        typed_ops::add_into(ctx, hidden, &pass.projected, next_hidden)?;
        std::mem::swap(hidden, next_hidden);
        Ok(())
    }

    fn forward_dense_mlp(
        ctx: &DeviceContext,
        comm: Option<&Comm>,
        dense: &KimiDenseForwardCache,
        post_attention_norm: &NormWeight<KIMI_K2_HIDDEN>,
        hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        normed: &mut GpuTensor<KIMI_K2_HIDDEN>,
        next_hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        mlp_out: &mut GpuTensor<KIMI_K2_HIDDEN>,
    ) -> Result<()> {
        forward_dense_mlp_batch_into(
            ctx,
            comm,
            dense,
            post_attention_norm,
            hidden,
            normed,
            next_hidden,
            mlp_out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_moe_layer(
        ctx: &DeviceContext,
        comm: Option<&Comm>,
        layer_idx: usize,
        moe: &KimiMoeForwardCache,
        post_attention_norm: &NormWeight<KIMI_K2_HIDDEN>,
        expert_kernels: &KimiRankExpertMarlinWeights,
        hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        normed: &mut GpuTensor<KIMI_K2_HIDDEN>,
        next_hidden: &mut GpuTensor<KIMI_K2_HIDDEN>,
        shared_out: &mut GpuTensor<KIMI_K2_HIDDEN>,
        moe_bufs: &mut KimiPrefillNcclMoeBuffers,
    ) -> Result<()> {
        crate::runner::moe_nccl::forward_moe_layer_batch_into(
            ctx,
            comm,
            layer_idx,
            moe,
            post_attention_norm,
            expert_kernels,
            hidden,
            normed,
            next_hidden,
            shared_out,
            moe_bufs,
        )
    }
}

/// Force NCCL peer transport connect for every TP8 decode bucket before any
/// CUDA Graph capture records a collective (NCCL >= 2.22 connects lazily per
/// collective/size-selected algorithm, and `p2pMap` fails with CUDA error 900
/// inside `cuStreamBeginCapture`).
fn warmup_tp_nccl_collectives(
    device_ctx: &DeviceContext,
    comm: &Comm,
    world_size: usize,
) -> Result<()> {
    let max_bucket = *KIMI_DECODE_BATCH_BUCKETS
        .last()
        .expect("decode batch buckets must be non-empty");
    let send = device_ctx
        .stream
        .alloc_zeros::<f32>(max_bucket * world_size * KIMI_K2_HIDDEN)?;
    let mut recv = device_ctx
        .stream
        .alloc_zeros::<f32>(max_bucket * KIMI_K2_HIDDEN)?;
    for &bucket in &KIMI_DECODE_BATCH_BUCKETS {
        let mut ar_view = recv.slice_mut(0..bucket * KIMI_K2_HIDDEN);
        comm.all_reduce_in_place(&mut ar_view, &ReduceOp::Sum)
            .map_err(|err| {
                anyhow::anyhow!(
                    "Kimi TP NCCL warmup all_reduce bs{bucket} failed: status={:?}",
                    err.0
                )
            })?;
        reduce_scatter_f32_hidden_into(
            &send,
            bucket * world_size,
            KIMI_K2_HIDDEN,
            &mut recv,
            bucket,
            world_size,
            comm,
        )
        .with_context(|| format!("Kimi TP NCCL warmup reduce_scatter bs{bucket}"))?;
    }
    device_ctx.stream.synchronize()?;
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DecodeExecutionMode {
    Eager,
    GraphUnsynchronized,
    GraphSynchronized,
}

/// Select eager vs. CUDA-graph execution for one decode step.
///
/// A graph replay is valid only at the bucket's full arena occupancy; a partial
/// bucket must run eager because capturing at a smaller `active_len` would bake
/// that row count into a larger bucket and compute wrong rows on replay.
fn select_decode_execution_mode(
    enable_cuda_graph: bool,
    is_deepep: bool,
    active_len: usize,
    arena_batch_size: usize,
) -> DecodeExecutionMode {
    if !enable_cuda_graph || active_len != arena_batch_size {
        return DecodeExecutionMode::Eager;
    }
    if is_deepep {
        DecodeExecutionMode::GraphUnsynchronized
    } else {
        DecodeExecutionMode::GraphSynchronized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_bucket_selects_eager_and_full_bucket_selects_graph() {
        let (_, arena) = super::super::decode_batch_bucket(9).expect("bs9 bucket");
        assert_eq!(arena, 16);
        assert_eq!(
            select_decode_execution_mode(true, false, 9, arena),
            DecodeExecutionMode::Eager
        );
        assert_eq!(
            select_decode_execution_mode(true, false, 16, arena),
            DecodeExecutionMode::GraphSynchronized
        );
        assert_eq!(
            select_decode_execution_mode(true, true, 9, arena),
            DecodeExecutionMode::Eager
        );
        assert_eq!(
            select_decode_execution_mode(true, true, 16, arena),
            DecodeExecutionMode::GraphUnsynchronized
        );
        assert_eq!(
            select_decode_execution_mode(false, false, 16, arena),
            DecodeExecutionMode::Eager
        );
    }
}
