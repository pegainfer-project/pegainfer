//! Minimal Qwen3.5 logits executor for model-local accuracy gates.
//!
//! The production server uses the scheduler. This executor exists so tests can
//! teacher-force fixed token sequences through prefill + decode and inspect
//! logits without widening the northbound engine API.

use std::collections::HashSet;

use anyhow::Result;
use pegainfer_core::tensor::HiddenStates;
use pegainfer_frontend::engine::TokenLogprob;
use pegainfer_frontend::sampler::SamplingParams;
use pegainfer_kv_store::RequestKv;

use crate::batch_decode_graph::BatchDecodeGraphState;
use crate::decode_buffers::BatchDecodeBuffers35;
use crate::logprobs::snapshot_requested_logprobs;
use crate::prefill::PREFILL_CHUNK_LEN;
use crate::prefill::PrefillWorkspace;
use crate::prefix_cache::Qwen35PrefixCache;
use crate::recurrent_state::RecurrentState;
use crate::weights::Qwen35Model;

#[cfg(test)]
mod hf_golden_gate;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RequestId(u64);

impl RequestId {
    pub fn new(value: u64) -> Self {
        Self(value)
    }

    pub(crate) fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone)]
pub struct PrefillStepItem {
    pub(crate) request_id: RequestId,
    pub(crate) prompt_tokens: Vec<u32>,
    pub(crate) logprobs: Option<usize>,
}

impl PrefillStepItem {
    pub fn new(request_id: RequestId, prompt_tokens: Vec<u32>, logprobs: Option<usize>) -> Self {
        Self {
            request_id,
            prompt_tokens,
            logprobs,
        }
    }
}

#[derive(Clone)]
pub struct DecodeStepItem {
    pub(crate) request_id: RequestId,
    pub(crate) token_id: u32,
    pub(crate) logprobs: Option<usize>,
}

impl DecodeStepItem {
    pub fn new(request_id: RequestId, token_id: u32, logprobs: Option<usize>) -> Self {
        Self {
            request_id,
            token_id,
            logprobs,
        }
    }
}

#[derive(Clone, Copy)]
pub struct PrefillPlan<'a> {
    pub requests: &'a [PrefillStepItem],
}

#[derive(Clone, Copy)]
pub struct DecodePlan<'a> {
    pub requests: &'a [DecodeStepItem],
}

#[derive(Clone, Debug)]
pub struct PrefillRequestResult {
    pub(crate) request_id: RequestId,
    pub(crate) first_token: u32,
    pub first_token_logprob: Option<TokenLogprob>,
}

#[derive(Clone, Debug)]
pub struct DecodeRequestResult {
    pub(crate) request_id: RequestId,
    pub(crate) token: u32,
    pub logprob: Option<TokenLogprob>,
}

#[derive(Debug)]
pub struct PrefillResult {
    pub requests: Vec<PrefillRequestResult>,
}

#[derive(Debug)]
pub struct DecodeResult {
    pub requests: Vec<DecodeRequestResult>,
}

struct ActiveRequest {
    request_id: RequestId,
    kv: RequestKv,
    graph_slot_idx: usize,
}

pub struct Qwen35Executor {
    model: Qwen35Model,
    kv_cache: Qwen35PrefixCache,
    graph_state: BatchDecodeGraphState,
    prefill_workspace: Option<PrefillWorkspace>,
    /// Reusable stack of free recurrent state slots (lowest index on top).
    free_slots: Vec<usize>,
    active: Vec<ActiveRequest>,
}

impl Qwen35Executor {
    pub fn from_runtime(model_path: &str, device_ordinal: usize, max_batch: usize) -> Result<Self> {
        let model = Qwen35Model::from_safetensors(model_path, device_ordinal, max_batch, 0)?;
        model.tune_decode_gemm_algos()?;
        let kv_cache =
            Qwen35PrefixCache::new(model.kv_buffer().clone(), model.kv_buffer().num_blocks(), 0)?;
        let graph_state =
            model.create_batch_decode_graph_state(kv_cache.pool().padding_block_id())?;
        let free_slots = (0..graph_state.slot_states.len()).rev().collect();
        Ok(Self {
            model,
            kv_cache,
            graph_state,
            prefill_workspace: None,
            free_slots,
            active: Vec::new(),
        })
    }

    fn ensure_prefill_workspace(&mut self, required_tokens: usize) -> Result<()> {
        let target = required_tokens.clamp(1, PREFILL_CHUNK_LEN);
        let needs_alloc = self
            .prefill_workspace
            .as_ref()
            .is_none_or(|ws| ws.capacity() < target);
        if needs_alloc {
            // Release the previous workspace first so growing never doubles peak memory.
            self.prefill_workspace = None;
            self.prefill_workspace = Some(self.model.create_prefill_workspace(target)?);
        }
        Ok(())
    }

    pub fn execute_prefill(&mut self, plan: PrefillPlan<'_>) -> Result<PrefillResult> {
        anyhow::ensure!(
            !plan.requests.is_empty(),
            "Qwen3.5 prefill plan requires at least one request"
        );
        anyhow::ensure!(
            self.active.len() + plan.requests.len() <= self.graph_state.slot_states.len(),
            "Qwen3.5 prefill would exceed logits executor capacity"
        );
        let max_position_embeddings = self.model.config().max_position_embeddings;
        let mut seen = HashSet::with_capacity(plan.requests.len());
        for req in plan.requests {
            anyhow::ensure!(
                !req.prompt_tokens.is_empty(),
                "Qwen3.5 logits executor prefill request {} has an empty prompt",
                req.request_id.get()
            );
            anyhow::ensure!(
                req.prompt_tokens.len() < max_position_embeddings,
                "Qwen3.5 logits executor prefill request {} with {} prompt tokens leaves no room in the {}-token context window",
                req.request_id.get(),
                req.prompt_tokens.len(),
                max_position_embeddings
            );
            anyhow::ensure!(
                seen.insert(req.request_id),
                "duplicate Qwen3.5 request id {} in prefill plan",
                req.request_id.get()
            );
            anyhow::ensure!(
                !self
                    .active
                    .iter()
                    .any(|active| active.request_id == req.request_id),
                "duplicate Qwen3.5 request id {}",
                req.request_id.get()
            );
        }

        let prompts: Vec<&[u32]> = plan
            .requests
            .iter()
            .map(|req| req.prompt_tokens.as_slice())
            .collect();
        let mut kv_states: Vec<RequestKv> = plan
            .requests
            .iter()
            .map(|req| {
                self.kv_cache.pool().new_request(
                    req.prompt_tokens.clone(),
                    max_position_embeddings - req.prompt_tokens.len(),
                    None,
                )
            })
            .collect();
        for scheduled in 0..kv_states.len() {
            if let Err(error) = self.kv_cache.schedule_prefill(
                &mut kv_states[scheduled],
                plan.requests[scheduled].prompt_tokens.len(),
            ) {
                self.kv_cache
                    .revert_scheduled_requests(kv_states.iter_mut().take(scheduled));
                return Err(error);
            }
        }
        let views = kv_states
            .iter()
            .zip(plan.requests)
            .map(|(kv, req)| self.kv_cache.prefill_view(kv, req.prompt_tokens.len()))
            .collect::<Vec<_>>();
        let max_prompt_len = prompts.iter().map(|p| p.len()).max().unwrap_or(1);
        if let Err(error) = self.ensure_prefill_workspace(max_prompt_len) {
            self.kv_cache.revert_scheduled_requests(&mut kv_states);
            return Err(error);
        }
        let mut assigned_slots = Vec::with_capacity(plan.requests.len());
        for _ in 0..plan.requests.len() {
            let slot_idx = self.free_slots.pop().ok_or_else(|| {
                anyhow::anyhow!("Qwen3.5 logits executor out of free state slots")
            })?;
            if let Err(error) = self
                .graph_state
                .reset_slot(self.model.device_ctx(), slot_idx)
            {
                self.free_slots.push(slot_idx);
                self.free_slots.extend(assigned_slots);
                self.kv_cache.revert_scheduled_requests(&mut kv_states);
                return Err(error);
            }
            assigned_slots.push(slot_idx);
        }

        let logits = {
            let prefill_workspace = self
                .prefill_workspace
                .as_mut()
                .expect("prefill workspace initialized");
            let slot_ptrs: Vec<*mut RecurrentState> = assigned_slots
                .iter()
                .map(|&idx| &raw mut self.graph_state.slot_states[idx])
                .collect();
            // SAFETY: `assigned_slots` are popped from `free_slots`, so every index is distinct
            // and points to an independent slot.
            let mut recurrent_refs: Vec<&mut RecurrentState> =
                slot_ptrs.into_iter().map(|p| unsafe { &mut *p }).collect();
            match self.model.batch_prefill_logits(
                &prompts,
                &views,
                &mut recurrent_refs,
                self.kv_cache.buffer(),
                prefill_workspace,
            ) {
                Ok(logits) => logits,
                Err(error) => {
                    self.free_slots.extend(assigned_slots);
                    self.kv_cache.revert_scheduled_requests(&mut kv_states);
                    return Err(error);
                }
            }
        };

        let requested_logprobs: Vec<Option<usize>> =
            plan.requests.iter().map(|req| req.logprobs).collect();
        let cpu_logits = match snapshot_requested_logprobs(
            self.model.device_ctx(),
            &logits,
            &requested_logprobs,
        ) {
            Ok(v) => v,
            Err(error) => {
                self.free_slots.extend(assigned_slots);
                self.kv_cache.revert_scheduled_requests(&mut kv_states);
                return Err(error);
            }
        };
        let tokens = match select_default_tokens_from_logits(
            &self.model,
            &logits,
            &mut self.graph_state.buffers,
        ) {
            Ok(v) => v,
            Err(error) => {
                self.free_slots.extend(assigned_slots);
                self.kv_cache.revert_scheduled_requests(&mut kv_states);
                return Err(error);
            }
        };

        let mut results = Vec::with_capacity(plan.requests.len());
        let mut iter = plan
            .requests
            .iter()
            .zip(kv_states)
            .zip(assigned_slots)
            .enumerate();
        while let Some((i, ((req, mut kv), slot_idx))) = iter.next() {
            let first_token = tokens[i];
            if let Err(error) = self.kv_cache.apply_prefill(&mut kv, Some(first_token)) {
                self.free_slots.push(slot_idx);
                self.free_slots
                    .extend(iter.map(|(_, (_, rem_slot))| rem_slot));
                return Err(error);
            }
            let first_token_logprob = cpu_logits[i].as_ref().and_then(|(row, top_k)| {
                pegainfer_sample::token_logprob_from_row(row, first_token, *top_k)
            });
            self.active.push(ActiveRequest {
                request_id: req.request_id,
                kv,
                graph_slot_idx: slot_idx,
            });
            results.push(PrefillRequestResult {
                request_id: req.request_id,
                first_token,
                first_token_logprob,
            });
        }

        Ok(PrefillResult { requests: results })
    }

    pub fn execute_decode(&mut self, plan: DecodePlan<'_>) -> Result<DecodeResult> {
        anyhow::ensure!(
            !plan.requests.is_empty(),
            "Qwen3.5 decode plan requires at least one request"
        );
        anyhow::ensure!(
            plan.requests.len() == self.active.len(),
            "Qwen3.5 logits executor decode must include all active requests in slot order"
        );
        for (i, req) in plan.requests.iter().enumerate() {
            anyhow::ensure!(
                self.active[i].request_id == req.request_id,
                "Qwen3.5 decode request order differs from active slot order"
            );
        }

        let token_ids: Vec<u32> = plan.requests.iter().map(|req| req.token_id).collect();
        for scheduled in 0..self.active.len() {
            if let Err(error) = self
                .kv_cache
                .schedule_decode(&mut self.active[scheduled].kv)
            {
                self.kv_cache.revert_scheduled_requests(
                    self.active
                        .iter_mut()
                        .take(scheduled)
                        .map(|active| &mut active.kv),
                );
                return Err(error);
            }
        }
        let views = self
            .active
            .iter()
            .map(|req| self.kv_cache.decode_view(&req.kv))
            .collect::<Vec<_>>();
        let slot_indices: Vec<usize> = self.active.iter().map(|req| req.graph_slot_idx).collect();
        if let Err(error) = self.model.batch_decode_graph(
            &token_ids,
            &views,
            &slot_indices,
            self.kv_cache.buffer(),
            &mut self.graph_state,
            crate::batch_decode::DecodeGraphUse::Serve,
        ) {
            self.kv_cache
                .revert_scheduled_requests(self.active.iter_mut().map(|active| &mut active.kv));
            return Err(error);
        }

        let requested_logprobs: Vec<Option<usize>> =
            plan.requests.iter().map(|req| req.logprobs).collect();
        let cpu_logits = snapshot_requested_logprobs(
            self.model.device_ctx(),
            &self.graph_state.buffers.logits,
            &requested_logprobs,
        )?;
        let params = vec![SamplingParams::default(); plan.requests.len()];
        let params_refs: Vec<&SamplingParams> = params.iter().collect();
        let tokens = self.model.select_tokens_batch_varied(
            &mut self.graph_state.buffers,
            &params_refs,
            std::iter::repeat_n(0, params_refs.len()),
            0,
        )?;

        let mut results = Vec::with_capacity(plan.requests.len());
        for (i, req) in plan.requests.iter().enumerate() {
            let token = tokens[i];
            self.kv_cache.apply_decode(&mut self.active[i].kv, token)?;
            let logprob = cpu_logits[i].as_ref().and_then(|(row, top_k)| {
                pegainfer_sample::token_logprob_from_row(row, token, *top_k)
            });
            results.push(DecodeRequestResult {
                request_id: req.request_id,
                token,
                logprob,
            });
        }
        Ok(DecodeResult { requests: results })
    }

    pub fn drop_request(&mut self, request_id: RequestId) -> Result<()> {
        let Some(idx) = self
            .active
            .iter()
            .position(|active| active.request_id == request_id)
        else {
            return Ok(());
        };
        let mut removed = self.active.swap_remove(idx);
        self.free_slots.push(removed.graph_slot_idx);
        self.kv_cache.release_request(&mut removed.kv)
    }
}

fn select_default_tokens_from_logits(
    model: &Qwen35Model,
    logits: &HiddenStates,
    bufs: &mut BatchDecodeBuffers35,
) -> Result<Vec<u32>> {
    let params = vec![SamplingParams::default(); logits.seq_len];
    let params_refs: Vec<&SamplingParams> = params.iter().collect();
    model.select_tokens_from_logits_varied(logits, bufs, &params_refs, 0)
}
