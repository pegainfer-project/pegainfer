# RFC: Qwen4-35B-A3B-FP8 Inference Optimization

> **TL;DR:** The `qwen4_moe` line is correct on real weights and serves the full 40-layer model on one RTX 6000D, but at 55.6 output tok/s single-stream and 29.4 tok/s at c=8 it sits 2.3–2.6× behind vLLM 0.34 running the **same weights** (142.6 / 676.3 tok/s). The gap is structural: decode rebuilds attention metadata and host-uploads it per layer, runs the prefill attention kernel, allocates its buffers per call, and runs MoE, projections and PLE as unfused per-layer launches; chunked prefill (#1348) landed after the baseline, but a prompt still prefills one at a time and there is no prefix cache or MTP. This RFC proposes four phases: **Phase 1** decode plumbing — batch-decode attention, one metadata build per step, persistent buffers, batched PLE and a captured decode graph; **Phase 2** kernel fusion — MoE epilogues, merged projections, native fp8 blockwise MMA and small-batch split-K; **Phase 3** serving — TTFT after #1348 and prompt co-scheduling, hybrid prefix cache, MTP; **Phase 4** long context and multi-card — block-index QSA, and the 35B adopting the EP4/DP4 stack being brought up for Flash-Next under #1331 (4×H20-3e, attention DP4 + MoE EP4, free-running step over DeepEP), scoped to what this checkpoint changes and the gates it must add. Each item names the code it replaces, the upstream precedent, its gate and its measurable acceptance.
>
> **Status:** Draft, open for review. Nothing proposed here has landed.
>
> **Last touched:** 2026-12

## 1. Baseline and problem statement

All numbers are from `support-qwen4-35b-a3b-fp8.md` (one RTX 6000D, 32 requests per point, greedy, 128 output tokens, no MTP, no prefix cache, same prompts for both arms) and are the only accepted baseline this RFC optimizes against. The table predates #1348 (chunked prefill), #1349 (n-gram read queue) and #1350 (skip zero-filling buffers a kernel fills); its TTFT row in particular must be re-measured on current main (§2.3).

| point | engine TTFT p50/p95 | engine TPOT | engine out tok/s | vLLM 0.34 TPOT | vLLM out tok/s |
| --- | --- | --- | --- | --- | --- |
| 76-token prompt, c=1 | 273 / 274 ms | 16.0 ms | 55.6 | 6.9 ms | 142.6 |
| 600-token prompt, c=1 | 324 / 327 ms | 15.9 ms | 54.5 | 6.7 ms | 135.3 |
| 600-token prompt, c=2 | 616 / 900 ms | 244 ms | 8.1 | 7.3 ms | 234.7 |
| 600-token prompt, c=4 | 1121 / 1450 ms | 251 ms | 15.5 | 8.4 ms | 379.0 |
| 600-token prompt, c=8 | 1127 / 3714 ms | 263 ms | 29.4 | 9.9 ms | 676.3 |

Three distinct problems, in order of size:

1. **Batching is a loss.** At c≥2 the decode step is ~244–263 ms, flat in batch and flat in context, so aggregate throughput is below single-stream. vLLM scales 142.6 → 676.3 tok/s over the same range. This is the largest gap (23× at c=8).
2. **Single-stream is 2.3–2.6× behind.** TPOT 16 ms against 6.9–9.9 ms is the eager 40-layer path: no capture, prefill attention kernel for decode, per-call allocation.
3. **TTFT p95 at depth was 3.7 s before #1348.** Chunked prefill has since landed: `PREFILL_CHUNK = 2048` (`engine.rs:51`), and `step()` is admit → next chunk → decode (`engine.rs:294-305`). One prompt still prefills at a time, so a long prompt's chunks delay the next prompt's start, and the current tail is unmeasured.

## 2. Diagnosis from the code

### 2.1 The flat ~230 ms decode step — one claim to retire, and what remains

The support doc currently states that `ple_forward` re-runs each slot's whole history every step. **The code does not support that**: `ple_remember` (`layer.rs:398-418`) keeps the last `conv_state` rows and `context` tokens only — the dilated conv state is `(4−1)×3 = 9` rows and `context = ngram_size−1 = 2` — so each slot's `ple_block` processes at most ~10 rows on a single layer. Since #1348 `ple_forward` (`layer.rs:424-478`) does hash and project all decode slots' rows together (`ple_project`), but the block itself still loops per run; whatever the ~230 ms is, PLE history is not it, and the doc sentence should be corrected with the fix. Do not chase it.

Likewise the QSA sparse path is not the cause at the baselined prompt lengths: `dense_attention_rows() = indexer_budget + compress_ratio − 1 = 2051` (`weights.rs:135`), so 76- and 600-token prompts never enter `attention_sparse`.

What the step actually does today, per step, at any batch:

| Where | What happens per call | Cost character |
| --- | --- | --- |
| `attention_decode` (`layer.rs:886-989`), 10 full layers | `PrefillPagedPlan::new_batch_with_cta_tile_q` (`layer.rs:919`; defined `ops/attention.rs:246`, ~12 `clone_htod`s at `ops/attention.rs:277-288`), then the prefill attention kernel (`layer.rs:935`, `attention_decode_via_prefill_hd256_into`) | host plan + H2D + prefill kernel per layer, per step |
| `gdn_decode` (`layer.rs:578`), 30 GDN layers | two pointer `clone_htod` per layer (`layer.rs:595-596`) | 60 small H2D per step |
| `moe_prefill` (`moe.rs:48-90`), 40 layers | every buffer `HiddenStates::uninit` / `alloc_uninit` per call (`moe.rs:58-90`; allocations only, #1350 removed the zero-fill) | allocator round-trips, 40 layers |
| `ple_forward` (`layer.rs:424`) | rows of all slots projected together, then a per-slot `ple_block` loop with allocate/copy per slot | ≤8 slots × ~1 layer |
| whole model | no CUDA Graph anywhere on this line; the 40-layer step is eager, and attention decode builds a prefill plan every layer | — |

The jump is **discontinuous** at c=1 → c=2 (16 ms → 244 ms) and then flat. That shape is the strongest clue: something switches when batch > 1, rather than a cost that grows with batch or context. Candidate causes that fit a step and must be separated by measurement, not by reading:

| # | Hypothesis | Discriminator | Expect if true |
| --- | --- | --- | --- |
| H1 | per-layer plan construction + H2D + allocator traffic dominates; at c=1 a different path avoids it | nsys/API row for `cudaMemcpyAsync`/`cudaMalloc` count and host gaps at c=1 vs c=2 | API time and gaps step up at c=2 while kernel time stays small |
| H2 | prefill attention kernel's batch>1 plan shape (`cta_tile_q` heuristic, page tables) picks a pathological configuration | kernel duration distribution at c=1 vs c=2 | the one attention kernel time steps up |
| H3 | per-call buffer allocation crosses a caching-allocator size class between batch 1 and 2 | malloc/free counts and sizes per step | allocation time steps up |
| H4 | `ple_forward` per-slot block path | time the function via a stage timer | ruled out as the main term (≤10 rows/slot, one layer) |

**Decision rule:** before changing any of this, attribute with a stage timer around `attention_decode`, `gdn_decode`, `moe_prefill`, `ple_forward` and the head (one run per stage is enough), then confirm with nsys. If one stage holds >100 ms, fix inside that stage before graph work; if the time is API/host-side, Phase 1's metadata and buffer changes are the fix. Do not guess in code.

### 2.2 Single-stream: why eager costs 16 ms/call

Per decode step the engine does ~120 attention-plan H2D + 60 GDN pointer H2D + per-layer allocations for 40 layers of weights that are already resident. vLLM's capture path shows the budget: 6.9 ms TPOT includes all 40 layers of MoE, attention and the head. On 6000D the MoE legs at 8 rows measure 0.079 ms (support doc, tuned tiles table), so the 16 ms is launch and host overhead around the kernels, not the kernels themselves.

### 2.3 TTFT and capacity

Chunked prefill landed after the baseline (#1348). `admit()` starts one prompt only when no prefill is in flight (`engine.rs:149-181`); `prefill()` feeds at most `PREFILL_CHUNK = 2048` tokens of it per step (`engine.rs:51,183-240`) and the last chunk picks the first token; `step()` then decodes the running slots in the same call (`engine.rs:294-305`). What remains:

- **One prompt at a time.** A long prompt's chunks occupy the front of every step until its last chunk; the next waiting prompt cannot start, and each step's decode waits behind the chunk. The 3714 ms p95 above was measured before #1348 and must be re-measured; the serialized admission is what remains to fix.
- **The 32768 ceiling is still a whole-sequence reservation.** Every slot reserves K/V for `MAX_TOKENS` (`engine.rs:45`); chunking bounded activation memory, not the per-slot state. Serving past it needs pages handed out as a sequence grows.
- **Capacity has improved.** On a 48 GB RTX 6000 Ada, 8 slots sit at 44.5 GiB resident before the first request, and a 32700-token prompt alongside eight 16000-token prompts completes under chunked prefill (support doc); a prefilled-whole 16000-token prompt ran out of memory there. The L20 itself is still unmeasured.

## 3. Goals and non-goals

**Goals** (measured on the table above, same harness):

- c=8 aggregate ≥ vLLM 0.34 on the same card (≥ 676 tok/s); c=2/c=4 at least at parity.
- c=1 TPOT ≤ 8 ms, TTFT p50 within 1.3× of vLLM's.
- TTFT p95 at c=8 below 1 s.
- Keep one-48 GB-card residency: 8 slots fitted a 48 GB RTX 6000 Ada at 44.5 GiB before the first request; no change may push that above the L20's usable budget (the L20 itself is unmeasured).

**Non-goals for this RFC:** the bf16 sibling (`Qwen/Qwen4-35B-A3B`, needs 60 GiB experts / an 84 GB card), NVFP4 or other quantization schemes, multi-node, tensor-parallel serving of this checkpoint, and changing the token-level accuracy contract (greedy tokens must match today's engine output wherever an optimization is claimed to be exact). Multi-card EP for the 35B is **not designed here**: the EP4/DP4 work is issue #1331 on the Flash-Next checkpoint (§7/WP12), and this RFC only defines how the 35B would adopt it; nothing in §1–§6's acceptance depends on it.

## 4. Phase 1 — decode path

Target: the c≥2 anomaly and single-stream TPOT together. Ordered so each step is independently measurable.

### WP1 — Batch-decode attention and one metadata build per step

**Today:** `attention_decode` (`layer.rs:886-989`) builds a fresh `PrefillPagedPlan` per layer per step (`layer.rs:919`, ~12 `clone_htod`s per call) and calls `attention_decode_via_prefill_hd256_into` (`layer.rs:935`).

**Proposal:**

1. Switch to the compiled batch-decode path. `paged_attention_batch_decode_hd256_into` exists (`ops/qwen35.rs:159`) over FlashInfer's `paged_attention_decode_cuda_hd256` (`csrc/qwen35/paged_attention_hd256.cu:8`) which takes `num_qo_heads`/`num_kv_heads` at runtime; the **split-KV variant is not usable** — its doc comment states it is shaped for Qwen3.5-4B's group of 4 and refuses other geometries (`ops/qwen35.rs:268-270`). Verify during implementation: the host adapter's GQA group check (group 8 ∈ `SUPPORTED_GQA_GROUP_SIZES`, `ops/attention.rs:21`) and that the kernel's `checked_paged_geometry` matches `KvPool`'s page size and layer offsets.
2. Build the batch-decode metadata **once per forward** for all slots: `page_indices`, `page_indptr`, `last_page_len`, `positions`, `request_indices`, `kv_tile_indices`, `kv_chunk_size`, uploaded once; every one of the 10 full-attention layers reads the same arrays and differs only in its `layer` offset. This replaces 10 × 12 H2D with 1 upload per step and is the prerequisite for capture.
3. While there, collapse the 30 GDN layers' two pointer `clone_htod` each (`layer.rs:595-596`) into one pre-built device pointers array allocated at load and updated only at slot (re)bind, not per step.

**Upstream precedent:** vLLM and SGLang both run decode on paged batch-decode kernels with metadata built once per forward and the whole decode captured.

**Gate:** layer 0/3 golden gate at the new path; decode step output matches the current path within the recorded bf16 accumulation bound (bitwise is not expected across kernel switch — record both and state the bound). **Acceptance:** after WP1, re-run the stage timer from §2.1; the step must drop by the attention share, and nsys must show the prefill attention kernel gone from the decode path.

### WP2 — Persistent decode arena

Every per-call `HiddenStates::uninit` / `alloc_uninit` in the step (`moe.rs:58-90` and the equivalents in `layer.rs`) becomes a slice of one arena allocated at engine start for the 8-slot worst case. Shape policy: capture one graph per batch size 1..8 over fixed-shape buffers (vLLM's approach), so no padding rows are added and numerics stay exactly as the eager batched path. KV pool and GDN/PLE state buffers are already persistent; verify `KvPool` never reallocates during decode (it is the capture precondition).

**Gate:** output bitwise identical to the allocation-per-call path in eager mode before capture. **Acceptance:** no `cudaMalloc`/`cudaFree` in the step trace.

### WP3 — Batched PLE and host inputs as graph inputs

`ple_forward` (`layer.rs:424-478`) already gathers and projects every decode slot's rows in one call since #1348, but still runs `ple_block` in a per-slot loop with allocate/copy per slot, and the n-gram row fetch stays on the host (`ngram.rs`, `weights.rs:951-1039`). Two changes:

1. **Batch the block.** Each slot contributes at most `conv_state + 1` rows (9 + 1); eight slots are ≤80 rows. One `ple_block_into` call over the concatenation replaces the per-slot loop and its allocations. PLE is one layer, so no cross-layer state trick is needed.
2. **Make the host fetch a graph input.** The row indices and gathered rows are computed on the host *before* the step is launched — hash in the host thread is fine — and land in a pinned buffer that is copied as the graph's first node. This keeps all host work out of the captured region without needing a GPU hash kernel yet. A GPU-side hash is Phase 4 only if the host path measures as a TTFT/TPOT term; note that since #1349 cold reads are queued with read-around off, and the Flash-Next bring-up records ~15 s for the first pass over 2048 tokens from two striped hard disks (§10).

**Upstream precedent:** vLLM `host_staged_embedding.py` / `ngram_embedding.py` (prefetch during the preceding layer) and SGLang's device-side ngram hash with history resident on device (`kernels/ops/embeddings/qwen4_ngram.py`, `qwen4_short_conv.py` for the state update).

**Acceptance:** PLE stage time at c=8 below 1 ms; per-slot `ple_block` allocations and the host fetch disappear from the capture region.

### WP4 — Capture the 40-layer decode step

Capture one graph per batch size 1..8 for: embedding → 30 GDN layers → 10 full layers (attention via WP1, MoE via existing `moe_prefill` on the arena, PLE via WP3) → head → sampling. The pieces already exist for this: `PrefillPagedPlan::new_preallocated` (`ops/attention.rs:304`) and `update_batch_with_cta_tile_q` (`ops/attention.rs:343`) carry comments that buffer pointers stay stable between updates for graph replay. Attention plan updates and PLE input copies happen **before** `cudaGraphLaunch` as small eager ops that write into the captured pointers.

Eager breaks that remain until Phase 4: QSA selection when the context exceeds the dense range (2051 tokens) — here `qsa_select` (`layer.rs:741-791`) still allocates `[rows, end]` masks and does host `clone_htod`, so long-context decode needs WP11's block-index form to be captured at all; at the baselined 76/600-token prompt lengths the dense path is capture-safe.

**Gate:** graph replay produces shell-identical tokens to eager on the 32-request greedy harness; the golden gate runs with capture on. **Acceptance:** c=1 TPOT ≤ 8 ms, c=8 ≥ 676 tok/s, host step time < 1 ms. If WP1–WP3 alone did not remove the ~230 ms, this is where the attribution from §2.1 decides whether the leftover is kernel or graph-external and it is fixed before declaring the phase done.

## 5. Phase 2 — kernel fusion and fp8 compute

Target: the remaining single-stream kernel time after host overhead is gone (vLLM's 6.9 ms is the floor to chase).

**WP5 — MoE epilogues and shared-expert overlap.** Today `moe_prefill` launches gate_up → silu/mul → down → weighted combine as separate kernels with the intermediate `gate_up`, `activated`, `expert_out` materialized (`moe.rs:85-90`). Fold `silu_mul` into the gate_up epilogue and the weighted combine into the down epilogue; then merge route and route-meta into one kernel. vLLM's MegaMoE runs the shared expert on an auxiliary stream concurrently with the routed experts' router work (`vllm/models/qwen4_exp/nvidia/mega_moe.py`). Note SGLang's dedicated `qwen4_decode.py` is gated to 512 experts / TP4 / sm_100 and is not transferable to this 256-expert shape. **Gate:** MoE block parity gate; **acceptance:** per-step MoE kernel time −30% or better at c=1 and c=8.

**WP6 — Merged projections.** `gdn_project` is four independent GEMMs (`layer.rs:479-494`) and `attention_project` four more (`layer.rs:661-679`). Concatenate rows at load time into one `DeviceMatrix` per fused group — GDN `QKVZ`, GDN `B/A`, QSA `QKV+gate`, QSA indexer `q/k` — and slice the results. This removes 3 hidden reads and 3 launches per projection group per decode step. Upstream vLLM lists exactly these fused groups in `low_latency_gemm.py` and SGLang packs `in_proj_qkvz` in `qwen4_exp.py`. **Gate:** layer 0/3 golden; **acceptance:** kernel count down, TPOT contribution measured.

**WP7 — Native fp8 blockwise MMA and small-batch split-K.** The support doc's "Still open" has the kernel lever: at one token, six to eight active experts run the leg at 0.6–0.8 TB/s against a 1273 GB/s copy probe because most SMs get no tile. Two moves, in order:

1. Keep the e4m3 bank, but compute in fp8 tensor cores per 128×128 block and apply the block scale in the f32 epilogue (standard blockwise fp8), instead of dequantizing to bf16 then bf16 MMA. This doubles effective weight bandwidth/throughput and gives up the current bit-identical-to-bf16-bank property — standard fp8 blockwise accumulation differs from the dequantized bank — so it needs a full 40-layer logits gate and an explicit tolerance, not a bitwise claim.
2. Small-M split-K for 1–8 tokens, with a second reduction stage. This also gives up bit-identity (accumulation order changes); it is only worth it once the gate's tolerance is established.

**Acceptance:** parity gate re-based with tolerance; c=1 MoE leg ≥ 1.5× current; no regression at 4096 tokens.

## 6. Phase 3 — serving

**WP8 — TTFT after #1348: prompt co-scheduling and paged context.** Chunked prefill landed in #1348 at `PREFILL_CHUNK = 2048` (`engine.rs:51`): `step()` runs admit → next chunk → decode (`engine.rs:294-305`), and activation memory follows the chunk. What remains: (1) re-measure TTFT p50/p95 on current main — the table in §1 predates the change; (2) stop serializing prompts: one prompt prefills at a time (`engine.rs:149-153`), so a long prompt delays the next prompt's admission and each chunk precedes that step's decode; pipeline admission and overlap the chunk with the decode batch (green-ctx/SM-partition or merged step as the Qwen3 line explores), or lift the single-prefill restriction; (3) replace the per-slot `MAX_TOKENS` reservation (`engine.rs:45`) with pages handed out as a sequence grows to serve past 32768. **Acceptance:** TTFT p95 at c=8 ≤ 1 s on the same harness; a prompt >32768 tokens serves.

**WP9 — Hybrid prefix cache.** The checkpoint's state is three kinds: paged QSA KV, GDN conv+recurrent state, and PLE conv+history. A prefix cache must checkpoint all three per block boundary; a partial scheme that caches KV only is incorrect for this line (the linear-attention state is request state, not reconstructible from KV). Precedent: SGLang's PLE track targets and vLLM's `MambaSpec`. **Gate:** cached-vs-cold logits equality on the golden harness; **acceptance:** repeated-prompt TTFT p50 near TPOT + setup as in the Qwen3 line's prefix-cache record.

**WP10 — MTP.** The checkpoint ships 1,565 MTP tensors that the contract currently skips. A draft layer reusing the same kernels behind an accept/rollback transaction, as the Qwen3 line's DFlash work already models. **Acceptance:** single-stream output tok/s +1.5× with lossless greedy (tie-flip bound).

## 7. Phase 4 — long context, and multi-card through #1331's EP4 stack

**WP11 — QSA block-index sparse decode.** Today beyond 2051 tokens `qsa_select` (`layer.rs:741-791`) builds an `[rows, end]` additive mask per row and token-level attention over selected tokens. Switch to block-granular selection (top-k indexer blocks passed as an index list, not a dense mask) as FlashInfer's QToken-KvBlock-Sparse/HiSparse do, and batch indexer metadata for all slots once per step. This is also the precondition for capturing long-context decode. Optionally fp8 indexer / fp8 KV once a gate exists (SGLang's Blackwell config uses fp4 KV; too aggressive to adopt blind).

**WP12 — Multi-card is #1331's EP4/DP4 stack, not a parallel design here.** The multi-card direction for this architecture is already being brought up elsewhere: issue #1331 (open; 1 of 6 validation boxes checked at 2026-12-28) proposes BF16 prefill and decode of the frozen Flash-Next checkpoint on four NVLink-connected **H20-3e** GPUs (SM90, 78 SMs each) as **attention DP4 + MoE EP4** inside `pegainfer-qwen4` — each rank runs attention for its local sequences and hosts **128 of the 512 routed experts** per layer, with the free-running step keeping scheduling (#1116) independent of the DeepEP transport (#1107). It sits under slice C (#1128), whose row decision puts Flash-Next EP on the **Hopper (H200)** row via DeepEP: H20-class sm_90 is acceptable only as an unlisted development/validation platform whose numbers are labelled H20 and never substituted for the H200 row; the L20 row is deferred (EP4 of Flash-Next would be ~60 GB of experts per rank against ~45 GB usable, DeepEP cannot run on PCIe sm_89, and the 102.4 GB pinned BF16 n-gram table is the first host blocker), and the 48 GB L20 target for this line is explicitly **this 35B FP8 single-card sibling** (#1301).

So Phase 4's multi-card item is an **adoption plan, not a second implementation**: the 35B EP4 path must reuse #1331's transport/scheduler/free-running stack and add only what this checkpoint changes. `SplitModel`'s contiguous-layer split with host staging (`split.rs:124-125`, `split.rs:321-345`) remains the only multi-card mode until then.

**#1331 validated so far:** one shared NCCL LSA domain across four ranks, each expert owned by exactly one rank, and DeepEP dispatch/combine at **hidden 2560, top-10**. **Still open in #1331:** a sharded MoE layer against its unsharded BF16 reference on identical inputs and routing (skewed routing, unused experts, a rank receiving expert work with no local requests); collective ordering including idle ranks, with logits and greedy continuations compared against `SplitModel`; a relaunch budget check before any weight upload (GPU **and** pinned host memory, 10,240-wide residual stream, pinning capacity for the 102.4 GB n-gram table) with one pass and one rejection; publishing launch commands, expert backend, tested `(ep, max_token, concurrency)`, peak GPU per rank, peak host RSS and the n-gram sharing layout with pinned bytes per rank; and HTTP correctness plus TTFT/TPOT/throughput against a pinned vLLM version on the same node.

**What the 35B changes on top of that stack** (gaps to close, not commitments):

| Item | #1331 validates (Flash-Next) | 35B-A3B-FP8 | Delta to close |
| --- | --- | --- | --- |
| Checkpoint / expert storage | frozen Flash-Next BF16, 48 layers (36 GDN + 12 full), 512 experts top-10 | 40 layers (30 GDN + 10 full), 256 experts top-8, **fp8** routed experts with per-128×128 block scales | the per-rank expert GEMM is the grouped fp8 kernel, not a bf16 stack; the loader must build the fused gate/up/down bank **per rank over its 64 experts** with the block-scale grids, not all 256 |
| EP geometry | 512 experts → 128/rank at EP4; DeepEP validated at hidden 2560 / top-10 | 256 experts → 64/rank at EP4; hidden 2048 / top-8 | DeepEP needs a 2048-hidden, top-8 configuration (per #1128 an EP width is a config header plus a thin `.cu`; hidden and top-k changes in the shim are unverified) |
| Residual stream / budget | hidden 2560, stream 10240; #1128's 4× activation reserve term is stated for that width | hidden 2048, stream 8192 | redo the `(ep, max_token)` budget arithmetic for the narrower stream; memory fits more easily (64 experts/rank ≈ 7.5 GiB experts + replicated non-expert on a 48 GB card), transport decides |
| Attention | GQA 12; Flash-Next has **no** compiled batch-decode (group 12 unsupported), so decode stays on the prefill kernel | GQA 8, in `SUPPORTED_GQA_GROUP_SIZES` | the 35B should enter EP4 already on WP1's batch-decode path; attention DP4 also has to shard GDN conv/recurrent state and PLE state per rank-local slot |
| n-gram table | 102.4 GB BF16, pinned host memory, first-order blocker; per-node vs per-rank layout decides 102 GB vs one copy per rank (#1128's figure: 8×102 GB across an EP8 node) | 20.5 GB fp8, host mmap today (not pinned) | same per-node/per-rank question at a fifth of the bytes; if a later deployment pins it the #1128 host-RAM gate and its refusal must count it, and the 35B's fp8 table is already the fallback #1128 names for the host tier |
| Platform / transport | 4×H20-3e NVLink, one LSA domain; DeepEP needs NVLink + sm_90 TMA PTX | current target cards are PCIe (L20 sm_89, 6000D sm_120) | DeepEP cannot serve the PCIe cards; #1128 records the PCIe replicate-and-reduce path (#1107) at ~47 MB and ~1.9 ms per layer at ~2300 rows over gen4, and it is not bitwise against the Hopper path. A 35B EP4 on L20 would be transport-bound, not memory-bound |
| Envelope gates | the #1331/#1128 gate list above | adopt it wholesale, with WP1–WP10's single-card path as the unsharded comparison baseline | any future 35B EP4 work repeats #1331's list: sharded-vs-unsharded layer, collective order incl. idle ranks, logits/greedy vs `SplitModel`, pre-load refusal in both directions, published envelope, and HTTP zero-failure with TTFT/TPOT/throughput against a pinned vLLM on the same node |

## 8. Sequencing, dependencies and expected effect

| Phase | Item | Depends on | Expected effect | Gate |
| --- | --- | --- | --- | --- |
| 1 | WP1 batch-decode + metadata | attribution §2.1 | c≥2 anomaly's host share removed; split/vs-prefill kernel difference | layer 0/3 golden, stage timer |
| 1 | WP2 arena | — | no allocator in step | bitwise eager equality |
| 1 | WP3 batched PLE block + graph inputs | WP2 | per-slot block loop and host fetch out of capture | PLE stage < 1 ms |
| 1 | WP4 graph capture | WP1–WP3 | c=1 TPOT ≤ 8 ms; c=8 ≥ 676 tok/s | greedy-equivalence + golden with capture |
| 2 | WP5 MoE fusion | WP4 (measure) | fewer launches, −30% MoE time | parity gate |
| 2 | WP6 projection merge | WP4 | fewer launches/reads | golden |
| 2 | WP7 fp8 blockwise + split-K | full 40-layer logits gate + tolerance | c=1 MoE ≥ 1.5×; tolerance gate | new tolerance gate |
| 3 | WP8 TTFT after #1348: prompt co-scheduling + paged context | WP4; re-measured baseline | TTFT p95 ≤ 1 s at c=8; >32768 prompt serves | serving harness |
| 3 | WP9 prefix cache | WP8 | repeated-prompt TTFT | cached-vs-cold logits |
| 3 | WP10 MTP | WP4 | single-stream +1.5× | lossless greedy gate |
| 4 | WP11 block-index QSA | WP4 | long-context capture | golden at >2051 tokens |
| 4 | WP12 35B on #1331's EP4/DP4 stack | #1331 EP4/DP4 landed; #1128 slice-C gates; #1116 scheduler; #1107 transport; WP4 | multi-card for the 35B without a second design; memory fits 4×48 GB, NVLink transport is the deciding factor | #1331's gate list re-run on the 35B geometry (sharded-vs-unsharded MoE, collective order incl. idle ranks, logits vs `SplitModel`, pre-load refusal, published envelope, pinned-vLLM HTTP comparison) |

## 9. Measurement protocol

- Reuse the support doc's harness verbatim (32 requests, greedy, `ignore_eos`, exactly 128 output tokens, seed 512, same prompts both arms, TTFT = request start to first streamed token, TPOT = (latency − TTFT)/(completion − 1), p50/p95 over 32), and keep vLLM 0.34 natively on the same weights as the comparison arm.
- Any claim about a stage needs a stage timer or an nsys row before a code change. The §2.1 table is the checklist of discriminators; do not ship "probably" fixes.
- Every phase reports c=1, c=2, c=4, c=8 at 76- and 600-token prompts; a change that improves c=8 but regresses c=1 (or vice versa) is not accepted without the trade stated.
- Record resident GiB after load and at the 8-slot peak; on the 48 GB RTX 6000 Ada 8 slots sit at 44.5 GiB before the first request (support doc), and that is the budget the arena and prefix-cache state must fit inside. The L20 itself is still unmeasured.
- The §1 table predates #1348; every TTFT claim must state whether it was measured before or after chunked prefill, and the baseline must be re-taken on current main before WP8's acceptance is judged.

## 10. Risks and open questions

1. **Attribution could contradict the plan.** If nsys shows the ~230 ms is inside a single kernel (e.g. H2 prefill attention at batch>1) rather than host/API time, WP1 is still the right change but Phase 1's expected ordering moves: kernel-level fix first. The §2.1 decision rule is written for this.
2. **Graph capture and KV/state pointer stability.** The KV pool, GDN conv/recurrent buffers and PLE state must be fixed addresses for the life of the graph. Confirm no `KvPool` growth or slot-state reallocation happens on admit; if admission currently reallocates, that changes before WP4.
3. **PLE host reads are a cold-start risk.** Since #1349 the mapped 20.5 GB table queues its cold reads with read-around off, and the Flash-Next bring-up records ~15 s for the first pass over 2048 tokens from two striped hard disks, against a frontend watchdog that stops the engine when one step passes 30 s. If a cold step hits that bound, the table needs an SSD/pinning or read-ahead policy (or a larger chunk of pre-touch before serving); a GPU hash kernel does not fix host I/O. Measure before WP3 commits to a pinned-copy design.
4. **Numerics drift from WP7.** Dropping the "bit-identical to a dequantized bank" guarantee is a real loss of a strong property; it is only justified after a full 40-layer logits gate gives a credible tolerance. If the full gate shows the fp8 path exceeds a tolerable bound, WP7 stops at alignment with the dequantized bank and split-K is reconsidered.
5. **48 GB L20 headroom is still unmeasured.** A 6000 Ada serves 8 slots at 44.5 GiB before the first request with chunked prefill, but the L20 itself is untested; the arena adds fixed buffers and the prefix cache adds per-block state, so measure before claiming L20.
6. **SGLang's Qwen4-specific shortcuts are gated.** Its 512-expert decode module and Blackwell fp4-KV defaults do not apply to this card/model; only its fusion patterns and PLE/ngram kernel ideas transfer, and each needs its own parity gate here.
7. **EP4/DP4 is an adjacent issue, not a certainty for this line.** #1331 stands at 1 of 6 boxes on H20 SM90; its parent #1128 puts the matrix row on H200 and explicitly defers the L20 row to this single-card 35B sibling, and DeepEP transport needs NVLink plus sm_90 TMA PTX, so it does not run on the PCIe cards this line currently targets. If #1331 stalls, or H20 numbers do not transfer to the H200 row, the 35B inherits no multi-card transport: the PCIe alternative is slower (~1.9 ms/layer at ~2300 rows) and not bitwise. Single-card acceptance in §3 must therefore never be traded against an EP4 dependency, and WP12 stays an adoption plan until #1331's checklist closes.

## 11. Alternatives considered

- **MXFP8 requantization at load + one persistent MegaMoE kernel (vLLM's approach).** Strongest per-MoE-layer ceiling, but it replaces the loader's bank layout and the whole routed path at once, on a line whose fp8 numerics are only gated at layers 0/3. Deferred behind WP5/WP7; the epilogue fusion and scale handling are compatible with it later.
- **Keep prefill-kernel decode for single stream, only capture the graph.** Rejected: capture requires stable metadata anyway (WP1's plan arrays), and the batch-decode kernel already exists; carrying a known-unsuitable kernel under a graph buys nothing.
- **Layer split → pipeline parallel first.** Rejected as first step: the single-card gap is 2.3× and the c≥2 gap is 23×; both close on one card, and EP (WP12) is the multi-card shape the expert layout wants — brought up under #1331 for Flash-Next rather than forked here.
- **Patch PLE history first because the doc blamed it.** Rejected: §2.1 shows the history is ≤10 rows per slot; fixing it would not move the number.

## 12. References

- `docs/models/qwen4/support-qwen4-35b-a3b-fp8.md` — baseline numbers, tiles, verification, "Still open".
- `docs/models/qwen4/bring-up.md` — Flash-Next line, bring-up Still open table.
- PR #1301 / issue #1300 — merged implementation and the open full-checkpoint/gate items.
- #1348 (chunked prefill, 2048-token chunks), #1349 (queued n-gram cold reads, read-around off), #1350 (skip clearing buffers a kernel fills) — qwen4 changes landed after the baseline; §2.3 and §4's line references are against this main.
- Issue #1331 — Flash-Next BF16 prefill/decode with attention DP4 + MoE EP4 on 4×H20-3e (SM90), each rank hosting 128 of 512 experts, validation checklist (1 of 6 checked at 2026-12-28); parent slice C #1128 (Hopper H200 row via DeepEP; L20 row deferred to this 35B single-card sibling); scheduler #1116; transport and expert GEMM #1107; free-running discipline `docs/models/glm52/free-running-dp.md`.
- `pegainfer-qwen4/src/{engine,model,layer,moe,ngram,weights}.rs`, `pegainfer-qwen4/src/model/split.rs`.
- `pegainfer-kernels/src/ops/{attention,qwen35,qwen4}.rs`, `pegainfer-kernels/csrc/qwen4/qwen4_moe_grouped_fp8.cu`.
- Upstream, read at main on 2026-12: `vllm/models/qwen4_exp/nvidia/{model,mega_moe,low_latency_gemm,host_staged_embedding,ngram_embedding,ple_layer,qsa,qsa_flashinfer,qsa_hisparse}.py`; `sglang/python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/layers/moe/qwen4_decode.py`, `python/sglang/kernels/ops/{embeddings/qwen4_ngram,elementwise/qwen4_gate,mamba/qwen4_short_conv}.py`, `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`.
