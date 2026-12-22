# Qwen3-4B prefix cache

**TL;DR**: Prefix caching is on by default for Qwen3-4B. Full-block token-hash matching via the vendored kvbm radix tree, wired at the executor level. Repeated ~1900-token prompt: TTFT 141.8ms → 16.3ms p50 (8.7×); warm TTFT ≈ 1 decode TPOT (11.4ms) + ~5ms request-setup/eager-launch overhead. Accuracy gated by `hf_golden_gate` cached-replay surfaces (warm deltas at the cold bf16 floor).

Last touched: 2026-12

## How it works

- `Qwen3Executor::execute_prefill`/`execute_unified` call `RequestKv::match_and_add_prefix` before scheduling. Matched blocks advance `prefill_position`/`kv_position`; only the uncached suffix is forwarded (`PrefillStepItem::as_slice()` skips `cached_tokens`).
- Matching is full-block only (block = 16 tokens), keyed on kvbm `SequenceHash` (positional lineage hash of token content). Partial tail blocks never match.
- **Full-block cap**: `SchedulableSequence::match_and_add_prefix` caps matches at `(num_input_tokens - 1) / block_size` — a fully-cached prompt still recomputes ≥ 1 token (vLLM does the same). Without the cap the schedule/apply state machine deadlocks: prefill is "complete" with no forward pass to emit the first token, and the dangling-block count is wrong.
- **Echo requests skip matching** — prompt logprobs need every position forwarded.
- **LoRA-scoped**: the active adapter name is folded into the block-hash chain as a salt (`compute_salt_hash`, upstream router-parity recipe), so KV computed under one adapter (or the base model) never matches a request running under another. Same tokens + same adapter still share.
- Eviction safety: matched blocks are held as `ImmutableBlock` (strong Arc) in the sequence's assignments for the request lifetime; the inactive-pool LRU cannot reclaim them mid-request.
- **Pages are counted by reference, not by physical block.** N views holding the same cached prefix each list those page ids again, so anything sized off the pool's *physical* block count under-allocates under sharing — admission won't catch it, it also charges physical blocks. `BatchDecodeBuffers::page_indices_d` hit exactly this (#403 fault 1: cudarc copy assert → dead worker → wedged engine; deterministic with N concurrent same-prompt requests once the prefix is sealed). It is now sized for `max_batch × full-context views` and `sync_paged_meta` fails loud instead of tripping the assert. Any future consumer of concatenated per-request page lists must use the by-reference bound.
- Toggle: `Qwen3Executor::set_prefix_cache_enabled(false)` — used by tests that need cold determinism; there is no server flag.

## With speculative decoding (DFlash / DSpark)

A prefix hit skips the forward that produces the drafter's target hidden rows. DFlash instead stores the **draft K/V** in a paged pool indexed by the target KV's block IDs; the target radix cache's block lifetime covers it, and the draft attention reads those pages in place.

- **Pool:** per draft layer, K and V are `[kv_dim, (total_blocks + max_decode_batch) × 16]` bf16, addressed by `page_indices[position / 16] * 16 + position % 16`. Draft K/V is 20,480 B/token on Qwen3-4B (5 layers × 2 × 1024 × 2), ~14% of target KV; on the L20 profile (8,556 pool blocks) the pool is ~2.8 GB plus one in-fill page per decode slot. The pool is allocated whenever a drafter is loaded — it is the drafter's only K/V store; `--no-prefix-cache` still allocates it and only skips target-prefix matching/registration.
- **Materialize:** immediately after target prefill/verify, before the block can be matched, the lane fuses the captured target rows once (`fc + hidden_norm`), does per-layer K/V + K norm + RoPE at the absolute positions, and scatters the rows into the paged slots. Gated/plain verify also materializes. Every registered block therefore has all of its rows forwarded; kvbm stages a block completed by the verify's sampled bonus and registers it only after the next forward.
- **Tags:** the executor keeps one `Option<SequenceHash>` per target block, set after the block is registered and its rows were materialized. The tag pass holds a per-request cursor over the assigned block list (`RequestKv::assigned_block_hashes_from`), so a step tags only the blocks it just registered instead of re-walking the prefix. A prefix match whose blocks are not tagged for the same content (a logprob request that never captured, or a reused block) keeps the target KV hit but plain-decodes; it never reads uninitialized draft K/V.
- **Restore:** a prefix match hands the matched page IDs to the executor, which checks the tags; the lane adopts that page list and the draft attention reads the pool in place — no gather, no dense mirror. There is no capture hash table, no prefix projection, and no first-round rebuild. The suffix prefill materializes only its own rows.
- **Lifetime:** the draft pool uses the target block IDs, so target refcount/eviction reclaims both and block reuse overwrites the draft rows. The reservation covers the paged pool only (20,480 B/token); requests own just a host-side page list, so the shared-prefix admission ceiling no longer binds.
- **Scope:** DFlash/DSpark only. EAGLE-3 has no prefix-restorable draft state yet and keeps `spec-on ⇒ APC off`.
- **Batch:** the step decision is all-or-nothing; a refused request plain-decodes the batch. The paged design has no per-request mirror, so admission no longer binds; the manual 64-request shared-prefix gate passes on this branch (see the RTX 6000D run record below, and `dflash-speculative-decoding.md` § GPU memory budget for the base/head memory and latency comparison).
- **Routing:** an eligible request must capture its target hidden in a dedicated prefill; the fused (unified) forward captures nothing, so a request that took it would never become draft-ready and its drafter would silently no-op forever. `build_next_plan` routes these with a deliberately loose superset, and `execute_unified` now fails closed if a capture-eligible request still arrives (the same check covers EAGLE-3, whose own prefill eligibility is narrower still).
- **Cost:** materialize and the draft round each scatter the new rows (one launch per K/V pair set), and the draft round now also runs one paged non-causal attention per layer; the old per-request restore gather is gone.

The warm-hit gate is `dflash_warm_prefix_keeps_drafting` in `tests/dflash_speculative_gate.rs`: cold fill, plain baseline, then a warm request that must hit the prefix, stay lossless up to bf16 ties, and keep the cold accept rate.

**L20 run record** (2026-11, Qwen3-4B, `deepseek-ai/dflash_qwen3_4b_block7`, release): the warm gate reports **4 draft rounds / 27 accepted on both the cold and warm requests**; the prefill-only-turn gate warms the prefix and drafts; the exact-boundary gate matches one block short and drafts; the untagged-prefix gate keeps its KV hit and plain-decodes; the finish gate passes; the lever gate (`MAX_BATCH=1`, `MAX_DRAFTS=4/2`, `MAX_BATCH=3`) passes with the gated and trimmed rows. The full gate file is 12 passed / 2 ignored (168.80 s before the row-copy kernel pass, 175.23 s after); the manual 64-request shared-prefix gate is 64/64 KV hits and 2 → 130 drafts (8.08 s before, 8.27 s after).

**RTX 6000D run record** (2026-12-17, Qwen3-4B target, `deepseek-ai/dflash_qwen3_4b_block7` full-context draft + `mgoin/Qwen3-4B-speculator.dflash2` native DFlash2 draft, release, sm_120, CUDA 12.9): the full gate file with `--include-ignored` is **14 passed / 0 failed** in 265.25 s. Native DFlash2 (window 2048, block 8) is lossless in single/heterogeneous/long-window (2080-token prompt crossing the window) with `rounds=19/37/15`, `proposed=126/218/100`, `accepted=44/95/15`. The manual 64-request gate restores 64/64 and drafts 2 → 130 (test time base 8.55/8.82 s, head 8.64/8.67 s). `pegainfer-kernels --test draft_kv` is 5 passed on that run (4 after the gather removal) and `pegainfer-qwen3 --lib dflash` is 13 passed.

Re-ran the same gate file on 2026-12-19 after the review-follow-up refactor (one batch scatter per layer, budget-plumbing removal, gather removal): **14 passed / 0 failed** in 253.86 s, with the same native-DFlash2 losslessness and 64-request results; `pegainfer-kernels --test draft_kv` is 4 passed, `--test dflash2_attention` 2 passed, and `pegainfer-qwen3 --lib` 134 passed.

After reserving `VerifyGraphBuffers` in `fixed_bytes` (~849 MiB, margin 2,101 → 2,950 MiB), re-ran on 2026-12-22: **14 passed / 0 failed** in 244.60 s (`draft_kv` 4, `dflash2_attention` 2, `qwen3 --lib` 135); the 64-request gate peaks at **72,165 MiB**, inside the 72,284 MiB 0.85 budget (it was 732 MiB over before the reservation).

Warm TTFT with the drafter on, drained stream, one ~2100-token prompt repeated 12 times on the same L20: **spec-on 16.59 ms p50 (p95 16.67, max 18.22) vs spec-off 16.75 ms p50 (p95 16.94)**; cold 176.2 / 173.4 ms. In that (pre-paged) design a warm hit paid the gather (~2 µs of launches plus ~40 MB of row copies) instead of the stage-1 4–6 ms rebuild, so enabling the drafter did not move warm TTFT; the paged branch reads the pages in place, so that gather is gone (TTFT not re-measured on the paged branch).

## Numbers (RTX 5090, 2026-06, drained-stream measurement)

| Metric | p50 | p99 |
|---|---|---|
| cold TTFT (unique ~1900-token prompts) | 141.8ms | 205.8ms |
| warm TTFT (repeated prompt) | 16.3ms | 16.7ms |
| decode TPOT (bs=1) | 11.4ms | — |

Warm TTFT theory: the suffix is 1..16 tokens (cap + prompt length mod 16), and at 4B the forward is weight-bandwidth bound, so GPU time ≈ one decode step. The ~5.4ms gap over TPOT decomposes (measured by varying one factor at a time):

| Component | Cost | How isolated |
|---|---|---|
| tokenize ~1900-token prompt | ~2.9ms | warm TTFT − cold 16-token-prompt TTFT (16.8 − 13.9); HF tokenizers on the same string measures 3.2ms standalone, so radix match + block-table H2D inside this bucket are sub-ms |
| request setup (HTTP parse, admission, FlashInfer prefill-plan build, sampling readback, SSE) | ~1.7ms | cold 16-token-prompt TTFT − graph TPOT − eager-launch share |
| eager per-layer launches (suffix prefill is not graph-captured) | ~0.8ms | eager-decode TPOT (`--cuda-graph=false`) 12.18ms − graph TPOT 11.40ms |

Tokenization is the single largest term — for cached long prompts the CPU tokenizer costs more than everything the scheduler and kernels add on top of the forward pass. So the next lever for warm TTFT is the tokenizer, not the GPU path; graph-capturing the suffix prefill only buys ~0.8ms.

Supporting measurements behind the decomposition (all drained-stream, n=20, same session):

| Measurement | p50 |
|---|---|
| TTFT, 1-token prompt, cold | 13.4ms |
| TTFT, 16-token prompt, cold | 13.9ms |
| TTFT, ~1900-token prompt, warm | 16.8ms |
| TPOT, graph decode | 11.40ms |
| TPOT, eager decode (`--cuda-graph=false`) | 12.18ms |
| tokenize 1500-word prompt standalone (HF `tokenizers`, 1502 tokens) | 3.2ms |

Negative result: registering 40 extra unique ~1900-token prompts did not move warm TTFT p50 at all — radix-tree matching cost is flat at this registry scale (~5k blocks), so don't reach for match-cost optimizations without first reproducing a regression.

## Pitfalls

- **RoPE scalar-path corruption (fixed on this branch).** `prefill_attention_paged_into` had a `batch_size == 1` fast path that used a scalar `start_pos` (always 0 from the qwen3 call site) instead of the plan's per-token positions array. Cold runs were unaffected (start really is 0); warm bs=1 prefills rotated the suffix K/Q from position 0 and scattered the mis-rotated K into KV pages — decode drift up to 3.3 nat in `hf_golden_gate` cached replay. The scalar branch and its dead kernel wrapper (`prefill_qk_norm_rope_only_cuda`) are deleted; all callers go through the positions array, which is bit-identical for cold runs (both C entry points launched the same kernel). Lesson: a "fast path" that duplicates position logic is a fork that only breaks when positions stop being trivial.
- **TTFT measurement: drain the stream.** The server has no abort-on-disconnect — a client that hangs up after the first token leaves the request decoding its remaining tokens, and the *next* request's prefill contends with that zombie decode. Early-disconnect measurement inflated warm TTFT 16.3 → 25.5ms p50. Always read SSE to `[DONE]` between samples.
- **Cache-off runs do not seed later warm replays.** Blocks are still registered while a request executes, but request teardown marks their canonical primaries reset-on-release. Re-enabling the cache therefore starts cold and tests must seed retained blocks explicitly before asserting a warm hit.

## Tests

- `pegainfer-qwen3/tests/prefix_cache.rs` — behavioral contract: exact cached-token counts (3-block hit + tail recompute, extension match, full-block cap edge), mixed cold+warm batch in one plan, unified prefill+decode path, warm-vs-cold logit bounds (regret + mean, golden-gate methodology).
- `pegainfer-qwen3/tests/hf_golden_gate.rs` — cached-replay surfaces (sequential bs=1 eager, batched eager, batched cuda-graph) vs the HF golden: warm mean 0.0316 / p99 0.1215 vs cold floor 0.0317 / 0.1196.

```bash
PEGAINFER_TEST_MODEL_PATH=/data/models/Qwen3-4B cargo test --release -p pegainfer-qwen3 --test prefix_cache
PEGAINFER_TEST_MODEL_PATH=/data/models/Qwen3-4B cargo test --release -p pegainfer-qwen3 --test hf_golden_gate
```

## Next

- Abort-on-disconnect filed as #215 (zombie decode wastes GPU and pollutes TTFT measurement).
- ~~Paged draft attention~~ **landed**: the drafter now reads the paged pool directly; the per-request dense mirror, its copies, and the restore gather are gone. Remaining: a preallocated/updated draft plan instead of a per-step rebuild.
- Other model lines: EAGLE-3 has no prefix-restorable draft state (spec-on keeps APC off); DFlash2's selector/conv boundary state and Qwen3.5's positional GDR recurrent state each need their own design. Qwen3.5-4B adoption: the executor wiring pattern transfers, but cached reuse needs the recurrent state snapshot, not just KV pages.
