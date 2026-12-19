# DFlash Speculative Decoding (Qwen3-4B)

**TL;DR:** Qwen3-4B gains DFlash speculative decoding behind `--dflash-draft-model-path`. Speculative decode is modelled as an **optimistic transaction**: the DFlash drafter proposes K tokens, one target "verify" forward over the K+1 span verifies them, and we commit the accepted prefix plus a correction or bonus token (rolling back the rest of the speculative KV). Greedy decode is **lossless up to bf16 numerical tie-flips** — the same non-determinism that already affects plain greedy decode at genuine bifurcation points; lm-eval gsm8k strict-match is identical with spec on vs off. Measured single-stream decode A/B: **1.82× on RTX 5070 Ti** (93.4 → 170.0 tok/s), **1.56× on RTX 5090** (168.9 → 263.2 tok/s). The drafter's out-of-pool footprint (weights + lane scratch + in-fill pages) is reserved during memory profiling so the KV pool shrinks to fit instead of OOMing under load, and requests landing in the draft's final in-fill block are rejected cleanly at admission rather than crashing mid-prefill. **Concurrent throughput is now competitive after batching the draft forward.** The draft used to run a per-request **serial** `for` loop — launch-bound (a skip-attention A/B showed attention compute <2%, so 24.8 ms/step at batch 16 was almost all kernel-launch overhead), which inverted the single-stream win (c16 −59%). Batching the dense ops into one N×block pass drops draft@batch16 to **5.6 ms** and lifts 5090 greedy throughput to **c8 1346 / c16 1868 tok/s — both now beating vLLM's 1240 / 1846**. The single-stream gap is now closed by a **piecewise CUDA Graph** over the verify forward: 5090 greedy **c1 237 → 274 tok/s (+16%), matching vLLM dflash (278)**; c8 1346 → 1525 and c16 ≈ flat (no regression, both still ≥ vLLM's 1240 / 1846). Under greedy dflash the spec path ran with no CUDA Graph at all (the base-decode graph never fires), so nsys saw 1296 ms of GPU-idle launch gap — **~84% from dense-op kernel launches** (GEMM alone 48%), only 8% from attention. Capturing the *whole* forward fails: FlashInfer's paged-prefill attention freezes its KV-iteration count at capture time, so a captured attention under-reads the growing verify KV and corrupts tokens past ~60. The fix is **piecewise** — capture the dense ops (embedding, RMSNorm, every GEMM, SwiGLU, residual adds) into per-segment graphs and replay them, keeping **attention eager**. Accept is *not* the gap (9.1% vs vLLM's 8.85%, same drafter). **Prefix caching stays on** via a paged draft KV pool addressed by the target's block IDs, so a warm hit reads the matched draft pages in place — no per-request mirror and no gather. Draft-side piecewise graph is the tracked next step. Native DFlash2 adds conditional sampled proposals with probability-ratio verification; draft and context K/V are projected into lane staging and scattered into the paged draft pool. See Performance § for the A/B tables.

Last touched: 2026-12

## The abstraction: speculative decode = optimistic transaction

The draft heads share the target forward and KV transaction. Acceptance uses either token matching for deterministic proposals or probability ratios for sampled proposals.

The DFlash lane uses independent argmax for plain DFlash, the Markov head for DSpark, and learned top-16 pair scoring for DFlash2. Native Speculators DFlash2 adds block-local convolutions and an anchor-based attention window. The supported `mgoin/Qwen3-4B-speculator.dflash2` checkpoint shares its embedding and LM head with the matching Qwen3-4B target, so those duplicate checkpoint tensors are not loaded. Greedy requests retain the selected argmax path. Sampled requests draw from the selector scores and retain each chosen predecessor's top-16 distribution on the worker lane for verification. The legacy performance tables use the original DFlash checkpoints; the historical DFlash2 comparison below identifies its native checkpoint and pre-rebase source revisions.

1. **Propose** — a method-specific drafter emits K candidate tokens.
2. **Verify** — the target model runs ONE prefill-style forward over the K+1 span `[current_token, draft_1, …, draft_K]` and produces logits for every position.
3. **Accept** — deterministic proposals use `accept_prefix_match` against the target argmax or sampled tokens. Sampled DFlash2 proposals use `min(1, p(x)/q(x))`; the first rejection draws a correction from normalized `(p-q)+`, and a fully accepted span draws a target bonus. Both paths return an accepted prefix plus one target token, subject to the output budget and stop policy.
4. **Commit / roll back** — accepted tokens' KV is committed (`apply_speculative`); the unused tail of the speculative reservation is LIFO-dropped (`revert_schedule`).

The draft↔verify boundary is a **pure token span**. Hidden states never cross it — they stay inside the proposer (`dflash.rs` / `dflash_lane.rs`). This is what lets the shared core (`speculative.rs`: plans and results; `executor/spec.rs`: commit and rollback) be method-agnostic. The original decision was to **defer the proposer trait** until a second method could inform its shape: a trait with one impl is premature. Sampled DFlash2 keeps its sparse proposal probabilities in the worker lane as well; the shared plans still carry token spans.

Shared core lives in `pegainfer-qwen3/src/speculative.rs`; the transaction wiring is in `pegainfer-qwen3/src/executor/spec.rs`; the KV transaction primitives (`schedule_speculative` / `apply_speculative` / `speculative_view` / `revert_schedule`) are in `pegainfer-kv-cache/src/pool.rs` delegating to kvbm `scheduled.rs`.

## Sampled DFlash2

The proposal uses a temperature softmax over the 16 scored successors of the token actually chosen at the previous position. Target temperature/top-k/top-p/min-p retain the ordinary sampler's filtering semantics. Candidate IDs and probabilities stay in the worker lane until verification consumes that round; no full-vocabulary proposal buffer is allocated. The existing target probability arena is reused for acceptance and residual sampling. Greedy DFlash2, plain DFlash and DSpark retain their existing acceptance paths. Probability-ratio verification preserves the target distribution; it does not guarantee higher acceptance or throughput than deterministic proposals.

Sampled DFlash2 proposal rounds mix request seeds with the generated-token position, with separate proposal and verification streams. Fixed-seed replay is within the same implementation and execution conditions; speculative and plain sampling need not produce the same token sequence for the same seed. The sampled distribution gate lives in `tests/dflash_sampled_equivalence.rs`; select the native checkpoint through `PEGAINFER_DFLASH_TEST_MODEL_PATH`. The native case starts one draft block before its attention-window boundary and generates through it under all four sampling configurations; every prompt must produce drafts. The separate `dflash2_attention` kernel test checks the anchor-based mask itself.

## Key invariant: readiness comes from prefill capture, not a handshake

Speculative-on **keeps prefix caching on** (DFlash/DSpark): the drafter's K/V lives in a paged pool indexed by the target KV's block IDs, and the draft attention reads those pages directly. The lane materializes draft K/V immediately after target prefill/verify (`fc + hidden_norm`, per-layer K/V + K norm + RoPE) by scattering the rows into the target page slots; the executor tags each registered block with its content hash and restores a prefix only when every matched block carries the same tag. A missing tag (a request that never captured, e.g. logprobs) keeps the target KV hit but plain-decodes rather than reading stale draft K/V. There is no capture cache, no prefix projection, no first-round rebuild, and **no per-request dense mirror**: a restored request adopts the matched page list and the attention reads the pool in place. The pool shares the target block lifetime/refcount. The pool is allocated whenever a drafter is loaded — `--no-prefix-cache` still needs it as the drafter's only K/V store; it only skips target-prefix matching and registration. EAGLE-3 still has no prefix-restorable draft state and keeps `spec-on ⇒ APC off`. See `prefix-cache.md` for the joint-cache mechanics.

Draft-seed alignment: after a verify accepting `m` drafts, the committed span positions with *known* hidden states are `[current_token, draft_1..draft_m]` = `m+1` rows. The next current_token (`target_argmax[m]`) is freshly predicted and its hidden was never forwarded — exactly like the post-prefill first token. `record_verify_dflash_context` materializes `accepted_tokens.len()` (= `m+1`) context rows at `committed_len` and advances it by the same. This is the subtlest part of the feature; it is defended by crash-early assert (source/destination range, page coverage, pool range) checks.

## Losslessness: lossless up to bf16 ties

The greedy oracle is "spec-on equals spec-off token-for-token". In practice the two diverge only at genuine bifurcation points, and only because of bf16 numerical noise — **not** a logic bug. Evidence:

- The verify forward runs the target over a whole batch of spans while the baseline decodes one row at a time. The GEMM algorithm depends on the row count (the cuBLASLt winner `gemm_lt_tune` times per process up to 32 rows, cublasGemmEx above), and the logits are bf16, so where two tokens sit within one bf16 step at the logit's magnitude the two forwards round to opposite winners. On one RTX 6000 Ada card, after `def fibonacci(n):\n    if n` the fp32 gap between ` <=` and ` ==` is 0.135, about one step at logit 25 (one step = 0.125); swapping only the algorithm of one 8 row projection moved a prefill of that context to a gap of zero, one or two steps.
- Multi-token acceptance (runs observed up to 11 tokens) is **bit-identical** to baseline at every non-tie position — proving the span-position-≥1 path is correct.
- Re-running flips **different** prompts each time (non-deterministic ⇒ bf16, not a deterministic logic error); one observed flip had regret 0.000 (an exact tie).
- The spec pick is the argmax of the forward that committed it, and the baseline's pick is that forward's runner up.

### The losslessness gate (`tests/dflash_speculative_gate.rs`)

The gate runs a baseline (spec off, logprobs on) and a spec engine on the same prompts. At the first token where they diverge it reads, from the executor's commit trace (`COMMIT_TRACE_TARGET`, trace level, recorded only once a test installs the capture logger), the top two tokens and logits of the forward row that committed the spec token. The spec token must be that row's argmax and the baseline token its runner up, and the two forwards' margins between the two tokens may differ by at most `TIE_STEPS = 6` bf16 steps at the logit's magnitude ⇒ benign tie flip (pass); anything else ⇒ real bug (fail). The band comes from a measured noise floor: over 3769 positions where both runs agreed, across every lever configuration of the DFlash and EAGLE-3 gates, the committing forward and the decode forward put the same two tokens at margins at most 5 steps apart (99.7% within 3). The realistic bug classes (KV misalignment, mask leak, a commit that does not follow its forward) put the pick off the committing row's argmax or nats away, so the gate has teeth. The band is in bf16 steps rather than nats because the noise lives there: a fixed 0.20 nat band, about three steps at logits 8 to 16, is under two steps at logit 25, and an earlier version of the gate that judged against a fresh prefill whose GEMM winner changed per process failed about half its runs on one such tie.

**Known scope limit:** the gate checks only the *first* divergence position per prompt, then continues. A bug that stays within the tie band at the first bifurcation but corrupts later positions could slip. Acceptable for v1; the next iteration should re-anchor and regret-check the following few positions after a benign-tie classification.

## Draft K/V writes

All draft K/V lives in the paged pool, keyed by the target's block IDs. The draft forward projects Q/K/V from the batched `normed` tensor into the lane's K/V staging buffers, applies QK normalization + RoPE per request, and scatters the block's rows into the pool: rows that fall in the last partial committed page go into that page's unregistered tail, and rows beyond it go into the slot's in-fill page (one page per decode slot, past `total_blocks`). The block's attention is **one paged non-causal FlashInfer prefill call per layer** (`MaskMode::kNone`) over the committed pages plus the in-fill page: every draft query sees the whole prefix and the entire unverified block, matching the trained mask. Writing the in-fill rows does not advance `committed_len` or accept any draft tokens.

`materialize_context_kv` projects the `ctx_hidden` rows produced after target prefill or verification, rotates the new K rows, and scatters K/V into the target page slots. Accepted rows overwrite whatever the draft wrote there (including the partial-page tail); rejected draft rows in the in-fill page are simply overwritten by the next round. Requests record only the page list — there is no dense mirror to keep in sync.

**Measured base/head memory and decode latency** (RTX 6000D 85 651 MiB, same pod/models/env, base `c5d5e07f` vs this branch, 0.85 memory fraction, 64 shared-prefix 4k requests; the 64-request gate passes on both — result in `prefix-cache.md`'s RTX 6000D run record): base profiles 11,194 target blocks with an 11,194 MiB draft-state allowance (a 20,480 B/token per-request charge) and peaks at **70,552 MiB**; the branch profiles **14,175 blocks** with a 4,429 MiB paged-pool allowance and no per-request charge, peaking at **73,016 MiB** — the same 85% budget now buys +26.6% KV capacity (and the paged draft pool grows with it, 3,498 → 4,509 MiB). At matched capacity (branch at 76% util, 11,188 blocks) it peaks at **65,594 MiB**, **4,958 MiB lower** than base. The branch peak sits 213 MiB above 0.85 of the card total (72,803 MiB): the profiler sizes against `cuMemGetInfo`'s 85,040 MiB (0.85 = 72,284 MiB), so the branch is 732 MiB above the engine's own requested budget. That overrun is not a new allocation: both builds lazily allocate ~850 MiB of `VerifyGraphBuffers` on the first verify (`all_logits` alone is 151,936 rows × 2048 × 2 B ≈ 594 MiB, plus prefill scratch and captured hidden), and `DFlashMemoryReservation` does not reserve it. Base hid it because its 11,194 MiB allowance dwarfed the ~5,027 MiB of mirrors actually allocated for 64 live 4k requests; the branch removes that slack, exposing the uncovered buffers. Folding `VerifyGraphBuffers` into the reservation is a follow-up. Single-stream decode, 3 interleaved runs each: spec-on tok/s median 205.3 branch vs 209.9 base (speedup 2.12× vs 2.03×); plain decode on the same binary varied 96.8–128.7 tok/s across runs, so at that spread the ~2% spec-on difference is **unresolved** (no measurable regression, but not a resolved delta).

A sliding-window drafter (native DFlash2) keeps its trained context window: the non-causal paged prefill receives `window_left = W`, so the KV scan starts at `anchor - W` without touching the page table. FlashInfer derives that start from the first query of each Q tile, so the draft is exact only while a request's packed Q rows (`block_size × GQA group`) fit one tile; `validate_for_target` refuses a larger geometry.

## Performance

### Historical DFlash2 comparison: original direct K/V writes

These measurements are from the original PR revision `8c8f8f9`, before rebasing onto the paged draft-KV changes in #1246. They measure the original direct-draft-KV implementation; they do not establish a performance gain for the later `materialize_context_kv` extension or the current rebased version.

Measured on one RTX 4090 (49,140 MiB reported by NVML), CUDA 12.8, with the pinned `nightly-2026-07-10` toolchain. A and B use unmodified `8965ce39`: A loads `z-lab/Qwen3-4B-DFlash-b16` (`b74e3a32`, block 16); B loads `mgoin/Qwen3-4B-speculator.dflash2` (`f7f3974e`, block 8). C uses the same native checkpoint with the original direct K/V writes. All use Qwen3-4B target revision `1cfa9a72`.

The unchanged `scripts/bench/serving.py` measures HTTP wall time. Each arm has 2,048 KV blocks, prefix caching off, temperature 0.8, top-p 0.95, no top-k/min-p filtering, and 256 output tokens with EOS ignored. Six rounds restart each arm's process and cover all six A/B/C orderings; startup and warmup are excluded. The engine default seed is 42, with no request-level seed, so generated trajectories are not matched across arms. Short inputs mix GSM8K/HumanEval/Dolly 2:1:1 (32 requests per cell); the window workload repeats a 2,040-token prefix of `model-crate.md` (16 requests per cell). All 2,304 measured requests completed without failure.

Throughput is the geometric mean across six rounds. C/A compares the two checkpoint configurations; C/B measures the original direct-write change on the same source baseline and native checkpoint.

| Workload | A tok/s | B tok/s | C tok/s | C/A | C/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed short, c1 | 245.76 | 263.71 | 271.23 | +10.36% | +2.85% |
| Mixed short, c8 | 1230.10 | 1418.23 | 1470.51 | +19.54% | +3.69% |
| Mixed short, c16 | 1650.06 | 2053.29 | 2190.24 | +32.74% | +6.67% |
| 2040-token prompt, c1 | 158.45 | 165.85 | 169.09 | +6.72% | +1.95% |
| 2040-token prompt, c8 | 608.53 | 657.68 | 667.24 | +9.65% | +1.45% |

Acceptance length also changed between runs even though the proposal and verification algorithms were unchanged. In particular, the c1 throughput differences accompanied similar acceptance-length differences; these percentages are not isolated copy-kernel speedups. The long-context c8 gain was inconclusive across runs. Its median per-run request-latency p95 rose from 3.609 to 3.736 seconds, and its largest 500 ms NVML sample rose from 17,338 to 17,418 MiB. The measurements do not establish a uniform latency or whole-process memory reduction.

In the corresponding steady-state Nsight traces, active batch 16 copy launches fell from 336 to 176 per round. The post-verify/draft/selector segment averaged 6.569 → 5.939 ms, while target verification/sampling stayed at 13.767 → 13.728 ms. These instrumented phase timings are separate from the HTTP throughput above and apply to the same pre-rebase implementation.

### Legacy DFlash measurements

Single-stream decode is where speculative decoding pays off directly: plain decode is memory-bound (one target forward per token); spec amortizes that forward over the accepted run. A/B harness: `tests/dflash_speculative_perf.rs` (bs=1, 256 tokens, `ignore_eos`, one warm-up discarded).

| Config | RTX 5070 Ti, bs=1 | RTX 5090, bs=1 |
| --- | --- | --- |
| spec OFF (plain decode) | 93.4 tok/s | 168.9 tok/s |
| spec ON (DFlash) | 170.0 tok/s | 263.2 tok/s |
| **speedup** | **1.82×** | **1.56×** |

The speedup is smaller on the 5090: its higher memory bandwidth makes the baseline decode less memory-bound, so amortizing the target forward buys less. Both builds use CUDA 13.x (the 5090's default 12.9 has the documented cuBLAS N=1025 cliff).

### Concurrent throughput: the draft loop is serial and launch-bound

Under concurrent load the single-stream win inverts. Same greedy harness (`temperature=0`, sharegpt prompts, 128 out tokens), pegainfer vs vLLM with the **same** DFlash-b16 drafter, RTX 5090:

| concurrency | OI plain | OI DFlash serial | OI DFlash batched | **OI DFlash +graph** | vLLM DFlash |
| --- | --- | --- | --- | --- | --- |
| c1 | 170 | 245 | 237 | **274** | 278 |
| c8 | 1180 | 831 | 1346 | **1525** | 1240 |
| c16 | 2277 | 1013 | 1868 | **1834** | 1846 |

(tok/s, sharegpt out128, RTX 5090, greedy. The serial draft inverted the win — vLLM degraded gracefully while pegainfer nearly halved; batching the draft restored c8/c16 past vLLM. The **+graph** column adds the piecewise verify CUDA Graph (this branch): it closes c1 to vLLM and lifts c8, with c16 flat — see "Single-stream gap" below. Caveat: the serial→batched columns are a same-session A/B; the +graph column's c1 is a clean same-session A/B (251 fixed-buffer eager → 274 graph), while c8/c16 are single runs against the prior batched baseline, i.e. a no-regression check rather than a tight A/B.)

#### Root cause (serial draft) and the fix (batched draft, landed)

Accept length is **not** the cause — both engines accept ~equally (same drafter + greedy = longest-prefix match). The cause was the **per-request serial draft loop**: `execute_dflash_draft` (`dflash_lane.rs`) called `draft_logits` once per request in a `for` loop, while verify runs ONE batched target forward over all spans. Per-step draft timing by batch size, **before vs after batching** (5090, instrumented):

| batch | draft serial | draft batched | verify | draft serial scaling | draft batched scaling |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.56 ms | 1.55 ms | 8.1 ms | 1.00× | 1.00× |
| 8 | 12.45 ms | 3.17 ms | 9.6 ms | 7.99× | 2.04× |
| 16 | 24.86 ms | **5.62 ms** | 13.6 ms | **15.96×** | **3.62×** |

The serial draft scaled **exactly linearly** (`draft_x` 16.00 at batch 16); batched draft scales sub-linearly (3.62×). At batch 16 the draft drops from 65% of the step to ~29%, and step time roughly halves → c16 throughput doubles.

**Why it was launch-bound, not compute-bound.** A skip-attention A/B (short-circuit `single_prefill` to a cheap copy, keep every other kernel) barely moved the serial draft — batch 16: 24.36 ms vs 24.81 ms, so attention compute is **<2%**. The 24.8 ms was almost entirely per-request serial **kernel-launch overhead**: each request's draft is ~90 tiny 16-token kernels (5 layers × 35 dense GEMMs + varlen copy/rope/KV), compute ≈ 0.

**The fix that landed: batch the whole draft forward (N requests in one pass), killing the N× launch.** `draft_logits_batched` (`dflash.rs`) runs the dense ops (rms_norm / GEMM / silu / MLP / embedding / logits) **once over an N×block buffer** — free, since cuBLAS takes any M and the ops are already row-batched (N×35 → 35 launches, no CUDA-kernel change). The varlen ops (tail concat / k·v GEMM / rope / KV-copy / attention) stay a per-request loop slicing the batched buffers at `row_offset = i·block_size` (the two DFlash-exclusive ops `dflash_qk_norm_rope_into` / `single_prefill_nhd_noncausal_into` advance the device pointer to the slice). A lane-level `DFlashBatchScratch` (sized for the largest batch bucket) replaces the per-request scratch — folding in the reservation-reclaim follow-up. Losslessness gate still passes (bf16 tie-flips only).

#### Single-stream gap (c1): closed by a piecewise verify CUDA Graph

c1 trailed vLLM (237 vs 278), and it is **not accept**: with the *same* drafter and spec config (vLLM `--speculative-config '{"method":"dflash",…,"num_speculative_tokens":16}'`), measured greedy accept is **9.1% (ours) vs 8.85% (vLLM)** — mean 1.29 vs 1.42 draft tokens/step, our pos-0 accept (60%) actually higher. 9% is the drafter's floor on sharegpt free-text (bimodal: structured spans accept up to 15, free text 0), shared by both engines.

The gap is **launch exposure**. Under greedy dflash the spec path runs with *no* CUDA Graph: the base-decode graph (`execute_decode`) never fires because greedy routes through `SpeculativeDecode`, not `batch_decode`. nsys on c1 (single stream, fully serial): wall 7999 ms, GPU **busy** 6703 ms (memory-bound weight reads — irreducible, the same for vLLM), GPU **idle 1296 ms**, ~79% of it sub-3 µs kernel-launch gaps. Attributing that idle by kernel type (`gap_by_kernel.py`): **dense ops 84%** (GEMM 48%, RMSNorm 15%, embedding / KV-copy / residual-add / SwiGLU the rest), **attention only 8%**. Dense dominates because verify is 36 layers of GEMMs vs the draft's 5 — so the launch gap lives mostly in *verify*, not the draft. (This corrects the earlier read that pinned c1 on draft launch; that predated the batched draft and the per-kernel-type nsys breakdown.)

**Why the whole forward can't go in one graph.** A first attempt captured the entire verify forward; output was correct up to ~token 60, then garbage. Root cause: FlashInfer's paged-prefill attention derives its KV-iteration count (`num_iterations`, from `kv_len`) and that loop bound is **frozen when the graph is recorded**. The verify context grows every step, so once it crosses the captured `CTA_TILE_KV` (~64) boundary the replayed attention under-reads KV. Base-decode's graph is safe only because its *decode* kernel's KV loop is purely device-driven; *prefill*'s is not. FlashInfer ships no graph-safe prefill variant; vLLM hits the same wall and keeps attention out of its piecewise cudagraph.

**The fix: piecewise graph.** Keep attention **eager**; capture only the dense ops, whose dims depend on the verify row count (`total_tokens`), never on KV length. `forward_layer_batch_paged` is split into `pre_attn` / `attn` / `post_attn`, and the verify forward becomes `num_layers+1` dense graph segments — `[embed+L0.pre] [L0.attn eager] [L0.post+L1.pre] … [L_last.post+lm_head]` — captured once per batch bucket and replayed (`verify_graph.rs`). The ping-pong residual swap sits inside the captured segments, so its pointer alternation is baked into each graph and reproduces on every replay regardless of layer parity: `run_or_capture` re-runs the CPU swap only on the capture step, and the one eager op (attention) touches just `q/k/v_batch` / `attn_output`, never the swapped `hidden`.

Result (5090, greedy, same-session A/B): fixed-buffer eager **250.9 → +graph 274.3 tok/s (+9.3% from the graph alone)**; 237 → 274 (+16%) over the pre-graph batched baseline, **matching vLLM's 278**. Concurrent (no-regression check): c8 1346 → 1525, c16 1868 → 1834 (both still ≥ vLLM). Losslessness gate passes (bf16 tie-flips only) — the dense ops replay bit-identically, and the eager attention is unchanged.

**Capture-shape gotcha (fixed).** `total_tokens` is **not** constant at a given batch bucket: a request near its output budget shortens its verify span (`plan.rs` truncates the span to `max_tokens − generated`), so `total_tokens < batch_size × span`. The captured dense kernels bake their row count into the launch, and `run_or_capture` is capture-once-replay-forever — so a graph first captured at a *short* span and later replayed at a *full* span processes too few rows and leaves the tail-request logits **stale**: a silent losslessness break. It hid from the bs=1 gate (a fresh request's first verify is always a full span ⇒ bucket captured at the max ⇒ only the harmless over-compute direction occurs) **and from the homogeneous c8/c16 benches** (lockstep requests capture every bucket at full span during ramp-up; all truncation comes later as they finish together — still the safe direction). The dangerous direction needs *heterogeneous* progress. Fix: gate the captured-graph path on `total_tokens == batch_size × span` (every request a full span); any truncated step runs eager — making capture-shape ≡ replay-shape an invariant by construction. Regression test `dflash_short_then_long_verify_capture_is_lossless`: a `max_tokens=4` request poisons the bucket-bs=1 graph at a truncated span, then a long request replays it — RED before the gate (diverges to a stale-buffer token), GREEN after. Cost: a batch containing *any* truncated request runs fully eager that step (rare — only a request's final block); a follow-up could pad-to-full + mask to keep the graph.

**Draft-side piecewise graph is the tracked next step.** The draft (5 layers, `dflash.rs`) is the other ~16% of the launch gap; it needs the same pre/attn/post split, with its paged draft K/V (the in-place non-causal paged attention) handled at the eager attention boundary. Tracked as its own PR after this one lands.

The original plan deferred the proposer trait until EAGLE integration could inform its shape (see the token-span boundary above); both the batched draft and the future CUDA-Graph draft are DFlash-internal changes behind the unchanged `DraftPlan→DraftResult` seam, so neither is thrown away by EAGLE.

## Load-aware speculation gate (`PEGAINFER_SPEC_MAX_BATCH`)

`PEGAINFER_SPEC_MAX_BATCH=<n>` turns speculation off for a step once the active batch reaches `n` requests. `0`/unset = off, so serving behaviour is unchanged until a threshold is measured and set — and the threshold is a **measured crossover for the model and GPU in use**, not a constant.

**Why a gate at all.** The verify pass costs `batch × span` target rows while a plain decode costs `batch`. At high concurrency the target forward's fixed cost (36 layers of weight reads) dominates, and speculation can lose to plain decode outright — the same shape as vLLM's `--speculative-disable-by-batch-size`.

**A gated step is NOT a plain decode, and that is the whole difficulty.** A plain decode advances the sequence outside the speculative path, so the executor drops the captured draft context — and only a fresh prefill can rebuild it. A gate that fell back to plain decode would be a **one-way latch**: the first trip would kill speculation for every affected request until they were re-prefilled, i.e. the opposite of "recover when the load drops" (#718 §4).

So a gated step is a **one-token verify round**: no draft is proposed, the target verifies the span `[current_token]` alone, one token is committed per request, and the DFlash context advances by exactly the one captured row — the same bookkeeping a full round does. The capture and the draft-ready state survive, so the batch speculates again as soon as it shrinks below the threshold. The scheduler distinguishes the two fallbacks explicitly: `SpeculationDecision::NotReady` (a request has no captured context — plain decode, the pre-existing behaviour) vs `SpeculationDecision::Gated` (everything is draft-ready — a one-token verify round that keeps the capture).

**The verify CUDA graph needed a span dimension for this.** A captured dense segment bakes its row count, so the one-token rows cannot share a graph with the full-span rows. `VerifyGraphBuffers` now holds one graph set per span variant, and a step replays a variant only when its row count matches that variant exactly — capture-shape ≡ replay-shape, unchanged.

**Measured on one L20 (Qwen3-4B, DFlash block7):** the gate is worth **+46.6 %** output tok/s at c64 (2115 → 3099) and leaves every below-threshold cell untouched (±1.2 %, inside the harness's 0.3–2.2 % paired noise floor). It lands ~5 % short of the plain decode, because the gated step runs the prefill-style *verify* path while the plain step runs the tuned *decode* path. The child-process gate checks the resume per request (`gated=` in the trace). Full protocol, noise floor, per-drafter crossovers and the recommended thresholds: [benchmarks/qwen3-4b-spec-decode-l20.md](../../benchmarks/qwen3-4b-spec-decode-l20.md).

## Static draft trim (`PEGAINFER_SPEC_MAX_DRAFTS`)

`PEGAINFER_SPEC_MAX_DRAFTS=<k>` caps how many draft candidates are **proposed** per round: the drafter still rolls its whole block out (its cache still writes the `block_size`-slot in-fill tail every round, so the headroom is unchanged), but only the first `k` candidates enter the verify span, so the target forward carries `1 + k` rows per request instead of the full span. `0`/unset = off (the checkpoint's natural block).

The verify buffers are sized to the trimmed span, and the span stays uniform across the batch, so a full-span step still satisfies the capture-shape ≡ replay-shape invariant — the same invariant the one-token gated round relies on.

**The trade:** fewer rows per verify forward, but a shorter accepted run per round, so more rounds for the same output. Which side wins depends on how row-bound the target forward is on the GPU in use — a property of the *hardware*, not of the checkpoint, and the 5090 and the L20 answer it differently. Measure it per platform; the L20 numbers are in the benchmark doc.

**Measured on one L20 (Qwen3-4B, DFlash block7):** the trim's sign **flips with concurrency** — it loses at c8 (−3.6 % at K=4, −15.6 % at K=2) and at c16 for K=2 (−10.6 %), while c16 K=4 changes sign across rounds (unresolved); there the step is launch-bound, the rows are nearly free, and the shorter accepted run only costs rounds. It wins **+9.1 %** at c32 over the untrimmed drafter, which brings it from 6.5 % below plain decode to **parity** (paired median +1.8 %, below the study's 2 % bar). At c64 the span ordering is monotone: K=7 2113 < K=4 2405 < K=2 2572 < the load gate's span-1 3083. So the **optimal span shrinks as the batch grows** — the row cost of the target forward scales with `batch × span` while the accept-rate cost does not. A static K is therefore a load-adaptive lever in disguise: it needs a concurrency range, never a constant, and the same rule as the gate's applies — arm it at or above the crossover, never below.

The trim is lossless: with `PEGAINFER_SPEC_MAX_DRAFTS=4` or `=2`, `dflash_speculative_greedy_matches_plain_greedy` and `dflash_concurrent_heterogeneous_is_lossless` both pass.

## Task-level accuracy parity (lm-eval gsm8k)

Token-level losslessness should imply task-level parity. Confirmed on the 5090 with `lm-eval` gsm8k (5-shot, greedy, `local-completions` against the pegainfer server, 50 questions):

| | flexible-extract | strict-match |
| --- | --- | --- |
| spec OFF | 0.86 | 0.86 |
| spec ON (DFlash) | 0.88 | 0.86 |

`strict-match` is identical; `flexible-extract` differs by one question (within the ±0.05 stderr), the same single bf16 tie-flip the losslessness gate sees. DFlash does not change task accuracy.

Harness note: pegainfer's `/v1/completions` rejects a per-request `seed` field (`"per-request seed is not supported by this engine"` → 400), which the OpenAI/lm-eval client sends by default. For the eval the client was patched to drop `seed`; making the frontend accept-and-ignore `seed` under greedy is a separate, unrelated improvement (not part of this change).

## GPU memory budget & context limit

DFlash's draft model, its lane scratch, and its paged draft KV pool live **outside** the target's paged `KvCacheManager`, so they must be reserved *before* the target pool is sized or they silently steal from it and OOM under concurrency / long contexts. `DFlashMemoryReservation::from_path` reads the draft `config.json`, then `from_config` splits the footprint by how it scales and the budget charges each in the matching place:

- **Per-token, pool-scaling** (**20 480 B/token**) → folded into `effective_bytes_per_block`, so the *target* block count shrinks while the target pool itself stays allocated at the target-only `bytes_per_block`. This is the one paged draft K/V copy per target token slot (5 draft layers × 2 × 1024 × bf16). There is no per-request mirror: a request carries only its host-side page list, so there is no request-state charge and the shared-prefix fanout ceiling no longer binds.
- **Fixed, pool-independent** (draft weights ~1.1 GiB, lane-level batched scratch — logits-dominated, plus the K/V staging buffers — materialize scratch with its K/V staging, and the per-decode-slot in-fill pages past `total_blocks`) → added to the KV `margin`. The in-fill page holds the unverified draft block and is never registered in the prefix cache.

The figures above describe the original b16 checkpoint. Native DFlash2 additionally reserves convolution and selector weights, sparse proposal probabilities and verification metadata in the fixed term. The shared embedding and LM head are already accounted for by the target and are not reserved again.

Historical measurement with the original reservation, before paged draft K/V and direct writes: on the RTX 5070 Ti (16 GB, util 90%), the pool made room for the draft:

| | margin | KV budget | KV blocks |
| --- | --- | --- | --- |
| DFlash OFF | 150 MiB | 4113 MiB | 1828 |
| DFlash ON | 2972 MiB | 1389 MiB | 427 |

In that measurement, the fixed reservation landed exactly in the margin (+2822 MiB) and the per-token factor (≈1.44×) shrank the remaining blocks. Before reservation was added, those ~2.8 GiB loaded on top of the full 1828-block pool → OOM under load.

**Context limit.** The drafter's fixed-width in-fill block writes `block_size` positions past the committed length each step, so the DFlash-effective context is `max_position_embeddings − block_size`. `max_context_tokens()` returns that when DFlash is on, so a request that fits the target window but lands in the draft's final block is **rejected cleanly at admission** instead of crashing mid-prefill (`tests/dflash_speculative_gate.rs::dflash_request_in_draft_headroom_is_rejected_not_panicked`).

## Constraints & open follow-ups

- **TP=1, primary rank only.** The DFlash lane runs on the worker thread of the primary rank; the launch path gates `!(dflash && lora)` and `tp_size == 1`. The server fails loud (`--dflash-draft-model-path` is rejected for non-Qwen3 model lines rather than silently ignored).
- **Proposer trait: use two real methods to fix its shape.** The original plan kept DFlash concrete until EAGLE could inform the abstraction. The batched-draft perf work (Performance §) is orthogonal — it's a DFlash-internal change behind the unchanged `DraftPlan→DraftResult` seam, so it can land before or with the trait without being redone, and EAGLE's autoregressive attention won't reuse DFlash's block attention anyway.
- **File size.** `executor.rs` (~2.8k lines) and `scheduler/tests.rs` (~1.2k lines) exceed the 1k guideline; the spec arms in `execute_step_on_lane` are candidates to move into `executor/spec.rs` in a follow-up.
- **5090 validation — done** for correctness, single-stream, and concurrent throughput: `hf_golden_gate` passes (bs1 / batched / cuda-graph / tp2), the losslessness gate passes (batched draft *and* piecewise verify graph), single-stream A/B is 1.56×, and lm-eval gsm8k parity holds (above). Concurrent throughput is **fixed** (Performance §): batching the draft beat vLLM at c8/c16, then the **piecewise verify CUDA Graph** closed c1 — **c1 274 ≈ vLLM 278, c8 1525 > 1240, c16 1834 ≈ 1846**, all batch sizes now at or above vLLM. Draft-side piecewise graph (the remaining ~16% launch gap) is tracked next.
- **Frontend `seed`.** `/v1/completions` 400s on a per-request `seed` instead of accepting-and-ignoring it under greedy — surfaced while wiring lm-eval; orthogonal to spec decode, worth a small separate fix.
- **Paged draft attention (landed).** The drafter's dense per-request mirror is gone: the draft K/V lives only in the paged pool at the target block IDs, the block is scattered into the last partial page's unregistered tail plus one in-fill page per decode slot, and attention is one non-causal paged FlashInfer prefill per layer. Validated on RTX 6000D: the full gate file is 14 passed / 0 failed, including the native DFlash2 losslessness gate (see `prefix-cache.md`'s RTX 6000D run record). Open item: the per-step `PrefillPagedPlan` is rebuilt (a preallocated/updated plan would avoid per-round H2D).

### Review blockers (correctness/usability, independent of the perf work)

Issues surfaced in PR review, largely independent of the draft batching.

1. **Unified path silently skipped DFlash readiness — fixed.** `StepCommand::Unified` (`executor.rs`) captures no DFlash hidden state, and only `execute_prefill` marks a request draft-ready. A greedy request prefilled via a fused Unified step would therefore never become draft-ready and never recover — DFlash silently no-opped for it under mixed load (no wrong tokens, the feature just quietly disabled itself). Fixed by routing capture-eligible pending (greedy, no LoRA, no logprobs) to a **dedicated prefill step** instead of Unified — `build_next_plan`'s `needs_dflash_capture` (`scheduler/plan.rs`), mirroring the existing `needs_prompt_logprobs` precedent — so prefill capture always runs. The Unified decode arm also now drops stale draft context for each decoded request (`execute_unified`, mirroring `execute_decode`), keeping the "readiness comes from prefill capture" invariant closed instead of degrading silently.
2. **Stream-override race — fixed.** The DFlash `qk_norm_rope` / `single_prefill` wrappers (`attention.rs`) already used `active_cu_stream(ctx)`; `copy_hidden_rows_into` and `copy_hidden_token_range_into` (`elementwise.rs`) now launch on `active_cu_stream(ctx)` too, matching the repo convention (`tensor.rs:43`) so a captured copy records on the right stream. Belt-and-braces: DFlash + decode overlap is now **rejected at launch** (`lib.rs`) — the speculative path never takes the unified overlap route, so the combination only burned VRAM the drafter needs.
3. **`gemm_lt_pin_tune` is not a real warmup — still open.** It only pins the heuristic (`linear.cu:497`); it never executes a `cublasLtMatmul` the way the old `gemm_lt_tune_cuda` (`linear.cu:431`) did, so the first real matmul can land inside CUDA-graph capture. `batch_invariance_decode_gemm_graph` backstops it, but the warmup should actually run the matmul. This is the remaining review blocker.

Concurrent, heterogeneous-`max_tokens` losslessness is now covered by `dflash_concurrent_heterogeneous_is_lossless` — several greedy requests at staggered budgets run as one batch, each checked against its own plain-greedy baseline. That exercises the bs>1 draft+verify path the bs=1 gate and the homogeneous c8/c16 benches never reach (a batched-draft indexing or capture-shape regression at bs>1 would surface as a real, non-tie divergence).
