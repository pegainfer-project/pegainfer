# Kimi-K2 sampling: param surface and design

**TL;DR**: temperature/top_k/top_p are honored on TP1/DP8 via one batched FlashInfer pass (greedy rows keep the in-graph argmax, zero perf cost); TP8 declares neither `sampling` nor `logprobs` in its `RequestFeatures`, so the frontend bridge refuses non-greedy and logprobs requests with HTTP 400 before they reach the scheduler; everything else on the OpenAI surface is documented below, and nothing is silently ignored.

Last touched: 2026-12

## Param surface (`/v1/completions`)

What a client can send vs. what actually happens. "Frontend" = the vllm-server
OpenAI layer + `pegainfer-vllm-frontend` conversion
(`pegainfer-vllm-frontend/src/lib.rs` `convert_sampling`); "engine" = the kimi
scheduler/worker.

| Param | TP1/DP8 | TP8 | Where decided |
|---|---|---|---|
| `temperature` > 0 | **honored** (per-row, batched FlashInfer) | **rejected** (HTTP 400) | frontend bridge (`RequestFeatures.sampling`) / engine |
| `temperature` = 0 | **honored** (greedy argmax) | honored (greedy) | frontend normalizes to `{0.0, top_k=-1, top_p=1.0}` |
| `temperature` < 0 | treated as 0 → greedy | same | frontend (`convert_sampling` lowers `<= 0` to greedy; vLLM would 400 — divergence, documented) |
| `top_p` ∈ (0,1] | **honored** | rejected if non-greedy | frontend bridge (`RequestFeatures.sampling`) / engine |
| `top_p` = 0 / out of range | **rejected** (HTTP 400, see below) | rejected | frontend (`SamplingParams::validate`) / engine |
| `top_k` ≥ 1 | **honored** (`top_k=1` routes greedy) | rejected if non-greedy | frontend bridge (`RequestFeatures.sampling`) / engine |
| `top_k` = 0 | all tokens (disabled) | — | frontend maps 0 → -1; protocol type is `u32`, negatives don't parse |
| `min_p` ∈ [0,1) | **honored** | rejected if non-greedy | frontend bridge (`RequestFeatures.sampling`) / engine |
| `seed` | **honored** for sampled rows; no effect on greedy rows | no effect (greedy only) | engine |
| `logit_bias` | dropped at `convert_sampling` | same | frontend |
| `logprobs` | honored; for sampled rows the logprob follows the **sampled** token (reported rank is a placeholder, see PR #96) | **rejected** (HTTP 400) | frontend bridge (`RequestFeatures.logprobs`) |
| custom `stop_token_ids` | **honored** | **honored** | engine (`StopPolicy`) |
| `prompt_logprobs`, `kv_transfer_params` | **rejected** (HTTP 400) | **rejected** (HTTP 400) | frontend bridge (`RequestFeatures`) |
| `max_tokens`, `echo`, `stop` (EOS) | honored | honored | engine / frontend |
| `frequency_penalty`, `presence_penalty`, `repetition_penalty`, `min_tokens` | **rejected** (HTTP 400) | **rejected** (HTTP 400) | frontend (`unsupported_request_params`) |

Bridge- and engine-side rejections answer HTTP 400 with the refusal reason: the bridge returns an engine-core `Error` finish carrying a `validation_error`, which the vLLM server turns into a 400. A 500 means an engine fault (`TokenEvent::Error`); its message is only in the server log.

## Design (TP1/DP8)

- Classification: `SamplingParams::is_greedy()` = `temperature < 1e-5 || top_k == 1`
  (vLLM's epsilon; tiny temperatures overflow `1/temperature`). Greedy rows must
  never enter the FlashInfer softmax — temperature 0 there means *uniform*, not
  argmax.
- Greedy rows: unchanged in-graph batched argmax. All-greedy batches launch
  zero sampling kernels and allocate nothing.
- Non-greedy rows: one batched pass per decode step —
  `gather_cast_logits_f32` (compact bf16→f32) → vendored `OnlineSoftmax<float>`
  (per-row temperature, in-place, vocab-splitting path for 160K vocab) →
  `TopKTopPSamplingFromProb` (per-row top_k/top_p arrays, deterministic CDF) →
  one D2H+sync. 3 kernels for the whole batch, not per row.
- Scratch (`SamplingScratch::batch_sampling`) is allocated lazily on the first
  sampling request (~42 MB at batch 64 × 163840 vocab f32) — greedy-only
  serving pays nothing.
- Seeds: `DpCoordinator` owns a `StdRng` seeded from the engine seed (42) and
  draws a fresh u64 per rank per step. Ranks must not share a step seed: the
  philox subsequence inside FlashInfer is the *row index*, so same-index rows
  on two ranks with the same seed would draw identical uniforms.
- Per-request seeds: a row that carries a `seed` leaves the batched pass and is
  sampled alone with a philox seed mixed from the request seed and the number of
  tokens the request has generated (`pegainfer_sample::sample_rows`). Its draw
  does not depend on the rank, the batch or the engine seed. The logits still
  do: batch composition moves them by bf16 rounding, so a replay under different
  traffic can diverge where two tokens are nearly tied. Each seeded row costs
  one extra sampling pass and sync per step.
- TP8: each rank holds a vocab shard, so neither a per-shard softmax nor a per-shard logsumexp is the global one. TP8 declares only `request_stop_ids` in `EngineInfo.features`, so non-greedy and logprobs requests are refused one by one before they reach the scheduler, at the bridge and at `SchedulerHandle::submit` (one bad request must not fail the decode batch); `ensure_tp8_row` in the executor backstops the invariant.

## Verified on 8×H200 (K2.6, TP1/DP8 PPLX, 2026-06-06)

- Greedy determinism: identical solo requests → byte-identical output.
- Sampling: `temperature=0.8, top_p=0.9` × 3 → three distinct continuations.
- `top_k=1` + `temperature=0.8` → deterministic (greedy route).
- Mixed concurrent batches (greedy + sampled): greedy rows behave exactly like
  an all-greedy concurrent control. Note the control itself diverges across
  concurrent identical requests — batch-composition bf16 numerics on near-tie
  argmax, pre-existing and unrelated to sampling.
- Greedy bs64 TPOT: p50 29.63ms / p99 31.75ms vs main baseline 30.07/31.70 —
  no regression.

## Next

- Migrate qwen3/qwen35 off the per-row single-block sampler onto
  `gpu_sample_batch_into` (see the qwen sampling audit issue).
