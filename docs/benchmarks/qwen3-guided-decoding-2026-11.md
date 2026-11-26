> **TL;DR:** Qwen3-4B grammar decoding passes real scheduler and HTTP gates on RTX 4090. With a permissive regex at batches 1/4/8, median TPOT overhead is below 0.5%; the isolated GPU mask is a few microseconds, so sampler fusion is deferred pending a workload that benefits.

These serving timings describe the original implementation snapshot. Grammar ownership subsequently moved into `pegainfer-sample::grammar`; see [the current design](../subsystems/scheduler/grammar-masking.md). The current real-model gate submits pure descriptors, checks engine-side compilation and malformed-request recovery, and verifies cancellation recovery; the Weak-reference assertion below describes the earlier gate. No new serving performance claim is made for the migration.


Measured 2026-11-13 on `gml`: RTX 4090 (24 GB), Qwen3-4B bf16, release build, single GPU, CUDA graphs on, decode overlap off, prefix cache off, max prefill chunk 64, GPU memory utilization 0.6. This is a small local serving benchmark, not a general complex-schema or model-quality result.

## Correctness gates

`guided_decoding.rs` loads one real model and concurrently submits JSON schema, regex, Chinese choice, English choice, plus an unconstrained request. It mixes greedy and seeded top-k/top-p/min-p, requests logprobs, exercises >64-token chunked prefill, allows rows of different completion lengths to retire, verifies Length truncation, aborts a live request, checks parser release through a Weak reference and verifies the next request succeeds. Outputs included `{"ok": true}`, `ORG22`, `你好`, and `yes`.

`guided_http.py` tests chat JSON schema, completion JSON/choice/regex/Unicode/Lark, SSE termination, 16 concurrent mixed requests, Length finishes, incompatible stop settings, disconnect/recovery, malformed-regex recovery and unconstrained chat. A separately launched `--decode-overlap stream` server returned HTTP 400 for a constrained request and then served an unconstrained request. Qwen3 reasoning envelopes are lowered to llguidance Lark so chat constraints cover the generated stream, including the reasoning delimiter before the answer. Diagnostic/component tests supplement these production checks.

## Paired serving measurements

Each arm uses the same server, ten-token prompt, greedy sampling, 32 output tokens and batch size. The grammar arm adds `[\s\S]+`. Both arms warm up, then alternate order across six paired trials. All measured requests finish by Length. Median request TTFT/TPOT is averaged across each trial's requests before taking the median; throughput is 32 × batch / whole-trial elapsed time. TPOT derives from SSE content chunks, which may combine token bytes; it is not an internal GPU step timer. Exact text is retained in the raw result to inspect equivalence (10 distinct batch text tuples across all arms/trials).

| Batch | Base TTFT ms | Guided TTFT ms | Base TPOT ms | Guided TPOT ms | Base tokens/s | Guided tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12.177 | 12.215 | 9.331 | 9.340 | 105.923 | 105.849 |
| 4 | 21.353 | 21.421 | 9.714 | 9.750 | 391.860 | 390.365 |
| 8 | 24.262 | 24.356 | 9.888 | 9.930 | 747.742 | 743.948 |

These small differences are near measurement noise. The permissive constraint intentionally isolates serving overhead; it does not predict restrictive JSON-schema latency. A separate cold diagnostic measured tokenizer/trie construction at 558.4 ms, initial schema session construction at 1.21 ms, and a cached schema session at 62.6 µs. These costs are excluded by warmup; the compile cache is per bridge and bounded to 64 templates.

## Component diagnostics

`PEGAINFER_GRAMMAR_PROFILE=1` records CPU mask wall time, CUDA events around packed H2D and the GPU mask, and sampling wall time after the diagnostic GPU synchronization. It also reports cold tokenizer and session construction time. Diagnostics create/synchronize CUDA events and print per-step lines; leave the environment variable unset for serving benchmarks. Sampling wall time includes sampler kernels and token readback; it is not a pure GPU sampling timer.

The following medians use the first diagnostic run of the same permissive-regex benchmark. Rows are the actual active sampling batch, which can differ from concurrent arrivals during admission. Values are microseconds.

| Active rows | CPU mask µs | Packed H2D µs | GPU mask µs | Sampling wall µs |
| --- | --- | --- | --- | --- |
| 1 | 5.62 | 4.10 | 3.07 | 19.39 |
| 4 | 20.25 | 11.62 | 9.30 | 28.41 |
| 8 | 39.19 | 12.88 | 10.82 | 27.68 |

The GPU mask plus transfer is tiny relative to the ~9–10 ms end-to-end decode interval. Existing optimizations—packed transfer, arenas, cached parser templates/masks, all-unconstrained bypass, and serial CPU masking by default—remain enabled. No evidence here justifies fusion into argmax/FlashInfer or adding a second parser thread. CPU computation is invoked after model work is queued on the GPU; dedicated overlap needs a separate larger/complex-schema profile.

## Reproduce

Commands below were run from the project root. Run the model gate with the server stopped so only one model occupies the GPU. Then start the server in its own terminal and run the HTTP gates/benchmark from another.

```bash
/root/.cargo/bin/cargo build --release -p pegainfer-server
PEGAINFER_TEST_MODEL_PATH=/root/autodl-tmp/models/Qwen3-4B /root/.cargo/bin/cargo test --release -p pegainfer-qwen3 --test guided_decoding -- --nocapture
target/release/pegainfer --model-path /root/autodl-tmp/models/Qwen3-4B --served-model-name guided-test --port 18080 --gpu-memory-utilization 0.6 --max-prefill-tokens 64 --no-prefix-cache
python3 pegainfer-qwen3/tests/guided_http.py
python3 pegainfer-qwen3/tests/guided_http.py --bench
```

The benchmark writes individual trials and exact outputs to `/tmp/pegainfer-guided-http-bench.json`. The validation session retained model, HTTP, build, Clippy and timing logs as `/tmp/pegainfer-guided-*.log`; copy them before cleaning `/tmp` if needed. Next performance work: profile larger batches and realistic nested schemas, then A/B any mask/selection fusion or asynchronous CPU masking under that same context.
