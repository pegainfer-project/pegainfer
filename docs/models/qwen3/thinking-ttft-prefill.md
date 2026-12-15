# Qwen3 thinking-mode time to first visible token

> **TL;DR** The stock Qwen3-4B thinking template can move two hidden generation tokens into prefill. On one A800, the first sampled token then appeared as reasoning in the same SSE chunk. Requests with a soft disable or a stop condition retain the checkpoint's generation path.
>
> **Last touched:** 2026-12

## Preparation

The issue traces, the Qwen3 scheduler's promote path and the stepped bridge all place the first sampled token at prefill completion. The investigation followed that token through the pinned Qwen3 reasoning parser and the frontend's two renderers. The agreed experiment was to establish the warm-cache baseline, compare candidate prompt endings on the real checkpoint, then run the HTTP, output-quality and latency comparisons on the patched frontend. [Issue #738](https://github.com/pegainfer-project/pegainfer/issues/738) · [Prefix-cache measurement](prefix-cache.md) · [Frontend architecture](../../subsystems/frontend/frontend-architecture.md)

## Execution log

The baseline was `37c9e8b3`, built in release mode with nightly-2026-07-10 and CUDA 13.1. All three BF16 shards matched the published SHA-256 hashes for Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`. The baseline frontend and simulator library suites passed (130 and 14 tests). [Checkpoint](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)

For “What is 13 + 7?” the baseline sampled `[151667, 198, 32313]`. The first two SSE deltas were empty. The third carried “Okay” in `reasoning`. The pinned parser uses the last reasoning delimiter and its following formatting tokens in the prompt to initialize its state. When the prompt ends in `<think>\n`, it can emit “Okay” on the first sample. [Pinned parser](https://github.com/vllm-project/vllm/blob/e2bab26e51ad4b40c1fbb70f76ab8d7d4efa3b87/rust/src/parser/src/reasoning/delimited.rs)

### Why the soft switch needs a fallback

With `/no_think` in the user or system message, greedy HF generation sampled `[151667, 271, 151668, 271]` before the answer. Token 271 encodes two newlines. Prefilling only `<think>` preserved that choice. Forcing token 198 (one newline) made the model start reasoning despite the switch. Conversations mentioning `/no_think` in user, system or developer text therefore use the original prompt, including when a later turn contains `/think`. The model resolves the switch order.

The frontend recognizes the exact stock tokenizer-config template, local top-level `model_type=qwen3` and an active Qwen3 reasoning parser. A named template or a separate template file retains precedence. The server and the history-boundary renderer receive the same template. A chat request resolves the prefill kwarg from the entire conversation before measuring the last message. The chat-shaped `/tokenize` route follows the same decision. The template checks the effective hard thinking flag and `add_generation_prompt`. Stops, token constraints and explicit prompt truncation keep the original prompt, so the request can still stop on the opener or retain its intended input window.

### Single-request HTTP latency

One A800-SXM4-40GB, TP1, prefix cache enabled. Each arm sent four warm-ups and 30 timed requests to `/v1/chat/completions` with `temperature=0`, `max_tokens=24`, streaming, token IDs and usage enabled. A persistent loopback client timestamped the first SSE chunk carrying a generated token ID (raw TTFT) and the first nonempty reasoning or content delta (visible TTFT), and drained each stream through `[DONE]`. TPOT is the elapsed time from the first to last generated token divided by 23. All values below are client medians in milliseconds.

The sole user message began with “Ignore this padding:”, followed by 443 copies of “ pad”, then a newline and “What is 13 + 7?”. With the stock template this gave 465 prompt tokens. The matched candidate used 441 copies to compensate for the two prefilled tokens. A second pair kept all 443 copies on both sides. Each response reported 464 cached tokens.

| Comparison | Version | Prompt / cached | Raw TTFT | Visible TTFT | TPOT |
| --- | --- | ---: | ---: | ---: | ---: |
| One uncached token | Baseline | 465 / 464 | 10.64 | 26.90 | 8.21 |
| One uncached token | Patched | 465 / 464 | 10.41 | 10.41 | 8.22 |
| Identical user message | Baseline | 465 / 464 | 10.59 | 26.82 | 8.21 |
| Identical user message | Patched | 467 / 464 | 10.69 | 10.69 | 8.22 |

### Correctness and output quality

- The HTTP checks covered default and explicit thinking, `enable_thinking=false`, `reasoning_effort=none/high`, both soft switches, system and multi-turn soft disables, and a later switch back to thinking. The soft-disabled arithmetic request returned 20 without reasoning. The multi-turn recall request retained “plum”.
- The streaming and non-streaming tool requests called `get_weather` for Paris. Ordinary stop strings, a newline stop and a stop on token 151667 kept the baseline stop behavior. Continuing an assistant message and suppressing the generation prompt kept the baseline prompt endings.
- For the plain arithmetic request, `max_tokens=1` produced one completion token in both versions. The stock response spent it on the hidden opener. The patched response returned “Okay” as reasoning. On eligible requests the two framing tokens count toward prompt usage and the context limit.
- On the first 16 GSM8K test questions in dataset order, 13 answers matched numerically in both arms at a 2,048-token cap. The same three questions reached the cap before producing an answer. A paired rerun of those three on a second A800 with an 8,192-token cap produced the expected 70,000, 160 and 13 in both arms. The scorer took the final number marked with `####` or enclosed in a LaTeX box. This was a bounded greedy sample. [GSM8K test set](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl)
- The TP1 Qwen3 logits golden gate passed, including eager, batched, CUDA graph and cache replay. The sequential 816-position pass measured mean absolute head logprob delta 0.0304 and p99 0.1049 against the HF fixture.
- The release runs passed 132 frontend library tests, 14 simulator library tests, 35 frontend HTTP tests and three tool-call and reasoning HTTP tests. The new HTTP regression compares the rendered prompt IDs with `/tokenize` and checks the channel carrying a single generated token. Workspace formatting and Clippy with warnings denied passed for the modified crates.

## Debrief

Compare raw and visible timestamps on the same drained stream. Holding the warm suffix length fixed isolates the savings of two decode steps. Holding the user text fixed also captures the cost of two extra prompt positions. For another checkpoint revision, inspect its template, parser selection and soft-switch tokenization before extending the exact match.
