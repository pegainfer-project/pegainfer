> **TL;DR:** Single-GPU Qwen3 compiles constraints off the scheduler thread, masks logits before selection and commits only emitted tokens, including during speculative verify. TP and decode overlap reject constraints.
>
> **Last touched:** 2026-12

## Request lifecycle

Rust callers keep the original `Request` fields. `SchedulerHandle::submit(request)` and `submit_with_retire_guard` default to unconstrained decoding. Use `submit_with_grammar(request, constraint)` to opt in. The submission envelope carries the constraint to the scheduler, including when a request wakes an idle driver.

On supported Qwen3 configurations, startup loads the grammar tokenizer trie before the scheduler thread starts. If import fails, the engine logs a warning and disables structured outputs. Ordinary requests can still run.

The HTTP routes accept `structured_outputs` on all three endpoints. Use `response_format` for Completions and Chat, and `text.format` for Responses. Sending the format to the wrong endpoint, using legacy `guided_*` parameters or passing a top-level `grammar` returns 400. For structured Chat, the server sets `chat_template_kwargs.enable_thinking` to false before rendering the prompt so the answer goes to `message.content`. Explicitly enabling thinking conflicts with masking from the first generated token.

A dedicated CPU worker compiles the grammar and computes its first mask before KV prefetch or admission. A bounded channel feeds the worker, which caches up to 64 pristine parser templates. Each request gets an independent session. While compilation is pending, ordinary requests can run and adapter changes wait. Cancelling a queued request closes its reply channel. The worker skips cancelled jobs and discards results that arrive after cancellation.

A parser failure before admission rejects that request. During prefill, decode or speculative verification, the sampler records parser errors on the affected session and preserves the batch layout. The scheduler discards that request’s output for the step, reports failure and releases its state. Other requests continue. A shared execution failure still affects every request in the step.

The session follows the request across prefill, decode and batch compaction. Unfinished prefill chunks and prompt scoring never consume the grammar. Cancellation and retirement release the session. Two live requests must never share a session.

For each final prefill or decode row, the sampler packs one bit per token into 32-bit words. Unconstrained rows allow every real token. The CUDA kernel sets denied logits and padded columns to negative infinity before argmax, temperature, top-k, top-p and min-p. Completion logprobs use the masked logits. Fully unconstrained batches bypass mask construction.

## Speculative verify

For a span `[confirmed, d1, …, dK]`, row j predicts the token after the first j drafts. The confirmed token is already committed. The matcher temporarily walks allowed drafts and records each row’s mask. A refused draft or EOS ends the walk because no later row can contribute to the accepted prefix.

The target applies those masks before token selection or probability-ratio acceptance. After terminal truncation and successful context recording, the sampler rolls back the walk and commits exactly the emitted tokens. A failed verify aborts open speculations. The drafter itself is unconstrained, so rejected proposals can reduce acceptance. Constrained batches skip hedged multi-chain verification.

## Scope and validation

Supported constraints include JSON schema, JSON object, regex, choice, Lark and a subset of modern structural tags. HTTP and Rust share the same conversion from the tag’s `format` tree to Lark. Legacy `structures` / `triggers`, unsupported structural options and schema-level `x-guidance` overrides are rejected. Automatic tool dispatch is outside this path.

Only the primary model EOS can finish a constrained generation, and only when the parser accepts the prefix. Every mask excludes secondary model stops, including those referenced by raw token ID in Lark. If no continuation remains, that request fails. Stop strings, custom stop IDs and ignored EOS are rejected. A length limit can still truncate a valid prefix and reports a length finish.

Use the sampler’s `grammar`, `guided_sampling` and `speculation` tests for parser isolation, row packing, GPU filtering and rollback. For a release check, set `PEGAINFER_TEST_MODEL_PATH` to real Qwen3 weights and run the `guided_decoding` and `hf_golden_gate` integration tests. Run `guided_http.py` for streaming and recovery, then compare plain and DFlash servers with `guided_spec_http.py`. Check grammar conformance separately from exact text equality.
