> **TL;DR:** Single-GPU Qwen3 masks logits before selection and advances each grammar only by emitted tokens, including during speculative verify. TP and decode overlap reject constraints.
>
> **Last touched:** 2026-12

## Request lifecycle

Rust callers keep the original `Request` fields. `SchedulerHandle::submit(request)` and `submit_with_retire_guard` default to unconstrained decoding. Use `submit_with_grammar(request, constraint)` to opt in. The submission envelope carries the constraint to the scheduler, including when a request wakes an idle driver.

On supported Qwen3 configurations, startup loads the grammar tokenizer trie before the scheduler thread starts. If import fails, the engine logs a warning and disables structured outputs. Ordinary requests can still run.

The vLLM bridge translates `structured_outputs`, `response_format` and the Responses API’s `text.format` into a descriptor. Qwen3 compiles the grammar and computes its first mask before KV admission. A bounded cache holds 64 pristine parser templates, and every request gets an independent session.

A parser failure before admission rejects that request. During prefill, decode or speculative verification, the sampler records parser errors on the affected session and preserves the batch layout. The scheduler discards that request’s output for the step, reports failure and releases its state. Other requests continue. A shared execution failure still affects every request in the step.

The session follows the request across prefill, decode and batch compaction. Unfinished prefill chunks and prompt scoring never consume the grammar. Cancellation and retirement release the session. Two live requests must never share a session.

For each final prefill or decode row, the sampler packs one bit per token into 32-bit words. Unconstrained rows allow every real token. The CUDA kernel sets denied logits and padded columns to negative infinity before argmax, temperature, top-k, top-p and min-p. Completion logprobs use the masked logits. Fully unconstrained batches bypass mask construction.

## Speculative verify

For a span `[confirmed, d1, …, dK]`, row j predicts the token after the first j drafts. The confirmed token is already committed. The matcher temporarily walks allowed drafts and records each row’s mask. A refused draft or EOS ends the walk because no later row can contribute to the accepted prefix.

The target applies those masks before token selection or probability-ratio acceptance. After terminal truncation and successful context recording, the sampler rolls back the walk and commits exactly the emitted tokens. A failed verify aborts open speculations. The drafter itself is unconstrained, so rejected proposals can reduce acceptance. Constrained batches skip hedged multi-chain verification.

## Scope and validation

Supported constraints include JSON schema, JSON object, regex, choice, Lark and a subset of structural tags for Qwen3 reasoning. Automatic tool dispatch is outside this path. Stop strings, custom stop IDs, ignored EOS and unsupported structural options are rejected. A length limit can still truncate a valid prefix.

Use the sampler’s `grammar`, `guided_sampling` and `speculation` tests for parser isolation, row packing, GPU filtering and rollback. For a release check, set `PEGAINFER_TEST_MODEL_PATH` to real Qwen3 weights and run the `guided_decoding` and `hf_golden_gate` integration tests. Run `guided_http.py` for streaming and recovery, then compare plain and DFlash servers with `guided_spec_http.py`. Check grammar conformance separately from exact text equality.
