# Qwen3.5 Single-GPU Capacity Model and Dual Decode Cohorts

> **TL;DR:** `ServingCapacity::plan` accounts for every fixed allocation
> (recurrent state pool, prefix snapshots, per-cohort graph buffers, prefill
> scratch, 512 MiB workspace) before it sizes the KV pool, and fails startup with
> the full ledger rather than silently shrinking `max_resident` or the served
> context. The served context ceiling is `--qwen35-max-model-len <TOKENS>`
> (default: the checkpoint's `max_position_embeddings`), and it sets both the
> minimum KV reservation and the executable context limit, so a short-context
> deployment does not reserve KV for 262,144 tokens. A single GPU can hold two
> 64-row cohorts (128 resident); below 64 concurrent requests only cohort A runs,
> and once the survivors of a burst fit one cohort and A owns free slots for
> them, they are repacked into A so both decode in the same step.
>
> **Last touched:** 2026-12

## Startup Accounting

`pegainfer-qwen35/src/capacity.rs` resolves the whole launch budget before the
weights are loaded. Fixed terms:

- recurrent state: `state_slots` × per-slot recurrent + conv state
  (`49,125 MiB` per slot for 4B), plus padding and `tp_graph` slots;
- prefix snapshots: `--qwen35-prefix-cache-mib` worth of slots;
- graph buffers: one bucket set per cohort (two cohorts on a single GPU);
- prefill scratch, derived from `--max-prefill-tokens`;
- runtime workspace: 512 MiB.

KV then gets the remainder with a 0.90 headroom factor, floored at one
full-length sequence plus one page. If fixed bytes plus that floor exceed free
memory, startup refuses:

```text
insufficient device memory for Qwen3.5 (single_gpu): {...} MiB free, need at least
{...} MiB [recurrent_state=... prefix_snapshots=... graph_buffers=... (2 cohort(s)
buckets=[...]) prefill_scratch=... workspace=... min_kv=... ({n} pages for
max_model_len={m})]; refusing to silently downgrade max_resident={r} or
max_model_len={m}; lower --max-model-len, --max-resident, --decode-width, or
--qwen35-prefix-cache-mib
```

`log_ledger` prints the same fields on every start, so a capacity change is
visible in the boot log instead of at the first allocation failure.

## Served Context Ceiling

`--qwen35-max-model-len <TOKENS>` lowers the ceiling below the checkpoint's
`max_position_embeddings`. The resolved ceiling feeds three places: the minimum
KV reservation above, the per-request admission cap in `admit_pending_requests`,
and `EngineInfo.servable_len`. Values above the checkpoint are rejected (not
clamped) because they promise context the checkpoint cannot serve; zero is
rejected by name. Both checks run in the model line's `validate`, before any
weights are read; `ServingCapacity::plan` repeats them so a direct API call
cannot skip them.

## Two 64-Row Cohorts

A single GPU with `--max-resident 128` builds cohort A and cohort B, each a
64-row CUDA-Graph decode cohort with its own recurrent state pool. Admission
fills A first, so `c <= 64` runs exactly one cohort and behaves like the
single-cohort engine. When both cohorts hold rows the turn cursor strictly
alternates A and B: one step advances one cohort.

That alternation costs the survivors of a burst. Two requests left alive, one in
each cohort, decode one row per step, so the interval between decoded tokens
doubles. `repack_survivors_into_cohort_a` runs after retirement in every step: if
both cohorts hold rows, the total fits one decode width, and A owns a free slot
for every cohort-B survivor, it copies each cohort-B request's recurrent and conv
state into a cohort-A slot and moves the request into A. Unfinished prefills
already own their slots, so a drained decoder's slot can belong to a replacement
prompt; the repack waits for that prefill to release the slot instead of
allocating into an occupied cohort. KV pages stay with the request; only the
state slots migrate. A packed pair then rides one step.

Measured on 1x H20 96 GB, Qwen3.5-4B, 256-token generations, engine-level (no
HTTP): a pair admitted together decodes at `4.01 ms`/token; a pair that survives
a 65-request burst at `7.36 ms`/token before the repack (`1.82x`) and
`3.96 ms`/token after it (`0.99x`).

## Invariants

- Slot conservation: free + active + prefilling + inflight equals `max_resident`
  on every step (`debug_assert_slot_conservation`).
- State moves between cohorts only between steps, after retirement; the
  cohort-B slot returns to its free list and `alloc_prefill_state` resets it
  before the next request takes it, so no stale state survives a repack.
- TP keeps one cohort (`max_resident == decode_width`) and never repacks.

## Evidence

```bash
# capacity model, ceiling rejection, cohort selection, survivor packing
cargo test --release -p pegainfer-qwen35 --features qwen35 --lib -- --skip e2e

# cohort engine e2e on a GPU with the 4B checkpoint
PEGAINFER_TEST_MODEL_PATH=$HOME/models/Qwen3.5-4B \
  cargo test --release -p pegainfer-qwen35 --features qwen35 --lib -- \
  dual_cohort --test-threads=1
```

`test_e2e_qwen35_dual_cohort_burst_drain_repacks_survivors` asserts the drained
pair stays within `1.35x` of the packed pair's interval; the c128 tests assert
that a request's whole generated sequence matches a greedy reference after slot
retirement and reuse, which is what catches a mis-mapped or stale recurrent
state that the first token alone cannot show.
