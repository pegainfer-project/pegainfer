# Qwen4-35B-A3B-FP8

> **TL;DR:** `Qwen/Qwen4-35B-A3B-FP8` (revision `7e689cc8`) is the **same architecture** as Qwen3.8-Flash-Next — the two transformers modules diff class for class, so this line serves it under a second identity (`qwen4_moe` / `qwen4_moe_text`, `Qwen4MoeForConditionalGeneration`) with only config-derived widths differing: hidden 2048 (stream 8192), 40 layers (30 GDN + 10 full), 256 experts top-8, GDN 16/32 heads, 16 query and 2 K/V heads. Its routed experts and n-gram table are **fp8**: the experts carry per-128×128-block f32 `weight_scale_inv` and stay e4m3 in HBM, because a dequantized bank would be 64 GB against a 48 GB card; a new grouped GEMM dequantizes each tile with its block scale and computes in bf16, which is upstream's `dequantize=True` numerics. The tensor contract derived from its own config matches all 64,361 shard headers (62,463 text tensors + 333 vision + 1,565 MTP), checked once against the real checkpoint and recorded below rather than guarded by CI; four kernels gained a second instantiation — MoE route `(256, 8)`, QSA sparse attention `(16, 2)`, PLE block `(2048, 4)`, plus the fp8 grouped GEMM — each behind its own host-oracle gate. **Verified on real weights**: on an RTX 6000D (sm_120, CUDA 12.8) the CPU contract/geometry tests, all kernel gates, the layer-0 loader/bank-layout check and the layer 0/3 model gate (8 decode steps against transformers 5.27) pass. The grouped expert GEMM is tuned on that same card: two pipelined tile shapes chosen from the batch's rows per expert, and a plan launch cut from 10 to 4 µs with the grid tightened to the active-expert bound, both bit-identical to the previous version; 1.7–3.0× per leg from 1 to 4096 prompt tokens. **The full 40-layer model serves on one 6000D**: ~35 s to load ~35.3 GiB, 54–56 output tok/s single-stream (TPOT 16 ms, TTFT 273–324 ms). Batching is the open engine-side item — at two or more slots the decode step costs ~250 ms, so aggregate throughput stays below single-stream — and against vLLM 0.34 on the same weights (same prompts, greedy, no MTP, prefix caching off) vLLM is 2.3–2.6× faster single-stream and reaches 676 output tok/s at eight requests.
>
> **Last touched:** 2026-12

## The freeze

| | |
| --- | --- |
| Repo / revision | `Qwen/Qwen4-35B-A3B-FP8` @ `7e689cc8aa1658cac9c3186dacd502852f312385` |
| Access | public, non-gated |
| Size | 33 shards, 60.2 GB, 64,361 tensor keys |
| Identity | `model_type: qwen4_moe`, `architectures: [Qwen4MoeForConditionalGeneration]`, `text_config.model_type: qwen4_moe_text` |
| Reference impl | `transformers/models/qwen4_moe/` (generated from `modular_qwen4_moe.py`); the checkpoint declares `transformers_version: 5.26.0.dev0` |

`pegainfer-qwen4/tests/frozen_config_qwen4_moe.json` is the revision's real `config.json` and a test re-hashes it, as the Flash-Next fixture does.

**The tensor contract was checked against the real checkpoint once, and that check lives here rather than in CI.** `scripts/accuracy/qwen4_frozen_tensors.py --repo Qwen/Qwen4-35B-A3B-FP8 --revision 7e689cc8…` reads every shard header and prints the set the contract has to equal; at this revision that is **64,361 tensors: 62,463 text (exactly what `Config` derives), 333 vision and 1,565 MTP (both skipped)**. Even compressed, the snapshot of those headers is ~180 KB of generated JSON that only one test would ever read, and its diff is 64k lines, so the evidence is recorded here and in the PR instead. **What this costs:** nothing in CI pins the derived contract to the checkpoint any more — a `schema.rs` change that drifts from the real tensor set stays green until a checkpoint is loaded, where `weights::check_layer_contract` still holds every layer it reads against the derived contract. To re-run the one-time check, point the tool at the revision and compare its counts with the numbers above.

## Same architecture, different widths

The two references are not merely similar: `modeling_qwen4_exp.py` and `modeling_qwen4_moe.py`, normalized for the family name, have **identical class bodies** for `TextAttention`, `TextDecoderLayer`, `TextExperts`, `TextTopKRouter`, `TextQSAIndexer`, `TextNGramEmbedding`, `TextPLELayer`, `TextGatedDeltaNet`, `TextRMSNorm`, `TextRMSNormGated`, `TextRotaryEmbedding`, `TextModel`, `TextSparseMoeBlock` and `TextGatedResidual`. The only differences in the whole file are docstrings, the vision/MTP wrappers, and one regex (`^mtp.*` → `^mtp\.`). So the line's kernels and pipeline are shared as-is; what changed is every width, and those are config-derived.

| | Flash-Next | 35B-A3B-FP8 |
| --- | --- | --- |
| `hidden_size` / stream | 2560 / 10240 | 2048 / 8192 |
| layers (GDN + full) | 48 (36 + 12) | 40 (30 + 10) |
| attention heads / K/V | 24 / 2 (GQA 12) | 16 / 2 (GQA 8) |
| GDN key / value heads | 16 / 48 | 16 / 32 |
| experts / top-k | 512 / 10 | 256 / 8 |
| `moe_intermediate_size` | 1280 | 512 |
| n-gram rows / head dim | 320,001,536 / 160 | 160,003,584 / 128 |
| routed-expert storage | fused bf16 stacks | per-expert e4m3 + block scales |

GQA 8 is in `SUPPORTED_GQA_GROUP_SIZES`, so this checkpoint's decode could use the compiled batch-decode path where Flash-Next's group 12 could not; the line still routes decode through the prefill kernel, which is unchanged behaviour.

## What fp8 means here

`quantization_config` is `quant_method: fp8`, `weight_block_size: [128, 128]`, `activation_scheme: dynamic`, `weight_per_tensor: false`, with 809 `modules_to_not_convert` entries and one `modules_to_convert` (`ple.ple_embedding.ngram_embedding`). Only two things in the text model are converted:

- **The routed experts**, one tensor per expert: `mlp.experts.{e}.{gate,up,down}_proj.weight` in e4m3 and a matching f32 `weight_scale_inv` of `[ceil(rows/128), ceil(cols/128)]`. Upstream's fp8 path allocates per-expert projections (`finegrained_fp8.allocate_expert_projections`), which is why a quantized checkpoint has no fused `gate_up_proj` stack — the contract branches on `quantization_config` rather than on a name it cannot see.
- **The n-gram table**, 128 e4m3 shards plus one bf16 scalar `ngram_embedding.weight_scale`; upstream's `FP8Embedding` dequantizes with `rows.to(bf16) * weight_scale`.

Everything else — the attention projections, the GDN projections, the hyper-connection mixes, the PLE projections, the router, the shared expert, the embedding and the head — stays bf16.

**Storage stays e4m3.** 40 layers of routed experts are 30.0 GiB in e4m3 and 60 GiB dequantized; with the 5.25 GiB of bf16 text weights that is ~35.3 GiB resident, which is what makes one 48 GB L20 the target. The new `csrc/qwen4/qwen4_moe_grouped_fp8.cu` therefore reads the e4m3 bank directly: a one-block plan kernel turns `indptr` into a prefix sum of per-expert tile counts, each block resolves its own `(expert, row tile, column tile)` by binary search, and each tile is dequantized to bf16 in registers with the one scale its 128-aligned extent needs. The loader fuses the per-expert gate and up tensors into the `[experts, 2·I, H]` bank the kernel expects — the fused scale grid is the concatenation of the two per-part grids, which is exactly the row-block index the kernel computes.

**Numerics.** `bf16(f32(e4m3) · f32(scale))` is what upstream's `Fp8Dequantize` produces under `dequantize=True` (both operands promoted to f32, the product rounded once to bf16), so this path is bit-identical to a dequantized bf16 bank and differs from one only by the GEMM's accumulation order — the same bound the bf16 grouped path already carries against the per-expert cuBLAS loop. It is *not* an fp8-kernel numerics: activations stay bf16, so the reference for a gate must be dumped with `dequantize=True` (or on CPU), which is what a CPU reference would do anyway.

The n-gram table never reaches the device: `NgramRows` maps the shards and gathers a token's 16 rows on the host, decoding e4m3 and applying the scalar scale there.

## Gates

Contract and geometry, no device needed (`cargo test --release -p pegainfer-qwen4 --lib`):

- `the_moe_revision_derives_the_measured_geometry` — 10 + 30 layers, rotary 64, PLE on `layers.1`, 16 heads of 128, 160,003,086 rows padded to 160,003,584 across 128 shards of 1,250,028.
- `the_fp8_sibling_is_served` / `an_unloaded_quantization_scheme_fails_closed` — the fp8 block is accepted; nvfp4, per-tensor weights, a non-square block, a static activation scheme and a missing `weight_block_size` are all refused, and a block that disagrees between the two levels is refused.

Not in CI: the derived contract against the real checkpoint's 64,361 headers, the n-gram primes against the checkpoint's stored `I64[16]` vectors, and the fp8 bank against the checkpoint's own bytes (that last one is `weights::tests::the_fp8_bank_is_the_checkpoints_own_bytes`, env-gated on a real checkpoint directory). All three were run and passed; see the freeze section and the verification section.

Kernel gates on device (`cargo test --release -p pegainfer-kernels --features qwen4 --test …`):

| Test | Geometry | Measured |
| --- | --- | --- |
| `qwen4_moe_grouped_fp8_parity` | 8 experts, both leg shapes (`[2·512, 2048]`, `[2048, 512]`), decode- and prefill-sized batches | max \|diff\| 8.0e0 over a 3.5e3 peak (bound 1.4e1) on both batch sizes; swapped-scale control 2.0e3 |
| `qwen4_moe_route_geometries` | (512, 10) and (256, 8) | weights and ids **bitwise** against the reference sequence, renorm on and off |
| `qwen4_qsa_sparse_attention_geometries` | (24, 2) and (16, 2) | 6.0e-4 and 8.2e-4 over a 0.26 peak (bound 3.6e-3); bent-mask control 3.8e-2 |
| `qwen4_ple_block_geometries` | (2560, 4) and (2048, 4) | 3.1e-2 and 1.6e-2 over a 7.5 peak (bound 1.5e-1) |

The existing Flash-Next gates (`qwen4_moe_block_gate`, `qwen4_qsa_indexer_score_parity`, the two trap tests) still pass unchanged, which is what says the first instantiation survived the templating.

## Tuned tiles

The first version of this kernel was correctness-first: one 64×64×32 tile, one staged buffer, one multiply-and-round per weight. It now runs one pipelined body at two tile shapes, chosen on the host from the batch's routed rows per expert (`pairs / experts`): under 32 rows a 16-row tile with a 128-wide reduction step, at or above it a 32-row tile with a 64-wide one. Both issue the next reduction step's global loads into registers while the current one multiplies, and the dequantization and shared-memory store happen on values already in flight. The narrow shape can afford the wide step — it halves its barriers per pass — while the taller shape's 64-wide step keeps the register and shared-memory footprint low enough to leave more resident. Every shape accumulates in ascending 16-element steps, so the choice changes only speed: at both batch densities the two bodies reproduce the original kernel's output bit for bit (memcmp over both legs at seven batch sizes), and the parity gate's numbers did not move.

Same-context A/B on one RTX 6000D (sm_120, CUDA 12.8, 2430 MHz; p50 of 21 samples of 10 launches after 5 warmup; the 10 µs plan launch of that round is inside every number; a 512 MiB device-to-device copy measures 1273 GB/s). Per leg, ms:

| batch tokens | pairs | rows/expert | gate_up (`[1024, 2048]`) | down (`[2048, 512]`) |
| --- | --- | --- | --- | --- |
| 1 | 8 | 0.03 | 0.060 → 0.027 (2.2×) | 0.027 → 0.021 (1.3×) |
| 8 | 64 | 0.25 | 0.239 → 0.085 (2.8×) | 0.089 → 0.046 (1.9×) |
| 32 | 256 | 1.0 | 0.771 → 0.280 (2.8×) | 0.292 → 0.161 (1.8×) |
| 128 | 1024 | 4.0 | 1.128 → 0.424 (2.7×) | 0.426 → 0.231 (1.8×) |
| 512 | 4096 | 16 | 1.185 → 0.465 (2.5×) | 0.459 → 0.266 (1.7×) |
| 2048 | 16384 | 64 | 1.590 → 0.761 (2.1×) | 0.738 → 0.438 (1.7×) |
| 4096 | 32768 | 128 | 2.377 → 1.216 (2.0×) | 1.219 → 0.721 (1.7×) |

"Batch tokens" is the forward's row count; the engine's batched decode enters the same kernel with one row per live slot, so 8 at the 8-slot ceiling. The rows per expert are the uniform-routing mean; a skewed control (a power law over the expert index, the same comparison) leaves every shape ahead of the original kernel.

The sweep also says why the tile moves with the batch. A 64-row tile is 3–12% behind the dispatched one at 2048+ tokens but far behind at decode-sized batches, where its padded rows cost more than the weight panels it saves; a 128-row tile with a 32-wide step, the only 128-row shape that fits, is 60–85% behind at 4096 tokens; and the wider shapes — 128 rows or 128 columns at a 64-wide step, or 64 rows at a 128-wide step — exceed the 48 KB of static shared memory once the f32 epilogue is counted, so they were not candidates. The non-prefetched body at the same tile shape is 10–55% behind once the batch carries real rows.

### The plan launch

Every leg used to open with a one-thread plan kernel that walked all 256 experts with a dependent load each; on this card that was 10 µs, a fixed cost that at a one-token batch was a quarter to a half of the whole leg. It now loads `indptr` in one coalesced burst into shared memory and runs a warp-inclusive scan 32 experts at a time: 4 µs, essentially the launch itself. The GEMM's grid also tightened from `ceil(pairs / kBlockM) + experts` to `+ min(experts, pairs)` row tiles — every active expert owns at least one row — so at decode the launch no longer carries thousands of blocks that exit on their first read. Neither moves a tile index or an accumulation: the bench is bitwise against the previous kernel at all 14 cases under uniform and skewed routing, and the parity gate's numbers did not move.

Folding the plan into the GEMM (each block deriving the offsets from `indptr` in shared memory) was measured too, and rejected: it removes the last launch and takes the one-token legs from 0.021/0.014 to 0.019/0.011 ms, but every block then pays the 2 KB burst even when it exits, and the down leg (32 column tiles) regresses to 0.283 ms at 512 tokens and 0.740 ms at 4096 against 0.257 and 0.706 here.

Same context and protocol as the table above, ms:

| batch tokens | gate_up | down |
| --- | --- | --- |
| 1 | 0.027 → 0.021 (1.29×) | 0.021 → 0.014 (1.50×) |
| 8 | 0.085 → 0.079 (1.08×) | 0.046 → 0.039 (1.18×) |
| 32 | 0.279 → 0.271 (1.03×) | 0.161 → 0.154 (1.05×) |
| 128 | 0.424 → 0.413 (1.03×) | 0.231 → 0.221 (1.05×) |
| 512 | 0.465 → 0.453 (1.03×) | 0.266 → 0.257 (1.04×) |
| 2048 | 0.758 → 0.746 (1.02×) | 0.425 → 0.410 (1.04×) |
| 4096 | 1.218 → 1.214 (1.00×) | 0.720 → 0.706 (1.02×) |

The skewed control moves the same way (one token 0.027/0.021 → 0.021/0.014 ms; eight tokens 0.067/0.043 → 0.056/0.037 ms).

## Verification on the real checkpoint

Run on one **RTX 6000D** (sm_120, 85,651 MiB) with CUDA 12.8, torch 2.11.0+cu128, Triton 3.6.0 and transformers 5.27.0.dev0. The full checkpoint is 60.2 GB and the machine's writable storage could not hold it, so the model gate used a **subset checkpoint**: the bookends (embedding, top-level mixer, head) and every tensor of layers 0 and 3, pulled byte for byte from the frozen revision and repacked into one safetensors file (3,121 tensors, 1.79 GB of tensor data).

- **Contract and geometry** — every CPU test in the crate passes on that card. The full 64,361-header contract was checked there by hand (the snapshot test was retired, see the freeze section).
- **Kernel gates** — all six qwen4 test binaries pass on sm_120, with the same numbers as the local sm_120 run above.
- **The plan rewrite** — on sm_120 the fp8 parity gate keeps its exact numbers (both tile shapes, both batch densities, the swapped-scale control outside the bound), `compute-sanitizer --tool memcheck` and `--tool racecheck` report 0 errors / 0 hazards, and on the 6000D the new kernel's output is bitwise the previous one's at all 14 bench cases, uniform and skewed routing.
- **The loader on real weights** — `weights::tests::the_fp8_bank_is_the_checkpoints_own_bytes` loads layer 0 from the subset and holds experts 0, 1, 127 and 255: the fused bank's gate/up/down bytes and the stacked block-scale grids equal the checkpoint's own tensors bit for bit. This is the check that the per-expert fp8 storage is laid out the way the grouped GEMM reads it.
- **The model gate** — `model::golden_gate` passes on layers 0 and 3 over a 24-token prefill and 8 decode steps, holding every recorded stage against the reference's own accelerator-vs-CPU floor. The engine's own chain's argmax agrees with the reference at every decode step.

The reference dump needed three API adaptations for transformers 5.27, all in `scripts/accuracy/qwen4_layer_golden.py` and selected by feature detection so the 5.16 path still works: the QSA indexer consumes a cumulative-count mask with a leading zero; decode passes only the current rows of the RoPE tables; and the indexer's integer top-k indices are converted back to the additive kept-token mask the gate already consumes.

## Serving on one RTX 6000D

The whole 60.2 GB checkpoint now serves from one **RTX 6000D** (85,651 MiB, driver 580.126, CUDA 12.8) through the repo's OpenAI-compatible frontend: the 40 layers load in ~35 s, ~35.3 GiB stay resident on the card and the 20.5 GB n-gram table stays mapped on the host. The engine keeps its two logits-free reads of the checkpoint: all 55 files were verified against the frozen revision's LFS sha256 before the run.

Workload and control variables, identical for both arms: 32 requests per point, greedy (`temperature=0`), `ignore_eos` so every completion is exactly 128 tokens, the same synthetic prompts (seed 512), no speculative decoding or MTP anywhere, prefix caching off (the engine has none; vLLM ran `--no-enable-prefix-caching`), one card. TTFT is request start to first streamed token; TPOT is (latency − TTFT)/(completion − 1), p50 over 32 requests.

| point | engine TTFT p50/p95 | engine TPOT | engine out tok/s | vLLM 0.34 TTFT p50/p95 | vLLM TPOT | vLLM out tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| 76-token prompt, c=1 | 273 / 274 ms | 16.0 ms | 55.6 | 28 / 43 ms | 6.9 ms | 142.6 |
| 600-token prompt, c=1 | 324 / 327 ms | 15.9 ms | 54.5 | 86 / 126 ms | 6.7 ms | 135.3 |
| 600-token prompt, c=2 | 616 / 900 ms | 244 ms | 8.1 | 160 / 170 ms | 7.3 ms | 234.7 |
| 600-token prompt, c=4 | 1121 / 1450 ms | 251 ms | 15.5 | 186 / 1001 ms | 8.4 ms | 379.0 |
| 600-token prompt, c=8 | 1127 / 3714 ms | 263 ms | 29.4 | 256 / 265 ms | 9.9 ms | 676.3 |

vLLM ran the **same weights natively** under its registered `Qwen4Exp*` identity: 0.34's registry has no `Qwen4Moe*` alias, and this PR's finding is that the two identities are the same architecture at different widths, so a copy of `config.json` with `architectures`/`model_type` renamed to the registered identity is enough — the weights and every width are the checkpoint's own. It loaded the experts as fp8 too (36.3 GiB, Triton fp8 MoE backend; no tuned config for `E=256, N=512` on this card, so it used the default one) and kept the n-gram table pinned on the host like this engine does. It used its default CUDA-graph capture; the engine serves eagerly.

What the table says:

- **Single-stream**, vLLM is 2.4–2.6× faster on TTFT and 2.3× on TPOT. The gap is the engine's eager 40-layer path — one prompt admitted per step, decode through the prefill attention kernel, no graph capture — not the fp8 expert GEMM, whose per-shape A/B is above. The table predates the decode step's CUDA Graphs.
- **Batching does not pay yet in the engine.** At two or more slots the decode step costs ~244–263 ms instead of 16 ms, a ~15× jump that is flat in context (the same 244 ms at a 76-token prompt) and flat in batch (244/251/263 ms at 2/4/8 slots), so aggregate throughput stays below the single-stream rate. `ple_forward` re-runs each slot's whole history every step and decode attention goes through the prefill kernel; attributing the flat ~230 ms is the next engine-side task. vLLM scales the other way: 135 → 676 output tok/s from one to eight requests.
- Both arms produced coherent greedy text. Their outputs differ (different MoE and attention accumulation orders), so this is a latency/throughput comparison; the accuracy evidence is the gate list above.

## Still open

- **The flat ~230 ms decode step at two or more slots** is the biggest serving item: it makes batching a loss today and is where the 2–23× gap to vLLM at c≥2 comes from.
- **The full-checkpoint model gate is still not run.** The layer 0/3 gate exercises both layer kinds, the fp8 MoE, the GDN, QSA dense attention and the bookends, but not the n-gram layer or a 40-layer chain; the serving run above shows the 40-layer chain produces coherent tokens but is not a logits gate.
- **The L20 itself is still unmeasured.** Another 48 GB card, the RTX 6000 Ada, serves 8 slots: 44.5 GiB are resident before the first request, and since the prefill runs in 2048 token chunks, a 32700 token prompt and eight 16000 token prompts at once both complete. Prefilled whole, a 16000 token prompt ran out of memory there.
- **Split-K for the smallest batches is the one decode lever left in the kernel.** At one token the six to eight active experts carry the leg at 0.6–0.8 TB/s of effective weight reads against the 1273 GB/s copy probe, because most SMs have no tile; going wider needs a second accumulation stage, which would give up the bit-identical output the line has held so far.
- **A bf16 sibling of this checkpoint** would want 60 GiB of experts and so only fits an 84 GB card; the fused-stack path it would take is the unchanged Flash-Next one.
