// Qwen3.8-Flash-Next PLE block (per-layer embedding), the device half.
//
// Frozen semantics: transformers 5.16.1 `qwen4_exp`,
// `Qwen4ExpTextPLELayer.forward`. From the two recorded projections and the
// residual stream, over `hc_count` hyper-connection branches of `hidden_size`
// channels each (`width = hc_count * hidden_size`):
//
//   k = (1 + w_key)   RMSNorm_2560(key)      // grouped: one norm per branch
//   q = (1 + w_query) RMSNorm_2560(hidden)   // grouped, same split
//   dot_rg   = sum_j bf16(k[r,g,j] * q[r,g,j])          // bf16 per product
//   pre_rg   = bf16(bf16(dot_rg) / sqrt(hidden_size))   // TWO roundings
//   gate_rg  = bf16(bf16(max(|pre_rg|, 1e-6)).sqrt() * sign(pre_rg))
//   gated    = bf16(sigmoid(gate_rg) * value[r])        // value broadcast over g
//   c        = (1 + w_conv) RMSNorm_2560(gated)
//   out[r,ch]= bf16(gated[r,ch] + silu(bf16(dilated_causal_conv1d(c)[r,ch])))
//
// The conv is depthwise over `width` channels, kernel 4, dilation `ngram_size`
// (3), so its receptive field is `(kernel - 1) * dilation + 1 = 10` rows and its
// zero initial state is the 9 rows before the sequence.
//
// Three things here are easy to get wrong and are the reason the rounding points
// are spelled out above:
//
//   * The gate rounds TWICE around the `1 / sqrt(hidden_size)` divide: the group
//     sum to bf16 first, the quotient to bf16 second. Collapsing them is worth
//     ~1 ulp on every gate. It is a divide by `sqrt_hidden`, not a multiply by a
//     reciprocal — the two round differently, which is why `sqrt_hidden` is an
//     argument rather than a compiled constant: the caller computes it the way
//     the reference does.
//   * The sqrt is SIGNED. `abs().clamp_min(1e-6).sqrt()` loses the sign, and the
//     reference restores it with `torch.sign` — which is 0 at 0, not 1, so a zero
//     gate sigmoid's to exactly 0.5 rather than to `sigmoid(1e-3)`.
//   * The dot is per BRANCH (2560), not per stream (10240). One gate per
//     branch, and all four branches then scale the SAME `value` row.
//
// All three grouped norms are the grouped `(1 + w)` RMSNorm entry point,
// `rms_norm_grouped_offset_cuda`, called once per norm from the Rust ops layer.
// A row of this stream is one branch-major group after another, which is exactly
// that entry point's layout: it reduces each `hidden_size`-wide group on its own
// and indexes the weight by the row's global column, so the stream is read in
// place and nothing is transposed. The block's two element-wise passes therefore
// work in the stream's own row-major layout rather than a branch-major copy.
//
// Target: the sm_89-first portable subset — no TMA, no cluster, no wgmma. All
// three kernels are SIMT: two are element-wise copies/maps and the third is a
// 2560-wide dot with a shuffle-and-shared-memory block reduction, a shape an
// `m16n8k16` body cannot tile without padding one row to sixteen.

#include "../common.cuh"
#include "../shared/ffi_guard.cuh"

#include <climits>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

// The block is compiled per (hidden_size, hc_count) pair: the gate reduces a
// branch's `hidden` channels and every buffer is the `hidden * hc_count` stream,
// so both are template parameters. The two instantiations below are the two
// checkpoints this line serves.
//   (2560, 4)  Qwen3.8-Flash-Next, stream 10240
//   (2048, 4)  Qwen4-35B-A3B-FP8, stream 8192
constexpr int kConvKernel = 4;  // ple_conv_kernel_size
// The reference's `clamp_min(1e-6)` on the gate's magnitude.
constexpr float kGateClampMin = 1.0e-6f;
// One CTA per (row, branch) for the gate; 256 threads over 2560 channels is 10
// elements per thread, and 8 warps keeps the cross-warp reduction one round.
constexpr int kGateThreads = 256;
constexpr int kGateWarps = kGateThreads / WARP_SIZE;
// Element-wise passes: 256 lanes over a width that is a multiple of 32, so a
// warp always covers consecutive channels.
constexpr int kMapThreads = 256;

// The two geometry invariants live with the kernels that depend on them: a warp
// must cover whole channels of the stream, and the gate CTA must tile a branch's
// group. Both hold for the instantiated pairs.

// Round to bf16 and back, which is what the reference does every time a
// submodule boundary is crossed. Written out rather than left to the compiler
// because the rounding IS the semantics.
__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16(value));
}

// `torch.sign`: 0 at zero (and at -0.0), unlike a `copysign`-style restore.
__device__ __forceinline__ float torch_sign(float value) {
  return static_cast<float>(value > 0.0f) - static_cast<float>(value < 0.0f);
}

// Sum over the whole CTA, left in every thread: the gate scalar is uniform
// across the CTA and each thread then writes its own channels, so broadcasting
// it through shared memory costs one barrier and saves a second reduce.
__device__ __forceinline__ float block_all_sum(float value, float* shared) {
  value = warp_reduce_sum(value);
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kGateWarps; ++w) {
    total += shared[w];
  }
  return total;
}

// One gate scalar per (row, branch), then `sigmoid(gate) * value` over that
// branch's channels. Every buffer is the block's row-major `[seq_len, kWidth]`
// stream, except `value`, which is `[seq_len, kHidden]` and is broadcast over
// the branches that share it.
template <int kHidden, int kHc>
__global__ void qwen4_ple_gate_kernel(
    const __nv_bfloat16* __restrict__ key_normed,
    const __nv_bfloat16* __restrict__ query_normed,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ gated, int seq_len, float sqrt_hidden) {
  constexpr int kWidth = kHidden * kHc;
  static_assert(kWidth % WARP_SIZE == 0, "a warp must cover whole channels");
  static_assert(kHidden % kGateThreads == 0, "the gate CTA must tile the group");
  __shared__ float shared[kGateWarps];

  const int block = blockIdx.x;
  const int branch = block % kHc;
  const int row = block / kHc;
  // The branch's group is a contiguous `kHidden` window of the row.
  const int64_t row_base = static_cast<int64_t>(row) * kWidth;
  const int64_t first = static_cast<int64_t>(branch) * kHidden;

  // Each product rounds to bf16 before it is summed, as the reference's does:
  // the multiply happens inside the submodule that produces it.
  float partial = 0.0f;
  for (int j = threadIdx.x; j < kHidden; j += kGateThreads) {
    const int64_t at = row_base + first + j;
    const float k = __bfloat162float(key_normed[at]);
    const float q = __bfloat162float(query_normed[at]);
    partial += bf16_round(k * q);
  }
  const float dot = block_all_sum(partial, shared);

  // Two bf16 roundings around the divide, then the signed sqrt, then the
  // sigmoid — every one of them a rounding point of the reference.
  const float pre_gate = bf16_round(bf16_round(dot) / sqrt_hidden);
  const float magnitude = bf16_round(fmaxf(fabsf(pre_gate), kGateClampMin));
  const float root = bf16_round(sqrtf(magnitude));
  const float restore = torch_sign(pre_gate);
  const float gate = bf16_round(root * restore);
  const float weight = bf16_round(1.0f / (1.0f + expf(-gate)));

  const __nv_bfloat16* value_row =
      value + static_cast<int64_t>(row) * kHidden;
  __nv_bfloat16* gated_row =
      gated + row_base + static_cast<int64_t>(branch) * kHidden;
  for (int j = threadIdx.x; j < kHidden; j += kGateThreads) {
    gated_row[j] = __float2bfloat16(weight * __bfloat162float(value_row[j]));
  }
}

// Vector twin of the gate kernel. The dot keeps the scalar body's exact
// reduction order (same per-thread partials, same warp tree, same cross-warp
// sum), so its bf16 roundings land on the same bits; the k/q rows are staged
// through shared memory so the global reads are 16-byte vectors instead of
// 2-byte scalars, and the value broadcast writes 16-byte vectors too.
template <int kHidden, int kHc>
__global__ void qwen4_ple_gate_vec_kernel(
    const __nv_bfloat16* __restrict__ key_normed,
    const __nv_bfloat16* __restrict__ query_normed,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ gated, int seq_len, float sqrt_hidden) {
  constexpr int kWidth = kHidden * kHc;
  __shared__ float shared[kGateWarps];
  __shared__ __align__(16) __nv_bfloat16 s_k[kHidden];
  __shared__ __align__(16) __nv_bfloat16 s_q[kHidden];

  const int block = blockIdx.x;
  const int branch = block % kHc;
  const int row = block / kHc;
  const int64_t row_base = static_cast<int64_t>(row) * kWidth;
  const int64_t first = static_cast<int64_t>(branch) * kHidden;

  const __nv_bfloat16* k_row = key_normed + row_base + first;
  const __nv_bfloat16* q_row = query_normed + row_base + first;
  constexpr int kVecs = kHidden / 8;
#pragma unroll
  for (int v = threadIdx.x; v < kVecs; v += kGateThreads) {
    *reinterpret_cast<uint4*>(s_k + v * 8) = *reinterpret_cast<const uint4*>(k_row + v * 8);
    *reinterpret_cast<uint4*>(s_q + v * 8) = *reinterpret_cast<const uint4*>(q_row + v * 8);
  }
  __syncthreads();

  float partial = 0.0f;
  for (int j = threadIdx.x; j < kHidden; j += kGateThreads) {
    const float k = __bfloat162float(s_k[j]);
    const float q = __bfloat162float(s_q[j]);
    partial += bf16_round(k * q);
  }
  const float dot = block_all_sum(partial, shared);

  const float pre_gate = bf16_round(bf16_round(dot) / sqrt_hidden);
  const float magnitude = bf16_round(fmaxf(fabsf(pre_gate), kGateClampMin));
  const float root = bf16_round(sqrtf(magnitude));
  const float restore = torch_sign(pre_gate);
  const float gate = bf16_round(root * restore);
  const float weight = bf16_round(1.0f / (1.0f + expf(-gate)));

  const __nv_bfloat16* value_row = value + static_cast<int64_t>(row) * kHidden;
  __nv_bfloat16* gated_row = gated + row_base + static_cast<int64_t>(branch) * kHidden;
#pragma unroll
  for (int v = threadIdx.x; v < kVecs; v += kGateThreads) {
    const uint4 raw = *reinterpret_cast<const uint4*>(value_row + v * 8);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(&raw);
    uint4 packed;
    __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      d[k] = __float2bfloat16(weight * __bfloat162float(x[k]));
    *reinterpret_cast<uint4*>(gated_row + v * 8) = packed;
  }
}

// `out = gated + silu(bf16(dilated causal depthwise conv(conv_in)))`.
//
// `conv_in`, `gated` and `out` are row-major `[seq_len, kWidth]`;
// `conv_weight` is `[kWidth, 1, kConvKernel]` flattened. The zero initial state
// of `(kConvKernel - 1) * dilation` rows is the `source >= 0` bound, not a
// buffer: a tap that reaches before the sequence contributes nothing.
//
// The four taps accumulate in tap order in f32, which is the reference's own
// order and short enough that a tree would only change which way the last bit
// falls.
template <int kHidden, int kHc>
__global__ void qwen4_ple_conv_residual_kernel(
    const __nv_bfloat16* __restrict__ conv_in,
    const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ out, int seq_len, int dilation) {
  constexpr int kWidth = kHidden * kHc;
  static_assert(kWidth % WARP_SIZE == 0, "a warp must cover whole channels");
  const int64_t total = static_cast<int64_t>(seq_len) * kWidth;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * kMapThreads + threadIdx.x;
  if (index >= total) {
    return;
  }
  const int64_t row = index / kWidth;
  const int64_t channel = index - row * kWidth;

  float taps[kConvKernel];
#pragma unroll
  for (int t = 0; t < kConvKernel; ++t) {
    taps[t] = __bfloat162float(conv_weight[channel * kConvKernel + t]);
  }

  float acc = 0.0f;
#pragma unroll
  for (int t = 0; t < kConvKernel; ++t) {
    const int64_t source =
        row - static_cast<int64_t>(kConvKernel - 1 - t) * dilation;
    if (source >= 0) {
      acc += __bfloat162float(conv_in[source * kWidth + channel]) * taps[t];
    }
  }
  const float convolved = bf16_round(acc);
  const float activated =
      bf16_round(convolved / (1.0f + expf(-convolved)));
  out[index] = __float2bfloat16(__bfloat162float(gated[index]) + activated);
}

// Grid for the element-wise passes, one thread per stream element, or -1 if it
// does not fit an `int`. Formed in 64 bits: `seq_len * kWidth` overflows an
// `int` at ~209k rows, long before the grid dimension's own 2^31 - 1 limit, and
// a wrapped grid would launch nothing at all rather than too little.
template <int kWidth>
int map_grid(int seq_len) {
  const int64_t total = static_cast<int64_t>(seq_len) * kWidth;
  const int64_t grid = (total + kMapThreads - 1) / kMapThreads;
  return grid > static_cast<int64_t>(INT_MAX) ? -1 : static_cast<int>(grid);
}

// Eight channels per thread, one block per (row, chunk). The four taps of the
// eight channels' weights are 32 contiguous channel-major bf16, loaded as
// four 16-byte vectors once; the tap accumulation keeps the scalar body's
// order, so the bf16 roundings land on the same bits.
constexpr int kConvVecThreads = 256;

template <int kHidden, int kHc>
__global__ void qwen4_ple_conv_residual_vec_kernel(
    const __nv_bfloat16* __restrict__ conv_in,
    const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ out, int dilation, int per_row_blocks) {
  constexpr int kWidth = kHidden * kHc;
  const int row = blockIdx.x / per_row_blocks;
  const int chunk = blockIdx.x - row * per_row_blocks;
  const int ch0 = chunk * kConvVecThreads * 8 + threadIdx.x * 8;
  if (ch0 >= kWidth) return;

  // [ch0..ch0+8) x [0..4) is 32 contiguous channel-major bf16.
  __nv_bfloat16 raw[32];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    *reinterpret_cast<uint4*>(raw + i * 8) =
        *reinterpret_cast<const uint4*>(conv_weight + ch0 * kConvKernel + i * 8);
  float w[kConvKernel][8];
#pragma unroll
  for (int t = 0; t < kConvKernel; ++t)
#pragma unroll
    for (int k = 0; k < 8; ++k) w[t][k] = __bfloat162float(raw[k * kConvKernel + t]);

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int t = 0; t < kConvKernel; ++t) {
    const int source = row - (kConvKernel - 1 - t) * dilation;
    if (source >= 0) {
      const uint4 raw_in = *reinterpret_cast<const uint4*>(
          conv_in + static_cast<int64_t>(source) * kWidth + ch0);
      const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(&raw_in);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += __bfloat162float(x[k]) * w[t][k];
    }
  }

  const int64_t at = static_cast<int64_t>(row) * kWidth + ch0;
  const uint4 gv = *reinterpret_cast<const uint4*>(gated + at);
  const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(&gv);
  uint4 packed;
  __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float convolved = bf16_round(acc[k]);
    const float activated = bf16_round(convolved / (1.0f + expf(-convolved)));
    d[k] = __float2bfloat16(__bfloat162float(g[k]) + activated);
  }
  *reinterpret_cast<uint4*>(out + at) = packed;
}

template <int kHidden, int kHc>
CUresult launch_ple_gate(const __nv_bfloat16* key_normed,
                         const __nv_bfloat16* query_normed,
                         const __nv_bfloat16* value, __nv_bfloat16* gated,
                         int seq_len, float sqrt_hidden, cudaStream_t stream) {
  // One CTA per (row, branch): the grid is `seq_len * kHc`, which has to be
  // formed in 64 bits before it is narrowed, or a long enough sequence would
  // wrap into a negative grid and launch nothing at all.
  const int64_t gate_grid = static_cast<int64_t>(seq_len) * kHc;
  if (gate_grid > static_cast<int64_t>(INT_MAX)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // The vector body stages the branch through shared memory in 16-byte chunks.
  const uintptr_t gate_align = reinterpret_cast<uintptr_t>(key_normed) |
                               reinterpret_cast<uintptr_t>(query_normed) |
                               reinterpret_cast<uintptr_t>(value) |
                               reinterpret_cast<uintptr_t>(gated);
  if ((gate_align & 15) == 0) {
    qwen4_ple_gate_vec_kernel<kHidden, kHc>
        <<<static_cast<int>(gate_grid), kGateThreads, 0, stream>>>(
            key_normed, query_normed, value, gated, seq_len, sqrt_hidden);
  } else {
    qwen4_ple_gate_kernel<kHidden, kHc>
        <<<static_cast<int>(gate_grid), kGateThreads, 0, stream>>>(
            key_normed, query_normed, value, gated, seq_len, sqrt_hidden);
  }
  return consume_last_cuda_error();
}

template <int kHidden, int kHc>
CUresult launch_ple_conv(const __nv_bfloat16* conv_in, const __nv_bfloat16* gated,
                         const __nv_bfloat16* conv_weight, __nv_bfloat16* out,
                         int seq_len, int dilation, cudaStream_t stream) {
  constexpr int kWidth = kHidden * kHc;
  const uintptr_t conv_align = reinterpret_cast<uintptr_t>(conv_in) |
                               reinterpret_cast<uintptr_t>(gated) |
                               reinterpret_cast<uintptr_t>(conv_weight) |
                               reinterpret_cast<uintptr_t>(out);
  // Steady decode runs this block per slot over the conv state plus the new
  // row (`conv_state() + 1` = 10 rows), where the flat scalar grid's wider
  // launch wins. The floor sits above that window: the vector body is level
  // at 64 rows and ahead from 128 on the reference sm_89 card.
  constexpr int kConvVecMinRows = 64;
  if ((conv_align & 15) == 0 && seq_len >= kConvVecMinRows) {
    constexpr int per_row_blocks =
        (kWidth + kConvVecThreads * 8 - 1) / (kConvVecThreads * 8);
    const int64_t vec_grid = static_cast<int64_t>(seq_len) * per_row_blocks;
    if (vec_grid <= INT_MAX) {
      qwen4_ple_conv_residual_vec_kernel<kHidden, kHc>
          <<<static_cast<int>(vec_grid), kConvVecThreads, 0, stream>>>(
              conv_in, gated, conv_weight, out, dilation, per_row_blocks);
      return consume_last_cuda_error();
    }
  }
  const int grid = map_grid<kWidth>(seq_len);
  if (grid < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  qwen4_ple_conv_residual_kernel<kHidden, kHc>
      <<<grid, kMapThreads, 0, stream>>>(conv_in, gated, conv_weight, out, seq_len,
                                         dilation);
  return consume_last_cuda_error();
}

}  // namespace

extern "C" {

// One gate scalar per (row, branch) and `sigmoid(gate) * value` over that
// branch's channels. Every buffer is the row-major `[seq_len, width]` stream,
// except `value`, which is `[seq_len, hidden]` and shared by the branches.
//
// `sqrt_hidden` is `sqrt(hidden_size)` in the f32 the reference divides by; it
// is an argument because a divide and a reciprocal multiply round differently.
CUresult qwen4_ple_gate_cuda(const __nv_bfloat16* key_normed,
                                const __nv_bfloat16* query_normed,
                                const __nv_bfloat16* value,
                                __nv_bfloat16* gated, int seq_len, int hidden,
                                int hc_count, float sqrt_hidden,
                                cudaStream_t stream) {
  if (key_normed == nullptr || query_normed == nullptr || value == nullptr ||
      gated == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (seq_len < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // A non-finite or non-positive divisor would put NaN in every gate; refuse it
  // rather than poison the stream silently.
  if (!(sqrt_hidden > 0.0f)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (seq_len == 0) {
    return CUDA_SUCCESS;
  }
  if (hidden == 2560 && hc_count == 4) {
    return launch_ple_gate<2560, 4>(key_normed, query_normed, value, gated, seq_len,
                                    sqrt_hidden, stream);
  }
  if (hidden == 2048 && hc_count == 4) {
    return launch_ple_gate<2048, 4>(key_normed, query_normed, value, gated, seq_len,
                                    sqrt_hidden, stream);
  }
  return CUDA_ERROR_INVALID_VALUE;
}

// The dilated causal depthwise conv, its silu, and the residual add back onto
// the gated value. `conv_in`, `gated` and `out` are the row-major
// `[seq_len, hc_count * hidden]` stream.
//
// `dilation` is `ngram_size`; the state it implies is `(conv_kernel - 1) *
// dilation` rows and is zero by the `source >= 0` bound rather than by a
// buffer, so any positive dilation is served without resizing anything.
CUresult qwen4_ple_conv_residual_cuda(const __nv_bfloat16* conv_in,
                                         const __nv_bfloat16* gated,
                                         const __nv_bfloat16* conv_weight,
                                         __nv_bfloat16* out, int seq_len,
                                         int hidden, int hc_count,
                                         int conv_kernel, int dilation,
                                         cudaStream_t stream) {
  if (conv_in == nullptr || gated == nullptr || conv_weight == nullptr ||
      out == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (seq_len < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (conv_kernel != kConvKernel || dilation < 1) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (seq_len == 0) {
    return CUDA_SUCCESS;
  }
  if (hidden == 2560 && hc_count == 4) {
    return launch_ple_conv<2560, 4>(conv_in, gated, conv_weight, out, seq_len,
                                    dilation, stream);
  }
  if (hidden == 2048 && hc_count == 4) {
    return launch_ple_conv<2048, 4>(conv_in, gated, conv_weight, out, seq_len,
                                    dilation, stream);
  }
  return CUDA_ERROR_INVALID_VALUE;
}

}  // extern "C"
