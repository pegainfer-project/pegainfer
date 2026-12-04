// Qwen4-35B-A3B-FP8 routed experts as one grouped GEMM per leg over e4m3 weights.
//
// The bf16 sibling (`qwen4_moe_grouped.cu`) hands CUTLASS a bank of bf16 slabs.
// A quantized checkpoint cannot: its 40 layers of routed experts are 32 GB in
// e4m3 and 64 GB dequantized, and the target card for this line is one 48 GB
// L20, so the weights stay in e4m3 in HBM and the dequantization happens where
// the bytes are already in registers — once per tile, inside this kernel.
//
// Numerics: a weight element is `bf16(f32(e4m3) * f32(scale))`, which is
// exactly what upstream's `_dequantize_fp8_weight` computes when it casts both
// operands to bf16 first (the product is formed in fp32 and rounded once), so
// this kernel's inputs are bit-identical to a dequantized bf16 bank and its
// output differs from one only by the GEMM's own accumulation order — the same
// bound the bf16 grouped path carries against the per-expert cuBLAS loop.
//
// The scale grid is `[ceil(n / 128), ceil(k / 128)]` f32, one scale per 128x128
// block. A tile is 64 rows of the slab by 32 of the reduction, and both tile
// extents divide 128, so a tile never straddles a block boundary and the load
// needs one scale.
//
// Work is enumerated on the device: a plan kernel turns `indptr` into a prefix
// sum of per-expert tile counts, and the GEMM launches a grid bounded by
// `(pairs / 64 + experts) * n_tiles`, each block resolving its own
// (expert, row tile, column tile) by binary search and returning when its index
// is past the plan. `indptr` therefore never reaches the host.

#include "../common.cuh"
#include "../shared/ffi_guard.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

namespace {

using namespace nvcuda;

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kWarpsM = 2;
constexpr int kWarpsN = 2;
constexpr int kWarps = kWarpsM * kWarpsN;
constexpr int kThreads = kWarps * WARP_SIZE;
constexpr int kFrag = 16;
constexpr int kFragsM = kBlockM / kWarpsM / kFrag;  // 2
constexpr int kFragsN = kBlockN / kWarpsN / kFrag;  // 2
constexpr int kFragsK = kBlockK / kFrag;            // 2
// Padding keeps the wmma loads off the same shared-memory banks.
constexpr int kLdm = kBlockK + 8;
constexpr int kScaleBlock = 128;

static_assert(kBlockK % kFrag == 0, "the reduction tile is whole fragments");
static_assert(kBlockM % (kWarpsM * kFrag) == 0 && kBlockN % (kWarpsN * kFrag) == 0,
              "every warp owns whole fragments");
static_assert(kLdm % 8 == 0, "wmma wants a multiple of 8 elements between rows");
static_assert(kScaleBlock % kBlockN == 0 && kScaleBlock % kBlockK == 0,
              "a tile must lie inside one scale block");

/// `out[e] = ` the first tile index of expert `e`, `out[experts]` the total.
/// One block, one thread: the loop is over the expert count, not the pair count.
__global__ void qwen4_moe_grouped_fp8_plan_kernel(const int* __restrict__ indptr,
                                                 int* __restrict__ tile_offsets,
                                                 int experts, int n_tiles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int running = 0;
  for (int e = 0; e < experts; ++e) {
    tile_offsets[e] = running;
    const int rows = indptr[e + 1] - indptr[e];
    const int row_tiles = (rows + kBlockM - 1) / kBlockM;
    running += row_tiles * n_tiles;
  }
  tile_offsets[experts] = running;
}

/// The expert owning global tile `tile`: the last `e` with `tile_offsets[e] <= tile`.
__device__ __forceinline__ int owner_of(const int* __restrict__ tile_offsets, int experts,
                                        int tile) {
  int low = 0;
  int high = experts - 1;
  while (low < high) {
    const int mid = (low + high + 1) / 2;
    if (tile_offsets[mid] <= tile) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  return low;
}

__global__ void __launch_bounds__(kThreads) qwen4_moe_grouped_fp8_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,         // [pairs, k] gathered activations
    const __nv_fp8_e4m3* __restrict__ w,          // [experts, n, k]
    const float* __restrict__ scale,              // [experts, ceil(n/128), ceil(k/128)]
    const int* __restrict__ indptr,               // [experts + 1]
    const int* __restrict__ tile_offsets,         // [experts + 1]
    __nv_bfloat16* __restrict__ out,              // [pairs, n]
    int experts, int n, int k, int n_tiles, int scale_cols) {
  const int tile = blockIdx.x;
  if (tile >= tile_offsets[experts]) return;

  const int expert = owner_of(tile_offsets, experts, tile);
  const int local = tile - tile_offsets[expert];
  const int row_tile = local / n_tiles;
  const int col_tile = local % n_tiles;
  const int first = indptr[expert];
  const int rows = indptr[expert + 1] - first;
  const int m0 = row_tile * kBlockM;
  const int n0 = col_tile * kBlockN;

  __shared__ __align__(16) __nv_bfloat16 s_a[kBlockM][kLdm];
  __shared__ __align__(16) __nv_bfloat16 s_b[kBlockN][kLdm];
  // The accumulators are f32 and wmma stores f32 only, so the tile lands here
  // first and the block converts it to bf16 on the way out.
  __shared__ float s_out[kBlockM][kBlockN];

  const int tid = threadIdx.x;
  const int warp = tid / WARP_SIZE;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  const __nv_fp8_e4m3* w_expert = w + static_cast<int64_t>(expert) * n * k;
  const float* scale_expert = scale + static_cast<int64_t>(expert) * ((n + kScaleBlock - 1) / kScaleBlock) *
                                           scale_cols;

  wmma::fragment<wmma::accumulator, kFrag, kFrag, kFrag, float> acc[kFragsM][kFragsN];
#pragma unroll
  for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
    for (int j = 0; j < kFragsN; ++j) {
      wmma::fill_fragment(acc[i][j], 0.0f);
    }
  }

  for (int k0 = 0; k0 < k; k0 += kBlockK) {
    // A: 64 rows x 32 columns of bf16, eight elements per vector.
    for (int v = tid; v < kBlockM * (kBlockK / 8); v += kThreads) {
      const int row = v / (kBlockK / 8);
      const int col = (v % (kBlockK / 8)) * 8;
      const int m = m0 + row;
      const int kk = k0 + col;
      uint4 packed = make_uint4(0, 0, 0, 0);
      if (m < rows && kk < k) {
        packed = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(first + m) * k + kk);
      }
      *reinterpret_cast<uint4*>(&s_a[row][col]) = packed;
    }
    // B: 64 slab rows x 32 reduction columns of e4m3, sixteen elements per
    // vector, dequantized to bf16 on the way in. A vector's sixteen columns sit
    // inside one 128-wide scale block, so one scale covers it.
    for (int v = tid; v < kBlockN * (kBlockK / 16); v += kThreads) {
      const int row = v / (kBlockK / 16);
      const int col = (v % (kBlockK / 16)) * 16;
      const int nn = n0 + row;
      const int kk = k0 + col;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (nn < n && kk < k) {
        raw = *reinterpret_cast<const uint4*>(w_expert + static_cast<int64_t>(nn) * k + kk);
      }
      const float s = scale_expert[(nn / kScaleBlock) * scale_cols + (kk / kScaleBlock)];
      const __nv_fp8_e4m3* values = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
      __nv_bfloat16 converted[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        converted[i] = __float2bfloat16(static_cast<float>(values[i]) * s);
      }
      *reinterpret_cast<uint4*>(&s_b[row][col]) =
          *reinterpret_cast<const uint4*>(&converted[0]);
      *reinterpret_cast<uint4*>(&s_b[row][col + 8]) =
          *reinterpret_cast<const uint4*>(&converted[8]);
    }
    __syncthreads();

#pragma unroll
    for (int fk = 0; fk < kFragsK; ++fk) {
      wmma::fragment<wmma::matrix_a, kFrag, kFrag, kFrag, __nv_bfloat16, wmma::row_major>
          a_frag[kFragsM];
      wmma::fragment<wmma::matrix_b, kFrag, kFrag, kFrag, __nv_bfloat16, wmma::col_major>
          b_frag[kFragsN];
#pragma unroll
      for (int i = 0; i < kFragsM; ++i) {
        wmma::load_matrix_sync(a_frag[i], &s_a[warp_m * kFragsM * kFrag + i * kFrag][fk * kFrag],
                               kLdm);
      }
#pragma unroll
      for (int j = 0; j < kFragsN; ++j) {
        wmma::load_matrix_sync(b_frag[j], &s_b[warp_n * kFragsN * kFrag + j * kFrag][fk * kFrag],
                               kLdm);
      }
#pragma unroll
      for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
        for (int j = 0; j < kFragsN; ++j) {
          wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  // Each warp parks its fragments in the tile, then the block converts the whole
  // tile once; a partial tile writes only the rows and columns it has.
#pragma unroll
  for (int i = 0; i < kFragsM; ++i) {
#pragma unroll
    for (int j = 0; j < kFragsN; ++j) {
      wmma::store_matrix_sync(
          &s_out[warp_m * kFragsM * kFrag + i * kFrag][warp_n * kFragsN * kFrag + j * kFrag],
          acc[i][j], kBlockN, wmma::mem_row_major);
    }
  }
  __syncthreads();
  for (int at = tid; at < kBlockM * kBlockN; at += kThreads) {
    const int r = at / kBlockN;
    const int c = at % kBlockN;
    const int m = m0 + r;
    const int nn = n0 + c;
    if (m < rows && nn < n) {
      out[static_cast<int64_t>(first + m) * n + nn] = __float2bfloat16(s_out[r][c]);
    }
  }
}

}  // namespace

extern "C" {

/// Bytes the plan scratch needs: `experts + 1` i32.
size_t qwen4_moe_grouped_fp8_plan_bytes(int experts) {
  if (experts <= 0) return 0;
  return sizeof(int) * static_cast<size_t>(experts + 1);
}

/// `out[first_e..] = x[first_e..] @ w[e]^T` for every expert `e`, where
/// `first_e = indptr[e]`, `x` is the gathered `[pairs, k]` activation, `w` the
/// `[experts, n, k]` e4m3 expert bank and `scale` its
/// `[experts, ceil(n / 128), ceil(k / 128)]` f32 block scales. `plan` is
/// `qwen4_moe_grouped_fp8_plan_bytes(experts)` bytes of scratch.
CUresult qwen4_moe_grouped_fp8_gemm_cuda(const __nv_bfloat16* x, const __nv_fp8_e4m3* w,
                                         const float* scale, const int* indptr,
                                         __nv_bfloat16* out, int* plan, size_t plan_bytes,
                                         int experts, int n, int k, int pairs,
                                         cudaStream_t stream) {
  if (x == nullptr || w == nullptr || scale == nullptr || indptr == nullptr || out == nullptr ||
      plan == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (experts <= 0 || n <= 0 || k <= 0 || pairs < 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  // The tile loads whole 16-element vectors along the reduction and 8 along the
  // slab, and a scale block is 128 wide in both.
  if (k % 16 != 0 || n % 8 != 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (plan_bytes < qwen4_moe_grouped_fp8_plan_bytes(experts)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (pairs == 0) return CUDA_SUCCESS;

  const int n_tiles = (n + kBlockN - 1) / kBlockN;
  const int scale_cols = (k + kScaleBlock - 1) / kScaleBlock;

  qwen4_moe_grouped_fp8_plan_kernel<<<1, 1, 0, stream>>>(indptr, plan, experts, n_tiles);
  const CUresult planned = consume_last_cuda_error();
  if (planned != CUDA_SUCCESS) return planned;

  // Every expert's tiles are enumerated from its own row count, so the grid is
  // bounded by one tile per `kBlockM` rows of the whole batch plus one partial
  // tile per expert. Blocks past the plan return immediately.
  const int64_t row_tiles = (static_cast<int64_t>(pairs) + kBlockM - 1) / kBlockM + experts;
  const int64_t blocks = row_tiles * n_tiles;
  if (blocks > 2147483647LL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  qwen4_moe_grouped_fp8_gemm_kernel<<<static_cast<int>(blocks), kThreads, 0, stream>>>(
      x, w, scale, indptr, plan, out, experts, n, k, n_tiles, scale_cols);
  return consume_last_cuda_error();
}

}  // extern "C"
