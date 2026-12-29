// Qwen4-35B-A3B-FP8 routed experts as one grouped GEMM per leg over e4m3 weights.
//
// The bf16 sibling (`qwen4_moe_grouped.cu`) hands CUTLASS a bank of bf16 slabs.
// A quantized checkpoint cannot: its 40 layers of routed experts are 32 GB in
// e4m3 and 64 GB dequantized, and the target card for this line is one 48 GB
// L20, so the weights stay in e4m3 in HBM and the dequantization happens where
// the bytes are already in registers — once per tile, inside this kernel.
//
// Numerics: a weight element is `bf16(f32(e4m3) * f32(scale))`, which is
// exactly what upstream's `Fp8Dequantize` produces when loading with
// `dequantize=True`: the weight and block scale are promoted to f32 and their
// product is rounded once to bf16. So this kernel's inputs are bit-identical to
// a dequantized bf16 bank, and its output differs from one only by the GEMM's
// own accumulation order — the same bound the bf16 grouped path carries against
// the per-expert cuBLAS loop.
//
// The scale grid is `[ceil(n / 128), ceil(k / 128)]` f32, one scale per 128x128
// block. Both tile extents divide 128, so a tile never straddles a block
// boundary and its whole weight panel needs one scale.
//
// Work is enumerated on the device: a one-block plan kernel turns `indptr` into
// a prefix sum of per-expert tile counts (one coalesced burst plus a warp scan,
// so its cost is a launch rather than a serial pass over the experts), and the
// GEMM launches a grid bounded by
// `(pairs / kBlockM + min(experts, pairs)) * n_tiles`, each block resolving its
// own (expert, row tile, column tile) by binary search and returning when its
// index is past the plan. `indptr` therefore never reaches the host.
//
// Two tile shapes, because the routed rows per expert move with the batch:
// at decode a few rows land on each of ~60 experts and a 16-row tile keeps the
// padded rows close to the real ones; at prefill one expert carries tens to
// hundreds of rows and a 32-row tile amortizes the expert's weight panel. The
// reduction step is about the barrier count per pass, so the 16-row shape takes
// a 128-wide step while the 32-row shape keeps 64, whose smaller register and
// shared-memory footprint leaves more of the panel resident. Both prefetch the
// next reduction tile's global loads into registers while the current tile
// multiplies, and both accumulate in ascending 16-element steps, so the choice
// changes only speed.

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

constexpr int kScaleBlock = 128;
constexpr int kBlockN = 64;
constexpr int kFrag = 16;
constexpr int kThreads = 4 * WARP_SIZE;
// Routed rows per expert (`pairs / experts`) under which the 16-row tile wins:
// below it the padded rows of a wider tile cost more than the extra weight
// panels of a narrower one. Measured on the line's card; see the fp8 support
// note's tuning table.
constexpr int kSmallRowsPerExpert = 32;

/// One tile shape. `kWarpsM * kWarpsN` is the CTA's warp count, so every
/// instantiation keeps 128 threads.
template <int kBlockM_, int kWarpsM_, int kWarpsN_, int kBlockK_>
struct Tile {
  static constexpr int kFragsM = kBlockM_ / (kWarpsM_ * kFrag);
  static constexpr int kFragsN = kBlockN / (kWarpsN_ * kFrag);
  static constexpr int kFragsK = kBlockK_ / kFrag;
  static constexpr int kLdm = kBlockK_ + 8;
  static constexpr int kAVectors = kBlockM_ * (kBlockK_ / 8);
  static constexpr int kBVectors = kBlockN * (kBlockK_ / 16);
  static constexpr int kASlots = (kAVectors + kThreads - 1) / kThreads;
  static constexpr int kBSlots = (kBVectors + kThreads - 1) / kThreads;
  static_assert(kWarpsM_ * kWarpsN_ * WARP_SIZE == kThreads, "one warp count");
  static_assert(kBlockM_ % (kWarpsM_ * kFrag) == 0, "every warp owns whole row fragments");
  static_assert(kBlockN % (kWarpsN_ * kFrag) == 0, "every warp owns whole column fragments");
  static_assert(kBlockK_ % kFrag == 0, "the reduction tile is whole fragments");
  static_assert(kLdm % 8 == 0, "wmma wants a multiple of 8 elements between rows");
  static_assert(kScaleBlock % kBlockN == 0 && kScaleBlock % kBlockK_ == 0,
                "a tile must lie inside one scale block");
};

/// `s_off[e]` = the first tile index of expert `e`, `s_off[experts]` the total.
/// The block loads `indptr` in one coalesced burst and warp 0 scans the
/// per-expert spans a warp at a time; the prefix is the same one a serial scan
/// produces.
__device__ __forceinline__ void build_plan(const int* __restrict__ indptr,
                                           int* __restrict__ s_indptr, int* __restrict__ s_off,
                                           int experts, int n_tiles, int block_m) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i <= experts; i += kThreads) s_indptr[i] = indptr[i];
  __syncthreads();
  if (tid < WARP_SIZE) {
    int running = 0;
    for (int e0 = 0; e0 < experts; e0 += WARP_SIZE) {
      const int e = e0 + tid;
      const int rows = e < experts ? s_indptr[e + 1] - s_indptr[e] : 0;
      const int span = ((rows + block_m - 1) / block_m) * n_tiles;
      int inclusive = span;
#pragma unroll
      for (int off = 1; off < WARP_SIZE; off <<= 1) {
        const int above = __shfl_up_sync(0xffffffffu, inclusive, off);
        if (tid >= off) inclusive += above;
      }
      if (e < experts) s_off[e] = running + inclusive - span;
      running += __shfl_sync(0xffffffffu, inclusive, WARP_SIZE - 1);
    }
    if (tid == 0) s_off[experts] = running;
  }
  __syncthreads();
}

/// `tile_offsets[0..experts]` = the prefix `build_plan` computes, one block.
__global__ void qwen4_moe_grouped_fp8_plan_kernel(const int* __restrict__ indptr,
                                                 int* __restrict__ tile_offsets, int experts,
                                                 int n_tiles, int block_m) {
  extern __shared__ int s_plan[];
  int* s_indptr = s_plan;
  int* s_off = s_plan + experts + 1;
  build_plan(indptr, s_indptr, s_off, experts, n_tiles, block_m);
  for (int i = static_cast<int>(threadIdx.x); i <= experts; i += kThreads) {
    tile_offsets[i] = s_off[i];
  }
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

/// The tile a block owns, resolved from the plan.
struct Block {
  int expert;
  int first;
  int rows;
  int m0;
  int n0;
  int warp_m;
  int warp_n;
  __device__ __forceinline__ bool resolve(const int* __restrict__ tile_offsets,
                                          const int* __restrict__ indptr, int experts, int n_tiles,
                                          int block_m, int warps_n) {
    const int tile = blockIdx.x;
    if (tile >= tile_offsets[experts]) return false;
    expert = owner_of(tile_offsets, experts, tile);
    const int local = tile - tile_offsets[expert];
    const int row_tile = local / n_tiles;
    const int col_tile = local % n_tiles;
    first = indptr[expert];
    rows = indptr[expert + 1] - first;
    m0 = row_tile * block_m;
    n0 = col_tile * kBlockN;
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    warp_m = warp / warps_n;
    warp_n = warp % warps_n;
    return true;
  }
};

/// One `kBlockM x kBlockN` output tile for the block's expert, `kBlockK` of the
/// reduction per pass. The next pass's global loads are issued into registers
/// before this pass's mma, so their latency overlaps it; the dequantization and
/// the store into shared happen after the mma, on values already in flight.
template <int kBlockM_, int kWarpsM_, int kWarpsN_, int kBlockK_>
__global__ void __launch_bounds__(kThreads) qwen4_moe_grouped_fp8_gemm_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_fp8_e4m3* __restrict__ w,
    const float* __restrict__ scale, const int* __restrict__ indptr,
    const int* __restrict__ tile_offsets, __nv_bfloat16* __restrict__ out, int experts, int n,
    int k, int n_tiles, int scale_cols) {
  using T = Tile<kBlockM_, kWarpsM_, kWarpsN_, kBlockK_>;

  __shared__ __align__(16) __nv_bfloat16 s_a[kBlockM_][T::kLdm];
  __shared__ __align__(16) __nv_bfloat16 s_b[kBlockN][T::kLdm];
  // The accumulators are f32 and wmma stores f32 only, so the tile lands here
  // first and the block converts it to bf16 on the way out.
  __shared__ float s_out[kBlockM_][kBlockN];

  Block block;
  if (!block.resolve(tile_offsets, indptr, experts, n_tiles, kBlockM_, kWarpsN_)) return;
  const __nv_fp8_e4m3* w_expert = w + static_cast<int64_t>(block.expert) * n * k;
  const float* scale_expert = scale + static_cast<int64_t>(block.expert) *
                                          ((n + kScaleBlock - 1) / kScaleBlock) * scale_cols;

  const int tid = static_cast<int>(threadIdx.x);
  // The tile's row range lies inside one `n` block and its reduction range
  // inside one `k` block, so one scale covers every weight in the panel.
  auto scale_at = [&](int k0) {
    return scale_expert[(block.n0 / kScaleBlock) * scale_cols + (k0 / kScaleBlock)];
  };

  wmma::fragment<wmma::accumulator, kFrag, kFrag, kFrag, float> acc[T::kFragsM][T::kFragsN];
#pragma unroll
  for (int i = 0; i < T::kFragsM; ++i) {
#pragma unroll
    for (int j = 0; j < T::kFragsN; ++j) {
      wmma::fill_fragment(acc[i][j], 0.0f);
    }
  }

  // Prologue: stage pass 0.
  {
    const float s = scale_at(0);
    for (int v = tid; v < T::kAVectors; v += kThreads) {
      const int row = v / (kBlockK_ / 8);
      const int col = (v % (kBlockK_ / 8)) * 8;
      const int m = block.m0 + row;
      uint4 packed = make_uint4(0, 0, 0, 0);
      if (m < block.rows && col < k) {
        packed = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(block.first + m) * k + col);
      }
      *reinterpret_cast<uint4*>(&s_a[row][col]) = packed;
    }
    for (int v = tid; v < T::kBVectors; v += kThreads) {
      const int row = v / (kBlockK_ / 16);
      const int col = (v % (kBlockK_ / 16)) * 16;
      const int nn = block.n0 + row;
      uint4 raw = make_uint4(0, 0, 0, 0);
      if (nn < n && col < k) {
        raw = *reinterpret_cast<const uint4*>(w_expert + static_cast<int64_t>(nn) * k + col);
      }
      const __nv_fp8_e4m3* values = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
      __nv_bfloat16 converted[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        converted[i] = __float2bfloat16(static_cast<float>(values[i]) * s);
      }
      *reinterpret_cast<uint4*>(&s_b[row][col]) = *reinterpret_cast<const uint4*>(&converted[0]);
      *reinterpret_cast<uint4*>(&s_b[row][col + 8]) =
          *reinterpret_cast<const uint4*>(&converted[8]);
    }
  }
  __syncthreads();

  uint4 a_pre[T::kASlots];
  uint4 b_pre[T::kBSlots];

  for (int k0 = 0; k0 < k; k0 += kBlockK_) {
    const bool more = k0 + kBlockK_ < k;
    const int k1 = k0 + kBlockK_;
    if (more) {
      // Issue the next pass's loads before this pass's mma.
#pragma unroll
      for (int slot = 0; slot < T::kASlots; ++slot) {
        const int v = tid + slot * kThreads;
        if (v < T::kAVectors) {
          const int row = v / (kBlockK_ / 8);
          const int col = (v % (kBlockK_ / 8)) * 8;
          const int m = block.m0 + row;
          const int kk = k1 + col;
          a_pre[slot] =
              (m < block.rows && kk < k)
                  ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(block.first + m) * k + kk)
                  : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int slot = 0; slot < T::kBSlots; ++slot) {
        const int v = tid + slot * kThreads;
        if (v < T::kBVectors) {
          const int row = v / (kBlockK_ / 16);
          const int col = (v % (kBlockK_ / 16)) * 16;
          const int nn = block.n0 + row;
          const int kk = k1 + col;
          b_pre[slot] = (nn < n && kk < k)
                            ? *reinterpret_cast<const uint4*>(w_expert +
                                                              static_cast<int64_t>(nn) * k + kk)
                            : make_uint4(0, 0, 0, 0);
        }
      }
    }

#pragma unroll
    for (int fk = 0; fk < T::kFragsK; ++fk) {
      wmma::fragment<wmma::matrix_a, kFrag, kFrag, kFrag, __nv_bfloat16, wmma::row_major>
          a_frag[T::kFragsM];
      wmma::fragment<wmma::matrix_b, kFrag, kFrag, kFrag, __nv_bfloat16, wmma::col_major>
          b_frag[T::kFragsN];
#pragma unroll
      for (int i = 0; i < T::kFragsM; ++i) {
        wmma::load_matrix_sync(
            a_frag[i], &s_a[block.warp_m * T::kFragsM * kFrag + i * kFrag][fk * kFrag], T::kLdm);
      }
#pragma unroll
      for (int j = 0; j < T::kFragsN; ++j) {
        wmma::load_matrix_sync(
            b_frag[j], &s_b[block.warp_n * T::kFragsN * kFrag + j * kFrag][fk * kFrag], T::kLdm);
      }
#pragma unroll
      for (int i = 0; i < T::kFragsM; ++i) {
#pragma unroll
        for (int j = 0; j < T::kFragsN; ++j) {
          wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
    if (more) {
      const float s = scale_at(k1);
#pragma unroll
      for (int slot = 0; slot < T::kASlots; ++slot) {
        const int v = tid + slot * kThreads;
        if (v < T::kAVectors) {
          const int row = v / (kBlockK_ / 8);
          const int col = (v % (kBlockK_ / 8)) * 8;
          *reinterpret_cast<uint4*>(&s_a[row][col]) = a_pre[slot];
        }
      }
#pragma unroll
      for (int slot = 0; slot < T::kBSlots; ++slot) {
        const int v = tid + slot * kThreads;
        if (v < T::kBVectors) {
          const int row = v / (kBlockK_ / 16);
          const int col = (v % (kBlockK_ / 16)) * 16;
          const __nv_fp8_e4m3* values = reinterpret_cast<const __nv_fp8_e4m3*>(&b_pre[slot]);
          __nv_bfloat16 converted[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            converted[i] = __float2bfloat16(static_cast<float>(values[i]) * s);
          }
          *reinterpret_cast<uint4*>(&s_b[row][col]) = *reinterpret_cast<const uint4*>(&converted[0]);
          *reinterpret_cast<uint4*>(&s_b[row][col + 8]) =
              *reinterpret_cast<const uint4*>(&converted[8]);
        }
      }
    }
    __syncthreads();
  }

  // Each warp parks its fragments in the tile, then the block converts the whole
  // tile once; a partial tile writes only the rows and columns it has.
#pragma unroll
  for (int i = 0; i < T::kFragsM; ++i) {
#pragma unroll
    for (int j = 0; j < T::kFragsN; ++j) {
      wmma::store_matrix_sync(
          &s_out[block.warp_m * T::kFragsM * kFrag + i * kFrag]
                [block.warp_n * T::kFragsN * kFrag + j * kFrag],
          acc[i][j], kBlockN, wmma::mem_row_major);
    }
  }
  __syncthreads();
  for (int at = tid; at < kBlockM_ * kBlockN; at += kThreads) {
    const int r = at / kBlockN;
    const int c = at % kBlockN;
    const int m = block.m0 + r;
    const int nn = block.n0 + c;
    if (m < block.rows && nn < n) {
      out[static_cast<int64_t>(block.first + m) * n + nn] = __float2bfloat16(s_out[r][c]);
    }
  }
}

/// One plan launch plus one GEMM launch for one tile shape.
template <int kBlockM_, int kWarpsM_, int kWarpsN_, int kBlockK_>
CUresult launch(int* plan, const __nv_bfloat16* x, const __nv_fp8_e4m3* w, const float* scale,
                const int* indptr, __nv_bfloat16* out, int experts, int n, int k, int pairs,
                cudaStream_t stream) {
  const int n_tiles = (n + kBlockN - 1) / kBlockN;
  const int scale_cols = (k + kScaleBlock - 1) / kScaleBlock;

  const size_t plan_smem = sizeof(int) * 2 * static_cast<size_t>(experts + 1);
  qwen4_moe_grouped_fp8_plan_kernel<<<1, kThreads, plan_smem, stream>>>(indptr, plan, experts,
                                                                       n_tiles, kBlockM_);
  const CUresult planned = consume_last_cuda_error();
  if (planned != CUDA_SUCCESS) return planned;

  // Every active expert owns at least one row, so the true tile count is at
  // most `ceil(pairs / kBlockM_) + min(experts, pairs)`: one tile per tile-row
  // of the whole batch plus one partial tile per active expert. Blocks past
  // the plan return after one read of its total.
  const int64_t bound = experts < pairs ? experts : pairs;
  const int64_t row_tiles = (static_cast<int64_t>(pairs) + kBlockM_ - 1) / kBlockM_ + bound;
  const int64_t blocks = row_tiles * n_tiles;
  if (blocks > 2147483647LL) return CUDA_ERROR_INVALID_VALUE;
  qwen4_moe_grouped_fp8_gemm_kernel<kBlockM_, kWarpsM_, kWarpsN_, kBlockK_>
      <<<static_cast<int>(blocks), kThreads, 0, stream>>>(x, w, scale, indptr, plan, out, experts, n,
                                                          k, n_tiles, scale_cols);
  return consume_last_cuda_error();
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
  // The plan kernel's shared copy of the row offsets and the prefix is
  // `2 * (experts + 1)` i32; cap it at 16 KiB (4095 experts), well inside the
  // default 48 KiB per-block shared budget.
  if (sizeof(int) * 2 * static_cast<size_t>(experts + 1) > 16 * 1024) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (pairs == 0) return CUDA_SUCCESS;

  if (pairs / experts < kSmallRowsPerExpert) {
    return launch<16, 1, 4, 128>(plan, x, w, scale, indptr, out, experts, n, k, pairs, stream);
  }
  return launch<32, 2, 2, 64>(plan, x, w, scale, indptr, out, experts, n, k, pairs, stream);
}

}  // extern "C"
