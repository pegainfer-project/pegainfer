#include "common.cuh"

#include <cstdint>

#define LOGPROB_BLOCK 256

namespace {

constexpr int kNumWarps = LOGPROB_BLOCK / WARP_SIZE;

// Fixed block size and reduction order keep outputs bitwise reproducible and
// independent of batch composition.

__device__ __forceinline__ bool rank_better(float lhs_val, int lhs_idx,
                                            float rhs_val, int rhs_idx) {
  return lhs_val > rhs_val || (lhs_val == rhs_val && lhs_idx < rhs_idx);
}

__device__ __forceinline__ void warp_reduce_best(float& val, int& idx) {
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    float other_val = __shfl_down_sync(0xffffffffu, val, offset);
    int other_idx = __shfl_down_sync(0xffffffffu, idx, offset);
    if (rank_better(other_val, other_idx, val, idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

template <int CAP>
__device__ __forceinline__ void insert_topk_reg(
    float (&vals)[CAP], int (&ids)[CAP], float v, int idx) {
  if (!rank_better(v, idx, vals[CAP - 1], ids[CAP - 1])) return;
  #pragma unroll
  for (int p = CAP - 1; p > 0; --p) {
    bool swap = rank_better(v, idx, vals[p - 1], ids[p - 1]);
    vals[p] = swap ? vals[p - 1] : v;
    ids[p] = swap ? ids[p - 1] : idx;
    if (!swap) return;
  }
  vals[0] = v;
  ids[0] = idx;
}

template <int CAP>
__global__ void logprob_topk_batch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ row_indices,
    const int* __restrict__ picked,
    const int* __restrict__ top_k,
    float* __restrict__ out_picked_lp,
    int* __restrict__ out_picked_rank,
    float* __restrict__ out_topk_vals,
    int* __restrict__ out_topk_ids,
    int rows,
    int n,
    int k_max) {
  __shared__ float s_vals[kNumWarps];
  __shared__ int s_idxs[kNumWarps];
  __shared__ double s_sums[kNumWarps];
  __shared__ float s_bcast_f;
  __shared__ int s_bcast_i;

  const int slot = blockIdx.x;
  if (slot >= rows) return;
  const __nv_bfloat16* row_x = x + static_cast<size_t>(row_indices[slot]) * n;
  const int tid = threadIdx.x;
  const int lane = tid & (WARP_SIZE - 1);
  const int warp = tid >> 5;

  const float picked_val = __bfloat162float(row_x[picked[slot]]);
  const int k = top_k[slot];

  float t_vals[CAP > 0 ? CAP : 1];
  int t_ids[CAP > 0 ? CAP : 1];
  if constexpr (CAP > 0) {
    #pragma unroll
    for (int j = 0; j < CAP; ++j) {
      t_vals[j] = -INFINITY;
      t_ids[j] = n;
    }
  }

  float local_max = -INFINITY;
  int local_rank = 0;

  // Require both base alignment and multiple-of-8 vocab width so every row in a
  // tensor takes the exact same reduction order regardless of row_indices[slot].
  const bool vec8_ok =
      ((n & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

  if (vec8_ok) {
    const uint4* row_vec = reinterpret_cast<const uint4*>(row_x);
    const int num_vecs = n >> 3;
    if constexpr (CAP > 0) {
      if (k > 0) {
        for (int v_idx = tid; v_idx < num_vecs; v_idx += LOGPROB_BLOCK) {
          uint4 raw = row_vec[v_idx];
          const __nv_bfloat16* elems =
              reinterpret_cast<const __nv_bfloat16*>(&raw);
          const int base_i = v_idx << 3;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            float val = __bfloat162float(elems[e]);
            local_max = fmaxf(local_max, val);
            local_rank += (val >= picked_val);
            insert_topk_reg<CAP>(t_vals, t_ids, val, base_i + e);
          }
        }
      } else {
        for (int v_idx = tid; v_idx < num_vecs; v_idx += LOGPROB_BLOCK) {
          uint4 raw = row_vec[v_idx];
          const __nv_bfloat16* elems =
              reinterpret_cast<const __nv_bfloat16*>(&raw);
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            float val = __bfloat162float(elems[e]);
            local_max = fmaxf(local_max, val);
            local_rank += (val >= picked_val);
          }
        }
      }
    } else {
      for (int v_idx = tid; v_idx < num_vecs; v_idx += LOGPROB_BLOCK) {
        uint4 raw = row_vec[v_idx];
        const __nv_bfloat16* elems =
            reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float val = __bfloat162float(elems[e]);
          local_max = fmaxf(local_max, val);
          local_rank += (val >= picked_val);
        }
      }
    }
  } else {
    for (int i = tid; i < n; i += LOGPROB_BLOCK) {
      float val = __bfloat162float(row_x[i]);
      local_max = fmaxf(local_max, val);
      local_rank += (val >= picked_val);
      if constexpr (CAP > 0) {
        if (k > 0) {
          insert_topk_reg<CAP>(t_vals, t_ids, val, i);
        }
      }
    }
  }

  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
    local_rank += __shfl_down_sync(0xffffffffu, local_rank, offset);
  }
  if (lane == 0) {
    s_vals[warp] = local_max;
    s_idxs[warp] = local_rank;
  }
  __syncthreads();
  if (warp == 0) {
    float w_max = (lane < kNumWarps) ? s_vals[lane] : -INFINITY;
    int w_rank = (lane < kNumWarps) ? s_idxs[lane] : 0;
    #pragma unroll
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      w_max = fmaxf(w_max, __shfl_down_sync(0xffffffffu, w_max, offset));
      w_rank += __shfl_down_sync(0xffffffffu, w_rank, offset);
    }
    if (lane == 0) {
      s_bcast_f = w_max;
      out_picked_rank[slot] = w_rank;
    }
  }
  __syncthreads();
  const float row_max = s_bcast_f;

  double local_sum = 0.0;
  if (vec8_ok) {
    const uint4* row_vec = reinterpret_cast<const uint4*>(row_x);
    const int num_vecs = n >> 3;
    for (int v_idx = tid; v_idx < num_vecs; v_idx += LOGPROB_BLOCK) {
      uint4 raw = row_vec[v_idx];
      const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&raw);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        local_sum +=
            static_cast<double>(expf(__bfloat162float(elems[e]) - row_max));
      }
    }
  } else {
    for (int i = tid; i < n; i += LOGPROB_BLOCK) {
      local_sum +=
          static_cast<double>(expf(__bfloat162float(row_x[i]) - row_max));
    }
  }

  local_sum = warp_reduce_sum_f64(local_sum);
  if (lane == 0) {
    s_sums[warp] = local_sum;
  }
  __syncthreads();
  if (warp == 0) {
    double w_sum = (lane < kNumWarps) ? s_sums[lane] : 0.0;
    #pragma unroll
    for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
      w_sum += __shfl_down_sync(0xffffffffu, w_sum, offset);
    }
    if (lane == 0) {
      float lse = row_max + static_cast<float>(log(w_sum));
      s_bcast_f = lse;
      out_picked_lp[slot] = picked_val - lse;
    }
  }
  __syncthreads();
  const float lse = s_bcast_f;

  if constexpr (CAP > 0) {
    for (int j = 0; j < k; ++j) {
      float r_val = t_vals[0];
      int r_id = t_ids[0];
      warp_reduce_best(r_val, r_id);
      if (lane == 0) {
        s_vals[warp] = r_val;
        s_idxs[warp] = r_id;
      }
      __syncthreads();
      if (warp == 0) {
        float w_val = (lane < kNumWarps) ? s_vals[lane] : -INFINITY;
        int w_id = (lane < kNumWarps) ? s_idxs[lane] : n;
        #pragma unroll
        for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
          float ov = __shfl_down_sync(0xffffffffu, w_val, offset);
          int oi = __shfl_down_sync(0xffffffffu, w_id, offset);
          if (rank_better(ov, oi, w_val, w_id)) {
            w_val = ov;
            w_id = oi;
          }
        }
        if (lane == 0) {
          s_bcast_i = w_id;
          out_topk_vals[static_cast<size_t>(slot) * k_max + j] = w_val - lse;
          out_topk_ids[static_cast<size_t>(slot) * k_max + j] = w_id;
        }
      }
      __syncthreads();
      if (t_ids[0] == s_bcast_i) {
        #pragma unroll
        for (int p = 0; p + 1 < CAP; ++p) {
          t_vals[p] = t_vals[p + 1];
          t_ids[p] = t_ids[p + 1];
        }
        t_vals[CAP - 1] = -INFINITY;
        t_ids[CAP - 1] = n;
      }
    }
  } else if constexpr (CAP < 0) {
    // Fallback for k_max > 20: selection runs in strictly decreasing
    // (value, -id) lexicographic order across vectorized passes.
    float prev_val = INFINITY;
    int prev_id = -1;
    for (int j = 0; j < k; ++j) {
      float local_best = -INFINITY;
      int local_id = n;
      if (vec8_ok) {
        const uint4* row_vec = reinterpret_cast<const uint4*>(row_x);
        const int num_vecs = n >> 3;
        for (int v_idx = tid; v_idx < num_vecs; v_idx += LOGPROB_BLOCK) {
          uint4 raw = row_vec[v_idx];
          const __nv_bfloat16* elems =
              reinterpret_cast<const __nv_bfloat16*>(&raw);
          const int base_i = v_idx << 3;
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            float v = __bfloat162float(elems[e]);
            int idx = base_i + e;
            bool eligible = v < prev_val || (v == prev_val && idx > prev_id);
            if (eligible && rank_better(v, idx, local_best, local_id)) {
              local_best = v;
              local_id = idx;
            }
          }
        }
      } else {
        for (int i = tid; i < n; i += LOGPROB_BLOCK) {
          float v = __bfloat162float(row_x[i]);
          bool eligible = v < prev_val || (v == prev_val && i > prev_id);
          if (eligible && rank_better(v, i, local_best, local_id)) {
            local_best = v;
            local_id = i;
          }
        }
      }
      warp_reduce_best(local_best, local_id);
      if (lane == 0) {
        s_vals[warp] = local_best;
        s_idxs[warp] = local_id;
      }
      __syncthreads();
      if (warp == 0) {
        float w_val = (lane < kNumWarps) ? s_vals[lane] : -INFINITY;
        int w_id = (lane < kNumWarps) ? s_idxs[lane] : n;
        #pragma unroll
        for (int offset = kNumWarps / 2; offset > 0; offset >>= 1) {
          float ov = __shfl_down_sync(0xffffffffu, w_val, offset);
          int oi = __shfl_down_sync(0xffffffffu, w_id, offset);
          if (rank_better(ov, oi, w_val, w_id)) {
            w_val = ov;
            w_id = oi;
          }
        }
        if (lane == 0) {
          s_bcast_f = w_val;
          s_bcast_i = w_id;
          out_topk_vals[static_cast<size_t>(slot) * k_max + j] = w_val - lse;
          out_topk_ids[static_cast<size_t>(slot) * k_max + j] = w_id;
        }
      }
      __syncthreads();
      prev_val = s_bcast_f;
      prev_id = s_bcast_i;
    }
  }
}

}  // namespace

extern "C" {
void logprob_topk_batch_bf16_cuda(const __nv_bfloat16* x,
                                  const int* row_indices, const int* picked,
                                  const int* top_k, float* out_picked_lp,
                                  int* out_picked_rank,
                                  float* out_topk_vals, int* out_topk_ids,
                                  int rows, int n, int k_max,
                                  cudaStream_t stream) {
  if (k_max <= 0) {
    logprob_topk_batch_kernel<0><<<rows, LOGPROB_BLOCK, 0, stream>>>(
        x, row_indices, picked, top_k, out_picked_lp, out_picked_rank,
        out_topk_vals, out_topk_ids, rows, n, k_max);
  } else if (k_max == 1) {
    logprob_topk_batch_kernel<1><<<rows, LOGPROB_BLOCK, 0, stream>>>(
        x, row_indices, picked, top_k, out_picked_lp, out_picked_rank,
        out_topk_vals, out_topk_ids, rows, n, k_max);
  } else if (k_max <= 8) {
    logprob_topk_batch_kernel<8><<<rows, LOGPROB_BLOCK, 0, stream>>>(
        x, row_indices, picked, top_k, out_picked_lp, out_picked_rank,
        out_topk_vals, out_topk_ids, rows, n, k_max);
  } else if (k_max <= 20) {
    logprob_topk_batch_kernel<20><<<rows, LOGPROB_BLOCK, 0, stream>>>(
        x, row_indices, picked, top_k, out_picked_lp, out_picked_rank,
        out_topk_vals, out_topk_ids, rows, n, k_max);
  } else {
    logprob_topk_batch_kernel<-1><<<rows, LOGPROB_BLOCK, 0, stream>>>(
        x, row_indices, picked, top_k, out_picked_lp, out_picked_rank,
        out_topk_vals, out_topk_ids, rows, n, k_max);
  }
}
}
