#include "ffi_guard.cuh"
#include <cuda_bf16.h>
#include <stdint.h>
#include <math_constants.h>

// Each warp covers one packed 32-token word with coalesced logit stores.
// Allowed logits retain their exact
// bf16 bits; denied tokens and aligned GEMM padding become negative infinity.
// grid.y is the actual batch size, never the CUDA graph's padded bucket.
__global__ void grammar_mask_bf16_kernel(__nv_bfloat16* logits, const uint32_t* masks,
                                         int stride, int vocab, int words_per_row) {
  int token = blockIdx.x * blockDim.x + threadIdx.x;
  if (token >= stride) return;
  int word_id = token / 32;
  uint32_t word = word_id < words_per_row ? masks[blockIdx.y * words_per_row + word_id] : 0;
  __nv_bfloat16* row = logits + static_cast<size_t>(blockIdx.y) * stride;
  if (token >= vocab || (word & (1u << (token % 32))) == 0) row[token] = __float2bfloat16(-CUDART_INF_F);
}

extern "C" int grammar_mask_bf16_cuda(__nv_bfloat16* logits, const uint32_t* masks,
                                      int rows, int stride, int vocab, cudaStream_t stream) {
  if (rows == 0) return 0;
  if (!logits || !masks || rows < 0 || rows > 65535 || vocab <= 0 || stride < vocab) return cudaErrorInvalidValue;
  grammar_mask_bf16_kernel<<<dim3((stride + 255) / 256, rows), 256, 0, stream>>>(
      logits, masks, stride, vocab, (vocab + 31) / 32);
  return cudaGetLastError();
}
