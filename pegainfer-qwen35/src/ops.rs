//! Qwen3.5 GPU operation wrappers.

pub(crate) use pegainfer_core::ops::GEMM_LT_MAX_N;
pub(crate) use pegainfer_core::ops::GatedNormActivation;
pub(crate) use pegainfer_core::ops::PrefillPagedPlan;
pub(crate) use pegainfer_core::ops::SuppressIds;
pub(crate) use pegainfer_core::ops::add_batch_into;
pub(crate) use pegainfer_core::ops::embedding_batch;
pub(crate) use pegainfer_core::ops::extract_vec;
pub(crate) use pegainfer_core::ops::gemm_into;
pub(crate) use pegainfer_core::ops::gemm_into_checked;
pub(crate) use pegainfer_core::ops::gemm_lt_tune;
pub(crate) use pegainfer_core::ops::gemm_rows_into_checked;
pub use pegainfer_core::ops::rms_norm_batch_offset_into;
pub(crate) use pegainfer_core::ops::rms_norm_gated_batch_into;
pub use pegainfer_core::ops::rms_norm_offset_into;
pub(crate) use pegainfer_core::ops::silu_mul_fused_batch_into;
pub(crate) use pegainfer_core::ops::write_vec_into;
pub(crate) use pegainfer_kernels::ops::add_batch_inplace;
pub(crate) use pegainfer_kernels::ops::conv1d_decode_batch_into;
#[cfg(test)]
pub(crate) use pegainfer_kernels::ops::conv1d_prefill_batch_into;
pub(crate) use pegainfer_kernels::ops::conv1d_prefill_batch_slice_into;
pub(crate) use pegainfer_kernels::ops::gated_delta_rule_decode_batch_into;
pub use pegainfer_kernels::ops::gated_delta_rule_prefill_chunkwise_into;
pub(crate) use pegainfer_kernels::ops::paged_attention_batch_decode_hd256_into;
pub(crate) use pegainfer_kernels::ops::paged_attention_batch_decode_split_hd256_into;
pub(crate) use pegainfer_kernels::ops::paged_attention_batch_decode_via_prefill_hd256_into;
pub(crate) use pegainfer_kernels::ops::qk_norm_partial_rope_batched_decode_hd256_into;
pub(crate) use recurrent::gated_delta_rule_prefill_native_prepare_into;

use crate::recurrent;
