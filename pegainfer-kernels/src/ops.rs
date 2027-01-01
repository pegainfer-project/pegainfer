//! GPU operations on device tensors.

mod attention;
#[cfg(feature = "moe")]
mod deepep;
#[cfg(feature = "deepseek-v2-lite")]
mod deepseek_v2_lite;
mod dflash2;
mod dflash2_conv;
mod draft_kv;
pub use draft_kv::draft_kv_gather_into;
pub use draft_kv::draft_kv_scatter_into;
mod speculative_sampling;
pub use speculative_sampling::SparseVerifyRequest;
pub use speculative_sampling::SparseVerifyScratch;
pub use speculative_sampling::sparse_speculative_sample;
#[cfg(feature = "deepseek-v2-lite")]
mod dsv2_routed_moe;
#[cfg(feature = "deepseek-v2-lite")]
pub use dsv2_routed_moe::DSV2_ROUTED_MOE_MAX_ROWS;
#[cfg(feature = "deepseek-v2-lite")]
pub use dsv2_routed_moe::Dsv2ExpertPointerTable;
#[cfg(feature = "deepseek-v2-lite")]
pub use dsv2_routed_moe::Dsv2RouteSummary;
#[cfg(feature = "deepseek-v2-lite")]
pub use dsv2_routed_moe::Dsv2RoutedMoeScratch;
#[cfg(feature = "deepseek-v2-lite")]
pub use dsv2_routed_moe::dsv2_lite_route_logits_into;
mod elementwise;
mod embedding;
#[cfg(feature = "gemma4")]
mod gemma4;
#[cfg(feature = "gemma4")]
mod gemma4_attention;
#[cfg(feature = "gemma4")]
mod gemma4_tilelang;
#[cfg(feature = "gemma4")]
mod gemma4_w4a16;
#[cfg(feature = "glm52")]
mod glm52;
#[cfg(feature = "k3")]
mod k3;
#[cfg(feature = "k3")]
mod k3_tilelang;
#[cfg(feature = "kimi-k2")]
mod kimi_k2;
mod kimi_k2_geometry;
mod linear;
mod lora;
#[cfg(any(feature = "gemma4", feature = "kimi-k2"))]
mod marlin_face;
mod norm;
#[cfg(feature = "qwen35")]
mod qwen35;
#[cfg(feature = "qwen4")]
mod qwen4;
mod sampling;

pub use attention::PrefillPagedPlan;
pub use attention::SUPPORTED_GQA_GROUP_SIZES;
pub use attention::dflash_qk_norm_rope_into;
pub use attention::eagle3_rope_into;
pub use attention::paged_attention_batch_decode_into;
pub use attention::paged_attention_batch_decode_split_kv_into;
pub use attention::paged_prefill_noncausal_split_into;
pub use attention::prefill_attention_paged_into;
pub use attention::qk_norm_rope_batch_decode_into;
pub use attention::single_decode_nhd_into;
pub use attention::single_prefill_nhd_noncausal_into;
pub use attention::single_prefill_nhd_noncausal_range_into;
#[cfg(feature = "moe")]
pub use deepep::DeepEp;
#[cfg(feature = "moe")]
pub use deepep::DeepEpAbi;
#[cfg(feature = "moe")]
pub use deepep::DeepEpBase;
#[cfg(feature = "moe")]
pub use deepep::DeepEpDispatchScratch;
#[cfg(feature = "moe")]
pub use deepep::DeepEpPrefillCounts;
#[cfg(feature = "glm52")]
pub use deepep::Glm52DeepEp;
#[cfg(feature = "glm52")]
pub use deepep::Glm52DeepEpAbi;
#[cfg(feature = "glm52")]
pub use deepep::Glm52Ep4DeepEpAbi;
#[cfg(feature = "glm52")]
pub use deepep::Glm52Ep16DeepEpAbi;
#[cfg(feature = "glm52")]
pub use deepep::Glm52Ep32DeepEpAbi;
#[cfg(feature = "glm52")]
pub use deepep::Glm52Ep64DeepEpAbi;
#[cfg(feature = "moe")]
pub use deepep::deepep_info;
#[cfg(feature = "moe")]
pub use deepep::deepep_unique_id;
#[cfg(feature = "glm52")]
pub use deepep::glm52_deepep_info;
#[cfg(feature = "glm52")]
pub use deepep::glm52_ep_deepep_unique_id;
#[cfg(feature = "deepseek-v2-lite")]
pub use deepseek_v2_lite::*;
pub use dflash2::DFLASH2_CANDIDATE_K;
pub use dflash2::DFlash2Scratch;
pub use dflash2::dflash2_select_into;
pub use dflash2_conv::dflash2_grouped_conv_into;
pub use elementwise::SuppressIds;
pub use elementwise::add_batch;
pub use elementwise::add_batch_inplace;
pub use elementwise::add_batch_into;
pub use elementwise::add_into;
pub use elementwise::add_scaled_bf16_into;
pub use elementwise::advance_decode_metadata;
pub use elementwise::bf16_bytes_to_f32_into;
pub use elementwise::copy_hidden_rows_into;
pub use elementwise::copy_hidden_rows_raw_into;
pub use elementwise::copy_hidden_token_range_into;
pub use elementwise::extract_hidden_rows_raw_into;
pub use elementwise::extract_vec;
pub use elementwise::extract_vec_ref;
pub use elementwise::extract_vec_ref_into;
pub use elementwise::f32_to_bf16_hidden_into;
pub use elementwise::gather_hidden_tokens_into;
pub use elementwise::gelu_tanh_mul_batch_into;
pub use elementwise::mask_position_zero_rows_into;
pub use elementwise::repeat_f32_for_reduce_scatter_into;
pub use elementwise::scale_bf16_in_place;
pub use elementwise::scale_f32_in_place;
pub use elementwise::scaled_add_rows_indexed_into;
pub use elementwise::scaled_add_rows_token_range_into;
pub use elementwise::silu_mul_batch;
pub use elementwise::silu_mul_batch_into;
pub use elementwise::silu_mul_fused_batch_into;
pub use elementwise::softcap_bf16_in_place;
pub use elementwise::split_qkv_into;
pub use elementwise::suppress_logits_bf16_in_place;
pub use elementwise::write_vec_into;
pub use embedding::embedding_batch;
pub use embedding::embedding_batch_vocab_shard;
pub use embedding::embedding_rows_into;
#[cfg(feature = "gemma4")]
pub use gemma4::*;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::Hd512DecodeMetadata;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::batch_prefill_paged_hd512_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::batch_prefill_paged_window_hd256_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::paged_attention_batch_decode_split_kv_hd512_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::qk_norm_partial_rope_paged_decode_hd512_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::qk_norm_partial_rope_paged_prefill_hd512_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::qkv_norm_rope_paged_decode_hd256_plain_into;
#[cfg(feature = "gemma4")]
pub use gemma4_attention::qkv_norm_rope_paged_prefill_hd256_plain_into;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::GlobalDecodeAttend;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd256_decode_window_into;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd256_prefill_window_into;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_decode_split_kv_into;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_prefill_arch;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_prefill_geometry;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_prefill_is_built;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_prefill_smem;
#[cfg(feature = "gemma4")]
pub use gemma4_tilelang::gemma4_hd512_prefill_varlen_into;
#[cfg(feature = "gemma4")]
pub use gemma4_w4a16::W4a16Matrix;
#[cfg(feature = "gemma4")]
pub use gemma4_w4a16::W4a16Scratch;
#[cfg(feature = "gemma4")]
pub use gemma4_w4a16::gemma4_w4a16_gemm_into;
#[cfg(feature = "gemma4")]
pub use gemma4_w4a16::gemma4_w4a16_geometry;
#[cfg(feature = "glm52")]
pub use glm52::*;
#[cfg(feature = "k3")]
pub use k3::*;
#[cfg(feature = "k3")]
pub use k3_tilelang::*;
#[cfg(feature = "kimi-k2")]
pub use kimi_k2::*;
pub use kimi_k2_geometry::*;
pub use linear::GEMM_LT_MAX_N;
pub use linear::NumericPolicy;
pub use linear::PinAlgoConfig;
pub(crate) use linear::ensure_tuned_policy;
pub use linear::gemm;
pub use linear::gemm_bf16_f32;
pub use linear::gemm_graphsafe_into_checked;
pub use linear::gemm_graphsafe_ref_into_checked;
pub use linear::gemm_into;
pub use linear::gemm_into_checked;
pub use linear::gemm_lt_pin_check;
pub use linear::gemm_lt_pin_into_checked;
pub use linear::gemm_lt_pin_tune;
pub use linear::gemm_lt_pin_warmup;
pub use linear::gemm_lt_tune;
pub use linear::gemm_per_token;
pub use linear::gemm_rows_into;
pub use linear::gemm_rows_into_checked;
pub use linear::gemm_rows_span_into_checked;
pub use linear::gemm_strided_batched_bf16;
pub use linear::gemm_strided_batched_f32;
pub use linear::gemm_token_range_into_checked;
pub use linear::gemv;
pub use linear::linear;
pub use linear::numeric_policy;
pub use linear::per_token_served;
pub use linear::pin_served;
pub use linear::reset_numeric_policy_counters;
pub use linear::set_n1_matvec;
pub use linear::set_numeric_policy;
pub use linear::uses_matvec_for_aligned_projection;
pub use lora::LoraDecodeGroupedProjection;
pub use lora::lora_decode_fused_delta_group3_into;
pub use lora::lora_decode_fused_delta_into;
pub use lora::pack_lora_b_rows_into;
pub use norm::GatedNormActivation;
pub use norm::dual_rms_norm_add_batch_into;
pub use norm::fused_add_rms_norm_batch_into;
pub use norm::fused_add_rms_norm_round_batch_into;
pub use norm::fused_add_rms_norm_round_into;
pub use norm::layer_norm_into;
pub use norm::rms_norm;
pub use norm::rms_norm_add_rms_norm_round_batch_into;
pub use norm::rms_norm_add_scale_batch_into;
pub use norm::rms_norm_batch_dual_into;
pub use norm::rms_norm_batch_into;
pub use norm::rms_norm_batch_offset_into;
pub use norm::rms_norm_gated_batch_into;
pub use norm::rms_norm_into;
pub use norm::rms_norm_offset_into;
pub use norm::rms_norm_rows_into;
// "hc" is the Qwen4 hyper-connection block (`Qwen4ExpTextGatedResidual`); the
// three ops are its elementwise tail — see `ops/qwen4.rs`.
#[cfg(feature = "qwen4")]
pub use qwen4::COMPILED_PLE_GEOMETRIES;
#[cfg(feature = "qwen4")]
pub use qwen4::COMPILED_QSA_GEOMETRIES;
#[cfg(feature = "qwen4")]
pub use qwen4::COMPILED_ROUTE_GEOMETRIES;
#[cfg(feature = "qwen4")]
pub use qwen4::FP8_SCALE_BLOCK;
#[cfg(feature = "qwen4")]
pub use qwen4::HcMixScratch;
#[cfg(feature = "qwen4")]
pub use qwen4::PleBlockGeometry;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4Fp8Experts;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4GroupedFp8Scratch;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4GroupedGemmScratch;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4MoeGeometry;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4RouteMetaScratch;
#[cfg(feature = "qwen4")]
pub use qwen4::Qwen4SharedBranchScratch;
#[cfg(feature = "qwen4")]
pub use qwen4::hc_mix_into;
#[cfg(feature = "qwen4")]
pub use qwen4::hc_mul_branch_combine_into;
#[cfg(feature = "qwen4")]
pub use qwen4::hc_scatter_add_into;
#[cfg(feature = "qwen4")]
pub use qwen4::hc_sigmoid_affine_into;
#[cfg(feature = "qwen4")]
pub use qwen4::hc_silu_scaled_into;
#[cfg(feature = "qwen4")]
pub use qwen4::ple_block_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qsa_indexer_block_scores_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qsa_indexer_select_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qsa_sparse_attention_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_combine_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_grouped_fp8_gemm_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_grouped_gemm_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_route_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_route_meta_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_shared_branch_into;
#[cfg(feature = "qwen4")]
pub use qwen4::qwen4_moe_weighted_combine_into;
#[cfg(feature = "qwen4")]
pub use qwen4::rms_norm_grouped_offset_batch_into;
#[cfg(feature = "qwen35")]
pub use qwen35::GDN_AOT_KEY_HEAD_DIM;
#[cfg(feature = "qwen35")]
pub use qwen35::GDN_AOT_VALUE_HEAD_DIM;
#[cfg(feature = "qwen35")]
pub use qwen35::GdrChunkwiseScratch35;
#[cfg(feature = "qwen35")]
pub use qwen35::Hd256Prefill;
#[cfg(feature = "qwen35")]
pub use qwen35::LINEAR_CONV_MAX_KERNEL_DIM;
#[cfg(feature = "qwen35")]
pub use qwen35::Qwen35DecodeGemm;
#[cfg(feature = "qwen35")]
pub use qwen35::Qwen35GdnAot;
#[cfg(feature = "qwen35")]
pub use qwen35::Qwen35GdnGeometry;
#[cfg(feature = "qwen35")]
pub use qwen35::Qwen35GdnWorkspace;
#[cfg(feature = "qwen35")]
pub use qwen35::attention_decode_via_prefill_hd256_into;
#[cfg(feature = "qwen35")]
pub use qwen35::attention_prefill_hd256_into;
#[cfg(feature = "qwen35")]
pub use qwen35::conv1d_decode_batch_into;
#[cfg(feature = "qwen35")]
pub use qwen35::conv1d_prefill_batch_into;
#[cfg(feature = "qwen35")]
pub use qwen35::gated_delta_rule_decode_batch_into;
#[cfg(feature = "qwen35")]
pub use qwen35::gated_delta_rule_prefill_chunkwise_into;
#[cfg(feature = "qwen35")]
pub use qwen35::paged_attention_batch_decode_hd256_into;
#[cfg(feature = "qwen35")]
pub use qwen35::paged_attention_batch_decode_split_hd256_into;
#[cfg(feature = "qwen35")]
pub use qwen35::paged_attention_batch_decode_via_prefill_hd256_into;
#[cfg(feature = "qwen35")]
pub use qwen35::qk_norm_partial_rope_batched_decode_hd256_into;
pub use sampling::BatchSamplingRow;
pub use sampling::BatchSamplingScratch;
pub use sampling::argmax;
pub use sampling::argmax_batch_bf16_into;
pub use sampling::argmax_batch_bf16_split_indexed_into;
pub use sampling::argmax_batch_bf16_split_partials_len;
pub use sampling::argmax_bf16_split_into;
pub use sampling::flashinfer_top1_batch_into;
pub use sampling::flashinfer_top1_row_states_bytes;
pub use sampling::gpu_sample_batch_into;
pub use sampling::hedge_ladder_force_into;
pub use sampling::logprob_topk_batch_bf16_into;
pub use sampling::markov_step_argmax_into;
pub use sampling::markov_step_argmax_mapped_into;
pub use sampling::markov_step_argmax_partials_len;
pub use sampling::markov_step_top2_into;

pub(crate) fn checked_i32(value: usize, what: &str) -> anyhow::Result<i32> {
    i32::try_from(value).map_err(|_| anyhow::anyhow!("{what} {value} does not fit i32"))
}

pub(crate) fn checked_u32(value: usize, what: &str) -> anyhow::Result<u32> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("{what} {value} does not fit u32"))
}

/// Calling thread's last FFI exception message, ready to append to an error;
/// empty unless `result` is the -1 sentinel set by the C++ guard. Public for
/// crates that call guarded FFI entries directly instead of through a wrapper.
pub fn ffi_exception_message(result: i32) -> String {
    if result != -1 {
        return String::new();
    }
    let ptr = unsafe { crate::ffi::pegainfer_kernels_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    let text = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy();
    if text.is_empty() {
        String::new()
    } else {
        format!(": {text}")
    }
}

/// `PEGAINFER_CUBLAS_STATUS_BASE` in `csrc/shared/ffi_guard.cuh`: an entry
/// point that calls cuBLAS returns it plus the `cublasStatus_t` on a cuBLAS
/// failure, and the `cudaError_t` otherwise.
pub const CUBLAS_STATUS_BASE: i32 = 100_000;

/// Name a nonzero status from such an entry point, for an error message.
pub fn ffi_status_detail(status: i32) -> String {
    if status >= CUBLAS_STATUS_BASE {
        format!("cublas_status={}", status - CUBLAS_STATUS_BASE)
    } else {
        format!("cuda_status={status}")
    }
}

mod grammar;
pub use grammar::GrammarMaskScratch;
