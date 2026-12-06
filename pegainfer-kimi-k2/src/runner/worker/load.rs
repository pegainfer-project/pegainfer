use super::*;
use crate::weights::KimiRankGpuWeights;
use crate::weights::fused_vstack_name;

pub(super) fn load_layer_forward_cache(
    ctx: &KimiRankGpuContext,
    weights: &mut KimiRankGpuWeights,
    layer: &KimiLayerWeightNames,
) -> Result<KimiLayerForwardCache> {
    let fused_qkv_a_proj = GpuWeight::from_device_matrix(
        weights
            .take_tensor(&fused_vstack_name(
                &layer.attention.q_a_proj,
                &layer.attention.kv_a_proj_with_mqa,
            ))?
            .into_bf16_matrix(
                ctx,
                KIMI_K2_MLA_QKV_A_OUT,
                KIMI_K2_HIDDEN,
                "fused_qkv_a_proj",
            )?,
    )?;
    let attention = KimiAttentionForwardCache {
        input_norm: NormWeight::from_device_vec(
            weights
                .take_tensor(&layer.attention.input_layernorm)?
                .into_bf16_vec(ctx, KIMI_K2_HIDDEN, "attention_input_norm")?,
        )?,
        fused_qkv_a_proj,
        q_a_norm: NormWeight::from_device_vec(
            weights
                .take_tensor(&layer.attention.q_a_layernorm)?
                .into_bf16_vec(ctx, KIMI_K2_Q_LORA_RANK, "attention_q_a_norm")?,
        )?,
        q_b_proj: weights
            .take_tensor(&layer.attention.q_b_proj)?
            .into_bf16_matrix_from_shape(ctx, "attention_q_b_proj")?,
        kv_a_norm: NormWeight::from_device_vec(
            weights
                .take_tensor(&layer.attention.kv_a_layernorm)?
                .into_bf16_vec(ctx, KIMI_K2_MLA_KV_LORA_RANK, "attention_kv_a_norm")?,
        )?,
        kv_b_proj: weights
            .take_tensor(&layer.attention.kv_b_proj)?
            .into_bf16_matrix_from_shape(ctx, "attention_kv_b_proj")?,
        o_proj: weights
            .take_tensor(&layer.attention.o_proj)?
            .into_bf16_matrix_from_shape(ctx, "attention_o_proj")?,
        post_attention_norm: NormWeight::from_device_vec(
            weights
                .take_tensor(&layer.attention.post_attention_layernorm)?
                .into_bf16_vec(ctx, KIMI_K2_HIDDEN, "post_attention_norm")?,
        )?,
    };

    let kind = match &layer.kind {
        KimiLayerWeightKindNames::Dense(mlp) => {
            let gate_up_proj = weights
                .take_tensor(&fused_vstack_name(&mlp.gate_proj, &mlp.up_proj))?
                .into_bf16_matrix_from_shape(ctx, "dense_gate_up_proj")?;
            let down_proj = weights
                .take_tensor(&mlp.down_proj)?
                .into_bf16_matrix_from_shape(ctx, "dense_down_proj")?;
            ensure_fused_mlp_shapes("dense_mlp", &gate_up_proj, &down_proj)?;
            KimiLayerForwardKindCache::Dense(KimiDenseForwardCache {
                gate_up_proj,
                down_proj,
            })
        }
        KimiLayerWeightKindNames::Moe(moe) => {
            let router = KimiRouterGpuWeights {
                gate_weight: weights.take_tensor(&moe.router.gate_weight)?,
                e_score_correction_bias: weights
                    .take_tensor(&moe.router.e_score_correction_bias)?,
            }
            .into_device_weights(ctx)?;
            let shared_gate_up_proj = weights
                .take_tensor(&fused_vstack_name(
                    &moe.shared_experts.gate_proj,
                    &moe.shared_experts.up_proj,
                ))?
                .into_bf16_matrix_from_shape(ctx, "shared_gate_up_proj")?;
            let shared_down_proj = weights
                .take_tensor(&moe.shared_experts.down_proj)?
                .into_bf16_matrix_from_shape(ctx, "shared_down_proj")?;
            ensure_fused_mlp_shapes("shared_expert", &shared_gate_up_proj, &shared_down_proj)?;
            KimiLayerForwardKindCache::Moe(KimiMoeForwardCache {
                router,
                shared_gate_up_proj,
                shared_down_proj,
            })
        }
    };

    Ok(KimiLayerForwardCache {
        layer_idx: layer.layer_idx,
        attention,
        kind,
    })
}

fn ensure_fused_mlp_shapes(label: &str, gate_up: &DeviceMatrix, down: &DeviceMatrix) -> Result<()> {
    ensure!(
        gate_up.cols == KIMI_K2_HIDDEN && gate_up.rows == 2 * down.cols,
        "{label} fused gate_up shape [{}, {}] must be [{}, {}]",
        gate_up.rows,
        gate_up.cols,
        2 * down.cols,
        KIMI_K2_HIDDEN
    );
    ensure!(
        down.rows == KIMI_K2_HIDDEN,
        "{label} down output dim must be {}, got {}",
        KIMI_K2_HIDDEN,
        down.rows
    );
    Ok(())
}
