use super::load::dtype_element_bytes;
use super::manifest::KimiAttentionWeightNames;
use super::manifest::KimiInt4ProjectionWeightNames;
use super::manifest::KimiLayerWeightKindNames;
use super::manifest::KimiMoeLayerWeightNames;
use super::manifest::KimiRankWeightNames;
use super::manifest::KimiRoutedExpertWeightNames;
use super::*;

pub(crate) struct KimiGpuRawTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub data: CudaSlice<u8>,
}

/// Host-staged raw routed-expert tensor awaiting per-layer Marlin packing.
/// Keeping the 17,280 transient routed-expert tensors off the GPU avoids
/// interleaving short-lived raw allocations with permanent weights inside
/// CUDA's stream-ordered memory pool.
pub(crate) struct KimiHostRawTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub data: Vec<u8>,
}

pub(crate) struct KimiRankGpuWeights {
    pub rank: usize,
    pub tensors: BTreeMap<String, KimiGpuRawTensor>,
    pub total_bytes: usize,
}

pub(crate) struct KimiRouterGpuWeights {
    pub gate_weight: KimiGpuRawTensor,
    pub e_score_correction_bias: KimiGpuRawTensor,
}

pub(crate) struct KimiRouterDeviceWeights {
    pub gate_weight: GpuWeight<KIMI_K2_ROUTED_EXPERTS, KIMI_K2_HIDDEN>,
    pub e_score_correction_bias: CudaSlice<f32>,
}

struct KimiInt4ProjectionHostWeights<'a> {
    pub weight_packed: &'a KimiHostRawTensor,
    pub weight_scale: &'a KimiHostRawTensor,
}

/// Reusable staging and gate/up Marlin reorder buffers shared across all 60
/// MoE layers of one rank. Allocated once before any permanent weights and
/// dropped once after all layers are packed so temporary allocations never
/// fragment permanent weight slabs inside CUDA's default memory pool.
pub(crate) struct KimiExpertPackScratch {
    host_packed: Vec<u8>,
    host_scale: Vec<bf16>,
    weight_packed_offset_binary: CudaSlice<u8>,
    weight_scale_checkpoint: CudaSlice<bf16>,
    gate_packed: CudaSlice<u8>,
    gate_scale: CudaSlice<bf16>,
    up_packed: CudaSlice<u8>,
    up_scale: CudaSlice<bf16>,
}

impl KimiExpertPackScratch {
    pub(crate) fn new(ctx: &KimiRankGpuContext, ep_rank: usize) -> Result<Self> {
        let gate_manifest = KimiInt4WeightManifest::ep8(
            KimiInt4ProjectionRole::Gate.kernel_role(),
            ep_rank,
            KimiInt4NibbleOrder::LowThenHigh,
        );
        let up_manifest = KimiInt4WeightManifest::ep8(
            KimiInt4ProjectionRole::Up.kernel_role(),
            ep_rank,
            KimiInt4NibbleOrder::LowThenHigh,
        );
        let down_manifest = KimiInt4WeightManifest::ep8(
            KimiInt4ProjectionRole::Down.kernel_role(),
            ep_rank,
            KimiInt4NibbleOrder::LowThenHigh,
        );
        gate_manifest.validate()?;
        up_manifest.validate()?;
        down_manifest.validate()?;
        let packed_bytes = gate_manifest.packed_shape.elements();
        let scale_elems = gate_manifest.scale_shape.elements();
        ensure!(
            up_manifest.packed_shape.elements() == packed_bytes
                && down_manifest.packed_shape.elements() == packed_bytes
                && up_manifest.scale_shape.elements() == scale_elems
                && down_manifest.scale_shape.elements() == scale_elems,
            "Kimi expert Marlin staging expects identical packed/scale sizes across gate/up/down"
        );
        Ok(Self {
            host_packed: vec![0u8; packed_bytes],
            host_scale: vec![bf16::ZERO; scale_elems],
            weight_packed_offset_binary: ctx.stream().alloc_zeros::<u8>(packed_bytes)?,
            weight_scale_checkpoint: ctx.stream().alloc_zeros::<bf16>(scale_elems)?,
            gate_packed: ctx.stream().alloc_zeros::<u8>(packed_bytes)?,
            gate_scale: ctx.stream().alloc_zeros::<bf16>(scale_elems)?,
            up_packed: ctx.stream().alloc_zeros::<u8>(packed_bytes)?,
            up_scale: ctx.stream().alloc_zeros::<bf16>(scale_elems)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KimiInt4ProjectionRole {
    Gate,
    Up,
    Down,
}

impl KimiInt4ProjectionRole {
    const fn dims(self) -> (usize, usize) {
        match self {
            Self::Gate | Self::Up => (KIMI_K2_EXPERT_INTERMEDIATE, KIMI_K2_HIDDEN),
            Self::Down => (KIMI_K2_HIDDEN, KIMI_K2_EXPERT_INTERMEDIATE),
        }
    }

    const fn kernel_role(self) -> KimiInt4ExpertRole {
        match self {
            Self::Gate => KimiInt4ExpertRole::W1Gate,
            Self::Up => KimiInt4ExpertRole::W3Up,
            Self::Down => KimiInt4ExpertRole::W2Down,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct KimiExpertMajorProjectionPlan {
    pub local_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub packed_bytes: usize,
    pub scale_bytes: usize,
}

pub(crate) struct KimiExpertMajorProjectionMarlinBuffers {
    pub manifest: KimiInt4WeightManifest,
    pub weight_packed_marlin_uint4b8: CudaSlice<u8>,
    pub weight_scale_marlin_permuted: CudaSlice<bf16>,
}

impl KimiExpertMajorProjectionMarlinBuffers {
    fn as_marlin_weight(&self) -> KimiMarlinInt4Weight<'_> {
        KimiMarlinInt4Weight {
            manifest: self.manifest,
            weight_packed_uint4b8: &self.weight_packed_marlin_uint4b8,
            weight_scale_permuted: &self.weight_scale_marlin_permuted,
        }
    }

    fn package_bytes(&self) -> usize {
        self.weight_packed_marlin_uint4b8.len()
            + self.weight_scale_marlin_permuted.len() * std::mem::size_of::<bf16>()
    }
}

pub(crate) struct KimiExpertMajorW13MarlinBuffers {
    pub local_experts: usize,
    pub in_dim: usize,
    pub intermediate_dim: usize,
    pub group_size: usize,
    pub weight_packed_marlin_uint4b8: CudaSlice<u8>,
    pub weight_scale_marlin_permuted: CudaSlice<bf16>,
}

impl KimiExpertMajorW13MarlinBuffers {
    fn as_marlin_weight(&self) -> KimiMarlinFusedW13Int4Weight<'_> {
        KimiMarlinFusedW13Int4Weight {
            local_experts: self.local_experts,
            in_dim: self.in_dim,
            intermediate_dim: self.intermediate_dim,
            group_size: self.group_size,
            weight_packed_uint4b8: &self.weight_packed_marlin_uint4b8,
            weight_scale_permuted: &self.weight_scale_marlin_permuted,
        }
    }

    fn package_bytes(&self) -> usize {
        self.weight_packed_marlin_uint4b8.len()
            + self.weight_scale_marlin_permuted.len() * std::mem::size_of::<bf16>()
    }
}

pub(crate) struct KimiMoeLayerExpertMarlinWeights {
    pub layer_idx: usize,
    pub w13: KimiExpertMajorW13MarlinBuffers,
    pub down: KimiExpertMajorProjectionMarlinBuffers,
    pub total_bytes: usize,
}

pub(crate) struct KimiRankExpertMarlinWeights {
    pub rank: usize,
    pub local_expert_range: Range<usize>,
    pub layers: Vec<KimiMoeLayerExpertMarlinWeights>,
    pub total_bytes: usize,
}

impl KimiMoeLayerExpertMarlinWeights {
    pub(crate) fn as_marlin_weights(&self) -> KimiMarlinInt4ExpertWeights<'_> {
        KimiMarlinInt4ExpertWeights {
            w13: self.w13.as_marlin_weight(),
            w2_down: self.down.as_marlin_weight(),
        }
    }
}

impl KimiGpuRawTensor {
    pub(crate) fn into_bf16_matrix(
        self,
        ctx: &KimiRankGpuContext,
        rows: usize,
        cols: usize,
        role: &str,
    ) -> Result<DeviceMatrix> {
        validate_raw_tensor(&self, Dtype::BF16, &[rows, cols], role)?;
        Ok(DeviceMatrix {
            data: into_typed_slice::<bf16>(ctx, self)?,
            rows,
            cols,
        })
    }

    pub(crate) fn into_bf16_matrix_from_shape(
        self,
        ctx: &KimiRankGpuContext,
        role: &str,
    ) -> Result<DeviceMatrix> {
        ensure!(
            self.shape.len() == 2,
            "Kimi {role} tensor {} must be rank-2, got {:?}",
            self.name,
            self.shape
        );
        let rows = self.shape[0];
        let cols = self.shape[1];
        self.into_bf16_matrix(ctx, rows, cols, role)
    }

    pub(crate) fn into_bf16_vec(
        self,
        ctx: &KimiRankGpuContext,
        len: usize,
        role: &str,
    ) -> Result<DeviceVec> {
        validate_raw_tensor(&self, Dtype::BF16, &[len], role)?;
        Ok(DeviceVec {
            data: into_typed_slice::<bf16>(ctx, self)?,
            len,
        })
    }
}

/// Canonical key in [`KimiRankGpuWeights::tensors`] for two row-major bf16
/// projections concatenated along rows on the host before upload so neither
/// half ever creates a short-lived GPU allocation inside CUDA's memory pool.
pub(crate) fn fused_vstack_name(top: &str, bottom: &str) -> String {
    format!("{top}+{bottom}")
}

/// Concatenate two host-staged bf16 matrices along rows and upload the fused
/// weight directly into `weights.tensors` as one permanent GPU allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_fused_bf16_vstack_pair(
    ctx: &KimiRankGpuContext,
    weights: &mut KimiRankGpuWeights,
    host_vstack: &mut BTreeMap<String, KimiHostRawTensor>,
    top_name: &str,
    bottom_name: &str,
    expected_top_shape: Option<[usize; 2]>,
    expected_bottom_shape: Option<[usize; 2]>,
    role: &str,
) -> Result<()> {
    let top = host_vstack
        .remove(top_name)
        .with_context(|| format!("missing Kimi host vstack tensor {top_name} ({role})"))?;
    let bottom = host_vstack
        .remove(bottom_name)
        .with_context(|| format!("missing Kimi host vstack tensor {bottom_name} ({role})"))?;
    ensure!(
        top.dtype == Dtype::BF16 && bottom.dtype == Dtype::BF16,
        "Kimi {role} vstack expects BF16, got {:?} and {:?}",
        top.dtype,
        bottom.dtype
    );
    ensure!(
        top.shape.len() == 2 && bottom.shape.len() == 2,
        "Kimi {role} vstack expects rank-2 tensors, got {:?} and {:?}",
        top.shape,
        bottom.shape
    );
    if let Some(shape) = expected_top_shape {
        validate_host_raw_tensor(&top, Dtype::BF16, &shape, role)?;
    } else {
        validate_host_raw_tensor(&top, Dtype::BF16, &top.shape, role)?;
    }
    if let Some(shape) = expected_bottom_shape {
        validate_host_raw_tensor(&bottom, Dtype::BF16, &shape, role)?;
    } else {
        validate_host_raw_tensor(&bottom, Dtype::BF16, &bottom.shape, role)?;
    }
    ensure!(
        top.shape[1] == bottom.shape[1],
        "Kimi {role} vstack column mismatch: {:?} vs {:?}",
        top.shape,
        bottom.shape
    );
    if expected_top_shape.is_none() && expected_bottom_shape.is_none() {
        ensure!(
            top.shape[0] == bottom.shape[0],
            "Kimi {role} vstack row mismatch: {:?} vs {:?}",
            top.shape,
            bottom.shape
        );
    }
    let fused_shape = vec![top.shape[0] + bottom.shape[0], top.shape[1]];
    let fused_bytes = top.bytes + bottom.bytes;
    let mut combined = Vec::with_capacity(fused_bytes);
    combined.extend_from_slice(&top.data);
    combined.extend_from_slice(&bottom.data);
    drop(top);
    drop(bottom);
    let name = fused_vstack_name(top_name, bottom_name);
    let data = ctx
        .stream()
        .clone_htod(combined.as_slice())
        .with_context(|| format!("failed to copy fused Kimi tensor {name} to GPU"))?;
    weights.total_bytes += fused_bytes;
    ensure!(
        weights
            .tensors
            .insert(
                name.clone(),
                KimiGpuRawTensor {
                    name: name.clone(),
                    dtype: Dtype::BF16,
                    shape: fused_shape,
                    bytes: fused_bytes,
                    data,
                },
            )
            .is_none(),
        "duplicate fused Kimi tensor {name}"
    );
    Ok(())
}

impl KimiRankGpuWeights {
    /// Remove `name` from the host-staged map and hand the owned tensor to the
    /// caller, keeping `total_bytes` in sync with the tensors still resident.
    ///
    /// Early drops rely on every D2D copy executing on the same single
    /// `ctx.stream()` that owns the `CudaSlice`: `KimiRankGpuContext::new`
    /// disables event tracking, so a dropped raw tensor is not kept alive by
    /// the copies that read it.
    pub(crate) fn take_tensor(&mut self, name: &str) -> Result<KimiGpuRawTensor> {
        let tensor = self
            .tensors
            .remove(name)
            .with_context(|| format!("missing Kimi forward tensor {name}"))?;
        ensure!(
            tensor.bytes <= self.total_bytes,
            "Kimi rank {} take tensor {name} would remove {} bytes from {} total bytes",
            self.rank,
            tensor.bytes,
            self.total_bytes
        );
        self.total_bytes -= tensor.bytes;
        Ok(tensor)
    }

    pub(crate) fn validate_non_expert_typed_view(&self, names: &KimiRankWeightNames) -> Result<()> {
        ensure!(
            self.rank == names.rank,
            "Kimi GPU rank {} does not match typed names rank {}",
            self.rank,
            names.rank
        );
        self.expect_tensor(&names.top.token_embedding, Dtype::BF16)?;
        self.expect_tensor(&names.top.final_norm, Dtype::BF16)?;
        self.expect_tensor(&names.top.lm_head, Dtype::BF16)?;
        for layer in &names.layers {
            validate_attention_resident_tensors(self, &layer.attention)?;
            match &layer.kind {
                KimiLayerWeightKindNames::Dense(mlp) => {
                    self.expect_tensor(
                        &fused_vstack_name(&mlp.gate_proj, &mlp.up_proj),
                        Dtype::BF16,
                    )?;
                    self.expect_tensor(&mlp.down_proj, Dtype::BF16)?;
                }
                KimiLayerWeightKindNames::Moe(moe) => {
                    self.expect_tensor(&moe.router.gate_weight, Dtype::BF16)?;
                    self.expect_tensor(&moe.router.e_score_correction_bias, Dtype::F32)?;
                    self.expect_tensor(
                        &fused_vstack_name(
                            &moe.shared_experts.gate_proj,
                            &moe.shared_experts.up_proj,
                        ),
                        Dtype::BF16,
                    )?;
                    self.expect_tensor(&moe.shared_experts.down_proj, Dtype::BF16)?;
                }
            }
        }
        Ok(())
    }

    fn expect_tensor(&self, name: &str, dtype: Dtype) -> Result<&KimiGpuRawTensor> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing Kimi GPU tensor {name}"))?;
        ensure!(
            tensor.dtype == dtype,
            "Kimi GPU tensor {name} dtype {:?} does not match expected {:?}",
            tensor.dtype,
            dtype
        );
        Ok(tensor)
    }
}

pub(crate) fn pack_loaded_expert_marlin_layers(
    ctx: &KimiRankGpuContext,
    names: &KimiRankWeightNames,
    host_experts: &mut BTreeMap<String, KimiHostRawTensor>,
    scratch: &mut KimiExpertPackScratch,
    packed_layers: &mut BTreeSet<usize>,
    out: &mut Vec<KimiMoeLayerExpertMarlinWeights>,
) -> Result<()> {
    ctx.set_current()?;
    for layer in &names.layers {
        let KimiLayerWeightKindNames::Moe(moe) = &layer.kind else {
            continue;
        };
        if packed_layers.contains(&layer.layer_idx)
            || !has_all_routed_expert_host_raw(host_experts, moe)
        {
            continue;
        }
        let weights = pack_moe_layer_expert_marlin_weights(
            ctx,
            names,
            host_experts,
            scratch,
            layer.layer_idx,
            moe,
        )?;
        weights.as_marlin_weights().validate()?;
        remove_packaged_routed_expert_host_tensors(host_experts, moe)?;
        packed_layers.insert(layer.layer_idx);
        out.push(weights);
    }
    Ok(())
}

fn expect_host_tensor<'a>(
    host_experts: &'a BTreeMap<String, KimiHostRawTensor>,
    name: &str,
    dtype: Dtype,
) -> Result<&'a KimiHostRawTensor> {
    let tensor = host_experts
        .get(name)
        .with_context(|| format!("missing Kimi host expert tensor {name}"))?;
    ensure!(
        tensor.dtype == dtype,
        "Kimi host expert tensor {name} dtype {:?} does not match expected {:?}",
        tensor.dtype,
        dtype
    );
    Ok(tensor)
}

fn int4_projection_host_view<'a>(
    host_experts: &'a BTreeMap<String, KimiHostRawTensor>,
    projection: &'a KimiInt4ProjectionWeightNames,
) -> Result<KimiInt4ProjectionHostWeights<'a>> {
    Ok(KimiInt4ProjectionHostWeights {
        weight_packed: expect_host_tensor(host_experts, &projection.weight_packed, Dtype::I32)?,
        weight_scale: expect_host_tensor(host_experts, &projection.weight_scale, Dtype::BF16)?,
    })
}

fn pack_moe_layer_expert_marlin_weights(
    ctx: &KimiRankGpuContext,
    names: &KimiRankWeightNames,
    host_experts: &BTreeMap<String, KimiHostRawTensor>,
    scratch: &mut KimiExpertPackScratch,
    layer_idx: usize,
    moe: &KimiMoeLayerWeightNames,
) -> Result<KimiMoeLayerExpertMarlinWeights> {
    validate_local_expert_name_order(
        names.rank,
        layer_idx,
        names.plan.local_expert_range.clone(),
        &moe.routed_experts,
    )?;

    let ep_rank = names.plan.ep_rank;
    let gate_views = moe
        .routed_experts
        .iter()
        .map(|expert| int4_projection_host_view(host_experts, &expert.gate_proj))
        .collect::<Result<Vec<_>>>()?;
    let (gate_plan, gate_manifest) = pack_projection_into_buffers(
        ctx,
        ep_rank,
        KimiInt4ProjectionRole::Gate,
        gate_views.iter(),
        &mut scratch.host_packed,
        &mut scratch.host_scale,
        &mut scratch.weight_packed_offset_binary,
        &mut scratch.weight_scale_checkpoint,
        &mut scratch.gate_packed,
        &mut scratch.gate_scale,
    )?;

    let up_views = moe
        .routed_experts
        .iter()
        .map(|expert| int4_projection_host_view(host_experts, &expert.up_proj))
        .collect::<Result<Vec<_>>>()?;
    let (up_plan, up_manifest) = pack_projection_into_buffers(
        ctx,
        ep_rank,
        KimiInt4ProjectionRole::Up,
        up_views.iter(),
        &mut scratch.host_packed,
        &mut scratch.host_scale,
        &mut scratch.weight_packed_offset_binary,
        &mut scratch.weight_scale_checkpoint,
        &mut scratch.up_packed,
        &mut scratch.up_scale,
    )?;

    let w13 = fuse_expert_major_w13_marlin_buffers(
        ctx,
        &gate_plan,
        gate_manifest,
        &scratch.gate_packed,
        &scratch.gate_scale,
        &up_plan,
        up_manifest,
        &scratch.up_packed,
        &scratch.up_scale,
    )?;

    let down_views = moe
        .routed_experts
        .iter()
        .map(|expert| int4_projection_host_view(host_experts, &expert.down_proj))
        .collect::<Result<Vec<_>>>()?;
    let mut down_packed = ctx
        .stream()
        .alloc_zeros::<u8>(scratch.weight_packed_offset_binary.len())?;
    let mut down_scale = ctx
        .stream()
        .alloc_zeros::<bf16>(scratch.weight_scale_checkpoint.len())?;
    let (_down_plan, down_manifest) = pack_projection_into_buffers(
        ctx,
        ep_rank,
        KimiInt4ProjectionRole::Down,
        down_views.iter(),
        &mut scratch.host_packed,
        &mut scratch.host_scale,
        &mut scratch.weight_packed_offset_binary,
        &mut scratch.weight_scale_checkpoint,
        &mut down_packed,
        &mut down_scale,
    )?;
    let down = KimiExpertMajorProjectionMarlinBuffers {
        manifest: down_manifest,
        weight_packed_marlin_uint4b8: down_packed,
        weight_scale_marlin_permuted: down_scale,
    };
    let total_bytes = w13.package_bytes() + down.package_bytes();
    Ok(KimiMoeLayerExpertMarlinWeights {
        layer_idx,
        w13,
        down,
        total_bytes,
    })
}

fn has_all_routed_expert_host_raw(
    host_experts: &BTreeMap<String, KimiHostRawTensor>,
    moe: &KimiMoeLayerWeightNames,
) -> bool {
    moe.routed_experts.iter().all(|expert| {
        has_int4_projection_host_raw(host_experts, &expert.gate_proj)
            && has_int4_projection_host_raw(host_experts, &expert.up_proj)
            && has_int4_projection_host_raw(host_experts, &expert.down_proj)
    })
}

fn remove_packaged_routed_expert_host_tensors(
    host_experts: &mut BTreeMap<String, KimiHostRawTensor>,
    moe: &KimiMoeLayerWeightNames,
) -> Result<()> {
    let mut names = Vec::with_capacity(moe.routed_experts.len() * 6);
    for expert in &moe.routed_experts {
        push_int4_projection_raw_tensor_names(&expert.gate_proj, &mut names);
        push_int4_projection_raw_tensor_names(&expert.up_proj, &mut names);
        push_int4_projection_raw_tensor_names(&expert.down_proj, &mut names);
    }
    for name in names {
        host_experts.remove(name.as_str()).with_context(|| {
            format!("missing Kimi host raw tensor {name} during package cleanup")
        })?;
    }
    Ok(())
}

fn validate_attention_resident_tensors(
    weights: &KimiRankGpuWeights,
    attention: &KimiAttentionWeightNames,
) -> Result<()> {
    weights.expect_tensor(&attention.input_layernorm, Dtype::BF16)?;
    weights.expect_tensor(
        &fused_vstack_name(&attention.q_a_proj, &attention.kv_a_proj_with_mqa),
        Dtype::BF16,
    )?;
    weights.expect_tensor(&attention.q_a_layernorm, Dtype::BF16)?;
    weights.expect_tensor(&attention.q_b_proj, Dtype::BF16)?;
    weights.expect_tensor(&attention.kv_a_layernorm, Dtype::BF16)?;
    weights.expect_tensor(&attention.kv_b_proj, Dtype::BF16)?;
    weights.expect_tensor(&attention.o_proj, Dtype::BF16)?;
    weights.expect_tensor(&attention.post_attention_layernorm, Dtype::BF16)?;
    Ok(())
}

fn has_int4_projection_host_raw(
    tensors: &BTreeMap<String, KimiHostRawTensor>,
    projection: &KimiInt4ProjectionWeightNames,
) -> bool {
    tensors.contains_key(&projection.weight_packed)
        && tensors.contains_key(&projection.weight_scale)
}

impl KimiRouterGpuWeights {
    pub(crate) fn into_device_weights(
        self,
        ctx: &KimiRankGpuContext,
    ) -> Result<KimiRouterDeviceWeights> {
        ctx.set_current()?;
        validate_raw_tensor(
            &self.gate_weight,
            Dtype::BF16,
            &[KIMI_K2_ROUTED_EXPERTS, KIMI_K2_HIDDEN],
            "router gate_weight",
        )?;
        validate_raw_tensor(
            &self.e_score_correction_bias,
            Dtype::F32,
            &[KIMI_K2_ROUTED_EXPERTS],
            "router e_score_correction_bias",
        )?;
        let gate_data = into_typed_slice::<bf16>(ctx, self.gate_weight)?;
        let e_score_correction_bias = into_typed_slice::<f32>(ctx, self.e_score_correction_bias)?;
        Ok(KimiRouterDeviceWeights {
            gate_weight: GpuWeight::from_device_matrix(DeviceMatrix {
                data: gate_data,
                rows: KIMI_K2_ROUTED_EXPERTS,
                cols: KIMI_K2_HIDDEN,
            })?,
            e_score_correction_bias,
        })
    }
}

fn validate_expert_major_projection<'a>(
    role: KimiInt4ProjectionRole,
    projections: impl IntoIterator<Item = &'a KimiInt4ProjectionHostWeights<'a>>,
) -> Result<KimiExpertMajorProjectionPlan> {
    let projections = projections.into_iter().collect::<Vec<_>>();
    ensure!(
        !projections.is_empty(),
        "Kimi expert-major projection cannot be empty"
    );
    let (out_dim, in_dim) = role.dims();
    let packed_i32_shape = [out_dim, in_dim / 8];
    let scale_bf16_shape = [out_dim, in_dim / KIMI_K2_INT4_GROUP_SIZE];
    let mut packed_bytes = 0usize;
    let mut scale_bytes = 0usize;
    for projection in &projections {
        validate_host_raw_tensor(
            projection.weight_packed,
            Dtype::I32,
            &packed_i32_shape,
            "weight_packed",
        )?;
        validate_host_raw_tensor(
            projection.weight_scale,
            Dtype::BF16,
            &scale_bf16_shape,
            "weight_scale",
        )?;
        packed_bytes += projection.weight_packed.bytes;
        scale_bytes += projection.weight_scale.bytes;
    }
    Ok(KimiExpertMajorProjectionPlan {
        local_experts: projections.len(),
        out_dim,
        in_dim,
        packed_bytes,
        scale_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_projection_into_buffers<'a>(
    ctx: &KimiRankGpuContext,
    ep_rank: usize,
    role: KimiInt4ProjectionRole,
    projections: impl IntoIterator<Item = &'a KimiInt4ProjectionHostWeights<'a>>,
    host_packed: &mut [u8],
    host_scale: &mut [bf16],
    weight_packed_offset_binary: &mut CudaSlice<u8>,
    weight_scale_checkpoint: &mut CudaSlice<bf16>,
    weight_packed_marlin_uint4b8: &mut CudaSlice<u8>,
    weight_scale_marlin_permuted: &mut CudaSlice<bf16>,
) -> Result<(KimiExpertMajorProjectionPlan, KimiInt4WeightManifest)> {
    let projections = projections.into_iter().collect::<Vec<_>>();
    let plan = validate_expert_major_projection(role, projections.iter().copied())?;
    let manifest = KimiInt4WeightManifest::ep8(
        role.kernel_role(),
        ep_rank,
        KimiInt4NibbleOrder::LowThenHigh,
    );
    manifest.validate()?;
    ensure!(
        manifest.local_experts == plan.local_experts
            && manifest.logical_shape.out_dim == plan.out_dim
            && manifest.logical_shape.in_dim == plan.in_dim
            && manifest.packed_shape.elements() == plan.packed_bytes
            && manifest.scale_shape.elements() * std::mem::size_of::<bf16>() == plan.scale_bytes,
        "Kimi {:?} expert-major plan does not match Marlin manifest {:?}",
        role,
        manifest
    );

    gather_host_bytes_contiguous(
        projections
            .iter()
            .map(|projection| projection.weight_packed),
        host_packed,
        plan.packed_bytes,
        "weight_packed",
    )?;
    ctx.stream()
        .memcpy_htod(host_packed, weight_packed_offset_binary)
        .with_context(|| format!("failed to upload Kimi {:?} packed expert weights", role))?;
    kimi_marlin_int4_reorder_weight(
        &ctx.as_device_context(),
        weight_packed_offset_binary,
        weight_packed_marlin_uint4b8,
        &manifest,
    )?;

    gather_host_bf16_contiguous(
        projections.iter().map(|projection| projection.weight_scale),
        host_scale,
        plan.scale_bytes,
        "weight_scale",
    )?;
    ctx.stream()
        .memcpy_htod(host_scale, weight_scale_checkpoint)
        .with_context(|| format!("failed to upload Kimi {:?} expert weight scales", role))?;
    kimi_marlin_int4_reorder_scale(
        &ctx.as_device_context(),
        weight_scale_checkpoint,
        weight_scale_marlin_permuted,
        &manifest,
    )?;

    Ok((plan, manifest))
}

#[allow(clippy::too_many_arguments)]
fn fuse_expert_major_w13_marlin_buffers(
    ctx: &KimiRankGpuContext,
    gate_plan: &KimiExpertMajorProjectionPlan,
    gate_manifest: KimiInt4WeightManifest,
    gate_packed: &CudaSlice<u8>,
    gate_scale: &CudaSlice<bf16>,
    up_plan: &KimiExpertMajorProjectionPlan,
    up_manifest: KimiInt4WeightManifest,
    up_packed: &CudaSlice<u8>,
    up_scale: &CudaSlice<bf16>,
) -> Result<KimiExpertMajorW13MarlinBuffers> {
    ensure!(
        gate_plan.local_experts == up_plan.local_experts
            && gate_plan.in_dim == up_plan.in_dim
            && gate_plan.out_dim == up_plan.out_dim
            && gate_plan.out_dim == KIMI_K2_EXPERT_INTERMEDIATE
            && gate_plan.in_dim == KIMI_K2_HIDDEN,
        "Kimi Marlin W13 fuse shape mismatch: gate {:?}, up {:?}",
        gate_plan,
        up_plan
    );
    let mut weight_packed_marlin_uint4b8 = ctx
        .stream()
        .alloc_zeros::<u8>(gate_packed.len() + up_packed.len())?;
    let mut weight_scale_marlin_permuted = ctx
        .stream()
        .alloc_zeros::<bf16>(gate_scale.len() + up_scale.len())?;

    let gate_view = KimiMarlinInt4Weight {
        manifest: gate_manifest,
        weight_packed_uint4b8: gate_packed,
        weight_scale_permuted: gate_scale,
    };
    let up_view = KimiMarlinInt4Weight {
        manifest: up_manifest,
        weight_packed_uint4b8: up_packed,
        weight_scale_permuted: up_scale,
    };
    kimi_marlin_int4_fuse_w13(
        &ctx.as_device_context(),
        &gate_view,
        &up_view,
        &mut weight_packed_marlin_uint4b8,
        &mut weight_scale_marlin_permuted,
    )?;

    let fused = KimiExpertMajorW13MarlinBuffers {
        local_experts: gate_plan.local_experts,
        in_dim: gate_plan.in_dim,
        intermediate_dim: gate_plan.out_dim,
        group_size: KIMI_K2_INT4_GROUP_SIZE,
        weight_packed_marlin_uint4b8,
        weight_scale_marlin_permuted,
    };
    fused.as_marlin_weight().validate()?;
    Ok(fused)
}

fn gather_host_bytes_contiguous<'a>(
    tensors: impl IntoIterator<Item = &'a KimiHostRawTensor>,
    dst: &mut [u8],
    expected_bytes: usize,
    component: &str,
) -> Result<()> {
    ensure!(
        dst.len() == expected_bytes,
        "Kimi expert-major {component} host staging length {} does not match expected {}",
        dst.len(),
        expected_bytes
    );
    let mut offset = 0usize;
    for tensor in tensors {
        let end = offset + tensor.bytes;
        ensure!(
            end <= expected_bytes,
            "Kimi expert-major {component} copy would exceed destination: end {end}, expected {expected_bytes}"
        );
        dst[offset..end].copy_from_slice(&tensor.data);
        offset = end;
    }
    ensure!(
        offset == expected_bytes,
        "Kimi expert-major {component} copied {offset} bytes, expected {expected_bytes}"
    );
    Ok(())
}

fn gather_host_bf16_contiguous<'a>(
    tensors: impl IntoIterator<Item = &'a KimiHostRawTensor>,
    dst: &mut [bf16],
    expected_bytes: usize,
    component: &str,
) -> Result<()> {
    let elem_bytes = std::mem::size_of::<bf16>();
    ensure!(
        std::mem::size_of_val(dst) == expected_bytes,
        "Kimi expert-major {component} host bf16 staging bytes {} does not match expected {}",
        std::mem::size_of_val(dst),
        expected_bytes
    );
    let mut elem_offset = 0usize;
    for tensor in tensors {
        ensure!(
            tensor.bytes.is_multiple_of(elem_bytes),
            "Kimi expert-major {component} tensor {} bytes {} not divisible by {elem_bytes}",
            tensor.name,
            tensor.bytes
        );
        let elems = tensor.bytes / elem_bytes;
        let end = elem_offset + elems;
        ensure!(
            end <= dst.len(),
            "Kimi expert-major {component} copy would exceed destination: end {end}, expected {}",
            dst.len()
        );
        // SAFETY: `bf16` is a 2-byte little-endian POD type (`#[repr(transparent)]`
        // over `u16`), `tensor.data.len() == elems * 2`, and the source and
        // destination buffers do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                tensor.data.as_ptr(),
                dst[elem_offset..end].as_mut_ptr().cast::<u8>(),
                tensor.bytes,
            );
        }
        elem_offset = end;
    }
    ensure!(
        elem_offset == dst.len(),
        "Kimi expert-major {component} copied {elem_offset} elements, expected {}",
        dst.len()
    );
    Ok(())
}

/// Reinterpret an already-resident raw GPU tensor as a typed `CudaSlice<T>`
/// without allocating a second buffer or issuing a D2D copy.
fn into_typed_slice<T: DeviceRepr>(
    ctx: &KimiRankGpuContext,
    tensor: KimiGpuRawTensor,
) -> Result<CudaSlice<T>> {
    let element_bytes = std::mem::size_of::<T>();
    ensure!(
        tensor.bytes.is_multiple_of(element_bytes),
        "Kimi tensor {} byte size {} is not divisible by typed element size {}",
        tensor.name,
        tensor.bytes,
        element_bytes
    );
    ensure!(
        tensor.data.len() == tensor.bytes,
        "Kimi tensor {} device slice length {} does not match metadata bytes {}",
        tensor.name,
        tensor.data.len(),
        tensor.bytes
    );
    let align = std::mem::align_of::<T>();
    {
        let (ptr, _guard) = tensor.data.device_ptr(ctx.stream());
        ensure!(
            (ptr as usize).is_multiple_of(align),
            "Kimi tensor {} device pointer {ptr:#x} is not aligned to {align} bytes",
            tensor.name
        );
    }
    let elem_len = tensor.bytes / element_bytes;
    let ptr = tensor.data.leak();
    // SAFETY: `ptr` comes directly from `tensor.data.leak()` on `ctx.stream()`'s
    // allocation, was verified to be aligned for `T` and exactly
    // `elem_len * size_of::<T>()` initialized bytes whose checkpoint dtype was
    // validated by the caller, and ownership transfers 1-to-1 to the returned
    // `CudaSlice<T>` bound to the same `ctx.stream()`.
    Ok(unsafe { ctx.stream().upgrade_device_ptr::<T>(ptr, elem_len) })
}

fn validate_host_raw_tensor(
    tensor: &KimiHostRawTensor,
    dtype: Dtype,
    shape: &[usize],
    role: &str,
) -> Result<()> {
    ensure!(
        tensor.dtype == dtype,
        "Kimi {role} tensor {} dtype {:?} does not match expected {:?}",
        tensor.name,
        tensor.dtype,
        dtype
    );
    ensure!(
        tensor.shape == shape,
        "Kimi {role} tensor {} shape {:?} does not match expected {:?}",
        tensor.name,
        tensor.shape,
        shape
    );
    let expected_bytes = shape.iter().product::<usize>() * dtype_element_bytes(dtype)?;
    ensure!(
        tensor.bytes == expected_bytes,
        "Kimi {role} tensor {} bytes {} does not match expected {}",
        tensor.name,
        tensor.bytes,
        expected_bytes
    );
    ensure!(
        tensor.data.len() == expected_bytes,
        "Kimi {role} tensor {} host payload {} does not match expected {}",
        tensor.name,
        tensor.data.len(),
        expected_bytes
    );
    Ok(())
}

fn validate_local_expert_name_order(
    rank: usize,
    layer_idx: usize,
    local_expert_range: Range<usize>,
    routed_experts: &[KimiRoutedExpertWeightNames],
) -> Result<()> {
    ensure!(
        routed_experts.len() == local_expert_range.len(),
        "Kimi rank {} layer {} expected {} local routed expert names, got {}",
        rank,
        layer_idx,
        local_expert_range.len(),
        routed_experts.len()
    );
    for (offset, expert) in routed_experts.iter().enumerate() {
        let expected = local_expert_range.start + offset;
        ensure!(
            expert.global_expert == expected,
            "Kimi rank {} layer {} local expert name offset {} expected global expert {}, got {}",
            rank,
            layer_idx,
            offset,
            expected,
            expert.global_expert
        );
    }
    Ok(())
}

fn push_int4_projection_raw_tensor_names(
    projection: &KimiInt4ProjectionWeightNames,
    out: &mut Vec<String>,
) {
    out.push(projection.weight_packed.clone());
    out.push(projection.weight_scale.clone());
}

fn validate_raw_tensor(
    tensor: &KimiGpuRawTensor,
    dtype: Dtype,
    shape: &[usize],
    role: &str,
) -> Result<()> {
    ensure!(
        tensor.dtype == dtype,
        "Kimi {role} tensor {} dtype {:?} does not match expected {:?}",
        tensor.name,
        tensor.dtype,
        dtype
    );
    ensure!(
        tensor.shape == shape,
        "Kimi {role} tensor {} shape {:?} does not match expected {:?}",
        tensor.name,
        tensor.shape,
        shape
    );
    let expected_bytes = shape.iter().product::<usize>() * dtype_element_bytes(dtype)?;
    ensure!(
        tensor.bytes == expected_bytes,
        "Kimi {role} tensor {} bytes {} does not match expected {}",
        tensor.name,
        tensor.bytes,
        expected_bytes
    );
    Ok(())
}
