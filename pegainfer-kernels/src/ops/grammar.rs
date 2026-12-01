//! Reusable packed CPU-to-GPU grammar-mask upload, with no logits readback.
use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;
use cudarc::driver::CudaSlice;
use cudarc::driver::DevicePtr;
use cudarc::driver::DevicePtrMut;

use crate::tensor::DeviceContext;
use crate::tensor::HiddenStates;

static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub struct GrammarMaskScratch {
    masks: CudaSlice<u32>,
    vocab: usize,
    max_rows: usize,
}

impl GrammarMaskScratch {
    pub fn new(ctx: &DeviceContext, vocab: usize, max_rows: usize) -> Result<Self> {
        ensure!(
            vocab > 0 && max_rows > 0 && max_rows <= 65535,
            "invalid grammar scratch shape"
        );
        let size = vocab
            .div_ceil(32)
            .checked_mul(max_rows)
            .context("grammar scratch size overflow")?;
        Ok(Self {
            masks: ctx.stream.alloc_zeros(size)?,
            vocab,
            max_rows,
        })
    }

    /// Queue one packed-mask upload and one kernel on the primary stream.
    /// Mutates logits before *all* selection/filter/logprob paths. The caller
    /// must supply a nonempty mask for every live row and retire finished rows.
    pub fn apply(
        &mut self,
        ctx: &DeviceContext,
        logits: &mut HiddenStates,
        rows: usize,
        masks: &[u32],
    ) -> Result<()> {
        ensure!(
            !crate::tensor::has_stream_override(),
            "grammar mask upload requires the primary stream"
        );
        ensure!(
            rows <= self.max_rows && rows <= logits.seq_len && logits.hidden_dim >= self.vocab,
            "grammar mask/logits shape mismatch"
        );
        let stride = self.vocab.div_ceil(32);
        ensure!(
            masks.len()
                == rows
                    .checked_mul(stride)
                    .context("grammar mask size overflow")?,
            "wrong packed grammar mask length"
        );
        for row in masks.chunks(stride) {
            let tail = if self.vocab.is_multiple_of(32) {
                u32::MAX
            } else {
                (1u32 << (self.vocab % 32)) - 1
            };
            ensure!(
                row.iter()
                    .enumerate()
                    .any(|(i, &w)| w & if i + 1 == stride { tail } else { u32::MAX } != 0),
                "empty grammar mask row"
            );
        }
        if rows == 0 {
            return Ok(());
        }
        let width = i32::try_from(logits.hidden_dim)?;
        let vocab = i32::try_from(self.vocab)?;
        // Diagnostic timing synchronizes CUDA events; leave disabled for serving benchmarks.
        let profile = *PROFILE
            .get_or_init(|| std::env::var("PEGAINFER_GRAMMAR_PROFILE").is_ok_and(|v| v == "1"));
        let events = if profile {
            let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
            Some((
                ctx.ctx.new_event(flags)?,
                ctx.ctx.new_event(flags)?,
                ctx.ctx.new_event(flags)?,
            ))
        } else {
            None
        };
        if let Some((start, _, _)) = &events {
            start.record(&ctx.stream)?;
        }
        let mut active = self.masks.slice_mut(..masks.len());
        ctx.stream.memcpy_htod(masks, &mut active)?;
        if let Some((_, upload, _)) = &events {
            upload.record(&ctx.stream)?;
        }
        let (mask_ptr, _mask_guard) = self.masks.device_ptr(&ctx.stream);
        let (logit_ptr, _logit_guard) = logits.data.device_ptr_mut(&ctx.stream);
        let result = unsafe {
            crate::ffi::grammar_mask_bf16_cuda(
                logit_ptr as *mut crate::ffi::Half,
                mask_ptr as *const u32,
                rows as i32,
                width,
                vocab,
                crate::tensor::active_cu_stream(ctx),
            )
        };
        ensure!(result == 0, "grammar mask CUDA launch failed: {result}");
        if let Some((start, upload, end)) = &events {
            end.record(&ctx.stream)?;
            log::info!(
                "grammar_gpu rows={rows} bytes={} h2d_ms={:.6} mask_ms={:.6}",
                masks.len() * 4,
                start.elapsed_ms(upload)?,
                upload.elapsed_ms(end)?
            );
        }
        Ok(())
    }
}
