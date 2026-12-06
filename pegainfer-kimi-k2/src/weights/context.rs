use super::*;

#[derive(Clone)]
pub(crate) struct KimiRankGpuContext {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    device_ordinal: usize,
}

// SAFETY: each Kimi rank owns one CUDA context/stream pair and the runner
// drives that pair from the rank worker thread.
unsafe impl Send for KimiRankGpuContext {}
unsafe impl Sync for KimiRankGpuContext {}

impl KimiRankGpuContext {
    pub(crate) fn new(device_ordinal: usize) -> Result<Self> {
        Self::set_current_device(device_ordinal)?;
        let ctx = CudaContext::new(device_ordinal).with_context(|| {
            format!("failed to create CUDA context for device {device_ordinal}")
        })?;
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx
            .new_stream()
            .with_context(|| format!("failed to create CUDA stream for device {device_ordinal}"))?;
        unsafe {
            ffi::cublas_init();
        }
        Ok(Self {
            ctx,
            stream,
            device_ordinal,
        })
    }

    pub(crate) fn set_current(&self) -> Result<()> {
        Self::set_current_device(self.device_ordinal)?;
        self.ctx.bind_to_thread().with_context(|| {
            format!(
                "failed to bind Kimi CUDA context for device {} to current thread",
                self.device_ordinal
            )
        })
    }

    pub(crate) fn as_device_context(&self) -> DeviceContext {
        DeviceContext {
            ctx: Arc::clone(&self.ctx),
            stream: Arc::clone(&self.stream),
            device_ordinal: self.device_ordinal,
        }
    }

    pub(crate) fn auxiliary_device_context(&self, role: &str) -> Result<DeviceContext> {
        let stream = self.ctx.new_stream().with_context(|| {
            format!(
                "failed to create Kimi {role} stream for device {}",
                self.device_ordinal
            )
        })?;
        Ok(DeviceContext {
            ctx: Arc::clone(&self.ctx),
            stream,
            device_ordinal: self.device_ordinal,
        })
    }

    pub(in crate::weights) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    fn set_current_device(device_ordinal: usize) -> Result<()> {
        let err = unsafe { ffi::cuda_set_device(device_ordinal as i32) };
        ensure!(
            err == 0,
            "failed to set Kimi CUDA device {device_ordinal}: cudaError={err}"
        );
        Ok(())
    }

    pub(crate) fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .with_context(|| format!("failed to synchronize Kimi device {}", self.device_ordinal))
    }

    /// Synchronize the rank stream and trim unused OS segments from the device's
    /// default CUDA memory pool back to the driver so `ncclMemAlloc` and
    /// `cuMemGetInfo` see freed staging memory immediately.
    pub(crate) fn trim_mem_pool(&self) -> Result<(usize, usize)> {
        self.set_current()?;
        self.sync()?;
        let dev = self.ctx.cu_device();
        let mut reserved: u64 = 0;
        let mut used: u64 = 0;
        unsafe {
            let pool = cudarc::driver::result::device::get_default_mem_pool(dev)
                .map_err(|err| anyhow::anyhow!("cuDeviceGetDefaultMemPool failed: {err:?}"))?;
            cudarc::driver::result::mem_pool::trim_to(pool, 0)
                .map_err(|err| anyhow::anyhow!("cuMemPoolTrimTo failed: {err:?}"))?;
            cudarc::driver::result::mem_pool::get_attribute(
                pool,
                cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                std::ptr::from_mut(&mut reserved).cast(),
            )
            .map_err(|err| anyhow::anyhow!("cuMemPoolGetAttribute(RESERVED) failed: {err:?}"))?;
            cudarc::driver::result::mem_pool::get_attribute(
                pool,
                cudarc::driver::sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                std::ptr::from_mut(&mut used).cast(),
            )
            .map_err(|err| anyhow::anyhow!("cuMemPoolGetAttribute(USED) failed: {err:?}"))?;
        }
        Ok((reserved as usize, used as usize))
    }

    /// Synchronize the rank stream, trim unused OS segments from the device's
    /// default CUDA memory pool back to the driver, and read both pool stats
    /// and device free VRAM in a single pass.
    pub(crate) fn trim_and_query_vram(&self) -> Result<(usize, usize, usize)> {
        let (reserved, used) = self.trim_mem_pool()?;
        let (free, _total) = cudarc::driver::result::mem_get_info()
            .map_err(|err| anyhow::anyhow!("cuMemGetInfo failed: {err:?}"))?;
        Ok((free, reserved, used))
    }

    /// This rank's device free VRAM. Re-binds, synchronizes, and trims the
    /// default CUDA memory pool first so stream-ordered `cuMemFreeAsync`
    /// releases are visible to `cuMemGetInfo`.
    pub(crate) fn free_vram_bytes(&self) -> Result<usize> {
        Ok(self.trim_and_query_vram()?.0)
    }
}
