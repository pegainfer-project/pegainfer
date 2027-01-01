//! Single-stream AscendCL device resources with explicit ownership.
//!
//! Every submission rebinds the ACL context on the calling thread and is
//! serialized by a mutex. Host copies complete before returning. Buffers retain
//! the device and synchronize before free.
//!
//! Executor ownership has two halves. CANN owns the *non-repeatable* executor
//! returned by an ACLNN `*GetWorkspaceSize` call and releases it after the op
//! runs, so the backend never destroys those (doing so double-frees on CANN
//! 9.2.1, measured in `aclnn-smoke/smoke_exec_lifecycle.cpp`). *Repeatable*
//! executors are not reclaimed by CANN: they are cached here and destroyed
//! together with their descriptors when the device is dropped.
use std::collections::HashMap;
use std::ffi::CStr;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::Once;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::Ordering;

use anyhow::Result;
use anyhow::ensure;

use crate::sys;

static ACL_INIT: Once = Once::new();
static ACL_INIT_STATUS: AtomicI32 = AtomicI32::new(i32::MIN);

fn init_acl() -> Result<()> {
    ACL_INIT.call_once(|| {
        let status = { sys::aclInit(std::ptr::null()) };
        ACL_INIT_STATUS.store(status, Ordering::SeqCst);
    });
    check(ACL_INIT_STATUS.load(Ordering::SeqCst))
}

pub(crate) fn last_error() -> String {
    unsafe {
        let raw = sys::aclGetRecentErrMsg();
        if raw.is_null() {
            "(no ACL error message)".to_string()
        } else {
            CStr::from_ptr(raw).to_string_lossy().into_owned()
        }
    }
}

pub(crate) fn check(status: i32) -> Result<()> {
    if status != sys::ACL_SUCCESS {
        anyhow::bail!("Ascend operation failed ({status}): {}", last_error());
    }
    Ok(())
}

struct Inner {
    device_id: i32,
    context: *mut c_void,
    stream: *mut c_void,
    lock: Mutex<()>,
    /// Repeatable executors, one per (op, shape, address). CANN does not
    /// reclaim these, so `Drop` destroys them.
    gemm_cache: Mutex<HashMap<u64, (usize, u64)>>,
    /// Tensor descriptors (and their shape/stride arrays) referenced by the
    /// cached repeatable executors. Dropped after the executors in `Drop`.
    keepalive: Mutex<Vec<OwnedTensor>>,
    /// Device scratch, keyed by byte size. Cached executors capture tensor
    /// addresses, so their inputs must stay at a stable address. Freed in
    /// `Drop`.
    scratch: Mutex<HashMap<usize, usize>>,
    /// Reused ACLNN workspaces, keyed by byte size. Freed in `Drop`.
    workspaces: Mutex<HashMap<usize, usize>>,
    /// Descriptors for ops submitted asynchronously and not synchronized
    /// yet. They stay alive until the forward boundary flushes them.
    deferred: Mutex<Vec<OwnedTensor>>,
    /// `Descs` bundles (e.g. per-prefill-chunk attention descriptors) that must
    /// outlive the stream but are not worth caching; freed at the same forward
    /// boundary as `deferred`.
    deferred_descs: Mutex<Vec<Arc<Descs>>>,
    /// One-shot `aclIntArray` handles (per-run attention sequence lengths) handed
    /// to the device on an error path; freed after the next successful stream
    /// synchronisation (`flush_deferred`) or on drop, never leaked.
    deferred_int_arrays: Mutex<Vec<usize>>,
    /// Attention descriptors. Destroying them between IFA calls aborts on
    /// CANN 9.2.1, so they are cached and reused by address. Freed in `Drop`.
    descs: Mutex<HashMap<u64, Arc<Descs>>>,
    /// IFA takes a host `aclIntArray`; one is cached per sequence length and
    /// freed in `Drop`.
    int_arrays: Mutex<HashMap<i64, usize>>,
    /// Multi-value `aclIntArray`s cached by their full contents (constant
    /// attributes like headNums and per-row-count shapes). Freed in `Drop`.
    int_arrays_vec: Mutex<HashMap<Vec<i64>, usize>>,
}
// All access is serialized by `lock`; the raw handles are only touched under it.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // A normal shutdown drops the engine (and with it every buffer) on the
        // driver thread, so release everything this device retained instead of
        // leaving it to the OS. Order matters: repeatable executors reference
        // their tensor descriptors, and both reference device scratch.
        //
        // `aclrtResetDevice` / `aclFinalize` stay out of this path on purpose:
        // unit tests create several short-lived devices in one process, and
        // CANN 9.2.1 can hang in finalize at exit. Nothing this device owns is
        // left behind.
        let _ = sys::aclrtSetCurrentContext(self.context);
        let _ = sys::aclrtSynchronizeStream(self.stream);

        if let Ok(cache) = self.gemm_cache.get_mut() {
            for (executor, _) in cache.values() {
                if *executor != 0 {
                    let _ = sys::aclDestroyAclOpExecutor(*executor as *mut sys::aclOpExecutor);
                }
            }
            cache.clear();
        }
        if let Ok(keep) = self.keepalive.get_mut() {
            // Dropping each `OwnedTensor` destroys the descriptor and frees the
            // shape/stride arrays it owns.
            keep.clear();
        }
        if let Ok(descs) = self.descs.get_mut() {
            // Dropping each `Descs` releases its lists, then the member
            // arrays, then the standalone descriptors.
            descs.clear();
        }
        if let Ok(arrays) = self.int_arrays.get_mut() {
            for &array in arrays.values() {
                let _ = sys::aclDestroyIntArray(array as *const sys::aclIntArray);
            }
            arrays.clear();
        }
        if let Ok(arrays) = self.int_arrays_vec.get_mut() {
            for &array in arrays.values() {
                let _ = sys::aclDestroyIntArray(array as *const sys::aclIntArray);
            }
            arrays.clear();
        }
        if let Ok(scratch) = self.scratch.get_mut() {
            for &ptr in scratch.values() {
                let _ = sys::aclrtFree(ptr as *mut c_void);
            }
            scratch.clear();
        }
        if let Ok(workspaces) = self.workspaces.get_mut() {
            for &ptr in workspaces.values() {
                let _ = sys::aclrtFree(ptr as *mut c_void);
            }
            workspaces.clear();
        }
        if let Ok(deferred) = self.deferred.get_mut() {
            // Dropping each `OwnedTensor` destroys the descriptor and frees
            // the shape/stride arrays it owns.
            deferred.clear();
        }
        if let Ok(arrays) = self.deferred_int_arrays.get_mut() {
            // Owned int arrays are safe to destroy now: the stream was
            // synchronised at the top of this `Drop`.
            for &ptr in arrays.iter() {
                let _ = sys::aclDestroyIntArray(ptr as *const sys::aclIntArray);
            }
            arrays.clear();
        }

        let _ = sys::aclrtDestroyStream(self.stream);
        let _ = sys::aclrtDestroyContext(self.context);
    }
}

/// Row-major strides for `shape` (element counts, innermost last).
pub(crate) fn strides(shape: &[i64]) -> Vec<i64> {
    let mut out = vec![1; shape.len()];
    let mut acc = 1i64;
    for i in (0..shape.len()).rev() {
        out[i] = acc;
        acc *= shape[i];
    }
    out
}

/// An ACL tensor descriptor together with the shape/stride arrays ACLNN keeps
/// pointers into. The owner is created as soon as the descriptor is allocated,
/// so a failing caller releases both the handle and the arrays on the spot.
pub(crate) struct OwnedTensor {
    tensor: *mut sys::aclTensor,
    // ACLNN references these arrays for the descriptor's lifetime; they are
    // never read here but must outlive `tensor`. For ND tensors the view dims
    // double as the storage dims; FRACTAL_NZ weights carry a separate storage
    // shape and no strides.
    _dims: Box<[i64]>,
    _strides: Box<[i64]>,
    _storage: Box<[i64]>,
    // A tensor that is a member of a tensor list is released by the list, so
    // only the arrays are owned here.
    destroy_tensor: bool,
}

impl OwnedTensor {
    pub(crate) fn new(shape: &[i64], dtype: u32, ptr: *mut c_void) -> Result<Self> {
        let stride = strides(shape);
        Self::build(shape, &stride, dtype, ptr, true)
    }

    /// Like [`OwnedTensor::new`], but with an explicit stride (element
    /// counts). PFA passes row-major query/output buffers as BNSD through
    /// non-standard strides.
    pub(crate) fn strided(
        shape: &[i64],
        stride: &[i64],
        dtype: u32,
        ptr: *mut c_void,
    ) -> Result<Self> {
        Self::build(shape, stride, dtype, ptr, true)
    }

    /// Transfer ownership of the tensor handle to the list that now contains
    /// it. The shape/stride arrays remain owned here and must outlive the list.
    pub(crate) fn yield_to_list(&mut self) {
        self.destroy_tensor = false;
    }

    fn build(
        shape: &[i64],
        stride: &[i64],
        dtype: u32,
        ptr: *mut c_void,
        destroy_tensor: bool,
    ) -> Result<Self> {
        ensure!(shape.len() == stride.len(), "stride rank mismatch");
        let dims = shape.to_vec().into_boxed_slice();
        let st = stride.to_vec().into_boxed_slice();
        let tensor = sys::aclCreateTensor(
            dims.as_ptr(),
            shape.len(),
            dtype,
            st.as_ptr(),
            0,
            sys::ACL_FORMAT_ND,
            dims.as_ptr(),
            shape.len(),
            ptr,
        );
        ensure!(!tensor.is_null(), "aclCreateTensor returned null");
        Ok(Self {
            tensor,
            _dims: dims,
            _strides: st,
            _storage: Box::default(),
            destroy_tensor,
        })
    }

    /// A FRACTAL_NZ weight descriptor: the logical view is `[k, n]` while the
    /// backing storage holds the packed `[1, ceil(n/16), ceil(k/16)*16, 16]`
    /// blocks, and no stride is given.
    pub(crate) fn fractal_nz(
        view: &[i64],
        storage: &[i64],
        dtype: u32,
        ptr: *mut c_void,
    ) -> Result<Self> {
        let view_dims = view.to_vec().into_boxed_slice();
        let storage_dims = storage.to_vec().into_boxed_slice();
        let tensor = sys::aclCreateTensor(
            view_dims.as_ptr(),
            view.len(),
            dtype,
            std::ptr::null(),
            0,
            sys::ACL_FORMAT_FRACTAL_NZ,
            storage_dims.as_ptr(),
            storage.len(),
            ptr,
        );
        ensure!(!tensor.is_null(), "aclCreateTensor returned null");
        Ok(Self {
            tensor,
            _dims: view_dims,
            _strides: Box::default(),
            _storage: storage_dims,
            destroy_tensor: true,
        })
    }

    pub(crate) fn as_ptr(&self) -> *mut sys::aclTensor {
        self.tensor
    }
}

impl Drop for OwnedTensor {
    fn drop(&mut self) {
        if self.destroy_tensor && !self.tensor.is_null() {
            let _ = sys::aclDestroyTensor(self.tensor);
        }
    }
}

// Access is serialized by the owning `Device`; the raw handle is only touched
// under that lock.
unsafe impl Send for OwnedTensor {}
unsafe impl Sync for OwnedTensor {}

/// An ACL tensor list, released on drop.
pub(crate) struct OwnedTensorList(*mut sys::aclTensorList);

impl OwnedTensorList {
    /// Create a list and transfer ownership of each member's tensor handle to
    /// it. If list creation fails, the members still own their handles and
    /// release them on drop.
    pub(crate) fn adopt(members: &mut [OwnedTensor]) -> Result<Self> {
        let ptrs: Vec<*const sys::aclTensor> = members
            .iter()
            .map(|member| member.as_ptr().cast_const())
            .collect();
        let list = sys::aclCreateTensorList(ptrs.as_ptr(), ptrs.len());
        ensure!(!list.is_null(), "aclCreateTensorList returned null");
        for member in members {
            member.yield_to_list();
        }
        Ok(Self(list))
    }

    pub(crate) fn as_ptr(&self) -> *mut sys::aclTensorList {
        self.0
    }
}

impl Drop for OwnedTensorList {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = sys::aclDestroyTensorList(self.0);
        }
    }
}

unsafe impl Send for OwnedTensorList {}
unsafe impl Sync for OwnedTensorList {}

/// Cached attention descriptors. A tensor list and the tensors it contains
/// share a free path on CANN 9.2.1, so the lists own their member handles and
/// `members` only keeps those members' shape/stride arrays alive. Fields drop
/// in declaration order, so the lists release their members before the arrays
/// backing them are freed.
pub(crate) struct Descs {
    pub(crate) lists: Vec<OwnedTensorList>,
    // Never read: these keep the member tensors' shape/stride arrays alive
    // until the lists above release the handles. Kept for drop ordering.
    #[allow(dead_code)]
    pub(crate) members: Vec<OwnedTensor>,
    pub(crate) tensors: Vec<OwnedTensor>,
}

unsafe impl Send for Descs {}
unsafe impl Sync for Descs {}

#[derive(Clone)]
pub struct Device {
    inner: Arc<Inner>,
}

#[derive(Debug)]
pub struct DeviceInfo {
    pub soc: String,
    pub device_id: i32,
}

/// Owns an ACL context until it is handed to an `Inner`. If any step between
/// creating the context and constructing `Inner` fails, `Drop` still releases
/// it.
struct ContextGuard(*mut c_void);
impl ContextGuard {
    fn into_raw(self) -> *mut c_void {
        let raw = self.0;
        std::mem::forget(self);
        raw
    }
}
impl Drop for ContextGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = sys::aclrtDestroyContext(self.0);
        }
    }
}

/// Owns an ACL stream until it is handed to an `Inner`.
struct StreamGuard(*mut c_void);
impl StreamGuard {
    fn into_raw(self) -> *mut c_void {
        let raw = self.0;
        std::mem::forget(self);
        raw
    }
}
impl Drop for StreamGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = sys::aclrtDestroyStream(self.0);
        }
    }
}

impl Device {
    pub fn new(ordinal: usize) -> Result<Self> {
        init_acl()?;
        let device_id = i32::try_from(ordinal)?;
        check(sys::aclrtSetDevice(device_id))?;
        let mut context = std::ptr::null_mut();
        check(sys::aclrtCreateContext(&raw mut context, device_id))?;
        // Take ownership immediately so a later failure releases the context.
        let context = ContextGuard(context);
        check(sys::aclrtSetCurrentContext(context.0))?;
        let mut stream = std::ptr::null_mut();
        check(sys::aclrtCreateStream(&raw mut stream))?;
        let stream = StreamGuard(stream);
        Ok(Self {
            inner: Arc::new(Inner {
                device_id,
                context: context.into_raw(),
                stream: stream.into_raw(),
                lock: Mutex::new(()),
                gemm_cache: Mutex::new(HashMap::new()),
                keepalive: Mutex::new(Vec::new()),
                scratch: Mutex::new(HashMap::new()),
                workspaces: Mutex::new(HashMap::new()),
                deferred: Mutex::new(Vec::new()),
                deferred_descs: Mutex::new(Vec::new()),
                deferred_int_arrays: Mutex::new(Vec::new()),
                descs: Mutex::new(HashMap::new()),
                int_arrays: Mutex::new(HashMap::new()),
                int_arrays_vec: Mutex::new(HashMap::new()),
            }),
        })
    }

    /// Run `call` with this device's stream bound on the calling thread.
    /// The stream is synchronized by the caller when it needs the result.
    pub(crate) fn run(&self, call: impl FnOnce(*mut c_void) -> Result<()>) -> Result<()> {
        let _guard = self
            .inner
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend device lock poisoned"))?;
        check(sys::aclrtSetCurrentContext(self.inner.context))?;
        call(self.inner.stream)
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        let stream = self.inner.stream;
        self.run(|_| check(sys::aclrtSynchronizeStream(stream)))
    }

    pub fn info(&self) -> Result<DeviceInfo> {
        unsafe {
            let raw = sys::aclrtGetSocName();
            let soc = if raw.is_null() {
                "unknown".to_string()
            } else {
                CStr::from_ptr(raw).to_string_lossy().into_owned()
            };
            Ok(DeviceInfo {
                soc,
                device_id: self.inner.device_id,
            })
        }
    }

    pub fn alloc<T: DeviceRepr>(&self, len: usize) -> Result<Buffer<T>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("allocation size overflow"))?;
        ensure!(bytes > 0, "zero-length device allocation");
        let mut raw = std::ptr::null_mut();
        self.run(|_| {
            check(sys::aclrtMalloc(
                &raw mut raw,
                bytes,
                sys::ACL_MEM_MALLOC_HUGE_FIRST,
            ))
        })?;
        Ok(Buffer {
            raw: raw.cast(),
            len,
            device: self.clone(),
            marker: PhantomData,
        })
    }

    pub fn from_slice<T: DeviceRepr>(&self, data: &[T]) -> Result<Buffer<T>> {
        let mut buffer = self.alloc(data.len())?;
        buffer.write(data)?;
        Ok(buffer)
    }

    /// Upload a flat byte slice interpreted as `T` elements.
    pub fn from_bytes<T: DeviceRepr>(&self, bytes: &[u8]) -> Result<Buffer<T>> {
        ensure!(
            bytes.len().is_multiple_of(std::mem::size_of::<T>()),
            "mis-sized device data"
        );
        let buffer = self.alloc::<T>(bytes.len() / std::mem::size_of::<T>())?;
        {
            let raw = buffer.raw;
            self.run(|_| {
                check({
                    sys::aclrtMemcpy(
                        raw.cast(),
                        bytes.len(),
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        sys::ACL_MEMCPY_HOST_TO_DEVICE,
                    )
                })
            })?;
        }
        Ok(buffer)
    }

    pub fn owns<T: DeviceRepr>(&self, buffer: &Buffer<T>) -> bool {
        Arc::ptr_eq(&self.inner, &buffer.device.inner)
    }

    pub(crate) fn cached_gemm(
        &self,
        key: u64,
        create: impl FnOnce() -> Result<(usize, u64)>,
    ) -> Result<(usize, u64)> {
        let mut cache = self
            .inner
            .gemm_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend executor cache poisoned"))?;
        if let Some(&entry) = cache.get(&key) {
            return Ok(entry);
        }
        let entry = create()?;
        cache.insert(key, entry);
        Ok(entry)
    }

    /// Stable device scratch for cached executors, released in `Drop`.
    /// The caller must already hold the device lock (`Device::run`).
    pub(crate) fn scratch_locked(&self, bytes: usize) -> Result<*mut std::ffi::c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let mut map = self
            .inner
            .scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend scratch cache poisoned"))?;
        if let Some(&ptr) = map.get(&bytes) {
            return Ok(ptr as *mut std::ffi::c_void);
        }
        let mut raw = std::ptr::null_mut();
        check(sys::aclrtMalloc(
            &raw mut raw,
            bytes,
            sys::ACL_MEM_MALLOC_HUGE_FIRST,
        ))?;
        map.insert(bytes, raw as usize);
        Ok(raw)
    }

    /// Reuse a device workspace for an ACLNN op, keyed by byte size. Safe even
    /// though ops no longer synchronise per launch: every op is enqueued on the
    /// single device stream and the runtime executes them strictly in order, so
    /// a size-keyed workspace is only in use by one op at a time. The device
    /// lock additionally serialises host-side lookups.
    pub(crate) fn workspace_locked(&self, bytes: u64) -> Result<*mut std::ffi::c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let bytes = usize::try_from(bytes)?;
        let mut map = self
            .inner
            .workspaces
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend workspace cache poisoned"))?;
        if let Some(&ptr) = map.get(&bytes) {
            return Ok(ptr as *mut std::ffi::c_void);
        }
        let mut raw = std::ptr::null_mut();
        check(sys::aclrtMalloc(
            &raw mut raw,
            bytes,
            sys::ACL_MEM_MALLOC_HUGE_FIRST,
        ))?;
        map.insert(bytes, raw as usize);
        Ok(raw)
    }

    /// Keep descriptors alive until the next `flush_deferred` (which first
    /// synchronizes the stream). Used by ops that no longer synchronize after
    /// every launch.
    pub(crate) fn defer_tensors(&self, tensors: Vec<OwnedTensor>) {
        if tensors.is_empty() {
            return;
        }
        let mut deferred = self
            .inner
            .deferred
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        deferred.extend(tensors);
    }

    /// Register `descs` and launch `call` under a single device-lock hold, so a
    /// concurrent [`Self::flush_deferred`] cannot release the bundle between its
    /// registration and the launch whose completion that sync must observe. A
    /// plain `defer_descs` + `run` pair leaves that gap: another thread's read
    /// could clear the bundle after registration but before `run` submits, and
    /// the last `Arc` would then drop while the task is still in flight.
    pub(crate) fn run_deferring_descs(
        &self,
        descs: Arc<Descs>,
        call: impl FnOnce(*mut c_void) -> Result<()>,
    ) -> Result<()> {
        let _guard = self
            .inner
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend device lock poisoned"))?;
        self.inner
            .deferred_descs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(descs);
        check(sys::aclrtSetCurrentContext(self.inner.context))?;
        call(self.inner.stream)
    }

    /// Hand one-shot `aclIntArray` handles to the device: they are destroyed
    /// after the next successful stream synchronisation (`flush_deferred`) or on
    /// drop. An error path that cannot prove the stream drained hands them here
    /// instead of leaking them with `mem::forget`.
    pub(crate) fn defer_int_arrays(&self, arrays: Vec<usize>) {
        if arrays.is_empty() {
            return;
        }
        self.inner
            .deferred_int_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(arrays);
    }

    /// Synchronize the stream, then release everything deferred since the last
    /// call. Called at every `Buffer::read` boundary (and hence once per
    /// `Model::forward`). The synchronisation and the release are held under one
    /// device-lock hold so nothing can be registered-and-launched in between (see
    /// [`Self::run_deferring_descs`]) and then freed before its task completes.
    pub(crate) fn flush_deferred(&self) -> Result<()> {
        let _guard = self
            .inner
            .lock
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend device lock poisoned"))?;
        check(sys::aclrtSetCurrentContext(self.inner.context))?;
        check(sys::aclrtSynchronizeStream(self.inner.stream))?;
        // The stream is drained; dropping the tensors/bundles (which run during
        // `clear`) and destroying the int arrays here is safe.
        self.inner
            .deferred
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.inner
            .deferred_descs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let arrays: Vec<usize> = self
            .inner
            .deferred_int_arrays
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
            .collect();
        for ptr in arrays {
            destroy_int_array(ptr);
        }
        Ok(())
    }

    pub(crate) fn cached_descs(
        &self,
        key: u64,
        create: impl FnOnce() -> Result<Descs>,
    ) -> Result<Arc<Descs>> {
        let mut cache = self
            .inner
            .descs
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend descriptor cache poisoned"))?;
        if let Some(d) = cache.get(&key) {
            return Ok(Arc::clone(d));
        }
        // `create` owns everything it allocates until it returns; on error it
        // drops the partial set, and on success the device cache owns it.
        let d = Arc::new(create()?);
        cache.insert(key, Arc::clone(&d));
        Ok(d)
    }

    pub(crate) fn int_array(&self, value: i64) -> Result<usize> {
        let mut cache = self
            .inner
            .int_arrays
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend int-array cache poisoned"))?;
        if let Some(&ptr) = cache.get(&value) {
            return Ok(ptr);
        }
        let ptr = { sys::aclCreateIntArray(&raw const value, 1) } as usize;
        ensure!(ptr != 0, "aclCreateIntArray returned null");
        cache.insert(value, ptr);
        Ok(ptr)
    }

    /// Cache a multi-value `aclIntArray` keyed by its full contents (bounded
    /// by the distinct value vectors: constant attributes and per-row-count
    /// shapes).
    pub(crate) fn int_array_values(&self, values: &[i64]) -> Result<usize> {
        let mut cache = self
            .inner
            .int_arrays_vec
            .lock()
            .map_err(|_| anyhow::anyhow!("Ascend int-array cache poisoned"))?;
        if let Some(&ptr) = cache.get(values) {
            return Ok(ptr);
        }
        let ptr = { sys::aclCreateIntArray(values.as_ptr(), values.len()) } as usize;
        ensure!(ptr != 0, "aclCreateIntArray returned null");
        cache.insert(values.to_vec(), ptr);
        Ok(ptr)
    }

    pub(crate) fn keep_tensors(&self, tensors: Vec<OwnedTensor>) {
        if let Ok(mut keep) = self.inner.keepalive.lock() {
            keep.extend(tensors);
        }
    }
}

/// Allocate a one-shot `aclIntArray`; the caller destroys it once the stream
/// has synchronized (the values are baked into the launched task).
pub(crate) fn int_array_temp(values: &[i64]) -> Result<usize> {
    let ptr = { sys::aclCreateIntArray(values.as_ptr(), values.len()) } as usize;
    ensure!(ptr != 0, "aclCreateIntArray returned null");
    Ok(ptr)
}

pub(crate) fn destroy_int_array(ptr: usize) {
    let _ = sys::aclDestroyIntArray(ptr as *const sys::aclIntArray);
}

/// Plain numeric types for which every bit pattern is valid and zero is valid.
/// # Safety
/// Implementors must have no padding, references, or invalid bit patterns.
pub unsafe trait DeviceRepr: Copy + Default + Send + Sync + 'static {}
unsafe impl DeviceRepr for u32 {}
unsafe impl DeviceRepr for i32 {}
unsafe impl DeviceRepr for i64 {}
unsafe impl DeviceRepr for f32 {}
unsafe impl DeviceRepr for i8 {}
unsafe impl DeviceRepr for half::bf16 {}

pub struct Buffer<T: DeviceRepr> {
    raw: *mut T,
    len: usize,
    device: Device,
    marker: PhantomData<T>,
}
// Native access uses the serialized device stream. Mutable outputs require &mut.
unsafe impl<T: DeviceRepr> Send for Buffer<T> {}
unsafe impl<T: DeviceRepr> Sync for Buffer<T> {}

impl<T: DeviceRepr> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const T {
        self.raw
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.raw
    }
    pub fn write(&mut self, data: &[T]) -> Result<()> {
        ensure!(data.len() <= self.len, "host write exceeds device buffer");
        let raw = self.raw;
        let bytes = std::mem::size_of_val(data);
        self.device.run(|_| {
            check({
                sys::aclrtMemcpy(
                    raw.cast(),
                    bytes,
                    data.as_ptr().cast(),
                    bytes,
                    sys::ACL_MEMCPY_HOST_TO_DEVICE,
                )
            })
        })
    }
    pub fn read(&self, len: usize) -> Result<Vec<T>> {
        ensure!(len <= self.len, "host read exceeds device buffer");
        // Reads are the sampling / test boundary: synchronize, release deferred
        // descriptors, then copy. This is the only sync a read caller needs, so
        // it also drains the deferred list a deferring op may have filled.
        self.device.flush_deferred()?;
        let mut data = vec![T::default(); len];
        let raw = self.raw;
        let bytes = std::mem::size_of_val(data.as_slice());
        self.device.run(|_| {
            check({
                sys::aclrtMemcpy(
                    data.as_mut_ptr().cast(),
                    bytes,
                    raw.cast(),
                    bytes,
                    sys::ACL_MEMCPY_DEVICE_TO_HOST,
                )
            })
        })?;
        Ok(data)
    }
}

impl<T: DeviceRepr> Drop for Buffer<T> {
    fn drop(&mut self) {
        let raw = self.raw.cast();
        let device = &self.device.inner;
        let _lock = device
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let _ = sys::aclrtSetCurrentContext(device.context);
            let status = sys::aclrtFree(raw);
            if status != sys::ACL_SUCCESS {
                eprintln!("Ascend buffer cleanup failed: {status}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn device_repr_sizes_are_stable() {
        assert_eq!(std::mem::size_of::<half::bf16>(), 2);
        assert_eq!(std::mem::size_of::<i32>(), 4);
    }
}
