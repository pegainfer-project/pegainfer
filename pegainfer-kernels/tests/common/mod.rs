//! Shared device gate for the kernel GPU gate binaries.

use pegainfer_kernels::tensor::DeviceContext;

/// Never infer "no device" from an arbitrary error — a broken driver, a
/// failed stream or a context poisoned by an earlier `__trap()` all look
/// like one. The context attempt comes first because it also initialises
/// the driver; only its failure is diagnosed by `get_count()`, which is
/// itself ambiguous between "no driver" and "broken driver". A formal gate
/// must therefore set `PEGAINFER_REQUIRE_GPU=1` so skipping is impossible.
pub(crate) fn device_or_skip() -> Option<DeviceContext> {
    match DeviceContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            let count = cudarc::driver::result::device::get_count();
            match count {
                Err(_) | Ok(0) => {
                    assert!(
                        std::env::var("PEGAINFER_REQUIRE_GPU").as_deref() != Ok("1"),
                        "PEGAINFER_REQUIRE_GPU=1 but no usable CUDA device \
                         (context error: {e}; get_count: {count:?})"
                    );
                    eprintln!("skipping: no usable CUDA device (get_count: {count:?})");
                    None
                }
                Ok(n) => panic!(
                    "CUDA device present (get_count = {n}) but context creation \
                     failed: {e}. This is a broken environment or a poisoned \
                     context, not a missing device, and must not be skipped"
                ),
            }
        }
    }
}

/// The device's SM count, queried once by the gate that hands it to a launch.
/// Wrappers take it as an argument so no launch queries the driver.
#[allow(dead_code)]
pub(crate) fn sm_count(ctx: &DeviceContext) -> usize {
    usize::try_from(
        ctx.ctx
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .expect("SM count"),
    )
    .expect("SM count fits usize")
}

/// Deterministic junk, distinct per element, so a row read from the wrong
/// page, layer or head cannot coincide with the right one. Not every binary
/// that includes this module fills a buffer.
#[allow(dead_code)]
pub(crate) fn fill(seed: u64, n: usize) -> Vec<half::bf16> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            half::bf16::from_f32(((state >> 40) as f32 / 8_388_608.0) - 1.0)
        })
        .collect()
}

/// The largest absolute difference and where it is. A NaN compares false
/// against everything, so it would leave the largest at zero: it fails here
/// instead of passing a comparison silently.
#[allow(dead_code)]
pub(crate) fn worst_delta(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len(), "compared runs differ in length");
    let mut worst = (0.0f32, 0usize);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        assert!(d.is_finite(), "element {i}: {x} against {y}");
        if d > worst.0 {
            worst = (d, i);
        }
    }
    worst
}

/// Deterministic xorshift junk for the gates that need arbitrary inputs.
#[allow(dead_code)]
pub(crate) struct Lcg(pub(crate) u64);

#[allow(dead_code)]
impl Lcg {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// The largest absolute difference between two f64 runs, with the reference's
/// peak so a caller can state a relative bound. A non-finite element or delta
/// fails here instead of being swallowed by `f64::max`.
#[allow(dead_code)]
pub(crate) fn worst(got: &[f64], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "compared runs differ in length");
    let mut peak = 0f64;
    let mut diff = 0f64;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        assert!(d.is_finite(), "element {i}: {g} against {w}");
        peak = peak.max(w.abs());
        if d > diff {
            diff = d;
        }
    }
    (diff, peak)
}
