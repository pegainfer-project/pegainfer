//! Device gate for the Kimi-K3 router: idx must match the sequential argmax
//! reference (choice desc, expert asc, NaN as -inf) slot for slot, and
//! weights must match to f32 rounding.

#![cfg(feature = "k3")]

mod common;

use half::bf16;
use pegainfer_kernels::ops::K3_ROUTER_TOPK;
use pegainfer_kernels::ops::k3_router_topk_batched_launch;

const TOPK: usize = K3_ROUTER_TOPK;

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    fn unit_f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn host_topk(s: &[f32], bias: &[f32], rs: f32, experts: usize) -> (Vec<i32>, Vec<f32>) {
    let rows = s.len() / experts;
    let mut idx = Vec::with_capacity(rows * TOPK);
    let mut wts = Vec::with_capacity(rows * TOPK);
    for row in s.chunks(experts) {
        let scores: Vec<f32> = row.iter().map(|&x| 1.0 / (1.0 + (0.0 - x).exp())).collect();
        let choice: Vec<f32> = (0..experts)
            .map(|e| match scores[e] + bias[e] {
                c if c.is_nan() => f32::NEG_INFINITY,
                c => c,
            })
            .collect();
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by(|&a, &b| choice[b].partial_cmp(&choice[a]).unwrap().then(a.cmp(&b)));
        let picks = &order[..TOPK];
        let den: f32 = picks.iter().map(|&e| scores[e]).sum();
        for &e in picks {
            idx.push(e as i32);
            wts.push((scores[e] / (den + 1e-20)) * rs);
        }
    }
    (idx, wts)
}

#[test]
fn router_topk_matches_host_reference() {
    let Some(ctx) = common::device_or_skip() else {
        return;
    };
    let mut rng = Lcg(0x4b33_524f_2026_1210);
    let rs = bf16::from_f32(2.5);
    let rs_dev = ctx
        .stream
        .clone_htod(std::slice::from_ref(&rs))
        .expect("rs H2D");

    for experts in [224, 896] {
        let rows = 6;
        // The first half of the experts has zero bias, so the two rows of
        // zero logits tie exactly among them. Row 3 is all NaN, and expert 37
        // is NaN in the random rows.
        let mut bias: Vec<f32> = (0..experts).map(|_| rng.unit_f32() * 0.01).collect();
        bias[..experts / 2].fill(0.0);
        let mut s: Vec<f32> = (0..rows * experts).map(|_| rng.unit_f32() * 4.0).collect();
        s[experts..3 * experts].fill(0.0);
        s[3 * experts..4 * experts].fill(f32::NAN);
        for row in [0, 4, 5] {
            s[row * experts + 37] = f32::NAN;
        }
        let s_dev = ctx.stream.clone_htod(&s).expect("s H2D");
        let bias_dev = ctx.stream.clone_htod(&bias).expect("bias H2D");
        let mut idx_dev = ctx
            .stream
            .clone_htod(&vec![-1i32; rows * TOPK])
            .expect("idx H2D");
        let mut wts_dev = ctx
            .stream
            .clone_htod(&vec![-1.0f32; rows * TOPK])
            .expect("wts H2D");
        k3_router_topk_batched_launch(
            &ctx,
            rows,
            experts,
            TOPK,
            &s_dev,
            &bias_dev,
            &rs_dev,
            &mut idx_dev,
            &mut wts_dev,
        )
        .expect("router launch");
        let idx = ctx.stream.clone_dtoh(&idx_dev).expect("idx D2H");
        let wts = ctx.stream.clone_dtoh(&wts_dev).expect("wts D2H");

        let (ref_idx, ref_wts) = host_topk(&s, &bias, rs.to_f32(), experts);
        assert_eq!(idx, ref_idx, "experts={experts}: idx mismatch");
        for (r, (&gpu, &host)) in wts.iter().zip(&ref_wts).enumerate() {
            assert!(
                (gpu - host).abs() < 1e-5 || (gpu.is_nan() && host.is_nan()),
                "experts={experts}: wts[{r}] gpu {gpu} vs host {host}"
            );
        }
    }
}
