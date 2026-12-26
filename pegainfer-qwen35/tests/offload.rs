//! Real-GPU integration suite for Qwen3.5 external hybrid KV + GDN offload
//! over `KvStore` + `BoundedStore` (`PegaflowHost`).
//!
//! All tests run with `--qwen35-prefix-cache-mib 0` (local GPU snapshot cache
//! disabled) so every prefix hit is proven to come from `PegaflowHost` via
//! `KvStore` + `BoundedStore` rather than local HBM snapshots.

use std::path::Path;
use std::time::Duration;
use std::time::Instant;

use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::sampler::SamplingParams;
use pegainfer_qwen35::Qwen35DecodeOverlap;
use pegainfer_qwen35::Qwen35LaunchOptions;
use pegainfer_qwen35::Qwen35OffloadOptions;

mod common;

use common::EngineHarness;

const BOUNDARY_TOKENS: usize = 512;
const PROMPT_TOKENS: usize = 576;
const DECODE_TOKENS: usize = 8;

fn model_path_or_skip() -> Option<String> {
    common::model_path_or_skip("offload")
}

struct Generation {
    cached_tokens: usize,
    tokens: Vec<u32>,
}

fn greedy_request(prompt_tokens: Vec<u32>, max_tokens: usize) -> Request {
    common::request(
        prompt_tokens,
        SamplingParams {
            temperature: 0.0,
            ignore_eos: true,
            ..SamplingParams::default()
        },
        max_tokens,
    )
}

fn generate(harness: &mut EngineHarness, prompt_tokens: Vec<u32>, max_tokens: usize) -> Generation {
    let guard = harness.submit(greedy_request(prompt_tokens, max_tokens));
    let mut cached_tokens = 0usize;
    let mut tokens = Vec::with_capacity(max_tokens);
    loop {
        let update = harness.next(guard.id());
        if let Some(hit) = update.cached_tokens {
            cached_tokens = hit;
        }
        tokens.extend(update.tokens);
        if let Some(terminal) = update.terminal {
            match terminal {
                Terminal::Finished {
                    reason: FinishReason::Length,
                    ..
                } => {
                    assert_eq!(tokens.len(), max_tokens);
                    return Generation {
                        cached_tokens,
                        tokens,
                    };
                }
                other => panic!("unexpected terminal outcome: {other:?}"),
            }
        }
    }
}

fn synthetic_prompt(len: usize, seed: u32) -> Vec<u32> {
    (0..len)
        .map(|i| 1_000 + ((i as u32).wrapping_mul(31).wrapping_add(seed) % 20_000))
        .collect()
}

/// Wait up to 5 s for all in-flight KV block pins from best-effort saves on
/// `producer` to drain before probing the consumer.
fn wait_for_producer_saves(producer: &EngineHarness) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while producer.metrics().kv_used_blocks > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn generate_expecting_hit(
    consumer: &mut EngineHarness,
    prompt_tokens: &[u32],
    max_tokens: usize,
    expected_boundary: usize,
) -> Generation {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let gen_out = generate(consumer, prompt_tokens.to_vec(), max_tokens);
        if gen_out.cached_tokens == expected_boundary || Instant::now() >= deadline {
            return gen_out;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn single_gpu_offload_restores_hybrid_state_without_gpu_snapshot_cache() {
    let Some(model_path) = model_path_or_skip() else {
        return;
    };

    // Cold reference run with offload disabled.
    let prompt = synthetic_prompt(PROMPT_TOKENS, 17);
    let cold_tokens = {
        let engine = pegainfer_qwen35::launch_with_options(
            Path::new(&model_path),
            Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1024, 0),
            Qwen35DecodeOverlap::Off,
        )
        .expect("start cold baseline Qwen3.5 engine");
        let mut harness = EngineHarness::new(engine);
        let baseline = generate(&mut harness, prompt.clone(), DECODE_TOKENS);
        assert_eq!(baseline.cached_tokens, 0);
        baseline.tokens
    };

    // Offload-enabled run with local GPU snapshot cache disabled (0 MiB).
    let engine = pegainfer_qwen35::launch_with_options(
        Path::new(&model_path),
        Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1024, 0)
            .with_offload(Qwen35OffloadOptions::enabled(1 << 30).with_staging_slots(4)),
        Qwen35DecodeOverlap::Off,
    )
    .expect("start offload Qwen3.5 engine");
    let mut harness = EngineHarness::new(engine);

    // First request populates PegaflowHost (KV + GDN at 256 and 512).
    let first = generate(&mut harness, prompt.clone(), DECODE_TOKENS);
    assert_eq!(first.cached_tokens, 0);
    assert_eq!(first.tokens, cold_tokens);
    wait_for_producer_saves(&harness);

    // Second request must restore the 512-token hybrid boundary from PegaflowHost.
    let t0 = Instant::now();
    let second = generate_expecting_hit(&mut harness, &prompt, DECODE_TOKENS, BOUNDARY_TOKENS);
    let warm_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        second.cached_tokens, BOUNDARY_TOKENS,
        "expected external offload hit at {BOUNDARY_TOKENS} tokens"
    );
    assert_eq!(
        second.tokens, cold_tokens,
        "offload-restored greedy tokens must match cold prefill"
    );
    let pc = harness
        .metrics()
        .prefix_cache
        .expect("offload engine reports prefix_cache metrics");
    assert_eq!(pc.host_hits, 0, "metrics: {pc:?}");
    assert!(
        pc.external_unspecified_hits >= BOUNDARY_TOKENS as u64,
        "metrics: {pc:?}"
    );
    assert!(
        pc.queries >= pc.hits && pc.host_queries >= pc.external_unspecified_hits,
        "cache query denominator must stay >= hits: {pc:?}"
    );
    eprintln!(
        "single-GPU Qwen3.5 hybrid offload hit: cached_tokens={}, warm_e2e={warm_ms:.2}ms",
        second.cached_tokens
    );
}

#[test]
#[ignore = "requires two CUDA devices and Qwen3.5 weights"]
fn dp2_cross_gpu_offload_restores_gpu0_checkpoint_on_cold_gpu1() {
    let Some(model_path) = model_path_or_skip() else {
        return;
    };

    let engine = pegainfer_qwen35::launch_with_options(
        Path::new(&model_path),
        Qwen35LaunchOptions::new(0, 1, true, 4, 4, 1024, 0)
            .with_dp_size(2)
            .with_offload(Qwen35OffloadOptions::enabled(2 << 30).with_staging_slots(4)),
        Qwen35DecodeOverlap::Off,
    )
    .expect("start DP2 offload Qwen3.5 engine");
    let mut replicas = EngineHarness::from_replicas(engine);
    assert_eq!(replicas.len(), 2);

    let prompt = synthetic_prompt(PROMPT_TOKENS, 99);

    // Populate shared PegaflowHost from GPU 0 (DP rank 0).
    let gpu0_gen = generate(&mut replicas[0], prompt.clone(), DECODE_TOKENS);
    assert_eq!(gpu0_gen.cached_tokens, 0);
    wait_for_producer_saves(&replicas[0]);
    // Give pegaflow's async host-insert worker a brief beat after GPU pins drop.
    std::thread::sleep(Duration::from_millis(25));

    // Resolve on GPU 1 (DP rank 1) while GPU 1 is actively decoding another
    // request, proving off-scheduler-thread Park-and-Poll restore does not
    // deadlock or corrupt co-resident decode.
    let bg_prompt = synthetic_prompt(48, 7);
    let bg_guard = replicas[1].submit(greedy_request(bg_prompt, 16));
    let first_bg_update = replicas[1].next(bg_guard.id());
    assert!(
        first_bg_update.terminal.is_none(),
        "background decode request should still be active"
    );

    let t0 = Instant::now();
    let fg_guard = replicas[1].submit(greedy_request(prompt, DECODE_TOKENS));
    let mut fg_cached = 0usize;
    let mut fg_tokens = Vec::with_capacity(DECODE_TOKENS);
    let mut bg_tokens = first_bg_update.tokens;
    let mut fg_done = false;
    let mut bg_done = false;
    while !(fg_done && bg_done) {
        if !fg_done && let Some(update) = replicas[1].try_next(fg_guard.id()) {
            if let Some(hit) = update.cached_tokens {
                fg_cached = hit;
            }
            fg_tokens.extend(update.tokens);
            if let Some(Terminal::Finished {
                reason: FinishReason::Length,
                ..
            }) = update.terminal
            {
                fg_done = true;
            }
        }
        if !bg_done && let Some(update) = replicas[1].try_next(bg_guard.id()) {
            bg_tokens.extend(update.tokens);
            if let Some(Terminal::Finished {
                reason: FinishReason::Length,
                ..
            }) = update.terminal
            {
                bg_done = true;
            }
        }
        if !(fg_done && bg_done) {
            if fg_done {
                let update = replicas[1].next(bg_guard.id());
                bg_tokens.extend(update.tokens);
                if let Some(Terminal::Finished {
                    reason: FinishReason::Length,
                    ..
                }) = update.terminal
                {
                    bg_done = true;
                }
            } else {
                let update = replicas[1].next(fg_guard.id());
                if let Some(hit) = update.cached_tokens {
                    fg_cached = hit;
                }
                fg_tokens.extend(update.tokens);
                if let Some(Terminal::Finished {
                    reason: FinishReason::Length,
                    ..
                }) = update.terminal
                {
                    fg_done = true;
                }
            }
        }
    }
    let cross_gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert_eq!(bg_tokens.len(), 16);
    assert_eq!(
        fg_cached, BOUNDARY_TOKENS,
        "cold GPU 1 must restore GPU 0's {BOUNDARY_TOKENS}-token hybrid checkpoint"
    );
    assert_eq!(
        fg_tokens, gpu0_gen.tokens,
        "GPU 1 cross-GPU restored greedy tokens must match GPU 0 cold prefill"
    );
    eprintln!(
        "DP2 GPU0->GPU1 Qwen3.5 hybrid offload hit (during live decode): cached_tokens={fg_cached}, e2e={cross_gpu_ms:.2}ms"
    );
}
