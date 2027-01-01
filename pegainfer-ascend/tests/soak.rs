//! Manual device soak: a long decode loop must not retain per-step resources.
//!
//! Device gates are manual (see `docs/subsystems/runtime/ascend-cann-qwen3.md`):
//!
//! ```bash
//! PEGAINFER_TEST_MODEL_PATH=/opt/atomgit/models/Qwen3-0.6B \
//!   cargo test --release -p pegainfer-ascend --features ascend \
//!   --test soak -- --ignored --test-threads=1
//! ```
use anyhow::Result;
use anyhow::ensure;
use pegainfer_ascend::qwen3::Model;
use pegainfer_ascend::qwen3::ModelOptions;
use pegainfer_ascend::qwen3::TokenInput;

fn rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmRSS:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

#[test]
#[ignore = "requires an explicitly selected Ascend device and model path"]
fn decode_steps_keep_host_memory_flat() -> Result<()> {
    let path = std::env::var("PEGAINFER_TEST_MODEL_PATH")
        .unwrap_or_else(|_| "models/Qwen3-0.6B".to_string());
    let steps = std::env::var("PEGAINFER_SOAK_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000usize);
    let context = 512usize;
    let mut model = Model::load(
        &path,
        ModelOptions {
            device: 0,
            max_context: context,
            slots: 1,
            chunk_size: 32,
        },
    )?;
    let warmup = 64.min(steps);
    let mut baseline = 0u64;
    let mut position = 0usize;
    for step in 0..steps {
        if position == context {
            model.reset_slot(0)?;
            position = 0;
        }
        model.forward(
            &[TokenInput {
                token: 1,
                slot: 0,
                position,
            }],
            &[0],
        )?;
        position += 1;
        if step + 1 == warmup {
            baseline = rss_kb().unwrap_or(0);
        }
        if (step + 1) % 200 == 0 {
            println!("step={} rss={}KB", step + 1, rss_kb().unwrap_or(0));
        }
    }
    let end = rss_kb().unwrap_or(0);
    if baseline != 0 && end != 0 {
        let growth = end.saturating_sub(baseline);
        println!("soak steps={steps} baseline={baseline}KB end={end}KB growth={growth}KB");
        ensure!(
            growth < 128 * 1024,
            "host RSS grew {growth}KB over the soak"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicitly selected Ascend device and model path"]
fn varied_prefill_chunks_keep_host_memory_flat() -> Result<()> {
    let path = std::env::var("PEGAINFER_TEST_MODEL_PATH")
        .unwrap_or_else(|_| "models/Qwen3-0.6B".to_string());
    let rounds = std::env::var("PEGAINFER_PREFILL_SOAK_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300usize);
    let context = 2048usize;
    let mut model = Model::load(
        &path,
        ModelOptions {
            device: 0,
            max_context: context,
            slots: 2,
            chunk_size: 256,
        },
    )?;
    let mut pos = [0usize; 2];
    let mut baseline = 0u64;
    for round in 0..rounds {
        // Ragged prefill: two slots' chunks of varying length in one forward, so
        // the second prefill group starts at a different row offset each round.
        // This is exactly what makes `attention_fia_prefill`'s descriptor key
        // (q_ptr/out_ptr embed the row offset) vary; caching by address would
        // grow without bound across prompt lengths.
        // Keep total rows per forward constant so shape-keyed executor/
        // workspace caches stay fixed; only the split between the two prefill
        // groups (hence the second group's row offset) varies. Steady RSS
        // growth would then be the per-chunk prefill descriptor cache.
        let total_rows = 128usize;
        let a = 2 + (round * 37) % (total_rows - 3); // slot 0 chunk (2..=126)
        let b = total_rows - a; // slot 1 chunk
        if pos[0] + a > context || pos[1] + b > context {
            model.reset_slot(0)?;
            model.reset_slot(1)?;
            pos = [0, 0];
        }
        let mut input = Vec::with_capacity(a + b);
        for i in 0..a {
            input.push(TokenInput {
                token: 1,
                slot: 0,
                position: pos[0] + i,
            });
        }
        for i in 0..b {
            input.push(TokenInput {
                token: 1,
                slot: 1,
                position: pos[1] + i,
            });
        }
        let outputs = [a - 1, a + b - 1];
        model.forward(&input, &outputs)?;
        pos[0] += a;
        pos[1] += b;
        if round == 24 {
            baseline = rss_kb().unwrap_or(0);
        }
        if (round + 1) % 100 == 0 {
            println!(
                "prefill soak round={} rss={}KB",
                round + 1,
                rss_kb().unwrap_or(0)
            );
        }
    }
    let end = rss_kb().unwrap_or(0);
    if baseline != 0 && end != 0 {
        let growth = end.saturating_sub(baseline);
        println!(
            "prefill soak rounds={rounds} baseline={baseline}KB end={end}KB growth={growth}KB"
        );
        ensure!(
            growth < 128 * 1024,
            "host RSS grew {growth}KB across varied prefill chunks"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an explicitly selected Ascend device and model path"]
fn interleaved_decode_matches_grouped() -> Result<()> {
    // A single forward may carry interleaved (slot, position) rows, e.g.
    // [(0,p),(1,p),(0,p+1)]. FIA decode must not place the same slot twice in
    // one batched call, so `Model::forward` splits the decode batch on a
    // repeated slot. Verify the duplicated slot's later row still matches the
    // same row decoded on its own (grouped) path.
    let path = std::env::var("PEGAINFER_TEST_MODEL_PATH")
        .unwrap_or_else(|_| "models/Qwen3-0.6B".to_string());
    let opts = || ModelOptions {
        device: 0,
        max_context: 64,
        slots: 2,
        chunk_size: 16,
    };
    let tok = |pos: usize| ((pos % 97) as u32) + 1;
    let p = 8usize;
    let mut a = Model::load(&path, opts())?;
    let mut b = Model::load(&path, opts())?;
    let mut pre = Vec::new();
    for i in 0..p {
        pre.push(TokenInput {
            token: tok(i),
            slot: 0,
            position: i,
        });
    }
    for i in 0..p {
        pre.push(TokenInput {
            token: tok(i),
            slot: 1,
            position: i,
        });
    }
    let po = [p - 1, 2 * p - 1];
    a.forward(&pre, &po)?;
    b.forward(&pre, &po)?;

    // A: one interleaved forward; slot 0 appears at rows 0 and 2.
    let inter = vec![
        TokenInput {
            token: tok(p),
            slot: 0,
            position: p,
        },
        TokenInput {
            token: tok(p),
            slot: 1,
            position: p,
        },
        TokenInput {
            token: tok(p + 1),
            slot: 0,
            position: p + 1,
        },
    ];
    let ida = a.forward(&inter, &[0, 1, 2])?;

    // B: grouped equivalent -- both slots' p, then slot 0's p+1 on its own.
    b.forward(
        &[
            TokenInput {
                token: tok(p),
                slot: 0,
                position: p,
            },
            TokenInput {
                token: tok(p),
                slot: 1,
                position: p,
            },
        ],
        &[0, 1],
    )?;
    let idb = b.forward(
        &[TokenInput {
            token: tok(p + 1),
            slot: 0,
            position: p + 1,
        }],
        &[0],
    )?;

    ensure!(
        ida[2] == idb[0],
        "interleaved slot-0 p+1 prediction {} != grouped {}",
        ida[2],
        idb[0]
    );
    Ok(())
}
