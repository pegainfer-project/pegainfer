use std::hint::black_box;
use std::time::Instant;

use anyhow::Result;
use anyhow::ensure;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;
use pegainfer_sample::grammar::apply_mask;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 4,
        "usage: mask_bench TOKENIZER_JSON EOS_TOKEN ITERATIONS"
    );
    let mut engine = GrammarEngine::from_tokenizer_json(&args[1], args[2].parse()?, 16)?;
    let iterations: usize = args[3].parse()?;
    ensure!(iterations > 0, "iterations must be positive");
    let vocab = engine.vocab_size();
    let mut session = engine.session(&Grammar::Choice(vec!["yes".into(), "no".into()]))?;
    let words = session.mask()?.as_slice().to_vec();
    let mut reference = vec![1.0f32; vocab];
    let mut optimized = reference.clone();
    let naive = |logits: &mut [f32]| {
        for (id, value) in logits.iter_mut().enumerate() {
            if words[id / 32] & (1 << (id % 32)) == 0 {
                *value = f32::NEG_INFINITY;
            }
        }
    };
    naive(&mut reference);
    apply_mask(&mut optimized, vocab, &words)?;
    ensure!(
        reference == optimized,
        "optimized mask differs from reference"
    );
    // Alternating paired trials reduce first-run and thermal drift. Repeated
    // masking measures mask application only, with the same resident buffers.
    let mut reference_ns = 0;
    let mut optimized_ns = 0;
    for trial in 0..6 {
        let mut run_reference = || {
            let start = Instant::now();
            for _ in 0..iterations {
                naive(black_box(&mut reference));
            }
            reference_ns += start.elapsed().as_nanos();
        };
        let mut run_optimized = || -> Result<()> {
            let start = Instant::now();
            for _ in 0..iterations {
                apply_mask(black_box(&mut optimized), vocab, &words)?;
            }
            optimized_ns += start.elapsed().as_nanos();
            Ok(())
        };
        if trial % 2 == 0 {
            run_reference();
            run_optimized()?;
        } else {
            run_optimized()?;
            run_reference();
        }
    }
    ensure!(reference == optimized, "final masks differ");
    println!(
        "{}",
        serde_json::json!({"vocab":vocab,"iterations_per_trial":iterations,"trials":6,"reference_ns_per_mask":reference_ns / (6 * iterations as u128),"optimized_ns_per_mask":optimized_ns / (6 * iterations as u128),"speedup":reference_ns as f64 / optimized_ns as f64,"packed_mask_bytes":words.len()*4,"f32_logits_bytes":vocab*4})
    );
    Ok(())
}
