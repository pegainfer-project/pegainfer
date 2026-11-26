//! Synthetic-logit PoC using the real model tokenizer. No model/GPU required.
use std::time::Instant;

use anyhow::Result;
use anyhow::ensure;
use pegainfer_sample::grammar::BatchMasker;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 5,
        "usage: cpu_poc TOKENIZER_JSON EOS_TOKEN BATCH_SIZE WORKERS"
    );
    let mut engine = GrammarEngine::from_tokenizer_json(&args[1], args[2].parse()?, 16)?;
    let batch: usize = args[3].parse()?;
    ensure!(batch > 0, "batch must be positive");
    let workers = args[4].parse()?;
    let vocab = engine.vocab_size();
    let grammar = Grammar::Choice(vec!["yes".into(), "no".into()]);
    let cold = Instant::now();
    let _ = engine.session(&grammar)?;
    let cold_us = cold.elapsed().as_micros();
    let warm = Instant::now();
    let mut sessions = (0..batch)
        .map(|_| engine.session(&grammar))
        .collect::<Result<Vec<_>>>()?;
    let warm_us = warm.elapsed().as_micros();
    let mut masker = BatchMasker::new(vocab, batch, workers)?;
    let mut logits = vec![0.0f32; batch * vocab];
    let mut outputs = vec![Vec::<u32>::new(); batch];
    let mut mask_us = 0;
    let mut apply_us = 0;
    let mut steps = 0;
    while sessions.iter().any(|s| !s.is_finished()) {
        ensure!(steps < 32, "generation did not finish");
        logits.fill(0.0);
        let start = Instant::now();
        let mut refs: Vec<_> = sessions.iter_mut().map(Some).collect();
        masker.compute(&mut refs)?;
        mask_us += start.elapsed().as_micros();
        let start = Instant::now();
        masker.mask_logits(&mut logits, vocab)?;
        apply_us += start.elapsed().as_micros();
        for (i, session) in sessions.iter_mut().enumerate() {
            if session.is_finished() {
                continue;
            }
            // Deterministic greedy draw; ties use the smallest allowed token id.
            let token = logits[i * vocab..(i + 1) * vocab]
                .iter()
                .position(|v| v.is_finite())
                .expect("nonempty mask") as u32;
            session.commit(token)?;
            outputs[i].push(token);
        }
        steps += 1;
    }
    println!(
        "{}",
        serde_json::json!({"synthetic_logits":true, "vocab":vocab, "batch":batch, "workers":workers, "steps":steps, "cold_compile_us":cold_us, "warm_sessions_us":warm_us, "compute_mask_us":mask_us, "apply_mask_us":apply_us, "tokens":outputs})
    );
    Ok(())
}
