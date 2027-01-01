#![allow(clippy::float_cmp)] // Masks preserve exact logits or write exact -infinity.

use std::sync::Arc;
use std::sync::Mutex;

use anyhow::Result;
use half::bf16;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;
use pegainfer_sample::GuidedSampleScratch;
use pegainfer_sample::SampleScratch;
use pegainfer_sample::SamplingParams;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;
use pegainfer_sample::grammar::VerifySpan;
use pegainfer_sample::grammar::mask_verify_request_grammar;
use pegainfer_sample::grammar::request_failure;
use pegainfer_sample::grammar::settle_verify_request_grammar;
use pegainfer_sample::select_batch_guided;

fn engine() -> GrammarEngine {
    let mut bytes: Vec<_> = (0..=255u8).map(|b| vec![b]).collect();
    bytes.push(b"\xff<eos>".to_vec());
    GrammarEngine::from_token_bytes(&bytes, 256, 4).unwrap()
}

#[test]
fn grammar_precedes_greedy_and_all_sampling_filters() -> Result<()> {
    let ctx = DeviceContext::new()?;
    let mut engine = engine();
    let vocab = engine.vocab_size();
    let width = 320; // Last 63 columns simulate aligned GEMM padding.
    let mut first = engine.session(&Grammar::Choice(vec!["ab".into()]))?;
    let mut second = engine.session(&Grammar::Choice(vec!["xy".into()]))?;
    let mut guided = GuidedSampleScratch::new(&ctx, vocab, 3)?;
    let mut sample = SampleScratch::with_selection_width(&ctx, width, vocab, 3)?;
    let greedy = SamplingParams::default();
    let filtered = SamplingParams {
        temperature: 0.7,
        top_k: 3,
        top_p: 0.9,
        min_p: 0.1,
        seed: Some(42),
        ..greedy
    };
    let params = [&greedy, &filtered, &greedy];
    for step in 0..3 {
        // Illegal token and padding win every raw row. Valid grammar tokens
        // only win if masking precedes top-k/top-p/min-p as well as argmax.
        let mut host = vec![bf16::from_f32(-10.0); width * 3];
        for row in 0..3 {
            host[row * width + b'!' as usize] = bf16::from_f32(100.0);
            host[row * width + width - 1] = bf16::from_f32(200.0);
        }
        host[2 * width + b'q' as usize] = bf16::from_f32(300.0);
        let mut logits = HiddenStates::from_host(&ctx, &host, width, 3)?;
        let tokens = select_batch_guided(
            &ctx,
            &mut logits,
            &params,
            &[step; 3],
            123 + step,
            &mut [Some(&mut first), Some(&mut second), None],
            &mut guided,
            &mut sample,
        )?;
        let expected = if step == 2 {
            (256, 256)
        } else {
            (b"ab"[step as usize] as u32, b"xy"[step as usize] as u32)
        };
        assert_eq!(tokens, [expected.0, expected.1, b'q' as u32]);
        let masked = logits.to_host(&ctx)?;
        for row in masked.chunks(width) {
            assert!(row[vocab..].iter().all(|&v| v == f32::NEG_INFINITY));
        }
        assert_eq!(masked[2 * width + b'q' as usize], 300.0);
    }
    assert!(first.is_finished() && second.is_finished());
    Ok(())
}

#[test]
fn packed_upload_masks_only_live_rows_and_rejects_empty_masks() -> Result<()> {
    use pegainfer_kernels::ops::GrammarMaskScratch;
    let ctx = DeviceContext::new()?;
    let mut logits = HiddenStates::from_host(&ctx, &vec![bf16::from_f32(1.0); 3 * 96], 96, 3)?;
    let mut scratch = GrammarMaskScratch::new(&ctx, 65, 2)?;
    // Row zero admits token 0 and token 64; row one admits every real token.
    scratch.apply(&ctx, &mut logits, 2, &[1, 0, 1, u32::MAX, u32::MAX, 1])?;
    let host = logits.to_host(&ctx)?;
    assert_eq!(host[0], 1.0);
    assert_eq!(host[64], 1.0);
    assert_eq!(host[32], f32::NEG_INFINITY);
    assert!(host[96..161].iter().all(|&v| v == 1.0));
    assert!(host[161..192].iter().all(|&v| v == f32::NEG_INFINITY));
    assert!(host[192..].iter().all(|&v| v == 1.0));
    assert!(scratch.apply(&ctx, &mut logits, 1, &[0, 0, 0]).is_err());
    assert!(scratch.apply(&ctx, &mut logits, 1, &[0, 0, 2]).is_err());
    assert!(scratch.apply(&ctx, &mut logits, 1, &[1]).is_err());
    Ok(())
}

#[test]
fn no_grammar_batch_keeps_original_sampler_behavior() -> Result<()> {
    let ctx = DeviceContext::new()?;
    let params = SamplingParams::default();
    let mut logits =
        HiddenStates::from_host(&ctx, &[bf16::from_f32(1.0), bf16::from_f32(4.0)], 2, 1)?;
    let mut guided = GuidedSampleScratch::new(&ctx, 2, 1)?;
    let mut scratch = SampleScratch::new(&ctx, 2, 1)?;
    assert_eq!(
        select_batch_guided(
            &ctx,
            &mut logits,
            &[&params],
            &[0],
            0,
            &mut [None],
            &mut guided,
            &mut scratch
        )?,
        [1]
    );
    assert_eq!(logits.to_host(&ctx)?, [1.0, 4.0]);
    Ok(())
}

#[test]
fn verify_parser_errors_do_not_abort_other_spans() -> Result<()> {
    let ctx = DeviceContext::new()?;
    let mut engine = engine();
    let width = 320;
    let sample = SampleScratch::with_selection_width(&ctx, width, engine.vocab_size(), 4)?;
    let mut logits = HiddenStates::from_host(&ctx, &vec![bf16::ZERO; 4 * width], width, 4)?;
    let labels = (0..2100).map(|i| format!("label_{i}")).collect();
    let complex = Arc::new(Mutex::new(engine.session(&Grammar::Choice(labels))?));
    let literal = Grammar::Choice(vec!["ab".into()]);
    let good = Arc::new(Mutex::new(engine.session(&literal)?));
    let bad_commit = Arc::new(Mutex::new(engine.session(&literal)?));
    let spans = [
        VerifySpan {
            state: Some(&complex),
            tokens: &[0, u32::from(b'l')],
        },
        VerifySpan {
            state: Some(&good),
            tokens: &[0],
        },
        VerifySpan {
            state: Some(&bad_commit),
            tokens: &[0],
        },
    ];
    mask_verify_request_grammar(&ctx, &mut logits, &spans, &mut None, &sample)?;
    assert!(request_failure(&complex).is_some());
    assert!(request_failure(&bad_commit).is_none());
    // The failed walk still occupies two rows. The healthy mask starts at row 2.
    let host = logits.to_host(&ctx)?;
    assert_eq!(host[2 * width + b'a' as usize], 0.0);
    assert_eq!(host[2 * width + b'x' as usize], f32::NEG_INFINITY);
    settle_verify_request_grammar(
        &spans.map(|span| span.state),
        &[&[0], &[u32::from(b'a')], &[u32::from(b'x')]],
    )?;
    assert!(request_failure(&bad_commit).is_some());
    assert!(request_failure(&good).is_none());
    assert!(good.lock().unwrap().mask()?.is_allowed(u32::from(b'b')));
    Ok(())
}
