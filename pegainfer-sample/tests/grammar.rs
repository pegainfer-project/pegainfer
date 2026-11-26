#![allow(clippy::float_cmp)] // Masks preserve exact logits or write exact -infinity.

use anyhow::Result;
use llguidance::toktrie::ApproximateTokEnv;
use pegainfer_sample::grammar::BatchMasker;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;
use pegainfer_sample::grammar::apply_mask;

fn engine() -> GrammarEngine {
    GrammarEngine::new(&ApproximateTokEnv::single_byte_env(), 2).unwrap()
}

#[test]
fn single_request_rejects_invalid_tokens_and_stops_at_eos() -> Result<()> {
    let mut engine = engine();
    let mut session = engine.session(&Grammar::Choice(vec!["yes".into(), "no".into()]))?;
    assert!(session.commit(u32::MAX).is_err());
    assert!(session.commit(b'!' as u32).is_err());
    assert!(!session.mask()?.is_allowed(engine.eos_token()));
    for &byte in b"yes" {
        session.commit(byte as u32)?;
    }
    assert!(session.is_accepting()?);
    session.commit(engine.eos_token())?;
    assert!(session.is_finished());
    assert!(session.commit(engine.eos_token()).is_err());
    Ok(())
}

#[test]
fn json_schema_and_split_unicode_are_enforced() -> Result<()> {
    let mut engine = engine();
    let schema = serde_json::json!({"type":"object", "properties":{"answer":{"const":"你好"}}, "required":["answer"], "additionalProperties":false});
    let mut session = engine.session(&Grammar::JsonSchema(schema))?;
    for &byte in "{\"answer\":\"你好\"}".as_bytes() {
        session.commit(byte as u32)?;
    }
    assert!(session.is_accepting()?);
    session.commit(engine.eos_token())?;
    assert!(session.is_finished());
    let mut unicode = engine.session(&Grammar::Choice(vec!["你好".into()]))?;
    for &byte in "你好".as_bytes() {
        unicode.commit(byte as u32)?;
    }
    assert!(unicode.is_accepting()?);
    Ok(())
}

#[test]
fn cache_is_bounded_and_request_state_is_independent() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{2}".into());
    let mut first = engine.session(&grammar)?;
    let mut second = engine.session(&grammar)?;
    first.commit(b'a' as u32)?;
    first.commit(b'b' as u32)?;
    assert!(first.is_accepting()?);
    assert!(!second.is_accepting()?);
    assert!(!second.mask()?.is_allowed(engine.eos_token()));
    engine.session(&Grammar::Choice(vec!["x".into()]))?;
    engine.session(&Grammar::Choice(vec!["y".into()]))?;
    assert_eq!(engine.cached_grammars(), 2);
    assert!(engine.session(&Grammar::Lark("start: (".into())).is_err());
    assert!(engine.session(&Grammar::Choice(vec![])).is_err());
    Ok(())
}

#[test]
fn batch_rows_follow_sessions_after_compaction_and_match_serial() -> Result<()> {
    let mut engine = engine();
    let vocab = engine.vocab_size();
    let stride = vocab + 7;
    let mut a = engine.session(&Grammar::Choice(vec!["ab".into()]))?;
    let mut b = engine.session(&Grammar::Choice(vec!["xy".into()]))?;
    let mut serial = BatchMasker::new(vocab, 3, 1)?;
    let mut parallel = BatchMasker::new(vocab, 3, 2)?;
    let expected = serial
        .compute(&mut [Some(&mut a), None, Some(&mut b)])?
        .to_vec();
    assert_eq!(
        parallel.compute(&mut [Some(&mut a), None, Some(&mut b)])?,
        expected
    );
    let mut logits = vec![1.0; 3 * stride];
    parallel.mask_logits(&mut logits, stride)?;
    assert_eq!(logits[b'a' as usize], 1.0);
    assert_eq!(logits[b'x' as usize], f32::NEG_INFINITY);
    assert!(logits[stride..stride + vocab].iter().all(|&x| x == 1.0));
    for row in logits.chunks(stride) {
        assert!(row[vocab..].iter().all(|&x| x == f32::NEG_INFINITY));
    }
    a.commit(b'a' as u32)?;
    b.commit(b'x' as u32)?;
    parallel.compute(&mut [Some(&mut b), Some(&mut a)])?;
    let mut reordered = vec![0.0; 2 * stride];
    parallel.mask_logits(&mut reordered, stride)?;
    assert_eq!(reordered[b'y' as usize], 0.0);
    assert_eq!(reordered[stride + b'b' as usize], 0.0);
    assert_eq!(reordered[b'b' as usize], f32::NEG_INFINITY);
    parallel.compute(&mut [])?;
    assert!(parallel.words().is_empty());
    Ok(())
}

#[test]
fn word_mask_matches_bit_reference_including_partial_words() -> Result<()> {
    for vocab in [1usize, 31, 32, 33, 65, 262] {
        let words: Vec<_> = (0..vocab.div_ceil(32))
            .map(|i| match i % 3 {
                0 => 0,
                1 => u32::MAX,
                _ => 0xa55a_33cc,
            })
            .collect();
        let mut actual = vec![5.0; vocab + 3];
        apply_mask(&mut actual, vocab, &words)?;
        for (id, &value) in actual.iter().enumerate() {
            let allowed = id < vocab && words[id / 32] & (1 << (id % 32)) != 0;
            assert_eq!(value, if allowed { 5.0 } else { f32::NEG_INFINITY });
        }
    }
    Ok(())
}
