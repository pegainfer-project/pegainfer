use anyhow::Result;
use llguidance::toktrie::ApproximateTokEnv;
use pegainfer_sample::grammar::BatchMasker;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;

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
fn schema_extensions_cannot_change_json_syntax_or_relax_validation() -> Result<()> {
    let mut engine = engine();
    let schema = serde_json::json!({"type":"object","x-guidance":{"key_separator":" = "}});
    for grammar in [
        Grammar::JsonSchema(schema.clone()),
        Grammar::JsonSchema(schema.to_string().into()),
        Grammar::StructuralTag(
            serde_json::json!({"format":{"type":"json_schema","json_schema":schema}}).to_string(),
        ),
    ] {
        assert!(engine.session(&grammar).is_err());
    }
    // A property named x-guidance is ordinary user data.
    engine.session(&Grammar::JsonSchema(serde_json::json!({
        "type":"object", "properties":{"x-guidance":{"type":"string"}}
    })))?;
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
fn batch_rows_follow_sessions_after_compaction() -> Result<()> {
    let mut engine = engine();
    let vocab = engine.vocab_size();
    let stride = vocab.div_ceil(32);
    let mut a = engine.session(&Grammar::Choice(vec!["ab".into()]))?;
    let mut b = engine.session(&Grammar::Choice(vec!["xy".into()]))?;
    let mut masker = BatchMasker::new(vocab, 3)?;
    let words = masker.compute(&mut [Some(&mut a), None, Some(&mut b)])?;
    assert_eq!(&words[..stride], a.mask()?.as_slice());
    assert_eq!(&words[2 * stride..], b.mask()?.as_slice());
    for id in 0..stride * 32 {
        let allowed = words[stride + id / 32] & (1 << (id % 32)) != 0;
        assert_eq!(allowed, id < vocab);
    }
    a.commit(b'a' as u32)?;
    b.commit(b'x' as u32)?;
    let words = masker.compute(&mut [Some(&mut b), Some(&mut a)])?;
    assert_eq!(&words[..stride], b.mask()?.as_slice());
    assert_eq!(&words[stride..], a.mask()?.as_slice());
    assert!(masker.compute(&mut [])?.is_empty());
    Ok(())
}
