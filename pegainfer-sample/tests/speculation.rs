//! Speculative walks over a grammar session must be indistinguishable from
//! committing the emitted tokens one at a time.

use anyhow::Result;
use llguidance::toktrie::ApproximateTokEnv;
use llguidance::toktrie::SimpleVob;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarEngine;
use pegainfer_sample::grammar::GrammarSession;

fn engine() -> GrammarEngine {
    GrammarEngine::new(&ApproximateTokEnv::single_byte_env(), 4).unwrap()
}

fn commit_all(session: &mut GrammarSession, tokens: &[u32]) -> Result<()> {
    for &token in tokens {
        session.commit(token)?;
    }
    Ok(())
}

fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn same(a: &SimpleVob, b: &SimpleVob) -> bool {
    a.len() == b.len() && (0..a.len() as u32).all(|t| a.is_allowed(t) == b.is_allowed(t))
}

/// Mask after committing `prefix` on a fresh session: the sequential reference.
fn reference_mask(engine: &mut GrammarEngine, grammar: &Grammar, prefix: &[u32]) -> SimpleVob {
    let mut session = engine.session(grammar).unwrap();
    commit_all(&mut session, prefix).unwrap();
    session.mask().unwrap().clone()
}

#[test]
fn chain_masks_equal_the_masks_of_sequential_commits() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{3}c".into());
    let mut session = engine.session(&grammar)?;
    let drafts = bytes("abbc");
    let masks = session.speculate(&drafts)?.to_vec();
    assert_eq!(masks.len(), drafts.len() + 1);
    for (j, mask) in masks.iter().enumerate() {
        assert!(
            same(mask, &reference_mask(&mut engine, &grammar, &drafts[..j])),
            "chain mask {j} differs from sequential"
        );
    }
    session.abort_speculation()?;
    Ok(())
}

#[test]
fn chain_stops_at_the_first_refused_draft() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{4}".into());
    let mut session = engine.session(&grammar)?;
    // 'x' is refused at position 1: only `a` is walked, so two masks exist.
    let masks = session.speculate(&bytes("axb"))?.to_vec();
    assert_eq!(masks.len(), 2);
    // The target selected `a` (matching the draft) then `b` (not `x`).
    session.settle(&bytes("ab"))?;
    assert!(same(
        session.mask()?,
        &reference_mask(&mut engine, &grammar, &bytes("ab"))
    ));
    Ok(())
}

#[test]
fn partial_acceptance_leaves_the_state_of_the_emitted_tokens() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{6}".into());
    let mut session = engine.session(&grammar)?;
    let masks = session.speculate(&bytes("abab"))?.to_vec();
    assert_eq!(masks.len(), 5);
    // Two drafts matched, then the target chose `b` where the draft said `a`.
    session.settle(&bytes("abb"))?;
    assert!(same(
        session.mask()?,
        &reference_mask(&mut engine, &grammar, &bytes("abb"))
    ));
    // The remainder of the grammar still parses to acceptance.
    commit_all(&mut session, &bytes("aaa"))?;
    assert!(session.is_accepting()?);
    Ok(())
}

#[test]
fn full_acceptance_with_a_bonus_token_matches_sequential_commits() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{5}".into());
    let mut session = engine.session(&grammar)?;
    session.speculate(&bytes("abb"))?;
    session.settle(&bytes("abba"))?; // 3 drafts + the bonus token
    assert!(same(
        session.mask()?,
        &reference_mask(&mut engine, &grammar, &bytes("abba"))
    ));
    Ok(())
}

#[test]
fn abort_restores_the_committed_state() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{4}".into());
    let mut session = engine.session(&grammar)?;
    session.commit(b'a' as u32)?;
    session.speculate(&bytes("bb"))?;
    assert!(session.has_open_speculation());
    session.abort_speculation()?;
    assert!(!session.has_open_speculation());
    assert!(same(
        session.mask()?,
        &reference_mask(&mut engine, &grammar, &bytes("a"))
    ));
    session.abort_speculation()?; // no-op when nothing is open
    Ok(())
}

#[test]
fn an_empty_draft_list_is_a_single_row_span() -> Result<()> {
    let mut engine = engine();
    let grammar = Grammar::Regex("[ab]{2}".into());
    let mut session = engine.session(&grammar)?;
    assert_eq!(session.speculate(&[])?.len(), 1);
    session.settle(&bytes("a"))?;
    assert!(same(
        session.mask()?,
        &reference_mask(&mut engine, &grammar, &bytes("a"))
    ));
    Ok(())
}

#[test]
fn eos_draft_ends_the_chain_and_settles_as_finished() -> Result<()> {
    let mut engine = engine();
    let eos = engine.eos_token();
    let mut session = engine.session(&Grammar::Choice(vec!["yes".into()]))?;
    commit_all(&mut session, &bytes("yes"))?;
    // Only EOS is possible here; an EOS draft is never walked.
    assert_eq!(session.speculate(&[eos])?.len(), 1);
    session.settle(&[eos])?;
    assert!(session.is_finished());
    Ok(())
}

#[test]
fn rolling_back_out_of_a_stopped_matcher_keeps_the_grammar_usable() -> Result<()> {
    let mut engine = engine();
    let eos = engine.eos_token();
    let grammar = Grammar::Lark("start: \"hi\"".into());
    let mut session = engine.session(&grammar)?;
    // Walking `hi` completes the literal, which stops the matcher.
    let masks = session.speculate(&bytes("hi"))?.to_vec();
    assert_eq!(masks.len(), 3);
    assert!(masks[2].is_allowed(eos) && masks[2].num_set() == 1);
    session.abort_speculation()?;
    // Aborted: the grammar is back at the start and `h` is the only way in.
    let mask = session.mask()?;
    assert!(mask.is_allowed(b'h' as u32) && !mask.is_allowed(eos));
    // The same walk settles fully, ending on EOS.
    session.speculate(&bytes("hi"))?;
    session.settle(&[b'h' as u32, b'i' as u32, eos])?;
    assert!(session.is_finished());
    Ok(())
}

#[test]
fn a_session_cannot_be_used_while_a_speculation_is_open() -> Result<()> {
    let mut engine = engine();
    let mut session = engine.session(&Grammar::Regex("[ab]{2}".into()))?;
    assert!(session.settle(&bytes("a")).is_err(), "nothing to settle");
    session.speculate(&bytes("a"))?;
    assert!(session.mask().is_err());
    assert!(session.commit(b'a' as u32).is_err());
    assert!(session.speculate(&bytes("a")).is_err());
    session.abort_speculation()?;
    assert!(session.mask().is_ok());
    Ok(())
}

/// Deterministic generator: no external RNG dependency in the test crate.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn allowed(mask: &SimpleVob) -> Vec<u32> {
    (0..mask.len() as u32)
        .filter(|&t| mask.is_allowed(t))
        .collect()
}

/// Random speculation rounds, each checked against a reference session that
/// commits the emitted tokens one at a time. Any divergence in state, or any
/// emitted token the reference refuses, fails the test.
#[test]
fn random_rounds_stay_in_lockstep_with_sequential_commits() -> Result<()> {
    let mut engine = engine();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"enum": ["x", "yy"]},
            "c": {"type": "array", "items": {"type": "boolean"}}
        },
        "required": ["a", "b", "c"],
        "additionalProperties": false
    });
    let grammar = Grammar::JsonSchema(schema);
    let eos = engine.eos_token();
    let mut rng = Lcg(0x5eed);
    let mut rounds = 0;
    let mut partial = 0;
    for _ in 0..40 {
        let mut spec = engine.session(&grammar)?;
        let mut reference = engine.session(&grammar)?;
        let mut committed: Vec<u32> = Vec::new();
        // Several verify rounds per request, until the grammar finishes.
        for _ in 0..200 {
            if spec.is_finished() {
                break;
            }
            // Draft: mostly grammar-valid tokens (walked on a scratch copy of
            // the reference), occasionally garbage.
            let mut scratch = engine.session(&grammar)?;
            commit_all(&mut scratch, &committed)?;
            let mut drafts = Vec::new();
            for _ in 0..rng.below(6) {
                let token = if rng.below(8) == 0 || scratch.is_finished() {
                    rng.below(256) as u32
                } else {
                    let options = allowed(scratch.mask()?);
                    options[rng.below(options.len())]
                };
                if scratch.commit(token).is_err() {
                    drafts.push(token);
                    break;
                }
                drafts.push(token);
            }

            let masks = spec.speculate(&drafts)?.to_vec();
            // The target model: at each row pick a token the chain mask allows,
            // preferring the draft so acceptance runs of varied length occur.
            let mut emitted = Vec::new();
            for (j, mask) in masks.iter().enumerate() {
                let options = allowed(mask);
                let draft = drafts.get(j).copied();
                let token = match draft {
                    Some(d) if mask.is_allowed(d) && rng.below(4) != 0 => d,
                    _ => options[rng.below(options.len())],
                };
                emitted.push(token);
                if draft != Some(token) || token == eos {
                    break;
                }
            }
            if emitted.len() < masks.len() {
                partial += 1;
            }
            spec.settle(&emitted)?;
            for &token in &emitted {
                reference.commit(token)?; // errors if the chain mask was wrong
                committed.push(token);
            }
            assert_eq!(spec.is_finished(), reference.is_finished());
            if !spec.is_finished() {
                assert!(
                    same(spec.mask()?, reference.mask()?),
                    "state diverged after settling {emitted:?}"
                );
            }
            rounds += 1;
        }
    }
    assert!(
        rounds > 100 && partial > 20,
        "rounds={rounds} partial={partial}"
    );
    Ok(())
}
