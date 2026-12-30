//! Grammar masks are computed on CPU and applied before the shared sampler.
mod engine;

pub use engine::BatchMasker;
pub use engine::GrammarEngine;
pub use engine::GrammarSession;
pub use pegainfer_frontend::sampler::GrammarConstraint as Grammar;
pub type GrammarState = std::sync::Arc<std::sync::Mutex<GrammarSession>>;

use anyhow::Result;
use anyhow::ensure;
use llguidance::toktrie::SimpleVob;
use pegainfer_kernels::ops::GrammarMaskScratch;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

/// The scheduler must discard every output from a failed row before emission.
/// Keep the failure on the request so row compaction cannot misattribute it.
pub fn request_failure(state: &GrammarState) -> Option<String> {
    match state.lock() {
        Ok(session) => session.failure.clone(),
        Err(_) => Some("grammar state poisoned".into()),
    }
}

/// Request parsers live with the scheduler; this scratch holds only arenas.
pub struct GuidedSampleScratch {
    cpu: BatchMasker,
    gpu: GrammarMaskScratch,
    max_rows: usize,
}

impl GuidedSampleScratch {
    pub fn new(ctx: &DeviceContext, vocab: usize, max_rows: usize) -> Result<Self> {
        Ok(Self {
            cpu: BatchMasker::new(vocab, max_rows)?,
            gpu: GrammarMaskScratch::new(ctx, vocab, max_rows)?,
            max_rows,
        })
    }

    /// Preserve raw logits separately if the engine needs unmasked scores.
    /// Grammar-conditioned logprobs must use these masked logits.
    pub fn mask_logits(
        &mut self,
        ctx: &DeviceContext,
        logits: &mut HiddenStates,
        sessions: &mut [Option<&mut GrammarSession>],
    ) -> Result<()> {
        ensure!(
            sessions.len() <= self.max_rows,
            "guided sample scratch too small"
        );
        let masks = self.cpu.compute(sessions)?;
        self.gpu.apply(ctx, logits, sessions.len(), masks)
    }

    /// Mask `rows.len()` leading logits rows with explicit per-row masks.
    fn mask_rows(
        &mut self,
        ctx: &DeviceContext,
        logits: &mut HiddenStates,
        rows: &[Option<&SimpleVob>],
    ) -> Result<()> {
        ensure!(
            rows.len() <= self.max_rows,
            "guided sample scratch too small"
        );
        let masks = self.cpu.compute_rows(rows)?;
        self.gpu.apply(ctx, logits, rows.len(), masks)
    }
}

/// One request's verify span, for masking all of its logits rows in one pass.
pub struct VerifySpan<'a> {
    /// The request's grammar; `None` leaves its rows unconstrained.
    pub state: Option<&'a GrammarState>,
    /// `[last confirmed token, draft_1, .., draft_K]`: one logits row each.
    /// The confirmed token is already committed to the grammar; the drafts are
    /// proposals.
    pub tokens: &'a [u32],
}

type StateGuard<'a> = std::sync::MutexGuard<'a, GrammarSession>;

/// Lock every constrained request's session, rejecting aliased sessions: two
/// rows of one live request would otherwise deadlock or double-advance it.
fn lock_states<'a>(
    states: impl Iterator<Item = Option<&'a GrammarState>>,
) -> Result<Vec<Option<StateGuard<'a>>>> {
    let mut identities = std::collections::HashSet::new();
    states
        .map(|state| {
            state
                .map(|state| {
                    ensure!(
                        identities.insert(std::sync::Arc::as_ptr(state)),
                        "each live request must own an independent grammar session"
                    );
                    state
                        .lock()
                        .map_err(|_| anyhow::anyhow!("grammar state poisoned"))
                })
                .transpose()
        })
        .collect()
}

/// Speculative verify: mask every row of every constrained span in place,
/// before any selection. Row `j` of a span is constrained by the grammar state
/// after the span's first `j` drafts, so one request contributes up to `K + 1`
/// different masks. Selection then runs unchanged on the masked logits, and a
/// draft the grammar refuses can never equal a masked selection.
///
/// Parser failures are recorded on the affected request only. Each successful
/// constrained session has an open speculation: the caller must
/// finish with [`settle_verify_request_grammar`] (emitted tokens) or
/// [`abort_verify_request_grammar`] (the step failed). On error here, every
/// speculation this call opened is already closed.
pub fn mask_verify_request_grammar(
    ctx: &DeviceContext,
    logits: &mut HiddenStates,
    spans: &[VerifySpan<'_>],
    guided: &mut Option<GuidedSampleScratch>,
    sample: &crate::SampleScratch,
) -> Result<()> {
    if spans.iter().all(|span| span.state.is_none()) {
        return Ok(());
    }
    ensure!(
        spans.iter().all(|span| !span.tokens.is_empty()),
        "verify span without a confirmed token"
    );
    let total_rows: usize = spans.iter().map(|span| span.tokens.len()).sum();
    ensure!(
        total_rows <= logits.seq_len,
        "verify spans cover {total_rows} rows but logits hold {}",
        logits.seq_len
    );
    let mut guards = lock_states(spans.iter().map(|span| span.state))?;
    let vocab = guards
        .iter()
        .flatten()
        .next()
        .expect("a constrained span exists")
        .vocab_size();
    ensure!(
        vocab == sample.selection_width,
        "grammar tokenizer vocabulary {vocab} differs from model selection width {}",
        sample.selection_width
    );
    if guided.as_ref().is_none_or(|g| g.max_rows < total_rows) {
        *guided = Some(GuidedSampleScratch::new(
            ctx,
            vocab,
            total_rows.max(sample.max_rows()),
        )?);
    }
    for (guard, span) in guards.iter_mut().zip(spans) {
        if let Some(guard) = guard
            && let Err(error) = guard.speculate(&span.tokens[1..])
        {
            let _ = guard.abort_speculation();
            guard.failure = Some(format!("{error:#}"));
        }
    }
    let mut rows = Vec::with_capacity(total_rows);
    for (guard, span) in guards.iter().zip(spans) {
        let masks = guard
            .as_ref()
            .map_or(&[][..], |guard| guard.speculation_masks());
        rows.extend(masks.iter().map(Some));
        // Rows past the chain are unreachable (their draft was refused).
        rows.resize(rows.len() + span.tokens.len() - masks.len(), None);
    }
    let applied = guided
        .as_mut()
        .expect("grammar scratch allocated")
        .mask_rows(ctx, logits, &rows);
    drop(rows); // releases the borrow of `guards`
    if applied.is_err() {
        for guard in guards.iter_mut().flatten() {
            let _ = guard.abort_speculation();
        }
    }
    applied
}

/// Close every open speculation by committing the tokens each request actually
/// emitted (`accepted[i]` for `states[i]`; unconstrained rows are ignored).
/// Check [`request_failure`] before publishing any span.
pub fn settle_verify_request_grammar(
    states: &[Option<&GrammarState>],
    accepted: &[&[u32]],
) -> Result<()> {
    ensure!(
        states.len() == accepted.len(),
        "grammar request/result count mismatch"
    );
    if states.iter().all(Option::is_none) {
        return Ok(());
    }
    let mut guards = lock_states(states.iter().copied())?;
    for (guard, accepted) in guards.iter_mut().zip(accepted) {
        if let Some(guard) = guard
            && guard.failure.is_none()
            && let Err(error) = guard.settle(accepted)
        {
            guard.failure = Some(format!("{error:#}"));
        }
    }
    Ok(())
}

/// Roll every open speculation back to its committed state (the verify step
/// failed before any token was emitted). Safe when none is open.
pub fn abort_verify_request_grammar(states: &[Option<&GrammarState>]) -> Result<()> {
    if states.iter().all(Option::is_none) {
        return Ok(());
    }
    let mut guards = lock_states(states.iter().copied())?;
    let mut outcome = Ok(());
    for guard in guards.iter_mut().flatten() {
        if let Err(error) = guard.abort_speculation() {
            outcome = outcome.and(Err(error));
        }
    }
    outcome
}

/// Rebuild session references after row compaction. `None` rows are unconstrained.
/// Selected tokens are committed exactly once. Only call this when each row's
/// token will be emitted; intermediate prefill chunks and speculative proposals
/// must not advance grammar state. Finished/cancelled requests must be removed.
#[allow(clippy::too_many_arguments)]
pub fn select_batch_guided(
    ctx: &DeviceContext,
    logits: &mut HiddenStates,
    params: &[&crate::SamplingParams],
    steps: &[u64],
    seed: u64,
    sessions: &mut [Option<&mut GrammarSession>],
    guided: &mut GuidedSampleScratch,
    sample: &mut crate::SampleScratch,
) -> Result<Vec<u32>> {
    ensure!(
        params.len() == sessions.len(),
        "guided sample row count mismatch"
    );
    ensure!(
        steps.len() == params.len(),
        "guided sample step count mismatch"
    );
    for session in sessions.iter().flatten() {
        ensure!(
            !session.is_finished(),
            "finished grammar request in live batch"
        );
    }
    if sessions.iter().any(Option::is_some) {
        guided.mask_logits(ctx, logits, sessions)?;
    }
    let tokens = crate::select_batch(ctx, logits, params, steps, seed, sample)?;
    for (session, &token) in sessions.iter_mut().zip(&tokens) {
        if let Some(session) = session {
            session.commit(token)?;
        }
    }
    Ok(tokens)
}

/// Production request adapter: lock request-owned states, reuse arenas, and
/// keep parser lifetime independent of CUDA graph buckets and row positions.
/// Check [`request_failure`] before publishing any selected token.
#[allow(clippy::too_many_arguments)]
pub fn select_batch_request_grammar<'a>(
    ctx: &DeviceContext,
    logits: &mut HiddenStates,
    params: &[&crate::SamplingParams],
    steps: &[u64],
    seed: u64,
    states: impl Iterator<Item = Option<&'a GrammarState>> + Clone,
    guided: &mut Option<GuidedSampleScratch>,
    sample: &mut crate::SampleScratch,
) -> Result<Vec<u32>> {
    // Keep the unconstrained path free of temporary session vectors.
    ensure!(
        params.len() == states.clone().count(),
        "grammar request/row count mismatch"
    );
    if states.clone().all(|state| state.is_none()) {
        return crate::select_batch(ctx, logits, params, steps, seed, sample);
    }
    let mut guards = lock_states(states)?;
    let vocab = guards
        .iter()
        .flatten()
        .next()
        .expect("a constrained row exists")
        .vocab_size();
    ensure!(
        vocab == sample.selection_width,
        "grammar tokenizer vocabulary {vocab} differs from model selection width {}",
        sample.selection_width
    );
    if guided.as_ref().is_none_or(|g| g.max_rows < params.len()) {
        *guided = Some(GuidedSampleScratch::new(ctx, vocab, sample.max_rows())?);
    }
    // Preserve the executor's row layout. A parser error leaves a placeholder
    // row whose output the scheduler discards; shared sampling errors still
    // fail the step.
    let rows: Vec<_> = guards
        .iter_mut()
        .map(|guard| guard.as_deref_mut().and_then(GrammarSession::request_mask))
        .collect();
    guided
        .as_mut()
        .expect("grammar scratch allocated")
        .mask_rows(ctx, logits, &rows)?;
    let tokens = crate::select_batch(ctx, logits, params, steps, seed, sample)?;
    for (guard, &token) in guards.iter_mut().zip(&tokens) {
        if let Some(guard) = guard
            && guard.failure.is_none()
            && let Err(error) = guard.commit(token)
        {
            guard.failure = Some(format!("{error:#}"));
        }
    }
    Ok(tokens)
}

/// Import the tokenizer before starting the scheduler. Request sessions are
/// independent clones of cached templates.
pub struct GrammarCompiler {
    engine: GrammarEngine,
}

impl GrammarCompiler {
    pub fn new(tokenizer: std::path::PathBuf, vocab: usize, eos: u32) -> Result<Self> {
        let engine = GrammarEngine::from_tokenizer_json(tokenizer, eos, 64)?;
        ensure!(
            engine.vocab_size() == vocab,
            "grammar tokenizer vocabulary differs from model logits"
        );
        Ok(Self { engine })
    }

    /// Only the primary EOS belongs to the parser. Secondary model stops
    /// cannot appear as ordinary tokens inside a raw grammar.
    #[must_use]
    pub fn with_secondary_eos(mut self, ids: &[u32]) -> Self {
        self.engine.secondary_eos = ids.into();
        self
    }

    pub fn eos_token(&self) -> u32 {
        self.engine.eos_token()
    }

    pub fn compile(&mut self, grammar: &Grammar) -> Result<GrammarState> {
        let mut session = self.engine.session(grammar)?;
        // Compilation can succeed even when the first row exceeds parser
        // limits. Reject before KV admission and reuse this mask on prefill.
        session.mask()?;
        Ok(std::sync::Arc::new(std::sync::Mutex::new(session)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_masks_keep_valid_alternatives_to_explicit_model_stops() -> Result<()> {
        let mut engine = GrammarEngine::from_token_bytes(
            &[b"a".to_vec(), b"b".to_vec(), Vec::new(), Vec::new()],
            2,
            0,
        )?;
        engine.secondary_eos = [3].into();
        let mut session = engine.session(&Grammar::Lark(
            r#"start: "a" ("b" | <[2]> "b" | <[3]> "b")"#.into(),
        ))?;
        let masks = session.speculate(&[0, 3])?;
        assert_eq!(masks.len(), 2);
        assert!(masks[1].is_allowed(1));
        assert!(!masks[1].is_allowed(2));
        assert!(!masks[1].is_allowed(3));
        session.settle(&[0, 1])?;
        session.commit(2)?;
        assert!(session.is_finished());
        Ok(())
    }

    #[test]
    fn reasoning_envelope_preserves_answer_schema_and_rejects_unknown_nodes() {
        let tag = serde_json::json!({"format":{"type":"sequence","elements":[
            {"type":"tag","begin":"","content":{"type":"any_text"},"end":"</think>"},
            {"type":"json_schema","json_schema":{"const":{"ok":true}}}
        ]}});
        let grammar = Grammar::StructuralTag(tag.to_string());
        let mut engine = GrammarEngine::from_token_bytes(
            &[
                b"x".to_vec(),
                b"</think>".to_vec(),
                b"{\"ok\":true}".to_vec(),
                Vec::new(),
            ],
            3,
            1,
        )
        .unwrap();
        let mut session = engine.session(&grammar).unwrap();
        for token in [0, 1, 2, 3] {
            session.commit(token).unwrap();
        }
        assert!(session.is_finished());
        assert!(
            engine
                .session(&Grammar::StructuralTag(
                    r#"{"format":{"type":"unknown"}}"#.into()
                ))
                .is_err()
        );
    }
}
