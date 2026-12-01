//! Grammar masks are computed on CPU and applied before the shared sampler.
mod engine;
mod structural;

pub use engine::BatchMasker;
pub use engine::GrammarEngine;
pub use engine::GrammarSession;
pub use engine::apply_mask;
pub use pegainfer_frontend::sampler::GrammarConstraint as Grammar;
pub type GrammarState = std::sync::Arc<std::sync::Mutex<GrammarSession>>;

use anyhow::Result;
use anyhow::ensure;
use llguidance::toktrie::SimpleVob;
use pegainfer_kernels::ops::GrammarMaskScratch;
use pegainfer_kernels::tensor::DeviceContext;
use pegainfer_kernels::tensor::HiddenStates;

/// Request parsers live with the scheduler; this scratch holds only arenas.
pub struct GuidedSampleScratch {
    cpu: BatchMasker,
    gpu: GrammarMaskScratch,
    max_rows: usize,
}

impl GuidedSampleScratch {
    pub fn new(ctx: &DeviceContext, vocab: usize, max_rows: usize, workers: usize) -> Result<Self> {
        Ok(Self {
            cpu: BatchMasker::new(vocab, max_rows, workers)?,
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
        let started = std::time::Instant::now();
        let masks = self.cpu.compute(sessions)?;
        if profile_enabled() {
            log::info!(
                "grammar_cpu rows={} mask_ms={:.6}",
                sessions.len(),
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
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
/// Leaves each constrained session with an open speculation: the caller must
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
            1,
        )?);
    }
    for (index, span) in spans.iter().enumerate() {
        let Some(guard) = guards[index].as_mut() else {
            continue;
        };
        if let Err(error) = guard.speculate(&span.tokens[1..]) {
            for guard in guards[..index].iter_mut().flatten() {
                let _ = guard.abort_speculation();
            }
            return Err(error);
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
    let mut outcome = Ok(());
    for (guard, accepted) in guards.iter_mut().zip(accepted) {
        if let Some(guard) = guard {
            // Keep settling the rest after a failure: every session must leave
            // speculation, and the first error is what the caller sees.
            if let Err(error) = guard.settle(accepted) {
                let _ = guard.abort_speculation();
                outcome = outcome.and(Err(error));
            }
        }
    }
    outcome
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

/// Single-request PoC (`n=1`) and mixed batches use the same path. `None` rows
/// are unconstrained. Rebuild the session-reference list after row compaction.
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
    let started = std::time::Instant::now();
    let tokens = crate::select_batch(ctx, logits, params, steps, seed, sample)?;
    if profile_enabled() {
        log::info!(
            "grammar_sample rows={} sample_wall_ms={:.6}",
            sessions.len(),
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    for (session, &token) in sessions.iter_mut().zip(&tokens) {
        if let Some(session) = session {
            session.commit(token)?;
        }
    }
    Ok(tokens)
}

/// Production request adapter: lock request-owned states, reuse arenas, and
/// keep parser lifetime independent of CUDA graph buckets and row positions.
#[allow(clippy::too_many_arguments)]
pub fn select_batch_request_grammar(
    ctx: &DeviceContext,
    logits: &mut HiddenStates,
    params: &[&crate::SamplingParams],
    steps: &[u64],
    seed: u64,
    states: &[Option<GrammarState>],
    guided: &mut Option<GuidedSampleScratch>,
    sample: &mut crate::SampleScratch,
) -> Result<Vec<u32>> {
    ensure!(
        params.len() == states.len(),
        "grammar request/row count mismatch"
    );
    if states.iter().all(Option::is_none) {
        return crate::select_batch(ctx, logits, params, steps, seed, sample);
    }
    let mut identities = std::collections::HashSet::new();
    for state in states.iter().flatten() {
        ensure!(
            identities.insert(std::sync::Arc::as_ptr(state)),
            "each live request must own an independent grammar session"
        );
    }
    let mut guards = states
        .iter()
        .map(|state| {
            state
                .as_ref()
                .map(|state| {
                    state
                        .lock()
                        .map_err(|_| anyhow::anyhow!("grammar state poisoned"))
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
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
        *guided = Some(GuidedSampleScratch::new(ctx, vocab, sample.max_rows(), 1)?);
    }
    let mut sessions: Vec<_> = guards
        .iter_mut()
        .map(|guard| guard.as_mut().map(|g| &mut **g))
        .collect();
    select_batch_guided(
        ctx,
        logits,
        params,
        steps,
        seed,
        &mut sessions,
        guided.as_mut().expect("grammar scratch allocated"),
        sample,
    )
}

fn profile_enabled() -> bool {
    static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROFILE.get_or_init(|| std::env::var("PEGAINFER_GRAMMAR_PROFILE").is_ok_and(|v| v == "1"))
}

/// Lazy tokenizer import and bounded compiled-template cache, owned per engine.
/// Ordinary serving never allocates a tokenizer trie. Request sessions are
/// independent and are released by the scheduler on cancellation/retirement.
pub struct GrammarCompiler {
    tokenizer: std::path::PathBuf,
    vocab: usize,
    eos: u32,
    engine: Option<GrammarEngine>,
}

impl GrammarCompiler {
    pub fn new(tokenizer: std::path::PathBuf, vocab: usize, eos: u32) -> Self {
        Self {
            tokenizer,
            vocab,
            eos,
            engine: None,
        }
    }

    pub fn eos_token(&self) -> u32 {
        self.eos
    }

    pub fn compile(&mut self, grammar: &Grammar) -> Result<GrammarState> {
        let started = std::time::Instant::now();
        let cold = self.engine.is_none();
        if cold {
            let engine = GrammarEngine::from_tokenizer_json(&self.tokenizer, self.eos, 64)?;
            ensure!(
                engine.vocab_size() == self.vocab,
                "grammar tokenizer vocabulary differs from model logits"
            );
            self.engine = Some(engine);
        }
        if profile_enabled() {
            log::info!(
                "grammar_compile cold={cold} tokenizer_ms={:.6}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let started = std::time::Instant::now();
        let session = self
            .engine
            .as_mut()
            .expect("grammar compiler initialized")
            .session(grammar)?;
        if profile_enabled() {
            log::info!(
                "grammar_compile session_ms={:.6}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(std::sync::Arc::new(std::sync::Mutex::new(session)))
    }
}
