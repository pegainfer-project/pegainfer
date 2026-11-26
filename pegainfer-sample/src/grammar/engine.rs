//! CPU grammar compilation, request-local parsing, and packed batch masks.
//! Apply masks before temperature, top-k, top-p, min-p, or argmax; commit only
//! tokens actually emitted by the engine. Prompt tokens never enter this parser.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use llguidance::Matcher;
use llguidance::ParserFactory;
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::ApproximateTokEnv;
use llguidance::toktrie::SimpleVob;
use llguidance::toktrie::TokEnv;
use llguidance::toktrie::TokRxInfo;
use llguidance::toktrie::TokTrie;
use rayon::prelude::*;
use serde_json::Value;

use super::Grammar;

fn compile(grammar: &Grammar) -> Result<TopLevelGrammar> {
    Ok(match grammar {
        Grammar::JsonSchema(Value::String(s)) => {
            TopLevelGrammar::from_json_schema(serde_json::from_str(s)?)
        }
        Grammar::JsonSchema(schema) => TopLevelGrammar::from_json_schema(schema.clone()),
        Grammar::JsonObject => {
            TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"}))
        }
        Grammar::Regex(rx) => TopLevelGrammar::from_regex(rx),
        Grammar::StructuralTag(tag) => {
            return compile(&super::structural::structural_grammar(tag)?);
        }
        Grammar::Lark(lark) => {
            ensure!(!lark.trim().is_empty(), "empty Lark grammar");
            TopLevelGrammar::from_lark(lark.clone())
        }
        Grammar::Choice(choices) => {
            ensure!(!choices.is_empty(), "empty grammar choices");
            let literals = choices
                .iter()
                .map(serde_json::to_string)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            TopLevelGrammar::from_lark(format!("start: {}", literals.join(" | ")))
        }
    })
}
/// One per tokenizer. A bounded LRU holds compiled, unconsumed parser templates;
/// every new request gets independent parser state. No CUDA dependency.
pub struct GrammarEngine {
    factory: ParserFactory,
    cache: VecDeque<(String, Matcher)>,
    cache_capacity: usize,
    vocab: usize,
    eos: u32,
}

impl GrammarEngine {
    pub fn new(env: &TokEnv, cache_capacity: usize) -> Result<Self> {
        let vocab = env.tok_trie().vocab_size();
        let eos = env.eos_token();
        let mut factory = ParserFactory::new_simple(env)?;
        factory.quiet();
        Ok(Self {
            factory,
            cache: VecDeque::new(),
            cache_capacity,
            vocab,
            eos,
        })
    }

    /// Import token bytes directly, preserving byte-level BPE and split UTF-8.
    /// EOS must be supplied by the model; do not guess it from added-token names.
    /// Greedy retokenization is safe here because the serving Matcher interface
    /// does not splice/force tokens or backtrack the engine's KV state.
    pub fn from_tokenizer_json(
        path: impl AsRef<Path>,
        eos: u32,
        cache_capacity: usize,
    ) -> Result<Self> {
        let json: Value = serde_json::from_slice(&std::fs::read(path.as_ref())?)?;
        let bytes = llguidance::token_bytes_from_tokenizer_json(&json)?;
        Self::from_token_bytes(&bytes, eos, cache_capacity)
    }

    pub fn from_token_bytes(bytes: &[Vec<u8>], eos: u32, cache_capacity: usize) -> Result<Self> {
        ensure!(
            !bytes.is_empty() && (eos as usize) < bytes.len(),
            "EOS outside tokenizer vocabulary"
        );
        let info = TokRxInfo::new(u32::try_from(bytes.len())?, eos);
        let trie = TokTrie::from(&info, bytes);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        Self::new(&env, cache_capacity)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }
    pub fn eos_token(&self) -> u32 {
        self.eos
    }
    pub fn cached_grammars(&self) -> usize {
        self.cache.len()
    }

    pub fn session(&mut self, grammar: &Grammar) -> Result<GrammarSession> {
        let key = serde_json::to_string(grammar)?;
        let matcher = if let Some(pos) = self.cache.iter().position(|(k, _)| *k == key) {
            let entry = self.cache.remove(pos).expect("cache position exists");
            let matcher = entry.1.deep_clone();
            self.cache.push_back(entry);
            matcher
        } else {
            let matcher = Matcher::new(self.factory.create_parser(compile(grammar)?));
            if let Some(error) = matcher.get_error() {
                bail!("grammar compilation failed: {error}");
            }
            if self.cache_capacity > 0 {
                if self.cache.len() == self.cache_capacity {
                    self.cache.pop_front();
                }
                self.cache.push_back((key, matcher.deep_clone()));
            }
            matcher
        };
        Ok(GrammarSession {
            matcher,
            mask: None,
            vocab: self.vocab,
            eos: self.eos,
            finished: false,
            speculation: None,
        })
    }
}

/// Owned by a request, never by a batch slot. Drop on cancel/error/retirement.
pub struct GrammarSession {
    matcher: Matcher,
    mask: Option<SimpleVob>,
    vocab: usize,
    eos: u32,
    finished: bool,
    speculation: Option<Speculation>,
}

/// An open speculative walk: draft tokens the matcher has consumed beyond the
/// committed state, and the token mask at every chain position.
struct Speculation {
    /// Drafts the matcher consumed, in order. `drafts.len()` is the rollback
    /// distance back to the committed state.
    drafts: Vec<u32>,
    /// `masks[j]` is the mask after the committed state plus `drafts[..j]`;
    /// always `drafts.len() + 1` entries.
    masks: Vec<SimpleVob>,
}

impl GrammarSession {
    /// Repeated calls before commit reuse the same mask. Bit i allows token i.
    pub fn mask(&mut self) -> Result<&SimpleVob> {
        ensure!(
            self.speculation.is_none(),
            "grammar session has an open speculation; settle it first"
        );
        if self.mask.is_none() {
            let mask = self.matcher.compute_mask_or_eos()?;
            ensure!(
                mask.len() == self.vocab && mask.num_set() > 0,
                "grammar returned an empty or malformed token mask"
            );
            self.mask = Some(mask);
        }
        Ok(self.mask.as_ref().expect("mask computed"))
    }

    pub fn commit(&mut self, token: u32) -> Result<()> {
        ensure!(!self.is_finished(), "grammar session already finished");
        ensure!(
            (token as usize) < self.vocab,
            "token {token} outside grammar vocabulary"
        );
        ensure!(
            self.mask()?.is_allowed(token),
            "token {token} violates grammar"
        );
        // Matcher can stop as soon as a complete literal is recognized. The
        // engine still samples its EOS-only mask to end the request normally.
        if !(token == self.eos && self.matcher.is_stopped()) {
            self.matcher.consume_token(token)?;
        }
        self.finished = token == self.eos;
        self.mask = None;
        Ok(())
    }

    /// Open a speculative walk for a verify span. `drafts` are the proposed
    /// tokens after the last committed one. The matcher consumes them in order
    /// while each is allowed by the mask at its position, recording a mask per
    /// position, and stops at the first draft the grammar refuses (or at EOS,
    /// which ends any chain). Returns `n + 1` masks for `n` consumed drafts:
    /// `masks[j]` constrains the token the target selects after `drafts[..j]`.
    ///
    /// Positions past the returned masks are unreachable: the refused draft can
    /// never equal a masked selection, so the span's accepted prefix ends
    /// before them. The session is left advanced and must be closed with
    /// [`Self::settle`] or [`Self::abort_speculation`] before any other use.
    pub fn speculate(&mut self, drafts: &[u32]) -> Result<&[SimpleVob]> {
        ensure!(
            self.speculation.is_none(),
            "grammar session already has an open speculation"
        );
        ensure!(!self.is_finished(), "grammar session already finished");
        let mut masks = vec![self.mask()?.clone()];
        let mut consumed = Vec::new();
        if let Err(error) = self.walk_drafts(drafts, &mut masks, &mut consumed) {
            // Leave the committed state untouched on failure.
            let _ = self.matcher.rollback(consumed.len());
            self.mask = None;
            return Err(error);
        }
        // The matcher moved past the committed state: its cached mask is stale.
        self.mask = None;
        let speculation = self.speculation.insert(Speculation {
            drafts: consumed,
            masks,
        });
        Ok(&speculation.masks)
    }

    fn walk_drafts(
        &mut self,
        drafts: &[u32],
        masks: &mut Vec<SimpleVob>,
        consumed: &mut Vec<u32>,
    ) -> Result<()> {
        for &draft in drafts {
            let allowed = draft != self.eos
                && (draft as usize) < self.vocab
                && masks.last().is_some_and(|mask| mask.is_allowed(draft));
            if !allowed {
                break;
            }
            self.matcher.consume_token(draft)?;
            consumed.push(draft);
            let mask = self.matcher.compute_mask_or_eos()?;
            ensure!(
                mask.len() == self.vocab && mask.num_set() > 0,
                "grammar returned an empty or malformed token mask"
            );
            masks.push(mask);
        }
        Ok(())
    }

    /// Close a speculation by committing the tokens the engine actually
    /// emitted for the span (accepted drafts followed by the target's own
    /// token, possibly truncated after a terminal token). Equivalent to having
    /// committed them one at a time, but reuses the chain's masks.
    pub fn settle(&mut self, accepted: &[u32]) -> Result<()> {
        let speculation = self
            .speculation
            .take()
            .context("grammar session has no open speculation")?;
        self.matcher.rollback(speculation.drafts.len())?;
        self.mask = None;
        let Speculation { drafts, masks } = speculation;
        let mut chain = masks.into_iter();
        let mut on_chain = true;
        for (position, &token) in accepted.iter().enumerate() {
            // The chain's mask applies only while every earlier emitted token
            // equals the draft that was walked at its position.
            if on_chain && let Some(mask) = chain.next() {
                self.mask = Some(mask);
            }
            self.commit(token)?;
            on_chain = on_chain && drafts.get(position) == Some(&token);
        }
        Ok(())
    }

    /// Discard an open speculation, restoring the committed state. A no-op
    /// when none is open.
    pub fn abort_speculation(&mut self) -> Result<()> {
        if let Some(speculation) = self.speculation.take() {
            self.matcher.rollback(speculation.drafts.len())?;
            self.mask = None;
        }
        Ok(())
    }

    pub fn has_open_speculation(&self) -> bool {
        self.speculation.is_some()
    }

    /// Chain masks of the open speculation (`drafts consumed + 1` entries), or
    /// empty when none is open.
    pub fn speculation_masks(&self) -> &[SimpleVob] {
        self.speculation
            .as_ref()
            .map_or(&[][..], |speculation| &speculation.masks)
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }
    pub fn is_accepting(&mut self) -> Result<bool> {
        self.matcher.is_accepting()
    }
    pub fn eos_token(&self) -> u32 {
        self.eos
    }
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn mask_logits(&mut self, logits: &mut [f32]) -> Result<()> {
        ensure!(
            logits.len() >= self.vocab,
            "logits narrower than grammar vocabulary"
        );
        let vocab = self.vocab;
        apply_mask(logits, vocab, self.mask()?.as_slice())
    }
}

/// Word-wise CPU path: skip fully allowed words, fill fully denied words,
/// inspect only mixed words. Aligned GEMM padding is always denied.
pub fn apply_mask(logits: &mut [f32], vocab: usize, words: &[u32]) -> Result<()> {
    ensure!(
        vocab > 0 && logits.len() >= vocab && words.len() == vocab.div_ceil(32),
        "invalid mask/logits shape"
    );
    for (chunk, &word) in logits[..vocab].chunks_mut(32).zip(words) {
        if word == u32::MAX {
            continue;
        }
        if word == 0 {
            chunk.fill(f32::NEG_INFINITY);
            continue;
        }
        for (bit, value) in chunk.iter_mut().enumerate() {
            if word & (1 << bit) == 0 {
                *value = f32::NEG_INFINITY;
            }
        }
    }
    logits[vocab..].fill(f32::NEG_INFINITY);
    Ok(())
}

/// Reusable packed row-major mask arena. `None` rows are unconstrained;
/// explicit session references follow scheduler compaction/reordering.
/// One private bounded worker pool avoids per-token thread creation and avoids
/// changing the process-wide Rayon configuration. One worker runs serially.
pub struct BatchMasker {
    vocab: usize,
    words: Vec<u32>,
    pool: Option<rayon::ThreadPool>,
    rows: usize,
}

impl BatchMasker {
    pub fn new(vocab: usize, capacity: usize, workers: usize) -> Result<Self> {
        ensure!(
            vocab > 0 && workers > 0,
            "vocab and workers must be positive"
        );
        let size = capacity
            .checked_mul(vocab.div_ceil(32))
            .context("mask capacity overflow")?;
        let pool = if workers > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()?,
            )
        } else {
            None
        };
        Ok(Self {
            vocab,
            words: Vec::with_capacity(size),
            pool,
            rows: 0,
        })
    }

    pub fn compute(&mut self, sessions: &mut [Option<&mut GrammarSession>]) -> Result<&[u32]> {
        self.rows = 0; // A failed computation must never expose a previous batch.
        for session in sessions.iter().flatten() {
            ensure!(
                session.vocab_size() == self.vocab,
                "mixed grammar vocabularies"
            );
        }
        let stride = self.vocab.div_ceil(32);
        let size = sessions
            .len()
            .checked_mul(stride)
            .context("mask batch overflow")?;
        self.words.resize(size, 0);
        let vocab = self.vocab;
        let compute_row =
            |(row, session): (&mut [u32], &mut Option<&mut GrammarSession>)| -> Result<()> {
                if let Some(session) = session {
                    row.copy_from_slice(session.mask()?.as_slice());
                } else {
                    row.fill(u32::MAX);
                }
                if !vocab.is_multiple_of(32) {
                    row[stride - 1] &= (1u32 << (vocab % 32)) - 1;
                }
                Ok(())
            };
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.words
                    .par_chunks_mut(stride)
                    .zip(sessions.par_iter_mut())
                    .try_for_each(compute_row)
            })?;
        } else {
            self.words
                .chunks_mut(stride)
                .zip(sessions.iter_mut())
                .try_for_each(compute_row)?;
        }
        self.rows = sessions.len();
        Ok(&self.words)
    }

    /// Pack explicit per-row masks (speculative chains, where several rows
    /// belong to one request). `Some` rows copy that mask; `None` rows are
    /// unconstrained. Row order is the logits row order.
    pub fn compute_rows(&mut self, rows: &[Option<&SimpleVob>]) -> Result<&[u32]> {
        self.rows = 0; // A failed computation must never expose a previous batch.
        let stride = self.vocab.div_ceil(32);
        let size = rows
            .len()
            .checked_mul(stride)
            .context("mask batch overflow")?;
        self.words.resize(size, 0);
        let vocab = self.vocab;
        for (row, source) in self.words.chunks_mut(stride).zip(rows) {
            match source {
                Some(mask) => {
                    ensure!(mask.len() == vocab, "mixed grammar vocabularies");
                    row.copy_from_slice(mask.as_slice());
                }
                None => row.fill(u32::MAX),
            }
            if !vocab.is_multiple_of(32) {
                row[stride - 1] &= (1u32 << (vocab % 32)) - 1;
            }
        }
        self.rows = rows.len();
        Ok(&self.words)
    }

    pub fn words(&self) -> &[u32] {
        &self.words[..self.rows * self.words_per_row()]
    }
    pub fn words_per_row(&self) -> usize {
        self.vocab.div_ceil(32)
    }
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn mask_logits(&self, logits: &mut [f32], row_stride: usize) -> Result<()> {
        ensure!(
            row_stride >= self.vocab
                && logits.len()
                    == self
                        .rows
                        .checked_mul(row_stride)
                        .context("logits size overflow")?,
            "invalid batch logits shape"
        );
        for (row, mask) in logits
            .chunks_mut(row_stride)
            .zip(self.words().chunks(self.words_per_row()))
        {
            apply_mask(row, self.vocab, mask)?;
        }
        Ok(())
    }
}
