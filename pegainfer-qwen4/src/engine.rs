//! Serving: one scheduler over the model split across every visible card. A
//! running sequence holds one slot (its K/V, GDN state and n-gram rows on
//! every card). One prompt prefills at a time, at most [`PREFILL_CHUNK`] tokens
//! of it per step, with its first token picked from the last row; each step
//! then decodes every running slot as one batch. A request whose prompt and
//! completion could pass [`MAX_TOKENS`] is refused.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::bail;
use cudarc::driver::CudaContext;
use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::EngineInfo;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::PromptEcho;
use pegainfer_frontend::engine::QueuedRequest;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestFeatures;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::Scheduler;
use pegainfer_frontend::engine::SchedulerMetrics;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::TokenLogprob;
use pegainfer_frontend::engine::spawn_scheduler;
use pegainfer_frontend::sampler::SamplingParams;

use crate::model::split::Output;
use crate::model::split::PromptScore;
use crate::model::split::Readout;
use crate::model::split::Sampling;
use crate::model::split::SplitModel;
use crate::weights::Geometry;
use crate::weights::load_config;

/// Sequences decoded together.
const SLOTS: usize = 8;

/// Prompt and completion tokens one sequence may reach, well under the
/// checkpoint's 262144 positions: every slot reserves K/V for this many.
const MAX_TOKENS: usize = 32768;

/// Prompt tokens prefilled per step, which bounds the activation memory on
/// every card and how long a prompt holds up the running sequences. A multiple
/// of the 64 tokens the GDN prefill groups its rows by, so a chunked prompt
/// keeps the groups of a whole one.
const PREFILL_CHUNK: usize = 2048;

/// The prompt being prefilled. Its slot stays out of the decode batch until
/// the first token is picked.
struct Prefill {
    id: RequestId,
    request: Request,
    slot: usize,
    /// Prompt tokens computed so far.
    done: usize,
    /// The logprob of every prompt token scored so far, when the request asked;
    /// the first token has none.
    scores: Vec<Option<TokenLogprob>>,
}

struct Running {
    id: RequestId,
    params: SamplingParams,
    stop: StopPolicy,
    max_tokens: usize,
    /// Top logprobs to report with each token, when the request asked.
    logprobs: Option<usize>,
    /// Tokens picked so far; the last one is the next step's input.
    produced: usize,
    last: u32,
}

pub struct Qwen4Scheduler {
    model: SplitModel,
    eos: Vec<u32>,
    /// Prompt and completion tokens one sequence may reach.
    limit: usize,
    slots: Vec<Option<Running>>,
    prefill: Option<Prefill>,
    waiting: VecDeque<QueuedRequest>,
    /// Sampler calls so far, mixed into each call's seed.
    calls: u64,
}

impl Qwen4Scheduler {
    fn next_seed(&mut self) -> u64 {
        self.calls = self.calls.wrapping_add(1);
        self.calls.rotate_left(17)
    }

    /// Why this engine cannot serve `request`, if it cannot.
    fn refusal(&self, request: &Request) -> Option<RejectReason> {
        let unsupported = |feature: &str| {
            Some(RejectReason::Unsupported {
                feature: feature.to_string(),
            })
        };
        if request.prompt_tokens.is_empty() {
            return unsupported("an empty prompt");
        }
        if request.lora_adapter.is_some() {
            return unsupported("LoRA adapters");
        }
        if request.prompt_tokens.len() + request.max_tokens > self.limit {
            return Some(RejectReason::ContextLength {
                prompt_tokens: request.prompt_tokens.len(),
                max_tokens: request.max_tokens,
                limit: self.limit,
            });
        }
        None
    }

    /// Record the token picked for `slot`'s sequence, with its logprob when the
    /// request asked, and free the slot when the sequence stops.
    fn emit(
        &mut self,
        ledger: &mut RequestLedger,
        slot: usize,
        token: u32,
        logprob: Option<TokenLogprob>,
    ) {
        let running = self.slots[slot].as_mut().expect("a running slot");
        match logprob {
            Some(logprob) => ledger.push_tokens(running.id, &[token], &[Some(logprob)]),
            None => ledger.push_tokens(running.id, &[token], &[]),
        }
        running.produced += 1;
        running.last = token;
        let eos = &self.eos;
        let finish = match running.stop.classify(token, |id| eos.contains(&id)) {
            Some(cause) => Some((FinishReason::Stop, Some(cause))),
            None if running.produced >= running.max_tokens => Some((FinishReason::Length, None)),
            None => None,
        };
        if let Some((reason, cause)) = finish {
            ledger.finish_with_cause(running.id, reason, cause);
            self.slots[slot] = None;
        }
    }

    /// Admit the first waiting request that can run into a free slot, unless a
    /// prompt is still being prefilled.
    fn admit(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        if self.prefill.is_some() {
            return Ok(());
        }
        let Some(slot) = self.slots.iter().position(Option::is_none) else {
            return Ok(());
        };
        while let Some(QueuedRequest { id, request }) = self.waiting.pop_front() {
            if ledger.is_aborted(id) {
                ledger.retire(id);
                continue;
            }
            if let Some(reason) = self.refusal(&request) {
                ledger.reject(id, reason);
                continue;
            }
            ledger.admit(id);
            if request.max_tokens == 0 {
                ledger.finish(id, FinishReason::Length);
                continue;
            }
            self.model.reset(slot)?;
            self.prefill = Some(Prefill {
                id,
                request,
                slot,
                done: 0,
                scores: vec![None],
            });
            return Ok(());
        }
        Ok(())
    }

    /// The next chunk of the prompt being prefilled. The last one picks the
    /// first token and moves the sequence into the decode batch.
    fn prefill(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let Some(mut prefill) = self.prefill.take() else {
            return Ok(());
        };
        let request = &prefill.request;
        let tokens = &request.prompt_tokens;
        let end = tokens.len().min(prefill.done + PREFILL_CHUNK);
        let last = end == tokens.len();
        let score = request.prompt_logprobs.map(|top_k| PromptScore {
            targets: tokens[prefill.done + 1..tokens.len().min(end + 1)].to_vec(),
            top_k,
        });
        let pick = last.then(|| Sampling {
            params: vec![request.params],
            steps: vec![0],
            seed: self.next_seed(),
            logprobs: vec![request.logprobs],
        });
        let Output::Tokens {
            ids,
            logprobs,
            prompt,
        } = self.model.prefill(
            prefill.slot,
            &tokens[prefill.done..end],
            Readout::Tokens { score, pick },
        )?
        else {
            bail!("the cards handed back a stream for a prompt");
        };
        prefill.scores.extend(prompt.into_iter().map(Some));
        prefill.done = end;
        if !last {
            self.prefill = Some(prefill);
            return Ok(());
        }
        let Prefill {
            id,
            request,
            slot,
            scores,
            ..
        } = prefill;
        if request.prompt_logprobs.is_some() {
            ledger.echo_prompt(
                id,
                PromptEcho {
                    ids: request.prompt_tokens,
                    logprobs: scores,
                },
            );
        }
        self.slots[slot] = Some(Running {
            id,
            params: request.params,
            stop: request.stop_policy,
            max_tokens: request.max_tokens,
            logprobs: request.logprobs,
            produced: 0,
            last: 0,
        });
        let token = *ids.first().context("a token per prompt")?;
        let logprob = logprobs.into_iter().next().flatten();
        self.emit(ledger, slot, token, logprob);
        Ok(())
    }

    /// One token for every running slot, as one batch.
    fn decode(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        let slots: Vec<usize> = (0..self.slots.len())
            .filter(|&slot| self.slots[slot].is_some())
            .collect();
        if slots.is_empty() {
            return Ok(());
        }
        let running = || {
            slots
                .iter()
                .map(|&slot| self.slots[slot].as_ref().expect("running"))
        };
        let ids: Vec<u32> = running().map(|r| r.last).collect();
        let params: Vec<SamplingParams> = running().map(|r| r.params).collect();
        let steps: Vec<u64> = running().map(|r| r.produced as u64).collect();
        let logprobs: Vec<Option<usize>> = running().map(|r| r.logprobs).collect();
        let sampling = Sampling {
            params,
            steps,
            seed: self.next_seed(),
            logprobs,
        };
        let readout = Readout::Tokens {
            score: None,
            pick: Some(sampling),
        };
        let Output::Tokens { ids, logprobs, .. } = self.model.decode(&slots, &ids, readout)? else {
            bail!("the cards handed back a stream for a decode step");
        };
        for ((&slot, token), logprob) in slots.iter().zip(ids).zip(logprobs) {
            self.emit(ledger, slot, token, logprob);
        }
        Ok(())
    }
}

impl Scheduler for Qwen4Scheduler {
    fn submit(&mut self, request: QueuedRequest) {
        self.waiting.push_back(request);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        for slot in &mut self.slots {
            if let Some(running) = slot.take_if(|running| ledger.is_aborted(running.id)) {
                ledger.retire(running.id);
            }
        }
        if let Some(prefill) = self.prefill.take_if(|p| ledger.is_aborted(p.id)) {
            ledger.retire(prefill.id);
        }
        self.admit(ledger)?;
        self.prefill(ledger)?;
        self.decode(ledger)
    }

    fn metrics(&self) -> SchedulerMetrics {
        let running = self.slots.iter().flatten().count() + usize::from(self.prefill.is_some());
        SchedulerMetrics {
            num_running_reqs: running as u64,
            num_waiting_reqs: self.waiting.len() as u64,
            ..SchedulerMetrics::default()
        }
    }
}

/// Load every layer across every visible card and start the scheduler.
pub fn launch(model_path: &Path) -> Result<Engine> {
    let config = load_config(model_path)?;
    let g = Geometry::from_config(&config);
    let cards = CudaContext::device_count().context("counting the visible cards")?;
    let devices: Vec<usize> = (0..usize::try_from(cards)?).collect();
    let layers: Vec<usize> = (0..config.layer_kinds.len()).collect();
    log::info!(
        "qwen4: {} layers over {} cards, {SLOTS} slots of {MAX_TOKENS} tokens",
        layers.len(),
        devices.len()
    );
    let model = SplitModel::load(model_path, &devices, &layers, SLOTS, MAX_TOKENS)?;
    let eos = pegainfer_frontend::eos::eos_token_ids(model_path, g.vocab)?;
    let scheduler = Qwen4Scheduler {
        model,
        eos,
        limit: MAX_TOKENS,
        slots: (0..SLOTS).map(|_| None).collect(),
        prefill: None,
        waiting: VecDeque::new(),
        calls: 0,
    };
    Ok(Engine::new(
        vec![spawn_scheduler("qwen4-scheduler", scheduler)],
        EngineInfo {
            kv_capacity: None,
            servable_len: Some(u32::try_from(MAX_TOKENS)?),
            features: RequestFeatures {
                kv_transfer: false,
                ..RequestFeatures::ALL
            },
            max_num_seqs: None,
        },
        None,
    ))
}
