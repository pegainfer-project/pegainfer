//! The vLLM EngineCore bridge for step-driven engines.
//!
//! Where the legacy bridge re-folds a per-token event stream into burst
//! outputs, this one translates each [`StepOutputs`] message 1:1 into one
//! `EngineCoreOutputs`: the scheduler already batched the step, and each
//! [`RequestUpdate`] is already the per-request fold. Wall-clock timestamps
//! for the wire are rendered from the contract's monotonic `Instant`s against
//! a per-bridge anchor.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use fastrace::Span;
use fastrace::collector::SpanContext;
use log::info;
use log::warn;
use tokio_util::sync::CancellationToken;
use vllm_engine_core_client::protocol::logprobs::Logprobs;
use vllm_engine_core_client::protocol::logprobs::MaybeWireLogprobs;
use vllm_engine_core_client::protocol::logprobs::PositionLogprobs;
use vllm_engine_core_client::protocol::output::EngineCoreEvent;
use vllm_engine_core_client::protocol::output::EngineCoreEventType;
use vllm_engine_core_client::protocol::output::EngineCoreFinishReason;
use vllm_engine_core_client::protocol::output::EngineCoreOutput;
use vllm_engine_core_client::protocol::output::RequestBatchOutputs;
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::request::EngineCoreRequestType;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::protocol::stats::SchedulerStats;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::UtilityCallId;
use zeromq::ZmqMessage;
use zeromq::prelude::SocketRecv;

use super::BridgeLink;
use super::StatsTracker;
use super::connect_link;
use super::engine_admission_message;
use super::engine_output;
use super::is_add_request;
use super::now_secs_f64;
use super::rejection;
use super::send_outputs;
use super::send_refusal;
use super::send_utility_response;
use super::stop_sentinel_id;
use crate::engine::FinishReason;
use crate::engine::KvCapacity;
use crate::engine::Request;
use crate::engine::RequestControl;
use crate::engine::RequestFeatures;
use crate::engine::RequestId;
use crate::engine::RequestUpdate;
use crate::engine::RetireGuard;
use crate::engine::SchedulerHandle;
use crate::engine::StepOutputs;
use crate::engine::StopCause;
use crate::engine::Terminal;
use crate::vllm::admission::Admission;
use crate::vllm::history::GENERATION_PROMPT_TOKENS;
use crate::vllm::history::HISTORY_MARKS;
use crate::vllm::wire::ModelEosInfo;
use crate::vllm::wire::convert_finish_reason;
use crate::vllm::wire::convert_sampling;
use crate::vllm::wire::convert_stop_policy;
use crate::vllm::wire::lora_adapter_from_sampling_params;
use crate::vllm::wire::requested_logprobs;
use crate::vllm::wire::requested_prompt_logprobs;
use crate::vllm::wire::to_wire_position_logprobs;
use crate::vllm::wire::to_wire_prompt_logprobs;
use crate::vllm::wire::unsupported_engine_features;

const OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_secs(1);

pub(crate) struct SteppedEngineBridge {
    pub(crate) input_address: String,
    pub(crate) output_address: String,
    pub(crate) scheduler: SchedulerHandle,
    pub(crate) kv_capacity: Option<KvCapacity>,
    pub(crate) features: RequestFeatures,
    pub(crate) model_eos: Option<Arc<ModelEosInfo>>,
    pub(crate) max_num_seqs: Option<usize>,
    pub(crate) max_model_len: u32,
    pub(crate) engine_index: u32,
    pub(crate) data_parallel_size: u32,
    pub(crate) admission: Arc<Admission>,
}

impl SteppedEngineBridge {
    pub(crate) async fn run(mut self, shutdown: CancellationToken) -> Result<()> {
        let engine_dead = CancellationToken::new();
        let mut steps = self
            .scheduler
            .take_steps()
            .context("partition step stream already taken")?;
        let mut tracker = StatsTracker::default();
        let Some(BridgeLink {
            mut input,
            output_tx,
            mut child_tasks,
        }) = connect_link(
            &self.input_address,
            &self.output_address,
            self.engine_index,
            self.data_parallel_size,
            self.max_model_len,
            self.kv_capacity,
            self.max_num_seqs,
            None,
            Some(engine_dead.clone()),
            &shutdown,
        )
        .await?
        else {
            return Ok(());
        };
        send_outputs(
            &output_tx,
            RequestBatchOutputs {
                engine_index: self.engine_index,
                scheduler_stats: Some(Box::new(self.stats(&mut tracker))),
                timestamp: now_secs_f64(),
                ..Default::default()
            }
            .into(),
        )?;

        let anchor = UnixAnchor::now();
        let mut streams: HashMap<RequestId, SteppedStream> = HashMap::new();
        let mut names: HashMap<String, RequestId> = HashMap::new();

        info!(
            "local vLLM engine {} stepped bridge connected: input={}, output={}, max_model_len={}",
            self.engine_index, self.input_address, self.output_address, self.max_model_len
        );

        let run_result = loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break Ok(()),
                joined = child_tasks.join_next(), if !child_tasks.is_empty() => {
                    if shutdown.is_cancelled() {
                        break Ok(());
                    }
                    break match joined {
                        Some(Ok((name, Ok(())))) => {
                            Err(anyhow::anyhow!("local engine {name} exited unexpectedly"))
                        }
                        Some(Ok((name, Err(error)))) => {
                            Err(error).with_context(|| format!("local engine {name} failed"))
                        }
                        Some(Err(error)) => {
                            Err(anyhow::anyhow!("local engine child task panicked: {error}"))
                        }
                        None => Err(anyhow::anyhow!("local engine child task set became empty")),
                    };
                }
                Some(step) = steps.recv() => {
                    if let Err(error) = self.dispatch_step(
                        step,
                        &anchor,
                        &mut streams,
                        &mut names,
                        &mut tracker,
                        &output_tx,
                    ) {
                        break Err(error).context("failed to dispatch local engine step");
                    }
                }
                () = self.scheduler.exited() => {
                    // Dispatch what the driver committed before it exited first.
                    if !steps.is_empty() {
                        continue;
                    }
                    break Err(anyhow::anyhow!("scheduler exited"));
                }
                recv = input.recv() => {
                    let message = match recv.context("failed to receive local engine request") {
                        Ok(message) => message,
                        Err(error) => break Err(error),
                    };
                    if let Err(error) = self.handle_message(
                        message,
                        &mut streams,
                        &mut names,
                        &output_tx,
                    ) {
                        break Err(error).context("failed to handle local engine request");
                    }
                }
            }
        };

        // Flip every in-flight request's abort flag so the scheduler retires
        // them on its next touch; dropping the partition handle afterwards
        // disconnects the submission channel and lets the driver drain out.
        for state in streams.values() {
            state.control.abort();
        }
        if run_result.is_err() {
            engine_dead.cancel();
        }
        drop(output_tx);
        // Deliver what is already queued, and after a failure the dead engine
        // notice, before stopping the link.
        if tokio::time::timeout(OUTPUT_DRAIN_TIMEOUT, async {
            while child_tasks.join_next().await.is_some() {}
        })
        .await
        .is_err()
        {
            warn!(
                "local engine {} output did not drain in time",
                self.engine_index
            );
        }
        child_tasks.abort_all();
        while child_tasks.join_next().await.is_some() {}

        run_result
    }

    /// Stats for an outgoing batch; the counter deltas run from the last
    /// batch stamped, not the last step run.
    fn stats(&self, tracker: &mut StatsTracker) -> SchedulerStats {
        tracker.stats(&self.scheduler.metrics())
    }

    fn dispatch_step(
        &self,
        step: StepOutputs,
        anchor: &UnixAnchor,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        tracker: &mut StatsTracker,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let mut outputs: Vec<EngineCoreOutput> = Vec::with_capacity(step.updates.len());
        let mut finished_requests: BTreeSet<String> = BTreeSet::new();
        for update in step.updates {
            // No stream entry means the request was aborted or already
            // finished; late updates (including retire-window drop bombs) are
            // dropped.
            let Some(state) = streams.get_mut(&update.id) else {
                continue;
            };
            let id = update.id;
            let (output, terminated) = reduce_update(state, update, anchor);
            if let Some(output) = output {
                outputs.push(output);
            }
            if terminated {
                // Dropping the state ends the root span, closing the trace.
                let state = streams.remove(&id).expect("terminated stream present");
                names.remove(&state.request_id);
                finished_requests.insert(state.request_id);
            }
        }

        send_outputs(
            output_tx,
            RequestBatchOutputs {
                engine_index: self.engine_index,
                outputs,
                finished_requests: (!finished_requests.is_empty()).then_some(finished_requests),
                scheduler_stats: Some(Box::new(self.stats(tracker))),
                timestamp: now_secs_f64(),
                weight_version: None,
            }
            .into(),
        )
    }

    fn handle_message(
        &mut self,
        message: ZmqMessage,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let frames = message.into_vec();
        if is_add_request(&frames)? {
            let request = EngineCoreRequest::from_frames(&frames[1..])?;
            return self.start_request(request, streams, names, output_tx);
        }

        match frames[0].as_ref() {
            ty if ty == EngineCoreRequestType::Abort.to_frame().as_ref() => {
                let request_ids: Vec<String> =
                    vllm_engine_core_client::protocol::decode_msgpack(&frames[1])?;
                for request_id in request_ids {
                    // Drop our state first, then flip the abort flag (whose
                    // `Release` store orders after the removal); the
                    // scheduler's next touch retires the request, and any
                    // update already in flight finds no stream entry.
                    let Some(id) = names.remove(&request_id) else {
                        continue;
                    };
                    if let Some(state) = streams.remove(&id) {
                        state.control.abort();
                    }
                }
                Ok(())
            }
            ty if ty == EngineCoreRequestType::Utility.to_frame().as_ref() => {
                let (_client_index, call_id, method_name, _args): (
                    u32,
                    UtilityCallId,
                    String,
                    rmpv::Value,
                ) = rmp_serde::from_slice(&frames[1])?;
                send_utility_response(self.engine_index, output_tx, call_id, &method_name)
            }
            other => bail!("unsupported local engine request type frame: {other:?}"),
        }
    }

    fn start_request(
        &mut self,
        request: EngineCoreRequest,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let EngineCoreRequest {
            request_id,
            prompt_token_ids,
            sampling_params,
            ..
        } = request;
        let Some(prompt_tokens) = prompt_token_ids.as_ref().and_then(WireNdArray::to_u32_vec)
        else {
            warn!("request {request_id} dropped: missing or non-integer prompt_token_ids");
            return send_refusal(self.engine_index, output_tx, request_id, None);
        };
        let Some(sampling_params) = sampling_params else {
            warn!("request {request_id} dropped: missing sampling_params");
            return send_refusal(self.engine_index, output_tx, request_id, None);
        };

        if let Some(unsupported) = crate::vllm::wire::unsupported_request_params(&sampling_params) {
            warn!("request {request_id} rejected: {unsupported}");
            return send_refusal(
                self.engine_index,
                output_tx,
                request_id,
                Some(rejection(unsupported)),
            );
        }

        // Reject a malformed sampler row before it reaches a batched kernel:
        // the kernel fails the whole batch on one bad row, so the request that
        // caused it must not enter the batch.
        let params = convert_sampling(&sampling_params);
        if let Err(reason) = params.validate() {
            let message = format!("invalid sampling parameters: {reason}");
            warn!("request {request_id} rejected: {message}");
            return send_refusal(
                self.engine_index,
                output_tx,
                request_id,
                Some(rejection(message)),
            );
        }

        if let Some(unsupported) = unsupported_engine_features(
            &sampling_params,
            &params,
            self.features,
            self.model_eos.as_deref(),
        ) {
            warn!("request {request_id} rejected: {unsupported}");
            return send_refusal(
                self.engine_index,
                output_tx,
                request_id,
                Some(rejection(unsupported)),
            );
        }

        let grammar = match crate::vllm::structured::constraint(
            &sampling_params,
            self.scheduler.supports_grammar(),
        ) {
            Ok(grammar) => grammar,
            Err(error) => {
                let message = format!("{error:#}");
                warn!("request {request_id} rejected: {message}");
                return send_refusal(
                    self.engine_index,
                    output_tx,
                    request_id,
                    Some(rejection(message)),
                );
            }
        };
        let lora_adapter = match lora_adapter_from_sampling_params(&sampling_params) {
            Ok(adapter) => adapter,
            Err(error) => {
                let message = error.to_string();
                warn!("request {request_id} rejected: {message}");
                return send_refusal(
                    self.engine_index,
                    output_tx,
                    request_id,
                    Some(rejection(message)),
                );
            }
        };
        let extra_arg = |key: &str| {
            sampling_params
                .extra_args
                .as_ref()
                .and_then(|args| args.get(key))
        };
        let kv_transfer_params = extra_arg("kv_transfer_params")
            .filter(|value| !value.is_null())
            .cloned();
        // The chat layer measured the generation prompt's token count at the
        // tail of a prompt only it saw as text; a count the prompt cannot hold
        // is no boundary.
        let history_tokens = extra_arg(GENERATION_PROMPT_TOKENS)
            .and_then(serde_json::Value::as_u64)
            .and_then(|tail| prompt_tokens.len().checked_sub(tail as usize));
        // The earlier turns' ends the chat layer measured, kept where they
        // fall inside this turn's history.
        let history_marks: Vec<usize> = extra_arg(HISTORY_MARKS)
            .and_then(serde_json::Value::as_array)
            .map(|marks| {
                marks
                    .iter()
                    .filter_map(serde_json::Value::as_u64)
                    .map(|m| m as usize)
                    .filter(|&m| m > 0 && history_tokens.is_some_and(|h| m < h))
                    .collect()
            })
            .unwrap_or_default();
        // Older stepped model producers still suppress their terminal token
        // and report only `FinishReason::Stop`. Keep the legacy sentinel for
        // that producer shape; typed stop causes carry the real token and do
        // not need a synthetic suffix.
        let stop_sentinel_id = stop_sentinel_id(
            sampling_params.eos_token_id,
            &sampling_params.stop_token_ids,
        );

        // Open the request's root span before submit so its context travels
        // into the scheduler as the parent of the queue/prefill/decode spans;
        // noop (no allocation, `from_span` yields `None`) when tracing is off.
        let trace_root = if crate::tracing_state::is_enabled() {
            Span::root("request", SpanContext::random())
                .with_property(|| ("request_id", request_id.clone()))
        } else {
            Span::noop()
        };
        let trace_parent = SpanContext::from_span(&trace_root);

        // One HTTP completion may expand into many engine requests (`n`,
        // `prompt[]`, scoring items); cap the work the scheduler receives.
        // The permit rides the request's ledger account, so it survives a
        // client disconnect until the scheduler retires the request.
        let permit = match self.admission.try_acquire() {
            Ok(permit) => permit,
            Err(reject) => {
                let message = engine_admission_message(reject);
                warn!("request {request_id} rejected: {message}");
                return send_refusal(
                    self.engine_index,
                    output_tx,
                    request_id,
                    Some(rejection(message.to_string())),
                );
            }
        };

        let control = self.scheduler.submit_with_retire_guard(
            Request {
                prompt_tokens,
                // Keep the legacy SamplingParams lowering unchanged for stepped
                // producers that have not migrated to StopPolicy; the others
                // classify stops with the independent policy below.
                params,
                history_tokens,
                history_marks,
                stop_policy: convert_stop_policy(&sampling_params),
                max_tokens: sampling_params.max_tokens as usize,
                lora_adapter,
                kv_transfer_params,
                logprobs: requested_logprobs(&sampling_params),
                prompt_logprobs: requested_prompt_logprobs(&sampling_params),
                trace_parent,
                client_label: Some(Arc::from(request_id.as_str())),
                grammar,
            },
            Some(RetireGuard::new(permit)),
        );

        names.insert(request_id.clone(), control.id());
        streams.insert(
            control.id(),
            SteppedStream::new(request_id, control, trace_root, stop_sentinel_id),
        );
        Ok(())
    }
}

/// Per-request demux state, keyed by the contract's [`RequestId`]; `names`
/// maps the vLLM wire's string request id back to it for aborts.
struct SteppedStream {
    request_id: String,
    control: RequestControl,
    /// Queued/Scheduled wire events, held until the request's first shipped
    /// output (a scheduled-only update produces no request output).
    first_token_events: Option<Vec<EngineCoreEvent>>,
    /// Set by `Scheduled`; a request refused or failed while still queued
    /// never prefilled and reports no prefill stats.
    prompt_tokens: Option<usize>,
    cached_tokens: usize,
    prefill_stats_sent: bool,
    /// P/D handoff metadata can arrive in an update with no token or
    /// terminal, so retain it until the next output carries it to the router.
    kv_transfer_params: Option<serde_json::Value>,
    /// Compatibility sentinel for stepped producers that predate typed
    /// [`StopCause`]. New producers must include their triggering token in the
    /// update and therefore bypass this fallback.
    stop_sentinel_id: Option<u32>,
    /// Request-lifetime root span; held only for its `Drop`, which closes the
    /// trace when the stream state is removed.
    #[allow(dead_code)]
    trace_root: Span,
}

impl SteppedStream {
    fn new(
        request_id: String,
        control: RequestControl,
        trace_root: Span,
        stop_sentinel_id: Option<u32>,
    ) -> Self {
        Self {
            request_id,
            control,
            first_token_events: None,
            prompt_tokens: None,
            cached_tokens: 0,
            prefill_stats_sent: false,
            kv_transfer_params: None,
            stop_sentinel_id,
            trace_root,
        }
    }

    fn fail_prompt(&mut self, error: &anyhow::Error) -> (Option<EngineCoreOutput>, bool) {
        warn!("request {} failed: {error:#}", self.request_id);
        self.control.abort();
        let output = engine_output(
            self.request_id.clone(),
            Vec::new(),
            None,
            Some(EngineCoreFinishReason::Error),
            Some(StopReason::Text(error.to_string())),
            self.first_token_events.take(),
            self.take_prefill_stats(),
        );
        (Some(output), true)
    }

    /// Prefill stats for the request's first shipped output. Built lazily so
    /// a `cached_tokens` fact arriving after `Scheduled` (chunked prefill
    /// reports it with the first chunk) still lands in the stats. Upstream
    /// invariant: computed + cached == prompt. `None` for a request that
    /// never reached `Scheduled`.
    fn take_prefill_stats(&mut self) -> Option<PrefillStats> {
        if self.prefill_stats_sent {
            return None;
        }
        let prompt_tokens = self.prompt_tokens?;
        self.prefill_stats_sent = true;
        Some(PrefillStats {
            num_prompt_tokens: prompt_tokens as u32,
            num_computed_tokens: prompt_tokens.saturating_sub(self.cached_tokens) as u32,
            num_cached_tokens: self.cached_tokens as u32,
            num_local_cached_tokens: self.cached_tokens as u32,
            num_external_cached_tokens: 0,
            num_cache_creation_tokens: 0,
        })
    }
}

/// Translate one request's step record into at most one wire output. A
/// record carrying only metadata (scheduled, cached, kv-transfer) ships
/// nothing; its facts wait in `state` for the first real output. Returns
/// `(output, terminated)`.
fn reduce_update(
    state: &mut SteppedStream,
    update: RequestUpdate,
    anchor: &UnixAnchor,
) -> (Option<EngineCoreOutput>, bool) {
    if let Some(scheduled) = update.scheduled {
        state.first_token_events = Some(vec![
            EngineCoreEvent {
                r#type: EngineCoreEventType::Queued,
                timestamp: anchor.unix(scheduled.queued_at),
            },
            EngineCoreEvent {
                r#type: EngineCoreEventType::Scheduled,
                timestamp: anchor.unix(scheduled.scheduled_at),
            },
        ]);
        state.prompt_tokens = Some(scheduled.prompt_tokens);
    }
    if let Some(cached) = update.cached_tokens {
        state.cached_tokens = cached;
    }
    if let Some(params) = update.kv_transfer {
        state.kv_transfer_params = Some(params);
    }
    let prompt_logprobs = match update.prompt_echo.map(to_wire_prompt_logprobs).transpose() {
        Ok(payload) => payload.flatten(),
        Err(error) => return state.fail_prompt(&error),
    };

    let mut token_ids = update.tokens;
    let mut has_logprobs = false;
    let mut positions: Vec<PositionLogprobs> = Vec::with_capacity(token_ids.len());
    for (i, &id) in token_ids.iter().enumerate() {
        let logprob = update.logprobs.get(i).cloned().flatten();
        if let Some(position) = to_wire_position_logprobs(id, logprob) {
            has_logprobs = true;
            positions.push(position);
        } else {
            positions.push(PositionLogprobs {
                entries: Vec::new(),
            });
        }
    }

    let mut finish_reason: Option<EngineCoreFinishReason> = None;
    let mut stop_reason: Option<StopReason> = None;
    let mut error = None;
    let mut terminated = false;
    match update.terminal {
        None => {}
        Some(Terminal::Finished {
            reason, stop_cause, ..
        }) => {
            if reason == FinishReason::Stop
                && stop_cause.is_none()
                && let Some(stop_sentinel_id) = state.stop_sentinel_id
            {
                token_ids.push(stop_sentinel_id);
                positions.push(PositionLogprobs {
                    entries: Vec::new(),
                });
            }
            if let Some(StopCause::Token(token_id)) = stop_cause {
                stop_reason = Some(StopReason::TokenId(token_id));
            }

            finish_reason = Some(convert_finish_reason(reason));
            terminated = true;
        }
        Some(Terminal::Rejected { reason, .. }) => {
            // Every reject reason is something the request asked for, so the
            // rendered reason goes out as a validation error.
            let message = reason.to_string();
            warn!("request {} rejected: {message}", state.request_id);
            finish_reason = Some(EngineCoreFinishReason::Error);
            error = Some(rejection(message));
            terminated = true;
        }
        Some(Terminal::Failed { message, .. }) => {
            warn!("request {} failed: {message}", state.request_id);
            finish_reason = Some(EngineCoreFinishReason::Error);
            stop_reason = Some(StopReason::Text(message));
            terminated = true;
        }
    }

    if token_ids.is_empty() && prompt_logprobs.is_none() && !terminated {
        return (None, false);
    }

    let logprobs = has_logprobs.then_some(MaybeWireLogprobs::Direct(Logprobs { positions }));
    let mut output = engine_output(
        state.request_id.clone(),
        token_ids,
        logprobs,
        finish_reason,
        stop_reason,
        state.first_token_events.take(),
        state.take_prefill_stats(),
    );
    output.new_prompt_logprobs_tensors = prompt_logprobs;
    output.kv_transfer_params = state.kv_transfer_params.take().map(Box::new);
    output.error = error.map(Box::new);
    (Some(output), terminated)
}

/// Renders the contract's monotonic timestamps as wall-clock floats for the
/// vLLM wire. One anchor per bridge: both readings taken together at startup,
/// so every rendered timestamp shares one clock base.
struct UnixAnchor {
    sys: f64,
    instant: Instant,
}

impl UnixAnchor {
    fn now() -> Self {
        Self {
            sys: now_secs_f64(),
            instant: Instant::now(),
        }
    }

    fn unix(&self, t: Instant) -> f64 {
        if t >= self.instant {
            self.sys + (t - self.instant).as_secs_f64()
        } else {
            self.sys - (self.instant - t).as_secs_f64()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use vllm_engine_core_client::protocol::output::EngineCoreOutputs;
    use vllm_engine_core_client::protocol::output::RequestError;
    use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;

    use super::*;
    use crate::engine::PromptEcho;
    use crate::engine::RejectReason;
    use crate::engine::ScheduledInfo;
    use crate::engine::StopPolicy;
    use crate::engine::TokenLogprob;
    use crate::engine::scheduler_pair;

    fn request() -> Request {
        Request {
            prompt_tokens: vec![1, 2],
            params: crate::sampler::SamplingParams::default(),
            history_tokens: None,
            history_marks: Vec::new(),
            stop_policy: StopPolicy::default(),
            max_tokens: 1,
            lora_adapter: None,
            kv_transfer_params: None,
            logprobs: None,
            prompt_logprobs: None,
            trace_parent: None,
            client_label: None,
            grammar: None,
        }
    }

    #[test]
    fn unsupported_rejection_is_rendered_for_vllm() {
        let (handle, _backend) = scheduler_pair();
        let control = handle.submit(request());
        let mut stream = SteppedStream::new("unsupported".into(), control, Span::noop(), None);
        let mut update = RequestUpdate::empty(stream.control.id());
        update.terminal = Some(Terminal::Rejected {
            reason: RejectReason::Unsupported {
                feature: "kv_transfer".into(),
            },
            prompt_tokens: 2,
        });

        let (output, terminated) = reduce_update(&mut stream, update, &UnixAnchor::now());
        let output = output.expect("rejection produces a wire output");
        assert!(terminated);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Error));
        assert_eq!(
            output.error.as_deref(),
            Some(&RequestError {
                code: "validation_error".into(),
                message: "this engine does not support kv_transfer".into(),
                retryable: false,
            })
        );
        assert!(
            output.prefill_stats.is_none(),
            "a request refused while queued did no prefill"
        );
    }

    fn bridge(scheduler: SchedulerHandle) -> SteppedEngineBridge {
        SteppedEngineBridge {
            input_address: String::new(),
            output_address: String::new(),
            scheduler,
            kv_capacity: None,
            features: RequestFeatures::ALL,
            model_eos: Some(Arc::new(ModelEosInfo::default())),
            max_num_seqs: None,
            max_model_len: 128,
            engine_index: 0,
            data_parallel_size: 1,
            admission: Admission::new(),
        }
    }

    #[test]
    fn scheduled_and_metrics_only_steps_publish_load_without_request_outputs() {
        let (handle, backend) = scheduler_pair();
        let control = handle.submit(request());
        let mut scheduled = RequestUpdate::empty(control.id());
        let now = Instant::now();
        scheduled.scheduled = Some(ScheduledInfo {
            queued_at: now,
            scheduled_at: now,
            prompt_tokens: 2,
        });
        let mut streams = HashMap::from([(
            control.id(),
            SteppedStream::new("scheduled".into(), control, Span::noop(), None),
        )]);
        let bridge = bridge(handle);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tracker = StatsTracker::default();
        for (running, updates) in [(1, vec![scheduled]), (0, Vec::new())] {
            backend.metrics.publish(&crate::engine::SchedulerMetrics {
                num_running_reqs: running,
                ..Default::default()
            });
            bridge
                .dispatch_step(
                    StepOutputs { updates },
                    &UnixAnchor::now(),
                    &mut streams,
                    &mut HashMap::new(),
                    &mut tracker,
                    &tx,
                )
                .unwrap();
            let EngineCoreOutputs::RequestBatch(batch) = rx.try_recv().expect("load batch") else {
                panic!("expected scheduler stats");
            };
            assert!(batch.outputs.is_empty());
            let stats = batch.scheduler_stats.expect("scheduler stats");
            assert_eq!(stats.num_running_reqs, running);
        }
        assert!(rx.try_recv().is_err());
    }

    fn wire_request(completion: Option<i32>, prompt: Option<i32>) -> EngineCoreRequest {
        let mut params = EngineCoreSamplingParams::for_test();
        params.logprobs = completion;
        params.prompt_logprobs = prompt;
        EngineCoreRequest {
            request_id: "logprobs".into(),
            prompt_token_ids: Some(vec![9, 8].into()),
            sampling_params: Some(params),
            ..Default::default()
        }
    }

    #[test]
    fn negative_engine_core_logprob_counts_are_rejected_before_submission() {
        for (completion, prompt) in [(Some(-2), None), (None, Some(-2))] {
            let (handle, backend) = scheduler_pair();
            let mut bridge = bridge(handle);
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let mut streams = HashMap::new();
            bridge
                .start_request(
                    wire_request(completion, prompt),
                    &mut streams,
                    &mut HashMap::new(),
                    &tx,
                )
                .unwrap();
            assert!(streams.is_empty());
            assert!(backend.submissions.try_recv().is_err());
            let EngineCoreOutputs::RequestBatch(batch) = rx.try_recv().unwrap() else {
                panic!("expected a terminal request batch");
            };
            assert_eq!(batch.outputs.len(), 1);
            assert_eq!(batch.outputs[0].request_id, "logprobs");
            assert_eq!(
                batch.outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
        }
    }

    fn prompt_update(id: RequestId, score: Option<TokenLogprob>) -> RequestUpdate {
        let mut update = RequestUpdate::empty(id);
        update.prompt_echo = Some(PromptEcho {
            ids: vec![9, 8],
            logprobs: vec![None, score],
        });
        update
    }

    #[test]
    fn prompt_only_flushes_and_malformed_prompt_aborts_its_request() {
        let (handle, mut backend) = scheduler_pair();
        let mut bridge = bridge(handle);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut streams = HashMap::new();
        bridge
            .start_request(
                wire_request(Some(0), Some(2)),
                &mut streams,
                &mut HashMap::new(),
                &tx,
            )
            .unwrap();
        let queued = backend
            .ledger
            .register(backend.submissions.try_recv().unwrap());
        assert_eq!(queued.request.logprobs, Some(0));
        assert_eq!(queued.request.prompt_logprobs, Some(2));
        let state = streams.get_mut(&queued.id).unwrap();
        let update = prompt_update(
            queued.id,
            Some(TokenLogprob {
                rank: 1,
                logprob: -0.5,
                top_logprobs: Vec::new(),
            }),
        );
        let (output, terminated) = reduce_update(state, update, &UnixAnchor::now());
        assert!(!terminated);
        let output = output.expect("prompt-only output must flush");
        assert!(output.new_token_ids.is_empty());
        assert!(output.new_prompt_logprobs_tensors.is_some());
        let malformed = prompt_update(queued.id, None);
        let (output, terminated) = reduce_update(state, malformed, &UnixAnchor::now());
        assert!(terminated);
        assert_eq!(
            output.unwrap().finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert!(backend.ledger.is_aborted(queued.id));
    }

    #[test]
    fn request_stop_maps_the_actual_token_and_preserves_its_logprob() {
        let id = RequestId::new(7);
        let control = RequestControl::new(id, Arc::new(AtomicBool::new(false)));
        let mut state = SteppedStream::new("request-7".to_string(), control, Span::noop(), None);

        let mut update = RequestUpdate::empty(id);
        update.tokens = vec![11, 43];
        update.logprobs = vec![
            None,
            Some(TokenLogprob {
                rank: 1,
                logprob: -0.25,
                top_logprobs: vec![(43, -0.25), (44, -1.0)],
            }),
        ];
        update.terminal = Some(Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(StopCause::Token(43)),
            prompt_tokens: 16,
            completion_tokens: 2,
        });

        let (output, terminated) = reduce_update(&mut state, update, &UnixAnchor::now());
        let output = output.expect("terminal output");

        assert!(terminated);
        assert_eq!(output.new_token_ids, vec![11, 43]);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Stop));
        assert_eq!(output.stop_reason, Some(StopReason::TokenId(43)));

        let direct = match output.new_logprobs.expect("stop-token logprob") {
            MaybeWireLogprobs::Direct(direct) => direct,
            MaybeWireLogprobs::Wire(_) => panic!("expected direct logprobs"),
        };

        assert_eq!(direct.positions.len(), 2);
        assert_eq!(direct.positions[1].entries[0].token_id, 43);
        assert!((direct.positions[1].entries[0].logprob + 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn model_eos_has_no_wire_stop_reason() {
        let id = RequestId::new(8);
        let control = RequestControl::new(id, Arc::new(AtomicBool::new(false)));
        let mut state = SteppedStream::new("request-8".to_string(), control, Span::noop(), None);

        let mut update = RequestUpdate::empty(id);
        update.tokens = vec![2];
        update.logprobs = vec![None];
        update.terminal = Some(Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(StopCause::Eos(2)),
            prompt_tokens: 16,
            completion_tokens: 1,
        });

        let (output, terminated) = reduce_update(&mut state, update, &UnixAnchor::now());
        let output = output.expect("terminal output");

        assert!(terminated);
        assert_eq!(output.new_token_ids, vec![2]);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Stop));
        assert_eq!(output.stop_reason, None);
    }

    #[test]
    fn legacy_stop_without_typed_cause_keeps_the_wire_sentinel() {
        let id = RequestId::new(9);
        let control = RequestControl::new(id, Arc::new(AtomicBool::new(false)));
        let mut state =
            SteppedStream::new("request-9".to_string(), control, Span::noop(), Some(99));

        let mut update = RequestUpdate::empty(id);
        update.tokens = vec![11];
        update.terminal = Some(Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: None,
            prompt_tokens: 16,
            completion_tokens: 1,
        });

        let (output, terminated) = reduce_update(&mut state, update, &UnixAnchor::now());
        let output = output.expect("terminal output");

        assert!(terminated);
        assert_eq!(output.new_token_ids, vec![11, 99]);
        assert_eq!(output.stop_reason, None);
    }
}
