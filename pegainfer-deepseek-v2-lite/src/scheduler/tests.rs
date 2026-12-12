use std::collections::HashMap;
use std::sync::Arc;

use pegainfer_frontend::engine::EosPolicy;
use pegainfer_frontend::engine::RequestUpdate;
use pegainfer_frontend::engine::StopCause;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::engine::drive;
use pegainfer_frontend::engine::scheduler_pair;
use pegainfer_frontend::sampler::SamplingParams;

use super::grouping::DecodePositionGroupPlan;
use super::grouping::common_decode_position;
use super::grouping::decode_position_groups_for_positions;
use super::*;
use crate::config::test_lite_config;

const EOS: u32 = 100_001;

fn request(label: &str, prompt_len: usize, max_tokens: usize) -> Request {
    Request {
        prompt_tokens: vec![1; prompt_len],
        params: SamplingParams::default(),
        history_tokens: None,
        history_marks: Vec::new(),
        stop_policy: StopPolicy::default(),
        max_tokens,
        lora_adapter: None,
        kv_transfer_params: None,
        logprobs: None,
        prompt_logprobs: None,
        trace_parent: None,
        client_label: Some(Arc::from(label)),
    }
}

fn pending(label: &str, prompt_len: usize, max_tokens: usize) -> PendingRequest {
    PendingRequest {
        id: RequestId::new(0),
        queued_at_unix_s: 1.0,
        request: request(label, prompt_len, max_tokens),
    }
}

fn label(req: &PendingRequest) -> Option<&str> {
    req.request.client_label.as_deref()
}

fn admitted_labels(batch: &AdmissionBatch) -> Vec<Option<&str>> {
    batch.admitted.iter().map(label).collect()
}

fn trace() -> RequestTrace {
    RequestTrace::new(1.0, 2.0, 3.0, 4.0)
}

fn active_state(
    id: RequestId,
    request: Request,
    generated: usize,
    last_token: u32,
    config: &Config,
) -> ActiveRequestState {
    ActiveRequestState {
        id,
        label: request
            .client_label
            .as_deref()
            .unwrap_or_default()
            .to_string(),
        prompt_len: request.prompt_tokens.len(),
        max_tokens: request.max_tokens,
        generated,
        last_token,
        finish_policy: FinishPolicy {
            eos_token_ids: config.eos_token_ids.clone(),
            stop: request.stop_policy,
        },
        cache: DecodeCache::new(config),
        stats: GenerationStats::default(),
        trace: trace(),
    }
}

/// An admitted row for one queued request, `generated` tokens into decode.
fn admitted(
    ledger: &mut RequestLedger,
    queued: QueuedRequest,
    generated: usize,
    config: &Config,
) -> ActiveRequestState {
    ledger.admit(queued.id);
    active_state(queued.id, queued.request, generated, 10, config)
}

/// What one request saw by the end of a test step.
#[derive(Debug, Default)]
struct Outcome {
    tokens: Vec<u32>,
    terminal: Option<Terminal>,
}

// The production driver owns registration and commit even in these tests.
// An account the step leaves open is written off when the driver exits.
fn run_step<F>(requests: Vec<Request>, aborted: &[usize], step: F) -> Vec<Outcome>
where
    F: FnOnce(Vec<QueuedRequest>, &mut RequestLedger) + Send,
{
    struct TestStep<F> {
        queued: Vec<QueuedRequest>,
        step: Option<F>,
    }
    impl<F> Scheduler for TestStep<F>
    where
        F: FnOnce(Vec<QueuedRequest>, &mut RequestLedger) + Send,
    {
        fn submit(&mut self, request: QueuedRequest) {
            self.queued.push(request);
        }
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
            self.step.take().expect("one test step")(mem::take(&mut self.queued), ledger);
            Ok(())
        }
        fn metrics(&self) -> SchedulerMetrics {
            SchedulerMetrics::default()
        }
    }
    let (mut handle, wiring) = scheduler_pair();
    let mut steps = handle.take_steps().unwrap();
    let controls: Vec<_> = requests
        .into_iter()
        .map(|request| handle.submit(request))
        .collect();
    for &index in aborted {
        controls[index].abort();
    }
    drop(handle);
    drive(
        TestStep {
            queued: Vec::new(),
            step: Some(step),
        },
        wiring,
    );
    let mut outcomes: HashMap<RequestId, Outcome> = HashMap::new();
    while let Ok(step) = steps.try_recv() {
        for RequestUpdate {
            id,
            tokens,
            terminal,
            ..
        } in step.updates
        {
            let outcome = outcomes.entry(id).or_default();
            outcome.tokens.extend(tokens);
            if terminal.is_some() {
                assert!(outcome.terminal.is_none(), "{id} answered twice");
                outcome.terminal = terminal;
            }
        }
    }
    controls
        .iter()
        .map(|control| outcomes.remove(&control.id()).unwrap_or_default())
        .collect()
}

fn assert_stopped(outcome: &Outcome, tokens: &[u32], cause: StopCause) {
    assert_eq!(outcome.tokens, tokens);
    match &outcome.terminal {
        Some(Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(got),
            completion_tokens,
            ..
        }) => {
            assert_eq!(*got, cause);
            assert_eq!(*completion_tokens, tokens.len());
        }
        other => panic!("expected a stop finish on {cause:?}, got {other:?}"),
    }
}

fn assert_failed(outcome: &Outcome, expected: &str) {
    match &outcome.terminal {
        Some(Terminal::Failed { message, .. }) => assert_eq!(message, expected),
        other => panic!("expected a failure with {expected:?}, got {other:?}"),
    }
}

fn assert_written_off(outcome: &Outcome) {
    assert!(outcome.tokens.is_empty());
    match &outcome.terminal {
        Some(Terminal::Failed { message, .. }) => {
            assert!(message.contains("dropped by the engine"), "{message}");
        }
        other => panic!("expected the driver's write-off, got {other:?}"),
    }
}

#[test]
fn admission_rejects_unsupported_shapes() {
    let context = 16;
    let unsupported = |req: &PendingRequest, needle: &str| {
        let AdmissionDecision::Reject(reason) = admission_decision(req, context) else {
            panic!("expected a refusal naming {needle}");
        };
        assert!(
            matches!(reason, RejectReason::Unsupported { .. }),
            "{reason:?}"
        );
        assert!(reason.to_string().contains(needle), "{reason}");
    };

    let mut sampling = pending("sampling", 1, 1);
    sampling.request.params.temperature = 0.8;
    unsupported(&sampling, "greedily");

    let mut logprobs = pending("logprobs", 1, 1);
    logprobs.request.logprobs = Some(1);
    unsupported(&logprobs, "logprobs");

    let mut lora = pending("lora", 1, 1);
    lora.request.lora_adapter = Some("adapter-a".to_string());
    unsupported(&lora, "LoRA");

    let mut transfer = pending("transfer", 1, 1);
    transfer.request.kv_transfer_params = Some(serde_json::json!({"do_remote_decode": true}));
    unsupported(&transfer, "kv_transfer");

    let mut null_transfer = pending("null-transfer", 1, 1);
    null_transfer.request.kv_transfer_params = Some(serde_json::Value::Null);
    assert_eq!(
        admission_decision(&null_transfer, context),
        AdmissionDecision::Admit
    );

    unsupported(&pending("empty", 0, 1), "empty prompt");

    assert_eq!(
        admission_decision(&pending("zero", 1, 0), context),
        AdmissionDecision::Finish(FinishReason::Length)
    );
}

#[test]
fn context_overflow_is_rejected() {
    assert_eq!(
        admission_decision(&pending("too-long", 12, 5), 16),
        AdmissionDecision::Reject(RejectReason::ContextLength {
            prompt_tokens: 12,
            max_tokens: 5,
            limit: 16,
        })
    );
    assert!(matches!(
        admission_decision(&pending("overflow", 12, usize::MAX), 16),
        AdmissionDecision::Reject(RejectReason::ContextLength { .. })
    ));
}

#[test]
fn active_cap_defers_in_fcfs_order() {
    let mut queue = VecDeque::new();
    queue.push_back(pending("first", 2, 1));
    queue.push_back(pending("second", 2, 1));
    queue.push_back(pending("third", 2, 1));

    let batch = take_admission_batch(&mut queue, 1, 3, 16, 64, 64);

    assert_eq!(
        batch.admitted.iter().map(label).collect::<Vec<_>>(),
        vec![Some("first"), Some("second")]
    );
    assert!(batch.rejected.is_empty());
    assert!(batch.finished.is_empty());
    assert_eq!(queue.len(), 1);
    assert_eq!(label(&queue[0]), Some("third"));
}

#[test]
fn terminal_requests_do_not_wait_for_active_capacity() {
    let mut queue = VecDeque::new();
    queue.push_back(pending("zero", 2, 0));
    let mut invalid = pending("invalid", 2, 1);
    invalid.request.logprobs = Some(1);
    queue.push_back(invalid);
    queue.push_back(pending("valid", 2, 1));

    let batch = take_admission_batch(&mut queue, 8, 8, 16, 64, 64);

    assert!(batch.admitted.is_empty());
    assert_eq!(batch.finished.len(), 1);
    assert_eq!(label(&batch.finished[0]), Some("zero"));
    assert_eq!(batch.rejected.len(), 1);
    assert_eq!(label(&batch.rejected[0].0), Some("invalid"));
    assert_eq!(queue.len(), 1);
    assert_eq!(label(&queue[0]), Some("valid"));
}

#[test]
fn invalid_request_does_not_block_later_admission_when_cap_has_room() {
    let mut queue = VecDeque::new();
    let mut invalid = pending("invalid", 2, 1);
    invalid.request.logprobs = Some(1);
    queue.push_back(invalid);
    queue.push_back(pending("valid", 2, 1));

    let batch = take_admission_batch(&mut queue, 0, 2, 16, 64, 64);

    assert_eq!(batch.rejected.len(), 1);
    assert_eq!(label(&batch.rejected[0].0), Some("invalid"));
    assert_eq!(batch.admitted.len(), 1);
    assert_eq!(label(&batch.admitted[0]), Some("valid"));
    assert!(queue.is_empty());
}

#[test]
fn admission_spends_at_most_one_step_of_prefill_pairs() {
    // Eight prompt tokens make 36 attention pairs, one step's worth here.
    let mut queue = VecDeque::new();
    queue.push_back(pending("long", 12, 1));
    queue.push_back(pending("short", 6, 1));
    queue.push_back(pending("tiny", 2, 1));

    // A prompt beyond one step starts only on an untouched budget.
    assert!(
        take_admission_batch(&mut queue, 0, 8, 16, 35, 36)
            .admitted
            .is_empty()
    );
    let batch = take_admission_batch(&mut queue, 0, 8, 16, 36, 36);
    assert_eq!(admitted_labels(&batch), vec![Some("long")]);

    // Shorter prompts prefill whole, in order, while the budget lasts.
    assert!(
        take_admission_batch(&mut queue, 1, 8, 16, 20, 36)
            .admitted
            .is_empty()
    );
    let batch = take_admission_batch(&mut queue, 1, 8, 16, 36, 36);
    assert_eq!(admitted_labels(&batch), vec![Some("short"), Some("tiny")]);
    assert!(queue.is_empty());
}

#[test]
fn prefill_chunks_shrink_deeper_into_the_prompt() {
    assert_eq!(prefill_pairs(0, 8), 36);
    assert_eq!(prefill_chunk_len(0, 12, 36), 8);
    assert_eq!(prefill_chunk_len(8, 4, 36), 3);
    assert_eq!(prefill_chunk_len(0, 5, 36), 5);
    // A step always makes progress, however deep the prompt.
    assert_eq!(prefill_chunk_len(100, 50, 36), 1);
}

#[test]
fn immediate_prefill_finish_reports_existing_active_count() {
    let config = test_lite_config();
    let mut payload = None;
    let outcomes = run_step(vec![request("one-token", 3, 1)], &[], |queued, ledger| {
        let mut state = admitted(ledger, queued.into_iter().next().unwrap(), 0, &config);
        assert!(state.emit_token_or_finish(ledger, 12, 2, 1));
        payload = Some(http_trace_payload(
            "one-token",
            &state.trace,
            state.prompt_len,
            state.generated,
            FinishReason::Length,
            None,
        ));
    });

    assert_eq!(outcomes[0].tokens, [12]);
    assert!(matches!(
        outcomes[0].terminal,
        Some(Terminal::Finished {
            reason: FinishReason::Length,
            stop_cause: None,
            completion_tokens: 1,
            ..
        })
    ));
    let payload = payload.unwrap();
    assert_eq!(payload["active_set_size_at_terminal"], 2);
    assert_eq!(payload["pending_queue_size_at_terminal"], 1);
    assert_eq!(payload["healthy_baseline_after_terminal"], false);
}

#[test]
fn trace_request_id_falls_back_to_the_request_id() {
    let mut req = pending("explicit", 1, 1);
    assert_eq!(trace_request_id(&req), "explicit");
    req.request.client_label = None;
    req.id = RequestId::new(7);
    assert_eq!(trace_request_id(&req), "req-7");
}

#[test]
fn eos_retirement_is_independent_per_request() {
    let config = test_lite_config();
    let outcomes = run_step(
        vec![request("stop", 3, 8), request("live", 2, 8)],
        &[],
        |queued, ledger| {
            let mut queued = queued.into_iter();
            let mut stop = admitted(ledger, queued.next().unwrap(), 1, &config);
            let mut live = admitted(ledger, queued.next().unwrap(), 1, &config);
            assert!(stop.emit_token_or_finish(ledger, EOS, 2, 0));
            assert!(!live.emit_token_or_finish(ledger, 12, 2, 0));
        },
    );

    assert_stopped(&outcomes[0], &[EOS], StopCause::Eos(EOS));
    assert_eq!(outcomes[1].tokens, [12]);
}

#[test]
fn explicit_stop_tokens_end_the_request() {
    let config = test_lite_config();
    let mut stop_ids = request("stop-ids", 2, 8);
    stop_ids.stop_policy = StopPolicy::new(EosPolicy::ModelDefault, vec![42]);
    let mut ignore_eos = request("ignore-eos", 2, 8);
    ignore_eos.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![42]);
    let outcomes = run_step(vec![stop_ids, ignore_eos], &[], |queued, ledger| {
        let mut queued = queued.into_iter();
        let mut stop_ids = admitted(ledger, queued.next().unwrap(), 1, &config);
        let mut ignore_eos = admitted(ledger, queued.next().unwrap(), 1, &config);
        assert!(!stop_ids.emit_token_or_finish(ledger, 12, 2, 0));
        assert!(stop_ids.emit_token_or_finish(ledger, 42, 2, 0));
        assert!(!ignore_eos.emit_token_or_finish(ledger, EOS, 1, 0));
        assert!(ignore_eos.emit_token_or_finish(ledger, 42, 1, 0));
    });

    assert_stopped(&outcomes[0], &[12, 42], StopCause::Token(42));
    assert_stopped(&outcomes[1], &[EOS, 42], StopCause::Token(42));
}

#[test]
fn batch_decoded_tokens_retire_eos_independently() {
    let config = test_lite_config();
    let mut survivors = Vec::new();
    let outcomes = run_step(
        vec![request("stop", 3, 8), request("live", 3, 8)],
        &[],
        |queued, ledger| {
            let states: Vec<_> = queued
                .into_iter()
                .map(|queued| admitted(ledger, queued, 1, &config))
                .collect();
            let mut active_remaining = 2;
            survivors = apply_decoded_tokens_to_rows(
                ledger,
                vec![0, 1],
                states,
                vec![EOS, 12],
                &mut active_remaining,
                0,
            );
            assert_eq!(active_remaining, 1);
        },
    );

    assert_eq!(survivors.len(), 1);
    assert_eq!(survivors[0].0, 1);
    assert_eq!(survivors[0].1.label, "live");
    assert_eq!(survivors[0].1.generated, 2);
    assert_stopped(&outcomes[0], &[EOS], StopCause::Eos(EOS));
    assert_eq!(outcomes[1].tokens, [12]);
}

#[test]
fn aborted_requests_retire_without_an_answer() {
    let config = test_lite_config();
    let mut left = (0, 0);
    let outcomes = run_step(
        vec![
            request("queued-aborted", 2, 4),
            request("queued-live", 2, 4),
            request("running-aborted", 2, 4),
            request("running-live", 2, 4),
        ],
        &[0, 2],
        |queued, ledger| {
            let mut queued = queued.into_iter();
            let mut queue: VecDeque<_> = queued
                .by_ref()
                .take(2)
                .map(|queued| PendingRequest {
                    id: queued.id,
                    queued_at_unix_s: 1.0,
                    request: queued.request,
                })
                .collect();
            let mut active: Vec<_> = queued
                .map(|queued| admitted(ledger, queued, 1, &config))
                .collect();
            retire_aborted(ledger, &mut queue, &mut None, &mut active);
            assert_eq!(label(&queue[0]), Some("queued-live"));
            assert_eq!(active[0].label, "running-live");
            left = (queue.len(), active.len());
        },
    );

    assert_eq!(left, (1, 1));
    for retired in [&outcomes[0], &outcomes[2]] {
        assert!(retired.tokens.is_empty());
        assert!(retired.terminal.is_none(), "{:?}", retired.terminal);
    }
    assert_written_off(&outcomes[1]);
    assert_written_off(&outcomes[3]);
}

#[test]
fn abort_between_prefill_chunks_retires_the_request() {
    let config = test_lite_config();
    let mut left = None;
    let outcomes = run_step(
        vec![request("aborted-between-chunks", 2, 4)],
        &[0],
        |queued, ledger| {
            let queued = queued.into_iter().next().unwrap();
            ledger.admit(queued.id);
            let mut prefilling = Some(PrefillingRequest {
                pending: PendingRequest {
                    id: queued.id,
                    queued_at_unix_s: 1.0,
                    request: queued.request,
                },
                scheduled: ScheduledTrace {
                    queued_at_unix_s: 1.0,
                    scheduled_at_unix_s: 2.0,
                },
                started: Instant::now(),
                cache: DecodeCache::new(&config),
                stats: GenerationStats::default(),
                prefilled: 1,
            });
            retire_aborted(
                ledger,
                &mut VecDeque::new(),
                &mut prefilling,
                &mut Vec::new(),
            );
            left = Some(prefilling.is_some());
        },
    );

    assert_eq!(left, Some(false));
    assert!(outcomes[0].tokens.is_empty());
    assert!(outcomes[0].terminal.is_none(), "{:?}", outcomes[0].terminal);
}

#[test]
fn abort_during_prefill_retires_before_the_first_token_ships() {
    let config = test_lite_config();
    let outcomes = run_step(
        vec![request("aborted-in-prefill", 3, 1)],
        &[0],
        |queued, ledger| {
            let mut state = admitted(ledger, queued.into_iter().next().unwrap(), 0, &config);
            assert!(state.emit_token_or_finish(ledger, 12, 0, 0));
        },
    );

    assert!(outcomes[0].tokens.is_empty());
    assert!(outcomes[0].terminal.is_none(), "{:?}", outcomes[0].terminal);
}

#[test]
fn batch_decode_error_retires_all_active_requests() {
    let config = test_lite_config();
    let outcomes = run_step(
        vec![request("first", 3, 8), request("second", 4, 8)],
        &[],
        |queued, ledger| {
            let states: Vec<_> = queued
                .into_iter()
                .map(|queued| admitted(ledger, queued, 1, &config))
                .collect();
            let mut active_remaining = 2;
            retire_rows_with_error(ledger, states, "batch failed", &mut active_remaining, 0);
            assert_eq!(active_remaining, 0);
        },
    );

    for (outcome, prompt) in outcomes.iter().zip([3, 4]) {
        assert!(matches!(
            &outcome.terminal,
            Some(Terminal::Failed { message, prompt_tokens, .. })
                if message == "batch failed" && *prompt_tokens == prompt
        ));
    }
}

#[test]
fn subgroup_decode_error_retires_only_group_rows() {
    let config = test_lite_config();
    let outcomes = run_step(
        vec![
            request("first", 3, 8),
            request("second", 4, 8),
            request("third", 3, 8),
        ],
        &[],
        |queued, ledger| {
            let mut rows: Vec<_> = queued
                .into_iter()
                .map(|queued| admitted(ledger, queued, 2, &config))
                .collect();
            let third = rows.pop().unwrap();
            let first = rows.remove(0);
            let mut active_remaining = 3;
            retire_rows_with_error(
                ledger,
                vec![first, third],
                "group failed",
                &mut active_remaining,
                0,
            );
            assert_eq!(active_remaining, 1);
        },
    );

    assert_failed(&outcomes[0], "group failed");
    assert_written_off(&outcomes[1]);
    assert_failed(&outcomes[2], "group failed");
}

#[test]
fn cross_group_terminal_accounting_uses_shared_active_remaining() {
    let config = test_lite_config();
    let outcomes = run_step(
        vec![
            request("first", 3, 8),
            request("second", 3, 8),
            request("third", 3, 8),
        ],
        &[],
        |queued, ledger| {
            let mut rows: Vec<_> = queued
                .into_iter()
                .map(|queued| admitted(ledger, queued, 2, &config))
                .collect();
            let mut third = rows.pop().unwrap();
            let mut active_remaining = 3;
            retire_rows_with_error(ledger, rows, "group failed", &mut active_remaining, 0);
            assert_eq!(active_remaining, 1);
            assert!(third.emit_token_or_finish(ledger, EOS, active_remaining.saturating_sub(1), 0));
        },
    );

    assert_failed(&outcomes[0], "group failed");
    assert_failed(&outcomes[1], "group failed");
    assert_stopped(&outcomes[2], &[EOS], StopCause::Eos(EOS));
    let payload = http_trace_payload(
        "first",
        &trace(),
        3,
        2,
        FinishReason::Error,
        Some("group failed"),
    );
    assert_eq!(payload["terminal_reason"], "error");
}

#[test]
fn http_trace_payload_includes_error_and_batch_fields() {
    let mut trace = trace();
    trace.note_scheduler_state(4, 2);
    trace.note_decode_step(2, 7.5);
    trace.note_terminal_state(1, 0);

    let payload = http_trace_payload("req-a", &trace, 3, 2, FinishReason::Error, Some("boom"));

    assert_eq!(payload["request_id"], "req-a");
    assert_eq!(payload["finish_reason"], "error");
    assert_eq!(payload["terminal_reason"], "error");
    assert_eq!(payload["prompt_tokens"], 3);
    assert_eq!(payload["completion_tokens"], 2);
    assert_eq!(payload["active_set_size"], 4);
    assert_eq!(payload["active_set_size_max"], 4);
    assert_eq!(payload["pending_queue_size_max"], 2);
    assert_eq!(payload["active_set_size_at_terminal"], 1);
    assert_eq!(payload["pending_queue_size_at_terminal"], 0);
    assert_eq!(payload["healthy_baseline_after_terminal"], false);
    assert_eq!(payload["decode_batch_size_max"], 2);
    assert_eq!(payload["batch_decode_steps"], 1);
    assert_eq!(payload["singleton_decode_steps"], 0);
    assert_eq!(payload["decode_step_count"], 1);
    assert_eq!(payload["first_decode_ms"], 7.5);
    assert_eq!(payload["decode_total_ms"], 7.5);
    assert_eq!(payload["decode_mean_ms"], 7.5);
    assert_eq!(payload["queue_wait_ms"], 1000.0);
    assert_eq!(
        payload["scheduled_to_first_token_ms"],
        serde_json::Value::Null
    );
    assert!(payload["terminal_unix_s"].as_f64().is_some());
    assert!(payload["scheduled_to_terminal_ms"].as_f64().is_some());
    assert_eq!(payload["error"], "boom");
}

#[test]
fn http_trace_payload_counts_total_and_batched_decode_steps() {
    let mut trace = trace();
    trace.first_token_emit_unix_s = Some(5.0);
    trace.note_decode_step(1, 4.0);
    trace.note_decode_step(4, 8.0);

    let payload = http_trace_payload("req-b", &trace, 3, 2, FinishReason::Length, None);

    assert_eq!(payload["decode_step_count"], 2);
    assert_eq!(payload["batch_decode_steps"], 1);
    assert_eq!(payload["singleton_decode_steps"], 1);
    assert_eq!(payload["decode_batch_size_max"], 4);
    assert_eq!(payload["first_decode_ms"], 4.0);
    assert_eq!(payload["decode_total_ms"], 12.0);
    assert_eq!(payload["decode_mean_ms"], 6.0);
    assert_eq!(payload["scheduled_to_first_token_ms"], 3000.0);
}

#[test]
fn terminal_reason_labels_are_machine_readable() {
    let trace = trace();
    let label = |error: &str| {
        http_trace_payload("req", &trace, 2, 1, FinishReason::Error, Some(error))["terminal_reason"]
            .clone()
    };

    assert_eq!(label(&abort_message(1, "token emit")), "cancelled");
    assert_eq!(label(&abort_message(0, "token emit")), "disconnected");
    let unsupported = RejectReason::Unsupported {
        feature: "completion or prompt logprobs".to_string(),
    };
    assert_eq!(label(&unsupported.to_string()), "rejected");
    let context = RejectReason::ContextLength {
        prompt_tokens: 12,
        max_tokens: 5,
        limit: 16,
    };
    assert_eq!(label(&context.to_string()), "rejected");
    assert_eq!(label("batch failed"), "error");

    let length = http_trace_payload("length", &trace, 2, 1, FinishReason::Length, None);
    assert_eq!(length["terminal_reason"], "completed_length");
}

#[test]
fn abort_message_splits_cancel_from_disconnect() {
    assert_eq!(
        abort_message(1, "token emit"),
        "client cancelled before token emit"
    );
    assert_eq!(
        abort_message(0, "scheduled event"),
        "client disconnected before scheduled event"
    );
}

#[test]
fn decode_grouping_batches_same_position_subgroups() {
    assert!(decode_position_groups_for_positions(&[]).is_empty());
    assert_eq!(
        decode_position_groups_for_positions(&[5]),
        vec![DecodePositionGroupPlan {
            position: 5,
            indices: vec![0],
        }]
    );
    assert_eq!(
        decode_position_groups_for_positions(&[7, 7, 7]),
        vec![DecodePositionGroupPlan {
            position: 7,
            indices: vec![0, 1, 2],
        }]
    );
    assert_eq!(
        decode_position_groups_for_positions(&[7, 8, 7, 8, 9]),
        vec![
            DecodePositionGroupPlan {
                position: 7,
                indices: vec![0, 2],
            },
            DecodePositionGroupPlan {
                position: 8,
                indices: vec![1, 3],
            },
            DecodePositionGroupPlan {
                position: 9,
                indices: vec![4],
            },
        ]
    );
}

fn row(label: &str, prompt_len: usize, generated: usize, config: &Config) -> ActiveRequestState {
    active_state(
        RequestId::new(0),
        request(label, prompt_len, 8),
        generated,
        10,
        config,
    )
}

#[test]
fn common_decode_position_detects_only_uniform_positions() {
    let config = test_lite_config();

    let uniform = vec![row("a", 4, 1, &config), row("b", 3, 2, &config)];
    assert_eq!(common_decode_position(&uniform), Some(4));

    let mixed = vec![row("a", 4, 1, &config), row("b", 5, 1, &config)];
    assert_eq!(common_decode_position(&mixed), None);
}

#[test]
fn take_decode_position_groups_preserves_original_indices() {
    let config = test_lite_config();
    let mut active = vec![
        row("a", 4, 1, &config), // position 4
        row("b", 4, 2, &config), // position 5
        row("c", 2, 3, &config), // position 4
    ];

    let groups = take_decode_position_groups(&mut active);

    assert!(active.is_empty());
    assert_eq!(groups.len(), 2);
    assert!(
        groups[0]
            .rows
            .iter()
            .all(|(_, state)| state.next_decode_position() == 4)
    );
    assert_eq!(
        groups[0]
            .rows
            .iter()
            .map(|(idx, _)| *idx)
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(groups[1].rows[0].1.next_decode_position(), 5);
    assert_eq!(
        groups[1]
            .rows
            .iter()
            .map(|(idx, _)| *idx)
            .collect::<Vec<_>>(),
        vec![1]
    );
}

#[test]
fn restore_surviving_rows_keeps_original_active_order() {
    let config = test_lite_config();
    let survivors = vec![
        (3, row("d", 5, 1, &config)),
        (1, row("b", 4, 1, &config)),
        (0, row("a", 3, 1, &config)),
    ];

    let restored = restore_surviving_rows(survivors);

    assert_eq!(
        restored
            .iter()
            .map(|state| state.label.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b", "d"]
    );
}
