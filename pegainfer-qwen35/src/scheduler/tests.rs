use std::time::Duration;

use pegainfer_frontend::engine::EosPolicy;
use pegainfer_frontend::engine::RequestUpdate;
use pegainfer_frontend::engine::StepReceiver;
use pegainfer_frontend::engine::StopCause;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::engine::drive;

use super::*;

fn test_request(label: &str, prompt_tokens: Vec<u32>, max_tokens: usize) -> Request {
    Request {
        prompt_tokens,
        params: SamplingParams {
            ignore_eos: true,
            ..SamplingParams::default()
        },
        history_tokens: None,
        history_marks: Vec::new(),
        stop_policy: StopPolicy::new(EosPolicy::Ignore, vec![]),
        max_tokens,
        lora_adapter: None,
        kv_transfer_params: None,
        logprobs: None,
        prompt_logprobs: None,
        trace_parent: None,
        client_label: Some(Arc::from(label)),
    }
}

// The production driver owns registration and commit even in these tests.
fn run_step<F>(requests: Vec<Request>, aborted: &[usize], step: F) -> Vec<RequestUpdate>
where
    F: FnOnce(Vec<QueuedRequest>, &mut RequestLedger) -> Result<()> + Send,
{
    struct TestStep<F> {
        pending: Vec<QueuedRequest>,
        step: Option<F>,
    }
    impl<F> Scheduler for TestStep<F>
    where
        F: FnOnce(Vec<QueuedRequest>, &mut RequestLedger) -> Result<()> + Send,
    {
        fn submit(&mut self, request: QueuedRequest) {
            self.pending.push(request);
        }
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
            self.step.take().expect("one test step")(std::mem::take(&mut self.pending), ledger)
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
            pending: Vec::new(),
            step: Some(step),
        },
        wiring,
    );
    let mut updates = Vec::new();
    while let Ok(step) = steps.try_recv() {
        updates.extend(step.updates);
    }
    updates
}

fn active_request(
    req: QueuedRequest,
    worker_id: u64,
    ledger: &mut RequestLedger,
) -> ActiveRequest35 {
    ledger.admit(req.id);
    ledger.push_tokens(req.id, &[1], &[None]);
    ActiveRequest35 {
        id: req.id,
        client_label: req.request.client_label,
        backend_state: ActiveBackendState::Tp {
            request_id: RequestId::new(worker_id),
            slot_idx: 0,
        },
        last_token: 1,
        max_tokens: req.request.max_tokens,
        prompt_len: req.request.prompt_tokens.len(),
        params: req.request.params,
        stop_policy: req.request.stop_policy,
        logprobs: req.request.logprobs,
    }
}

fn prefilling_request(
    req: QueuedRequest,
    worker_id: u64,
    ledger: &mut RequestLedger,
) -> PrefillingRequest35 {
    ledger.admit(req.id);
    PrefillingRequest35 {
        req,
        backend_state: PrefillBackendState::Tp {
            request_id: RequestId::new(worker_id),
        },
        cursor: 0,
        step_chunk: 0,
    }
}

#[derive(Default)]
struct LifecycleTestBackend {
    stop_token: Option<u32>,
    fail_active_drop: bool,
    fail_prefill_drop: bool,
    active_drops: Vec<RequestId>,
    prefill_drops: Vec<(RequestId, DropExpectation)>,
}

impl DecodeDispatchBackend for LifecycleTestBackend {
    fn is_stop_token(&self, token: u32) -> bool {
        self.stop_token == Some(token)
    }
    fn take_active_request(
        &mut self,
        active: &mut Vec<ActiveRequest35>,
        idx: usize,
    ) -> ActiveRequest35 {
        active.swap_remove(idx)
    }
    fn drop_active_state(&mut self, state: ActiveBackendState) -> Result<()> {
        let ActiveBackendState::Tp { request_id, .. } = state else {
            panic!("expected TP active state");
        };
        self.active_drops.push(request_id);
        anyhow::ensure!(!self.fail_active_drop, "injected active drop failure");
        Ok(())
    }
}

impl PrefillPromoteBackend for LifecycleTestBackend {
    fn is_stop_token(&self, token: u32) -> bool {
        self.stop_token == Some(token)
    }
    fn promote_prefill_state(&mut self, _: usize, _: PrefillBackendState) -> ActiveBackendState {
        panic!("completion lifecycle test must not promote prefill state")
    }
    fn drop_prefill_state(
        &mut self,
        state: PrefillBackendState,
        expectation: DropExpectation,
    ) -> Result<()> {
        let PrefillBackendState::Tp { request_id } = state else {
            panic!("expected TP prefill state");
        };
        self.prefill_drops.push((request_id, expectation));
        anyhow::ensure!(!self.fail_prefill_drop, "injected prefill drop failure");
        Ok(())
    }
}

#[test]
fn closed_pending_work_is_pruned() {
    let updates = run_step(
        vec![
            test_request("closed", vec![1], 1),
            test_request("open", vec![1], 1),
        ],
        &[0],
        |mut pending, ledger| {
            prune_closed_requests(
                &mut LifecycleTestBackend::default(),
                &mut [Vec::new(), Vec::new()],
                &mut Vec::new(),
                &mut pending,
                ledger,
            )?;
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].request.client_label.as_deref(), Some("open"));
            ledger.retire(pending[0].id);
            Ok(())
        },
    );
    assert!(updates.is_empty());
}

#[test]
fn closed_resident_work_is_pruned() {
    let updates = run_step(
        vec![
            test_request("active-closed", vec![1], 8),
            test_request("active-open", vec![1], 8),
            test_request("prefill-closed", vec![1], 1),
            test_request("pending-open", vec![1], 1),
        ],
        &[0, 2],
        |requests, ledger| {
            let mut requests = requests.into_iter();
            let mut active = [
                vec![
                    active_request(requests.next().unwrap(), 10, ledger),
                    active_request(requests.next().unwrap(), 11, ledger),
                ],
                Vec::new(),
            ];
            let mut prefilling = vec![prefilling_request(requests.next().unwrap(), 12, ledger)];
            let mut pending: Vec<_> = requests.collect();
            let mut backend = LifecycleTestBackend::default();
            prune_closed_requests(
                &mut backend,
                &mut active,
                &mut prefilling,
                &mut pending,
                ledger,
            )?;
            assert_eq!(active[0].len(), 1);
            assert_eq!(active[0][0].client_label.as_deref(), Some("active-open"));
            assert!(prefilling.is_empty());
            assert_eq!(backend.active_drops, vec![RequestId::new(10)]);
            assert_eq!(
                backend.prefill_drops,
                vec![(RequestId::new(12), DropExpectation::MustExist)]
            );
            ledger.retire(active[0][0].id);
            ledger.retire(pending[0].id);
            Ok(())
        },
    );
    assert!(updates.is_empty());
}

#[test]
fn closed_resident_work_is_pruned_across_both_cohorts() {
    let updates = run_step(
        vec![
            test_request("cohort-a-closed", vec![1], 8),
            test_request("cohort-a-open", vec![1], 8),
            test_request("cohort-b-closed", vec![1], 8),
            test_request("cohort-b-open", vec![1], 8),
        ],
        &[0, 2],
        |requests, ledger| {
            let mut requests = requests.into_iter();
            let mut active = [
                vec![
                    active_request(requests.next().unwrap(), 20, ledger),
                    active_request(requests.next().unwrap(), 21, ledger),
                ],
                vec![
                    active_request(requests.next().unwrap(), 30, ledger),
                    active_request(requests.next().unwrap(), 31, ledger),
                ],
            ];
            let mut prefilling = Vec::new();
            let mut pending: Vec<QueuedRequest> = Vec::new();
            let mut backend = LifecycleTestBackend::default();
            prune_closed_requests(
                &mut backend,
                &mut active,
                &mut prefilling,
                &mut pending,
                ledger,
            )?;
            assert_eq!(active[0].len(), 1);
            assert_eq!(active[0][0].client_label.as_deref(), Some("cohort-a-open"));
            assert_eq!(active[1].len(), 1);
            assert_eq!(active[1][0].client_label.as_deref(), Some("cohort-b-open"));
            assert_eq!(
                backend.active_drops,
                vec![RequestId::new(20), RequestId::new(30)]
            );
            ledger.retire(active[0][0].id);
            ledger.retire(active[1][0].id);
            Ok(())
        },
    );
    assert!(updates.is_empty());
}

#[test]
fn decode_eos_waits_for_drop_before_finished() {
    let mut request = test_request("decode-eos", vec![1], 8);
    request.params.ignore_eos = false;
    request.stop_policy = StopPolicy::default();
    let updates = run_step(vec![request], &[], |mut requests, ledger| {
        let mut active = vec![active_request(requests.remove(0), 30, ledger)];
        let mut backend = LifecycleTestBackend {
            stop_token: Some(9),
            ..Default::default()
        };
        dispatch_decode_tokens(&mut backend, &mut active, &[9], &[None], ledger)?;
        assert!(active.is_empty());
        assert_eq!(backend.active_drops, vec![RequestId::new(30)]);
        Ok(())
    });
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].tokens, vec![1, 9]);
    assert!(matches!(
        updates[0].terminal,
        Some(Terminal::Finished {
            reason: FinishReason::Stop,
            completion_tokens: 2,
            stop_cause: Some(StopCause::Eos(9)),
            ..
        })
    ));
}

#[test]
fn decode_stop_policies_survive_batch_compaction() {
    let mut explicit = test_request("explicit-eos", vec![1], 2);
    explicit.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![9]);
    explicit.logprobs = Some(0);
    let mut continuing = test_request("ignore-eos", vec![1], 3);
    continuing.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![7]);
    continuing.logprobs = Some(0);
    let updates = run_step(vec![explicit, continuing], &[], |requests, ledger| {
        let mut active: Vec<_> = requests
            .into_iter()
            .enumerate()
            .map(|(index, request)| active_request(request, 40 + index as u64, ledger))
            .collect();
        let mut backend = LifecycleTestBackend {
            stop_token: Some(9),
            ..Default::default()
        };
        let logprobs = [-0.25, -0.5].map(|logprob| {
            Some(TokenLogprob {
                logprob,
                rank: 1,
                top_logprobs: vec![],
            })
        });
        dispatch_decode_tokens(&mut backend, &mut active, &[9, 9], &logprobs, ledger)?;
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].client_label.as_deref(), Some("ignore-eos"));
        dispatch_decode_tokens(
            &mut backend,
            &mut active,
            &[7],
            &[Some(TokenLogprob {
                logprob: -0.75,
                rank: 1,
                top_logprobs: vec![],
            })],
            ledger,
        )
    });
    assert_eq!(updates.len(), 2);
    for (id, tokens, logprobs, trigger) in [
        (0, vec![1, 9], vec![None, Some(-0.25)], 9),
        (1, vec![1, 9, 7], vec![None, Some(-0.5), Some(-0.75)], 7),
    ] {
        let update = updates
            .iter()
            .find(|update| update.id == FrontendRequestId::new(id))
            .unwrap();
        assert_eq!(update.tokens, tokens);
        assert_eq!(
            update
                .logprobs
                .iter()
                .map(|entry| entry.as_ref().map(|entry| entry.logprob))
                .collect::<Vec<_>>(),
            logprobs
        );
        assert!(matches!(
            update.terminal,
            Some(Terminal::Finished {
                reason: FinishReason::Stop,
                stop_cause: Some(StopCause::Token(token)),
                ..
            }) if token == trigger
        ));
    }
}

#[test]
fn decode_length_waits_for_drop_before_token_and_finished() {
    let updates = run_step(
        vec![test_request("decode-length", vec![1], 2)],
        &[],
        |mut requests, ledger| {
            let mut active = vec![active_request(requests.remove(0), 31, ledger)];
            let mut backend = LifecycleTestBackend::default();
            dispatch_decode_tokens(&mut backend, &mut active, &[7], &[None], ledger)?;
            assert!(active.is_empty());
            assert_eq!(backend.active_drops, vec![RequestId::new(31)]);
            Ok(())
        },
    );
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].tokens, vec![1, 7]);
    assert!(matches!(
        updates[0].terminal,
        Some(Terminal::Finished {
            reason: FinishReason::Length,
            completion_tokens: 2,
            stop_cause: None,
            ..
        })
    ));
}

#[test]
fn decode_completion_drop_failure_publishes_only_terminal_error() {
    let updates = run_step(
        vec![test_request("decode-drop-failure", vec![1], 2)],
        &[],
        |mut requests, ledger| {
            let mut active = vec![active_request(requests.remove(0), 32, ledger)];
            let id = active[0].id;
            let mut backend = LifecycleTestBackend {
                fail_active_drop: true,
                ..Default::default()
            };
            let result = dispatch_decode_tokens(&mut backend, &mut active, &[7], &[None], ledger);
            assert!(result.is_err());
            assert!(active.is_empty());
            assert_eq!(backend.active_drops, vec![RequestId::new(32)]);
            assert_eq!(
                ledger.completion_tokens(id),
                1,
                "failed retirement must not commit the final token"
            );
            result
        },
    );
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].tokens, vec![1]);
    assert!(updates[0].terminal.is_none());
    assert!(updates[1].tokens.is_empty());
    assert!(matches!(&updates[1].terminal,
        Some(Terminal::Failed { message, completion_tokens: 1, .. })
        if message.contains("injected active drop failure")
    ));
}

#[test]
fn immediate_prefill_completion_waits_for_drop() {
    let updates = run_step(
        vec![test_request("prefill-length", vec![1], 1)],
        &[],
        |mut requests, ledger| {
            let mut request = prefilling_request(requests.remove(0), 33, ledger);
            request.step_chunk = 1;
            let chunk = ScheduledChunk::from(vec![request]);
            let mut active = [Vec::new(), Vec::new()];
            let mut prefilling = Vec::new();
            let mut backend = LifecycleTestBackend::default();
            promote_or_requeue(
                &mut backend,
                &mut active,
                &mut prefilling,
                chunk,
                &PrefillStepArtifacts::Single {
                    tokens: vec![11],
                    logprobs: vec![None],
                },
                ledger,
            )?;
            assert!(active[0].is_empty() && active[1].is_empty());
            assert!(prefilling.is_empty());
            assert_eq!(
                backend.prefill_drops,
                vec![(RequestId::new(33), DropExpectation::MustExist)]
            );
            Ok(())
        },
    );
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].tokens, vec![11]);
    assert!(matches!(
        updates[0].terminal,
        Some(Terminal::Finished {
            reason: FinishReason::Length,
            stop_cause: None,
            completion_tokens: 1,
            ..
        })
    ));
}

#[test]
fn immediate_prefill_stop_keeps_trigger_and_logprob_at_length_limit() {
    let mut request = test_request("prefill-stop", vec![1], 1);
    request.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![11]);
    request.logprobs = Some(0);
    let updates = run_step(vec![request], &[], |mut requests, ledger| {
        let mut request = prefilling_request(requests.remove(0), 41, ledger);
        request.step_chunk = 1;
        promote_or_requeue(
            &mut LifecycleTestBackend::default(),
            &mut [Vec::new(), Vec::new()],
            &mut Vec::new(),
            ScheduledChunk::from(vec![request]),
            &PrefillStepArtifacts::Single {
                tokens: vec![11],
                logprobs: vec![Some(TokenLogprob {
                    logprob: -0.125,
                    rank: 1,
                    top_logprobs: vec![],
                })],
            },
            ledger,
        )
    });
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].tokens, vec![11]);
    assert_eq!(
        updates[0].logprobs[0].as_ref().unwrap().logprob.to_bits(),
        (-0.125_f32).to_bits()
    );
    assert!(matches!(
        updates[0].terminal,
        Some(Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(StopCause::Token(11)),
            ..
        })
    ));
}

#[test]
fn immediate_prefill_drop_failure_publishes_only_terminal_error() {
    let updates = run_step(
        vec![
            test_request("prefill-drop-failure", vec![1], 1),
            test_request("remaining-scheduled", vec![1], 1),
        ],
        &[],
        |requests, ledger| {
            let mut requests = requests.into_iter();
            let mut first = prefilling_request(requests.next().unwrap(), 34, ledger);
            let id = first.req.id;
            first.step_chunk = 1;
            let mut second = prefilling_request(requests.next().unwrap(), 35, ledger);
            second.step_chunk = 1;
            let mut active = [Vec::new(), Vec::new()];
            let mut prefilling = Vec::new();
            let mut backend = LifecycleTestBackend {
                fail_prefill_drop: true,
                ..Default::default()
            };
            let result = promote_or_requeue(
                &mut backend,
                &mut active,
                &mut prefilling,
                ScheduledChunk::from(vec![first, second]),
                &PrefillStepArtifacts::Single {
                    tokens: vec![12, 13],
                    logprobs: vec![None, None],
                },
                ledger,
            );
            assert!(result.is_err());
            assert_eq!(ledger.completion_tokens(id), 0);
            assert_eq!(
                backend.prefill_drops,
                vec![(RequestId::new(34), DropExpectation::MustExist)]
            );
            result
        },
    );
    for raw_id in 0..2 {
        let request_updates: Vec<_> = updates
            .iter()
            .filter(|update| update.id == FrontendRequestId::new(raw_id))
            .collect();
        let tokens: Vec<_> = request_updates
            .iter()
            .flat_map(|update| &update.tokens)
            .copied()
            .collect();
        assert!(tokens.is_empty());
        let terminals: Vec<_> = request_updates
            .iter()
            .filter_map(|update| update.terminal.as_ref())
            .collect();
        assert_eq!(terminals.len(), 1);
        assert!(matches!(terminals[0], Terminal::Failed { message, .. }
            if message.contains("injected prefill drop failure")));
    }
}

/// Step ends of a lone prompt whose every step gets the whole budget.
fn prefill_step_ends(
    prompt_len: usize,
    budget: usize,
    history_tokens: Option<usize>,
    stride: Option<usize>,
) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut cursor = 0;
    while cursor < prompt_len {
        let chunk = budget.min(prompt_len - cursor);
        cursor += prefill_step_chunk(cursor, chunk, prompt_len, history_tokens, stride);
        ends.push(cursor);
    }
    ends
}

#[test]
fn prefix_cache_steps_end_at_budget_boundaries() {
    let stride = Some(crate::prefix_cache::SNAPSHOT_STRIDE_TOKENS);
    // The last boundary is already a step end: the cache-off forwards.
    let cache_off = prefill_step_ends(4160, 1024, None, None);
    assert_eq!(cache_off, [1024, 2048, 3072, 4096, 4160]);
    assert_eq!(prefill_step_ends(4160, 1024, None, stride), cache_off);
    // One extra stop at the prompt's last boundary.
    assert_eq!(
        prefill_step_ends(4000, 1024, None, stride),
        [1024, 2048, 3072, 3840, 4000]
    );
    // `history_tokens` keeps the stop out of the generation prompt; oversized hints clamp.
    assert_eq!(
        prefill_step_ends(4100, 1024, Some(4094), stride),
        [1024, 2048, 3072, 3840, 4100]
    );
    assert_eq!(
        prefill_step_ends(576, 1024, Some(10_000), stride),
        [512, 576]
    );
    // Unfinished steps round down; boundary-length and short prompts run whole.
    assert_eq!(
        prefill_step_ends(2112, 1000, None, stride),
        [768, 1536, 2048, 2112]
    );
    assert_eq!(prefill_step_ends(512, 1024, None, stride), [512]);
    assert_eq!(prefill_step_ends(100, 1024, None, stride), [100]);
    // A budget below the stride still progresses, landing on boundaries where it can.
    assert_eq!(
        prefill_step_ends(512, 128, None, stride),
        [128, 256, 384, 512]
    );
}

#[test]
fn take_prefill_chunks_cuts_each_request_on_its_own_prompt() {
    let stride = Some(crate::prefix_cache::SNAPSHOT_STRIDE_TOKENS);
    let at = |id: u64, prompt_len: usize, history_tokens: Option<usize>, cursor: usize| {
        let mut request = test_request("prefilling", vec![1; prompt_len], 2);
        request.history_tokens = history_tokens;
        PrefillingRequest35 {
            req: QueuedRequest {
                id: FrontendRequestId::new(id),
                request,
            },
            backend_state: PrefillBackendState::Tp {
                request_id: RequestId::new(id),
            },
            cursor,
            step_chunk: 0,
        }
    };
    let step_chunks = |mut prefilling: Vec<PrefillingRequest35>| {
        let queue: Vec<PrefillQueueState> = prefilling
            .iter()
            .map(|p| PrefillQueueState {
                cursor: p.cursor,
                remaining_tokens: p.req.request.prompt_tokens.len().saturating_sub(p.cursor),
            })
            .collect();
        let plan = plan_step(1, 1024, 64, &queue, StepPolicy::Fixed);
        take_prefill_chunks(&mut prefilling, &plan, stride)
            .iter()
            .map(|p| p.step_chunk)
            .collect::<Vec<_>>()
    };
    // The request's own hint places its stop; the step holds the whole budget.
    assert_eq!(
        step_chunks(vec![at(0, 4100, Some(4094), 3072), at(1, 4160, None, 0)]),
        [768]
    );
    // A finished chat turn leaves a 764-token share that rounds down to 512.
    assert_eq!(
        step_chunks(vec![at(0, 4100, Some(4094), 3840), at(1, 4160, None, 0)]),
        [260, 512]
    );
    // A 124-token share cannot reach the next boundary and runs unaligned.
    assert_eq!(
        step_chunks(vec![at(0, 900, None, 0), at(1, 4160, None, 256)]),
        [768, 124]
    );
}

#[test]
fn send_rejection_reports_lifetime_kv_and_context_limits() {
    let rejection_reason = |reason, max_tokens| {
        let updates = run_step(
            vec![test_request("rejected", vec![1; 16], max_tokens)],
            &[],
            move |requests, ledger| {
                send_rejection(&requests[0], reason, ledger);
                Ok(())
            },
        );
        assert_eq!(updates.len(), 1);
        match updates.into_iter().next().unwrap().terminal {
            Some(Terminal::Rejected {
                reason,
                prompt_tokens: 16,
            }) => reason,
            other => panic!("expected rejection, got {other:?}"),
        }
    };
    assert_eq!(
        rejection_reason(RejectReason::KvBudget, 49),
        pegainfer_frontend::engine::RejectReason::KvBudget {
            prompt_tokens: 16,
            worst_case_tokens: 65,
        }
    );
    assert_eq!(
        rejection_reason(RejectReason::ContextLength { limit: 32 }, 17),
        pegainfer_frontend::engine::RejectReason::ContextLength {
            prompt_tokens: 16,
            max_tokens: 17,
            limit: 32,
        }
    );
}

#[test]
fn prompt_logprobs_filter_rejects_unsupported_requests() {
    let mut unsupported = test_request("unsupported-prompt-logprobs", vec![1, 2, 3], 4);
    unsupported.prompt_logprobs = Some(0);
    let updates = run_step(
        vec![unsupported, test_request("regular", vec![1], 1)],
        &[],
        |mut pending, ledger| {
            reject_unsupported_prompt_logprobs(&mut pending, ledger);
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].request.client_label.as_deref(), Some("regular"));
            ledger.retire(pending[0].id);
            Ok(())
        },
    );
    assert_eq!(updates.len(), 1);
    assert!(matches!(&updates[0].terminal, Some(Terminal::Rejected {
        reason: pegainfer_frontend::engine::RejectReason::Unsupported { feature }, prompt_tokens: 3,
    }) if feature == "prompt_logprobs"));
}

struct HostRun {
    cached_tokens: usize,
    tokens: Vec<u32>,
}

fn finish_one(
    handle: &mut pegainfer_frontend::engine::SchedulerHandle,
    steps: &mut StepReceiver,
    request: pegainfer_frontend::engine::Request,
) -> HostRun {
    let control = handle.submit(request);
    let mut cached_tokens = 0;
    let mut tokens = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match steps.try_recv() {
            Ok(step) => {
                for update in step.updates {
                    if update.id != control.id() {
                        continue;
                    }
                    tokens.extend(update.tokens);
                    if let Some(hit) = update.cached_tokens {
                        cached_tokens = hit;
                    }
                    if let Some(Terminal::Finished { .. }) = update.terminal {
                        return HostRun {
                            cached_tokens,
                            tokens,
                        };
                    }
                }
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for host snapshot request"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                panic!("scheduler exited before host snapshot request finished")
            }
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices and Qwen3.5 weights"]
fn tp2_scheduler_runs_forced_mixed_steps() {
    let Some(model_path) =
        crate::test_fixture::model_path_or_skip("tp2_scheduler_runs_forced_mixed_steps")
    else {
        return;
    };
    let mut engine = start_tp_with_capacity(
        &model_path,
        42,
        &[0, 1],
        2,
        2,
        None,
        1,
        false,
        0,
        StepPolicy::Fixed,
        None,
        0,
    )
    .expect("start TP2 scheduler");
    let LiveScheduler {
        mut handle, join, ..
    } = engine.schedulers.remove(0);
    let mut steps = handle.take_steps().unwrap();
    let decode = handle.submit(test_request("mixed-active", vec![151_646], 8));
    let prefill = handle.submit(test_request("mixed-prefill", vec![151_646, 9707], 2));
    let ids = [decode.id(), prefill.id()];
    let expected = [8, 2];
    let mut finished = [false, false];
    let deadline = Instant::now() + Duration::from_secs(30);
    while !finished.iter().all(|done| *done) {
        match steps.try_recv() {
            Ok(step) => {
                for update in step.updates {
                    let index = ids
                        .iter()
                        .position(|id| *id == update.id)
                        .expect("unknown request id");
                    if let Some(terminal) = update.terminal {
                        assert!(
                            matches!(terminal, Terminal::Finished { reason: FinishReason::Length, completion_tokens, .. }
                        if completion_tokens == expected[index])
                        );
                        finished[index] = true;
                    }
                }
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for mixed requests"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                panic!("scheduler exited before mixed requests finished")
            }
        }
    }
    drop(handle);
    join.join().expect("scheduler thread panicked");
}

#[test]
#[ignore = "requires two CUDA devices and Qwen3.5 weights"]
fn tp2_host_snapshot_spill_and_hit() {
    let Some(model_path) =
        crate::test_fixture::model_path_or_skip("tp2_host_snapshot_spill_and_hit")
    else {
        return;
    };
    // 64 MiB is two GPU snapshots for Qwen3.5-4B TP2. Three distinct
    // prefixes force one GPU snapshot into the host slab; re-requesting the
    // first prefix then has to restore from host.
    let mut engine = start_tp_with_capacity(
        &model_path,
        42,
        &[0, 1],
        2,
        2,
        None,
        1,
        false,
        64 << 20,
        StepPolicy::Fixed,
        None,
        64 << 20,
    )
    .expect("start TP2 host-snapshot scheduler");
    let LiveScheduler {
        mut handle, join, ..
    } = engine.schedulers.remove(0);
    let mut steps = handle.take_steps().unwrap();

    let prompt_a = vec![151_646; 320];
    let prompt_b = vec![9707; 320];
    let prompt_c = vec![12_345; 320];
    let run_a = finish_one(
        &mut handle,
        &mut steps,
        test_request("host-a", prompt_a.clone(), 8),
    );
    assert_eq!(run_a.cached_tokens, 0);
    let run_b = finish_one(&mut handle, &mut steps, test_request("host-b", prompt_b, 8));
    assert_eq!(run_b.cached_tokens, 0);
    let run_c = finish_one(&mut handle, &mut steps, test_request("host-c", prompt_c, 8));
    assert_eq!(run_c.cached_tokens, 0);
    let run_a2 = finish_one(
        &mut handle,
        &mut steps,
        test_request("host-a-again", prompt_a, 8),
    );
    assert_eq!(run_a2.cached_tokens, 256);
    assert_eq!(
        run_a2.tokens, run_a.tokens,
        "TP host restore must reproduce the cold output"
    );

    drop(handle);
    join.join().expect("scheduler thread panicked");
}
