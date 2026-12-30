//! Contract tests: drive a full `Qwen3Scheduler` through the engine
//! contract (submit → step stream → terminal) with a fake executor.
//! These pin the protocol a frontend can rely on, not scheduler internals.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use pegainfer_frontend::engine::Engine;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::LiveScheduler;
use pegainfer_frontend::engine::LoadLoraAdapterRequest;
use pegainfer_frontend::engine::LoraClient;
use pegainfer_frontend::engine::LoraControlError;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestControl;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestUpdate;
use pegainfer_frontend::engine::StepReceiver;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::engine::UnloadLoraAdapterRequest;

use super::Qwen3Scheduler;
use super::grammar::GrammarWorker;
use super::start_with_executor;
use crate::scheduler::DEFAULT_MAX_PREFILL_TOKENS;
use crate::scheduler::test_support::AsyncPrefillGate;
use crate::scheduler::test_support::FakeExecutor;
use crate::scheduler::test_support::request;
use crate::scheduler::test_support::request_with_lora;

fn launch(
    executor: FakeExecutor,
    lora_control: bool,
) -> (LiveScheduler, Option<LoraClient>, StepCollector) {
    let mut engine: Engine =
        start_with_executor(executor, 42, DEFAULT_MAX_PREFILL_TOKENS, lora_control, None);
    let mut scheduler = engine.schedulers.remove(0);
    let steps = scheduler
        .handle
        .take_steps()
        .expect("a fresh scheduler yields its step stream once");
    (scheduler, engine.lora, StepCollector::new(steps))
}

/// Demultiplex the step stream per request, preserving each request's update
/// order. Tests await one request's next update without dropping interleaved
/// updates of others.
struct StepCollector {
    steps: StepReceiver,
    buffered: HashMap<RequestId, VecDeque<RequestUpdate>>,
}

impl StepCollector {
    fn new(steps: StepReceiver) -> Self {
        Self {
            steps,
            buffered: HashMap::new(),
        }
    }

    fn next_for(&mut self, id: RequestId) -> RequestUpdate {
        loop {
            if let Some(update) = self.buffered.get_mut(&id).and_then(VecDeque::pop_front) {
                return update;
            }
            let step = self
                .steps
                .blocking_recv()
                .expect("step stream closed while awaiting an update");
            for update in step.updates {
                self.buffered
                    .entry(update.id)
                    .or_default()
                    .push_back(update);
            }
        }
    }

    /// Fold this request's stream to its end: all tokens in order plus the
    /// terminal. Panics if the stream closes without a terminal.
    fn collect_terminal(&mut self, id: RequestId) -> (Vec<u32>, Terminal) {
        let (tokens, _, terminal) = self.collect_terminal_with_logprobs(id);
        (tokens, terminal)
    }

    fn collect_terminal_with_logprobs(
        &mut self,
        id: RequestId,
    ) -> (
        Vec<u32>,
        Vec<Option<pegainfer_frontend::engine::TokenLogprob>>,
        Terminal,
    ) {
        let mut tokens = Vec::new();
        let mut logprobs = Vec::new();

        loop {
            let update = self.next_for(id);
            tokens.extend_from_slice(&update.tokens);
            logprobs.extend(update.logprobs);

            if let Some(terminal) = update.terminal {
                return (tokens, logprobs, terminal);
            }
        }
    }

    /// Drain the remaining stream (until the scheduler is gone) and return
    /// every terminal seen for `ids`. For asserting silence after an abort.
    fn drain_terminals_for(&mut self, ids: &[RequestId]) -> Vec<Terminal> {
        let mut terminals: Vec<Terminal> = ids
            .iter()
            .flat_map(|id| self.buffered.remove(id).unwrap_or_default())
            .filter_map(|update| update.terminal)
            .collect();
        while let Some(step) = self.steps.blocking_recv() {
            for update in step.updates {
                if ids.contains(&update.id)
                    && let Some(terminal) = update.terminal
                {
                    terminals.push(terminal);
                }
            }
        }
        terminals
    }
}

fn wait_until(timeout: Duration, mut predicate: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if predicate() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

#[test]
fn request_stop_token_beats_length_during_prefill_when_eos_is_ignored() {
    let executor = FakeExecutor::new(4, Arc::new(Mutex::new(Vec::new()))).with_logprobs();
    let (partition, _lora, mut steps) = launch(executor, false);

    let mut req = request(16, 1);
    req.stop_policy = pegainfer_frontend::engine::StopPolicy::new(
        pegainfer_frontend::engine::EosPolicy::Ignore,
        vec![100],
    );

    let control = partition.handle.submit(req);
    let (tokens, logprobs, terminal) = steps.collect_terminal_with_logprobs(control.id());

    assert_eq!(tokens, vec![100]);
    assert_eq!(logprobs.len(), 1);
    assert!((logprobs[0].as_ref().expect("stop-token logprob").logprob + 0.1).abs() < f32::EPSILON);
    assert!(matches!(
        terminal,
        Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(pegainfer_frontend::engine::StopCause::Token(100)),
            completion_tokens: 1,
            ..
        }
    ));
}

#[test]
fn request_stop_token_beats_length_during_decode_when_eos_is_ignored() {
    let executor = FakeExecutor::new(4, Arc::new(Mutex::new(Vec::new()))).with_logprobs();
    let (partition, _lora, mut steps) = launch(executor, false);

    let mut req = request(16, 2);
    req.stop_policy = pegainfer_frontend::engine::StopPolicy::new(
        pegainfer_frontend::engine::EosPolicy::Ignore,
        vec![200],
    );

    let control = partition.handle.submit(req);
    let (tokens, logprobs, terminal) = steps.collect_terminal_with_logprobs(control.id());

    assert_eq!(tokens, vec![100, 200]);
    assert_eq!(logprobs.len(), 2);
    assert!((logprobs[1].as_ref().expect("stop-token logprob").logprob + 0.2).abs() < f32::EPSILON);
    assert!(matches!(
        terminal,
        Terminal::Finished {
            reason: FinishReason::Stop,
            stop_cause: Some(pegainfer_frontend::engine::StopCause::Token(200)),
            completion_tokens: 2,
            ..
        }
    ));
}

#[test]
fn unknown_lora_request_is_rejected_without_blocking_base_request() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(4, dropped);
    let (partition, _lora, mut steps) = launch(executor, false);

    let unknown = partition
        .handle
        .submit(request_with_lora(16, 1, Some("missing-adapter")));
    let base = partition.handle.submit(request_with_lora(16, 1, None));

    let (tokens, terminal) = steps.collect_terminal(unknown.id());
    assert!(tokens.is_empty());
    match terminal {
        Terminal::Rejected {
            reason: RejectReason::UnknownLoraAdapter { name },
            prompt_tokens,
        } => {
            assert_eq!(name, "missing-adapter");
            assert_eq!(prompt_tokens, 16);
        }
        other => panic!("unknown adapter request should be rejected, got {other:?}"),
    }

    let (tokens, terminal) = steps.collect_terminal(base.id());
    assert_eq!(
        tokens,
        vec![101],
        "base request should still run after unknown adapter rejection"
    );
    assert!(matches!(terminal, Terminal::Finished { .. }));
}

#[test]
fn stalled_grammar_worker_allows_normal_requests_and_cancellation() {
    // Keep the receiver here so no compilation can finish. Fill the channel
    // plus one request that must wait on the scheduler side.
    let (worker, jobs) = GrammarWorker::channel(7);
    let count = jobs.max_capacity() + 1;
    let executor = FakeExecutor::new(4, Arc::new(Mutex::new(Vec::new()))).with_stop_token(7);
    let mut scheduler = Qwen3Scheduler::new(executor, 42, DEFAULT_MAX_PREFILL_TOKENS, 4, None);
    scheduler.grammar_worker = Some(worker);
    let mut live = pegainfer_frontend::engine::spawn_scheduler("test-grammar", scheduler);
    let mut steps = StepCollector::new(live.handle.take_steps().unwrap());
    let queued: Vec<_> = (0..count)
        .map(|_| {
            live.handle.submit_with_grammar(
                request(16, 1),
                pegainfer_frontend::sampler::GrammarConstraint::JsonObject,
            )
        })
        .collect();
    let normal = live.handle.submit(request(16, 1));
    assert!(wait_until(Duration::from_secs(2), || {
        let metrics = live.handle.metrics();
        metrics.num_waiting_reqs == count as u64
            && metrics
                .prefix_cache
                .is_some_and(|cache| cache.queries == 16)
    }));
    assert!(matches!(
        steps.collect_terminal(normal.id()).1,
        Terminal::Finished { .. }
    ));
    queued[0].abort();
    queued[count - 1].abort();
    assert!(wait_until(Duration::from_secs(2), || live
        .handle
        .metrics()
        .num_waiting_reqs
        == (count - 2) as u64));

    // A stopped worker must answer every non-cancelled request, even on
    // shutdown. It is an engine failure, not a client grammar error.
    drop(jobs);
    drop(live.handle);
    for ctl in &queued[1..count - 1] {
        assert!(matches!(
            steps.collect_terminal(ctl.id()).1,
            Terminal::Failed { .. }
        ));
    }
    assert!(
        steps
            .drain_terminals_for(&[queued[0].id(), queued[count - 1].id()])
            .is_empty()
    );
    live.join.join().unwrap();
}

#[test]
fn standalone_prefill_error_preserves_the_running_decode() {
    let gate = Arc::new(AsyncPrefillGate::default());
    gate.hold_prefill.store(true, Ordering::SeqCst);
    gate.fail_call.store(2, Ordering::SeqCst);
    let executor = FakeExecutor::new(8, Arc::new(Mutex::new(Vec::new())))
        .with_async_prefill(Arc::clone(&gate));
    let (partition, _, mut steps) = launch(executor, false);
    let live = partition.handle.submit(request(16, 4));
    assert!(wait_until(Duration::from_secs(2), || gate
        .prefill_calls
        .load(Ordering::SeqCst)
        == 1));
    // Prompt scores force a dedicated prefill while the first request decodes.
    let mut next = request(16, 1);
    next.prompt_logprobs = Some(1);
    let bad = partition.handle.submit(next);
    gate.hold_prefill.store(false, Ordering::SeqCst);
    let (tokens, terminal) = steps.collect_terminal(bad.id());
    assert!(tokens.is_empty());
    assert!(
        matches!(terminal, Terminal::Failed { message, .. } if message.contains("fake prefill failure"))
    );
    drop(partition.handle);
    assert!(matches!(
        steps.drain_terminals_for(&[live.id()]).as_slice(),
        [Terminal::Finished {
            completion_tokens: 4,
            ..
        }]
    ));
}

#[test]
fn decode_error_fails_the_request_and_scheduler_recovers() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(4, Arc::clone(&dropped)).with_decode_failure();
    let (partition, _lora, mut steps) = launch(executor, false);

    let will_fail = partition.handle.submit(request(16, 2));
    let (tokens, terminal) = steps.collect_terminal(will_fail.id());
    assert_eq!(
        tokens,
        vec![100],
        "the prefill token ships before the decode failure"
    );
    match terminal {
        Terminal::Failed {
            message,
            prompt_tokens,
            completion_tokens,
        } => {
            assert!(message.contains("fake decode KV capacity exhausted"));
            assert_eq!(prompt_tokens, 16);
            assert_eq!(completion_tokens, 1);
        }
        other => panic!("decode failure should surface as Terminal::Failed, got {other:?}"),
    }
    assert!(
        wait_until(Duration::from_secs(1), || dropped
            .lock()
            .unwrap()
            .contains(&0)),
        "failed request state should be dropped"
    );

    let after_failure = partition.handle.submit(request(16, 1));
    let (tokens, terminal) = steps.collect_terminal(after_failure.id());
    assert_eq!(
        tokens,
        vec![101],
        "scheduler should accept new work after a decode error"
    );
    assert!(matches!(terminal, Terminal::Finished { .. }));
}

#[test]
fn lost_worker_ends_the_scheduler() {
    let executor = FakeExecutor::new(4, Arc::new(Mutex::new(Vec::new()))).with_worker_lost();
    let (partition, _lora, mut steps) = launch(executor, false);

    let doomed = partition.handle.submit(request(16, 2));
    let (_, terminal) = steps.collect_terminal(doomed.id());
    match terminal {
        Terminal::Failed { message, .. } => assert!(
            message.contains("engine fatal") && message.contains("fake rank worker exited"),
            "a lost worker should fail requests as fatal, got {message}"
        ),
        other => panic!("a lost worker should surface as Terminal::Failed, got {other:?}"),
    }
    assert!(
        wait_until(Duration::from_secs(1), || partition.join.is_finished()),
        "the scheduler must stop once a rank worker is gone"
    );
}

#[test]
fn same_step_finishes_all_reach_their_terminals() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(8, Arc::clone(&dropped));
    let (partition, _lora, mut steps) = launch(executor, false);

    // Identical shapes: all three prefill in one step and finish together on
    // the same decode step, exercising the multi-retire path.
    let controls: Vec<_> = (0..3)
        .map(|_| partition.handle.submit(request(16, 2)))
        .collect();
    for (index, control) in controls.iter().enumerate() {
        let (tokens, terminal) = steps.collect_terminal(control.id());
        let id = index as u32;
        assert_eq!(tokens, vec![100 + id, 200 + id]);
        assert!(matches!(
            terminal,
            Terminal::Finished {
                reason: FinishReason::Length,
                completion_tokens: 2,
                ..
            }
        ));
    }
    let mut dropped = dropped.lock().unwrap().clone();
    dropped.sort_unstable();
    assert_eq!(dropped, vec![0, 1, 2]);
}

/// A finishing request's terminal must ride the step's committed batch — one
/// `StepOutputs` per step — not leave mid-step as its own message. Mid-step
/// delivery raced the driver's load publish, so the finishing batch's
/// send-time stats could report the pre-drain occupancy and freeze the idle
/// gauges there.
#[test]
fn finish_rides_the_committed_step_batch() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(8, Arc::clone(&dropped));
    let mut engine: Engine =
        start_with_executor(executor, 42, DEFAULT_MAX_PREFILL_TOKENS, false, None);
    let mut scheduler = engine.schedulers.remove(0);
    let mut steps = scheduler
        .handle
        .take_steps()
        .expect("a fresh scheduler yields its step stream once");

    // The bystander outlives the finisher, so whichever step finishes the
    // finisher also decodes the bystander.
    let bystander = scheduler.handle.submit(request(16, 8));
    let finisher = scheduler.handle.submit(request(16, 2));

    loop {
        let step = steps.blocking_recv().expect("engine step stream closed");
        let finished = step
            .updates
            .iter()
            .any(|update| update.id == finisher.id() && update.terminal.is_some());
        if !finished {
            continue;
        }
        assert!(
            step.updates
                .iter()
                .any(|update| update.id == bystander.id()),
            "the finisher's terminal left mid-step instead of riding the committed batch"
        );
        break;
    }
}

#[test]
fn aborted_request_retires_silently_and_frees_engine_state() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor =
        FakeExecutor::new(64, Arc::clone(&dropped)).with_decode_delay(Duration::from_millis(5));
    let (partition, _lora, mut steps) = launch(executor, false);

    // Long enough to still be decoding when the abort lands, small enough to
    // fit the fake's per-request block cap.
    let control = partition.handle.submit(request(16, 100));
    let first = steps.next_for(control.id());
    assert!(
        first.scheduled.is_some(),
        "request must be admitted, not rejected: {first:?}"
    );

    control.abort();
    assert!(
        wait_until(Duration::from_secs(1), || dropped
            .lock()
            .unwrap()
            .contains(&0)),
        "aborted request state should be dropped"
    );

    // The abort is the frontend's own act; the scheduler answers with
    // silence, not a terminal. Drain to engine shutdown to prove it.
    drop(partition.handle);
    let terminals = steps.drain_terminals_for(&[control.id()]);
    assert!(
        terminals.is_empty(),
        "aborted request must not receive a terminal: {terminals:?}"
    );
    partition.join.join().expect("scheduler thread exits");
}

/// Admission takes many prompts at once while the chunk budget runs one per
/// step, so a mass disconnect leaves admitted prompts waiting for a chunk.
/// Those retire before their chunk instead of after it.
#[test]
fn aborted_prompts_waiting_for_a_prefill_chunk_never_prefill() {
    let gate = Arc::new(AsyncPrefillGate::default());
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor =
        FakeExecutor::new(512, Arc::clone(&dropped)).with_async_prefill(Arc::clone(&gate));
    gate.hold_call.store(1, Ordering::SeqCst);
    gate.hold_prefill.store(true, Ordering::SeqCst);
    let (partition, _lora, mut steps) = launch(executor, false);

    // Three prompts queue while the first one's prefill holds.
    let first = partition
        .handle
        .submit(request(DEFAULT_MAX_PREFILL_TOKENS, 1));
    assert!(wait_until(Duration::from_secs(5), || {
        gate.prefill_calls.load(Ordering::SeqCst) == 1
    }));
    let queued: Vec<_> = (0..3)
        .map(|_| {
            partition
                .handle
                .submit(request(DEFAULT_MAX_PREFILL_TOKENS, 4))
        })
        .collect();

    // The next step admits all three and its budget runs only the first,
    // which now holds; the other two are admitted and waiting for a chunk.
    gate.hold_call.store(2, Ordering::SeqCst);
    assert!(wait_until(Duration::from_secs(5), || {
        gate.prefill_calls.load(Ordering::SeqCst) == 2
    }));
    for control in &queued {
        control.abort();
    }
    gate.hold_prefill.store(false, Ordering::SeqCst);

    let aborted: Vec<RequestId> = queued.iter().map(RequestControl::id).collect();
    assert!(
        wait_until(Duration::from_secs(5), || {
            let dropped = dropped.lock().unwrap();
            aborted.iter().all(|id| dropped.contains(&id.raw()))
        }),
        "every aborted request is dropped"
    );
    assert_eq!(
        gate.prefill_calls.load(Ordering::SeqCst),
        2,
        "the prompts still waiting for a chunk must retire without prefilling"
    );
    let (_, terminal) = steps.collect_terminal(first.id());
    assert!(
        matches!(terminal, Terminal::Finished { .. }),
        "the request ahead of them finishes normally: {terminal:?}"
    );
    drop(partition.handle);
    let terminals = steps.drain_terminals_for(&aborted);
    assert!(
        terminals.is_empty(),
        "aborted requests must not receive a terminal: {terminals:?}"
    );
    partition.join.join().expect("scheduler thread exits");
}

#[test]
fn lora_control_unloads_adapter_when_idle() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(4, dropped).with_lora_adapters(&["adapter-a"]);
    let (_partition, lora, _steps) = launch(executor, true);
    let control = lora.expect("lora engine exposes a client");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("build runtime");
    runtime
        .block_on(control.unload(UnloadLoraAdapterRequest {
            lora_name: "adapter-a".to_string(),
            lora_int_id: None,
        }))
        .expect("unload adapter");
    assert_eq!(
        runtime.block_on(control.list()).expect("list adapters"),
        Vec::<String>::new()
    );
}

#[test]
fn lora_control_waits_until_scheduler_idle() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(4, dropped).with_decode_delay(Duration::from_millis(80));
    let (partition, lora, mut steps) = launch(executor, true);

    let long_running = partition.handle.submit(request(16, 3));
    let first = steps.next_for(long_running.id());
    assert_eq!(
        first.tokens,
        vec![100],
        "first token should be emitted before decode"
    );

    let load_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let load_done_thread = Arc::clone(&load_done);
    let control = lora.expect("lora engine exposes a client");
    let load_thread = std::thread::spawn(move || {
        let result = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("build runtime")
            .block_on(control.load(LoadLoraAdapterRequest {
                lora_name: "adapter-a".to_string(),
                lora_path: "/tmp/adapter-a".into(),
                load_inplace: false,
            }));
        load_done_thread.store(true, std::sync::atomic::Ordering::SeqCst);
        result
    });

    std::thread::sleep(Duration::from_millis(20));
    assert!(
        !load_done.load(std::sync::atomic::Ordering::SeqCst),
        "load_lora_adapter should wait while generation is active"
    );

    let (_, terminal) = steps.collect_terminal(long_running.id());
    assert!(matches!(terminal, Terminal::Finished { .. }));

    let error = load_thread
        .join()
        .expect("join load thread")
        .expect_err("adapter load should be a stub error");
    assert!(matches!(error, LoraControlError::Failed(_)));
}

/// `first` prefills alone, then decodes beside `launched`, whose prefill stays
/// parked on the overlap stream while `arrivals` are admitted. Every request
/// must finish once that prefill lands.
fn assert_arrivals_during_inflight_prefill_finish(
    executor: FakeExecutor,
    first: Request,
    launched: Request,
    arrivals: Vec<Request>,
) {
    let gate = Arc::new(AsyncPrefillGate::default());
    gate.hold_prefill.store(true, Ordering::SeqCst);
    let executor = executor.with_async_prefill(Arc::clone(&gate));
    // A 16-token step budget keeps `launched` out of `first`'s prefill step.
    let mut engine = start_with_executor(executor, 42, 16, false, None);
    let mut scheduler = engine.schedulers.remove(0);
    let mut steps = StepCollector::new(
        scheduler
            .handle
            .take_steps()
            .expect("a fresh scheduler yields its step stream once"),
    );

    let mut controls = vec![
        scheduler.handle.submit(first),
        scheduler.handle.submit(launched),
    ];
    gate.hold_prefill.store(false, Ordering::SeqCst);
    assert!(
        wait_until(Duration::from_secs(5), || gate
            .launches
            .load(Ordering::SeqCst)
            == 1),
        "the second request's prefill never ran beside a decode"
    );
    controls.extend(arrivals.into_iter().map(|req| scheduler.handle.submit(req)));
    // Only steps with a prefill in flight poll; the third one starts after a
    // step that drained the arrivals has finished admitting them.
    let polls = gate.polls.load(Ordering::SeqCst);
    assert!(
        wait_until(Duration::from_secs(5), || gate.polls.load(Ordering::SeqCst)
            >= polls + 3),
        "the scheduler stopped stepping while the prefill was in flight"
    );
    gate.open.store(true, Ordering::SeqCst);

    for (index, control) in controls.iter().enumerate() {
        let (_, terminal) = steps.collect_terminal(control.id());
        assert!(
            matches!(
                terminal,
                Terminal::Finished {
                    reason: FinishReason::Length,
                    ..
                }
            ),
            "request {index} did not finish: {terminal:?}"
        );
    }
}

#[test]
fn arrivals_during_inflight_prefill_leave_its_decode_slot() {
    // Two slots: the in-flight request owns one, so the second arrival waits.
    let executor =
        FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_max_decode_batch_size(2);
    assert_arrivals_during_inflight_prefill_finish(
        executor,
        request(16, 2),
        request(16, 4),
        vec![request(16, 4), request(16, 4)],
    );
}

#[test]
fn arrivals_during_inflight_prefill_leave_its_kv_tail() {
    // Five blocks: the in-flight request holds one and is owed two more, so an
    // arrival needing three waits for it to finish.
    let executor = FakeExecutor::new(5, Arc::new(Mutex::new(Vec::new())));
    assert_arrivals_during_inflight_prefill_finish(
        executor,
        request(16, 2),
        request(16, 32),
        vec![request(16, 32)],
    );
}

/// Scheduler counter test (no GPU) for the prefix-cache totals: drive a real
/// `Qwen3Scheduler` through the engine contract with a fake executor that
/// reports a cached prefix on every request's first chunk, then read the
/// in-memory `SchedulerMetrics` snapshot across multiple batches. It does not
/// go through the bridge or HTTP; the vLLM sim tests cover the `/metrics`
/// path.
///
/// Guards against the two bugs from review:
///  * unit mismatch — `prefix_queries`/`prefix_hits` are both TOKEN-granular
///    (queried prompt tokens / cached tokens), matching vLLM's
///    `PrefixCacheStats`, so `hit_rate = hits/queries` stays in [0, 1];
///  * cumulative-counter double counting — every request is counted exactly
///    once, on its first prefill chunk; the totals-to-deltas conversion the
///    bridge applies (and why) lives on `StatsTracker`.
#[test]
fn prefix_cache_metrics_stable_across_batches_and_scrapes() {
    const BATCHES: u64 = 4;
    const PER_BATCH: u64 = 3;
    const TOTAL: u64 = BATCHES * PER_BATCH;
    // Longer than the 1024-token chunk budget, so every request prefills in
    // two chunks and the "once per request" rule meets a second chunk — the
    // case that would double-count if the gate were missing.
    const PROMPT_TOKENS: u64 = 1200; // tokens looked up per request
    const HIT_TOKENS: u64 = 333; // simulated cached prefix length (<= prompt)
    const EXTERNAL_HIT_TOKENS: u64 = 111; // of those, restored by the connector

    // A fake KV cache that reports a 333-token hit on the first chunk of every
    // request, 111 tokens of which the connector restored rather than found in
    // local KV. Queries count the 1200 prompt tokens queried and hits count
    // only the 222 tokens already cached locally — both token-granular, and
    // the second chunk that completes the prefill contributes nothing more.
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(80, Arc::clone(&dropped))
        .with_prefix_hit(HIT_TOKENS as usize)
        .with_external_prefix_hit(EXTERNAL_HIT_TOKENS as usize);
    let (partition, _lora, mut steps) = launch(executor, false);

    let mut controls = Vec::new();
    let mut scrapes: Vec<(u64, u64, u64)> = Vec::new(); // (batch, queries, hits)

    for batch in 0..BATCHES {
        for _ in 0..PER_BATCH {
            controls.push(partition.handle.submit(request(PROMPT_TOKENS as usize, 4)));
        }
        // Wait until this batch's prefills have been counted.
        let target = (batch + 1) * PER_BATCH * PROMPT_TOKENS;
        assert!(
            wait_until(Duration::from_secs(2), || partition
                .handle
                .metrics()
                .prefix_cache
                .map_or(0, |c| c.queries)
                >= target),
            "batch {batch} prefix queries never reached {target}"
        );
        let m = partition.handle.metrics();
        let pc = m.prefix_cache.unwrap_or_default();
        scrapes.push((batch, pc.queries, pc.hits - pc.external_unspecified_hits));
    }

    // Drain the step stream so the driver thread can exit cleanly.
    for c in &controls {
        let _ = steps.collect_terminal(c.id());
    }

    let a = partition.handle.metrics();
    let apc = a.prefix_cache.unwrap_or_default();

    // Token-granular correctness per vLLM PrefixCacheStats: every request
    // queries PROMPT_TOKENS and hits HIT_TOKENS, so the running totals are
    // TOTAL * those, and hit_rate = HIT_TOKENS / PROMPT_TOKENS in [0, 1].
    let expected_q = TOTAL * PROMPT_TOKENS;
    // Hits are the local share only — what the connector restored is carried
    // by the external family (external_unspecified_hits) instead.
    let expected_local_h = TOTAL * (HIT_TOKENS - EXTERNAL_HIT_TOKENS);
    assert_eq!(apc.queries, expected_q);
    let local_hits = apc.hits - apc.external_unspecified_hits;
    assert_eq!(local_hits, expected_local_h);
    assert!(
        apc.hits <= apc.queries,
        "hits (cached tokens) must not exceed queries (queried tokens)"
    );
    let hit_rate = local_hits as f64 / apc.queries as f64;
    assert!(
        (hit_rate - (HIT_TOKENS - EXTERNAL_HIT_TOKENS) as f64 / PROMPT_TOKENS as f64).abs() < 1e-9
    );

    // The external family: asked about whatever the local cache did not
    // answer, and it restored EXTERNAL_HIT_TOKENS of it.
    assert_eq!(
        apc.host_queries,
        TOTAL * (PROMPT_TOKENS - (HIT_TOKENS - EXTERNAL_HIT_TOKENS))
    );
    // The connector cannot say which tier answered, so nothing is `host`.
    assert_eq!(apc.host_hits, 0);
    assert_eq!(apc.external_unspecified_hits, TOTAL * EXTERNAL_HIT_TOKENS);

    // Each batch contributed a stable, non-zero delta of exactly
    // PER_BATCH * PROMPT_TOKENS (queries) and PER_BATCH * the LOCAL hits:
    // what the connector restored is carried by the external family instead.
    let mut prev_q = 0u64;
    let mut prev_h = 0u64;
    for (batch, q, h) in scrapes {
        let dq = q - prev_q;
        let dh = h - prev_h;
        assert_eq!(
            dq,
            PER_BATCH * PROMPT_TOKENS,
            "batch {batch} added exactly PER_BATCH*PROMPT_TOKENS queries"
        );
        assert_eq!(
            dh,
            PER_BATCH * (HIT_TOKENS - EXTERNAL_HIT_TOKENS),
            "batch {batch} added exactly PER_BATCH*(HIT_TOKENS-EXTERNAL_HIT_TOKENS) local hits"
        );
        prev_q = q;
        prev_h = h;
    }
}

/// A disabled prefix cache performs no lookup, so it must report no queries.
///
/// A prompt-scoring request is the other case that performs no lookup: it
/// forwards the prompt whole. With either of those there is nothing to count —
/// reporting the prompt length anyway would invent lookups that never happened
/// and drag every request's hit rate toward zero.
#[test]
fn prefix_cache_disabled_reports_no_lookups() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let executor = FakeExecutor::new(64, Arc::clone(&dropped))
        .with_prefix_hit(37)
        .without_prefix_cache();
    let (partition, _lora, mut steps) = launch(executor, false);

    let mut controls = Vec::new();
    for _ in 0..3 {
        controls.push(partition.handle.submit(request(64, 4)));
    }
    // Drain to the terminal update so the requests are known to have been
    // prefilled — otherwise zero counters would only prove nothing ran yet.
    for c in &controls {
        let _ = steps.collect_terminal(c.id());
    }

    let m = partition.handle.metrics();
    let mpc = m.prefix_cache.unwrap_or_default();
    eprintln!(
        "[scrape] cache disabled: prefix_cache_queries={} prefix_cache_hits={}",
        mpc.queries, mpc.hits
    );
    assert_eq!(
        mpc.queries, 0,
        "a disabled prefix cache must not report queries it never performed"
    );
    assert_eq!(mpc.hits, 0, "a disabled prefix cache cannot hit");
}
