//! The model-side runtime trait and the polling loop that drives it.
//!
//! The loop lives here — once, for every model line — so its conventions
//! (drain order, one metrics publish and one commit per iteration, shutdown
//! and fatal handling) are code, not per-crate discipline. A model line's
//! runtime obligation is exactly the three [`Scheduler`] methods. Anything
//! beyond them (e.g. LoRA control) is not the contract's business: a
//! scheduler that serves an extra capability captures its own channel before
//! spawn and drains it inside `step`.

use std::time::Duration;

use super::ledger::RequestLedger;
use super::metrics::SchedulerMetrics;
use super::step::QueuedRequest;
use super::wiring::LiveScheduler;
use super::wiring::SchedulerBackend;
use super::wiring::scheduler_pair;

/// Maximum time an idle parkable driver sleeps before waking to refresh the
/// engine health heartbeat (well below the 30 s watchdog threshold). Incoming
/// submissions and channel disconnects wake the thread immediately.
const IDLE_PARK_TIMEOUT: Duration = Duration::from_millis(50);

/// One scheduler's runtime behavior. Runs on a dedicated OS thread spawned
/// by [`spawn_scheduler`]; `Send` suffices.
pub trait Scheduler: Send {
    /// Whether the currently configured execution path enforces grammars.
    fn supports_grammar(&self) -> bool {
        false
    }

    /// A scheduler must explicitly accept constrained submissions.
    fn submit_with_grammar(
        &mut self,
        _request: QueuedRequest,
        _grammar: crate::sampler::GrammarConstraint,
    ) -> anyhow::Result<()> {
        anyhow::bail!("structured outputs in this execution configuration")
    }

    /// Take ownership of one submitted request. Ownership transfer only —
    /// every verdict (admit/reject/retire) is written to the ledger from
    /// [`Self::step`], the single emission site. Nothing is lost by
    /// deferring: the driver commits once per iteration, so a verdict
    /// recorded in `step` lands in the same commit a submit-time verdict
    /// would have.
    fn submit(&mut self, request: QueuedRequest);

    /// Advance one step: admission, GPU work, and per-request ledger writes.
    /// The driver loops over this without pause while busy, and polls again
    /// continuously while idle unless [`Self::may_park_when_idle`] returns
    /// `true` (in which case idle polling backs off to [`IDLE_PARK_TIMEOUT`]
    /// while waking immediately on new submissions). Recoverable execution
    /// failures are the scheduler's to absorb (fail the touched requests, keep
    /// serving); `Err` means the engine is beyond use. The driver then writes
    /// off every open account with the error and winds down.
    fn step(&mut self, ledger: &mut RequestLedger) -> anyhow::Result<()>;

    /// Metrics snapshot; the driver publishes it once per iteration.
    fn metrics(&self) -> SchedulerMetrics;

    /// Whether the driver may park on the submission channel while idle
    /// (`num_running_reqs == 0 && num_waiting_reqs == 0`) instead of
    /// busy-spinning.
    ///
    /// Free-running / collective-coupled schedulers (such as EP or CP gangs
    /// whose idle ranks must keep stepping with padding rows) and schedulers
    /// that must promptly poll private out-of-band channels keep the default
    /// `false`. Pure request-driven schedulers with no out-of-band work while
    /// empty can return `true` to avoid burning a full CPU core per idle
    /// replica.
    fn may_park_when_idle(&self) -> bool {
        false
    }
}

/// Spawn one scheduler: mint the wiring, start the driver thread, return the
/// frontend end. `name` names the OS thread (shows in `top`/gdb).
pub fn spawn_scheduler<S: Scheduler + 'static>(name: &str, scheduler: S) -> LiveScheduler {
    let (mut handle, backend) = scheduler_pair();
    let health = super::health::EngineHealth::new();
    let drive_health = health.clone();
    handle.grammar_supported = scheduler.supports_grammar();
    let join = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || drive_with_health(scheduler, backend, &drive_health))
        .expect("failed to spawn scheduler thread");
    LiveScheduler {
        handle,
        join,
        health,
    }
}

// Both a busy driver and one waking from an idle park must enforce constraints.
fn dispatch(
    scheduler: &mut impl Scheduler,
    ledger: &mut RequestLedger,
    mut envelope: super::request_lifecycle::RequestEnvelope,
) {
    let grammar = envelope.grammar.take();
    let queued = ledger.register(envelope);
    if let Some(grammar) = grammar {
        let id = queued.id;
        if let Err(error) = scheduler.submit_with_grammar(queued, grammar) {
            ledger.reject(
                id,
                super::RejectReason::Unsupported {
                    feature: error.to_string(),
                },
            );
        }
    } else {
        scheduler.submit(queued);
    }
}

/// The polling loop. Exits when the frontend is gone (submission channel
/// disconnected) and the scheduler reports itself drained, or when `step`
/// reports a fatal error. An idle iteration (nothing running or waiting) either
/// parks on the submission channel (when [`Scheduler::may_park_when_idle`] is
/// `true`) or issues [`std::hint::spin_loop`]; busy iterations never pause.
pub fn drive<S: Scheduler>(scheduler: S, backend: SchedulerBackend) {
    drive_with_health(scheduler, backend, &super::health::EngineHealth::new());
}

/// [`drive`] for callers that own the scheduler's liveness handle (the
/// frontend watchdog reads it instead of spinning up a second health view).
pub fn drive_with_health<S: Scheduler>(
    mut scheduler: S,
    backend: SchedulerBackend,
    health: &super::health::EngineHealth,
) {
    let SchedulerBackend {
        submissions,
        mut ledger,
        metrics,
        exit_guard: _exit_guard,
    } = backend;
    health.mark_ready();
    let mut submissions_open = true;
    loop {
        // A driver that stops stepping (stuck `step`, panicked thread) stops
        // refreshing this, which is what the frontend watchdog watches.
        health.beat();
        loop {
            match submissions.try_recv() {
                Ok(envelope) => dispatch(&mut scheduler, &mut ledger, envelope),
                Err(crossbeam_channel::TryRecvError::Empty) => break,
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    submissions_open = false;
                    break;
                }
            }
        }
        let step = scheduler.step(&mut ledger);
        let snapshot = scheduler.metrics();
        let metrics_changed = metrics.publish(&snapshot);
        ledger.commit_step(metrics_changed);
        if let Err(error) = step {
            // The ledger holds an account for every unanswered request, so
            // the write-off reaches them all — including any the scheduler
            // lost track of — with the real error attached.
            log::error!("scheduler fatal, engine winding down: {error:#}");
            health.mark_failed(format!("{error:#}"));
            ledger.fail_all(&format!("engine fatal: {error:#}"));
            ledger.commit_step(false);
            return;
        }
        if snapshot.num_running_reqs == 0 && snapshot.num_waiting_reqs == 0 {
            if !submissions_open {
                log::info!("scheduler drained after frontend shutdown, exiting");
                return;
            }
            if scheduler.may_park_when_idle() {
                match submissions.recv_timeout(IDLE_PARK_TIMEOUT) {
                    Ok(envelope) => dispatch(&mut scheduler, &mut ledger, envelope),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        submissions_open = false;
                    }
                }
            } else {
                // The iteration did no work; relax the core's issue slots before
                // probing again. Latency is untouched — busy iterations never
                // reach this hint.
                std::hint::spin_loop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use super::super::step::Request;
    use super::super::step::RequestId;
    use super::super::step::Terminal;
    use super::super::stop::StopPolicy;
    use super::super::wiring::Engine;
    use super::super::wiring::EngineInfo;
    use super::super::wiring::RequestFeatures;
    use super::*;
    use crate::engine::FinishReason;

    /// Emits one token per step per request and finishes at `max_tokens`.
    #[derive(Default)]
    struct EchoScheduler {
        queued: Vec<(RequestId, usize)>,
        running: Vec<(RequestId, usize)>,
        fatal_next_step: bool,
    }

    impl Scheduler for EchoScheduler {
        fn submit(&mut self, request: QueuedRequest) {
            self.queued.push((request.id, request.request.max_tokens));
        }

        fn step(&mut self, ledger: &mut RequestLedger) -> anyhow::Result<()> {
            if self.fatal_next_step && !(self.queued.is_empty() && self.running.is_empty()) {
                anyhow::bail!("injected fatal");
            }
            for (id, max_tokens) in self.queued.drain(..) {
                ledger.admit(id);
                self.running.push((id, max_tokens));
            }
            let mut still_running = Vec::new();
            for (id, max_tokens) in self.running.drain(..) {
                if ledger.is_aborted(id) {
                    ledger.retire(id);
                    continue;
                }
                let next = ledger.completion_tokens(id) as u32;
                ledger.push_tokens(id, &[next], &[]);
                if ledger.completion_tokens(id) >= max_tokens {
                    ledger.finish(id, FinishReason::Length);
                } else {
                    still_running.push((id, max_tokens));
                }
            }
            self.running = still_running;
            Ok(())
        }

        fn metrics(&self) -> SchedulerMetrics {
            SchedulerMetrics {
                num_running_reqs: self.running.len() as u64,
                num_waiting_reqs: self.queued.len() as u64,
                ..SchedulerMetrics::default()
            }
        }
    }

    fn request(max_tokens: usize) -> Request {
        Request {
            prompt_tokens: vec![1, 2],
            params: crate::sampler::SamplingParams::default(),
            history_tokens: None,
            history_marks: Vec::new(),
            stop_policy: StopPolicy::default(),
            max_tokens,
            lora_adapter: None,
            kv_transfer_params: None,
            logprobs: None,
            prompt_logprobs: None,
            trace_parent: None,
            client_label: None,
        }
    }

    #[test]
    fn driven_engine_streams_and_drains_on_shutdown() {
        let partition = spawn_scheduler("test-echo", EchoScheduler::default());
        let mut handle = partition.handle;
        let mut steps = handle.take_steps().expect("step stream");

        let _control = handle.submit(request(3));
        let mut tokens = Vec::new();
        let mut terminal = None;
        while terminal.is_none() {
            let step = steps.blocking_recv().expect("step message");
            for update in step.updates {
                assert!(update.scheduled.is_some() || !tokens.is_empty());
                tokens.extend(update.tokens);
                if let Some(t) = update.terminal {
                    terminal = Some(t);
                }
            }
        }
        assert_eq!(tokens, vec![0, 1, 2]);
        assert!(matches!(
            terminal,
            Some(Terminal::Finished {
                reason: FinishReason::Length,
                stop_cause: None,
                prompt_tokens: 2,
                completion_tokens: 3,
            })
        ));

        // Dropping the handle disconnects the submission channel; a drained
        // scheduler exits.
        drop(handle);
        partition.join.join().expect("driver thread exits cleanly");
    }

    #[test]
    fn engine_handle_refuses_undeclared_features_per_request() {
        let mut engine = Engine::new(
            vec![spawn_scheduler("test-features", EchoScheduler::default())],
            EngineInfo {
                kv_capacity: None,
                servable_len: None,
                features: RequestFeatures::default(),
                max_num_seqs: None,
            },
            None,
        );
        let partition = engine.schedulers.remove(0);
        let mut handle = partition.handle;
        let mut steps = handle.take_steps().expect("step stream");

        let mut sampled = request(1);
        sampled.params.temperature = 0.8;
        let mut transfer = request(1);
        transfer.kv_transfer_params = Some(serde_json::json!({}));
        let mut logprobs = request(1);
        logprobs.logprobs = Some(0);
        let mut prompt_logprobs = request(1);
        prompt_logprobs.prompt_logprobs = Some(0);
        let mut null_transfer = request(1);
        null_transfer.kv_transfer_params = Some(serde_json::Value::Null);

        let expected = [
            (sampled, Some("sampling")),
            (request(1), None),
            (transfer, Some("kv_transfer_params")),
            (logprobs, Some("logprobs")),
            (prompt_logprobs, Some("prompt_logprobs")),
            (null_transfer, None),
        ]
        .map(|(request, refusal)| (handle.submit(request).id(), refusal));

        let mut terminals = std::collections::HashMap::new();
        while terminals.len() < expected.len() {
            let step = steps.blocking_recv().expect("step message");
            for update in step.updates {
                if let Some(terminal) = update.terminal {
                    assert!(terminals.insert(update.id, terminal).is_none());
                }
            }
        }
        for (id, refusal) in expected {
            match (&terminals[&id], refusal) {
                (Terminal::Rejected { reason, .. }, Some(feature)) => {
                    assert!(reason.to_string().contains(feature), "{reason}");
                }
                (Terminal::Finished { .. }, None) => {}
                (terminal, _) => panic!("{id}: expected {refusal:?}, got {terminal:?}"),
            }
        }
        drop(handle);
        partition.join.join().expect("driver thread exits cleanly");
    }

    #[test]
    fn cancellation_notifies_metrics_once_without_request_output() {
        struct PausedScheduler {
            queued: Vec<RequestId>,
            running: Vec<RequestId>,
            entered: std::sync::mpsc::Sender<()>,
            resume: std::sync::mpsc::Receiver<()>,
        }

        impl Scheduler for PausedScheduler {
            fn submit(&mut self, request: QueuedRequest) {
                self.queued.push(request.id);
            }

            fn step(&mut self, ledger: &mut RequestLedger) -> anyhow::Result<()> {
                let _ = self.entered.send(());
                let _ = self.resume.recv();
                for id in self.queued.drain(..) {
                    ledger.admit(id);
                    self.running.push(id);
                }
                self.running.retain(|&id| {
                    if ledger.is_aborted(id) {
                        ledger.retire(id);
                        false
                    } else {
                        true
                    }
                });
                Ok(())
            }

            fn metrics(&self) -> SchedulerMetrics {
                SchedulerMetrics {
                    num_running_reqs: self.running.len() as u64,
                    ..SchedulerMetrics::default()
                }
            }
        }

        let (mut handle, backend) = scheduler_pair();
        let mut steps = handle.take_steps().unwrap();
        let control = handle.submit(request(8));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let join = std::thread::spawn(move || {
            drive(
                PausedScheduler {
                    queued: Vec::new(),
                    running: Vec::new(),
                    entered: entered_tx,
                    resume: resume_rx,
                },
                backend,
            );
        });
        let next_step = || {
            entered_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("driver advanced to its next step");
        };

        next_step();
        resume_tx.send(()).unwrap();
        next_step();
        steps.try_recv().expect("admission step");

        control.abort();
        resume_tx.send(()).unwrap();
        next_step();
        assert!(
            steps
                .try_recv()
                .expect("cancellation load change")
                .updates
                .is_empty()
        );
        assert_eq!(handle.metrics().num_running_reqs, 0);

        resume_tx.send(()).unwrap();
        next_step();
        assert!(matches!(
            steps.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        drop(handle);
        drop(resume_tx);
        join.join().expect("driver drains after cancellation");
    }

    #[test]
    fn fatal_step_fails_in_flight_requests_with_the_error() {
        let partition = spawn_scheduler(
            "test-fatal",
            EchoScheduler {
                fatal_next_step: true,
                ..EchoScheduler::default()
            },
        );
        let mut handle = partition.handle;
        let mut steps = handle.take_steps().expect("step stream");

        let _control = handle.submit(request(100));
        let mut failure_message = None;
        while let Some(step) = steps.blocking_recv() {
            for update in step.updates {
                if let Some(Terminal::Failed { message, .. }) = update.terminal {
                    failure_message = Some(message);
                }
            }
            if failure_message.is_some() {
                break;
            }
        }
        let message = failure_message.expect("in-flight request must be answered on fatal");
        assert!(
            message.contains("injected fatal"),
            "the write-off must carry the real error: {message}"
        );
        assert_eq!(
            partition.health.phase(),
            crate::engine::EnginePhase::Failed,
            "a fatal step must turn the engine health failed"
        );
        assert!(
            partition
                .health
                .failure()
                .expect("failed health carries the error")
                .contains("injected fatal")
        );
        partition
            .join
            .join()
            .expect("driver thread exits after fatal");
    }

    #[test]
    fn parkable_idle_scheduler_sleeps_between_heartbeats_and_wakes_immediately() {
        struct ParkableEchoScheduler {
            inner: EchoScheduler,
            steps: Arc<AtomicUsize>,
        }

        impl Scheduler for ParkableEchoScheduler {
            fn submit(&mut self, request: QueuedRequest) {
                self.inner.submit(request);
            }

            fn step(&mut self, ledger: &mut RequestLedger) -> anyhow::Result<()> {
                self.steps.fetch_add(1, Ordering::Relaxed);
                self.inner.step(ledger)
            }

            fn metrics(&self) -> SchedulerMetrics {
                self.inner.metrics()
            }

            fn may_park_when_idle(&self) -> bool {
                true
            }
        }

        let step_count = Arc::new(AtomicUsize::new(0));
        let partition = spawn_scheduler(
            "test-parkable",
            ParkableEchoScheduler {
                inner: EchoScheduler::default(),
                steps: Arc::clone(&step_count),
            },
        );
        let mut handle = partition.handle;
        let mut steps = handle.take_steps().expect("step stream");

        // Wait for the driver thread to enter its first idle park before timing.
        let boot_deadline = Instant::now() + Duration::from_secs(2);
        while step_count.load(Ordering::Relaxed) == 0 {
            assert!(
                Instant::now() < boot_deadline,
                "driver did not run initial step"
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        // Idle for 250ms: parked at ~20 Hz instead of busy-spinning millions of
        // iterations, while keeping the health heartbeat fresh well below 30s.
        let before_idle = step_count.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(250));
        let idle_steps = step_count.load(Ordering::Relaxed) - before_idle;
        assert!(
            (1..=20).contains(&idle_steps),
            "expected parked idle steps in 1..=20 over 250ms, got {idle_steps}"
        );
        assert!(
            partition.health.heartbeat_age() < Duration::from_secs(1),
            "heartbeat went stale while parked: {:?}",
            partition.health.heartbeat_age()
        );

        // Wait for a fresh park boundary so submitting proves immediate channel
        // wakeup (well below one full IDLE_PARK_TIMEOUT).
        let boundary = step_count.load(Ordering::Relaxed);
        let boundary_deadline = Instant::now() + Duration::from_secs(2);
        while step_count.load(Ordering::Relaxed) == boundary {
            assert!(
                Instant::now() < boundary_deadline,
                "parked driver did not wake on heartbeat timeout"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let submit_started = Instant::now();
        let control = handle.submit(request(2));
        let mut finished = false;
        while let Some(step) = steps.blocking_recv() {
            if step
                .updates
                .iter()
                .any(|u| u.id == control.id() && u.terminal.is_some())
            {
                finished = true;
                break;
            }
        }
        assert!(finished, "submitted request must complete");
        assert!(
            submit_started.elapsed() < IDLE_PARK_TIMEOUT,
            "parked driver waited for timeout instead of waking immediately: {:?}",
            submit_started.elapsed()
        );

        // The idle wake-up path must reject a constraint on an ordinary scheduler.
        let guided = handle.submit_with_grammar(
            request(1),
            crate::sampler::GrammarConstraint::Choice(vec!["yes".into()]),
        );
        loop {
            let step = steps
                .blocking_recv()
                .expect("guided request must terminate");
            if let Some(update) = step.updates.iter().find(|u| u.id == guided.id()) {
                assert!(matches!(update.terminal, Some(Terminal::Rejected { .. })));
                break;
            }
        }

        // Dropping the handle disconnects the channel and wakes immediately.
        let close_started = Instant::now();
        drop(handle);
        partition
            .join
            .join()
            .expect("parked driver exits cleanly on disconnect");
        assert!(
            close_started.elapsed() < IDLE_PARK_TIMEOUT,
            "parked driver waited for timeout on disconnect: {:?}",
            close_started.elapsed()
        );
    }

    #[test]
    fn default_scheduler_keeps_free_running_polling() {
        let scheduler = EchoScheduler::default();
        assert!(!scheduler.may_park_when_idle());
    }
}
