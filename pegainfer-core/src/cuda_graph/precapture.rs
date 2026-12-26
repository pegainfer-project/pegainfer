use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use anyhow::anyhow;

const SWEEP_DEADLINE: Duration = Duration::from_secs(600);

/// One controller-barriered phase of the TP decode-graph pre-capture sweep.
///
/// Capture and launch are separate phases because a captured collective's first
/// launch blocks on its peers: overlapping that with a peer still in capture/
/// instantiate/upload (which contend driver locks and allocate device memory)
/// deadlocks the driver. So every rank finishes capturing a bucket before any
/// rank launches it.
#[derive(Clone, Copy, Debug)]
pub enum PrecapturePhase {
    /// One eager all-reduce per bucket message size, so the size-selected NCCL
    /// algorithm connects before any `cuStreamBeginCapture` records it.
    Warmup,
    /// Record + instantiate + upload one bucket; no launch, no cross-rank dependency.
    Capture { bucket_idx: usize },
    /// Launch one bucket (pure enqueue after `Capture`) + sync; collectives pair across ranks.
    Launch { bucket_idx: usize },
    /// Verify every swept bucket captured.
    Finalize,
}

/// Sweeps decode buckets `0..buckets` through `run_phase`, which must return only
/// once every rank has finished the phase.
///
/// NCCL has no device timeout, so a desynced sweep wedges forever; a watchdog
/// aborts the process if the sweep has not succeeded within 600 s. abort() not
/// exit(): exit's cudart atexit teardown takes the same wedged driver lock. An
/// error leaves the watchdog armed, since the failed rank's peers may be wedged.
pub fn precapture_sweep(
    label: &str,
    buckets: usize,
    mut run_phase: impl FnMut(PrecapturePhase) -> Result<()>,
) -> Result<()> {
    let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
    let deadline = Instant::now() + SWEEP_DEADLINE;
    let wedged = format!(
        "{label} decode graph pre-capture did not complete within {}s — NCCL wedge suspected, aborting",
        SWEEP_DEADLINE.as_secs()
    );
    let watchdog = thread::Builder::new()
        .name("precapture-watchdog".into())
        .spawn(move || {
            if done_rx.recv_timeout(SWEEP_DEADLINE).is_ok() {
                return;
            }
            // A sender drop (error path) wakes this early; stay armed to the
            // deadline before deciding startup is wedged.
            thread::sleep(deadline.saturating_duration_since(Instant::now()));
            eprintln!("{wedged}");
            log::error!("{wedged}");
            std::process::abort();
        })
        .map_err(|e| anyhow!("failed to spawn the {label} pre-capture watchdog: {e}"))?;

    let started = Instant::now();
    run_phase(PrecapturePhase::Warmup)?;
    for bucket_idx in 0..buckets {
        run_phase(PrecapturePhase::Capture { bucket_idx })?;
        run_phase(PrecapturePhase::Launch { bucket_idx })?;
    }
    run_phase(PrecapturePhase::Finalize)?;
    done_tx
        .send(())
        .map_err(|_| anyhow!("the {label} pre-capture watchdog exited"))?;
    watchdog
        .join()
        .map_err(|_| anyhow!("the {label} pre-capture watchdog panicked"))?;
    log::info!(
        "{label} decode graph pre-capture: {buckets} buckets per rank captured in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
