//! Keep parser compilation and first-mask computation off the GPU scheduler.
//! A single worker owns the template cache. A request's reply channel also
//! serves as its cancellation signal while it waits for the worker.

use anyhow::Result;
use pegainfer_sample::grammar::Grammar;
use pegainfer_sample::grammar::GrammarCompiler;
use pegainfer_sample::grammar::GrammarState;
use tokio::sync::mpsc;
use tokio::sync::oneshot;

use crate::scheduler::PendingRequest;

type Job = (Grammar, oneshot::Sender<Result<GrammarState>>);

pub(super) struct GrammarWorker {
    pub(super) eos: u32,
    jobs: mpsc::Sender<Job>,
}

impl GrammarWorker {
    pub(super) fn channel(eos: u32) -> (Self, mpsc::Receiver<Job>) {
        let (jobs, rx) = mpsc::channel(16);
        (Self { eos, jobs }, rx)
    }

    pub(super) fn new(mut compiler: GrammarCompiler) -> Result<Self> {
        let (worker, mut rx) = Self::channel(compiler.eos_token());
        std::thread::Builder::new()
            .name("qwen3-grammar".into())
            .spawn(move || {
                while let Some((grammar, reply)) = rx.blocking_recv() {
                    if !reply.is_closed() {
                        let _ = reply.send(compiler.compile(&grammar));
                    }
                }
            })?;
        Ok(worker)
    }
}

pub(super) enum CompileStatus {
    Pending,
    Ready(GrammarState),
    Invalid(String),
    WorkerStopped,
}

pub(super) struct Compilation {
    pub(super) request: PendingRequest,
    reply: Option<oneshot::Receiver<Result<GrammarState>>>,
}

impl Compilation {
    pub(super) fn new(request: PendingRequest) -> Self {
        Self {
            request,
            reply: None,
        }
    }

    /// Leave the constraint on the waiting request until a slot is available.
    pub(super) fn poll(&mut self, worker: &GrammarWorker) -> CompileStatus {
        if let Some(reply) = &mut self.reply {
            match reply.try_recv() {
                Ok(Ok(session)) => return CompileStatus::Ready(session),
                Ok(Err(error)) => return CompileStatus::Invalid(format!("{error:#}")),
                Err(oneshot::error::TryRecvError::Empty) => return CompileStatus::Pending,
                Err(oneshot::error::TryRecvError::Closed) => {}
            }
        } else {
            match worker.jobs.try_reserve() {
                Ok(slot) => {
                    let (tx, rx) = oneshot::channel();
                    let constraint = self
                        .request
                        .grammar_constraint
                        .take()
                        .expect("queued grammar");
                    slot.send((constraint, tx));
                    self.reply = Some(rx);
                    return CompileStatus::Pending;
                }
                Err(mpsc::error::TrySendError::Full(())) => return CompileStatus::Pending,
                Err(mpsc::error::TrySendError::Closed(())) => {}
            }
        }
        CompileStatus::WorkerStopped
    }
}
