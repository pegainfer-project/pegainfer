//! Mechanics tests: admission arithmetic, chunk selection, prefetch policy,
//! and speculative-span resolution — all pure functions of executor state.
//! End-to-end request flow through the engine contract is tested in
//! `crate::frontend_adapter`.

use std::sync::Arc;
use std::sync::Mutex;

use pegainfer_frontend::engine::EosPolicy;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::StopCause;
use pegainfer_frontend::engine::StopPolicy;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::test_support::FakeExecutor;
use super::test_support::request;
use super::*;
use crate::speculative::VerifyRequestResult;

fn active_state(request_id: u64, generated_count: usize, max_tokens: usize) -> ActiveRequestState {
    ActiveRequestState {
        grammar: None,
        request_id: RequestId::new(request_id),
        lora_adapter: None,
        last_token: 1,
        generated_count,
        max_tokens,
        params: SamplingParams::default(),
        stop_policy: StopPolicy::default(),
        logprobs: None,
    }
}

fn fake(blocks: usize) -> FakeExecutor {
    FakeExecutor::new(blocks, Arc::new(Mutex::new(Vec::new())))
}

fn ids(reqs: &[PendingRequest]) -> Vec<u64> {
    reqs.iter().map(|r| r.request_id.raw()).collect()
}

#[test]
fn admission_splits_deferred_into_pending_deferred_and_rejected() {
    let mk = |id: u64, prompt_len, max_tokens| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, max_tokens))
    };
    // 5 blocks of 16 tokens. The running request holds 1 and is owed
    // ceil((16 + 18) / 16) - 1 = 2 more, which leaves 2 for the arrivals.
    let mut executor = fake(5);
    let mut prefill = admit_deferred_requests(&mut executor, vec![mk(0, 16, 18)], 0, 32).pending;
    prefill[0].step_chunk = 16;
    plan::execute_plan(
        &mut executor,
        &mut [],
        plan::ExecutionPlan::Prefill { pending: prefill },
        &mut StdRng::seed_from_u64(0),
    )
    .expect("prefill the running request");
    assert_eq!(executor.available_blocks(), 4, "the prompt drew one block");

    let deferred = vec![
        mk(1, 16, 1), // one-token completion on a page boundary: 1 block
        mk(2, 16, 1), // 1 block: admitted, nothing left
        mk(3, 16, 1), // 1 block: stays deferred although the pool shows free blocks
        mk(4, 96, 1), // 6 blocks: more than the whole pool, rejected outright
    ];
    let outcome = admit_deferred_requests(&mut executor, deferred, 1, 32);

    assert_eq!(
        ids(&outcome.pending),
        vec![1, 2],
        "admit in order until the budget is spent"
    );
    assert_eq!(
        ids(&outcome.deferred),
        vec![3],
        "budget-starved requests stay deferred, not dropped"
    );
    let rejected_ids = outcome
        .rejected
        .iter()
        .map(|(r, _)| r.request_id.raw())
        .collect::<Vec<_>>();
    assert_eq!(
        rejected_ids,
        vec![4],
        "requests larger than the per-request cap are rejected outright"
    );
}

#[test]
fn requests_exceeding_context_window_are_rejected() {
    let mk = |id: u64, prompt_len, max_tokens| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, max_tokens))
    };

    let deferred = vec![
        mk(1, 16, 16), // request 1: 16 prompt + 16 max = 32 total: admitted
        mk(2, 16, 17), // request 2: 16 prompt + 17 max = 33 total: overflows by 1 token → rejected
        mk(3, 40, 1),  // request 3: 40 prompt + 1 max = 41 total: overflows by 9 tokens → rejected
    ];

    let mut executor = fake(1000).with_max_context_tokens(32);
    let outcome = admit_deferred_requests(&mut executor, deferred, 0, 64);

    assert_eq!(
        ids(&outcome.pending),
        vec![1],
        "only the request that fits the window is admitted; overflows are rejected, not clamped"
    );

    let rejected_ids = outcome
        .rejected
        .iter()
        .map(|(r, _)| r.request_id.raw())
        .collect::<Vec<_>>();
    assert_eq!(rejected_ids, vec![2, 3]);
    for (_, reason) in &outcome.rejected {
        assert!(
            matches!(reason, RejectReason::ContextLength { limit: 32 }),
            "rejected on the context window, not the KV budget"
        );
    }
}

#[test]
fn admission_respects_decode_batch_capacity() {
    let mk = |id: u64, prompt_len| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, 1))
    };
    let mut executor = fake(1024);

    // One of the 64 slots is left; an impossible request behind a full batch
    // is still rejected at once.
    let deferred = vec![mk(64, 16), mk(65, 16), mk(66, 1025 * 16)];
    let outcome = admit_deferred_requests(&mut executor, deferred, 63, 32);

    assert_eq!(ids(&outcome.pending), vec![64]);
    assert_eq!(
        ids(&outcome.deferred),
        vec![65],
        "capacity-starved request should stay deferred"
    );
    assert_eq!(outcome.rejected.len(), 1);
    assert_eq!(outcome.rejected[0].0.request_id, RequestId::new(66));
    assert_eq!(
        executor.kv_pool.entitled_blocks(),
        1,
        "a request that waits for a slot claims no blocks"
    );
}

#[test]
fn dropping_an_admitted_request_returns_its_claim() {
    let mk = |id: u64| PendingRequest::from_request(RequestId::new(id), request(16, 17));
    // Each request needs all 3 blocks.
    let mut executor = fake(3);
    let first = admit_deferred_requests(&mut executor, vec![mk(1), mk(2)], 0, 32);
    assert_eq!(ids(&first.pending), vec![1]);
    assert_eq!(ids(&first.deferred), vec![2]);

    // The frontend aborts request 1 before its first prefill chunk.
    executor.drop_request(RequestId::new(1)).unwrap();
    let second = admit_deferred_requests(&mut executor, first.deferred, 0, 32);
    assert_eq!(ids(&second.pending), vec![2]);
}

#[test]
fn prefill_chunking_caps_step_tokens_and_keeps_fifo_progress() {
    let mk = |id: u64, prompt_len, max_tokens| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, max_tokens))
    };

    // A prompt larger than the budget is split: the head request gets a
    // budget-sized chunk and everyone behind it waits.
    let mut prefilling = vec![mk(1, 64, 1), mk(2, 16, 1)];
    let taken = take_prefill_chunks(&mut prefilling, 32, false);
    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].request_id, RequestId::new(1));
    assert_eq!(taken[0].step_chunk, 32, "chunk is capped at the budget");
    assert_eq!(
        prefilling[0].request_id,
        RequestId::new(2),
        "follow-up waits for the next step once the budget is spent"
    );

    // Requests pack until the budget is filled exactly; the overflow stays
    // queued in arrival order.
    let mut prefilling = vec![mk(3, 16, 1), mk(4, 16, 1), mk(5, 16, 1)];
    let taken = take_prefill_chunks(&mut prefilling, 32, false);
    assert_eq!(
        taken.iter().map(|r| r.step_chunk).collect::<Vec<_>>(),
        vec![16, 16],
        "16 + 16 fills the 32-token budget"
    );
    assert_eq!(prefilling[0].request_id, RequestId::new(5));

    // A partially-prefilled head request only consumes its remainder.
    let mut head = mk(6, 64, 1);
    head.prefill_pos = 48;
    let mut prefilling = vec![head, mk(7, 16, 1)];
    let taken = take_prefill_chunks(&mut prefilling, 32, false);
    assert_eq!(
        taken.iter().map(|r| r.step_chunk).collect::<Vec<_>>(),
        vec![16, 16],
        "remainder of the chunked head + the next request share the step"
    );
    assert!(prefilling.is_empty());
}

// The wire protocol does not expose per-step chunk assignments, so gate them
// here.
#[test]
fn request_local_chunks_are_independent_of_earlier_requests() {
    let mk = |id: u64, prompt_len| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, 1))
    };
    let simulate = |mut prefilling: Vec<PendingRequest>, request_local: bool| {
        let mut target_chunks = Vec::new();
        while prefilling
            .iter()
            .any(|req| req.request_id == RequestId::new(3))
        {
            let taken = take_prefill_chunks(&mut prefilling, 32, request_local);
            let mut continued = Vec::new();
            for mut req in taken {
                if req.request_id == RequestId::new(3) {
                    target_chunks.push(req.step_chunk);
                }
                req.prefill_pos += req.step_chunk;
                if req.remaining_prompt_tokens() > 0 {
                    continued.push(req);
                }
            }
            prefilling.splice(0..0, continued);
        }
        target_chunks
    };
    let alone = || vec![mk(3, 80)];
    let behind_others = || vec![mk(1, 24), mk(2, 16), mk(3, 80)];

    assert_eq!(simulate(alone(), true), vec![32, 32, 16]);
    assert_eq!(simulate(behind_others(), true), vec![32, 32, 16]);

    // Without request-local chunking the same request is cut differently once it queues behind
    // others — the drift this pins. Its absence would make the two asserts above vacuous.
    assert_eq!(simulate(alone(), false), vec![32, 32, 16]);
    assert_ne!(
        simulate(behind_others(), false),
        vec![32, 32, 16],
        "shared-budget chunking must still be batch-dependent, or the request-local asserts prove nothing"
    );
}

#[test]
fn prompt_logprobs_requests_run_only_when_their_prompt_fits_the_prefill_bound() {
    let mk_prompt_logprobs = |id: u64, prompt_len| {
        let mut pending = PendingRequest::from_request(RequestId::new(id), request(prompt_len, 1));
        pending.prompt_logprobs = Some(0);
        pending
    };
    let mk = |id: u64, prompt_len| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, 1))
    };

    // Oversized prompt-scoring work is rejected by admission. If a caller bypasses
    // admission, the chunk picker must still keep it out of the profiled
    // prefill shape instead of running it whole.
    let mut prefilling = vec![mk_prompt_logprobs(1, 64), mk(2, 16)];
    let taken = take_prefill_chunks(&mut prefilling, 32, false);
    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].request_id, RequestId::new(2));
    assert_eq!(taken[0].step_chunk, 16);
    assert_eq!(
        prefilling[0].request_id,
        RequestId::new(1),
        "oversized prompt-scoring work stays queued if admission was bypassed"
    );

    // A prompt-scoring request that doesn't fit behind earlier work is skipped, not split;
    // later requests may still fill the leftover budget, and the step set
    // stays sorted by request id.
    let mut prefilling = vec![mk(3, 24), mk_prompt_logprobs(4, 16), mk(5, 8)];
    let taken = take_prefill_chunks(&mut prefilling, 32, false);
    assert_eq!(
        taken
            .iter()
            .map(|r| (r.request_id.raw(), r.step_chunk))
            .collect::<Vec<_>>(),
        vec![(3, 24), (5, 8)],
        "prompt scoring skipped, leftover budget goes to the next ordinary request"
    );
    assert_eq!(prefilling[0].request_id, RequestId::new(4));
}

#[test]
fn oversized_prompt_logprobs_request_is_rejected_at_admission() {
    let mk_prompt_logprobs = |id: u64, prompt_len| {
        let mut req = request(prompt_len, 1);
        req.prompt_logprobs = Some(0);
        PendingRequest::from_request(RequestId::new(id), req)
    };
    let mk = |id: u64, prompt_len| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, 1))
    };

    let outcome = admit_deferred_requests(
        &mut fake(1024),
        vec![mk_prompt_logprobs(1, 33), mk(2, 64)],
        0,
        32,
    );

    assert_eq!(
        ids(&outcome.pending),
        vec![2],
        "Ordinary oversized prompts can still be admitted and chunked"
    );
    assert_eq!(outcome.rejected.len(), 1);
    assert_eq!(outcome.rejected[0].0.request_id, RequestId::new(1));
    assert!(
        matches!(
            outcome.rejected[0].1,
            RejectReason::EchoPrefillTokens { limit: 32 }
        ),
        "oversized prompt-scoring work should be rejected against the profiled prefill bound"
    );
}

#[test]
fn page_boundary_lifetime_blocks_gate_admission() {
    let mk = |id: u64, prompt_len, max_tokens| {
        PendingRequest::from_request(RequestId::new(id), request(prompt_len, max_tokens))
    };

    let under_reserved = admit_deferred_requests(&mut fake(2), vec![mk(1, 16, 17)], 0, 32);
    assert!(
        under_reserved.pending.is_empty(),
        "old prompt + max_tokens - 1 arithmetic would admit this request with 2 blocks"
    );
    assert_eq!(under_reserved.rejected.len(), 1);
    assert!(
        matches!(under_reserved.rejected[0].1, RejectReason::KvBudget),
        "request needs 3 lifetime blocks: ceil((16 + 17) / 16)"
    );

    let exactly_reserved = admit_deferred_requests(&mut fake(3), vec![mk(2, 16, 17)], 0, 32);
    assert_eq!(
        exactly_reserved.pending[0].request_id,
        RequestId::new(2),
        "ceil((prompt + max_tokens) / block_size) admits the request"
    );
    assert!(exactly_reserved.rejected.is_empty());
}

#[test]
fn prompt_logprobs_requests_are_never_offered_to_prefetch() {
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let mut executor = FakeExecutor::new(64, dropped);
    let offers = Arc::clone(&executor.prefetch_offers);

    let mk = |id: u64, wants_prompt_logprobs: bool| {
        let mut req = request(32, 1);
        req.prompt_logprobs = wants_prompt_logprobs.then_some(0);
        PendingRequest::from_request(RequestId::new(id), req)
    };
    let mut deferred = vec![mk(1, true), mk(2, false)];
    let mut loading = Vec::new();
    offer_prefetch(&mut executor, &mut deferred, &mut loading);

    // The plain request is probed; the prompt-scoring request is skipped entirely, so
    // its prefill forwards the whole prompt without parking unspendable KV.
    assert_eq!(*offers.lock().unwrap(), vec![2]);
    let scored = deferred.iter().find(|r| r.request_id.raw() == 1).unwrap();
    assert!(
        !scored.prefetch_offered,
        "prompt-scoring request must stay un-probed"
    );
    let plain = deferred.iter().find(|r| r.request_id.raw() == 2).unwrap();
    assert!(
        plain.prefetch_offered,
        "plain request must be marked probed"
    );
}

// ── Speculative span resolution (multi-token emission) ──────────────────────
// resolve_speculative_outputs walks an accepted span [t_0, .., t_m] and decides,
// per request, whether to emit-and-continue or truncate at a stop token / the
// max-output budget. These were GPU-test-only; the truth table below pins the
// branch behaviour with the FakeExecutor (only is_stop_token matters).

fn spec_active(
    id: u64,
    generated_count: usize,
    max_tokens: usize,
    ignore_eos: bool,
) -> ActiveRequestState {
    ActiveRequestState {
        grammar: None,
        params: SamplingParams {
            ignore_eos,
            ..SamplingParams::default()
        },
        stop_policy: StopPolicy::new(
            if ignore_eos {
                EosPolicy::Ignore
            } else {
                EosPolicy::ModelDefault
            },
            Vec::new(),
        ),
        ..active_state(id, generated_count, max_tokens)
    }
}

fn spec_result(id: u64, accepted: Vec<u32>) -> VerifyRequestResult {
    VerifyRequestResult {
        request_id: RequestId::new(id),
        matched_draft_tokens: accepted.len().saturating_sub(1),
        accepted_tokens: accepted,
    }
}

const SPEC_EOS: u32 = 99;

#[test]
fn speculative_full_span_accept_continues() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    let active = [spec_active(1, 3, 100, false)];
    let results = [spec_result(1, vec![10, 11, 12, 13])];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    match &effects[..] {
        [
            effects::DecodeEffect::ContinueMany {
                request_id,
                tokens,
                completion_tokens,
            },
        ] => {
            assert_eq!(*request_id, RequestId::new(1));
            assert_eq!(tokens, &vec![10, 11, 12, 13]);
            assert_eq!(
                *completion_tokens,
                3 + 4,
                "completion = prior generated + span len"
            );
        }
        _ => panic!("expected ContinueMany"),
    }
}

#[test]
fn speculative_stop_token_midspan_finishes_and_retains_the_trigger() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    let active = [spec_active(1, 5, 100, false)];
    // EOS lands at span position 2; the trigger is retained and the suffix is not.
    let results = [spec_result(1, vec![10, 11, SPEC_EOS, 13])];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    match &effects[..] {
        [
            effects::DecodeEffect::FinishMany {
                tokens,
                finish_reason,
                stop_cause,
                ..
            },
        ] => {
            assert_eq!(tokens, &vec![10, 11, SPEC_EOS],);
            assert!(matches!(finish_reason, FinishReason::Stop));
            assert_eq!(*stop_cause, Some(StopCause::Eos(SPEC_EOS)));
        }
        _ => panic!("expected FinishMany(Stop)"),
    }
}

#[test]
fn speculative_stop_token_at_span_start_retains_the_token() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    let active = [spec_active(1, 5, 100, false)];
    let results = [spec_result(1, vec![SPEC_EOS, 11, 12])];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    match &effects[..] {
        [
            effects::DecodeEffect::FinishMany {
                tokens,
                finish_reason,
                stop_cause,
                ..
            },
        ] => {
            assert_eq!(tokens, &vec![SPEC_EOS]);
            assert!(matches!(finish_reason, FinishReason::Stop));
            assert_eq!(*stop_cause, Some(StopCause::Eos(SPEC_EOS)));
        }
        _ => panic!("expected FinishMany(Stop)"),
    }
}

#[test]
fn speculative_max_tokens_truncates_midspan() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    // generated 8, budget 10 -> only 2 more tokens fit; the span offers 4.
    let active = [spec_active(1, 8, 10, false)];
    let results = [spec_result(1, vec![10, 11, 12, 13])];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    match &effects[..] {
        [
            effects::DecodeEffect::FinishMany {
                tokens,
                finish_reason,
                ..
            },
        ] => {
            assert_eq!(
                tokens,
                &vec![10, 11],
                "the budget-hitting token is emitted, the rest dropped"
            );
            assert!(matches!(finish_reason, FinishReason::Length));
        }
        _ => panic!("expected FinishMany(Length)"),
    }
}

#[test]
fn speculative_ignore_eos_does_not_stop() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    let active = [spec_active(1, 0, 100, true)];
    let results = [spec_result(1, vec![SPEC_EOS, SPEC_EOS])];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    match &effects[..] {
        [effects::DecodeEffect::ContinueMany { tokens, .. }] => {
            assert_eq!(
                tokens,
                &vec![SPEC_EOS, SPEC_EOS],
                "ignore_eos passes stop tokens through"
            );
        }
        _ => panic!("expected ContinueMany"),
    }
}

#[test]
fn speculative_request_stop_truncates_the_span_when_eos_is_ignored() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);

    let mut request = spec_active(1, 0, 100, true);
    request.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![12]);

    let active = [request];
    let results = [spec_result(1, vec![10, 11, 12, 13])];

    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);

    match &effects[..] {
        [
            effects::DecodeEffect::FinishMany {
                tokens,
                finish_reason,
                stop_cause,
                ..
            },
        ] => {
            assert_eq!(tokens, &vec![10, 11, 12]);
            assert_eq!(*finish_reason, FinishReason::Stop);
            assert_eq!(*stop_cause, Some(StopCause::Token(12)));
        }
        _ => panic!("expected request stop to finish the speculative span"),
    }
}

#[test]
fn speculative_resolves_each_request_independently() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_stop_token(SPEC_EOS);
    let active = [spec_active(1, 0, 100, false), spec_active(2, 0, 100, false)];
    let results = [
        spec_result(1, vec![10, 11]),       // continues
        spec_result(2, vec![20, SPEC_EOS]), // finishes on EOS
    ];
    let effects = resolve::resolve_speculative_outputs(&exec, &active, &results);
    assert!(matches!(
        &effects[0],
        effects::DecodeEffect::ContinueMany { request_id, .. } if *request_id == RequestId::new(1)
    ));
    assert!(matches!(
        &effects[1],
        effects::DecodeEffect::FinishMany { request_id, finish_reason: FinishReason::Stop, .. }
            if *request_id == RequestId::new(2)
    ));
}

#[test]
fn a_gated_batch_runs_a_verify_round_not_a_plain_decode() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_speculative();
    let active: Vec<ActiveRequestState> = (1..=8).map(|id| active_state(id, 0, 32)).collect();

    assert!(
        matches!(
            runtime_plan_at(&exec, &active, Vec::new(), 9),
            Some(plan::ExecutionPlan::SpeculativeDecode)
        ),
        "under the threshold the batch drafts and verifies"
    );
    assert!(
        matches!(
            runtime_plan_at(&exec, &active, Vec::new(), 8),
            Some(plan::ExecutionPlan::GatedSpeculativeDecode)
        ),
        "at the threshold the batch verifies a one-token span"
    );
}

#[test]
fn a_gated_batch_with_pending_work_prefills_first() {
    let exec = FakeExecutor::new(64, Arc::new(Mutex::new(Vec::new()))).with_speculative();
    let active: Vec<ActiveRequestState> = (1..=8).map(|id| active_state(id, 0, 32)).collect();
    let pending = PendingRequest::from_request(RequestId::new(9), request(16, 1));

    assert!(
        matches!(
            runtime_plan_at(&exec, &active, vec![pending], 4),
            Some(plan::ExecutionPlan::Prefill { .. })
        ),
        "a gated batch still prefills its arrivals, so they capture their draft context"
    );
}
