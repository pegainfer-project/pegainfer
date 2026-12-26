use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::RejectReason;
use pegainfer_frontend::engine::Request;
use pegainfer_frontend::engine::RequestId;
use pegainfer_frontend::engine::RequestLedger;
use pegainfer_frontend::engine::StopCause;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::TokenLogprob;
use pegainfer_kv_store::BlockPool;
use pegainfer_kv_store::Denied;
use pegainfer_kv_store::RequestKv;

use crate::runner::worker::KIMI_MAX_REQUEST_TOKENS;

/// What admission must do with a request before any forward work.
pub(super) enum PreflightVerdict {
    /// `max_tokens == 0`: admit and finish at length without a forward pass.
    EmptyCompletion,
    /// The request can never be served on this path.
    Reject(RejectReason),
}

/// Reject a request that cannot be honored before it takes a slot.
pub(super) fn preflight_request(req: &Request) -> Option<PreflightVerdict> {
    if req.max_tokens == 0 {
        return Some(PreflightVerdict::EmptyCompletion);
    }
    if req.prompt_tokens.is_empty() {
        return Some(PreflightVerdict::Reject(RejectReason::Unsupported {
            feature: "empty prompt".into(),
        }));
    }
    if let Some(name) = &req.lora_adapter {
        return Some(PreflightVerdict::Reject(RejectReason::UnknownLoraAdapter {
            name: name.clone(),
        }));
    }

    let params = &req.params;
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Some(invalid_sampling(format!(
            "temperature must be finite and >= 0, got {}",
            params.temperature
        )));
    }
    if params.top_k < -1 || params.top_k == 0 {
        return Some(invalid_sampling(format!(
            "top_k must be -1 (disabled) or >= 1, got {}",
            params.top_k
        )));
    }
    if !params.top_p.is_finite() || params.top_p <= 0.0 || params.top_p > 1.0 {
        return Some(invalid_sampling(format!(
            "top_p must be in (0, 1], got {}",
            params.top_p
        )));
    }
    if !params.min_p.is_finite() || params.min_p < 0.0 || params.min_p >= 1.0 {
        return Some(invalid_sampling(format!(
            "min_p must be in [0, 1), got {}",
            params.min_p
        )));
    }
    if let Err(message) = params.validate() {
        return Some(invalid_sampling(message.to_string()));
    }
    None
}

fn invalid_sampling(message: String) -> PreflightVerdict {
    PreflightVerdict::Reject(RejectReason::Unsupported { feature: message })
}

/// KV tokens a request can write over its lifetime. The final generated
/// token is returned but never fed back, so its KV is never written.
fn request_max_kv_tokens(req: &Request) -> usize {
    req.prompt_tokens.len() + req.max_tokens.saturating_sub(1)
}

/// Honor-or-reject: a request that can never fit is refused at admission with
/// the limit spelled out, instead of poisoning the batch mid-decode when the
/// KV write finally lands out of bounds.
pub(in crate::runner) fn validate_kv_capacity(
    req: &Request,
    pool: &BlockPool,
    max_prompt_tokens: Option<usize>,
) -> Result<(), RejectReason> {
    let max_kv_tokens = request_max_kv_tokens(req);
    if max_kv_tokens > KIMI_MAX_REQUEST_TOKENS {
        return Err(RejectReason::ContextLength {
            prompt_tokens: req.prompt_tokens.len(),
            max_tokens: req.max_tokens,
            limit: KIMI_MAX_REQUEST_TOKENS,
        });
    }

    if let Some(limit) = max_prompt_tokens
        && req.prompt_tokens.len() > limit
    {
        return Err(RejectReason::PrefillStepBudget {
            prompt_tokens: req.prompt_tokens.len(),
            limit,
        });
    }

    let blocks = pool.lifetime_blocks(req.prompt_tokens.len(), req.max_tokens);
    if blocks > pool.max_request_blocks() {
        return Err(RejectReason::KvBudget {
            prompt_tokens: req.prompt_tokens.len(),
            worst_case_tokens: max_kv_tokens,
        });
    }
    Ok(())
}

/// Create a request's KV state and claim its whole lifetime from `pool`, so no
/// later draw can fail. The scheduler thread is the pool's only user, so a
/// denial after the caller's budget check is an accounting bug.
pub(super) fn admit_kv(req: &Request, pool: &BlockPool) -> Result<RequestKv, Denied> {
    let mut kv = pool.new_request(req.prompt_tokens.clone(), req.max_tokens, None);
    kv.try_admit(pool, 0)?;
    Ok(kv)
}

/// Answer a request that just reached its end: silence if the frontend
/// abandoned it, the finish otherwise.
pub(super) fn finish_or_retire(
    id: RequestId,
    reason: FinishReason,
    stop_cause: Option<StopCause>,
    ledger: &mut RequestLedger,
) {
    if ledger.is_aborted(id) {
        ledger.retire(id);
    } else {
        ledger.finish_with_cause(id, reason, stop_cause);
    }
}

/// Fail a request unless the frontend already abandoned it.
pub(super) fn fail_or_retire(id: RequestId, message: String, ledger: &mut RequestLedger) {
    if ledger.is_aborted(id) {
        ledger.retire(id);
    } else {
        ledger.fail(id, message);
    }
}

/// Commit one generated token and apply the request's terminal rules.
///
/// The triggering stop token is pushed before the stop policy classifies it,
/// so the token that ended the stream still reaches the frontend. Returns
/// `true` when the request finished or was retired and must leave the active
/// set.
pub(super) fn emit_generated_token(
    id: RequestId,
    token_id: u32,
    logprob: Option<TokenLogprob>,
    stop_policy: &StopPolicy,
    stop_token_ids: &[u32],
    max_tokens: usize,
    ledger: &mut RequestLedger,
) -> bool {
    if ledger.is_aborted(id) {
        ledger.retire(id);
        return true;
    }

    let logprobs = [logprob];
    ledger.push_tokens(id, &[token_id], &logprobs);

    if let Some(cause) = stop_policy.classify(token_id, |token| stop_token_ids.contains(&token)) {
        ledger.finish_with_cause(id, FinishReason::Stop, Some(cause));
        return true;
    }

    if ledger.completion_tokens(id) >= max_tokens {
        ledger.finish(id, FinishReason::Length);
        return true;
    }

    false
}
