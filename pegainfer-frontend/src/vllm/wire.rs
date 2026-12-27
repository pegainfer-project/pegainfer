use std::collections::BTreeSet;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;
use vllm_engine_core_client::protocol::logprobs::Logprobs;
use vllm_engine_core_client::protocol::logprobs::MaybeWireLogprobs;
use vllm_engine_core_client::protocol::logprobs::PositionLogprobs;
use vllm_engine_core_client::protocol::logprobs::TokenLogprob as WireTokenLogprob;
use vllm_engine_core_client::protocol::output::EngineCoreFinishReason;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;

use crate::engine::EosPolicy;
use crate::engine::FinishReason;
use crate::engine::PromptEcho;
use crate::engine::RequestFeatures;
use crate::engine::StopPolicy;
use crate::engine::TokenLogprob;
use crate::sampler::SamplingParams;

pub(crate) const LORA_ADAPTER_XARG: &str = "pegainfer_lora_adapter";

/// A sampled position: the chosen token, then its top-k without repeating it.
/// The chat renderer takes the first `k` entries as the alternatives, so a
/// repeat would push out a real candidate.
pub(crate) fn to_wire_position_logprobs(
    token_id: u32,
    logprob: Option<TokenLogprob>,
) -> Option<PositionLogprobs> {
    Some(position_logprobs(token_id, logprob?, false))
}

/// The scored token, then its top-k. A prompt position keeps a repeat of the
/// scored token (`keep_repeat`): the encoder needs every row of one payload
/// equally wide, and prompt positions render as per-token maps, where the
/// repeat collapses.
fn position_logprobs(token_id: u32, lp: TokenLogprob, keep_repeat: bool) -> PositionLogprobs {
    let mut entries = Vec::with_capacity(1 + lp.top_logprobs.len());
    entries.push(WireTokenLogprob {
        token_id,
        logprob: lp.logprob,
        rank: lp.rank,
    });
    for (index, (alt_id, alt_logprob)) in lp.top_logprobs.into_iter().enumerate() {
        if !keep_repeat && alt_id == token_id {
            continue;
        }
        entries.push(WireTokenLogprob {
            token_id: alt_id,
            logprob: alt_logprob,
            rank: (index + 1) as u32,
        });
    }
    PositionLogprobs { entries }
}

/// The engine includes the unscored leading token; vLLM restores it itself.
/// Never drop a missing scored position: every following offset would shift.
pub(crate) fn to_wire_prompt_logprobs(prompt: PromptEcho) -> Result<Option<MaybeWireLogprobs>> {
    ensure!(
        !prompt.ids.is_empty(),
        "prompt logprobs contain an empty prompt"
    );
    ensure!(
        prompt.ids.len() == prompt.logprobs.len(),
        "prompt logprobs length mismatch: {} tokens, {} scores",
        prompt.ids.len(),
        prompt.logprobs.len()
    );
    ensure!(
        prompt.logprobs[0].is_none(),
        "the first prompt token must have no logprob"
    );
    if prompt.ids.len() == 1 {
        return Ok(None);
    }
    let positions = prompt
        .ids
        .into_iter()
        .zip(prompt.logprobs)
        .enumerate()
        .skip(1)
        .map(|(index, (id, logprob))| {
            logprob
                .map(|lp| position_logprobs(id, lp, true))
                .with_context(|| format!("missing prompt logprob at position {index}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(MaybeWireLogprobs::Direct(Logprobs { positions })))
}

pub(crate) fn convert_sampling(params: &EngineCoreSamplingParams) -> SamplingParams {
    // The vLLM frontend lowers a client `ignore_eos=true` to `_eos_token_id:
    // None`, but `_all_stop_token_ids` always carries the model EOS set (it
    // exists for min_tokens masking, not stop detection). This conversion feeds
    // the legacy SamplingParams contract, which has no field for explicit
    // request stop IDs; keep its historical lowering until each producer is
    // migrated to StopPolicy. The stepped bridge also passes the independent
    // policy below.
    let ignore_eos = params.eos_token_id.is_none() && params.stop_token_ids.is_empty();
    if params.temperature <= 0.0 {
        return SamplingParams {
            temperature: 0.0,
            top_k: -1,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            ignore_eos,
        };
    }

    SamplingParams {
        temperature: params.temperature,
        top_k: if params.top_k == 0 {
            -1
        } else {
            i32::try_from(params.top_k).unwrap_or(i32::MAX)
        },
        top_p: params.top_p,
        min_p: params.min_p,
        seed: params.seed.map(|s| s as u64),
        ignore_eos,
    }
}

pub(crate) fn convert_stop_policy(params: &EngineCoreSamplingParams) -> StopPolicy {
    StopPolicy::new(
        // vLLM lowers secondary model EOS IDs into stop_token_ids. Keep its
        // primary EOS separate so secondary stops retain their wire reason;
        // all_stop_token_ids is only for min_tokens masking.
        params
            .eos_token_id
            .map_or(EosPolicy::Ignore, EosPolicy::Token),
        params.stop_token_ids.clone(),
    )
}

/// Reject request parameters the frontend cannot represent faithfully.
///
/// The stepped contract carries explicit request stop IDs independently in
/// [`StopPolicy`]; this helper only validates unrelated sampling/transfer
/// fields that would otherwise be silently ignored.
/// Returns the offending description; `None` means the request is servable.
///
/// The float comparisons are exact on purpose: they detect "the client sent
/// anything other than the wire default", not numeric closeness — a request
/// carrying 1.0000001 wants a penalty and must be rejected, not rounded away.
#[allow(clippy::float_cmp)]
pub(crate) fn unsupported_request_params(params: &EngineCoreSamplingParams) -> Option<String> {
    // Engine-core clients may bypass HTTP validation; reject before converting to usize.
    if params.logprobs.is_some_and(|count| count < 0)
        || params.prompt_logprobs.is_some_and(|count| count < 0)
    {
        return Some("negative logprob counts are not supported".into());
    }
    if params.min_tokens != 0 {
        return Some(format!(
            "min_tokens={} is not supported by current engine contracts",
            params.min_tokens
        ));
    }
    if !(0.0..1.0).contains(&params.min_p) || !params.min_p.is_finite() {
        return Some(format!("min_p {} outside [0, 1)", params.min_p));
    }
    if params.frequency_penalty != 0.0 {
        return Some(format!(
            "frequency_penalty {} is not supported yet",
            params.frequency_penalty
        ));
    }
    if params.presence_penalty != 0.0 {
        return Some(format!(
            "presence_penalty {} is not supported yet",
            params.presence_penalty
        ));
    }
    if params.repetition_penalty != 1.0 {
        return Some(format!(
            "repetition_penalty {} is not supported yet",
            params.repetition_penalty
        ));
    }
    let unserved = [
        (
            "structured output (response_format, structured_outputs)",
            params.structured_outputs.is_some(),
        ),
        (
            "logit_bias",
            params
                .logit_bias
                .as_ref()
                .is_some_and(|biases| biases.values().any(|&bias| bias != 0.0)),
        ),
        ("allowed_token_ids", params.allowed_token_ids.is_some()),
        ("bad_words", params.bad_words_token_ids.is_some()),
        (
            "thinking_token_budget",
            params.thinking_token_budget.is_some(),
        ),
        (
            "repetition_detection",
            params.repetition_detection.is_some(),
        ),
        ("logprob_token_ids", params.logprob_token_ids.is_some()),
        (
            "prompt_logprob_token_ids",
            params.prompt_logprob_token_ids.is_some(),
        ),
        (
            "prompt_logprob_start",
            params.prompt_logprob_start.is_some_and(|start| start != 0),
        ),
    ];
    if let Some((name, _)) = unserved.iter().find(|(_, requested)| *requested) {
        return Some(format!("{name} is not supported yet"));
    }
    // The server lowers the client's ec_transfer_params into extra_args, and
    // this engine has no encoder cache connector to hand it to.
    if let Some(ec) = params
        .extra_args
        .as_ref()
        .and_then(|args| args.get("ec_transfer_params"))
    {
        let requested = match ec {
            serde_json::Value::Null => false,
            serde_json::Value::Object(map) => !map.is_empty(),
            _ => true,
        };
        if requested {
            return Some(
                "ec_transfer_params is not supported yet: this engine has no encoder cache \
                 connector"
                    .to_string(),
            );
        }
    }
    None
}

/// Model EOS token IDs reported by `vllm-text`'s `sampling_hints()`.
///
/// The bridge uses this to distinguish client-supplied `stop_token_ids` from
/// secondary model EOS IDs that `vllm-server` merges into `stop_token_ids`
/// whenever `ignore_eos` is false.
#[derive(Clone, Debug, Default)]
pub(crate) struct ModelEosInfo {
    pub(crate) primary: Option<u32>,
    pub(crate) extra: BTreeSet<u32>,
}

/// Reject request features that the serving model line does not honour.
///
/// Complements [`unsupported_request_params`] (which refuses wire parameters
/// no line represents): this enforces per-line [`RequestFeatures`] in one
/// place so unsupported requests fail with an actionable 400 naming the
/// feature instead of being silently served under different rules.
///
/// When `model_eos` is `None` (checkpoint metadata could not be probed), the
/// `stop_token_ids` check is skipped rather than risking false rejections on
/// multi-EOS models.
pub(crate) fn unsupported_engine_features(
    params: &EngineCoreSamplingParams,
    sampling: &SamplingParams,
    features: RequestFeatures,
    model_eos: Option<&ModelEosInfo>,
) -> Option<String> {
    if !features.request_stop_ids
        && model_eos.is_some_and(|eos| has_explicit_stop_token_ids(params, eos))
    {
        return Some("this engine does not support stop_token_ids".into());
    }
    let kv_transfer_params = params
        .extra_args
        .as_ref()
        .and_then(|args| args.get("kv_transfer_params"));
    features
        .refusal(
            sampling,
            kv_transfer_params,
            requested_logprobs(params),
            requested_prompt_logprobs(params),
        )
        .map(|reason| reason.to_string())
}

fn has_explicit_stop_token_ids(params: &EngineCoreSamplingParams, eos: &ModelEosInfo) -> bool {
    if eos.primary.is_some() && params.eos_token_id.is_none() {
        // vllm-server drops primary_eos_token_id only when ignore_eos is true,
        // and in that mode it does not merge extra_eos_token_ids into
        // stop_token_ids, so any entry is client-supplied.
        !params.stop_token_ids.is_empty()
    } else {
        // vllm-server merges either all of extra_eos_token_ids (ignore_eos is
        // false) or none of them (ignore_eos is true, which a checkpoint with
        // no primary EOS does not otherwise show). Any other set of IDs came
        // from the client. A client that lists the whole secondary set itself
        // looks the same as the merge and stops on the same IDs.
        !params.stop_token_ids.is_empty()
            && params
                .stop_token_ids
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                != eos.extra
    }
}

pub(crate) fn requested_logprobs(params: &EngineCoreSamplingParams) -> Option<usize> {
    params.logprobs.map(|count| count as usize)
}

pub(crate) fn requested_prompt_logprobs(params: &EngineCoreSamplingParams) -> Option<usize> {
    params.prompt_logprobs.map(|count| count as usize)
}

pub(crate) fn lora_adapter_from_sampling_params(
    params: &EngineCoreSamplingParams,
) -> Result<Option<String>> {
    let Some(extra_args) = params.extra_args.as_ref() else {
        return Ok(None);
    };
    let Some(value) = extra_args.get(LORA_ADAPTER_XARG) else {
        return Ok(None);
    };
    match value.as_str() {
        Some(name) if !name.is_empty() => Ok(Some(name.to_string())),
        Some(_) => bail!("{LORA_ADAPTER_XARG} must not be empty"),
        None => bail!("{LORA_ADAPTER_XARG} must be a string"),
    }
}

pub(crate) fn convert_finish_reason(reason: FinishReason) -> EngineCoreFinishReason {
    match reason {
        FinishReason::Length => EngineCoreFinishReason::Length,
        FinishReason::Stop => EngineCoreFinishReason::Stop,
        FinishReason::Error => EngineCoreFinishReason::Error,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::collections::HashMap;

    use vllm_engine_core_client::protocol::logprobs::Logprobs;
    use vllm_engine_core_client::protocol::logprobs::MaybeWireLogprobs;

    use super::*;

    fn to_wire_logprobs(token_id: u32, logprob: Option<TokenLogprob>) -> Option<MaybeWireLogprobs> {
        let position = to_wire_position_logprobs(token_id, logprob)?;
        Some(MaybeWireLogprobs::Direct(Logprobs {
            positions: vec![position],
        }))
    }

    #[test]
    fn convert_sampling_honors_ignore_eos_lowering() {
        // ignore_eos=true lowering: _eos_token_id=None while
        // _all_stop_token_ids still carries the model EOS set.
        let mut params = EngineCoreSamplingParams::for_test();
        params.all_stop_token_ids = BTreeSet::from([163_586]);
        assert!(convert_sampling(&params).ignore_eos);

        // Normal request: _eos_token_id present.
        params.eos_token_id = Some(163_586);
        assert!(!convert_sampling(&params).ignore_eos);

        // The legacy SamplingParams contract keeps EOS active when explicit
        // stop IDs are present; the stepped bridge carries those IDs in
        // StopPolicy instead.
        params.eos_token_id = None;
        params.stop_token_ids = vec![42];
        assert!(!convert_sampling(&params).ignore_eos);
    }

    #[test]
    fn convert_stop_policy_keeps_primary_and_secondary_eos_distinct() {
        let mut params = EngineCoreSamplingParams::for_test();
        params.eos_token_id = Some(99);
        params.stop_token_ids = vec![100];

        let policy = convert_stop_policy(&params);
        // The primary protocol EOS is carried as `EosPolicy::Token`, so it is
        // still an EOS stop even when the model predicate is unavailable.
        assert_eq!(
            policy.classify(99, |_| false),
            Some(crate::engine::StopCause::Eos(99))
        );
        // Secondary model EOS IDs must keep their token stop reason.
        assert_eq!(
            policy.classify(100, |_| true),
            Some(crate::engine::StopCause::Token(100))
        );

        params.eos_token_id = None;
        params.stop_token_ids = vec![99];
        params.all_stop_token_ids = BTreeSet::from([99, 100]);
        let policy = convert_stop_policy(&params);
        // EOS disabled: the primary ID stops only when explicitly requested.
        assert_eq!(
            policy.classify(99, |_| true),
            Some(crate::engine::StopCause::Token(99))
        );
        assert_eq!(policy.classify(100, |_| true), None);
    }

    #[test]
    fn convert_sampling_passes_min_p_and_seed() {
        let mut params = EngineCoreSamplingParams::for_test();
        params.eos_token_id = Some(1);
        params.temperature = 0.8;
        params.min_p = 0.15;
        params.seed = Some(42);
        let converted = convert_sampling(&params);
        assert!((converted.min_p - 0.15).abs() < f32::EPSILON);
        assert_eq!(converted.seed, Some(42));

        // Greedy lowering zeroes min_p along with the rest; a seed draws
        // nothing there.
        params.temperature = 0.0;
        let greedy = convert_sampling(&params);
        assert_eq!(
            (greedy.min_p.to_bits(), greedy.seed),
            (0.0_f32.to_bits(), None)
        );
    }

    #[test]
    fn unsupported_sampling_params_are_refused() {
        let mut params = EngineCoreSamplingParams::for_test();
        params.repetition_penalty = 1.0;
        assert_eq!(unsupported_request_params(&params), None);

        params.min_tokens = 1;
        assert_eq!(
            unsupported_request_params(&params).as_deref(),
            Some("min_tokens=1 is not supported by current engine contracts")
        );
        params.min_tokens = 0;

        params.min_p = 0.2;
        assert_eq!(unsupported_request_params(&params), None);
        params.min_p = 1.5;
        assert!(unsupported_request_params(&params).is_some());
        params.min_p = 0.0;

        params.temperature = 0.8;
        params.seed = Some(7);
        assert_eq!(unsupported_request_params(&params), None);
        params.temperature = 0.0;
        params.seed = None;

        params.frequency_penalty = 0.5;
        assert!(unsupported_request_params(&params).is_some());
        params.frequency_penalty = 0.0;
        params.presence_penalty = -0.5;
        assert!(unsupported_request_params(&params).is_some());
        params.presence_penalty = 0.0;
        params.repetition_penalty = 1.2;
        assert!(unsupported_request_params(&params).is_some());
        params.repetition_penalty = 1.0;

        // Zero biases and a scoring start at the first row ask for nothing.
        params.logit_bias = Some(HashMap::from([(7, 0.0)]));
        params.prompt_logprob_start = Some(0);
        assert_eq!(unsupported_request_params(&params), None);

        let refused = |set: fn(&mut EngineCoreSamplingParams)| {
            let mut params = EngineCoreSamplingParams::for_test();
            set(&mut params);
            unsupported_request_params(&params).expect("must refuse")
        };
        for (name, message) in [
            (
                "logit_bias",
                refused(|p| p.logit_bias = Some(HashMap::from([(7, -100.0)]))),
            ),
            (
                "allowed_token_ids",
                refused(|p| p.allowed_token_ids = Some(vec![7])),
            ),
            (
                "bad_words",
                refused(|p| p.bad_words_token_ids = Some(vec![vec![7]])),
            ),
            (
                "thinking_token_budget",
                refused(|p| p.thinking_token_budget = Some(0)),
            ),
            (
                "logprob_token_ids",
                refused(|p| p.logprob_token_ids = Some(vec![7])),
            ),
            (
                "prompt_logprob_start",
                refused(|p| p.prompt_logprob_start = Some(1)),
            ),
        ] {
            assert!(message.contains(name), "{message}");
        }
    }

    #[test]
    fn nonempty_ec_transfer_params_is_refused_not_dropped() {
        let mut params = EngineCoreSamplingParams::for_test();
        params.extra_args = Some(HashMap::from([(
            "ec_transfer_params".to_string(),
            serde_json::json!({"requested": true}),
        )]));
        let refusal = unsupported_request_params(&params).expect("must refuse");
        assert!(refusal.contains("ec_transfer_params"));

        params.extra_args = Some(HashMap::from([(
            "ec_transfer_params".to_string(),
            serde_json::json!({}),
        )]));
        assert_eq!(unsupported_request_params(&params), None);
        params.extra_args = Some(HashMap::from([(
            "ec_transfer_params".to_string(),
            serde_json::Value::Null,
        )]));
        assert_eq!(unsupported_request_params(&params), None);
    }

    #[test]
    fn unsupported_engine_features_enforces_each_declared_capability() {
        let none = RequestFeatures::default();
        let all = RequestFeatures::ALL;
        let model_eos = ModelEosInfo {
            primary: Some(154_820),
            extra: BTreeSet::from([154_827, 154_829]),
        };
        let no_primary_eos = ModelEosInfo {
            primary: None,
            extra: BTreeSet::from([154_827, 154_829]),
        };

        // Plain greedy request on a multi-EOS model: vllm-server lowers
        // secondary EOS IDs into stop_token_ids, which must not be refused.
        let mut plain = EngineCoreSamplingParams::for_test();
        plain.temperature = 0.0;
        plain.eos_token_id = Some(154_820);
        plain.stop_token_ids = vec![154_827, 154_829];
        let plain_sampling = convert_sampling(&plain);
        assert_eq!(
            unsupported_engine_features(&plain, &plain_sampling, none, Some(&model_eos)),
            None
        );

        // A checkpoint with no resolvable primary EOS sends eos_token_id=None
        // while still merging secondary EOS IDs into stop_token_ids; ordinary
        // requests must pass while explicit client IDs are refused.
        let mut no_primary_plain = plain.clone();
        no_primary_plain.eos_token_id = None;
        let no_primary_sampling = convert_sampling(&no_primary_plain);
        assert_eq!(
            unsupported_engine_features(
                &no_primary_plain,
                &no_primary_sampling,
                none,
                Some(&no_primary_eos),
            ),
            None
        );
        // A lone secondary EOS ID can only come from an ignore_eos=true
        // request, where nothing is merged.
        for explicit in [vec![154_827, 154_829, 42], vec![154_827]] {
            let mut no_primary_explicit = no_primary_plain.clone();
            no_primary_explicit.stop_token_ids = explicit;
            assert!(
                unsupported_engine_features(
                    &no_primary_explicit,
                    &no_primary_sampling,
                    none,
                    Some(&no_primary_eos),
                )
                .is_some_and(|msg| msg.contains("stop_token_ids"))
            );
        }

        // Explicit client stop_token_ids alongside model secondary EOS.
        let mut with_stop = plain;
        with_stop.stop_token_ids = vec![42, 154_827, 154_829];
        let refusal =
            unsupported_engine_features(&with_stop, &plain_sampling, none, Some(&model_eos))
                .expect("must refuse explicit stop_token_ids");
        assert!(refusal.contains("stop_token_ids"), "{refusal}");
        assert_eq!(
            unsupported_engine_features(&with_stop, &plain_sampling, all, Some(&model_eos)),
            None
        );
        // When checkpoint EOS metadata is unavailable, skip stop_token_ids
        // refusal rather than risking false rejections on multi-EOS models.
        assert_eq!(
            unsupported_engine_features(&with_stop, &plain_sampling, none, None),
            None
        );

        // With ignore_eos=true on a model with a primary EOS, eos_token_id is
        // None and secondary EOS IDs are not auto-injected, so even a
        // secondary EOS ID in stop_token_ids is explicit.
        let mut ignore_eos_with_stop = EngineCoreSamplingParams::for_test();
        ignore_eos_with_stop.temperature = 0.0;
        ignore_eos_with_stop.eos_token_id = None;
        ignore_eos_with_stop.stop_token_ids = vec![154_827];
        let ignore_sampling = convert_sampling(&ignore_eos_with_stop);
        assert!(
            unsupported_engine_features(
                &ignore_eos_with_stop,
                &ignore_sampling,
                none,
                Some(&model_eos),
            )
            .is_some_and(|msg| msg.contains("stop_token_ids"))
        );

        // Non-greedy sampling vs top_k=1 greedy boundary.
        let mut sampled = EngineCoreSamplingParams::for_test();
        sampled.temperature = 0.7;
        let sampled_params = convert_sampling(&sampled);
        let refusal =
            unsupported_engine_features(&sampled, &sampled_params, none, Some(&model_eos))
                .expect("must refuse non-greedy sampling");
        assert!(refusal.contains("sampling"), "{refusal}");
        assert_eq!(
            unsupported_engine_features(&sampled, &sampled_params, all, Some(&model_eos)),
            None
        );

        sampled.top_k = 1;
        let top_k_one = convert_sampling(&sampled);
        assert_eq!(
            unsupported_engine_features(&sampled, &top_k_one, none, Some(&model_eos)),
            None
        );

        // kv_transfer_params: null is ignored; empty object or payload is refused.
        let mut kv_null = EngineCoreSamplingParams::for_test();
        kv_null.temperature = 0.0;
        kv_null.extra_args = Some(HashMap::from([(
            "kv_transfer_params".to_string(),
            serde_json::Value::Null,
        )]));
        let kv_sampling = convert_sampling(&kv_null);
        assert_eq!(
            unsupported_engine_features(&kv_null, &kv_sampling, none, Some(&model_eos)),
            None
        );

        for payload in [
            serde_json::json!({}),
            serde_json::json!({"do_remote_prefill": true}),
        ] {
            let mut kv_req = EngineCoreSamplingParams::for_test();
            kv_req.temperature = 0.0;
            kv_req.extra_args = Some(HashMap::from([("kv_transfer_params".to_string(), payload)]));
            let refusal =
                unsupported_engine_features(&kv_req, &kv_sampling, none, Some(&model_eos))
                    .expect("must refuse kv_transfer_params");
            assert!(refusal.contains("kv_transfer_params"), "{refusal}");
            assert_eq!(
                unsupported_engine_features(&kv_req, &kv_sampling, all, Some(&model_eos)),
                None
            );
        }

        // logprobs and prompt_logprobs are gated independently (including k=0).
        let mut lp = EngineCoreSamplingParams::for_test();
        lp.temperature = 0.0;
        lp.logprobs = Some(0);
        let lp_only = RequestFeatures {
            logprobs: true,
            ..RequestFeatures::default()
        };
        assert!(
            unsupported_engine_features(&lp, &kv_sampling, none, Some(&model_eos))
                .is_some_and(|msg| msg.contains("logprobs"))
        );
        assert_eq!(
            unsupported_engine_features(&lp, &kv_sampling, lp_only, Some(&model_eos)),
            None
        );

        let mut plp = EngineCoreSamplingParams::for_test();
        plp.temperature = 0.0;
        plp.prompt_logprobs = Some(0);
        assert!(
            unsupported_engine_features(&plp, &kv_sampling, lp_only, Some(&model_eos))
                .is_some_and(|msg| msg.contains("prompt_logprobs"))
        );
        assert_eq!(
            unsupported_engine_features(&plp, &kv_sampling, all, Some(&model_eos)),
            None
        );
    }

    #[test]
    fn lora_adapter_from_sampling_params_reads_proxy_xarg() {
        let mut params = EngineCoreSamplingParams::for_test();
        params.extra_args = Some(HashMap::from([(
            LORA_ADAPTER_XARG.to_string(),
            serde_json::Value::String("adapter-a".to_string()),
        )]));

        assert_eq!(
            lora_adapter_from_sampling_params(&params)
                .expect("extract adapter")
                .as_deref(),
            Some("adapter-a")
        );
    }

    fn assert_logprob_eq(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= f32::EPSILON,
            "logprob mismatch: actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn to_wire_logprobs_emits_sampled_then_alternatives() {
        let lp = TokenLogprob {
            rank: 1,
            logprob: -0.5,
            top_logprobs: vec![(7, -0.5), (42, -1.5)],
        };
        let wire = to_wire_logprobs(7, Some(lp)).expect("logprob payload");
        let direct = match wire {
            MaybeWireLogprobs::Direct(d) => d,
            MaybeWireLogprobs::Wire(_) => panic!("expected Direct logprobs"),
        };
        assert_eq!(direct.positions.len(), 1);
        let entries = &direct.positions[0].entries;
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].token_id, 7);
        assert_logprob_eq(entries[0].logprob, -0.5);
        assert_eq!(entries[0].rank, 1);
        assert_eq!(entries[1].token_id, 42);
        assert_logprob_eq(entries[1].logprob, -1.5);
        assert_eq!(entries[1].rank, 2);
    }

    #[test]
    fn to_wire_logprobs_keeps_distinct_top_k_alternatives() {
        let lp = TokenLogprob {
            rank: 1,
            logprob: -0.5,
            top_logprobs: vec![(8, -1.0), (9, -1.5)],
        };
        let wire = to_wire_logprobs(7, Some(lp)).expect("logprob payload");
        let direct = match wire {
            MaybeWireLogprobs::Direct(d) => d,
            MaybeWireLogprobs::Wire(_) => panic!("expected Direct logprobs"),
        };
        assert_eq!(direct.positions.len(), 1);
        let entries = &direct.positions[0].entries;
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].token_id, 7);
        assert_logprob_eq(entries[0].logprob, -0.5);
        assert_eq!(entries[0].rank, 1);
        assert_eq!(entries[1].token_id, 8);
        assert_logprob_eq(entries[1].logprob, -1.0);
        assert_eq!(entries[1].rank, 1);
        assert_eq!(entries[2].token_id, 9);
        assert_logprob_eq(entries[2].logprob, -1.5);
        assert_eq!(entries[2].rank, 2);
    }

    fn score() -> TokenLogprob {
        TokenLogprob {
            rank: 1,
            logprob: -0.5,
            top_logprobs: Vec::new(),
        }
    }

    #[test]
    fn prompt_payload_keeps_scored_positions_and_zero_top_k() {
        let prompt = PromptEcho {
            ids: vec![9, 8, 7],
            logprobs: vec![None, Some(score()), Some(score())],
        };
        let Some(MaybeWireLogprobs::Direct(payload)) = to_wire_prompt_logprobs(prompt).unwrap()
        else {
            panic!("expected direct prompt logprobs");
        };
        let scored: Vec<_> = payload
            .positions
            .iter()
            .map(|p| {
                assert_eq!(p.entries.len(), 1);
                p.entries[0].token_id
            })
            .collect();
        assert_eq!(scored, vec![8, 7]);
    }

    #[test]
    fn prompt_rows_keep_one_width_whether_or_not_the_token_is_in_the_top_k() {
        let scored = |top: Vec<(u32, f32)>| TokenLogprob {
            rank: 1,
            logprob: -0.5,
            top_logprobs: top,
        };
        let prompt = PromptEcho {
            ids: vec![9, 8, 7],
            logprobs: vec![
                None,
                Some(scored(vec![(8, -0.5), (3, -2.0)])),
                Some(scored(vec![(4, -0.1), (5, -2.0)])),
            ],
        };
        let Some(MaybeWireLogprobs::Direct(payload)) = to_wire_prompt_logprobs(prompt).unwrap()
        else {
            panic!("expected direct prompt logprobs");
        };
        let widths: Vec<_> = payload.positions.iter().map(|p| p.entries.len()).collect();
        assert_eq!(widths, vec![3, 3]);
    }

    #[test]
    fn malformed_prompt_scores_are_errors_instead_of_shorter_payloads() {
        for prompt in [
            PromptEcho {
                ids: vec![],
                logprobs: vec![],
            },
            PromptEcho {
                ids: vec![9, 8],
                logprobs: vec![None],
            },
            PromptEcho {
                ids: vec![9, 8],
                logprobs: vec![None, Some(score()), Some(score())],
            },
            PromptEcho {
                ids: vec![9, 8, 7],
                logprobs: vec![None, None, Some(score())],
            },
            PromptEcho {
                ids: vec![9, 8],
                logprobs: vec![Some(score()), Some(score())],
            },
        ] {
            assert!(to_wire_prompt_logprobs(prompt).is_err());
        }
    }
}
