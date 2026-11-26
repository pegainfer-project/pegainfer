//! Convert protocol options to backend-independent constraint descriptions.
use anyhow::Result;
use anyhow::ensure;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputConstraint;

use crate::sampler::GrammarConstraint;

pub(crate) fn constraint(
    params: &EngineCoreSamplingParams,
    supported: bool,
) -> Result<Option<GrammarConstraint>> {
    let Some(output) = &params.structured_outputs else {
        return Ok(None);
    };
    ensure!(
        supported,
        "structured outputs require single-GPU Qwen3 without decode overlap"
    );
    ensure!(
        !output.params.options.disable_any_whitespace
            && !output.params.options.disable_additional_properties
            && output.params.options.whitespace_pattern.is_none(),
        "structured output option overrides are not supported; express restrictions in the JSON schema or grammar"
    );
    let _eos = params
        .eos_token_id
        .ok_or_else(|| anyhow::anyhow!("ignore_eos with structured outputs is not supported"))?;
    let grammar = match &output.params.constraint {
        StructuredOutputConstraint::Json(schema) => GrammarConstraint::JsonSchema(schema.clone()),
        StructuredOutputConstraint::JsonObject => GrammarConstraint::JsonObject,
        StructuredOutputConstraint::Regex(regex) => GrammarConstraint::Regex(regex.clone()),
        StructuredOutputConstraint::Choice(choices) => GrammarConstraint::Choice(choices.clone()),
        StructuredOutputConstraint::Grammar(lark) => GrammarConstraint::Lark(lark.clone()),
        StructuredOutputConstraint::StructuralTag(tag) => {
            GrammarConstraint::StructuralTag(tag.clone())
        }
    };
    Ok(Some(grammar))
}
