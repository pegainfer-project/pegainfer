//! Move Qwen3's generated reasoning opener into the prompt on ordinary chat turns.

use std::path::Path;

use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use vllm_chat::ChatContent;
use vllm_chat::ParserSelection;
use vllm_text::backend::hf::HfChatTemplate;
use vllm_text::backend::hf::ResolvedModelFiles;
use vllm_text::backend::hf::load_tokenizer_config;

// Qwen/Qwen3-4B tokenizer_config.json at 1cfa9a7208912126459214e8b04321603b3df60c.
// Match the entire template: fine-tunes can keep the stock ending and replace the history.
const STOCK: &str = include_str!("qwen3_chat.jinja");
const PREFILL_KWARG: &str = "pegainfer_prefill_think";
const OPENER: &str = r"{%- if add_generation_prompt and pegainfer_prefill_think is true and (enable_thinking is undefined or enable_thinking is true) %}
    {{- '<think>\n' }}
{%- endif %}";

pub(super) async fn chat_template(model_id: &str) -> Option<String> {
    let path = Path::new(model_id);
    if !path.is_dir() || ParserSelection::Auto.resolve_reasoning_name(model_id) != Some("qwen3") {
        return None;
    }
    let config: Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json")).ok()?).ok()?;
    if config["model_type"] != "qwen3" {
        return None;
    }
    let files = ResolvedModelFiles::new(model_id, None).await.ok()?;
    // A dedicated template file takes priority over the tokenizer's template.
    if files.chat_template_path.is_some() {
        return None;
    }
    let config = load_tokenizer_config(files.tokenizer_config_path.as_deref()).ok()?;
    let HfChatTemplate::Single(mut template) = config.chat_template? else {
        return None;
    };
    if template != STOCK.trim_end_matches('\n') {
        return None;
    }
    template.push_str(OPENER);
    Some(template)
}

/// Decide once from the whole conversation, before both the single-message history
/// measurement and the server render. The template owns the hard thinking switch.
pub(super) fn set_prefill_kwarg(body: &mut Value) -> bool {
    let Some(messages) = body["messages"].as_array() else {
        return false;
    };
    // With /no_think the model can emit a *single* double-newline token. Forcing
    // a single newline there made Qwen3-4B start reasoning. Leave soft-switch
    // precedence (including a later /think) to the checkpoint.
    let soft_switch = messages.iter().any(|message| {
        matches!(
            message["role"].as_str(),
            Some("system" | "developer" | "user")
        ) && may_disable_thinking(&message["content"])
    });
    // Stops and token constraints must see the sampled opener. A caller
    // truncating the prompt must also retain the same window of user tokens.
    let constrained = [
        "stop",
        "stop_token_ids",
        "logit_bias",
        "allowed_token_ids",
        "bad_words",
        "truncate_prompt_tokens",
    ]
    .iter()
    .any(|key| !body[key].is_null());
    let enabled = !soft_switch && !constrained;
    if !enabled && body["chat_template_kwargs"].get(PREFILL_KWARG).is_none() {
        return false;
    }
    let kwargs = &mut body["chat_template_kwargs"];
    if kwargs.is_null() {
        *kwargs = json!({});
    }
    let Some(kwargs) = kwargs.as_object_mut() else {
        return false;
    };
    kwargs.insert(PREFILL_KWARG.into(), Value::Bool(enabled));
    true
}

fn may_disable_thinking(content: &Value) -> bool {
    if let Some(text) = content.as_str() {
        return text.contains("/no_think");
    }
    // The switch can straddle two OpenAI text blocks. Use the renderer's text
    // representation and leave unsupported content on the checkpoint's path.
    ChatContent::deserialize(content)
        .ok()
        .and_then(|content| content.try_flatten_to_text().ok())
        .is_none_or(|text| text.contains("/no_think"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn only_the_stock_single_template_on_a_qwen3_checkpoint_is_rewritten() {
        let dir = tempfile::Builder::new().prefix("qwen3-").tempdir().unwrap();
        let path = dir.path();
        let model_id = path.to_str().unwrap();
        std::fs::write(path.join("tokenizer.json"), "{}").unwrap();
        let model_type = |name| {
            std::fs::write(
                path.join("config.json"),
                json!({"model_type": name}).to_string(),
            )
            .unwrap();
        };
        let template = |value: Value| {
            std::fs::write(
                path.join("tokenizer_config.json"),
                json!({"chat_template": value}).to_string(),
            )
            .unwrap();
        };
        let stock = STOCK.trim_end();
        template(json!(stock));
        model_type("qwen3_5");
        assert!(chat_template(model_id).await.is_none());
        model_type("qwen3");
        assert_eq!(
            chat_template(model_id).await.unwrap(),
            format!("{stock}{OPENER}")
        );
        for custom in [
            json!(format!("CUSTOM{stock}")),
            json!(format!("{stock}<think>\n")),
            json!([{"name":"default", "template":stock}, {"name":"tool_use", "template":"tools"}]),
        ] {
            template(custom);
            assert!(chat_template(model_id).await.is_none());
        }
        template(json!(stock));
        std::fs::write(path.join("custom.jinja"), "user override").unwrap();
        assert!(chat_template(model_id).await.is_none());
    }

    #[test]
    fn soft_switches_in_text_blocks_preserve_the_model_decision() {
        let blocks =
            |left, right| json!([{"type":"text", "text":left}, {"type":"text", "text":right}]);
        assert!(may_disable_thinking(&blocks("/no_", "think")));
        assert!(!may_disable_thinking(&blocks("solve ", "this /think")));
    }
}
