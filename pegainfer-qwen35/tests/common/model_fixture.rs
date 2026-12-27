use std::path::Path;

use anyhow::Context;
use anyhow::Result;
use anyhow::ensure;

const MODEL_PATH_ENV: &str = "PEGAINFER_TEST_MODEL_PATH";
#[allow(dead_code)]
const FRONTEND_MODEL_PATH_ENV: &str = "PEGAINFER_TEST_FRONTEND_MODEL_PATH";

/// For tests in the default run, which must pass on machines without weights.
#[allow(dead_code)]
pub(crate) fn model_path_or_skip(test_name: &str) -> Option<String> {
    match fixture_path(MODEL_PATH_ENV) {
        Ok(path) => Some(path),
        Err(error) => {
            eprintln!("SKIP {test_name}: {error:#}");
            None
        }
    }
}

/// For `#[ignore]` gates, which run only when someone asks for them: a missing
/// fixture fails the gate.
#[allow(dead_code)]
pub(crate) fn required_model_path() -> String {
    fixture_path(MODEL_PATH_ENV).unwrap_or_else(|error| panic!("{error:#}"))
}

/// The frontend's model path, which defaults to the engine's.
#[allow(dead_code)]
pub(crate) fn required_frontend_model_path(engine_model_path: &str) -> String {
    if std::env::var_os(FRONTEND_MODEL_PATH_ENV).is_none() {
        return engine_model_path.to_owned();
    }
    fixture_path(FRONTEND_MODEL_PATH_ENV).unwrap_or_else(|error| panic!("{error:#}"))
}

fn fixture_path(env: &str) -> Result<String> {
    let path = std::env::var(env)
        .with_context(|| format!("{env} must point at a public Qwen3.5 model fixture"))?;
    validated_fixture_path(env, path)
}

pub(crate) fn validated_fixture_path(env: &str, path: String) -> Result<String> {
    ensure!(!path.trim().is_empty(), "{env} is empty");
    let config_path = Path::new(&path).join("config.json");
    let raw = std::fs::read(&config_path)
        .with_context(|| format!("cannot read {} from {env}", config_path.display()))?;
    let config: serde_json::Value = serde_json::from_slice(&raw)
        .with_context(|| format!("{} from {env} is not valid JSON", config_path.display()))?;
    let root_model_type = config.get("model_type").and_then(serde_json::Value::as_str);
    let text_model_type = config
        .pointer("/text_config/model_type")
        .and_then(serde_json::Value::as_str);
    ensure!(
        root_model_type == Some("qwen3_5") || text_model_type == Some("qwen3_5_text"),
        "{} from {env} is not a Qwen3.5 config",
        config_path.display()
    );
    Ok(path)
}
