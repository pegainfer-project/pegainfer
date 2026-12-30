use anyhow::Result;
use anyhow::bail;
use anyhow::ensure;

/// llguidance accepts compiler options inside a schema. They can replace JSON
/// punctuation or silently ignore validation rules.
pub fn validate_schema(schema: &serde_json::Value) -> Result<()> {
    ensure!(
        schema.get("x-guidance").is_none(),
        "x-guidance schema overrides are not supported"
    );
    Ok(())
}

/// Lower the format nodes composed by Qwen3's reasoning parser. Unsupported
/// structural-tag nodes fail explicitly instead of weakening the constraint.
pub fn structural_lark(value: &serde_json::Value) -> Result<String> {
    ensure!(
        value.get("structures").is_none() && value.get("triggers").is_none(),
        "legacy structural tags are not supported"
    );
    let format = value
        .get("format")
        .ok_or_else(|| anyhow::anyhow!("legacy structural tags are not supported"))?;
    let mut rules = Vec::new();
    let entry = lower_format(format, &mut rules, 0)?;
    Ok(format!("start: {entry}\n{}", rules.join("\n")))
}

fn lower_format(
    value: &serde_json::Value,
    rules: &mut Vec<String>,
    depth: usize,
) -> Result<String> {
    ensure!(
        depth < 64 && rules.len() < 1024,
        "structural tag is too complex"
    );
    let kind = value
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("structural format type missing"))?;
    let string = |key: &str| -> Result<&str> {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("structural {kind} {key} must be a string"))
    };
    let name = format!("node{}", rules.len());
    rules.push(String::new());
    let index = rules.len() - 1;
    let body = match kind {
        "const_string" => serde_json::to_string(string("value")?)?,
        "json_schema" => {
            ensure!(
                value.get("style").is_none_or(|v| v == "json")
                    && value.get("any_order").and_then(serde_json::Value::as_bool) != Some(true)
                    && value
                        .get("excludes")
                        .and_then(serde_json::Value::as_array)
                        .is_none_or(Vec::is_empty)
                    && value
                        .get("max_whitespace_cnt")
                        .is_none_or(serde_json::Value::is_null),
                "structural JSON option overrides are unsupported"
            );
            let schema = value
                .get("json_schema")
                .ok_or_else(|| anyhow::anyhow!("structural JSON schema missing"))?;
            validate_schema(schema)?;
            format!("%json {schema}")
        }
        "regex" => format!("%regex {}", serde_json::json!({"regex":string("pattern")?})),
        "sequence" | "or" => {
            let elements = value
                .get("elements")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| anyhow::anyhow!("structural elements missing"))?;
            ensure!(!elements.is_empty(), "empty structural elements");
            let children = elements
                .iter()
                .map(|v| lower_format(v, rules, depth + 1))
                .collect::<Result<Vec<_>>>()?;
            children.join(if kind == "or" { " | " } else { " " })
        }
        "optional" => format!(
            "({})?",
            lower_format(
                value
                    .get("content")
                    .ok_or_else(|| anyhow::anyhow!("structural content missing"))?,
                rules,
                depth + 1
            )?
        ),
        "tag" => {
            let content = value
                .get("content")
                .ok_or_else(|| anyhow::anyhow!("tag content missing"))?;
            let begin = serde_json::to_string(string("begin")?)?;
            let end = string("end")?;
            ensure!(!end.is_empty(), "empty tag end");
            if content.get("type").and_then(serde_json::Value::as_str) == Some("any_text") {
                ensure!(
                    content
                        .get("excludes")
                        .and_then(serde_json::Value::as_array)
                        .is_none_or(Vec::is_empty)
                        && content
                            .get("max_tokens")
                            .is_none_or(serde_json::Value::is_null)
                        && content
                            .get("max_chars")
                            .is_none_or(serde_json::Value::is_null),
                    "bounded/excluded reasoning text unsupported"
                );
                let region = format!("region{}", rules.len());
                // suffix keeps the delimiter in the emitted stream and needs
                // no token rollback, unlike a text-level stop string.
                rules.push(format!(
                    "{region}[suffix={}]: /(?s:.*)/",
                    serde_json::to_string(end)?
                ));
                format!("{begin} {region}")
            } else {
                format!(
                    "{begin} {} {}",
                    lower_format(content, rules, depth + 1)?,
                    serde_json::to_string(end)?
                )
            }
        }
        _ => bail!("unsupported structural format node {kind}"),
    };
    rules[index] = format!("{name}: {body}");
    Ok(name)
}
