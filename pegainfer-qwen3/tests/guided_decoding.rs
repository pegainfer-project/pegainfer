//! Production scheduler/executor gate with real Qwen3 weights.
mod common;

use std::path::Path;

use common::harness::EngineHarness;
use common::harness::request;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::sampler::GrammarConstraint as Grammar;
use pegainfer_frontend::sampler::SamplingParams;
use pegainfer_qwen3::DecodeOverlap;
use pegainfer_qwen3::Qwen3LaunchOptions;
use pegainfer_qwen3::Qwen3MemoryOptions;
use pegainfer_qwen3::Qwen3OffloadOptions;

#[test]
fn guided_requests_survive_mixed_batches_chunking_truncation_and_abort() {
    let path = std::env::var("PEGAINFER_TEST_MODEL_PATH")
        .unwrap_or_else(|_| format!("{}/../models/Qwen3-4B", env!("CARGO_MANIFEST_DIR")));
    if !Path::new(&path).join("config.json").exists() {
        assert!(
            std::env::var_os("PEGAINFER_TEST_MODEL_PATH").is_none(),
            "explicit model path missing"
        );
        eprintln!("skipping real-model gate: set PEGAINFER_TEST_MODEL_PATH");
        return;
    }
    let tokenizer = common::load_tokenizer(&path);
    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&path),
            Qwen3LaunchOptions {
                device_ordinal: 0,
                tp_size: 1,
                cuda_graph: true,
                dump_graph_png: None,
                offload: Qwen3OffloadOptions::disabled(),
                no_prefix_cache: true,
                max_prefill_tokens: 64,
                memory: Qwen3MemoryOptions::new(0.45, 256 * 1024 * 1024, 16),
                lora: None,
                decode_overlap: DecodeOverlap::Off,
                batch_invariant: false,
                dflash_draft_model_path: None,
                eagle3_draft_model_path: None,
            },
        )
        .unwrap(),
    );
    let prompt = tokenizer
        .encode(&"Return the requested output. ".repeat(100), false)
        .unwrap();
    assert!(prompt.len() > 64);
    // Special token references must not count as a complete grammar.
    let stops = pegainfer_frontend::eos::eos_token_ids(&path, tokenizer.vocab_size()).unwrap();
    for &id in &stops {
        let grammar = Grammar::Lark(format!(r#"start: "yes" <[{id}]> "no""#));
        let result = engine
            .submit_with_grammar(
                request(prompt[..16].to_vec(), SamplingParams::default(), 16),
                grammar,
            )
            .outcome();
        assert!(
            matches!(&result.terminal, Terminal::Failed { message, .. } if message.contains("no valid continuation")),
            "{:?}",
            result.terminal
        );
    }
    let mut custom = request(prompt[..16].to_vec(), SamplingParams::default(), 8);
    custom.stop_policy = pegainfer_frontend::engine::StopPolicy::new(
        pegainfer_frontend::engine::EosPolicy::Token(32),
        vec![stops[0]],
    );
    assert!(matches!(
        engine
            .submit_with_grammar(custom, Grammar::Choice(vec!["A0".into()]))
            .outcome()
            .terminal,
        Terminal::Rejected { .. }
    ));

    let constraints = [
        Grammar::JsonSchema(
            serde_json::json!({"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false}),
        ),
        Grammar::Regex("[A-Z]{3}[0-9]{2}".into()),
        Grammar::Choice(vec!["你好".into(), "世界".into()]),
        Grammar::Choice(vec!["yes".into(), "no".into()]),
    ];
    let mut streams = Vec::new();
    for (i, grammar) in constraints.iter().enumerate() {
        let mut req = request(
            prompt.clone(),
            SamplingParams {
                temperature: if i % 2 == 0 { 0.0 } else { 0.8 },
                top_k: 20,
                top_p: 0.9,
                min_p: 0.02,
                seed: Some(42),
                ..Default::default()
            },
            128,
        );
        req.logprobs = Some(3);
        streams.push(engine.submit_with_grammar(req, grammar.clone()));
    }
    let unconstrained = engine.submit(request(prompt[..16].to_vec(), SamplingParams::default(), 6));
    for (i, stream) in streams.into_iter().enumerate() {
        let outcome = stream.expect_finished();
        assert!(matches!(
            outcome.terminal,
            Terminal::Finished {
                reason: FinishReason::Stop,
                ..
            }
        ));
        assert!(
            outcome
                .logprobs
                .iter()
                .flatten()
                .all(|lp| lp.logprob.is_finite())
        );
        let text = tokenizer.decode(&outcome.tokens, true).unwrap();
        match i {
            0 => assert_eq!(
                serde_json::from_str::<serde_json::Value>(&text).unwrap(),
                serde_json::json!({"ok":true})
            ),
            1 => {
                assert_eq!(text.len(), 5);
                assert!(text[..3].bytes().all(|b| b.is_ascii_uppercase()));
                assert!(text[3..].bytes().all(|b| b.is_ascii_digit()));
            }
            2 => assert!(["你好", "世界"].contains(&text.as_str())),
            _ => assert!(["yes", "no"].contains(&text.as_str())),
        }
        eprintln!("guided case {i}: {text:?}");
    }
    unconstrained.expect_finished();
    let req = request(prompt[..16].to_vec(), SamplingParams::default(), 1);
    assert!(matches!(
        engine
            .submit_with_grammar(req, Grammar::Regex("[a-z]{100}".into()))
            .expect_finished()
            .terminal,
        Terminal::Finished {
            reason: FinishReason::Length,
            ..
        }
    ));
    let req = request(prompt.clone(), SamplingParams::default(), 1000);
    let mut stream = engine.submit_with_grammar(req, Grammar::Regex("[a-z]{100}".into()));
    assert!(stream.recv().is_some());
    stream.control.abort();
    drop(stream);
    engine.generate(prompt[..16].to_vec(), SamplingParams::default(), 2);
    let invalid = request(prompt[..16].to_vec(), SamplingParams::default(), 2);
    let mut rejected = engine.submit_with_grammar(invalid, Grammar::Regex("[".into()));
    loop {
        let update = rejected.recv().expect("malformed grammar must terminate");
        if let Some(terminal) = update.terminal {
            assert!(matches!(terminal, Terminal::Rejected { .. }));
            break;
        }
    }
    engine.generate(prompt[..16].to_vec(), SamplingParams::default(), 2);

    // llguidance accepts these grammars but exceeds its row limit when
    // consuming the first token, or after a valid prefix in the Lark case.
    let labels: Vec<_> = (0..2100).map(|i| format!("label_{i}")).collect();
    let properties: serde_json::Map<_, _> = (0..600)
        .map(|i| (format!("field{i}"), serde_json::json!({"type":"string"})))
        .collect();
    let prefix = "The quick brown fox jumps over the lazy dog ";
    let late = Grammar::Lark(format!(
        "start: {prefix:?} label\nlabel: {}",
        labels
            .iter()
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>()
            .join(" | ")
    ));
    let short = || request(prompt[..16].to_vec(), SamplingParams::default(), 64);
    for grammar in [
        Grammar::Choice(labels),
        Grammar::JsonSchema(serde_json::json!({
            "type":"object", "properties":properties, "additionalProperties":false
        })),
        late,
    ] {
        let mut live = engine.submit_with_grammar(short(), Grammar::Regex("[a-z]{100}".into()));
        let first = live.recv().unwrap();
        assert!(!first.tokens.is_empty() && first.terminal.is_none());
        let delayed = matches!(grammar, Grammar::Lark(_));
        let bad = engine.submit_with_grammar(short(), grammar);
        let good = engine.submit_with_grammar(short(), Grammar::Choice(vec!["healthy".into()]));
        let failed = bad.outcome();
        assert!(
            matches!(&failed.terminal, Terminal::Failed { message, .. } if message.contains("Current row has ")),
            "{:?}",
            failed.terminal
        );
        if delayed {
            let text = tokenizer.decode(&failed.tokens, true).unwrap();
            assert!(!text.is_empty() && prefix.starts_with(&text), "{text:?}");
        } else {
            assert!(failed.tokens.is_empty());
        }
        assert_eq!(
            tokenizer
                .decode(&good.expect_finished().tokens, true)
                .unwrap(),
            "healthy"
        );
        let mut tokens = first.tokens;
        tokens.extend(live.expect_finished().tokens);
        assert_eq!(tokenizer.decode(&tokens, true).unwrap().len(), 100);
    }
}
