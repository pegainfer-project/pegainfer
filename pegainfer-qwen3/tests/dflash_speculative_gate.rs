//! DFlash speculative-decoding losslessness gate.
//!
//! Greedy speculative decoding must be *lossless*: every draft is verified by a
//! target forward and only the matching-argmax prefix (plus one bonus) is
//! committed, so the accepted tokens are the target model's own greedy
//! continuation. The catch is pure numerics — the verify path runs the
//! *prefill* attention kernel over the K+1 span while a plain decode runs the
//! *decode* kernel, and the two differ by ~1 bf16 ULP. On a near-tie that flips
//! one argmax, and from there two greedy runs fan out completely.
//!
//! So an exact `spec == baseline` token match is the wrong gate: it false-fails
//! on a benign tie flip. At the first position the two sequences disagree
//! (where they still share an identical context, so the comparison is valid)
//! `common::lossless` reads the forward row that committed the speculative token
//! from the executor's commit trace. The token must be that row's argmax, the
//! baseline's token its runner up, and both forwards must put the two within a
//! couple of bf16 steps at the logit's magnitude. Anything else ⇒ the
//! verify/accept/capture logic committed a token its forward did not favor, or
//! the committing forward disagrees with a plain forward beyond bf16 noise — a
//! real bug. A systematic bug corrupts the non-tie positions too, so it cannot
//! hide behind the tie band.
//!
//! The baseline runs with logprobs on (plain decode); the speculative engine
//! runs with logprobs off (logprobs force the spec path off by design), so it
//! reports chosen tokens only and the commit trace supplies its side.
//!
//! Runs the two engines sequentially (baseline dropped before the speculative
//! engine loads) so only one Qwen3-4B is resident at a time.
//!
//! Requires a CUDA GPU, Qwen3-4B weights, and the DFlash drafter. Set
//! `PEGAINFER_TEST_MODEL_PATH` (target) and `PEGAINFER_DFLASH_TEST_MODEL_PATH`
//! (drafter); the legacy gates skip when weights are absent. The ignored native
//! gate requires explicit target and `PEGAINFER_DFLASH2_TEST_MODEL_PATH` paths
//! and fails if its checkpoint is missing or not a native DFlash2 drafter.

use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use pegainfer_frontend::engine::EosPolicy;
use pegainfer_frontend::engine::FinishReason;
use pegainfer_frontend::engine::StopCause;
use pegainfer_frontend::engine::StopPolicy;
use pegainfer_frontend::engine::Terminal;
use pegainfer_frontend::sampler::SamplingParams;
use pegainfer_qwen3::DEFAULT_KV_CACHE_MEMORY_MARGIN_BYTES;
use pegainfer_qwen3::DEFAULT_KV_PAGE_SIZE;
use pegainfer_qwen3::DEFAULT_MAX_PREFILL_TOKENS;
use pegainfer_qwen3::DecodeOverlap;
use pegainfer_qwen3::Qwen3LaunchOptions;
use pegainfer_qwen3::Qwen3MemoryOptions;
use pegainfer_qwen3::Qwen3OffloadOptions;

mod common;

use common::harness::EngineHarness;
use common::harness::Outcome;
use common::harness::request;
use common::lossless::LOGPROBS;
use common::lossless::Run;
use common::lossless::check_lossless;
use common::lossless::generate;
use common::lossless::to_run;

const MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Qwen3-4B");
const DRAFT_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Qwen3-4B-DFlash-b16");
const GENERATED_TOKENS: usize = 64;

/// These tests launch a Qwen3-4B engine, and two at once overflow a 16 GB card.
/// Cargo runs tests in one binary concurrently, so serialize the engine-holding
/// bodies — only one engine is ever resident on the GPU.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn target_path_or_skip() -> Option<String> {
    match std::env::var("PEGAINFER_TEST_MODEL_PATH") {
        Ok(path) => Some(path),
        Err(_) if Path::new(MODEL_PATH).join("config.json").exists() => {
            Some(MODEL_PATH.to_string())
        }
        Err(_) => {
            eprintln!(
                "skipping dflash gate: {MODEL_PATH}/config.json missing; set PEGAINFER_TEST_MODEL_PATH"
            );
            None
        }
    }
}

fn draft_path_or_skip() -> Option<String> {
    match std::env::var("PEGAINFER_DFLASH_TEST_MODEL_PATH") {
        Ok(path) => Some(path),
        Err(_) if Path::new(DRAFT_PATH).join("config.json").exists() => {
            Some(DRAFT_PATH.to_string())
        }
        Err(_) => {
            eprintln!(
                "skipping dflash gate: {DRAFT_PATH}/config.json missing; set PEGAINFER_DFLASH_TEST_MODEL_PATH"
            );
            None
        }
    }
}

fn launch_options(draft: Option<PathBuf>) -> Qwen3LaunchOptions {
    Qwen3LaunchOptions {
        device_ordinal: 0,
        tp_size: 1,
        cuda_graph: true,
        dump_graph_png: None,
        offload: Qwen3OffloadOptions::disabled(),
        // The legacy gates request the prefix cache off on both arms so they
        // take the same cold prefill path. The joint APC+spec gate below leaves
        // it on (the paged draft K/V pool restores a warm hit).
        no_prefix_cache: true,
        max_prefill_tokens: DEFAULT_MAX_PREFILL_TOKENS,
        memory: Qwen3MemoryOptions::new(
            0.85,
            DEFAULT_KV_CACHE_MEMORY_MARGIN_BYTES,
            DEFAULT_KV_PAGE_SIZE,
        )
        .validate()
        .expect("valid memory options"),
        lora: None,
        decode_overlap: DecodeOverlap::Off,
        batch_invariant: false,
        dflash_draft_model_path: draft,
        eagle3_draft_model_path: None,
    }
}

/// Submit several greedy requests at once, then collect each one's steps. They
/// run concurrently in the one engine — the scheduler batches them — so with
/// heterogeneous `max_tokens` the verify spans differ across a batch, exercising
/// the real bs>1 draft+verify path. Each tuple is `(prompt_tokens, max_tokens)`;
/// logprobs are off so the speculative path stays active. Returns one run per
/// request, in submission order.
fn generate_concurrent(engine: &EngineHarness, requests: Vec<(Vec<u32>, usize)>) -> Vec<Run> {
    // Submit all up front so they coexist in the engine and form real batches.
    let streams: Vec<_> = requests
        .into_iter()
        .map(|(prompt_tokens, max_tokens)| {
            engine.submit(request(
                prompt_tokens,
                SamplingParams::default(),
                max_tokens,
            ))
        })
        .collect();

    // Fold each stream to its terminal (updates are buffered per request, so
    // the fold order doesn't matter — they all ran concurrently).
    streams
        .into_iter()
        .map(|stream| to_run(stream.expect_finished()))
        .collect()
}

/// Re-exec this test binary for one gate that needs its own process-wide env
/// (knobs are read once at engine start). Returns the child's stderr.
fn run_child_gate(child_test: &str, envs: &[(&str, &str)]) -> String {
    let exe = std::env::current_exe().expect("test binary path");
    let mut command = Command::new(&exe);
    command
        .args(["--exact", child_test, "--test-threads=1", "--nocapture"])
        .env("PEGAINFER_TEST_LOG", "1")
        .env_remove("PEGAINFER_SPEC_MAX_BATCH")
        .env_remove("PEGAINFER_SPEC_MAX_DRAFTS")
        .env_remove("PEGAINFER_SPEC_HEDGE")
        .env_remove("PEGAINFER_SPEC_HEDGE_AUTO")
        .env_remove("PEGAINFER_SPEC_HEDGE_POSITIONS")
        .env_remove("PEGAINFER_SPEC_HEDGE_KNEE");
    for &(key, value) in envs {
        command.env(key, value);
    }
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("spawn child gate '{child_test}': {e}"));
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "child gate '{child_test}' failed with {envs:?}:\n{}\n{stderr}",
        String::from_utf8_lossy(&output.stdout),
    );
    stderr
}

#[test]
fn dflash_speculative_greedy_matches_plain_greedy() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let prompts = [
        "The capital of France is",
        "Here is a short story about a dragon. Once upon a time",
        "def fibonacci(n):",
        "Q: What is 17 multiplied by 23? A: Let's think step by step.",
        "The three primary colors are",
    ];

    let tokenizer = common::load_tokenizer(&model_path);
    let encoded: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| tokenizer.encode(p, false).expect("encode failed"))
        .collect();

    // 1. Baseline: plain greedy decode (speculative off), with logprobs so the
    //    lossless check has the decode distribution at the divergence point.
    let baseline: Vec<Run> = {
        let engine = EngineHarness::new(
            pegainfer_qwen3::launch(Path::new(&model_path), launch_options(None))
                .expect("failed to start baseline engine"),
        );
        let out = encoded
            .iter()
            .map(|t| generate(&engine, t.clone(), LOGPROBS, GENERATED_TOKENS))
            .collect();
        drop(engine);
        // Let the scheduler thread tear down and free GPU memory before the
        // speculative engine loads the same 8 GB target.
        std::thread::sleep(Duration::from_secs(2));
        out
    };

    // 2. Speculative: DFlash draft + verify (logprobs off ⇒ spec path active).
    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start speculative engine"),
    );

    let mut failures = Vec::new();
    for (i, &prompt) in prompts.iter().enumerate() {
        let spec = generate(&engine, encoded[i].clone(), 0, GENERATED_TOKENS);
        if let Err(failure) =
            check_lossless(&tokenizer, i, prompt, &encoded[i], &baseline[i], &spec)
        {
            failures.push(failure);
        }
    }

    drop(engine);

    assert!(
        failures.is_empty(),
        "speculative greedy decode is not lossless:\n{}",
        failures.join("\n")
    );
}

/// Verify-graph capture-shape regression (heterogeneous `max_tokens`).
///
/// The piecewise verify CUDA Graph keys its captured dense segments by
/// `batch_size` alone, but a request near its output budget shortens its verify
/// span (`scheduler::plan` truncates the span to the remaining budget), so
/// `total_tokens` — the row count the captured segments bake into their launch
/// grid — varies at a *fixed* batch size. A graph captured at a short span and
/// then replayed at a longer one processes too few rows: the trailing requests
/// read stale logits, silently breaking the lossless contract.
///
/// Neither existing check can see this. The bs=1 gate above issues each request
/// sequentially, so every fresh request's first verify is a *full* span and
/// bucket bs=1 is always first-captured at the maximal shape (only the harmless
/// over-compute direction occurs). A homogeneous concurrent benchmark is no
/// better: lockstep requests capture every bucket at full span during ramp-up,
/// and all truncation happens later as they finish together (still the safe
/// direction). The dangerous direction needs *heterogeneous* progress.
///
/// This reproduces it deterministically, single-stream: a `max_tokens=8` request
/// (span < `block_size`) captures the bucket-bs=1 graph at a truncated shape,
/// then a `max_tokens=64` request on the *same* engine replays that poisoned
/// graph at the full span. On the buggy code the long request diverges from
/// plain greedy; with full-shape gating (truncated spans run eager, so the graph
/// is only ever captured/replayed at the maximal shape) it stays lossless.
#[test]
fn dflash_short_then_long_verify_capture_is_lossless() {
    // << block_size (16): the poison request's only verify step is a short
    // truncated span, capturing the bucket-bs=1 graph at total_tokens far below
    // the full span. The fewer valid rows, the sooner a full-span replay hits the
    // stale tail — so the victim diverges early, well clear of its token budget.
    const POISON_MAX_TOKENS: usize = 4;

    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let poison_prompt = "Hello, world! Tell me a story.";
    let victim_prompt = "Q: What is 17 multiplied by 23? A: Let's think step by step.";

    let tokenizer = common::load_tokenizer(&model_path);
    let poison_tokens = tokenizer
        .encode(poison_prompt, false)
        .expect("encode failed");
    let victim_tokens = tokenizer
        .encode(victim_prompt, false)
        .expect("encode failed");

    // 1. Baseline: the victim's plain-greedy decode (spec off) with logprobs, for
    //    the decode distribution at any divergence.
    let baseline = {
        let engine = EngineHarness::new(
            pegainfer_qwen3::launch(Path::new(&model_path), launch_options(None))
                .expect("failed to start baseline engine"),
        );
        let out = generate(&engine, victim_tokens.clone(), LOGPROBS, GENERATED_TOKENS);
        drop(engine);
        // Free the target before the speculative engine loads the same 8 GB.
        std::thread::sleep(Duration::from_secs(2));
        out
    };

    // 2. Speculative engine, shared across both requests so the bucket-bs=1
    //    capture from the poison request persists into the victim's replay.
    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start speculative engine"),
    );

    // Poison: a short request whose only verify step has total_tokens < span,
    // first-capturing the bucket-bs=1 graph at the truncated shape.
    let poison = generate(&engine, poison_tokens, 0, POISON_MAX_TOKENS);
    assert!(
        poison.len() <= POISON_MAX_TOKENS,
        "poison request emitted {} tokens, expected <= {POISON_MAX_TOKENS}",
        poison.len()
    );

    // Victim: a full-span replay of the poisoned bucket-bs=1 graph.
    let spec = generate(&engine, victim_tokens.clone(), 0, GENERATED_TOKENS);

    let result = check_lossless(
        &tokenizer,
        0,
        victim_prompt,
        &victim_tokens,
        &baseline,
        &spec,
    );
    drop(engine);

    assert!(
        result.is_ok(),
        "verify capture-shape bug: the long request diverged from plain greedy after a short \
         request poisoned the bucket-bs=1 graph at a truncated span:\n{}",
        result.unwrap_err()
    );
}

/// Concurrent, heterogeneous-`max_tokens` losslessness coverage for the bs>1
/// draft+verify path. The bs=1 gate and the homogeneous c8/c16 benches never
/// exercise a real batch with requests at *different* verify-span lengths; this
/// runs several greedy requests concurrently with staggered budgets and asserts
/// each stays lossless vs its own plain-greedy baseline (tolerating only the
/// benign bf16 tie flip via the shared lossless check). A batched-draft indexing
/// regression or a capture-shape mismatch at bs>1 would surface here as a real
/// (non-tie) divergence.
#[test]
fn dflash_concurrent_heterogeneous_is_lossless() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Distinct prompts with staggered budgets: at any tick the in-flight batch
    // mixes full and near-budget (truncated) verify spans.
    let cases: [(&str, usize); 4] = [
        ("def fibonacci(n):", 64),
        ("The three primary colors are", 24),
        (
            "Q: What is 17 multiplied by 23? A: Let's think step by step.",
            48,
        ),
        ("Here is a short story about a dragon. Once upon a time", 40),
    ];

    let tokenizer = common::load_tokenizer(&model_path);
    let encoded: Vec<Vec<u32>> = cases
        .iter()
        .map(|(p, _)| tokenizer.encode(p, false).expect("encode failed"))
        .collect();

    // 1. Baselines: each prompt's plain-greedy decode (spec off) at ITS budget,
    //    with logprobs for the decode distribution. Sequential, one engine.
    let baselines: Vec<Run> = {
        let engine = EngineHarness::new(
            pegainfer_qwen3::launch(Path::new(&model_path), launch_options(None))
                .expect("failed to start baseline engine"),
        );
        let out = encoded
            .iter()
            .zip(&cases)
            .map(|(t, (_, max_tokens))| generate(&engine, t.clone(), LOGPROBS, *max_tokens))
            .collect();
        drop(engine);
        std::thread::sleep(Duration::from_secs(2));
        out
    };

    // 2. Speculative engine: submit all four at once so they form real batches.
    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start speculative engine"),
    );
    let specs = generate_concurrent(
        &engine,
        encoded
            .iter()
            .zip(&cases)
            .map(|(t, (_, max_tokens))| (t.clone(), *max_tokens))
            .collect(),
    );

    let mut failures = Vec::new();
    for (i, (prompt, _)) in cases.iter().enumerate() {
        if let Err(failure) =
            check_lossless(&tokenizer, i, prompt, &encoded[i], &baselines[i], &specs[i])
        {
            failures.push(failure);
        }
    }
    drop(engine);

    assert!(
        failures.is_empty(),
        "concurrent heterogeneous speculative decode is not lossless:\n{}",
        failures.join("\n")
    );
}

/// Real native checkpoint coverage: selector/conv, changing batch sizes, and
/// attention beyond the checkpoint's sliding window. This deliberately
/// requires model paths so an explicitly requested native run cannot skip.
#[test]
#[ignore = "requires PEGAINFER_TEST_MODEL_PATH and PEGAINFER_DFLASH2_TEST_MODEL_PATH on a CUDA GPU"]
fn dflash2_native_checkpoint_is_lossless() {
    common::harness::init_capture_logging();
    let model_path = std::env::var("PEGAINFER_TEST_MODEL_PATH")
        .expect("set PEGAINFER_TEST_MODEL_PATH to the matching target checkpoint");
    let draft_path = std::env::var("PEGAINFER_DFLASH2_TEST_MODEL_PATH")
        .expect("set PEGAINFER_DFLASH2_TEST_MODEL_PATH to a native DFlash2 checkpoint");
    assert!(Path::new(&model_path).join("config.json").is_file());
    let config: serde_json::Value = serde_json::from_slice(
        &std::fs::read(Path::new(&draft_path).join("config.json"))
            .expect("native draft config must exist"),
    )
    .expect("native draft config must be valid JSON");
    assert!(
        config["selector_rank"]
            .as_u64()
            .is_some_and(|rank| rank > 0)
            && config["conv_kernel_size"]
                .as_u64()
                .is_some_and(|taps| taps > 0),
        "use a native Speculators DFlash2 checkpoint with a selector and convolution"
    );
    let window = config["transformer_layer_config"]["sliding_window"]
        .as_u64()
        .filter(|&window| window > 0)
        .expect("native checkpoint must declare a sliding window") as usize;
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let mut cases: Vec<_> = [
        ("The capital of France is", 64),
        ("def fibonacci(n):", 64),
        ("The three primary colors are", 24),
        (
            "Q: What is 17 multiplied by 23? A: Let's think step by step.",
            48,
        ),
    ]
    .into_iter()
    .map(|(prompt, budget)| {
        (
            prompt,
            tokenizer.encode(prompt, false).expect("encode failed"),
            budget,
        )
    })
    .collect();
    let mut long_context = tokenizer
        .encode(
            include_str!("../../docs/models/qwen3/dflash-speculative-decoding.md"),
            false,
        )
        .expect("encode long context");
    long_context.truncate(window + 32);
    assert!(
        long_context.len() > window,
        "long-context fixture must exceed window={window}"
    );
    cases.push(("native long context", long_context, 32));

    let fixed_request = |tokens: &[u32], budget, logprobs| {
        let mut req = request(
            tokens.to_vec(),
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            budget,
        );
        req.logprobs = logprobs;
        req
    };
    let fixed_steps = |outcome: Outcome, budget| {
        assert!(
            matches!(outcome.terminal, Terminal::Finished {
                reason: FinishReason::Length, stop_cause: None, completion_tokens, ..
            } if completion_tokens == budget),
            "native gate must finish the complete budget: {:?}",
            outcome.terminal
        );
        assert_eq!(outcome.tokens.len(), budget);
        to_run(outcome)
    };

    let baselines: Vec<_> = {
        let engine = EngineHarness::new(
            pegainfer_qwen3::launch(Path::new(&model_path), launch_options(None))
                .expect("failed to start baseline engine"),
        );
        let out = cases
            .iter()
            .map(|(_, tokens, budget)| {
                fixed_steps(
                    engine
                        .submit(fixed_request(tokens, *budget, Some(LOGPROBS)))
                        .expect_finished(),
                    *budget,
                )
            })
            .collect();
        drop(engine);
        std::thread::sleep(Duration::from_secs(2));
        out
    };
    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start native speculative engine"),
    );

    for (name, range) in [
        ("single", 0..1),
        ("heterogeneous", 1..4),
        ("long-window", 4..5),
    ] {
        let before = engine.metrics().spec_decode.unwrap_or_default();
        // Submit each group up front: the middle group mixes verify budgets,
        // then the long request reuses the single-request capture shape.
        let streams: Vec<_> = cases[range.clone()]
            .iter()
            .map(|(_, tokens, budget)| engine.submit(fixed_request(tokens, *budget, None)))
            .collect();
        let specs: Vec<_> = streams
            .into_iter()
            .zip(&cases[range.clone()])
            .map(|(stream, (_, _, budget))| fixed_steps(stream.expect_finished(), *budget))
            .collect();
        // Metrics are published before terminal updates, so the delta is
        // complete once every stream has finished.
        let after = engine
            .metrics()
            .spec_decode
            .expect("native speculative metrics missing");
        let rounds = after.num_drafts - before.num_drafts;
        let proposed = after.num_draft_tokens - before.num_draft_tokens;
        let accepted = after.num_accepted_tokens - before.num_accepted_tokens;
        assert!(
            rounds > 0 && proposed > 0 && accepted > 0,
            "{name}: speculative path inactive"
        );
        assert!(accepted <= proposed, "{name}: accepted exceeds proposed");
        eprintln!(
            "native {name}: window={window}, rounds={rounds}, proposed={proposed}, accepted={accepted}"
        );
        for (i, spec) in range.zip(specs) {
            let (prompt, tokens, budget) = &cases[i];
            check_lossless(&tokenizer, i, prompt, tokens, &baselines[i], &spec)
                .unwrap_or_else(|failure| panic!("native {name}: {failure}"));
            eprintln!(
                "native {name} request {i}: prompt_tokens={}, budget={budget}, generated={}, lossless=pass",
                tokens.len(),
                spec.len()
            );
        }
    }
}

/// Production hedge regression: an explicit stop in the middle of a verify
/// span must be applied before the hedge winner is selected and committed.
/// The parent gate also checks the request-local worker trace, because the
/// final stream alone cannot prove the winner was selected from a truncated
/// span (a broken worker is only rejected at commit, after the fact).
#[test]
fn dflash_hedged_midspan_stop_retains_trigger() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    if std::env::var_os("PEGAINFER_SPEC_HEDGE").is_none() {
        eprintln!(
            "skipping hedged mid-span stop gate: run it through hedged_ladder_passes_the_lossless_gates"
        );
        return;
    }
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let prompt = "Write a short paragraph about a blue";
    let tokenizer = common::load_tokenizer(&model_path);
    let prompt_tokens = tokenizer.encode(prompt, false).expect("encode failed");
    let draft_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&draft_path).join("config.json"))
            .expect("read draft config"),
    )
    .expect("parse draft config");
    let block_size = draft_config["block_size"]
        .as_u64()
        .expect("draft block_size") as usize;
    let min_index = (block_size / 2).max(1);

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start speculative engine"),
    );
    let baseline_params = SamplingParams {
        ignore_eos: true,
        ..SamplingParams::default()
    };
    let baseline = engine
        .submit(request(
            prompt_tokens.clone(),
            baseline_params,
            GENERATED_TOKENS,
        ))
        .expect_finished();
    assert!(matches!(
        baseline.terminal,
        Terminal::Finished {
            reason: FinishReason::Length,
            stop_cause: None,
            completion_tokens,
            ..
        } if completion_tokens == GENERATED_TOKENS && completion_tokens == baseline.tokens.len()
    ));
    let baseline = baseline.tokens;
    let candidate_stops: Vec<(usize, u32)> = baseline
        .iter()
        .enumerate()
        .skip(min_index)
        .take(block_size.saturating_sub(min_index))
        .filter(|(index, token)| !baseline[..*index].contains(token))
        .map(|(index, token)| (index, *token))
        .collect();
    assert!(
        !candidate_stops.is_empty(),
        "baseline did not produce a unique token inside the first verify span"
    );

    let mut stopped_cases = 0usize;
    let mut no_stop_cases = 0usize;
    for (baseline_index, stop_id) in candidate_stops {
        let stopped_params = SamplingParams {
            ignore_eos: true,
            ..SamplingParams::default()
        };
        let mut stopped = request(prompt_tokens.clone(), stopped_params, GENERATED_TOKENS);
        stopped.stop_policy = StopPolicy::new(EosPolicy::Ignore, vec![stop_id]);
        let stream = engine.submit(stopped);
        let request_id = stream.id();
        eprintln!("hedge stop request={request_id}");
        let outcome = stream.expect_finished();

        // Do not `continue` past a candidate: a mid-span stop must still be
        // the final token, and a run that never sampled the stop must terminate
        // at the length limit. Filtering either shape would hide a suffix leak.
        if let Some(position) = outcome.tokens.iter().position(|&token| token == stop_id) {
            assert_eq!(
                position,
                outcome.tokens.len() - 1,
                "stop {stop_id} was followed by {} more token(s) in candidate baseline_index={baseline_index}: {:?}",
                outcome.tokens.len() - 1 - position,
                outcome.tokens
            );
            assert!(matches!(
                outcome.terminal,
                Terminal::Finished {
                    reason: FinishReason::Stop,
                    stop_cause: Some(StopCause::Token(id)),
                    completion_tokens,
                    ..
                } if id == stop_id && completion_tokens == outcome.tokens.len()
            ));
            eprintln!(
                "hedge stop candidate baseline_index={baseline_index} token={stop_id} retained_len={}",
                outcome.tokens.len()
            );
            stopped_cases += 1;
        } else {
            assert!(matches!(
                outcome.terminal,
                Terminal::Finished {
                    reason: FinishReason::Length,
                    stop_cause: None,
                    completion_tokens,
                    ..
                } if completion_tokens == GENERATED_TOKENS && completion_tokens == outcome.tokens.len()
            ));
            no_stop_cases += 1;
        }
    }
    assert!(
        stopped_cases > 0,
        "none of the candidate tokens produced a mid-span explicit stop"
    );
    eprintln!("hedge stop child: {stopped_cases} stopped case(s), {no_stop_cases} no-stop case(s)");
}

/// P2 regression: a request that fits the target context window but lands in the
/// draft's `block_size` in-fill headroom (`max_pos - block_size < prompt +
/// max_tokens <= max_pos`) must be rejected cleanly at admission. Before the
/// admission cap, such a request was admitted on the target's limit and then
/// panicked mid-prefill when the draft allocated KV past its own max positions.
#[test]
fn dflash_request_in_draft_headroom_is_rejected_not_panicked() {
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Read both context windows so the boundary is exact for ANY checkpoint
    // pairing: the request must clear the target's own limit but land inside
    // the draft's final in-fill block `(draft_max - block_size, draft_max]`,
    // where the DFlash admission cap (`draft_max - block_size`) rejects it.
    let config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&model_path).join("config.json")).expect("read config"),
    )
    .expect("parse config");
    let max_pos = config["max_position_embeddings"]
        .as_u64()
        .expect("max_position_embeddings") as usize;
    let draft_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&draft_path).join("config.json"))
            .expect("read draft config"),
    )
    .expect("parse draft config");
    let block_size = draft_config["block_size"]
        .as_u64()
        .expect("draft block_size") as usize;
    let draft_max = draft_config["max_position_embeddings"]
        .as_u64()
        .map_or(max_pos, |v| v as usize);
    let prompt_len = 16usize;
    let total = (draft_max - block_size / 2).min(max_pos);
    if total <= draft_max - block_size {
        eprintln!(
            "skipping draft-headroom case: target max {max_pos} cannot reach the draft in-fill window (draft max {draft_max}, block {block_size})"
        );
        return;
    }
    let max_tokens = total - prompt_len;

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options(Some(PathBuf::from(&draft_path))),
        )
        .expect("failed to start speculative engine"),
    );

    let outcome = engine
        .submit(request(
            vec![100u32; prompt_len],
            SamplingParams::default(),
            max_tokens,
        ))
        .outcome();
    assert!(
        outcome.tokens.is_empty(),
        "draft-headroom request was admitted instead of rejected"
    );
    match outcome.terminal {
        Terminal::Rejected { reason, .. } => {
            eprintln!("draft-headroom request rejected as expected: {reason}");
        }
        Terminal::Finished { .. } => {
            panic!("draft-headroom request was admitted instead of rejected")
        }
        Terminal::Failed { message, .. } => {
            panic!(
                "draft-headroom request errored mid-flight instead of clean rejection: {message}"
            )
        }
    }
}

/// Execution gate for the hedge ladder: re-runs the hedge child suites
/// above in child processes, since the hedge config is read once per process
/// and cannot be toggled in-process.
///
/// The stop child additionally checks that an untrimmed B candidate is not
/// selected over the truncated A candidate, and that context append and KV
/// commit use the same retained length. The losslessness children retain their
/// numerical tie tolerance and only require that the configured hedge path
/// actually ran.
///
/// Strict token equality against an unhedged run is NOT a valid contract:
/// hedged rounds change the verify batch shape, which legally flips bf16 ties,
/// and `--batch-invariant` rejects DFlash.
#[test]
fn hedged_ladder_passes_the_lossless_gates() {
    // Strict mode (CI / validation boxes): every skip below is a failure —
    // the gate must not go green without actually executing the hedge.
    let strict = std::env::var("PEGAINFER_REQUIRE_HEDGE_GATE").is_ok_and(|v| v == "1");
    let (target, draft) = (target_path_or_skip(), draft_path_or_skip());
    let (Some(_), Some(draft_path)) = (target, draft) else {
        assert!(
            !strict,
            "hedged gate requires model fixtures when PEGAINFER_REQUIRE_HEDGE_GATE is set"
        );
        return;
    };
    // A plain DFlash drafter (markov_rank == 0) never hedges; a green run
    // against it would be vacuous.
    let draft_config: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(&draft_path).join("config.json"))
            .expect("read draft config"),
    )
    .expect("parse draft config");
    if draft_config["markov_rank"].as_u64().unwrap_or(0) == 0 {
        assert!(
            !strict,
            "hedged gate requires a DSpark drafter but {draft_path} has markov_rank 0"
        );
        eprintln!(
            "skipping hedged gate: {draft_path} is a plain DFlash drafter (markov_rank 0); \
             point PEGAINFER_DFLASH_TEST_MODEL_PATH at a DSpark checkpoint"
        );
        return;
    }
    // Hold this process's GPU slot for the whole child run: the children own
    // the card, and sibling tests here must not load an engine beside them.
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let exe = std::env::current_exe().expect("test binary path");
    // One child per suite, each with a single exact filter, so the invocation
    // shape is beyond dispute on any libtest version.
    // A hedge-free child would make its lossless pass vacuous, so each child
    // must show expanded spans in the executor's per-round trace.
    let mut total_spans = 0usize;
    let mut total_rounds = 0usize;
    let mut total_wins = 0usize;
    for child_test in [
        "dflash_speculative_greedy_matches_plain_greedy",
        "dflash_concurrent_heterogeneous_is_lossless",
        "dflash_hedged_midspan_stop_retains_trigger",
    ] {
        let output = Command::new(&exe)
            .args(["--exact", child_test, "--test-threads=1", "--nocapture"])
            .env("PEGAINFER_SPEC_HEDGE", "8")
            .env("PEGAINFER_SPEC_HEDGE_POSITIONS", "0,1,2")
            .env("PEGAINFER_TEST_LOG", "1")
            .env_remove("PEGAINFER_SPEC_HEDGE_AUTO")
            .output()
            .expect("spawn hedged child gate");
        let child_stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            output.status.success(),
            "hedged lossless gate '{child_test}' failed:\n{}\n{child_stderr}",
            String::from_utf8_lossy(&output.stdout),
        );
        let mut rounds = 0usize;
        let mut spans = 0usize;
        for line in child_stderr.lines() {
            let Some(rest) = line.split("DFlash hedge: ").nth(1) else {
                continue;
            };
            let mut nums = rest
                .split(|ch: char| !ch.is_ascii_digit())
                .filter(|tok| !tok.is_empty())
                .map(|tok| tok.parse::<usize>().expect("hedge trace number"));
            spans += nums.next().expect("span count");
            let wins = nums.next().expect("win count");
            if child_test != "dflash_hedged_midspan_stop_retains_trigger" {
                total_wins += wins;
            }
            rounds += 1;
        }
        assert!(
            rounds > 0 && spans > 0,
            "child '{child_test}' executed no hedged verify round:\n{child_stderr}"
        );
        if child_test == "dflash_hedged_midspan_stop_retains_trigger" {
            let stop_requests: HashSet<String> = child_stderr
                .lines()
                .filter_map(|line| line.strip_prefix("hedge stop request="))
                .map(str::to_owned)
                .collect();
            assert!(
                !stop_requests.is_empty(),
                "stop child emitted no request marker"
            );
            let mut context_by_round_request: HashMap<(u64, String), usize> = HashMap::new();
            let mut commit_by_round_request: HashMap<(u64, String), usize> = HashMap::new();
            for line in child_stderr.lines() {
                let (length_field, lengths) = if line.contains("Qwen3 DFlash context ") {
                    ("context_len=", &mut context_by_round_request)
                } else if line.contains("Qwen3 speculative commit ") {
                    ("accepted_len=", &mut commit_by_round_request)
                } else {
                    continue;
                };
                let value = |name: &str| {
                    line.split_whitespace()
                        .find_map(|field| field.strip_prefix(name))
                };
                let round = value("round=")
                    .expect("verify round")
                    .parse::<u64>()
                    .expect("numeric verify round");
                let request = value("request=").expect("verify request");
                let length = value(length_field)
                    .expect("verify length")
                    .parse::<usize>()
                    .expect("numeric verify length");
                assert!(
                    lengths
                        .insert((round, request.to_string()), length)
                        .is_none(),
                    "duplicate {length_field} for round={round} request={request}"
                );
            }
            let mut worker_side_truncation = false;
            for line in child_stderr.lines() {
                if !line.contains("Qwen3 DFlash hedge detail ") {
                    continue;
                }
                let value = |name: &str| {
                    line.split_whitespace()
                        .find_map(|field| field.strip_prefix(name))
                };
                let selected = value("selected=");
                let round = value("round=")
                    .expect("hedge round")
                    .parse::<u64>()
                    .expect("numeric hedge round");
                let request = value("request=").expect("hedge request");
                let raw_a = value("raw_a=").and_then(|v| v.parse().ok());
                let raw_b_lens = value("raw_b_lens=").map(|v| {
                    v.split(',')
                        .filter(|value| !value.is_empty())
                        .map(|value| value.parse::<usize>().expect("raw B length"))
                        .collect::<Vec<_>>()
                });
                let selected_len = value("selected_len=")
                    .expect("selected length")
                    .parse::<usize>()
                    .expect("numeric selected length");
                if !stop_requests.contains(request) {
                    continue;
                }
                let key = (round, request.to_string());
                let context_len = context_by_round_request
                    .get(&key)
                    .expect("same-round DFlash context record");
                let commit_len = commit_by_round_request
                    .get(&key)
                    .expect("same-round KV commit record");
                assert_eq!(
                    selected_len, *context_len,
                    "hedge/context mismatch for round={round} request={request}"
                );
                assert_eq!(
                    selected_len, *commit_len,
                    "hedge/commit mismatch for round={round} request={request}"
                );
                let raw_b_max = raw_b_lens
                    .as_ref()
                    .and_then(|lengths| lengths.iter().copied().max());
                if raw_b_max.is_some_and(|raw_b| raw_a.is_some_and(|raw_a| raw_b > raw_a))
                    && selected == Some("A")
                    && raw_b_max.is_some_and(|raw| selected_len < raw)
                {
                    worker_side_truncation = true;
                }
            }
            assert!(
                worker_side_truncation,
                "stop hedge never truncated a candidate before winner/context commit:\n{child_stderr}"
            );
        }
        if child_test != "dflash_hedged_midspan_stop_retains_trigger" {
            total_rounds += rounds;
            total_spans += spans;
        }
    }
    assert!(total_rounds > 0 && total_spans > 0);
    assert!(total_wins > 0);
    assert!(total_spans > total_wins);
}

/// Parse the executor's per-round trace into
/// `(round, request, gated, verified drafts, accepted drafts)`. `RequestId`
/// renders as `req-<n>`, so each field takes the first non-empty digit run
/// after the field name.
fn levers_trace_rows(stderr: &str) -> Vec<(u64, u64, bool, usize, usize)> {
    let mut out = Vec::new();
    for line in stderr.lines() {
        if !line.contains("Qwen3 DFlash context round=") {
            continue;
        }
        let field = |name: &str| -> u64 {
            line.split(name)
                .nth(1)
                .and_then(|rest| {
                    rest.split(|ch: char| !ch.is_ascii_digit())
                        .find(|token| !token.is_empty())
                })
                .and_then(|token| token.parse().ok())
                .unwrap_or_else(|| panic!("missing {name} in trace line: {line}"))
        };
        out.push((
            field("round="),
            field("request="),
            field("gated=") == 1,
            field("verified_draft=") as usize,
            field("accepted_draft=") as usize,
        ));
    }
    out
}

/// Losslessness and reach under the two load levers.
///
/// Both knobs are read once per process from the environment, so a normal test
/// cannot vary them per case. This gate re-execs itself (the hedged gate's
/// pattern) once per configuration and checks the child's lossless pass *and*
/// the executor's per-round trace:
///
/// - `PEGAINFER_SPEC_MAX_BATCH=1` gates every round (the batch is always >= 1),
///   so the one-token verify path is the only path exercised;
/// - `PEGAINFER_SPEC_MAX_DRAFTS=4/2` must keep the greedy and concurrent gates
///   green, and no round may verify more drafts than the cap;
/// - `PEGAINFER_SPEC_MAX_BATCH=3` on the heterogeneous concurrent batch (four
///   staggered budgets): the batch shrinks below the threshold mid-run, and a
///   request that was gated must later accept drafts.
#[test]
fn dflash_spec_levers_keep_losslessness() {
    const GREEDY: &str = "dflash_speculative_greedy_matches_plain_greedy";
    const CONCURRENT: &str = "dflash_concurrent_heterogeneous_is_lossless";

    let (Some(_), Some(_)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    // Every step gated: the one-token round must reproduce plain greedy.
    let trace = run_child_gate(GREEDY, &[("PEGAINFER_SPEC_MAX_BATCH", "1")]);
    let trace_rows = levers_trace_rows(&trace);
    let gated = trace_rows.iter().filter(|row| row.2).count();
    let drafting = trace_rows.iter().filter(|row| !row.2 && row.3 > 0).count();
    eprintln!(
        "spec lever gate: child={GREEDY} env=MAX_BATCH=1 gated_rows={gated} \
         speculating_rows={drafting}"
    );
    assert!(
        gated > 0
            && drafting == 0
            && trace_rows
                .iter()
                .all(|row| row.2 && row.3 == 0 && row.4 <= 1),
        "PEGAINFER_SPEC_MAX_BATCH=1 still speculated (gated={gated}, drafting={drafting}):\n{trace}"
    );

    // Trimmed spans stay lossless, and no round verifies more than the cap.
    for cap in ["4", "2"] {
        let cap_len: usize = cap.parse().expect("numeric draft cap");
        for child_test in [GREEDY, CONCURRENT] {
            let trace = run_child_gate(child_test, &[("PEGAINFER_SPEC_MAX_DRAFTS", cap)]);
            let trace_rows = levers_trace_rows(&trace);
            let drafting = trace_rows.iter().filter(|row| !row.2 && row.3 > 0).count();
            let max_drafts = trace_rows.iter().map(|row| row.3).max().unwrap_or(0);
            eprintln!(
                "spec lever gate: child={child_test} env=MAX_DRAFTS={cap} gated_rows=0 \
                 speculating_rows={drafting} max_drafts={max_drafts}"
            );
            assert!(
                trace_rows.iter().all(|row| !row.2),
                "the gate must stay off when only MAX_DRAFTS is set:\n{trace}"
            );
            assert!(
                drafting > 0 && max_drafts <= cap_len,
                "trim K={cap} on '{child_test}' verified {max_drafts} drafts \
                 (drafting rounds={drafting}):\n{trace}"
            );
        }
    }

    // Resume, checked per request: aggregate counts cannot show it.
    let trace = run_child_gate(CONCURRENT, &[("PEGAINFER_SPEC_MAX_BATCH", "3")]);
    let trace_rows = levers_trace_rows(&trace);
    let gated = trace_rows.iter().filter(|row| row.2).count();
    let drafting = trace_rows.iter().filter(|row| !row.2 && row.3 > 0).count();
    eprintln!(
        "spec lever gate: child={CONCURRENT} env=MAX_BATCH=3 gated_rows={gated} \
         speculating_rows={drafting}"
    );
    let resumed = trace_rows.iter().enumerate().any(|(index, row)| {
        !row.2
            && row.3 > 0
            && row.4 > 0
            && trace_rows[..index]
                .iter()
                .any(|earlier| earlier.1 == row.1 && earlier.2)
    });
    assert!(
        gated > 0 && drafting > 0 && resumed,
        "no request was gated and then later accepted drafts \
         (gated={gated}, drafting={drafting}):\n{trace}"
    );
}

/// The same launch with the prefix cache left on, for the joint APC+spec gate.
/// The legacy gates force it off so both arms take the same cold prefill path.
fn launch_options_with_prefix_cache(draft: Option<PathBuf>) -> Qwen3LaunchOptions {
    let mut options = launch_options(draft);
    options.no_prefix_cache = false;
    options
}

/// A warm prefix hit must restore the drafter's captured rows, not just the
/// target KV: the second request reuses the prompt's blocks, keeps producing
/// the baseline tokens (up to a bf16 tie), and actually drafts again.
#[test]
fn dflash_warm_prefix_keeps_drafting() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    let prompt_tokens = tokenizer.encode(&prompt, false).expect("encode failed");
    assert!(
        prompt_tokens.len() > 4 * 16,
        "the prompt must span several 16-token blocks, got {} tokens",
        prompt_tokens.len()
    );

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    // Cold run: fills the target KV prefix cache and the paged draft K/V pool.
    // Metrics before the first served step expose no counters yet; the delta
    // from zero is still the cold run's own contribution.
    let cold_base = engine.metrics().spec_decode.unwrap_or_default();
    let cold_outcome = engine
        .submit(request(
            prompt_tokens.clone(),
            SamplingParams::default(),
            32,
        ))
        .expect_finished();
    let cold_cached = cold_outcome.cached_tokens.unwrap_or(0);
    let _cold = to_run(cold_outcome);
    assert_eq!(cold_cached, 0, "the first (cache-filling) run must be cold");
    let cold = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    let cold_drafts = cold.num_drafts - cold_base.num_drafts;
    let cold_accepted = cold.num_accepted_tokens - cold_base.num_accepted_tokens;

    // Plain baseline with logprobs: it skips drafting and leaves the commit
    // trace the lossless check needs.
    let baseline = generate(&engine, prompt_tokens.clone(), LOGPROBS, 32);

    // Warm run: same prompt, prefix hit, drafter restored from the capture
    // cache. It must be the last run so `check_lossless` can read its trace.
    let warm_outcome = engine
        .submit(request(
            prompt_tokens.clone(),
            SamplingParams::default(),
            32,
        ))
        .expect_finished();
    let warm_cached = warm_outcome.cached_tokens.unwrap_or(0);
    let warm = to_run(warm_outcome);
    assert!(
        warm_cached > 0,
        "the warm request did not report a prefix-cache hit"
    );
    check_lossless(&tokenizer, 0, &prompt, &prompt_tokens, &baseline, &warm)
        .expect("warm-prefix speculative run must stay lossless");

    let after = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    let warm_drafts = after.num_drafts - cold.num_drafts;
    let warm_accepted = after.num_accepted_tokens - cold.num_accepted_tokens;
    assert!(
        cold_drafts > 0 && warm_drafts > 0,
        "the cold or warm request did not draft (cold {cold_drafts}, warm {warm_drafts})"
    );
    let cold_rate = cold_accepted as f64 / cold_drafts as f64;
    let warm_rate = warm_accepted as f64 / warm_drafts as f64;
    eprintln!(
        "warm prefix: cold {cold_drafts} rounds / {cold_accepted} accepted ({cold_rate:.3}); \
         warm {warm_drafts} rounds / {warm_accepted} accepted ({warm_rate:.3})"
    );
    assert!(
        warm_accepted > 0,
        "the warm request drafted but accepted nothing ({warm_drafts} rounds)"
    );
    // The restored rows are the same target hidden states the cold prefill
    // captured, so the warm accept rate should track the cold rate; a
    // mis-shifted/truncated restore collapses it far below this floor. The
    // measured L20 run was identical (4 rounds / 27 accepted both sides); 90%
    // leaves room for a bf16 tie without admitting a shifted context.
    assert!(
        warm_rate >= cold_rate * 0.9,
        "warm accept rate {warm_rate:.3} is below the cold rate {cold_rate:.3} \
         (cold {cold_drafts}/{cold_accepted}, warm {warm_drafts}/{warm_accepted})"
    );
}

/// A conversation whose final served step seals a block must publish that
/// block on finish: the next turn's prompt reaches the boundary, so without a
/// publish-on-drop its all-or-nothing lookup misses and it plain-decodes.
#[test]
fn dflash_finish_publishes_last_sealed_block() {
    const RESPONSE: usize = 20;
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(80);
    let encoded = tokenizer.encode(&text, false).expect("encode failed");
    let blocks = encoded.len() / 16;
    assert!(blocks >= 8, "the text must span several blocks");
    // `prompt + response` is one token past the boundary, so the final served
    // step seals a full block and then emits a partial tail. The exact-boundary
    // case is covered separately by
    // `dflash_exact_boundary_matches_one_block_short`.
    let prompt_len = blocks * 16 + 1 - RESPONSE;
    let prompt_tokens = encoded[..prompt_len].to_vec();

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    // First turn: exactly RESPONSE tokens (ignore EOS), so `prompt_len +
    // RESPONSE` lands on a block boundary and the last step seals it.
    let first = engine
        .submit(request(
            prompt_tokens.clone(),
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            RESPONSE,
        ))
        .expect_finished();
    assert_eq!(
        first.tokens.len(),
        RESPONSE,
        "ignore_eos must produce exactly the max-token count"
    );
    assert_eq!(
        first.cached_tokens.unwrap_or(0),
        0,
        "the first turn must be cold"
    );
    let first_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(
        first_spec.num_drafts > 0,
        "the first turn did not draft, so it never sealed the final block through verify"
    );

    // Second turn: the first turn's exact prompt + response + one suffix token.
    // The match cap is `(len - 1) / 16`, so it can reuse every block of the
    // finished turn only if the last one was published on finish.
    let mut second_prompt = prompt_tokens;
    second_prompt.extend_from_slice(&first.tokens);
    second_prompt.push(encoded[prompt_len]);
    let warm_base = first_spec;
    let second = engine
        .submit(request(
            second_prompt,
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            8,
        ))
        .expect_finished();
    let cached = second.cached_tokens.unwrap_or(0);
    assert_eq!(
        cached,
        blocks * 16,
        "the second turn did not reuse the finished turn's last sealed block"
    );
    let warm_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(
        warm_spec.num_drafts > warm_base.num_drafts,
        "the warm turn kept the KV hit but did not draft ({} -> {} drafts); \
         the finish publish is missing",
        warm_base.num_drafts,
        warm_spec.num_drafts
    );
}

/// A prefill-only turn (max_tokens=1) never runs a verify round. Its prompt
/// blocks must still be tagged when they are registered, or the next turn's
/// prefix hit cannot restore draft K/V and plainly decodes.
#[test]
fn dflash_prefill_only_turn_warms_prefix() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(80);
    let encoded = tokenizer.encode(&text, false).expect("encode failed");
    let prompt_len = (encoded.len() / 16) * 16;
    assert!(prompt_len > 4 * 16, "the prompt must span several blocks");
    let prompt_tokens = encoded[..prompt_len].to_vec();

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    let first = engine
        .submit(request(
            prompt_tokens.clone(),
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            1,
        ))
        .expect_finished();
    assert_eq!(first.tokens.len(), 1);
    assert_eq!(first.cached_tokens.unwrap_or(0), 0);
    let first_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");

    let mut second_prompt = prompt_tokens;
    second_prompt.extend_from_slice(&first.tokens);
    second_prompt.push(encoded[prompt_len]);
    let warm_base = first_spec;
    let second = engine
        .submit(request(
            second_prompt,
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            8,
        ))
        .expect_finished();
    assert_eq!(
        second.cached_tokens.unwrap_or(0),
        prompt_len,
        "the prefill-only turn's prompt blocks were not matchable"
    );
    let warm_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(
        warm_spec.num_drafts > warm_base.num_drafts,
        "the warm turn did not draft ({} -> {} drafts)",
        warm_base.num_drafts,
        warm_spec.num_drafts
    );
}

/// A turn ending exactly on a block boundary leaves its last token (the verify
/// bonus) dangling: kvbm stages the block it completes but registers it only
/// after the next forward. The next turn must therefore match one block short
/// and still draft; matching the full turn would attend to a row that was never
/// written.
#[test]
fn dflash_exact_boundary_matches_one_block_short() {
    const RESPONSE: usize = 20;
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(80);
    let encoded = tokenizer.encode(&text, false).expect("encode failed");
    let blocks = encoded.len() / 16;
    assert!(blocks >= 8, "the text must span several blocks");
    // `prompt + response` lands exactly on a block boundary, so the final token
    // of the turn is the verify bonus, whose KV was never forwarded.
    let prompt_len = blocks * 16 - RESPONSE;
    let prompt_tokens = encoded[..prompt_len].to_vec();

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    let first = engine
        .submit(request(
            prompt_tokens.clone(),
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            RESPONSE,
        ))
        .expect_finished();
    assert_eq!(first.tokens.len(), RESPONSE);
    assert_eq!(first.cached_tokens.unwrap_or(0), 0);
    let first_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(first_spec.num_drafts > 0);

    let mut second_prompt = prompt_tokens;
    second_prompt.extend_from_slice(&first.tokens);
    second_prompt.push(encoded[prompt_len]);
    let warm_base = first_spec;
    let second = engine
        .submit(request(
            second_prompt,
            SamplingParams {
                ignore_eos: true,
                ..SamplingParams::default()
            },
            8,
        ))
        .expect_finished();
    assert_eq!(
        second.cached_tokens.unwrap_or(0),
        (blocks - 1) * 16,
        "the bonus-completed block must not be matchable"
    );
    let warm_spec = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(
        warm_spec.num_drafts > warm_base.num_drafts,
        "a one-block-short match must still draft ({} -> {} drafts)",
        warm_base.num_drafts,
        warm_spec.num_drafts
    );
}

/// Manual gate for the shared-prefix batch scenario: 64 warm requests on one
/// 4000-token prefix must finish on a 46 GB card and should speculate. The
/// draft-state budget bounds the lane; a batch larger than its ceiling falls
/// back to zero draft rounds (documented in `prefix-cache.md`).
#[test]
#[ignore = "manual 64-request shared-prefix liveness/memory gate"]
fn dflash_shared_prefix_batch_stays_bounded() {
    const PROMPT_TOKENS: usize = 4000;
    const REQUESTS: usize = 64;
    common::harness::init_capture_logging();
    let model_path = target_path_or_skip().expect("this gate needs the target weights");
    let draft_path = draft_path_or_skip().expect("this gate needs the drafter weights");
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(500);
    let mut prompt = tokenizer.encode(&text, false).expect("encode failed");
    assert!(
        prompt.len() >= PROMPT_TOKENS,
        "text only encoded to {} tokens",
        prompt.len()
    );
    prompt.truncate(PROMPT_TOKENS);

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    let seed = engine
        .submit(request(prompt.clone(), SamplingParams::default(), 16))
        .expect_finished();
    assert_eq!(
        seed.cached_tokens.unwrap_or(0),
        0,
        "the seed turn must be cold"
    );
    let base = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");

    let streams: Vec<_> = (0..REQUESTS)
        .map(|_| {
            engine.submit(request(
                prompt.clone(),
                SamplingParams {
                    ignore_eos: true,
                    ..SamplingParams::default()
                },
                16,
            ))
        })
        .collect();
    let mut restored = 0;
    for (i, stream) in streams.into_iter().enumerate() {
        let outcome = stream.expect_finished();
        let cached = outcome.cached_tokens.unwrap_or(0);
        assert_eq!(outcome.tokens.len(), 16, "request {i} stopped early");
        if cached > 0 {
            restored += 1;
        }
    }
    assert!(
        restored >= REQUESTS / 2,
        "only {restored}/{REQUESTS} requests hit the shared prefix"
    );
    let after = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert!(
        after.num_drafts > base.num_drafts,
        "64 shared-prefix requests did not speculate ({} -> {})",
        base.num_drafts,
        after.num_drafts
    );
    eprintln!(
        "shared prefix batch: {restored}/{REQUESTS} restored, drafts {} -> {}",
        base.num_drafts, after.num_drafts
    );
}

/// A prefix whose blocks were registered without a drafter state (a logprob
/// request does not capture) has no draft-KV tag. A later normal request keeps
/// the target KV hit but must plain-decode instead of reading stale pool rows.
#[test]
fn dflash_untagged_prefix_falls_back_to_plain_decode() {
    common::harness::init_capture_logging();
    let (Some(model_path), Some(draft_path)) = (target_path_or_skip(), draft_path_or_skip()) else {
        return;
    };
    let _gpu = GPU
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let tokenizer = common::load_tokenizer(&model_path);
    let prompt = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    let prompt_tokens = tokenizer.encode(&prompt, false).expect("encode failed");
    assert!(
        prompt_tokens.len() > 4 * 16,
        "the prompt must span several 16-token blocks, got {} tokens",
        prompt_tokens.len()
    );

    let engine = EngineHarness::new(
        pegainfer_qwen3::launch(
            Path::new(&model_path),
            launch_options_with_prefix_cache(Some(draft_path.into())),
        )
        .expect("failed to start speculative engine"),
    );

    let mut seed = request(prompt_tokens.clone(), SamplingParams::default(), 32);
    seed.logprobs = Some(1);
    let cold = engine.submit(seed).expect_finished();
    assert_eq!(
        cold.cached_tokens.unwrap_or(0),
        0,
        "the seed run must be cold"
    );
    let before = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");

    let warm = engine
        .submit(request(prompt_tokens, SamplingParams::default(), 32))
        .expect_finished();
    let warm_cached = warm.cached_tokens.unwrap_or(0);
    assert!(
        warm_cached > 0,
        "the warm request must still hit the KV prefix"
    );
    assert!(
        !warm.tokens.is_empty(),
        "the warm request produced no tokens"
    );

    let after = engine
        .metrics()
        .spec_decode
        .expect("drafter must be loaded");
    assert_eq!(
        after.num_drafts, before.num_drafts,
        "an untagged prefix must plain-decode (drafts {} -> {})",
        before.num_drafts, after.num_drafts
    );
    eprintln!(
        "untagged prefix fallback: cached_tokens={warm_cached} drafts={}->{}",
        before.num_drafts, after.num_drafts
    );
}
