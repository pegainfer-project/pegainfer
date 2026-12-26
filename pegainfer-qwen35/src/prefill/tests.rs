use anyhow::Result;
use pegainfer_kv_store::RequestKv;

use crate::prefix_cache::Qwen35PrefixCache;
use crate::recurrent_state::RecurrentState;
use crate::weights::Qwen35Model;

// Bounds calibrated for shape-dependent BF16 rounding in whole-model continuation.
const RECURRENT_STATE_MEAN_TOL: f32 = 2.5e-4;
const RECURRENT_STATE_P99_TOL: f32 = 2.0e-3;
const CONV_STATE_MEAN_TOL: f32 = 1.5625e-2;
const CONV_STATE_P99_TOL: f32 = 6.25e-2;
const LOGIT_MEAN_TOL: f32 = 0.06;
const LOGIT_P99_TOL: f32 = 0.20;

fn assert_distribution_close(
    label: &str,
    expected: &[f32],
    actual: &[f32],
    mean_tolerance: f32,
    p99_tolerance: f32,
) {
    assert_eq!(expected.len(), actual.len(), "{label} length mismatch");
    assert!(!expected.is_empty(), "{label} must not be empty");

    let mut deltas = Vec::with_capacity(expected.len());
    for (index, (&left, &right)) in expected.iter().zip(actual).enumerate() {
        assert!(
            left.is_finite() && right.is_finite(),
            "{label} contains a non-finite value at {index}: expected={left} actual={right}"
        );
        deltas.push((left - right).abs());
    }
    deltas.sort_by(f32::total_cmp);

    let mean =
        (deltas.iter().map(|&value| f64::from(value)).sum::<f64>() / deltas.len() as f64) as f32;
    let p50 = deltas[deltas.len().saturating_sub(1) * 50 / 100];
    let p99 = deltas[deltas.len().saturating_sub(1) * 99 / 100];
    let max = *deltas.last().expect("non-empty deltas");
    eprintln!(
        "{label}: elements={} mean_abs={mean:.8} p50_abs={p50:.8} p99_abs={p99:.8} max_abs={max:.8} mean_tol={mean_tolerance} p99_tol={p99_tolerance}",
        deltas.len()
    );

    assert!(
        mean <= mean_tolerance,
        "{label} mean_abs {mean} exceeds {mean_tolerance}"
    );
    assert!(
        p99 <= p99_tolerance,
        "{label} p99_abs {p99} exceeds {p99_tolerance}"
    );
}

fn assert_recurrent_continuation(
    model: &Qwen35Model,
    unchunked: &RecurrentState,
    chunked: &RecurrentState,
) -> Result<()> {
    assert_eq!(unchunked.seq_len, 128);
    assert_eq!(chunked.seq_len, 128);
    assert_eq!(
        unchunked.layout(),
        chunked.layout(),
        "linear recurrent layout mismatch"
    );

    let ctx = model.device_ctx();
    for layer in 0..unchunked.layout().num_linear_layers {
        let expected_state = ctx.stream.clone_dtoh(&unchunked.layer_state_view(layer))?;
        let actual_state = ctx.stream.clone_dtoh(&chunked.layer_state_view(layer))?;
        let expected_conv: Vec<f32> = ctx
            .stream
            .clone_dtoh(&unchunked.layer_conv_view(layer))?
            .into_iter()
            .map(half::bf16::to_f32)
            .collect();
        let actual_conv: Vec<f32> = ctx
            .stream
            .clone_dtoh(&chunked.layer_conv_view(layer))?
            .into_iter()
            .map(half::bf16::to_f32)
            .collect();
        ctx.sync()?;

        assert_distribution_close(
            &format!("real-model layer {layer} recurrent state"),
            &expected_state,
            &actual_state,
            RECURRENT_STATE_MEAN_TOL,
            RECURRENT_STATE_P99_TOL,
        );
        assert_distribution_close(
            &format!("real-model layer {layer} conv state"),
            &expected_conv,
            &actual_conv,
            CONV_STATE_MEAN_TOL,
            CONV_STATE_P99_TOL,
        );
    }
    Ok(())
}

fn assert_logits_close(label: &str, expected: &[f32], actual: &[f32]) -> u32 {
    assert_distribution_close(label, expected, actual, LOGIT_MEAN_TOL, LOGIT_P99_TOL);

    let expected_top = pegainfer_sample::token_logprob_from_row(expected, 0, 1)
        .and_then(|summary| summary.top_logprobs.into_iter().next())
        .expect("baseline logits must contain a top token");
    let actual_top = pegainfer_sample::token_logprob_from_row(actual, 0, 1)
        .and_then(|summary| summary.top_logprobs.into_iter().next())
        .expect("candidate logits must contain a top token");
    eprintln!(
        "{label}: expected_token={} actual_token={} expected_logprob={:.6} actual_logprob={:.6}",
        expected_top.0, actual_top.0, expected_top.1, actual_top.1
    );
    assert_eq!(
        actual_top.0, expected_top.0,
        "{label} greedy token parity failed"
    );
    expected_top.0
}

fn run_prefill_case(
    model: &Qwen35Model,
    cache: &Qwen35PrefixCache,
    tokens: &[u32],
    split_at: Option<usize>,
) -> Result<(RequestKv, RecurrentState, Vec<f32>)> {
    let mut workspace = model.create_prefill_workspace(tokens.len())?;
    run_prefill_case_with_workspace(model, cache, tokens, split_at, &mut workspace)
}

fn run_prefill_case_with_workspace(
    model: &Qwen35Model,
    cache: &Qwen35PrefixCache,
    tokens: &[u32],
    split_at: Option<usize>,
    workspace: &mut crate::prefill::PrefillWorkspace,
) -> Result<(RequestKv, RecurrentState, Vec<f32>)> {
    let mut kv = cache.pool().new_request(tokens.to_vec(), 2, None);
    let mut recurrent = RecurrentState::new(model.device_ctx(), model.config(), model.geometry)?;
    let remaining = if let Some(split) = split_at {
        cache.schedule_prefill(&mut kv, split)?;
        drop(model.prefill_last_hidden(
            &tokens[..split],
            &cache.prefill_view(&kv, split),
            cache.buffer(),
            &mut recurrent,
            workspace,
        )?);
        cache.apply_prefill(&mut kv, None)?;
        assert_eq!(recurrent.seq_len, split);
        &tokens[split..]
    } else {
        tokens
    };
    cache.schedule_prefill(&mut kv, remaining.len())?;
    let last = model.prefill_last_hidden(
        remaining,
        &cache.prefill_view(&kv, remaining.len()),
        cache.buffer(),
        &mut recurrent,
        workspace,
    )?;
    let mut logits = model
        .batch_last_hidden_logits(&[last])?
        .to_host(model.device_ctx())?;
    // Alignment-only output rows are masked to -inf and are not vocabulary tokens.
    logits.truncate(model.config().decodable_vocab);
    Ok((kv, recurrent, logits))
}

fn first_decode_logits(
    model: &Qwen35Model,
    cache: &Qwen35PrefixCache,
    token: u32,
    kv: &mut RequestKv,
    recurrent: &RecurrentState,
) -> Result<Vec<f32>> {
    cache.apply_prefill(kv, Some(token))?;
    let mut graph =
        model.create_batch_decode_graph_state_with_capacity(1, cache.pool().padding_block_id())?;
    graph.copy_state_to_slot(model.device_ctx(), recurrent, 0)?;
    cache.schedule_decode(kv)?;
    model.batch_decode_graph(
        &[token],
        &[cache.decode_view(kv)],
        &[0],
        cache.buffer(),
        &mut graph,
        crate::batch_decode::DecodeGraphUse::Serve,
    )?;
    let mut logits = graph.buffers.logits.to_host(model.device_ctx())?;
    logits.truncate(model.config().decodable_vocab);
    cache.revert_schedule(kv)?;
    cache.release_request(kv)?;
    Ok(logits)
}

#[test]
#[ignore = "requires SM120, a validated candidate identity, and Qwen3.5-4B weights"]
fn flashinfer_gdn_chunk_continuation_and_model_outputs_match() -> Result<()> {
    let acceptance = crate::test_fixture::GdnAcceptance::candidate()?;
    let model_path = acceptance
        .model_path("flashinfer_gdn_chunk_continuation_and_model_outputs_match")?
        .expect("chunk-continuation gate requires PEGAINFER_TEST_MODEL_PATH");
    let model = acceptance.load_model(
        &model_path,
        1,
        crate::DEFAULT_MAX_PREFILL_TOKENS,
        crate::Qwen35DecodeOverlap::Off,
    )?;

    let cache =
        Qwen35PrefixCache::new(model.kv_buffer().clone(), model.kv_buffer().num_blocks(), 0)?;

    // These deterministic token ids are only model inputs. All hidden values,
    // Q/K/V/gates, recurrent state, and logits come from the real 4B weights.
    let tokens = (0..128)
        .map(|index| 100 + (index * 17 % 1000) as u32)
        .collect::<Vec<_>>();
    let (mut unchunked_kv, unchunked_state, unchunked_prefill_logits) =
        run_prefill_case(&model, &cache, &tokens, None)?;
    let (mut chunked_kv, chunked_state, chunked_prefill_logits) =
        run_prefill_case(&model, &cache, &tokens, Some(64))?;

    assert_recurrent_continuation(&model, &unchunked_state, &chunked_state)?;
    let decode_token = assert_logits_close(
        "real-model last-token logits",
        &unchunked_prefill_logits,
        &chunked_prefill_logits,
    );

    let unchunked_decode = first_decode_logits(
        &model,
        &cache,
        decode_token,
        &mut unchunked_kv,
        &unchunked_state,
    )?;
    let chunked_decode = first_decode_logits(
        &model,
        &cache,
        decode_token,
        &mut chunked_kv,
        &chunked_state,
    )?;
    assert_logits_close(
        "real-model first-decode logits",
        &unchunked_decode,
        &chunked_decode,
    );

    Ok(())
}

fn assert_recurrent_states_exact(
    model: &Qwen35Model,
    lhs: &RecurrentState,
    rhs: &RecurrentState,
    context: &str,
) -> Result<()> {
    assert_eq!(
        lhs.seq_len, rhs.seq_len,
        "{context} recurrent seq_len mismatch"
    );
    assert_eq!(
        lhs.layout(),
        rhs.layout(),
        "{context} linear recurrent layout mismatch"
    );
    let ctx = model.device_ctx();
    for layer_idx in 0..lhs.layout().num_linear_layers {
        let lhs_state = ctx.stream.clone_dtoh(&lhs.layer_state_view(layer_idx))?;
        let rhs_state = ctx.stream.clone_dtoh(&rhs.layer_state_view(layer_idx))?;
        let lhs_conv = ctx.stream.clone_dtoh(&lhs.layer_conv_view(layer_idx))?;
        let rhs_conv = ctx.stream.clone_dtoh(&rhs.layer_conv_view(layer_idx))?;
        ctx.sync()?;
        assert_eq!(
            lhs_state, rhs_state,
            "{context} recurrent state diverged at layer={layer_idx}"
        );
        assert_eq!(
            lhs_conv, rhs_conv,
            "{context} conv state diverged at layer={layer_idx}"
        );
    }
    Ok(())
}

/// Reusing one `PrefillWorkspace` across shrinking, growing, and non-64-aligned
/// chunk lengths must match fresh per-pass workspaces bit-for-bit, proving no
/// stale tail values leak through pass buffers or GDR scratch (`a_inv` upper
/// triangle included).
#[test]
fn prefill_workspace_reuse_matches_fresh_across_varying_chunk_lengths() -> Result<()> {
    let Some(model_path) = crate::test_fixture::model_path_or_skip(
        "prefill_workspace_reuse_matches_fresh_across_varying_chunk_lengths",
    ) else {
        return Ok(());
    };
    let model = Qwen35Model::from_safetensors(&model_path, 0, 1, 0)?;
    let cache =
        Qwen35PrefixCache::new(model.kv_buffer().clone(), model.kv_buffer().num_blocks(), 0)?;

    let mut shared_workspace = model.create_prefill_workspace(512)?;

    // Start with a wide pass (300 tokens) to populate every buffer well past
    // subsequent smaller/partial-tile lengths, then exercise 1, 17, 64, 131, 257.
    let lengths = [300usize, 17, 131, 64, 1, 257, 45];
    for (idx, &len) in lengths.iter().enumerate() {
        let tokens: Vec<u32> = (0..len)
            .map(|pos| 100 + ((pos * 31 + idx * 97) % 1000) as u32)
            .collect();

        let (mut reused_kv, reused_state, reused_logits) =
            run_prefill_case_with_workspace(&model, &cache, &tokens, None, &mut shared_workspace)?;
        cache.apply_prefill(&mut reused_kv, Some(0))?;
        cache.release_request(&mut reused_kv)?;

        let (mut fresh_kv, fresh_state, fresh_logits) =
            run_prefill_case(&model, &cache, &tokens, None)?;
        cache.apply_prefill(&mut fresh_kv, Some(0))?;
        cache.release_request(&mut fresh_kv)?;

        assert_eq!(
            reused_logits, fresh_logits,
            "reused workspace logits diverged from fresh workspace at len={len}"
        );
        assert_recurrent_states_exact(
            &model,
            &reused_state,
            &fresh_state,
            &format!("reused workspace at len={len}"),
        )?;
    }

    // Also verify a prompt longer than workspace capacity chunks cleanly through
    // the same workspace without reallocating, matching fresh per-chunk
    // workspaces at the exact same 96/96/28 boundaries bit-for-bit.
    let mut small_workspace = model.create_prefill_workspace(96)?;
    let long_tokens: Vec<u32> = (0..220).map(|pos| 200 + (pos * 13 % 900) as u32).collect();
    let (mut long_kv, long_state, long_logits) =
        run_prefill_case_with_workspace(&model, &cache, &long_tokens, None, &mut small_workspace)?;
    cache.apply_prefill(&mut long_kv, Some(0))?;
    cache.release_request(&mut long_kv)?;

    let mut fresh_long_kv = cache.pool().new_request(long_tokens.clone(), 2, None);
    let mut fresh_long_state =
        RecurrentState::new(model.device_ctx(), model.config(), model.geometry)?;
    let chunks: Vec<&[u32]> = long_tokens.chunks(96).collect();
    assert_eq!(
        chunks.iter().map(|c| c.len()).collect::<Vec<_>>(),
        vec![96, 96, 28]
    );
    let mut fresh_last = None;
    for (idx, chunk) in chunks.iter().enumerate() {
        let mut fresh_ws = model.create_prefill_workspace(chunk.len())?;
        cache.schedule_prefill(&mut fresh_long_kv, chunk.len())?;
        let last = model.prefill_last_hidden(
            chunk,
            &cache.prefill_view(&fresh_long_kv, chunk.len()),
            cache.buffer(),
            &mut fresh_long_state,
            &mut fresh_ws,
        )?;
        if idx + 1 < chunks.len() {
            cache.apply_prefill(&mut fresh_long_kv, None)?;
        } else {
            fresh_last = Some(last);
        }
    }
    let mut fresh_long_logits = model
        .batch_last_hidden_logits(&[fresh_last.expect("final chunk must produce hidden state")])?
        .to_host(model.device_ctx())?;
    fresh_long_logits.truncate(model.config().decodable_vocab);
    cache.apply_prefill(&mut fresh_long_kv, Some(0))?;
    cache.release_request(&mut fresh_long_kv)?;

    assert_eq!(
        long_logits, fresh_long_logits,
        "over-capacity 96/96/28 logits diverged from fresh per-chunk workspaces"
    );
    assert_recurrent_states_exact(
        &model,
        &long_state,
        &fresh_long_state,
        "over-capacity 96/96/28 workspace reuse",
    )?;

    Ok(())
}
