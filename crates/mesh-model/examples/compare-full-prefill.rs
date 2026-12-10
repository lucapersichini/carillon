//! Actual sixteen-layer one-token prefill, not a generation loop or peer loader.
use mesh_engine::{EngineError, OutputHead, RmsNorm, Tensor, gather_embeddings};
use mesh_model::{Checkpoint, DecoderStack, Result, TextTokenizer, TokenizerLimits};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
#[path = "stack_support/bundles.rs"]
mod bundles;
use bundles::{MIB, compare, hash, ids, load_layer, names, open};

fn compare_logits(actual: &[f32], reference: &Value) -> Result<Value> {
    let expected = reference.as_array().ok_or("missing reference logits")?;
    if actual.len() != 50304 || expected.len() != actual.len() {
        return Err("full vocabulary shape mismatch".into());
    }
    let mut max = 0_f64;
    let mut component_violations = 0;
    for (a, b) in actual.iter().zip(expected) {
        let b = b.as_f64().ok_or("invalid reference logit")?;
        let error = (f64::from(*a) - b).abs();
        max = max.max(error);
        if error > 2e-5 + 2e-4 * b.abs() {
            component_violations += 1;
        }
        if !a.is_finite() || !b.is_finite() || error > 1e-4 + 2e-4 * b.abs() {
            return Err(format!("full-depth logit mismatch: {error}").into());
        }
    }
    Ok(
        json!({"values":actual.len(),"max_abs_error":max,"absolute_tolerance":1e-4,
        "relative_tolerance":2e-4,"original_component_tolerance_violations":component_violations}),
    )
}

#[path = "stack_support/provider.rs"]
mod provider;
use provider::Provider;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let diagnostic = args.len() == 3 && args[1] == "--diagnostics";
    if args.len() != 1 && !diagnostic {
        return Err(
            "usage: compare-full-prefill ORACLE_DIRECTORY [--diagnostics NEW_LOCAL_JSON_FILE]"
                .into(),
        );
    }
    let root = Path::new(&args[0]);
    let mut bytes = Vec::new();
    File::open(root.join("full.json"))?
        .take((8 * MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * MIB {
        return Err("full oracle byte limit".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    drop(bytes);
    if oracle["schema"] != "full-prefill-v1"
        || oracle["model"] != "allenai/OLMoE-1B-7B-0924"
        || oracle["revision"] != "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
        || oracle["prompt"] != "The"
        || oracle["tokenizer_sha256"]
            != "a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40"
    {
        return Err("unsupported full prefill oracle".into());
    }
    let layers = oracle["layers"].as_array().ok_or("missing layers")?;
    if layers.len() != 16 {
        return Err("full model requires all sixteen layers".into());
    }
    let tokens = ids(&oracle["tokens"])?;
    let embedding_ids = ids(&oracle["embedding_ids"])?;
    if tokens.len() != 1 || embedding_ids.len() > 64 {
        return Err("bounded prefill token contract".into());
    }
    let start = Instant::now();
    let tokenizer = TextTokenizer::open(
        &root.join("tokenizer.json"),
        hash(&oracle["tokenizer_sha256"])?,
        TokenizerLimits {
            max_input_bytes: 64,
            max_tokens: 1,
            max_decoded_bytes: 256,
            model_vocabulary_size: 50304,
        },
    )?;
    if tokenizer.encode("The", false)? != tokens {
        return Err("native prompt tokenization mismatch".into());
    }
    let table = open(root, &oracle["embeddings"], "embeddings.safetensors")?
        .matrices(&names(&oracle["embeddings"], 1)?, MIB)?
        .pop()
        .ok_or("missing embedding table")?;
    if table.cols() != 2048 {
        return Err("embedding width mismatch".into());
    }
    let input = gather_embeddings(&table, &embedding_ids, &tokens, MIB)?;
    // Fixed validated architecture permits aggregate dense-payload preflight.
    let dense_bytes = 16_usize * (4 * 2048 * 2048 * 4 + 4 * 2048 * 4 + 64 * 2048 * 4)
        + 50304 * 2048 * 4
        + 2048 * 4
        + table.data().len() * 4;
    if dense_bytes > 2 * 1024 * MIB {
        return Err("aggregate dense-weight payload budget".into());
    }
    let loaded = layers
        .iter()
        .enumerate()
        .map(|(i, l)| load_layer(root, l, i))
        .collect::<Result<Vec<_>>>()?;
    let desc = &oracle["head"];
    if desc["file"] != "output.safetensors" {
        return Err("noncanonical head source".into());
    }
    let source = Checkpoint::open(
        &root.join("output.safetensors"),
        hash(&desc["sha256"])?,
        224 * MIB,
    )?;
    let selected = names(desc, 2)?;
    let norm = RmsNorm::new(source.vector(selected[0], 8192)?, 1e-5)?;
    let weights = source
        .matrices(&[selected[1]], 512 * MIB)?
        .pop()
        .ok_or("missing head matrix")?;
    if weights.rows() != 50304 || weights.cols() != 2048 {
        return Err("head shape mismatch".into());
    }
    let head = OutputHead::new(norm, weights)?;
    drop(source);
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let expected = layers
        .iter()
        .map(|l| {
            let routes = l["routes"].as_array().ok_or("missing route rows")?;
            if routes.len() != 1 {
                return Err("expected one routing row".into());
            }
            let mut r = routes[0]
                .as_array()
                .ok_or("invalid routes")?
                .iter()
                .map(|r| r["expert"].as_u64().ok_or("invalid expert"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            r.sort_unstable();
            if r.len() != 8 || r.windows(2).any(|p| p[0] >= p[1]) || r.iter().any(|id| *id >= 64) {
                return Err("invalid top8 inventory".into());
            }
            Ok(r)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut provider = Provider::new(root, layers)?;
    let mut reports = Vec::new();
    let mut current = input.clone();
    let mut layer_checks = Vec::new();
    let start = Instant::now();
    for (i, layer) in loaded.iter().enumerate() {
        current = layer.forward(&current, 16 * MIB, |id, x| {
            provider.execute_with(i, id, x, &mut |_, _, _| Ok(None))
        })?;
        layer_checks.push(
            compare(current.data(), &layers[i]["output"])
                .map_err(|e| format!("layer {i} numerical check failed: {e}"))?,
        );
    }
    let start_head = Instant::now();
    let logits = head.forward(&current, 4 * MIB)?;
    let head_ms = start_head.elapsed().as_secs_f64() * 1000.;
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    provider.verify(&expected)?;
    if diagnostic {
        File::options()
            .write(true)
            .create_new(true)
            .open(&args[2])?
            .write_all(&serde_json::to_vec(&json!({
            "hidden":current.data(),"logits":logits.data(),"layer_checks":layer_checks}))?)?;
    }
    reports.push(
        json!({"mode":"per-layer-reference","wall_ms":wall_ms,"head_ms":head_ms,
        "provider_prepare_ms":provider.prepare_ms,"expert_execution_ms":provider.compute_ms,
        "layers":layer_checks,"comparison":compare_logits(logits.data(),&oracle["logits"])?}),
    );
    let stack = DecoderStack::new(loaded)?;
    for mode in ["full-stack", "cached-prefill", "head-error-explicit-retry"] {
        provider.reset_stats();
        let mut session = stack.session(1, MIB)?;
        let mut rejected_wall_ms = None;
        if mode == "head-error-explicit-retry" {
            let start = Instant::now();
            let failed = session.append_with(
                &input,
                16 * MIB,
                |l, id, x| provider.execute_with(l, id, x, &mut |_, _, _| Ok(None)),
                |x| Ok(head.forward(&x, head.workspace_bytes(1)? - 1)?),
            );
            rejected_wall_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            let error = failed.err().ok_or("head failure was not propagated")?;
            let required = head.workspace_bytes(1)?;
            let expected_error = matches!(error.downcast_ref::<EngineError>(),
                Some(EngineError::MemoryBudget{required:r,budget:b}) if *r==required && *b==required-1);
            if !expected_error || session.layer_positions().any(|p| p != 0) {
                return Err("full-model head error committed K/V".into());
            }
            provider.verify(&expected)?;
            provider.reset_stats();
        }
        let mut head_ms = 0.;
        let mut finish = |x: Tensor| {
            let start = Instant::now();
            let logits = head.forward(&x, 4 * MIB)?;
            head_ms += start.elapsed().as_secs_f64() * 1000.;
            Ok(logits)
        };
        let start = Instant::now();
        let logits = if mode == "full-stack" {
            finish(stack.forward(&input, 16 * MIB, |l, id, x| {
                provider.execute_with(l, id, x, &mut |_, _, _| Ok(None))
            })?)?
        } else {
            session.append_with(
                &input,
                16 * MIB,
                |l, id, x| provider.execute_with(l, id, x, &mut |_, _, _| Ok(None)),
                &mut finish,
            )?
        };
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        provider.verify(&expected)?;
        if mode != "full-stack" && session.layer_positions().any(|p| p != 1) {
            return Err("full-model K/V positions mismatch".into());
        }
        let next = (1..50304).fold(0, |best, i| {
            if logits.data()[i] > logits.data()[best] {
                i
            } else {
                best
            }
        });
        let decoded = tokenizer.decode(&[u32::try_from(next)?], false)?;
        if oracle["next_token_id"].as_u64() != Some(next as u64)
            || Some(decoded.as_str()) != oracle["next_token_text"].as_str()
        {
            return Err("first greedy next-token mismatch".into());
        }
        reports.push(json!({"mode":mode,"wall_ms":wall_ms,"head_ms":head_ms,"rejected_wall_ms":rejected_wall_ms,
            "provider_prepare_ms":provider.prepare_ms,"expert_execution_ms":provider.compute_ms,
            "comparison":compare_logits(logits.data(),&oracle["logits"])?,"next_token_id":next,"decoded_bytes":decoded.len(),
            "layer_positions":session.layer_positions().collect::<Vec<_>>(),"cache_payload_bytes":session.cache_payload_bytes()}));
    }
    let m = provider.cache.metrics();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"full-prefill-check-v1",
        "scope":"all sixteen pretrained layers, one-token prompt, first greedy prediction; no feedback/generation loop",
        "initialization_ms":initialization_ms,"dense_weight_payload_bytes":dense_bytes,"dense_budget_bytes":2*1024*MIB,
        "expert_cache_budget_bytes":840*MIB,"head_workspace_bytes":head.workspace_bytes(1)?,"stack_workspace_bytes":stack.workspace_bytes(1)?,
        "cache":{"hits":m.hits,"misses":m.misses,"load_failures":m.load_failures,"evictions":m.evictions,"resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes},
        "runs":reports,"rss_measured":false}))?
    );
    Ok(())
}
