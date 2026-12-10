//! Two distinct pretrained layers, supplied-token check, not a full language model.
use mesh_engine::{RmsNorm, Tensor, gather_embeddings};
use mesh_model::{Checkpoint, DecoderStack, Result};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};
#[path = "stack_support/bundles.rs"]
mod bundles;
use bundles::{MIB, compare, hash, ids, load_expert, load_layer, names, open};
#[path = "stack_support/cache_bench.rs"]
mod cache_bench;
#[path = "stack_support/head_check.rs"]
mod head_check;
fn provider(
    root: &Path,
    oracle: &Value,
    layer: usize,
    id: usize,
    x: &[f32],
) -> Result<(Vec<f32>, f64, f64)> {
    let start = Instant::now();
    let expert = load_expert(root, oracle, layer, id)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let output = expert.execute(x, MIB)?;
    Ok((output, load_ms, start.elapsed().as_secs_f64() * 1000.))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let cache_check = args.len() == 2 && args[1] == "--cache-bench";
    let head_check = args.len() == 3 && args[1] == "--head-check";
    if args.len() != 1 && !cache_check && !head_check {
        return Err("usage: compare-decoder-stack ORACLE_DIRECTORY [--cache-bench | --head-check HEAD_DIRECTORY]".into());
    }
    let root = Path::new(&args[0]);
    let mut bytes = Vec::new();
    File::open(root.join("stack.json"))?
        .take((8 * MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * MIB {
        return Err("oracle byte limit".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    drop(bytes);
    if oracle["schema"] != "decoder-stack-v1"
        || oracle["model"] != "allenai/OLMoE-1B-7B-0924"
        || oracle["revision"] != "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
        || oracle["top_k"] != 8
        || oracle["normalization"] != "full-softmax"
    {
        return Err("unsupported pinned oracle".into());
    }
    let layers = oracle["layers"].as_array().ok_or("missing layers")?;
    let tokens = ids(&oracle["tokens"])?;
    if layers.len() != 2 || tokens.len() != 3 {
        return Err("expected two layers/three tokens".into());
    }
    let embedding_ids = ids(&oracle["embedding_ids"])?;
    if embedding_ids.len() > 64 {
        return Err("embedding row limit".into());
    }
    let start = Instant::now();
    let table = open(root, &oracle["embeddings"], "embeddings.safetensors")?
        .matrices(&names(&oracle["embeddings"], 1)?, MIB)?
        .pop()
        .ok_or("missing embeddings")?;
    let stack = DecoderStack::new(
        layers
            .iter()
            .enumerate()
            .map(|(i, l)| load_layer(root, l, i))
            .collect::<Result<_>>()?,
    )?;
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let input = gather_embeddings(&table, &embedding_ids, &tokens, MIB)?;
    let expected: Vec<Vec<u64>> = layers
        .iter()
        .map(|l| {
            let rows = l["routes"].as_array().ok_or("missing routes")?;
            if rows.len() != tokens.len() {
                return Err("route row count".into());
            }
            let mut result = Vec::new();
            for row in rows {
                let mut ids = row
                    .as_array()
                    .ok_or("invalid route")?
                    .iter()
                    .map(|r| r["expert"].as_u64().ok_or("invalid expert"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if ids.len() != 8 {
                    return Err("expected top8".into());
                }
                ids.sort_unstable();
                result.extend(ids);
            }
            Ok(result)
        })
        .collect::<Result<_>>()?;
    if cache_check {
        let report = cache_bench::run(root, &oracle, &stack, &input, &expected)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
            "schema":"decoder-cache-check-v1", "initialization_ms":initialization_ms,
            "experiment":report}))?
        );
        return Ok(());
    }
    if head_check {
        let report = head_check::run(
            root,
            Path::new(&args[2]),
            &oracle,
            &stack,
            &input,
            &expected,
        )?;
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"schema":"truncated-head-check-v1",
            "stack_initialization_ms":initialization_ms,"experiment":report}))?
        );
        return Ok(());
    }
    let mut modes = Vec::new();
    for mode in ["full", "tokenwise", "mixed"] {
        let mut calls = [Vec::new(), Vec::new()];
        let mut load_ms = 0.;
        let mut compute_ms = 0.;
        let mut execute = |layer: usize, id: usize, x: &[f32]| {
            calls[layer].push(id as u64);
            let (y, l, c) = provider(root, &layers[layer], layer, id, x)?;
            load_ms += l;
            compute_ms += c;
            Ok(y)
        };
        let start = Instant::now();
        let mut session = if mode == "full" {
            None
        } else {
            Some(stack.session(3, MIB)?)
        };
        let cache_initialization_ms = if session.is_some() {
            start.elapsed().as_secs_f64() * 1000.
        } else {
            0.
        };
        let start = Instant::now();
        let (actual, workspace) = if mode == "full" {
            (
                stack.forward(&input, 8 * MIB, &mut execute)?,
                stack.workspace_bytes(3)?,
            )
        } else {
            let session = session.as_mut().ok_or("missing session")?;
            let mut output = Vec::new();
            let mut first = 0;
            let mut peak = 0;
            while first < 3 {
                let count = if mode == "mixed" && first == 0 { 2 } else { 1 };
                let chunk = Tensor::new(
                    count,
                    2048,
                    input.data()[first * 2048..(first + count) * 2048].to_vec(),
                )?;
                peak = peak.max(session.workspace_bytes(count)?);
                output.extend_from_slice(session.append(&chunk, 8 * MIB, &mut execute)?.data());
                first += count;
            }
            if session.layer_positions().any(|p| p != 3) {
                return Err("cache positions diverged".into());
            }
            (Tensor::new(3, 2048, output)?, peak)
        };
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        if calls.as_slice() != expected.as_slice() {
            return Err("layer-aware dispatch mismatch".into());
        }
        modes.push(json!({"mode":mode,"wall_ms":wall_ms,"calls_per_layer":[calls[0].len(),calls[1].len()],
            "comparison":compare(actual.data(),&oracle["output"])?,"workspace_bound_bytes":workspace,
            "provider_load_ms":load_ms,"provider_execution_ms":compute_ms,"cache_initialization_ms":cache_initialization_ms,
            "cache_payload_bytes":session.as_ref().map_or(0,|s|s.cache_payload_bytes()),
            "layer_positions":session.as_ref().map(|s|s.layer_positions().collect::<Vec<_>>())}));
    }
    // Fault injection uses real layer-0 work, then rejects the first layer-1 expert.
    let mut session = stack.session(3, MIB)?;
    let mut failure_calls = [0; 2];
    let start = Instant::now();
    let failed = session.append(&input, 8 * MIB, |layer, id, x| {
        failure_calls[layer] += 1;
        if layer == 1 {
            return Err("injected last-layer provider failure".into());
        }
        Ok(provider(root, &layers[layer], layer, id, x)?.0)
    });
    let failure_wall_ms = start.elapsed().as_secs_f64() * 1000.;
    if failed.is_ok() || failure_calls != [24, 1] || session.layer_positions().any(|p| p != 0) {
        return Err("failed stack changed persistent state".into());
    }
    let start = Instant::now();
    let retried = session.append(&input, 8 * MIB, |layer, id, x| {
        Ok(provider(root, &layers[layer], layer, id, x)?.0)
    })?;
    let retry_wall_ms = start.elapsed().as_secs_f64() * 1000.;
    let retry_comparison = compare(retried.data(), &oracle["output"])?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"decoder-stack-check-v1",
        "scope":"first two distinct pretrained decoder layers, three supplied tokens; no generation",
        "initialization_ms":initialization_ms,"source_dtype":"BF16","execution_dtype":"F32","modes":modes,
        "fault":{"calls_per_layer":failure_calls,"positions_after_error":[0,0],"wall_ms":failure_wall_ms,
            "explicit_retry_wall_ms":retry_wall_ms,"retry_comparison":retry_comparison,
            "positions_after_retry":session.layer_positions().collect::<Vec<_>>()}}))?
    );
    Ok(())
}
