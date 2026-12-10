//! Complete first-layer supplied-token check, not a full language model.
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm, Tensor,
    gated::{GatedExpert, RoutingNormalization},
    gather_embeddings,
};
use mesh_model::{Checkpoint, DecoderLayer, Result};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};
const MIB: usize = 1024 * 1024;
fn hash(value: &Value) -> Result<[u8; 32]> {
    let s = value.as_str().ok_or("missing digest")?;
    if s.len() != 64 || !s.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut result = [0; 32];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    Ok(result)
}
fn names(desc: &Value, n: usize) -> Result<Vec<&str>> {
    let v = desc["names"].as_array().ok_or("missing names")?;
    if v.len() != n {
        return Err("tensor selection mismatch".into());
    }
    v.iter()
        .map(|n| n.as_str().ok_or_else(|| "invalid name".into()))
        .collect()
}
fn open(root: &Path, desc: &Value, file: &str) -> Result<Checkpoint> {
    if desc["file"].as_str() != Some(file) {
        return Err("noncanonical bundle name".into());
    }
    Checkpoint::open(&root.join(file), hash(&desc["sha256"])?, 33 * MIB)
}
fn ids(value: &Value) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or("missing IDs")?
        .iter()
        .map(|i| Ok(u32::try_from(i.as_u64().ok_or("invalid ID")?)?))
        .collect()
}
fn compare(actual: &[f32], expected: &Value) -> Result<Value> {
    let v = expected.as_array().ok_or("missing reference")?;
    if actual.len() != v.len() {
        return Err("reference shape mismatch".into());
    }
    let mut max = 0_f64;
    for (a, b) in actual.iter().zip(v) {
        let b = b.as_f64().ok_or("invalid expected number")?;
        let err = (f64::from(*a) - b).abs();
        max = max.max(err);
        if !a.is_finite() || !b.is_finite() || err > 2e-5 + 2e-4 * b.abs() {
            return Err(format!("complete-layer mismatch: {err}").into());
        }
    }
    Ok(json!({"values":actual.len(),"max_abs_error":max}))
}
fn provider(root: &Path, oracle: &Value, id: usize, x: &[f32]) -> Result<(Vec<f32>, f64, f64)> {
    let start = Instant::now();
    if id >= 64 {
        return Err("expert identifier out of range".into());
    }
    let d = &oracle["experts"][id.to_string()];
    let mut w =
        open(root, d, &format!("expert-{id}.safetensors"))?.matrices(&names(d, 3)?, 24 * MIB)?;
    let down = w.pop().ok_or("missing down")?;
    let up = w.pop().ok_or("missing up")?;
    let gate = w.pop().ok_or("missing gate")?;
    let expert = GatedExpert::new(gate, up, down)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let output = expert.execute(x, MIB)?;
    Ok((output, load_ms, start.elapsed().as_secs_f64() * 1000.))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: compare-decoder-layer ORACLE_DIRECTORY".into());
    }
    let root = Path::new(&args[0]);
    let mut bytes = Vec::new();
    File::open(root.join("layer.json"))?
        .take((8 * MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * MIB {
        return Err("oracle byte limit".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    drop(bytes);
    if oracle["schema"] != "complete-layer-v1"
        || oracle["model"] != "allenai/OLMoE-1B-7B-0924"
        || oracle["revision"] != "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
        || oracle["top_k"] != 8
        || oracle["normalization"] != "full-softmax"
    {
        return Err("unsupported model oracle".into());
    }
    let init = Instant::now();
    let embedding_ids = ids(&oracle["embedding_ids"])?;
    if embedding_ids.len() > 64 {
        return Err("embedding row limit".into());
    }
    let table = open(root, &oracle["embeddings"], "embeddings.safetensors")?
        .matrices(&names(&oracle["embeddings"], 1)?, MIB)?
        .pop()
        .ok_or("missing table")?;
    let norm_file = open(root, &oracle["norms"], "norms.safetensors")?;
    let mut norms = names(&oracle["norms"], 4)?
        .iter()
        .map(|n| Ok(RmsNorm::new(norm_file.vector(n, 8192)?, 1e-5)?))
        .collect::<Result<Vec<_>>>()?;
    drop(norm_file);
    let key_norm = norms.pop().ok_or("missing k norm")?;
    let query_norm = norms.pop().ok_or("missing q norm")?;
    let post_norm = norms.pop().ok_or("missing post norm")?;
    let input_norm = norms.pop().ok_or("missing input norm")?;
    let projections = open(root, &oracle["attention"], "attention.safetensors")?
        .matrices(&names(&oracle["attention"], 4)?, 64 * MIB)?;
    let attention = CausalAttention::new(
        AttentionConfig {
            query_heads: 16,
            kv_heads: 16,
            rope_theta: 10000.,
            max_positions: 4096,
        },
        projections.try_into().map_err(|_| "projection count")?,
        Some(query_norm),
        Some(key_norm),
    )?;
    let router = open(root, &oracle["router"], "router.safetensors")?
        .matrices(&names(&oracle["router"], 1)?, MIB)?
        .pop()
        .ok_or("missing router")?;
    if router.rows() != 64 || router.cols() != 2048 {
        return Err("router shape mismatch".into());
    }
    let layer = DecoderLayer::new(
        attention,
        input_norm,
        post_norm,
        router,
        8,
        RoutingNormalization::FullSoftmax,
    )?;
    let initialization_ms = init.elapsed().as_secs_f64() * 1000.;
    let samples = oracle["samples"].as_array().ok_or("missing samples")?;
    if samples.len() != 2 {
        return Err("expected two samples".into());
    }
    let mut reports = Vec::new();
    for sample in samples {
        let tokens = ids(&sample["tokens"])?;
        if tokens.is_empty() || tokens.len() > 32 {
            return Err("token count limit".into());
        }
        let input = gather_embeddings(&table, &embedding_ids, &tokens, MIB)?;
        let routes = sample["routes"]
            .as_array()
            .ok_or("missing per-token routes")?;
        if routes.len() != tokens.len() {
            return Err("route/token count mismatch".into());
        }
        let mut expected_calls = Vec::new();
        for route in routes {
            let mut row: Vec<_> = route
                .as_array()
                .ok_or("invalid route")?
                .iter()
                .map(|r| r["expert"].as_u64().ok_or("invalid expert"))
                .collect::<std::result::Result<_, _>>()?;
            if row.len() != 8 {
                return Err("expected top8 per token".into());
            }
            row.sort_unstable();
            expected_calls.extend(row);
        }
        let mut modes = Vec::new();
        for mode in ["full", "tokenwise", "mixed"] {
            let mut calls = Vec::new();
            let mut provider_load_ms = 0.;
            let mut provider_execution_ms = 0.;
            let mut execute = |id: usize, x: &[f32]| {
                calls.push(id as u64);
                let (output, load, compute) = provider(root, &oracle, id, x)?;
                provider_load_ms += load;
                provider_execution_ms += compute;
                Ok(output)
            };
            let start = Instant::now();
            let mut session = if mode == "full" {
                None
            } else {
                Some(layer.session(tokens.len(), MIB)?)
            };
            let cache_init_ms = if mode == "full" {
                0.
            } else {
                start.elapsed().as_secs_f64() * 1000.
            };
            let start = Instant::now();
            let (actual, work_budget) = if mode == "full" {
                (
                    layer.forward(&input, 4 * MIB, &mut execute)?,
                    layer.workspace_bytes(tokens.len())?,
                )
            } else {
                let session = session.as_mut().ok_or("missing incremental session")?;
                let mut output = Vec::new();
                output.try_reserve_exact(input.data().len())?;
                let mut first = 0;
                let mut peak = 0;
                while first < tokens.len() {
                    let count = if mode == "mixed" && first == 0 {
                        tokens.len().min(2)
                    } else {
                        1
                    };
                    let chunk = Tensor::new(
                        count,
                        2048,
                        input.data()[first * 2048..(first + count) * 2048].to_vec(),
                    )?;
                    peak = peak.max(session.workspace_bytes(count)?);
                    output.extend_from_slice(session.append(&chunk, 4 * MIB, &mut execute)?.data());
                    first += count;
                }
                if session.len() != tokens.len() {
                    return Err("incomplete cached layer".into());
                }
                (Tensor::new(tokens.len(), 2048, output)?, peak)
            };
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            if calls != expected_calls {
                return Err("per-token expert dispatch mismatch".into());
            }
            modes.push(json!({"mode":mode,"wall_ms":wall_ms,"calls":calls.len(),
                "comparison":compare(actual.data(),&sample["output"])?,"workspace_bound_bytes":work_budget,
                "provider_load_ms":provider_load_ms,"provider_execution_ms":provider_execution_ms,
                "cache_initialization_ms":cache_init_ms,"cache_payload_bytes":session.as_ref().map_or(0,|s|s.cache_payload_bytes())}));
        }
        reports.push(json!({"name":sample["name"],"tokens":tokens.len(),"modes":modes}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"complete-layer-check-v1",
        "initialization_ms":initialization_ms,"source_dtype":"BF16","execution_dtype":"F32",
        "scope":"first complete decoder layer, all supplied tokens; no generation","samples":reports}))?
    );
    Ok(())
}
