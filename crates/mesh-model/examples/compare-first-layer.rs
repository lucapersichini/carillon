//! Development-only first-layer reference, not complete Transformer inference.
use mesh_engine::gated::{GatedExpert, RoutingNormalization};
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm, Tensor, add_residual, gather_embeddings,
};
use mesh_model::{Checkpoint, Result, execute_sparse, sparse_workspace_bytes};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};
const MIB: usize = 1024 * 1024;

fn read(root: &Path, name: &str, limit: usize) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(root.join(name))?
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("oracle byte limit".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}
fn hash(value: &Value) -> Result<[u8; 32]> {
    let text = value.as_str().ok_or("missing digest")?;
    if text.len() != 64 || !text.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut result = [0; 32];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(result)
}
fn open(root: &Path, desc: &Value, filename: &str) -> Result<Checkpoint> {
    if desc["file"].as_str() != Some(filename) {
        return Err("noncanonical source filename".into());
    }
    Checkpoint::open(&root.join(filename), hash(&desc["sha256"])?, 33 * MIB)
}
fn names(desc: &Value, count: usize) -> Result<Vec<&str>> {
    let values = desc["names"].as_array().ok_or("missing tensor names")?;
    if values.len() != count {
        return Err("tensor count mismatch".into());
    }
    values
        .iter()
        .map(|n| n.as_str().ok_or_else(|| "invalid name".into()))
        .collect()
}
fn vector(value: &Value) -> Result<Vec<f32>> {
    value
        .as_array()
        .ok_or("missing reference")?
        .iter()
        .map(|v| {
            let x = v.as_f64().ok_or("invalid reference")? as f32;
            if !x.is_finite() {
                return Err("nonfinite reference".into());
            }
            Ok(x)
        })
        .collect()
}
fn compare(actual: &[f32], expected: &Value) -> Result<Value> {
    let expected = vector(expected)?;
    if actual.len() != expected.len() {
        return Err("reference shape mismatch".into());
    }
    let mut max = 0_f64;
    for (&a, &e) in actual.iter().zip(&expected) {
        let error = (f64::from(a) - f64::from(e)).abs();
        max = max.max(error);
        if !a.is_finite() || error > 2e-5 + 2e-4 * f64::from(e).abs() {
            return Err(format!("first-layer numerical mismatch: {error}").into());
        }
    }
    Ok(json!({"values":actual.len(),"max_abs_error":max}))
}
fn ids(value: &Value) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or("missing IDs")?
        .iter()
        .map(|v| Ok(u32::try_from(v.as_u64().ok_or("invalid token")?)?))
        .collect()
}
fn cached_steps(
    layer: &CausalAttention,
    chunks: &[Tensor],
    tokens: usize,
    width: usize,
) -> Result<(Tensor, Value)> {
    let init = Instant::now();
    let mut session = layer.session(tokens, MIB)?;
    let init_ms = init.elapsed().as_secs_f64() * 1000.;
    let payload = session.payload_bytes();
    let mut output = Vec::new();
    output.try_reserve_exact(tokens * width)?;
    let start = Instant::now();
    for chunk in chunks {
        let result = session.append(chunk, MIB)?;
        output.extend_from_slice(result.data());
    }
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    if session.len() != tokens || session.payload_bytes() != payload {
        return Err("cache growth/accounting mismatch".into());
    }
    Ok((
        Tensor::new(tokens, width, output)?,
        json!({"append_ms":elapsed,
        "initialization_ms":init_ms,"cache_payload_bytes":payload,"steps":chunks.len()}),
    ))
}
fn repeated_prefix(
    layer: &CausalAttention,
    prefixes: &[Tensor],
    width: usize,
) -> Result<(Tensor, f64)> {
    let mut output = Vec::new();
    output.try_reserve_exact(prefixes.len() * width)?;
    let start = Instant::now();
    for prefix in prefixes {
        let full = layer.forward(prefix, 0, MIB)?;
        output.extend_from_slice(&full.data()[(prefix.rows() - 1) * width..]);
    }
    let ms = start.elapsed().as_secs_f64() * 1000.;
    Ok((Tensor::new(prefixes.len(), width, output)?, ms))
}
fn check_kv(layer: &CausalAttention, input: &Tensor, expected: &Value) -> Result<(Tensor, Value)> {
    let (n, h) = (input.rows(), input.cols());
    // Input Tensor construction and result reservation are outside timed loops.
    let chunks: Vec<_> = input
        .data()
        .chunks_exact(h)
        .map(|row| Tensor::new(1, h, row.to_vec()))
        .collect::<std::result::Result<_, _>>()?;
    let prefixes: Vec<_> = (1..=n)
        .map(|i| Tensor::new(i, h, input.data()[..i * h].to_vec()))
        .collect::<std::result::Result<_, _>>()?;
    compare(cached_steps(layer, &chunks, n, h)?.0.data(), expected)?;
    compare(repeated_prefix(layer, &prefixes, h)?.0.data(), expected)?;
    let mut trials = Vec::new();
    for trial in 0..3 {
        let (incremental, cached, baseline, ms) = if trial % 2 == 0 {
            let (a, b) = cached_steps(layer, &chunks, n, h)?;
            let (c, d) = repeated_prefix(layer, &prefixes, h)?;
            (a, b, c, d)
        } else {
            let (c, d) = repeated_prefix(layer, &prefixes, h)?;
            let (a, b) = cached_steps(layer, &chunks, n, h)?;
            (a, b, c, d)
        };
        trials.push(
            json!({"trial":trial,"first":if trial%2==0 {"cached"} else {"repeated-prefix"},
            "cached":cached,"repeated_prefix_ms":ms,
            "cached_comparison":compare(incremental.data(),expected)?,
            "baseline_comparison":compare(baseline.data(),expected)?}),
        );
    }
    let first = n.min(2);
    let mut mixed = vec![Tensor::new(first, h, input.data()[..first * h].to_vec())?];
    mixed.extend(chunks.into_iter().skip(first));
    let (result, mixed_report) = cached_steps(layer, &mixed, n, h)?;
    let comparison = compare(result.data(), expected)?;
    Ok((
        result,
        json!({"trials":trials,"mixed":mixed_report,"mixed_comparison":comparison,
        "scope":"same CPU first attention, teacher-forced token inputs; no generation"}),
    ))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args.len() > 2 || (args.len() == 2 && args[1] != "--kv-check") {
        return Err("usage: compare-first-layer ORACLE_DIRECTORY [--kv-check]".into());
    }
    let kv_check = args.len() == 2;
    let root = Path::new(&args[0]);
    let phase = read(root, "attention.json", 8 * MIB)?;
    let sparse = read(root, "oracle.json", MIB)?;
    if phase["schema"] != "first-attention-v1"
        || sparse["schema"] != "sparse-block-v1"
        || phase["revision"] != sparse["revision"]
        || phase["model"] != sparse["model"]
    {
        return Err("oracle identity mismatch".into());
    }
    let load = Instant::now();
    let embedding_ids = ids(&phase["embedding_ids"])?;
    if embedding_ids.len() > 64 {
        return Err("selected embedding limit".into());
    }
    let mut tables = open(root, &phase["embeddings"], "embeddings.safetensors")?
        .matrices(&names(&phase["embeddings"], 1)?, MIB)?;
    let table = tables.pop().ok_or("missing embeddings")?;
    let checkpoint = open(root, &phase["norms"], "norms.safetensors")?;
    let norm_names = names(&phase["norms"], 4)?;
    let mut norms = norm_names
        .iter()
        .map(|n| RmsNorm::new(checkpoint.vector(n, 8192)?, 1e-5).map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;
    let key_norm = norms.pop().ok_or("missing k norm")?;
    let query_norm = norms.pop().ok_or("missing q norm")?;
    let post_norm = norms.pop().ok_or("missing post norm")?;
    let input_norm = norms.pop().ok_or("missing input norm")?;
    drop(checkpoint);
    let matrices = open(root, &phase["attention"], "attention.safetensors")?
        .matrices(&names(&phase["attention"], 4)?, 64 * MIB)?;
    let attention = CausalAttention::new(
        AttentionConfig {
            query_heads: 16,
            kv_heads: 16,
            rope_theta: 10000.,
            max_positions: 4096,
        },
        matrices.try_into().map_err(|_| "missing projection")?,
        Some(query_norm),
        Some(key_norm),
    )?;
    let mut routers = open(root, &sparse["router"], "router.safetensors")?
        .matrices(&names(&sparse["router"], 1)?, MIB)?;
    let router = routers.pop().ok_or("missing router")?;
    let load_ms = load.elapsed().as_secs_f64() * 1000.;
    let samples = phase["samples"].as_array().ok_or("missing samples")?;
    let references = sparse["samples"]
        .as_array()
        .ok_or("missing sparse samples")?;
    if samples.len() != 2 || references.len() != 2 {
        return Err("expected two sequences".into());
    }
    let mut reports = Vec::new();
    for (sample, reference) in samples.iter().zip(references) {
        if sample["name"] != reference["name"] {
            return Err("sample mismatch".into());
        }
        let tokens = ids(&sample["tokens"])?;
        if tokens.is_empty() || tokens.len() > 32 {
            return Err("sequence limit".into());
        }
        let started = Instant::now();
        let embedding = gather_embeddings(&table, &embedding_ids, &tokens, MIB)?;
        let normalized = input_norm.apply(&embedding, MIB)?;
        let output = attention.forward(&normalized, 0, MIB)?;
        let residual = add_residual(&embedding, &output, MIB)?;
        let hidden = post_norm.apply(&residual, MIB)?;
        let prefill_ms = started.elapsed().as_secs_f64() * 1000.;
        let phases = json!({"embedding":compare(embedding.data(), &sample["embedding"])?,
            "normalized":compare(normalized.data(), &sample["normalized"])?,
            "attention":compare(output.data(), &sample["attention"])?,
            "residual":compare(residual.data(), &sample["residual"])?,
            "hidden":compare(hidden.data(), &sample["hidden"])?});
        let (hidden, kv_report) = if kv_check {
            let (incremental, mut report) =
                check_kv(&attention, &normalized, &sample["attention"])?;
            let incremental_hidden =
                post_norm.apply(&add_residual(&embedding, &incremental, MIB)?, MIB)?;
            report["hidden_comparison"] = compare(incremental_hidden.data(), &sample["hidden"])?;
            (incremental_hidden, report)
        } else {
            (hidden, Value::Null)
        };
        let last = &hidden.data()[(tokens.len() - 1) * 2048..];
        compare(last, &reference["input"])?;
        let started = Instant::now();
        let result = execute_sparse(
            &router,
            last,
            8,
            RoutingNormalization::FullSoftmax,
            sparse_workspace_bytes(&router, 8)?,
            |id, x| {
                let descriptor = &sparse["experts"][id.to_string()];
                let mut weights = open(root, descriptor, &format!("expert-{id}.safetensors"))?
                    .matrices(&names(descriptor, 3)?, 24 * MIB)?;
                let down = weights.pop().ok_or("missing down")?;
                let up = weights.pop().ok_or("missing up")?;
                let gate = weights.pop().ok_or("missing gate")?;
                Ok(GatedExpert::new(gate, up, down)?.execute(x, MIB)?)
            },
        )?;
        let sparse_ms = started.elapsed().as_secs_f64() * 1000.;
        let routes = reference["routes"].as_array().ok_or("missing routes")?;
        if routes.len() != result.routes.len() {
            return Err("route count mismatch".into());
        }
        for (a, e) in result.routes.iter().zip(routes) {
            if Some(u64::try_from(a.expert)?) != e["expert"].as_u64()
                || (f64::from(a.weight) - e["weight"].as_f64().ok_or("missing weight")?).abs()
                    > 2e-5
            {
                return Err("natural route mismatch".into());
            }
        }
        reports.push(
            json!({"name":sample["name"],"tokens":tokens.len(),"prefill_ms":prefill_ms,
            "sparse_load_and_execute_ms":sparse_ms,"phases":phases,
            "sparse":compare(&result.output, &reference["output"])?,
            "kv":kv_report,
            "attention_workspace_bytes":attention.workspace_bytes(tokens.len())?}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"first-layer-check-v1",
        "load_ms":load_ms,"attention_payload_bytes":attention.payload_bytes()?,
        "tolerance_abs":2e-5,"tolerance_rel":2e-4,"samples":reports}))?
    );
    Ok(())
}
