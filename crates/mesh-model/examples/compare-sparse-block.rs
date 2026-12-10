//! Development-only local streaming comparison, no network or model code import.
use mesh_engine::{
    Tensor,
    gated::{GatedExpert, RoutingNormalization},
};
use mesh_model::{
    Checkpoint, ExpertCacheKey, GatedExpertCache, Result, execute_sparse, sparse_workspace_bytes,
};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};

fn hash(value: &Value) -> Result<[u8; 32]> {
    let text = value.as_str().ok_or("missing digest")?;
    if text.len() != 64 || !text.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut result = [0_u8; 32];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(result)
}
fn names(value: &Value, count: usize) -> Result<Vec<&str>> {
    let names = value.as_array().ok_or("missing names")?;
    if names.len() != count {
        return Err("invalid matrix count".into());
    }
    names
        .iter()
        .map(|n| n.as_str().ok_or_else(|| "invalid name".into()))
        .collect()
}
fn vector(value: &Value) -> Result<Vec<f32>> {
    value
        .as_array()
        .ok_or("missing vector")?
        .iter()
        .map(|v| {
            let value = v.as_f64().ok_or("expected number")? as f32;
            if !value.is_finite() {
                return Err("nonfinite reference".into());
            }
            Ok(value)
        })
        .collect()
}
fn load(
    root: &Path,
    descriptor: &Value,
    filename: &str,
    count: usize,
    decoded_limit: usize,
) -> Result<(Vec<Tensor>, usize)> {
    // Filename is constructed locally from an integer ID, not a manifest path.
    if descriptor["file"].as_str() != Some(filename) {
        return Err("noncanonical bundle filename".into());
    }
    let checkpoint = Checkpoint::open(
        &root.join(filename),
        hash(&descriptor["sha256"])?,
        32 * 1024 * 1024,
    )?;
    let tensors = checkpoint.matrices(&names(&descriptor["names"], count)?, decoded_limit)?;
    Ok((tensors, checkpoint.source_bytes()))
}
fn cache_stats(cache: &Option<GatedExpertCache>) -> Value {
    match cache {
        None => Value::Null,
        Some(cache) => {
            let m = cache.metrics();
            json!({"hits":m.hits,"misses":m.misses,"load_attempts":m.load_attempts,"load_failures":m.load_failures,
            "admission_rejections":m.admission_rejections,"evictions":m.evictions,
            "resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes})
        }
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args.len() % 2 == 0 {
        return Err(
            "usage: compare-sparse-block ORACLE_DIRECTORY [--cache-mib N] [--repeats N]".into(),
        );
    }
    let mut cache_mib = 0_usize;
    let mut repeats = 1_usize;
    let mut seen = std::collections::HashSet::new();
    for pair in args[1..].as_chunks::<2>().0 {
        if !seen.insert(pair[0].as_str()) {
            return Err("duplicate option".into());
        }
        match pair[0].as_str() {
            "--cache-mib" => {
                cache_mib = pair[1].parse()?;
                if cache_mib > 512 {
                    return Err("cache maximum is 512MiB".into());
                }
            }
            "--repeats" => {
                repeats = pair[1].parse()?;
                if !(1..=16).contains(&repeats) {
                    return Err("repeats must be 1..16".into());
                }
            }
            _ => return Err("unknown option".into()),
        }
    }
    let mut cache = if cache_mib == 0 {
        None
    } else {
        Some(GatedExpertCache::new(cache_mib * 1024 * 1024, 64)?)
    };
    let root = Path::new(&args[0]);
    let mut bytes = Vec::new();
    File::open(root.join("oracle.json"))?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("oracle JSON limit exceeded".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    if oracle["schema"] != "sparse-block-v1" || oracle["normalization"] != "full-softmax" {
        return Err("unsupported oracle schema".into());
    }
    let top_k = usize::try_from(oracle["top_k"].as_u64().ok_or("missing top-k")?)?;
    let start = Instant::now();
    let (mut matrices, router_source_bytes) = load(
        root,
        &oracle["router"],
        "router.safetensors",
        1,
        32 * 1024 * 1024,
    )?;
    let router = matrices.pop().ok_or("missing router")?;
    let router_load_ms = start.elapsed().as_secs_f64() * 1000.;
    let workspace = sparse_workspace_bytes(&router, top_k)?;
    if workspace > 1024 * 1024 {
        return Err("sparse workspace exceeds example limit".into());
    }
    let samples = oracle["samples"].as_array().ok_or("missing samples")?;
    if samples.is_empty() || samples.len() > 16 {
        return Err("invalid sample count".into());
    }
    let mut reports = Vec::new();
    for repeat in 0..repeats {
        for sample in samples {
            let input = vector(&sample["input"])?;
            let reference = vector(&sample["output"])?;
            let mut calls = Vec::new();
            let wall = Instant::now();
            let actual = execute_sparse(
                &router,
                &input,
                top_k,
                RoutingNormalization::FullSoftmax,
                workspace,
                |id, input| {
                    let start = Instant::now();
                    let descriptor = &oracle["experts"][id.to_string()];
                    const EXPERT_BYTES: usize = 3 * 2048 * 1024 * 4;
                    let key = ExpertCacheKey::new(
                        id,
                        hash(&descriptor["sha256"])?,
                        &names(&descriptor["names"], 3)?,
                    )?;
                    let before = cache.as_ref().map(|c| c.metrics());
                    let mut source_bytes = 0;
                    let mut loader = || {
                        let (mut tensors, bytes) = load(
                            root,
                            descriptor,
                            &format!("expert-{id}.safetensors"),
                            3,
                            EXPERT_BYTES,
                        )?;
                        source_bytes = bytes;
                        let down = tensors.pop().ok_or("missing down")?;
                        let up = tensors.pop().ok_or("missing up")?;
                        let gate = tensors.pop().ok_or("missing gate")?;
                        Ok(GatedExpert::new(gate, up, down)?)
                    };
                    let uncached;
                    let expert = if let Some(cache) = cache.as_mut() {
                        cache.get_or_load(key, EXPERT_BYTES, loader)?
                    } else {
                        uncached = loader()?;
                        &uncached
                    };
                    let decoded_bytes = expert.payload_bytes()?;
                    let load_ms = start.elapsed().as_secs_f64() * 1000.;
                    let start = Instant::now();
                    let result = expert.execute(input, 1024 * 1024)?;
                    let execution_ms = start.elapsed().as_secs_f64() * 1000.;
                    let cache_hit = cache
                        .as_ref()
                        .is_some_and(|c| c.metrics().hits > before.map_or(0, |m| m.hits));
                    calls.push(
                        json!({"expert":id,"load_ms":load_ms,"execution_ms":execution_ms,
                "source_bytes":source_bytes,"decoded_bytes":decoded_bytes,"cache_hit":cache_hit}),
                    );
                    Ok(result)
                },
            )?;
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.;
            if actual.output.len() != reference.len() {
                return Err("reference output shape mismatch".into());
            }
            let mut max_error = 0_f64;
            for (&a, &e) in actual.output.iter().zip(&reference) {
                let error = (a as f64 - e as f64).abs();
                max_error = max_error.max(error);
                if error > 1e-5 + 1e-4 * (e as f64).abs() {
                    return Err(format!("sparse block mismatch: {error}").into());
                }
            }
            let expected_routes = sample["routes"]
                .as_array()
                .ok_or("missing expected routes")?;
            if expected_routes.len() != actual.routes.len() {
                return Err("route count mismatch".into());
            }
            let mut route_error = 0_f64;
            for (a, e) in actual.routes.iter().zip(expected_routes) {
                if e["expert"].as_u64() != Some(a.expert as u64) {
                    return Err("route selection mismatch".into());
                }
                let expected = e["weight"].as_f64().ok_or("missing reference weight")?;
                let error = (a.weight as f64 - expected).abs();
                route_error = route_error.max(error);
                if error > 1e-6 + 1e-4 * expected.abs() {
                    return Err("route weight mismatch".into());
                }
            }
            reports.push(
            json!({"repeat":repeat,"sample":sample["name"],"wall_ms":wall_ms,"max_abs_error":max_error,
            "max_route_abs_error":route_error,"output_elements":actual.output.len(),"calls":calls,
            "route_ids":actual.routes.iter().map(|r|r.expert).collect::<Vec<_>>(),"cache":cache_stats(&cache)}),
        );
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"status":"passed","router_load_ms":router_load_ms,
        "router_source_bytes":router_source_bytes,"router_decoded_bytes":router.data().len()*4,
        "sparse_workspace_bound":workspace,"cache_mib":cache_mib,"repeats":repeats,"cache":cache_stats(&cache),"samples":reports}))?
    );
    Ok(())
}
