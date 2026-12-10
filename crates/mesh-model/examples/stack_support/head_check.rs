//! Full vocabulary component validation after a deliberately truncated stack.
use super::*;
use mesh_engine::OutputHead;
use mesh_model::{ExpertCacheKey, GatedExpertCache};
use sha2::{Digest, Sha256};

pub(super) fn run(
    root: &Path,
    head_root: &Path,
    oracle: &Value,
    stack: &DecoderStack,
    input: &Tensor,
    expected: &[Vec<u64>],
) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(head_root.join("head.json"))?
        .take((8 * MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * MIB {
        return Err("head oracle limit".into());
    }
    let reference: Value = serde_json::from_slice(&bytes)?;
    drop(bytes);
    let mut upstream = Vec::new();
    File::open(root.join("stack.json"))?
        .take((8 * MIB + 1) as u64)
        .read_to_end(&mut upstream)?;
    if upstream.len() > 8 * MIB
        || Sha256::digest(&upstream).as_slice() != hash(&reference["upstream_oracle_sha256"])?
    {
        return Err("upstream oracle binding mismatch".into());
    }
    if reference["schema"] != "truncated-head-v1"
        || reference["model"] != oracle["model"]
        || reference["revision"] != oracle["revision"]
        || reference["rows"] != 3
        || reference["vocabulary"] != 50304
        || reference["hidden"] != 2048
    {
        return Err("unsupported truncated-head reference".into());
    }
    let start = Instant::now();
    let desc = &reference["source"];
    if desc["file"] != "output.safetensors" {
        return Err("noncanonical output bundle".into());
    }
    let source = Checkpoint::open(
        &head_root.join("output.safetensors"),
        hash(&desc["sha256"])?,
        224 * MIB,
    )?;
    let selection = names(desc, 2)?;
    let norm = RmsNorm::new(source.vector(selection[0], 8192)?, 1e-5)?;
    let weights = source
        .matrices(&[selection[1]], 512 * MIB)?
        .pop()
        .ok_or("missing head")?;
    if weights.rows() != 50304 || weights.cols() != 2048 {
        return Err("head geometry mismatch".into());
    }
    let source_bytes = source.source_bytes();
    drop(source);
    let head = OutputHead::new(norm, weights)?;
    let head_initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let layers = oracle["layers"].as_array().ok_or("missing layers")?;
    let mut cache = GatedExpertCache::new(840 * MIB, 35)?;
    let mut reports = Vec::new();
    for mode in ["full", "tokenwise", "mixed", "head-error-explicit-retry"] {
        let mut calls = [Vec::new(), Vec::new()];
        let mut head_ms = 0.;
        let mut finish = |x: Tensor| {
            let start = Instant::now();
            let result = head.forward(&x, 4 * MIB)?;
            head_ms += start.elapsed().as_secs_f64() * 1000.;
            Ok(result)
        };
        let mut session = stack.session(3, MIB)?;
        let mut rejected_wall_ms = None;
        if mode == "head-error-explicit-retry" {
            let mut execute = |layer: usize, id: usize, x: &[f32]| {
                calls[layer].push(id as u64);
                let desc = &layers[layer]["experts"][id.to_string()];
                let key = ExpertCacheKey::new(id, hash(&desc["sha256"])?, &names(desc, 3)?)?;
                Ok(cache
                    .get_or_load(key, 24 * MIB, || {
                        load_expert(root, &layers[layer], layer, id)
                    })?
                    .execute(x, MIB)?)
            };
            let start = Instant::now();
            let failed = session.append_with(input, 8 * MIB, &mut execute, |x| {
                Ok(head.forward(&x, head.workspace_bytes(3)? - 1)?)
            });
            rejected_wall_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            if failed.is_ok()
                || session.layer_positions().any(|p| p != 0)
                || calls.as_slice() != expected
            {
                return Err("head failure corrupted cache or dispatch".into());
            }
            calls.iter_mut().for_each(Vec::clear);
        }
        let mut execute = |layer: usize, id: usize, x: &[f32]| {
            calls[layer].push(id as u64);
            let desc = &layers[layer]["experts"][id.to_string()];
            let key = ExpertCacheKey::new(id, hash(&desc["sha256"])?, &names(desc, 3)?)?;
            Ok(cache
                .get_or_load(key, 24 * MIB, || {
                    load_expert(root, &layers[layer], layer, id)
                })?
                .execute(x, MIB)?)
        };
        let start = Instant::now();
        let actual = if mode == "full" {
            finish(stack.forward(input, 8 * MIB, &mut execute)?)?
        } else {
            let mut values = Vec::new();
            let mut first = 0;
            while first < 3 {
                let rows = if mode == "head-error-explicit-retry" {
                    3
                } else if mode == "mixed" && first == 0 {
                    2
                } else {
                    1
                };
                let chunk = Tensor::new(
                    rows,
                    2048,
                    input.data()[first * 2048..(first + rows) * 2048].to_vec(),
                )?;
                values.extend_from_slice(
                    session
                        .append_with(&chunk, 8 * MIB, &mut execute, &mut finish)?
                        .data(),
                );
                first += rows;
            }
            if session.layer_positions().any(|p| p != 3) {
                return Err("head positions diverged".into());
            }
            Tensor::new(3, 50304, values)?
        };
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        if calls.as_slice() != expected {
            return Err("head dispatch mismatch".into());
        }
        reports.push(json!({"mode":mode,"wall_ms":wall_ms,"head_ms":head_ms,
            "rejected_wall_ms":rejected_wall_ms,"comparison":compare(actual.data(),&reference["logits"])?,
            "calls_per_layer":[calls[0].len(),calls[1].len()],"final_positions":session.layer_positions().collect::<Vec<_>>()}));
    }
    let m = cache.metrics();
    Ok(
        json!({"scope":"full 50304-logit projection after only two of sixteen pretrained layers; not full-model output",
        "head_initialization_ms":head_initialization_ms,"head_source_bytes":source_bytes,
        "head_decoded_weight_bytes":50304*2048*4_usize,"head_workspace_three_rows":head.workspace_bytes(3)?,
        "cache":{"hits":m.hits,"misses":m.misses,"evictions":m.evictions,"resident_bytes":m.resident_bytes},
        "modes":reports,"rss_measured":false}),
    )
}
