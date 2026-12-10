//! Shared bounded bundle loading for pinned development comparisons.
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm,
    gated::{GatedExpert, RoutingNormalization},
};
use mesh_model::{Checkpoint, DecoderLayer, Result};
use serde_json::{Value, json};
use std::path::Path;
pub(super) const MIB: usize = 1024 * 1024;
pub(super) fn hash(value: &Value) -> Result<[u8; 32]> {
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
pub(super) fn names(desc: &Value, n: usize) -> Result<Vec<&str>> {
    let v = desc["names"].as_array().ok_or("missing names")?;
    if v.len() != n {
        return Err("tensor selection mismatch".into());
    }
    v.iter()
        .map(|n| n.as_str().ok_or_else(|| "invalid name".into()))
        .collect()
}
pub(super) fn open(root: &Path, desc: &Value, file: &str) -> Result<Checkpoint> {
    if desc["file"].as_str() != Some(file) {
        return Err("noncanonical bundle name".into());
    }
    // A bundle of one layer: 32 MiB for OLMoE's four attention matrices, 36 MiB for Qwen3's (the query and the output matrix are 4096 x 2048).
    Checkpoint::open(&root.join(file), hash(&desc["sha256"])?, 64 * MIB)
}
pub(super) fn ids(value: &Value) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or("missing IDs")?
        .iter()
        .map(|i| Ok(u32::try_from(i.as_u64().ok_or("invalid ID")?)?))
        .collect()
}
pub(super) fn compare(actual: &[f32], expected: &Value) -> Result<Value> {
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
pub(super) fn load_expert(
    root: &Path,
    oracle: &Value,
    layer: usize,
    id: usize,
) -> Result<GatedExpert> {
    if id >= 64 {
        return Err("expert identifier out of range".into());
    }
    let d = &oracle["experts"][id.to_string()];
    let mut w = open(root, d, &format!("layer-{layer}-expert-{id}.safetensors"))?
        .matrices(&names(d, 3)?, 24 * MIB)?;
    let down = w.pop().ok_or("missing down")?;
    let up = w.pop().ok_or("missing up")?;
    let gate = w.pop().ok_or("missing gate")?;
    Ok(GatedExpert::new(gate, up, down)?)
}
pub(super) fn load_layer(root: &Path, oracle: &Value, index: usize) -> Result<DecoderLayer> {
    let norm_file = open(
        root,
        &oracle["norms"],
        &format!("layer-{index}-norms.safetensors"),
    )?;
    let mut norms = names(&oracle["norms"], 4)?
        .iter()
        .map(|n| Ok(RmsNorm::new(norm_file.vector(n, 8192)?, 1e-5)?))
        .collect::<Result<Vec<_>>>()?;
    drop(norm_file);
    let key_norm = norms.pop().ok_or("missing k norm")?;
    let query_norm = norms.pop().ok_or("missing q norm")?;
    let post_norm = norms.pop().ok_or("missing post norm")?;
    let input_norm = norms.pop().ok_or("missing input norm")?;
    let projections = open(
        root,
        &oracle["attention"],
        &format!("layer-{index}-attention.safetensors"),
    )?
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
    let router = open(
        root,
        &oracle["router"],
        &format!("layer-{index}-router.safetensors"),
    )?
    .matrices(&names(&oracle["router"], 1)?, MIB)?
    .pop()
    .ok_or("missing router")?;
    if router.rows() != 64 || router.cols() != 2048 {
        return Err("router shape mismatch".into());
    }
    DecoderLayer::new(
        attention,
        input_norm,
        post_norm,
        router,
        8,
        RoutingNormalization::FullSoftmax,
    )
}
