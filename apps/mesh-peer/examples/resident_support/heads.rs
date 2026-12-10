//! The attention an owner serves besides its experts, split by heads (ADR 0100). Owner `shard` of `parts` holds, for every layer, the query heads
//! `shard * heads / parts ..` with the key and value heads they read and the columns of the output projection that read them back (an attention
//! shard of the engine, built from the layer's bundle and norms); the K/V cache of those heads is kept per session by the owner's service.
use super::bundles::{MIB, names, open};
use super::model::read_model;
use mesh_engine::{AttentionConfig, CausalAttention, ProjectionKernel, RmsNorm, bf16::Bf16Tensor};
use mesh_model::Result;
use std::path::Path;

/// The threads an owner computes its heads on: the four CPUs it is given (its experts run on four too, and never at the same time: a layer asks the attention, then the experts).
/// The matrices of a share are small (3.1 MB a layer), so the owner also lowers the size under which the engine keeps a projection on one thread; the first launch read the heads'
/// arithmetic on one thread for lack of that (ADR 0100).
pub const HEADS_THREADS: usize = 4;

/// The shard layer of every layer of the model that `shard` of `parts` serves, from the dense bundles of the checkpoint (verified against the manifest, as the session peer
/// does). A directory that holds no dense bundles serves none. `parts` must divide the query heads, and the key and value heads each shard reads are those its heads share.
pub fn load(root: &Path, shard: usize, parts: usize) -> Result<Vec<CausalAttention>> {
    if parts == 0 || shard >= parts {
        return Err("attention owner shard out of range".into());
    }
    if !root.join("full-checkpoint.json").is_file() {
        return Ok(Vec::new());
    }
    mesh_engine::bf16::set_min_threaded_elements(1 << 17);
    let kernel = ProjectionKernel::faer_threads(HEADS_THREADS)?;
    let (manifest, spec) = read_model(root)?;
    let layers = manifest["layers"].as_array().ok_or("missing layers")?;
    let norm_bytes = 4 * spec.hidden.max(spec.query_width());
    let mut shards = Vec::with_capacity(layers.len());
    for (index, oracle) in layers.iter().enumerate() {
        let norm_file = open(
            root,
            &oracle["norms"],
            &format!("layer-{index}-norms.safetensors"),
        )?;
        let mut norms = names(&oracle["norms"], 4)?
            .iter()
            .map(|n| {
                Ok(RmsNorm::new(
                    norm_file.vector(n, norm_bytes)?,
                    spec.rms_norm_eps,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        drop(norm_file);
        let key_norm = norms.pop().ok_or("missing k norm")?;
        let query_norm = norms.pop().ok_or("missing q norm")?;
        let projections: [Bf16Tensor; 4] = open(
            root,
            &oracle["attention"],
            &format!("layer-{index}-attention.safetensors"),
        )?
        .bf16_matrices(&names(&oracle["attention"], 4)?, 64 * MIB)?
        .try_into()
        .map_err(|_| "projection count")?;
        let mut layer = CausalAttention::shard_bf16(
            AttentionConfig {
                query_heads: spec.heads,
                kv_heads: spec.kv_heads,
                rope_theta: spec.rope_theta,
                max_positions: spec.max_positions.min(4096),
            },
            &projections,
            Some(&query_norm),
            Some(&key_norm),
            shard,
            parts,
        )?;
        layer.set_projection_kernel(kernel);
        shards.push(layer);
    }
    Ok(shards)
}
