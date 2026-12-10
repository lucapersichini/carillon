//! Fixed matched trace, rotated variants, fresh K/V and retained decoded cache.
use super::*;
use mesh_model::{CacheMetrics, ExpertCacheKey, GatedExpertCache};
const EXPERT_BYTES: usize = 24 * MIB;

fn metrics(after: CacheMetrics, before: CacheMetrics) -> Value {
    json!({"hits":after.hits-before.hits,"misses":after.misses-before.misses,
        "load_attempts":after.load_attempts-before.load_attempts,
        "load_failures":after.load_failures-before.load_failures,
        "admission_rejections":after.admission_rejections-before.admission_rejections,
        "evictions":after.evictions-before.evictions,"resident_bytes":after.resident_bytes,
        "peak_resident_bytes":after.peak_resident_bytes})
}
pub(super) fn run(
    root: &Path,
    oracle: &Value,
    stack: &DecoderStack,
    input: &Tensor,
    expected: &[Vec<u64>],
) -> Result<Value> {
    // Keys bind distinct layer-qualified names and verified content digests.
    // All variants share this preparation outside measured inference walls.
    let start = Instant::now();
    let layers = oracle["layers"].as_array().ok_or("missing layers")?;
    let mut keys = vec![vec![None; 64]; 2];
    for (layer, description) in layers.iter().enumerate() {
        for (id, desc) in description["experts"]
            .as_object()
            .ok_or("missing experts")?
        {
            let id: usize = id.parse()?;
            if id >= 64 {
                return Err("expert identifier out of range".into());
            }
            keys[layer][id] = Some(ExpertCacheKey::new(
                id,
                hash(&desc["sha256"])?,
                &names(desc, 3)?,
            )?);
        }
    }
    let key_initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let variants = [("streamed", 0), ("lru-2", 2), ("lru-8", 8), ("lru-35", 35)];
    let mut reports = Vec::new();
    for trial in 0..4 {
        for slot in 0..4 {
            let (variant, entries) = variants[(slot + trial) % 4];
            let start = Instant::now();
            let mut cache = if entries == 0 {
                None
            } else {
                Some(GatedExpertCache::new(entries * EXPERT_BYTES, entries)?)
            };
            let cache_initialization_ms = start.elapsed().as_secs_f64() * 1000.;
            for phase in ["empty", "replay"] {
                let before = cache
                    .as_ref()
                    .map_or(CacheMetrics::default(), |c| c.metrics());
                let mut calls = [Vec::new(), Vec::new()];
                let mut source_loads = 0;
                let mut load_ms = 0.;
                let mut prepare_ms = 0.;
                let mut compute_ms = 0.;
                let mut execute = |layer: usize, id: usize, x: &[f32]| {
                    calls[layer].push(id as u64);
                    let start = Instant::now();
                    let mut load = || {
                        let start = Instant::now();
                        let expert = load_expert(root, &layers[layer], layer, id)?;
                        load_ms += start.elapsed().as_secs_f64() * 1000.;
                        source_loads += 1;
                        Ok(expert)
                    };
                    let owned;
                    let expert = if let Some(c) = cache.as_mut() {
                        c.get_or_load(
                            keys[layer][id].ok_or("missing verified expert key")?,
                            EXPERT_BYTES,
                            load,
                        )?
                    } else {
                        owned = load()?;
                        &owned
                    };
                    prepare_ms += start.elapsed().as_secs_f64() * 1000.;
                    let start = Instant::now();
                    let output = expert.execute(x, MIB)?;
                    compute_ms += start.elapsed().as_secs_f64() * 1000.;
                    Ok(output)
                };
                let start = Instant::now();
                let mut session = stack.session(3, MIB)?;
                let kv_initialization_ms = start.elapsed().as_secs_f64() * 1000.;
                let start = Instant::now();
                let mut output = Vec::new();
                for row in input.data().as_chunks::<2048>().0 {
                    let chunk = Tensor::new(1, 2048, row.to_vec())?;
                    output.extend_from_slice(session.append(&chunk, 8 * MIB, &mut execute)?.data());
                }
                let wall_ms = start.elapsed().as_secs_f64() * 1000.;
                if calls.as_slice() != expected || session.layer_positions().any(|p| p != 3) {
                    return Err("cached replay dispatch/position mismatch".into());
                }
                let after = cache.as_ref().map(|c| c.metrics());
                if let Some(m) = after {
                    if m.resident_bytes > entries * EXPERT_BYTES
                        || m.peak_resident_bytes > entries * EXPERT_BYTES
                        || m.load_attempts - before.load_attempts != source_loads
                        || m.load_failures != 0
                        || m.admission_rejections != 0
                        || m.hits - before.hits + m.misses - before.misses != 48
                    {
                        return Err("cache accounting mismatch".into());
                    }
                    if entries == 35
                        && phase == "replay"
                        && (source_loads != 0 || m.hits - before.hits != 48)
                    {
                        return Err("resident replay unexpectedly reloaded".into());
                    }
                }
                reports.push(json!({"trial":trial,"order_slot":slot,"variant":variant,"phase":phase,
                    "decoded_budget_bytes":entries*EXPERT_BYTES,"source_loads":source_loads,
                    "wall_ms":wall_ms,"provider_prepare_ms":prepare_ms,"source_load_ms":load_ms,
                    "expert_execution_ms":compute_ms,"kv_initialization_ms":kv_initialization_ms,
                    "decoded_cache_initialization_ms":if phase=="empty" {cache_initialization_ms} else {0.},
                    "cache_metrics":after.map(|m|metrics(m,before)),"comparison":compare(&output,&oracle["output"])?,
                    "calls_per_layer":[calls[0].len(),calls[1].len()],"layer_positions":[3,3]}));
            }
        }
    }
    Ok(
        json!({"scope":"local first two OLMoE layers; identical three-token tokenwise replay",
        "trials":4,"order":"cyclic rotation of four variants; empty then replay per variant",
        "key_initialization_ms":key_initialization_ms,"decoded_expert_bytes":EXPERT_BYTES,
        "cold_definition":"empty decoded cache, not flushed OS/storage cache",
        "rss_measured":false,"runs":reports}),
    )
}
