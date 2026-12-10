//! Authored files and actual RealCatalog eviction; no checkpoint downloads.
#[allow(dead_code)]
#[path = "stack_support/block_operations.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "stack_support/exact_reuse.rs"]
mod reuse;
use mesh_engine::gated::GatedKernel;
use mesh_model::{AdaptiveConfig, AdaptiveMetrics, RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Instant};
const INPUT: usize = 256;
const HIDDEN: usize = 512;
const EXPERT_BYTES: usize = INPUT * HIDDEN * 12;
const TRACE: [usize; 8] = [0, 1, 0, 1, 0, 1, 0, 1];
fn bundle(root: &Path, file: &str, matrices: &[(&str, usize, usize, &[f32])]) -> Result<String> {
    let bytes: Vec<Vec<u8>> = matrices
        .iter()
        .map(|(_, _, _, v)| v.iter().flat_map(|v| v.to_le_bytes()).collect())
        .collect();
    let views = matrices
        .iter()
        .zip(&bytes)
        .map(|((name, r, c, _), bytes)| {
            Ok((*name, TensorView::new(Dtype::F32, vec![*r, *c], bytes)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let encoded = serialize(views, None)?;
    fs::write(root.join(file), &encoded)?;
    Ok(format!("{:x}", Sha256::digest(&encoded)))
}
fn fixture(root: &Path) -> Result<()> {
    fs::create_dir(root)?;
    let router = vec![0.001; 2 * INPUT];
    let sha = bundle(root, "router.safetensors", &[("router", 2, INPUT, &router)])?;
    let mut experts = serde_json::Map::new();
    for id in 0..2 {
        let mut weights = blocks::repeated_fixture(INPUT, HIDDEN);
        if id == 1 {
            for value in &mut weights.gate.data {
                *value *= 1.01;
            }
        }
        let digest = bundle(
            root,
            &format!("expert-{id}.safetensors"),
            &[
                ("gate", HIDDEN, INPUT, &weights.gate.data),
                ("up", HIDDEN, INPUT, &weights.up.data),
                ("down", INPUT, HIDDEN, &weights.down.data),
            ],
        )?;
        experts.insert(
            id.to_string(),
            json!({"sha256":digest,"names":["gate","up","down"]}),
        );
    }
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec(
            &json!({"format":"mesh-gated-catalog-v1","model":"authored-adaptive-runtime","revision":"1","normalization":"full-softmax","input_size":INPUT,"hidden_size":HIDDEN,"total_experts":2,"top_k":2,"router":{"sha256":sha,"names":["router"]},"experts":experts}),
        )?,
    )?;
    Ok(())
}
fn metrics(m: Option<AdaptiveMetrics>) -> Value {
    m.map_or(Value::Null,|m|json!({"selections":m.selections,"decision_hits":m.decision_hits,"decision_misses":m.decision_misses,"calibrations":m.calibrations,"plan_builds":m.plan_builds,"plan_rebuilds":m.plan_rebuilds,"plan_hits":m.plan_hits,"plan_evictions":m.plan_evictions,"decision_evictions":m.decision_evictions,"entries":m.entries,"plan_bytes":m.plan_bytes,"peak_plan_bytes":m.peak_plan_bytes,"cse_calls":m.cse_calls,"faer_calls":m.faer_calls,"cse_fallbacks":m.cse_fallbacks,"sample_rejections":m.sample_rejections,"probe_rejections":m.probe_rejections,"budget_rejections":m.budget_rejections,"cold_selection_ns":m.cold_selection_ns,"plan_build_ns":m.plan_build_ns}))
}
fn inputs() -> Vec<Vec<f32>> {
    (0..8)
        .map(|shift| {
            (0..INPUT)
                .map(|i| ((i * 17 + shift * 13 + 3) % 101) as f32 / 101. - 0.5)
                .collect()
        })
        .collect()
}
fn run(root: &Path) -> Result<Value> {
    let inputs = inputs();
    let mut oracle = RealCatalog::open(root, 4 * 1024 * 1024, 2 * EXPERT_BYTES)?;
    let gold: Vec<_> = TRACE
        .iter()
        .zip(&inputs)
        .map(|(&id, x)| oracle.execute_with_kernel(id, x, GatedKernel::Faer))
        .collect::<Result<_>>()?;
    let mut records = Vec::new();
    for round in 0..3 {
        for slots in [1, 2] {
            for slot in 0..2 {
                let adaptive = (round + slot) % 2 == 1;
                let clock = Instant::now();
                let mut catalog = RealCatalog::open(root, 4 * 1024 * 1024, slots * EXPERT_BYTES)?;
                let initialize_ms = clock.elapsed().as_secs_f64() * 1000.;
                if adaptive {
                    catalog.set_adaptive(Some(AdaptiveConfig {
                        allow_reassociation: true,
                        ..Default::default()
                    }))?;
                }
                let clock = Instant::now();
                for id in [0, 1] {
                    if adaptive {
                        catalog.execute_adaptive(id, &inputs[id])?;
                    } else {
                        catalog.execute_with_kernel(id, &inputs[id], GatedKernel::Faer)?;
                    }
                }
                let cold_ms = clock.elapsed().as_secs_f64() * 1000.;
                let before = catalog.metrics();
                let decisions_before = catalog.adaptive_metrics();
                catalog.set_profiling(true);
                let clock = Instant::now();
                let mut outputs = Vec::new();
                for (&id, x) in TRACE.iter().zip(&inputs) {
                    outputs.push(if adaptive {
                        catalog.execute_adaptive(id, x)?
                    } else {
                        catalog.execute_with_kernel(id, x, GatedKernel::Faer)?
                    });
                }
                let wall_ms = clock.elapsed().as_secs_f64() * 1000.;
                let after = catalog.metrics();
                let decisions_after = catalog.adaptive_metrics();
                let mut max_error = 0f64;
                for (actual, expected) in outputs.iter().zip(&gold) {
                    for (&a, &b) in actual.iter().zip(expected) {
                        let error = (f64::from(a) - f64::from(b)).abs();
                        if !a.is_finite() || error > 1e-5 + 2e-4 * f64::from(b).abs() {
                            return Err("catalog adaptive output mismatch".into());
                        }
                        max_error = max_error.max(error);
                    }
                }
                if let (Some(a), Some(b)) = (decisions_before, decisions_after)
                    && (a.selections != b.selections
                        || a.calibrations != b.calibrations
                        || a.plan_builds != b.plan_builds
                        || a.cold_selection_ns != b.cold_selection_ns
                        || a.plan_build_ns != b.plan_build_ns
                        || b.decision_hits - a.decision_hits != 8)
                {
                    return Err("weight reload repeated adaptive preparation".into());
                }
                let expected_misses = if slots == 1 { 8 } else { 0 };
                if after.misses - before.misses != expected_misses
                    || after.resident_bytes > slots * EXPERT_BYTES
                {
                    return Err("decoded cache trace/budget mismatch".into());
                }
                let profile = catalog.profile().ok_or("profile absent")?;
                let decisions = if adaptive {
                    Some(
                        (0..2)
                            .map(|id| catalog.adaptive_decision(id).map(|v| format!("{v:?}")))
                            .collect::<Result<Vec<_>>>()?,
                    )
                } else {
                    None
                };
                records.push(json!({"round":round,"slot":slot,"policy":if adaptive {"adaptive"} else {"fixed-faer"},"weight_cache_slots":slots,"weight_payload_budget":slots*EXPERT_BYTES,"initialization_ms":initialize_ms,"cold_two_experts_ms":cold_ms,"trace_wall_ms":wall_ms,"cache_hits":after.hits-before.hits,"cache_misses":after.misses-before.misses,"cache_evictions":after.evictions-before.evictions,"resident_weight_bytes":after.resident_bytes,"max_abs_error":max_error,"values":8*INPUT,"adaptive_before":metrics(decisions_before),"adaptive_after":metrics(decisions_after),"decisions":decisions,"profile":{"cache_access_inclusive_ns":profile.cache_access.wall_ns,"read_ns":profile.load.source_read.wall_ns,"sha256_ns":profile.load.sha256.wall_ns,"decode_ns":profile.load.decode.wall_ns,"expert_compute_ns":profile.expert_compute.wall_ns}}));
            }
        }
    }
    let hash = |s: &str| format!("{:x}", Sha256::digest(s.replace("\r\n", "\n").as_bytes()));
    Ok(
        json!({"schema":"mesh-runtime-adaptive-catalog-v1","pretrained_weights":false,"quantization":false,"os":std::env::consts::OS,"input":INPUT,"hidden":HIDDEN,"experts":2,"kernel_threads":1,"trace":TRACE,"reference":"same authored catalog, fixed faer, not independent pretrained model oracle","sources":{"example":hash(include_str!("catalog-adaptive-bench.rs")),"runtime":hash(include_str!("../src/adaptive.rs")),"plan":hash(include_str!("../src/adaptive/plan.rs")),"catalog":hash(include_str!("../src/catalog.rs")),"fixture":hash(include_str!("stack_support/block_operations.rs"))},"records":records}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err(
            "usage: catalog-adaptive-bench NEW_FIXTURE_DIRECTORY (authored weights only)".into(),
        );
    }
    let root = Path::new(&args[0]);
    fixture(root)?;
    println!("{}", run(root)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn existing_directory_is_refused_before_writing_weights() {
        let root =
            std::env::temp_dir().join(format!("mesh-adaptive-existing-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let marker = root.join("keep.txt");
        fs::write(&marker, b"unchanged").unwrap();
        assert!(fixture(&root).is_err());
        assert_eq!(fs::read(&marker).unwrap(), b"unchanged");
        assert!(!root.join("catalog.json").exists());
        fs::remove_file(marker).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
