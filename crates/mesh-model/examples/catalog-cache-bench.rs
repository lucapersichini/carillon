//! Authored synthetic bundles only; no pretrained model or network operations.
use mesh_model::{CatalogProfile, PhaseProfile, RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Instant};

const TRACE: [usize; 8] = [0, 1, 0, 1, 2, 3, 0, 1];

fn bundle(root: &Path, file: &str, shapes: &[(&str, usize, usize)], scale: f32) -> Result<String> {
    let raw: Vec<Vec<u8>> = shapes
        .iter()
        .map(|(_, r, c)| {
            (0..r * c)
                .flat_map(|i| (scale * ((i % 7 + 1) as f32) * 0.001).to_le_bytes())
                .collect()
        })
        .collect();
    let views = shapes
        .iter()
        .zip(&raw)
        .map(|((name, r, c), data)| Ok((*name, TensorView::new(Dtype::F32, vec![*r, *c], data)?)))
        .collect::<Result<Vec<_>>>()?;
    let bytes = serialize(views, None)?;
    fs::write(root.join(file), &bytes)?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

fn fixture(root: &Path, input: usize, hidden: usize) -> Result<()> {
    // Refuse any existing directory, including a real checkpoint or prior trial.
    fs::create_dir(root)?;
    let router = bundle(root, "router.safetensors", &[("router", 4, input)], 1.)?;
    let mut experts = serde_json::Map::new();
    for id in 0..4 {
        let sha = bundle(
            root,
            &format!("expert-{id}.safetensors"),
            &[
                ("gate", hidden, input),
                ("up", hidden, input),
                ("down", input, hidden),
            ],
            (id + 1) as f32,
        )?;
        experts.insert(
            id.to_string(),
            json!({"sha256":sha,"names":["gate","up","down"]}),
        );
    }
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec(
            &json!({"format":"mesh-gated-catalog-v1","model":"authored-cache-fixture","revision":"1","normalization":"full-softmax","input_size":input,"hidden_size":hidden,"total_experts":4,"top_k":1,"router":{"sha256":router,"names":["router"]},"experts":experts}),
        )?,
    )?;
    Ok(())
}

fn profile(p: CatalogProfile) -> Value {
    let phase =
        |p: PhaseProfile| json!({"calls":p.calls,"failures":p.failures,"wall_ns":p.wall_ns});
    json!({"cache_access_inclusive":phase(p.cache_access),"source_read":phase(p.load.source_read),"sha256":phase(p.load.sha256),"structure_validation":phase(p.load.structure_validation),"decode":phase(p.load.decode),"expert_compute":phase(p.expert_compute)})
}

fn run(root: &Path, input: usize, hidden: usize) -> Result<Value> {
    let bytes = input * hidden * 12;
    let mut records = Vec::new();
    let input_values = vec![0.25; input];
    let mut expected: Option<Vec<Vec<f32>>> = None;
    for round in 0..3 {
        for slot in 0..3 {
            let entries = [1, 2, 4][(round + slot) % 3];
            let start = Instant::now();
            let mut catalog = RealCatalog::open(root, 1024 * 1024, entries * bytes)?;
            let initialization_ns = start.elapsed().as_nanos();
            for phase in ["empty-decoded-cache", "retained-decoded-cache"] {
                let before = catalog.metrics();
                catalog.set_profiling(true);
                let start = Instant::now();
                let outputs = TRACE
                    .iter()
                    .map(|id| catalog.execute(*id, &input_values))
                    .collect::<Result<Vec<_>>>()?;
                let wall_ns = start.elapsed().as_nanos();
                if let Some(expected) = &expected {
                    if outputs != *expected {
                        return Err("cache policy changed numerical output".into());
                    }
                } else {
                    expected = Some(outputs);
                }
                let after = catalog.metrics();
                let p = catalog.profile().ok_or("missing profile")?;
                if after.resident_bytes > entries * bytes
                    || p.expert_compute.calls != 8
                    || p.cache_access.calls != 8
                    || p.load.source_read.calls != after.misses - before.misses
                {
                    return Err("profile/cache invariant failed".into());
                }
                if entries == 4
                    && phase == "retained-decoded-cache"
                    && p.load.source_read.calls != 0
                {
                    return Err("resident replay reread weights".into());
                }
                records.push(json!({"round":round,"slot":slot,"entries_budget":entries,"payload_budget_bytes":entries*bytes,"phase":phase,"catalog_initialization_ns":if phase=="empty-decoded-cache" {initialization_ns} else {0},"wall_ns":wall_ns,"hits":after.hits-before.hits,"misses":after.misses-before.misses,"evictions":after.evictions-before.evictions,"resident_bytes":after.resident_bytes,"profile":profile(p)}));
            }
        }
    }
    Ok(
        json!({"schema":"mesh-authored-catalog-cache-v1","os":std::env::consts::OS,"architecture":std::env::consts::ARCH,"input":input,"hidden":hidden,"experts":4,"kernel":"reference","trace":TRACE,"rounds":3,"outputs_bitwise_equal":true,"records":records}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 1 {
        return Err(
            "usage: catalog-cache-bench NEW_FIXTURE_DIRECTORY (authored synthetic data only)"
                .into(),
        );
    }
    let root = Path::new(&args[0]);
    fixture(root, 64, 128)?;
    println!("{}", serde_json::to_string(&run(root, 64, 128)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_cache_replay_obeys_budget_and_never_changes_outputs() {
        let root = std::env::temp_dir().join(format!("mesh-cache-profile-{}", std::process::id()));
        fixture(&root, 2, 3).unwrap();
        assert!(fixture(&root, 2, 3).is_err());
        let result = run(&root, 2, 3).unwrap();
        assert_eq!(result["records"].as_array().unwrap().len(), 18);
        for r in result["records"].as_array().unwrap() {
            if r["entries_budget"] == 4 && r["phase"] == "retained-decoded-cache" {
                assert_eq!(r["hits"], 8);
                assert_eq!(r["misses"], 0);
            }
        }
        // Only this freshly authored fixture's fixed filenames are removed.
        for name in [
            "catalog.json",
            "router.safetensors",
            "expert-0.safetensors",
            "expert-1.safetensors",
            "expert-2.safetensors",
            "expert-3.safetensors",
        ] {
            fs::remove_file(root.join(name)).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
}
