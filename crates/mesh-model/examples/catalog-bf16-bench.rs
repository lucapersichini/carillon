//! New-directory authored bundles; full sparse dispatch, real cache and SHA checks.
use mesh_engine::{bf16::Bf16Kernel, gated::GatedKernel};
use mesh_model::{CacheMetrics, CatalogProfile, RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, hint::black_box, path::Path, time::Instant};
fn metrics(m: CacheMetrics) -> Value {
    json!({"hits":m.hits,"misses":m.misses,"load_attempts":m.load_attempts,"load_failures":m.load_failures,"admission_rejections":m.admission_rejections,"evictions":m.evictions,"resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes})
}
fn profile(p: CatalogProfile) -> Value {
    let phase = |v: mesh_model::PhaseProfile| json!({"calls":v.calls,"failures":v.failures,"wall_ns":v.wall_ns});
    json!({"cache_access":phase(p.cache_access),"compute":phase(p.expert_compute),"source_read":phase(p.load.source_read),"sha256":phase(p.load.sha256),"structure":phase(p.load.structure_validation),"decode":phase(p.load.decode)})
}
fn fixture(root: &Path, n: usize, h: usize) -> Result<()> {
    fs::create_dir(root)?;
    let raw = vec![0.001f32; 2 * n]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let router = serialize(
        [("router", TensorView::new(Dtype::F32, vec![2, n], &raw)?)],
        None,
    )?;
    fs::write(root.join("router.safetensors"), &router)?;
    let mut experts = serde_json::Map::new();
    for id in 0..2 {
        let mut seed = 42u64 + id * 17;
        let mut matrix = |count| {
            (0..count)
                .flat_map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let w = (((seed >> 32) & 1) as u16) << 15
                        | ((119 + (seed / 100) % 4) as u16) << 7
                        | ((seed >> 40) & 127) as u16;
                    w.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let a = matrix(n * h);
        let b = matrix(n * h);
        let c = matrix(n * h);
        let bytes = serialize(
            [
                ("gate", TensorView::new(Dtype::BF16, vec![h, n], &a)?),
                ("up", TensorView::new(Dtype::BF16, vec![h, n], &b)?),
                ("down", TensorView::new(Dtype::BF16, vec![n, h], &c)?),
            ],
            None,
        )?;
        fs::write(root.join(format!("expert-{id}.safetensors")), &bytes)?;
        experts.insert(
            id.to_string(),
            json!({"sha256":format!("{:x}",Sha256::digest(&bytes)),"names":["gate","up","down"]}),
        );
    }
    let manifest = json!({"format":"mesh-gated-catalog-v1","model":"authored-bf16-catalog","revision":"1","normalization":"full-softmax","input_size":n,"hidden_size":h,"total_experts":2,"top_k":2,"router":{"sha256":format!("{:x}",Sha256::digest(&router)),"names":["router"]},"experts":experts});
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}
fn compare(gold: &[f32], actual: &[f32]) -> Result<(f64, f64)> {
    if gold.len() != actual.len() {
        return Err("output shape mismatch".into());
    }
    let (mut abs, mut ratio) = (0f64, 0f64);
    for (&g, &a) in gold.iter().zip(actual) {
        if !g.is_finite() || !a.is_finite() {
            return Err("nonfinite result".into());
        }
        let e = (f64::from(g) - f64::from(a)).abs();
        abs = abs.max(e);
        ratio = ratio.max(e / (1e-5 + 2e-4 * f64::from(g).abs()));
    }
    Ok((abs, ratio))
}
fn run(root: &Path) -> Result<Value> {
    fs::create_dir(root)?;
    let wall = Instant::now();
    let mut records = Vec::new();
    for (n, h) in [(128, 64), (1024, 512)] {
        let directory = root.join(format!("shape-{n}-{h}"));
        let clock = Instant::now();
        fixture(&directory, n, h)?;
        let generation_ms = clock.elapsed().as_secs_f64() * 1000.;
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|v| {
                (0..n)
                    .map(|j| 0.5 * (((j * 17 + v * 13 + 3) % 101) as f32 / 101. - 0.5))
                    .collect()
            })
            .collect();
        let bytes = n * h * 12;
        let mut gold_catalog = RealCatalog::open(&directory, 64 * 1024 * 1024, 2 * bytes)?;
        let gold: Vec<_> = xs
            .iter()
            .map(|x| gold_catalog.infer(x))
            .collect::<Result<_>>()?;
        let model = gold_catalog.model_id();
        drop(gold_catalog);
        for slots in [1, 2] {
            for round in 0..3 {
                for bf16 in if round % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let budget = slots * bytes;
                    let clock = Instant::now();
                    let mut c = RealCatalog::open(&directory, 64 * 1024 * 1024, budget)?;
                    let open_ms = clock.elapsed().as_secs_f64() * 1000.;
                    c.set_profiling(true);
                    if c.model_id() != model {
                        return Err("model identity changed".into());
                    }
                    let mut calls = Vec::new();
                    for (v, x) in xs.iter().enumerate() {
                        let clock = Instant::now();
                        let output = if bf16 {
                            c.infer_bf16(x, Bf16Kernel::Auto)?
                        } else {
                            c.infer_with_kernel(x, GatedKernel::Faer)?
                        };
                        let ms = clock.elapsed().as_secs_f64() * 1000.;
                        let (abs, ratio) = compare(&gold[v], &output)?;
                        black_box(output);
                        calls.push(json!({"request":v,"wall_ms":ms,"max_abs":abs,"max_tolerance_ratio":ratio,"pass":ratio<=1.,"cache":metrics(c.metrics())}));
                    }
                    records.push(json!({"input":n,"hidden":h,"round":round,"method":if bf16{"bf16"}else{"faer"},"cache_budget_bytes":budget,
                "resident_expert_bytes":if bf16{bytes/2}else{bytes},"fixture_generation_ms":generation_ms,"catalog_open_ms":open_ms,
                "calls":calls,"profile":profile(c.profile().unwrap()),"cache":metrics(c.metrics()),"pass":calls.iter().all(|c|c["pass"]==true)}));
                }
            }
        }
    }
    let source = format!(
        "{}\n{}\n{}",
        include_str!("catalog-bf16-bench.rs"),
        include_str!("../src/catalog_bf16.rs"),
        include_str!("../src/cache.rs")
    );
    Ok(
        json!({"schema":"mesh-catalog-bf16-bench-v1","os":std::env::consts::OS,"source_sha256":format!("{:x}",Sha256::digest(source.replace("\r\n","\n").as_bytes())),
        "kernel":Bf16Kernel::Auto.name(),"wall_seconds":wall.elapsed().as_secs_f64(),"pass":records.iter().all(|r|r["pass"]==true),"records":records}),
    )
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: catalog-bf16-bench NEW_DIRECTORY");
        std::process::exit(2);
    }
    match run(Path::new(&args[0])) {
        Ok(result) => {
            println!("{}", serde_json::to_string_pretty(&result).unwrap());
            if result["pass"] != true {
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
