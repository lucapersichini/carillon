//! Authored BF16 experts only. One-expert cache forces authenticated reloads.
use mesh_engine::bf16::Bf16Kernel;
use mesh_model::{RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, hint::black_box, path::Path, time::Instant};

fn fixture(root: &Path, n: usize, h: usize) -> Result<()> {
    fs::create_dir(root)?;
    let router = serialize(
        [(
            "router",
            TensorView::new(Dtype::F32, vec![2, n], &vec![0; 8 * n])?,
        )],
        None,
    )?;
    fs::write(root.join("router.safetensors"), &router)?;
    let mut entries = serde_json::Map::new();
    for id in 0..2 {
        let raw: Vec<u8> = (0..n * h)
            .flat_map(|_| (0x3a80u16 + id as u16).to_le_bytes())
            .collect();
        let blob = serialize(
            [
                ("gate", TensorView::new(Dtype::BF16, vec![h, n], &raw)?),
                ("up", TensorView::new(Dtype::BF16, vec![h, n], &raw)?),
                ("down", TensorView::new(Dtype::BF16, vec![n, h], &raw)?),
            ],
            None,
        )?;
        fs::write(root.join(format!("expert-{id}.safetensors")), &blob)?;
        entries.insert(
            id.to_string(),
            json!({"sha256":format!("{:x}",Sha256::digest(&blob)),"names":["gate","up","down"]}),
        );
    }
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec(&json!({
            "format":"mesh-gated-catalog-v1","model":"authored-source-reuse-bench","revision":"1",
            "normalization":"full-softmax","expert_dtype":"bf16","input_size":n,"hidden_size":h,
            "total_experts":2,"top_k":1,"router":{"sha256":format!("{:x}",Sha256::digest(&router)),"names":["router"]},"experts":entries
        }))?,
    )?;
    Ok(())
}
fn run(root: &Path) -> Result<()> {
    fs::create_dir(root)?;
    let mut rows = Vec::new();
    for (n, h) in [(256, 128), (2048, 1024)] {
        let directory = root.join(format!("shape-{n}-{h}"));
        fixture(&directory, n, h)?;
        let payload = 6 * n * h;
        let input = vec![0.001; n];
        let mut control = RealCatalog::open(&directory, 16 * 1024 * 1024, payload)?;
        control.set_source_buffer_reuse(false);
        let gold = [
            control.execute_bf16(0, &input, Bf16Kernel::Auto)?,
            control.execute_bf16(1, &input, Bf16Kernel::Auto)?,
        ];
        drop(control);
        for round in 0..3 {
            for reuse in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let mut catalog = RealCatalog::open(&directory, 16 * 1024 * 1024, payload)?;
                catalog.set_source_buffer_reuse(reuse);
                catalog.execute_bf16(1, &input, Bf16Kernel::Auto)?;
                catalog.set_profiling(true);
                let before = catalog.metrics();
                let start = Instant::now();
                for i in 0..10 {
                    let output =
                        catalog.execute_bf16(i % 2, black_box(&input), Bf16Kernel::Auto)?;
                    assert_eq!(output, gold[i % 2]);
                    black_box(output);
                }
                let wall_ns = start.elapsed().as_nanos();
                let p = catalog.profile().unwrap();
                let metrics = catalog.metrics();
                assert_eq!(metrics.misses - before.misses, 10);
                assert_eq!(p.load.sha256.calls, 10);
                rows.push(json!({"n":n,"h":h,"round":round,"reuse":reuse,"calls":10,
                    "wall_ns":wall_ns,"read_ns":p.load.source_read.wall_ns,"sha256_ns":p.load.sha256.wall_ns,
                    "decode_ns":p.load.decode.wall_ns,"compute_ns":p.expert_compute.wall_ns,
                    "source_capacity":catalog.source_buffer_capacity(),"resident_bytes":metrics.resident_bytes,
                    "cache_budget":payload,"matched":true}));
            }
        }
    }
    println!(
        "{}",
        json!({"schema":"mesh-source-buffer-bench-v1","os":std::env::consts::OS,
        "arch":std::env::consts::ARCH,"kernel":Bf16Kernel::Auto.name(),"authored_only":true,
        "scope":"10 forced misses per sample; warmed application scratch and OS cache; includes profiling/output checks; not real-model inference", "samples":rows})
    );
    Ok(())
}
fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: source-buffer-bench NEW_DIRECTORY")?;
    run(Path::new(&path))
}
