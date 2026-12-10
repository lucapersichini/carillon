//! The BUNDLES of a ring of the real model: every node's sixteenth of every layer (BF16, already cut), the embeddings, the final norm and its rows of the head, as `node-NN-of-MM.bundle` files, written in ONE pass over the
//! checkpoint a layer at a time (`mesh_engine::nemotron_ring::BundleWriters`). A node then starts from its own file (`nemotron-ring-node --bundle`) instead of reading the whole checkpoint.
//! `cargo run --release -p mesh-model --example nemotron-ring-bundle -- MODEL_DIR OUT_DIR [--nodes 16]`
use mesh_model::nemotron::write_ring_bundles;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let (dir, out) = (
        PathBuf::from(args.next().ok_or("MODEL_DIR")?),
        PathBuf::from(args.next().ok_or("OUT_DIR")?),
    );
    let mut nodes = 16_usize;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--nodes" => nodes = value.parse()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let started = Instant::now();
    let cfg = write_ring_bundles(&dir, nodes, &out, |i| {
        if i % 4 == 3 {
            println!(
                "layer {} written, {:.0} s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    })?;
    let mut total = 0_u64;
    for entry in std::fs::read_dir(&out)? {
        total += entry?.metadata()?.len();
    }
    println!(
        "{} layers, {nodes} bundles, {:.2} GB in {:.0} s",
        cfg.pattern.len(),
        total as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
