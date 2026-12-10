//! The files of the nodes of a Qwen3.6 ring (`mesh_model::qwen36::write_qwen36_bundles`): every node's share of every layer (BF16, already cut), the final norm, its rows of the output head and the embedding table, as
//! `node-NN-of-MM.bundle` files, written in one pass over the checkpoint a layer at a time. A node then starts from its own file (`qwen-ring-node --bundle`). The files of 16 nodes also serve rings of 8, 4, 2 and 1:
//! a node given their folder makes its share from the ones it needs (`mesh_model::qwen36::qwen36_node_files`). With `--split-embedding` a file holds only the node's rows of
//! the embedding table (a sixteenth on sixteen nodes; every pass then has one more exchange). Where the ring has two nodes or more for every key/value head (16, 8 and 4 nodes of the real model) the files are those of
//! nodes that split the full attention's positions among them (PERF-268): their full-attention layers hold every query head of the group. `--whole-attention` writes them without the split; `--split-attention` asks
//! for the split and fails where it cannot be.
//! `cargo run --release -p mesh-model --example qwen36-ring-bundle -- MODEL_DIR OUT_DIR [--nodes 16] [--split-embedding] [--split-attention | --whole-attention]`
use mesh_model::qwen36::{qwen36_splits_attention, write_qwen36_bundles_with};
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let (dir, out) = (
        PathBuf::from(args.next().ok_or("MODEL_DIR")?),
        PathBuf::from(args.next().ok_or("OUT_DIR")?),
    );
    let (mut nodes, mut split, mut split_attention) = (16_usize, false, None);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--nodes" => nodes = args.next().ok_or("--nodes needs a value")?.parse()?,
            "--split-embedding" => split = true,
            "--split-attention" => split_attention = Some(true),
            "--whole-attention" => split_attention = Some(false),
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let split_attention = match split_attention {
        Some(asked) => asked,
        None => qwen36_splits_attention(&dir, nodes)?,
    };
    println!(
        "the full attention {}",
        if split_attention {
            "split among the nodes of a key/value head"
        } else {
            "whole on every node"
        }
    );
    let started = Instant::now();
    let cfg = write_qwen36_bundles_with(&dir, nodes, &out, split, split_attention, |i| {
        if i % 4 == 3 {
            println!(
                "layer {} written, {:.0} s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    })?;
    let mut total = 0_u64;
    for me in 0..nodes {
        total += std::fs::metadata(out.join(format!("node-{me:02}-of-{nodes:02}.bundle")))?.len();
    }
    println!(
        "{} layers, {nodes} files, {:.2} GB in {:.0} s",
        cfg.blocks.len(),
        total as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
