//! Development-only (PERF-299): the wall time of READING a prompt with the sixteen shares of the stand-in checkpoint (real widths) as threads of one process over channels, with or without the draft head reading every row
//! (window 0). The PC has fewer cores than the nodes have threads, so the times are NOT a ring's: only the difference between two programs run in turn is the result.
//!
//!     cargo run --release -p mesh-model --example qwen36-head-read -- CHECKPOINT_DIR [--tokens 2048] [--threads 2] [--reps 3] [--head]
use mesh_engine::allreduce::Wire;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::channel_links;
use mesh_engine::qwen36::CacheKind;
use mesh_engine::qwen36::ring::Qwen36Node;
use mesh_model::qwen36::{load_qwen36_mtp, load_qwen36_nodes_with};
use std::path::PathBuf;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const NODES: usize = 16;
const PASS_ROWS: usize = 1024;

fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let checkpoint = PathBuf::from(it.next().ok_or("CHECKPOINT_DIR")?);
    let (mut tokens, mut threads, mut reps, mut with_head) = (2048_usize, 2_usize, 3_usize, false);
    while let Some(flag) = it.next() {
        if flag == "--head" {
            with_head = true;
            continue;
        }
        let value: usize = it.next().ok_or("a flag needs a value")?.parse()?;
        match flag.as_str() {
            "--tokens" => tokens = value,
            "--threads" => threads = value,
            "--reps" => reps = value,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let nodes = load_qwen36_nodes_with(&checkpoint, NODES, &(0..NODES).collect::<Vec<_>>(), true)?;
    let head = if with_head {
        Some(load_qwen36_mtp(&checkpoint)?.ok_or("no draft head in the checkpoint")?)
    } else {
        None
    };
    let head = &head;
    let mut nodes: Vec<Qwen36Node> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .into_iter()
            .map(|node| {
                scope.spawn(move || -> mesh_engine::Result<Qwen36Node> {
                    let mut node = node.split_embedding();
                    if let Some(head) = head {
                        node.add_draft_head(head)?;
                        node.set_draft_window(Some(0));
                    }
                    let mut node = node
                        .with_integer_stack(IntParts::BASE)?
                        .with_more_integers(true, true, true)?;
                    node.set_cache_kind(CacheKind::Int8)?;
                    node.set_threads(threads);
                    Ok(node)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node could not be converted"))
            .collect::<mesh_engine::Result<Vec<_>>>()
    })?;
    let mut state = 0x9e37_79b9_u64;
    let prompt: Vec<u32> = (0..tokens)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 4096) as u32
        })
        .collect();
    let mut walls = Vec::new();
    for rep in 0..reps {
        nodes.iter_mut().for_each(Qwen36Node::reset);
        let began = Instant::now();
        let last = std::thread::scope(|scope| {
            let handles: Vec<_> = nodes
                .iter_mut()
                .zip(channel_links(NODES))
                .map(|(node, mut link)| {
                    link.set_radix(4);
                    let prompt = &prompt;
                    scope.spawn(move || -> mesh_engine::Result<usize> {
                        for chunk in prompt.chunks(PASS_ROWS) {
                            node.forward_read(chunk, &mut link, Wire::Q8)?;
                        }
                        // the head reads what it still has waiting, as it does at the first draft
                        if node.drafts() {
                            node.draft_probe(5, &mut link, Wire::Q8)?;
                        }
                        Ok(node.draft_positions())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a node panicked"))
                .collect::<mesh_engine::Result<Vec<_>>>()
        })?;
        let wall = began.elapsed().as_secs_f64();
        walls.push(wall);
        println!(
            "rep {rep}: {tokens} tokens {} in {wall:.1} s wall; the head read {} positions",
            if with_head {
                "with the head"
            } else {
                "without it"
            },
            last[0]
        );
    }
    walls.sort_by(f64::total_cmp);
    println!("median {:.1} s", walls[walls.len() / 2]);
    Ok(())
}
