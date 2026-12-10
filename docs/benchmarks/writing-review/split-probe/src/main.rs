//! Scratch probe (writing review): node 0's share of a ring of sixteen of the stand-in checkpoint, its sums answered with zeros;
//! a row's computing at a given context with the full attention whole (split length set beyond the context) against split from
//! 8,192, int8 cache, integer stack; and the join of a draft head. Computing only: the split's table sums cost nothing here.
use mesh_engine::allreduce::{Exchange, Wire};
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::qwen36::CacheKind;
use mesh_engine::qwen36::ring::Qwen36Node;
use mesh_model::qwen36::load_qwen36_nodes_with;
use std::path::PathBuf;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Silent;
impl Exchange for Silent {
    fn swap(&mut self, _partner: usize, _send: &[f32], recv: &mut [f32]) -> mesh_engine::Result<()> {
        recv.fill(0.);
        Ok(())
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let checkpoint = PathBuf::from(&args[0]);
    let contexts: Vec<usize> = args[1].split(',').map(|v| v.parse().unwrap()).collect();
    let reps: usize = args[2].parse().unwrap();
    let split_at: usize = args.get(3).map_or(8192, |v| v.parse().unwrap());
    let wire = mesh_engine::wire_choice::INT4;
    let load = |split_from: usize| -> Result<Qwen36Node> {
        let mut node: Qwen36Node = load_qwen36_nodes_with(&checkpoint, 16, &[0], true)?.pop().ok_or("no node")?;
        node = node.with_integer_stack(IntParts::BASE)?.with_more_integers(true, true, true)?;
        node.set_cache_kind(CacheKind::Int8)?;
        node.set_threads(2);
        node.set_attention_split_from(split_from)?;
        node.set_read_parts(1);
        Ok(node)
    };
    let mut nodes = [load(split_at)?, load(1 << 22)?];
    let names = ["split", "whole"];
    println!("split from {split_at}");
    let mut state = 0x9e37_79b9_u64;
    let prompt: Vec<u32> = (0..40_000)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 4096) as u32
        })
        .collect();
    let mut read = 0;
    for &context in &contexts {
        for node in nodes.iter_mut() {
            let began = Instant::now();
            for chunk in prompt[read..context].chunks(1024) {
                node.forward_read(chunk, &mut Silent, wire)?;
            }
            eprintln!("read to {context}: {:.1} s", began.elapsed().as_secs_f64());
        }
        read = context;
        let saved: Vec<_> = nodes.iter().map(|n| n.snapshot()).collect();
        for rows in [1_usize, 4] {
            let mut all: [Vec<(f64, f64, f64)>; 2] = [Vec::new(), Vec::new()];
            for rep in 0..reps {
                for i in 0..2 {
                    let at = (rep + i) % 2;
                    let node = &mut nodes[at];
                    node.restore(&saved[at])?;
                    let _ = node.take_times();
                    let total = 32;
                    for chunk in prompt[context..context + total].chunks(rows) {
                        node.forward_read(chunk, &mut Silent, wire)?;
                    }
                    let t = node.take_times();
                    let a_row = |d: std::time::Duration| d.as_secs_f64() * 1e3 / total as f64;
                    all[at].push((a_row(t.total), a_row(t.mixer), a_row(t.experts)));
                    node.restore(&saved[at])?;
                }
            }
            let pairs: Vec<f64> = (0..reps).map(|r| all[0][r].1 - all[1][r].1).collect();
            for at in 0..2 {
                let mut v = all[at].clone();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut m: Vec<f64> = all[at].iter().map(|x| x.1).collect();
                m.sort_by(f64::total_cmp);
                println!("context {context:>6}, passes of {rows} row(s), {:<16}: best row {:.3} ms (mixer {:.3}, experts {:.3}); mixer middle of {reps} {:.3}", names[at], v[0].0, v[0].1, v[0].2, m[m.len() / 2]);
            }
            let mut p = pairs.clone();
            p.sort_by(f64::total_cmp);
            println!("context {context:>6}, passes of {rows} row(s): mixer split minus whole, by pair: middle {:.3} ms, split dearer in {} of {reps}", p[p.len() / 2], pairs.iter().filter(|&&d| d > 0.).count());
        }
        for (node, saved) in nodes.iter_mut().zip(&saved) {
            node.restore(saved)?;
        }
    }
    Ok(())
}
