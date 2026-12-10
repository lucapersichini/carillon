//! The COMPUTE of one node of a ring of the real model, measured on this machine at the real widths, layer by layer and without any exchange (what a node does between two exchanges): `cargo run --release -p mesh-model --example nemotron-node-bench -- MODEL_DIR [--nodes 16] [--node 0] [--threads 2] [--expert-threads 1] [--rows 1,3,6] [--reps 25] [--context 512]`.
//! MODEL_DIR is a checkpoint with a Mamba-2 layer, an attention layer and a mixture of experts at the real widths (`make-real-width`, pattern `M*E`; the weights are random, so the experts' zero neurons are the random model's,
//! about half, not the real model's 91 percent). For the BF16 share and for the integer stack of the base it prints the median time of each kind of layer for 1, 3 and 6 rows (the attention at a context of `--context`
//! positions), the output head and the embeddings, and the compute of a whole pass of the real model's pattern (23 Mamba-2 layers, 23 mixtures of experts, 6 attentions) with the exchange left out. A measurement of this
//! machine's compute, not of a ring: the exchange (4 steps a layer) is the network's.
use mesh_engine::allreduce::Wire;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::mamba2::{MAMBA_PHASES, set_mamba_profile, take_mamba_profile};
use mesh_engine::nemotron_ring::{
    MOE_PHASES, RingNode, channel_links, force_generic_router, set_moe_profile, take_moe_profile,
};
use mesh_model::nemotron::{load_ring_bundle, load_ring_nodes};
use std::path::PathBuf;
use std::time::Instant;

/// The median of the repetitions, or their minimum when `MESH_BENCH_MIN` is set: on a machine that something else is using, the minimum is the repetition nothing disturbed.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    if std::env::var_os("MESH_BENCH_MIN").is_some() {
        v[0]
    } else {
        v[v.len() / 2]
    }
}

/// Writes one byte of every cache line of a buffer larger than the last-level cache, so that the weights of the layer timed next are not in any cache: a pass of the real model walks 52 layers (about 170 MB of weights a node)
/// between two uses of the same layer, the bench alone walks one (`MESH_BENCH_COLD=MiB` sets the size, 128 by default when it is set).
fn evict(buffer: &mut [u8]) {
    for i in (0..buffer.len()).step_by(64) {
        buffer[i] = buffer[i].wrapping_add(1);
    }
    std::hint::black_box(&buffer[0]);
}

fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // roughly unit-variance: the sum of four uniforms, centred
            let mut sum = 0_f32;
            for k in 0..4 {
                sum += ((state >> (16 + 11 * k)) & 0x7FF) as f32 / 2048.;
            }
            (sum - 2.) * 1.7
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let (mut nodes, mut node_index, mut dense, mut experts, mut reps, mut context, mut head) =
        (16, 0, 2, 1, 25, 512, 4);
    let mut parallel = 1_usize;
    let mut rows_list = vec![1_usize, 3, 6];
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--nodes" => nodes = value.parse()?,
            "--node" => node_index = value.parse()?,
            "--threads" => dense = value.parse()?,
            "--expert-threads" => experts = value.parse()?,
            "--expert-parallel" => parallel = value.parse()?,
            "--head-threads" => head = value.parse()?,
            "--reps" => reps = value.parse()?,
            "--context" => context = value.parse()?,
            "--rows" => rows_list = value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    // `MESH_BENCH_ROUTER=generic` runs the router the way it was before the AVX2 one (the same bits): for an A/B comparison
    force_generic_router(std::env::var("MESH_BENCH_ROUTER").is_ok_and(|v| v == "generic"));
    // a node's bundle (`node-NN-of-MM.bundle`, the real widths, written by `nemotron-ring-bundle`) or a checkpoint folder
    let (cfg, mut node): (_, RingNode) = if dir.is_file() {
        load_ring_bundle(&dir)?
    } else {
        let (cfg, mut built) = load_ring_nodes(&dir, nodes, &[node_index], |_| {})?;
        (cfg, built.pop().ok_or("no node")?)
    };
    // `MESH_BENCH_ROUTER_AHEAD=1` reads the router of a layer of experts into the cache before the timing starts (not timed): the most a read-ahead of it during the exchange could give
    let router_ahead = std::env::var_os("MESH_BENCH_ROUTER_AHEAD").is_some();
    node.set_threads(dense, experts);
    node.set_head_threads(head);
    let h = cfg.hidden;
    let mut cold: Vec<u8> = match std::env::var("MESH_BENCH_COLD") {
        Ok(v) => vec![1_u8; v.parse::<usize>().unwrap_or(128).max(1) << 20],
        Err(_) => Vec::new(),
    };
    let letters: Vec<char> = cfg.pattern.chars().collect();
    let count = |c: char| {
        23 * usize::from(c == 'M') + 23 * usize::from(c == 'E') + 6 * usize::from(c == '*')
    };
    println!(
        "node {node_index} of {nodes}: {} layers {:?}, hidden {h}, {} + {} threads, {reps} reps, attention at a context of {context} positions\\n",
        letters.len(),
        cfg.pattern,
        dense,
        experts
    );
    for (label, parts) in [
        ("BF16 share", None),
        (
            "integer stack of the base (IntParts::BASE)",
            Some(IntParts::BASE),
        ),
    ] {
        if let Some(parts) = parts {
            node = node.with_integer_stack(parts)?;
        }
        node.set_threads(dense, experts);
        node.set_head_threads(head);
        node.set_expert_parallel(parallel);
        println!("{label} (the experts of a layer on {parallel} thread(s))");
        println!(
            "{:>6} {:>12} {:>12} {:>12} {:>12} {:>12}   (ms)",
            "rows", "Mamba-2", "attention", "experts", "head", "embed"
        );
        let mut totals = Vec::new();
        for &rows in &rows_list {
            let x = noise(rows * h, 7);
            let (mut out, mut rho) = (vec![0_f32; rows * h], vec![0_f32; rows]);
            node.reset();
            // a context for the attention layer: one pass of `context` rows (not timed)
            if letters.contains(&'*') && context > 0 {
                let big = noise(context * h, 9);
                let (mut big_out, mut big_rho) = (vec![0_f32; context * h], vec![0_f32; context]);
                for (li, &c) in letters.iter().enumerate() {
                    if c == '*' {
                        node.layer(li, &big, context, &mut big_out, &mut big_rho)?;
                    }
                }
            }
            let mut per_kind = std::collections::BTreeMap::new();
            for (li, &c) in letters.iter().enumerate() {
                let mut times = Vec::new();
                let _ = take_moe_profile();
                let _ = take_mamba_profile();
                for rep in 0..reps + 3 {
                    if !cold.is_empty() {
                        evict(&mut cold);
                    }
                    if router_ahead {
                        node.touch_router(li);
                    }
                    set_moe_profile(rep >= 3);
                    set_mamba_profile(rep >= 3);
                    let t = Instant::now();
                    node.layer(li, &x, rows, &mut out, &mut rho)?;
                    if rep >= 3 {
                        times.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                set_moe_profile(false);
                set_mamba_profile(false);
                if c == 'M' {
                    let (steps, ns) = take_mamba_profile();
                    let line: Vec<String> = MAMBA_PHASES
                        .iter()
                        .zip(ns)
                        .map(|(name, n)| {
                            format!("{name} {:.1}", n as f64 / steps.max(1) as f64 / 1e3)
                        })
                        .collect();
                    println!(
                        "{:>6}   Mamba-2 phases, us a layer (mean of {steps}): {}",
                        rows,
                        line.join(", ")
                    );
                }
                if c == 'E' {
                    let (layers, ns) = take_moe_profile();
                    let line: Vec<String> = MOE_PHASES
                        .iter()
                        .zip(ns)
                        .map(|(name, n)| {
                            format!("{name} {:.1}", n as f64 / layers.max(1) as f64 / 1e3)
                        })
                        .collect();
                    println!(
                        "{:>6}   experts' phases, us a layer (mean of {layers}): {}",
                        rows,
                        line.join(", ")
                    );
                }
                per_kind.insert(c, median(times));
            }
            let t_head = {
                let mut times = Vec::new();
                for rep in 0..reps + 3 {
                    if !cold.is_empty() {
                        evict(&mut cold);
                    }
                    let t = Instant::now();
                    std::hint::black_box(node.logits_slice(&x, rows));
                    if rep >= 3 {
                        times.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                median(times)
            };
            let t_embed = {
                let ids: Vec<u32> = (0..rows as u32)
                    .map(|i| (i * 7919) % cfg.vocab as u32)
                    .collect();
                let t = Instant::now();
                for _ in 0..reps {
                    std::hint::black_box(node.embed(&ids)?);
                }
                t.elapsed().as_secs_f64() * 1e3 / reps as f64
            };
            let m = per_kind.get(&'M').copied().unwrap_or(0.);
            let a = per_kind.get(&'*').copied().unwrap_or(0.);
            let e = per_kind.get(&'E').copied().unwrap_or(0.);
            println!("{rows:>6} {m:>12.3} {a:>12.3} {e:>12.3} {t_head:>12.3} {t_embed:>12.4}");
            if rows == 1 {
                // what the one-row pass reads: the layers' matrices as stored (a layer of experts: the shared expert and `top_k` routed ones, the down matrices whole, so an upper bound), the head
                let first = |c: char| letters.iter().position(|&l| l == c);
                let gbs = |bytes: usize, ms: f64| {
                    if ms > 0. {
                        bytes as f64 / (ms * 1e-3) / 1e9
                    } else {
                        0.
                    }
                };
                let mut line = format!("{:>6}", "GB/s");
                for (c, ms) in [('M', m), ('*', a)] {
                    match first(c) {
                        Some(li) => {
                            let bytes = node.layer_weight_bytes(li).dense;
                            line +=
                                &format!(" {:>5.1} MB {:>4.1}", bytes as f64 / 1e6, gbs(bytes, ms));
                        }
                        None => line += &format!(" {:>12}", "-"),
                    }
                }
                match first('E') {
                    Some(li) => {
                        let b = node.layer_weight_bytes(li);
                        let bytes = b.shared + cfg.top_k * b.per_expert;
                        line += &format!(" {:>5.1} MB {:>4.1}", bytes as f64 / 1e6, gbs(bytes, e));
                    }
                    None => line += &format!(" {:>12}", "-"),
                }
                let head_bytes = node.head_bytes();
                line += &format!(
                    " {:>5.1} MB {:>4.1}",
                    head_bytes as f64 / 1e6,
                    gbs(head_bytes, t_head)
                );
                println!("{line}   (MB of weights, GB/s; experts: an upper bound of the bytes)");
            }
            totals.push((
                rows,
                count('M') as f64 * m
                    + count('*') as f64 * a
                    + count('E') as f64 * e
                    + t_head
                    + t_embed,
            ));
        }
        println!(
            "compute of a whole pass of the real model's pattern (23 Mamba-2, 6 attention, 23 experts + head + embeddings, no exchange): {}",
            totals
                .iter()
                .map(|(r, t)| format!("{r} rows {t:.1} ms"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!();
    }
    // keep the unused imports honest: the wire and the links are the exchange, left out here
    let _ = (Wire::F16, channel_links(1));
    Ok(())
}
