//! What it costs a node to give the Mamba-2 gated norm its whole group (ADR 0102, finding 1): the real model norms a GROUP of 8 heads (512 values), and with 16 owners two owners share a group.
//! Three shares at the real widths (hidden 2688, head dim 64, state 128, kernel 4), one layer's step each, the base's integer weights (Mamba-2 at 6 bits) and BF16:
//!   half   4 heads, the norm over its own 256 values (what the synthetic ring has had: WRONG for the model, the cheapest)
//!   dup    8 heads computed, the 4 owned heads projected (the norm over the whole group: right; no message between the two owners)
//!   full   8 heads computed and projected (a node that holds the whole group, the single-process model's share)
//! Each variant runs in interleaved batches, warm (the weights stay in the cache) and cold (a sweep of 64 MB before each step, as a layer's weights are when the pass comes back to them), median of the batches.
//! `cargo run --release -p mesh-engine --example mamba-group-bench`   (MAMBA_BENCH_THREADS=2, MAMBA_BENCH_ROUNDS=9)
use mesh_engine::mamba2::{Mamba2Shard, Mamba2ShardConfig, Mamba2ShardWeights};
use std::time::Instant;

fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn bf16s(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn weights(cfg: Mamba2ShardConfig, seed: u64) -> Mamba2ShardWeights {
    let (h, i, c) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
    let scaled = |n: usize, s: u64, k: f32, shift: f32| -> Vec<f32> {
        noise(n, seed + s).iter().map(|v| v * k + shift).collect()
    };
    Mamba2ShardWeights {
        in_proj: bf16s(&scaled(cfg.in_rows() * h, 1, 0.1, 0.)).into(),
        out_proj: bf16s(&scaled(h * i, 2, 0.1, 0.)).into(),
        conv_w: scaled(c * cfg.kernel, 3, 1., 0.2),
        conv_b: scaled(c, 4, 0.2, 0.),
        dt_bias: scaled(cfg.heads, 5, 0.5, 0.2),
        a_log: scaled(cfg.heads, 6, 1., 0.3),
        d: scaled(cfg.heads, 7, 0.5, 1.),
        norm: scaled(i, 8, 0.2, 1.),
        pre_norm: scaled(h, 9, 0.2, 1.),
    }
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn build(kind: &str, integer: bool) -> Mamba2Shard {
    let heads = if kind == "half" { 4 } else { 8 };
    let cfg = Mamba2ShardConfig {
        hidden: 2688,
        heads,
        head_dim: 64,
        state: 128,
        kernel: 4,
    };
    let mut shard = Mamba2Shard::new(cfg, weights(cfg, 1)).unwrap();
    if kind == "dup" {
        shard = shard.with_owned_heads(0, 4).unwrap();
    }
    if integer {
        shard = shard.with_int_projections_bits(6).unwrap();
    }
    shard
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() {
    let (threads, rounds, calls) = (
        env("MAMBA_BENCH_THREADS", 2),
        env("MAMBA_BENCH_ROUNDS", 9),
        env("MAMBA_BENCH_CALLS", 12),
    );
    let mut sweep = vec![1_u8; 64 << 20];
    let mut sink = 0_u64;
    println!(
        "one Mamba-2 layer's step, ms (median of {rounds} interleaved batches of {calls} steps), {threads} threads"
    );
    println!(
        "{:<8} {:<6} {:>4} {:>10} {:>10} {:>12}",
        "weights", "share", "rows", "warm", "cold", "bytes (MB)"
    );
    for integer in [true, false] {
        for rows in [1_usize, 6] {
            let kinds = ["half", "dup", "full"];
            let mut shards: Vec<Mamba2Shard> = kinds.iter().map(|k| build(k, integer)).collect();
            let hidden = 2688;
            let x = noise(rows * hidden, 5);
            let mut out = vec![0_f32; rows * hidden];
            let (mut warm, mut cold) = (vec![Vec::new(); 3], vec![Vec::new(); 3]);
            for _ in 0..rounds + 1 {
                for (k, shard) in shards.iter_mut().enumerate() {
                    shard.step(&x, rows, threads, &mut out).unwrap();
                    let t = Instant::now();
                    for _ in 0..calls {
                        shard.step(&x, rows, threads, &mut out).unwrap();
                    }
                    warm[k].push(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
                    let mut total = 0.0;
                    for _ in 0..calls {
                        for b in sweep.iter_mut().step_by(64) {
                            *b = b.wrapping_add(1);
                            sink += u64::from(*b);
                        }
                        let t = Instant::now();
                        shard.step(&x, rows, threads, &mut out).unwrap();
                        total += t.elapsed().as_secs_f64();
                    }
                    cold[k].push(total * 1e3 / calls as f64);
                }
            }
            for (k, kind) in kinds.iter().enumerate() {
                // the first batch is the warm-up
                println!(
                    "{:<8} {:<6} {:>4} {:>10.3} {:>10.3} {:>12.1}",
                    if integer { "int 6bit" } else { "BF16" },
                    kind,
                    rows,
                    median(warm[k][1..].to_vec()),
                    median(cold[k][1..].to_vec()),
                    shards[k].weight_bytes() as f64 / 1e6
                );
            }
        }
    }
    println!("(sink {sink})");
}
