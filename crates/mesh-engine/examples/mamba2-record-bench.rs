//! Development-only (the cost of a row, PERF-218): what keeping the Mamba-2 states for a rollback costs. 23 Mamba-2 shares of one node of 16 at the real widths (4 heads of 64, state 128, hidden 2688, the projections as 6-bit integer matrices, the base),
//! one thread, a pass of R rows through all 23 (as a layer after layer pass does), with the states kept (`set_record(true)`) and without, and the rollback to the first row: the best of many repetitions, in microseconds a pass. In the cloud keeping the
//! states cost about 2 ms a row (PERF-218), 23 copies of a 137 KB state a row cost a few tenths of that.
//!
//!     cargo run --release -p mesh-engine --example mamba2-record-bench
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

fn main() {
    let cfg = Mamba2ShardConfig {
        hidden: 2688,
        heads: 4,
        head_dim: 64,
        state: 128,
        kernel: 4,
    };
    let (h, inner, ch) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
    let words = |v: Vec<f32>| -> Vec<u16> {
        v.iter()
            .map(|x| ((x * 0.05).to_bits() >> 16) as u16)
            .collect()
    };
    let mut shares: Vec<Mamba2Shard> = (0..23)
        .map(|layer| {
            let salt = 10 * layer as u64;
            let w = Mamba2ShardWeights {
                in_proj: words(noise(cfg.in_rows() * h, salt)).into(),
                out_proj: words(noise(h * inner, salt + 1)).into(),
                conv_w: noise(ch * cfg.kernel, salt + 2),
                conv_b: noise(ch, salt + 3),
                dt_bias: noise(cfg.heads, salt + 4),
                a_log: noise(cfg.heads, salt + 5).iter().map(|v| v + 1.).collect(),
                d: noise(cfg.heads, salt + 6),
                norm: noise(inner, salt + 7).iter().map(|v| v + 1.).collect(),
                pre_norm: noise(h, salt + 8).iter().map(|v| v + 1.).collect(),
            };
            Mamba2Shard::new(cfg, w)
                .expect("share")
                .with_int_projections_bits(6)
                .expect("integer")
        })
        .collect();
    println!(
        "{:>5} {:>14} {:>14} {:>14} {:>16}   (us a pass of 23 layers, one thread, best of many)",
        "rows", "no states", "states kept", "difference", "rollback to 1"
    );
    for rows in [1_usize, 2, 3, 4, 6, 8] {
        let x = noise(rows * h, 99);
        let mut out = vec![0_f32; rows * h];
        let mut best = [f64::MAX; 3];
        for round in 0..60 {
            for (arm, record) in [false, true].into_iter().enumerate() {
                for s in shares.iter_mut() {
                    s.set_record(record);
                }
                let t = Instant::now();
                for s in shares.iter_mut() {
                    s.step(&x, rows, 1, &mut out).expect("step");
                }
                let spent = t.elapsed().as_secs_f64() * 1e6;
                if round >= 5 {
                    best[arm] = best[arm].min(spent);
                }
                if record {
                    let t = Instant::now();
                    for s in shares.iter_mut() {
                        s.rollback(1).expect("rollback");
                    }
                    if round >= 5 {
                        best[2] = best[2].min(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
            }
        }
        println!(
            "{rows:>5} {:>14.0} {:>14.0} {:>14.0} {:>16.0}",
            best[0],
            best[1],
            best[1] - best[0],
            if rows > 1 { best[2] } else { 0. }
        );
    }
}
