// PERF-275 probe: appended to crates/mesh-engine/src/qwen36.rs to run, then removed. P275_ROWS, P275_TRIES (3),
// P275_THREADS (2), P275_LAYERS (4), P275_WORK (64 rows of passes a reading), P275_EXACT (1: the BF16 experts too).
// cargo test --release -p mesh-engine --lib p275_experts -- --ignored --nocapture
#[cfg(test)]
mod p275_experts {
    use super::*;
    use std::time::Instant;

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1_u64 << 24) as f32) * 2. - 1.
            })
            .collect()
    }

    fn words(len: usize, seed: u64, scale: f32) -> Vec<u16> {
        noise(len, seed).iter().map(|&v| bf16_round(v * scale)).collect()
    }

    /// A node of 16's share of a linear-attention layer of Qwen3.6-35B-A3B: 256 experts of 32 neurons, a shared one of 32, a hidden width of 2048.
    fn config() -> Qwen36Config {
        Qwen36Config { vocab: 16, hidden: 2048, blocks: vec![Block::Linear; 40], heads: 1, kv_heads: 1, head_dim: 256, rotary_dim: 64, rope_theta: 1e7, key_heads: 1, value_heads: 2, key_dim: 128, value_dim: 128, conv_kernel: 4, experts: 256, top_k: 8, width: 32, shared_width: 32, eps: 1e-6 }
    }

    fn layer(cfg: &Qwen36Config, seed: u64, integer: bool) -> Layer {
        let (h, e, w) = (cfg.hidden, cfg.experts, cfg.width);
        let (channels, vw) = (cfg.conv_channels(), cfg.value_width());
        let m = |n: usize, s: u64| words(n, seed * 100 + s, 0.02);
        let f = |n: usize, s: u64| noise(n, seed * 100 + s).iter().map(|v| v * 0.02).collect::<Vec<_>>();
        let weights = Qwen36Layer {
            norm: f(h, 1),
            mixer: MixerWeights::Linear(LinearWeights { in_qkv: m(channels * h, 2), in_z: m(vw * h, 3), in_a: m(cfg.value_heads * h, 4), in_b: m(cfg.value_heads * h, 5), conv: f(channels * cfg.conv_kernel, 6), a_log: f(cfg.value_heads, 7), dt_bias: f(cfg.value_heads, 8), out_norm: f(cfg.value_dim, 9), out: m(h * vw, 10) }),
            experts_norm: f(h, 11),
            experts: ExpertsWeights { router: m(e * h, 12), gate_up: m(e * 2 * w * h, 13), down: m(e * h * w, 14), shared_gate: m(cfg.shared_width * h, 15), shared_up: m(cfg.shared_width * h, 16), shared_down: m(h * cfg.shared_width, 17), shared_scalar: f(h, 18) },
        };
        let mut layer = Layer::build(cfg, 0, &weights).expect("a layer");
        if integer {
            layer.convert_to_integers(cfg, IntParts::BASE).expect("integers");
            layer.more_integers(cfg, true, true).expect("more integers");
        }
        layer
    }

    /// The experts as before: a row after the other, each expert's weights met by one row (a copy of that code).
    fn before(layer: &Layer, cfg: &Qwen36Config, x: &[f32], rows: usize, threads: usize) -> Vec<f32> {
        fn one(gate_up: &Matrix, down: &Down, x: &[f32], rounded: Option<&IntInput>, scale: f32, out: &mut [f32]) {
            let (h, avx2) = (x.len(), has_avx2());
            let width = match down {
                Down::Rows(rows) => rows.len() / h,
                Down::Int(m) => m.cols(),
            };
            let projected = match gate_up {
                Matrix::Words(w) => project(w, h, 2 * width, x, 1, 1),
                Matrix::Int(m) => {
                    let mut values = vec![0_f32; 2 * width];
                    m.project(IntKernel::best(), &[rounded.expect("rounded")], &mut values).expect("projected");
                    values
                }
            };
            let activation = |n: usize| scale * (silu(projected[n]) * projected[width + n]);
            match down {
                Down::Rows(down) => {
                    for first in (0..width).step_by(4) {
                        let count = (width - first).min(4);
                        let mut rows: [&[u16]; 4] = [&[]; 4];
                        let mut weights = [0_f32; 4];
                        for k in 0..count {
                            rows[k] = &down[(first + k) * h..(first + k + 1) * h];
                            weights[k] = activation(first + k);
                        }
                        axpy_multi(out, &rows[..count], &weights[..count], avx2);
                    }
                }
                Down::Int(m) => {
                    let neurons: Vec<f32> = (0..width).map(activation).collect();
                    m.project(IntKernel::best(), &[&IntInput::of(&neurons).expect("neurons")], out).expect("down");
                }
            }
        }
        let h = cfg.hidden;
        let mut partial = vec![0_f32; rows * h];
        let logits = layer.router.project_rows(h, cfg.experts, x, rows, threads).expect("router");
        let no_bias = vec![0_f32; cfg.experts];
        for r in 0..rows {
            let x = &x[r * h..(r + 1) * h];
            let out = &mut partial[r * h..(r + 1) * h];
            let logits = &logits[r * cfg.experts..(r + 1) * cfg.experts];
            let order = top_experts(logits, &no_bias, cfg.top_k);
            let picked = &order[..cfg.top_k];
            let largest = logits[picked[0]];
            let shares: Vec<f32> = picked.iter().map(|&i| (logits[i] - largest).exp()).collect();
            let total: f32 = shares.iter().sum();
            let integer = matches!(layer.shared.0, Matrix::Int(_)) || layer.experts.iter().any(|(g, _)| matches!(g, Matrix::Int(_)));
            let rounded = if integer { Some(IntInput::of(x).expect("rounded")) } else { None };
            let scalar = sigmoid(layer.shared_scalar.iter().zip(x).map(|(a, b)| a * b).sum());
            let mut jobs: Vec<(Matrix, Down, f32)> = Vec::with_capacity(cfg.top_k + 1);
            for (&i, share) in picked.iter().zip(&shares) {
                jobs.push((layer.experts[i].0.clone(), layer.experts[i].1.clone(), share / total));
            }
            jobs.push((layer.shared.0.clone(), layer.shared.1.clone(), scalar));
            let count = jobs.len();
            let (jobs, x, rounded) = (Arc::new(jobs), Arc::<[f32]>::from(x), Arc::new(rounded));
            let sums: Vec<Vec<f32>> = crate::pool::run_stealing(
                threads,
                count.div_ceil(threads),
                Arc::new(move |j: usize| {
                    let mut sum = vec![0_f32; if j < count { x.len() } else { 0 }];
                    if let Some((gate_up, down, weight)) = jobs.get(j) {
                        one(gate_up, down, &x, rounded.as_ref().as_ref(), *weight, &mut sum);
                    }
                    sum
                }),
            );
            for sum in sums {
                for (o, v) in out.iter_mut().zip(&sum) {
                    *o += v;
                }
            }
        }
        partial
    }

    #[test]
    #[ignore = "a measurement"]
    fn p275_experts() {
        let number = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (threads, count, tries) = (number("P275_THREADS", 2), number("P275_LAYERS", 4), number("P275_TRIES", 3));
        let cfg = config();
        let h = cfg.hidden;
        let wanted: Vec<usize> = std::env::var("P275_ROWS").map_or(vec![1, 2, 8, 64, 512, 1024], |v| v.split(',').map(|n| n.parse().unwrap()).collect());
        for integer in [true, false].into_iter().filter(|&i| i || number("P275_EXACT", 1) == 1) {
            let layers: Vec<Layer> = (0..count).map(|i| layer(&cfg, i as u64 + 1, integer)).collect();
            let name = if integer { "integer (the program's default)" } else { "BF16 (--exact)" };
            for &rows in &wanted {
                let x = noise(rows * h, 5);
                // enough passes that a short one is not lost in the clock
                let passes = (number("P275_WORK", 64) / rows).max(1);
                let (mut old, mut new) = (Vec::new(), Vec::new());
                for attempt in 0..tries {
                    let mut got = Vec::new();
                    for which in if attempt % 2 == 0 { [0, 1] } else { [1, 0] } {
                        let started = Instant::now();
                        for _ in 0..passes {
                            for layer in &layers {
                                let sums = if which == 0 { before(layer, &cfg, &x, rows, threads) } else { layer.experts_partial(&cfg, &x, rows, threads).expect("experts").0 };
                                got.push((which, sums));
                            }
                        }
                        // ms a row for the model's 40 layers
                        let ms = started.elapsed().as_secs_f64() * 1e3 / (passes * rows * count) as f64 * 40.;
                        if which == 0 { old.push(ms) } else { new.push(ms) }
                    }
                    let of = |which| got.iter().filter(|g| g.0 == which).flat_map(|g| g.1.iter().map(|v| v.to_bits())).collect::<Vec<u32>>();
                    assert!(of(0) == of(1), "{name}, {rows} rows: not the same bits");
                }
                old.sort_by(f64::total_cmp);
                new.sort_by(f64::total_cmp);
                let mid = |v: &[f64]| v[v.len() / 2];
                println!("{name}, {rows} rows together, {threads} threads: {:.3} -> {:.3} ms a row for 40 layers ({:.2} times), the same bits; all readings before {old:.3?} after {new:.3?}", mid(&old), mid(&new), mid(&old) / mid(&new));
            }
        }
    }
}
