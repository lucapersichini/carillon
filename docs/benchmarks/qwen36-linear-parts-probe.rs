// PERF-276 probe (where a linear layer's time goes): append to crates/mesh-engine/src/qwen36.rs as of commit 9bd8f3d, run, remove.
// cargo test --release -p mesh-engine --lib p276_parts -- --ignored --nocapture
#[cfg(test)]
mod p276_parts {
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

    /// Where a linear layer's time goes on a node of 16, in passes of 512 rows. Temporary.
    #[test]
    #[ignore = "a measurement"]
    fn p276_parts() {
        let number = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (rows, threads, tries, count) = (number("P276_ROWS", 512), number("P276_THREADS", 2), number("P276_TRIES", 5), number("P276_LAYERS", 6));
        let cfg = Qwen36Config { vocab: 16, hidden: 2048, blocks: vec![Block::Linear; 40], heads: 1, kv_heads: 1, head_dim: 256, rotary_dim: 64, rope_theta: 1e7, key_heads: 1, value_heads: 2, key_dim: 128, value_dim: 128, conv_kernel: 4, experts: 4, top_k: 2, width: 32, shared_width: 32, eps: 1e-6 };
        let (h, e, w, vw, channels) = (cfg.hidden, cfg.experts, cfg.width, cfg.value_width(), cfg.conv_channels());
        let words = |n: usize, seed: u64| noise(n, seed).iter().map(|&v| bf16_round(v * 0.02)).collect::<Vec<u16>>();
        let small = |n: usize, seed: u64| noise(n, seed).iter().map(|v| v * 0.1).collect::<Vec<f32>>();
        let mut layers: Vec<Layer> = (0..count as u64)
            .map(|i| {
                let s = |k: u64| i * 100 + k;
                let weights = Qwen36Layer {
                    norm: small(h, s(1)),
                    mixer: MixerWeights::Linear(LinearWeights { in_qkv: words(channels * h, s(2)), in_z: words(vw * h, s(3)), in_a: words(cfg.value_heads * h, s(4)), in_b: words(cfg.value_heads * h, s(5)), conv: small(channels * cfg.conv_kernel, s(6)), a_log: small(cfg.value_heads, s(7)), dt_bias: small(cfg.value_heads, s(8)), out_norm: small(cfg.value_dim, s(9)), out: words(h * vw, s(10)) }),
                    experts_norm: small(h, s(11)),
                    experts: ExpertsWeights { router: words(e * h, s(12)), gate_up: words(e * 2 * w * h, s(13)), down: words(e * h * w, s(14)), shared_gate: words(w * h, s(15)), shared_up: words(w * h, s(16)), shared_down: words(h * w, s(17)), shared_scalar: small(h, s(18)) },
                };
                let mut layer = Layer::build(&cfg, 0, &weights).expect("a layer");
                layer.convert_to_integers(&cfg, IntParts::BASE).expect("integers");
                layer
            })
            .collect();
        let x = noise(rows * h, 5);
        for attempt in 0..tries {
            let mut totals = [0_f64; 6];
            for layer in &mut layers {
                let Mixer::Linear { inputs, decays, conv, a_log, dt_bias, out_norm, out, history, state } = &mut layer.mixer else { panic!("linear") };
                let width = channels + vw;
                let started = Instant::now();
                let projected = inputs.project_rows(h, width, &x, rows, threads).expect("in");
                totals[0] += started.elapsed().as_secs_f64();
                let started = Instant::now();
                let rates = project_words(decays, h, 2 * cfg.value_heads, &x, rows, 1);
                totals[1] += started.elapsed().as_secs_f64();
                let mut context = vec![0_f32; rows * vw];
                let heads = cfg.value_heads;
                let started = Instant::now();
                for r in 0..rows {
                    let (input, z) = projected[r * width..(r + 1) * width].split_at(channels);
                    let rate = &rates[r * 2 * heads..(r + 1) * 2 * heads];
                    let past: &[f32] = history;
                    linear_head(&cfg, 0, (input, z, rate), (conv, past), (a_log, dt_bias, out_norm), state, &mut context[r * vw..(r + 1) * vw]);
                    history.copy_within(channels.., 0);
                    let last = (cfg.conv_kernel - 2) * channels;
                    history[last..].copy_from_slice(input);
                }
                totals[2] += started.elapsed().as_secs_f64();
                // the delta rule alone, on the same state
                let (k, q, v) = (noise(cfg.key_dim, 6), noise(cfg.key_dim, 7), noise(cfg.value_dim, 8));
                let (mut memory, mut o) = (vec![0_f32; cfg.value_dim], vec![0_f32; cfg.value_dim]);
                let mut scratch = state.clone();
                let started = Instant::now();
                for _ in 0..rows {
                    for t in 0..heads {
                        delta_step(&mut scratch[t * cfg.key_dim * cfg.value_dim..(t + 1) * cfg.key_dim * cfg.value_dim], (&k, &q, &v), (0.5, 0.99), &mut memory, &mut o);
                        std::hint::black_box(&o);
                    }
                }
                totals[3] += started.elapsed().as_secs_f64();
                // the silu of the convolution and of the gate alone
                let values = noise(channels + vw, 9);
                let started = Instant::now();
                for _ in 0..rows {
                    let sum: f32 = values.iter().map(|&v| silu(std::hint::black_box(v))).sum();
                    std::hint::black_box(sum);
                }
                totals[4] += started.elapsed().as_secs_f64();
                let started = Instant::now();
                std::hint::black_box(out.project_rows(vw, h, &context, rows, threads).expect("out"));
                totals[5] += started.elapsed().as_secs_f64();
            }
            // ms a row for the model's 30 linear layers
            let ms = totals.map(|t| t * 1e3 / (rows * count) as f64 * 30.);
            println!("try {attempt}, {rows} rows, {threads} threads, ms a row for 30 linear layers: in {:.3}, decays {:.3}, the rows' loop {:.3} (of which the delta rule {:.3}, the silus {:.3}), out {:.3}; in + loop + out + decays {:.3}", ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[0] + ms[1] + ms[2] + ms[5]);
        }
    }
}
