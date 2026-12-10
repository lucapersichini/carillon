// PERF-276 probe: apply qwen36-linear-heads.diff, append this to crates/mesh-engine/src/qwen36.rs to run, then remove. P276_ROWS, P276_TRIES (9),
// P276_THREADS (2), P276_LAYERS (6), P276_WORK (256 rows of passes a reading).
// cargo test --release -p mesh-engine --lib p276_linear -- --ignored --nocapture
#[cfg(test)]
mod p276_linear {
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

    /// A linear-attention layer: of a node of 16 (`heads` 1: one key head with two value heads) or of the whole model (16).
    fn config(key_heads: usize) -> Qwen36Config {
        Qwen36Config { vocab: 16, hidden: 2048, blocks: vec![Block::Linear; 40], heads: 1, kv_heads: 1, head_dim: 256, rotary_dim: 64, rope_theta: 1e7, key_heads, value_heads: 2 * key_heads, key_dim: 128, value_dim: 128, conv_kernel: 4, experts: 4, top_k: 2, width: 32, shared_width: 32, eps: 1e-6 }
    }

    fn layer(cfg: &Qwen36Config, seed: u64) -> Layer {
        let (h, e, w, vw, channels) = (cfg.hidden, cfg.experts, cfg.width, cfg.value_width(), cfg.conv_channels());
        let words = |n: usize, k: u64| noise(n, seed * 100 + k).iter().map(|&v| bf16_round(v * 0.02)).collect::<Vec<u16>>();
        let small = |n: usize, k: u64| noise(n, seed * 100 + k).iter().map(|v| v * 0.3).collect::<Vec<f32>>();
        let weights = Qwen36Layer {
            norm: small(h, 1),
            mixer: MixerWeights::Linear(LinearWeights { in_qkv: words(channels * h, 2), in_z: words(vw * h, 3), in_a: words(cfg.value_heads * h, 4), in_b: words(cfg.value_heads * h, 5), conv: small(channels * cfg.conv_kernel, 6), a_log: small(cfg.value_heads, 7), dt_bias: small(cfg.value_heads, 8), out_norm: small(cfg.value_dim, 9), out: words(h * vw, 10) }),
            experts_norm: small(h, 11),
            experts: ExpertsWeights { router: words(e * h, 12), gate_up: words(e * 2 * w * h, 13), down: words(e * h * w, 14), shared_gate: words(w * h, 15), shared_up: words(w * h, 16), shared_down: words(h * w, 17), shared_scalar: small(h, 18) },
        };
        let mut layer = Layer::build(cfg, 0, &weights).expect("a layer");
        layer.convert_to_integers(cfg, IntParts::BASE).expect("integers");
        layer
    }

    // the code before, copied: the delta rule in three passes over the state, a row at a time, the key heads side by side
    #[inline(always)]
    fn old_delta_body(state: &mut [f32], (k, q, v): (&[f32], &[f32], &[f32]), (beta, decay): (f32, f32), memory: &mut [f32], out: &mut [f32]) {
        let n = v.len();
        state.iter_mut().for_each(|s| *s *= decay);
        memory.fill(0.);
        for (row, &km) in state.chunks_exact(n).zip(k) {
            for (m, &s) in memory.iter_mut().zip(row) {
                *m += s * km;
            }
        }
        for (m, &v) in memory.iter_mut().zip(v) {
            *m = (v - *m) * beta;
        }
        out.fill(0.);
        for (row, (&km, &qm)) in state.chunks_exact_mut(n).zip(k.iter().zip(q)) {
            for ((s, &m), o) in row.iter_mut().zip(memory.iter()).zip(out.iter_mut()) {
                *s += km * m;
                *o += *s * qm;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn old_delta_avx2(state: &mut [f32], kqv: (&[f32], &[f32], &[f32]), rates: (f32, f32), memory: &mut [f32], out: &mut [f32]) {
        old_delta_body(state, kqv, rates, memory, out);
    }

    fn old_linear_head(cfg: &Qwen36Config, g: usize, (input, z, rate): (&[f32], &[f32], &[f32]), (conv, past): (&[f32], &[f32]), (a_log, dt_bias, out_norm): (&[f32], &[f32], &[f32]), state: &mut [f32], read: &mut [f32]) {
        let (channels, kw, kd, vd, taps, ratio) = (cfg.conv_channels(), cfg.key_width(), cfg.key_dim, cfg.value_dim, cfg.conv_kernel, cfg.value_heads / cfg.key_heads);
        let convolved = |c: usize| {
            let weights = &conv[c * taps..(c + 1) * taps];
            let mut sum = 0_f32;
            for i in 0..taps - 1 {
                sum += weights[i] * past[i * channels + c];
            }
            sum += weights[taps - 1] * input[c];
            silu(sum)
        };
        let mut query: Vec<f32> = (g * kd..(g + 1) * kd).map(convolved).collect();
        let mut key: Vec<f32> = (kw + g * kd..kw + (g + 1) * kd).map(convolved).collect();
        let values: Vec<f32> = (2 * kw + g * ratio * vd..2 * kw + (g + 1) * ratio * vd).map(convolved).collect();
        for head in [&mut query, &mut key] {
            let scale = 1. / (head.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            head.iter_mut().for_each(|v| *v *= scale);
        }
        let query_scale = 1. / (kd as f32).sqrt();
        query.iter_mut().for_each(|v| *v *= query_scale);
        let mut memory = vec![0_f32; vd];
        for t in 0..ratio {
            let j = g * ratio + t;
            let beta = sigmoid(rate[cfg.value_heads + j]);
            let decay = (-a_log[j].exp() * softplus(rate[j] + dt_bias[j])).exp();
            let o = &mut read[t * vd..(t + 1) * vd];
            // SAFETY: the laptop this runs on has AVX2.
            unsafe { old_delta_avx2(&mut state[t * kd * vd..(t + 1) * kd * vd], (&key, &query, &values[t * vd..(t + 1) * vd]), (beta, decay), &mut memory, o) };
            let mean = o.iter().map(|v| v * v).sum::<f32>() / vd as f32;
            let scale = 1. / (mean + cfg.eps).sqrt();
            let gate = &z[j * vd..(j + 1) * vd];
            for n in 0..vd {
                o[n] = out_norm[n] * (o[n] * scale) * silu(gate[n]);
            }
        }
    }

    fn old_mix(layer: &mut Layer, cfg: &Qwen36Config, x: &[f32], rows: usize, threads: usize) -> Vec<f32> {
        let h = cfg.hidden;
        let Mixer::Linear { inputs, decays, conv, a_log, dt_bias, out_norm, out, history, state } = &mut layer.mixer else { panic!("linear") };
        let (channels, vw, kd, vd) = (cfg.conv_channels(), cfg.value_width(), cfg.key_dim, cfg.value_dim);
        let (taps, ratio) = (cfg.conv_kernel, cfg.value_heads / cfg.key_heads);
        let width = channels + vw;
        let projected = inputs.project_rows(h, width, x, rows, threads).expect("in");
        let rates = project_words(decays, h, 2 * cfg.value_heads, x, rows, 1);
        let mut context = vec![0_f32; rows * vw];
        let heads = cfg.value_heads;
        for r in 0..rows {
            let (input, z) = projected[r * width..(r + 1) * width].split_at(channels);
            let rate = &rates[r * 2 * heads..(r + 1) * 2 * heads];
            let parts: Vec<Mutex<(&mut [f32], &mut [f32])>> = state.chunks_exact_mut(ratio * kd * vd).zip(context[r * vw..(r + 1) * vw].chunks_exact_mut(ratio * vd)).map(Mutex::new).collect();
            let past: &[f32] = history;
            each(cfg.key_heads, threads, &|g| {
                let mut part = parts[g].lock().expect("a head's part");
                let (state, read) = &mut *part;
                old_linear_head(cfg, g, (input, z, rate), (conv, past), (a_log, dt_bias, out_norm), state, read);
            });
            drop(parts);
            if taps > 1 {
                history.copy_within(channels.., 0);
                let last = (taps - 2) * channels;
                history[last..].copy_from_slice(input);
            }
        }
        out.project_rows(vw, h, &context, rows, threads).expect("out")
    }

    fn kept(layer: &Layer) -> Vec<u32> {
        let Mixer::Linear { history, state, .. } = &layer.mixer else { panic!("linear") };
        history.iter().chain(state).map(|v| v.to_bits()).collect()
    }

    #[test]
    #[ignore = "a measurement"]
    fn p276_linear() {
        let number = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (threads, tries, count) = (number("P276_THREADS", 2), number("P276_TRIES", 9), number("P276_LAYERS", 6));
        // the same bits, pass after pass, on a node's share and on the whole model's heads
        for key_heads in [1_usize, 16] {
            let cfg = config(key_heads);
            let h = cfg.hidden;
            for threads in [1_usize, 2, 4] {
                let (mut old, mut new) = (layer(&cfg, 3), layer(&cfg, 3));
                for (pass, rows) in [1_usize, 3, 17, 70, 2, 1, 40, 5].into_iter().enumerate() {
                    let x = noise(rows * h, 50 + pass as u64);
                    let a = old_mix(&mut old, &cfg, &x, rows, threads);
                    let b = new.mix(&cfg, &x, rows, 0, threads, 1).expect("mix");
                    assert!(a.iter().map(|v| v.to_bits()).eq(b.iter().map(|v| v.to_bits())), "{key_heads} heads, {threads} threads, pass {pass} of {rows}: other bits");
                    assert!(kept(&old) == kept(&new), "{key_heads} heads, {threads} threads, pass {pass}: another state");
                }
            }
            println!("{key_heads} key heads: the same bits and the same state over 8 passes, 1, 2 and 4 threads");
        }
        let cfg = config(1);
        let h = cfg.hidden;
        let mut old: Vec<Layer> = (0..count as u64).map(|i| layer(&cfg, i + 1)).collect();
        let mut new: Vec<Layer> = (0..count as u64).map(|i| layer(&cfg, i + 1)).collect();
        let wanted: Vec<usize> = std::env::var("P276_ROWS").map_or(vec![1, 8, 64, 512], |v| v.split(',').map(|n| n.parse().unwrap()).collect());
        for &rows in &wanted {
            let x = noise(rows * h, 5);
            let passes = (number("P276_WORK", 256) / rows).max(1);
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for attempt in 0..tries {
                for which in if attempt % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let started = Instant::now();
                    for _ in 0..passes {
                        for i in 0..count {
                            let out = if which == 0 { old_mix(&mut old[i], &cfg, &x, rows, threads) } else { new[i].mix(&cfg, &x, rows, 0, threads, 1).expect("mix") };
                            std::hint::black_box(&out);
                        }
                    }
                    // ms a row for the model's 30 linear layers
                    let ms = started.elapsed().as_secs_f64() * 1e3 / (passes * rows * count) as f64 * 30.;
                    if which == 0 { before.push(ms) } else { after.push(ms) }
                }
            }
            before.sort_by(f64::total_cmp);
            after.sort_by(f64::total_cmp);
            let mid = |v: &[f64]| v[v.len() / 2];
            println!("a node's share, {rows} rows together, {threads} threads: {:.3} -> {:.3} ms a row for 30 linear layers ({:.2} times); before {before:.3?} after {after:.3?}", mid(&before), mid(&after), mid(&before) / mid(&after));
        }
    }
}
