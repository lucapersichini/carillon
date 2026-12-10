// PERF-277 probe: appended to crates/mesh-engine/src/qwen36.rs to run, then removed. The WHOLE attention (below the
// split's length) of a node of 16, ten layers, float32 against 8-bit cache, writing (1 row) and reading (128 rows).
// cargo test --release -p mesh-engine --lib p277_whole -- --ignored --nocapture   (P277_TRIES 9, P277_THREADS 2)
#[cfg(test)]
mod p277_whole {
    use super::*;
    use std::time::Instant;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed * 2 + 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
            })
            .collect()
    }

    #[test]
    #[ignore = "a measurement"]
    fn p277_whole() {
        let number = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (threads, tries) = (number("P277_THREADS", 2), number("P277_TRIES", 9));
        let (h, hd) = (2048, 256);
        let words = |n: usize, seed: u64| noise(n, seed).iter().map(|&x| bf16_round(x * 0.02)).collect::<Vec<u16>>();
        let cfg = Qwen36Config { vocab: 16, hidden: h, blocks: vec![Block::Full], heads: 1, kv_heads: 1, head_dim: hd, rotary_dim: 64, rope_theta: 1e7, key_heads: 1, value_heads: 1, key_dim: 1, value_dim: 1, conv_kernel: 2, experts: 1, top_k: 1, width: 1, shared_width: 1, eps: 1e-6 };
        let layer = || {
            let full = FullWeights { q: words(2 * hd * h, 1), k: words(hd * h, 2), v: words(hd * h, 3), o: words(h * hd, 4), q_norm: vec![0.; hd], k_norm: vec![0.; hd] };
            let experts = ExpertsWeights { router: words(h, 5), gate_up: words(2 * h, 6), down: words(h, 7), shared_gate: words(h, 8), shared_up: words(h, 9), shared_down: words(h, 10), shared_scalar: vec![0.; h] };
            let weights = Qwen36Layer { norm: vec![0.; h], mixer: MixerWeights::Full(full), experts_norm: vec![0.; h], experts };
            let mut layer = Layer::build(&cfg, 0, &weights).expect("a layer");
            layer.convert_to_integers(&cfg, IntParts::BASE).expect("integers");
            layer
        };
        let mut layers: Vec<Layer> = (0..10).map(|_| layer()).collect();
        let fill = |layers: &mut Vec<Layer>, kind: CacheKind, positions: usize| {
            for (i, layer) in layers.iter_mut().enumerate() {
                let Mixer::Full { keys, values, .. } = &mut layer.mixer else { unreachable!() };
                let block = noise(1 << 16, 30 + i as u64);
                let numbers: Vec<f32> = block.iter().cycle().take(positions * hd).copied().collect();
                (*keys, *values) = (Kept::empty(kind, hd), Kept::empty(kind, hd));
                keys.extend(&numbers);
                values.extend(&numbers);
            }
        };
        for positions in [256_usize, 1024, 4096, 8000] {
            for rows in [1_usize, 128] {
                let x = noise(rows * h, 20);
                let passes = if rows == 1 { 16 } else { 1 };
                let mut took = [Vec::new(), Vec::new()];
                for attempt in 0..tries {
                    for which in if attempt % 2 == 0 { [0, 1] } else { [1, 0] } {
                        fill(&mut layers, [CacheKind::F32, CacheKind::Int8][which], positions);
                        let started = Instant::now();
                        for _ in 0..passes {
                            for layer in &mut layers {
                                std::hint::black_box(layer.mix(&cfg, &x, rows, positions, threads, threads).expect("the attention"));
                                let Mixer::Full { keys, values, .. } = &mut layer.mixer else { unreachable!() };
                                keys.truncate(positions * hd);
                                values.truncate(positions * hd);
                            }
                        }
                        took[which].push(started.elapsed().as_secs_f64() * 1e3 / (passes * rows) as f64);
                    }
                }
                let spread = |all: &mut Vec<f64>| {
                    all.sort_by(f64::total_cmp);
                    (all[all.len() / 2], all[0], all[all.len() - 1])
                };
                let (f, i) = (spread(&mut took[0]), spread(&mut took[1]));
                println!("{positions:>5} positions, {rows:>3} rows: ten layers, ms a row: float32 {:.3} ({:.3}-{:.3}), int8 {:.3} ({:.3}-{:.3}); int8 over float32 {:.2}", f.0, f.1, f.2, i.0, i.1, i.2, i.0 / f.0);
            }
        }
    }
}
