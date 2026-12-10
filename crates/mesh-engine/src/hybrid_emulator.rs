//! One owner of the ring serving a SYNTHETIC hybrid Mamba-2 / squared-ReLU MoE model with the geometry of Nemotron 3 Nano (ADR 0100, PERF-176): an ignored test that runs the owner's work for a
//! decode step (or a pass of several rows) with the engine's own kernels on made-up weights, and times it with the optimizations switched on one after the other.
//!
//! What it is. The 52 layers of the pattern `MEMEM*...`: for a Mamba-2 layer the owner's share (4 of 64 heads, the group's B and C); for a MoE layer the experts the BUSIEST owner of that step has to
//! run (the 6 experts of every row are drawn at random from 128, an expert lives on owner `e % 16`, the owner emulated is the one with the most distinct experts, as the slowest owner sets a layer's
//! time) and its slice of the shared expert (232 of 3712 neurons); for an attention layer its 2 of 32 query heads over a cache of the owner's positions (BF16 projections, the engine's attention kernels
//! over an F32 cache); then its slice of the output head (8192 of 131072 rows). Weights are made up (their values do not change the bytes read), the input rows are noise with a positive mean so that
//! the squared-ReLU neurons are mostly zero as a trained model's are reported to be (the fraction is set by the mean of the input and reported as it is read).
//!
//! What it is not. No exchange, no router, no network: those are the hub's and the wire's and are not run here. The times are one thread on a laptop, in whatever state the laptop is in: only the
//! ratios between configurations timed in the same run are meaningful, and the sparsity is made up. The model is synthetic: nothing here says what the real model's activations are.
//!
//!     cargo test --release -p mesh-engine --lib -- hybrid_owner_emulator --ignored --nocapture
use crate::attend_group::{ROWS_TOGETHER, Scratch, attend_group, attend_group_rows};
use crate::hybrid_owner::*;
use crate::relu2::Relu2Expert;
use crate::rowkernels::project;
use std::time::Instant;

#[derive(Clone, Copy)]
struct Config {
    /// the zero neurons of the experts are skipped
    skip: bool,
    /// the rows of a pass go together through the attention (PERF-172) instead of one at a time
    rows_together: bool,
    /// positions the owner's attention reads
    positions: usize,
    /// the mean of the input rows: sets the fraction of zero neurons
    mean: f32,
    /// microseconds the owner waits after every layer for the exchange (the hub's aggregation, the router and the wire), in this laptop's time scale
    gap_us: f64,
    /// the owner uses the wait to bring the next layer's dense weights towards the cache
    prefetch: bool,
    /// copies of every expert in the ring (1: expert `e` only on owner `e % 16`); with more the pass assigns each distinct expert to the least loaded of its holders
    copies: usize,
    /// the experts of the rows are the real router's choices for consecutive tokens (the census of 2026-11-18), not independent draws
    real_routes: bool,
    /// every owner holds 1/16 of the neurons of every expert and runs its slice of each distinct expert of the pass (no copies, no imbalance; the partial outputs are summed at the hub, an exchange not run here)
    sliced: bool,
}

#[inline(always)]
fn prefetch_line(p: &u16) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch hint of an address of a live slice.
    unsafe {
        std::arch::x86_64::_mm_prefetch(
            p as *const u16 as *const i8,
            std::arch::x86_64::_MM_HINT_T0,
        );
    }
    let _ = p;
}
/// The owner's wait for the exchange: `gap_us` microseconds, used to prefetch the given regions (4 KB at a time while the time lasts) when `prefetch` is set.
fn wait(gap_us: f64, regions: &[&[u16]], prefetch: bool) {
    if gap_us <= 0. {
        return;
    }
    let gap = gap_us * 1e-6;
    let start = Instant::now();
    if prefetch {
        'regions: for region in regions {
            let mut i = 0;
            while i < region.len() {
                if start.elapsed().as_secs_f64() >= gap {
                    break 'regions;
                }
                let end = (i + 2048).min(region.len());
                let mut j = i;
                while j < end {
                    prefetch_line(&region[j]);
                    j += 32;
                }
                i = end;
            }
        }
    }
    while start.elapsed().as_secs_f64() < gap {
        std::hint::spin_loop();
    }
}

/// One pass of `rows` rows; returns (seconds, neurons read of those the experts have, the busiest owner's experts of every layer, summed).
fn pass(
    owner: &mut Owner,
    caches: &mut Caches,
    rows: usize,
    cfg: Config,
    seed: u64,
) -> (f64, f64, usize) {
    let mut rng = Lcg(seed);
    let started = Instant::now();
    let mut x: Vec<f32> = (0..rows * HIDDEN)
        .map(|_| rng.unit() - 0.5 + cfg.mean)
        .collect();
    let (mut m, mut e, mut a) = (0, 0, 0);
    let (mut read, mut seen, mut ran) = (0usize, 0usize, 0usize);
    let mut out = vec![0_f32; rows * HIDDEN];
    let mut sink = 0_f32;
    for (li, c) in PATTERN.chars().enumerate() {
        match c {
            'M' => {
                owner.mamba[m].step(&x, rows, 1, &mut out).unwrap();
                m += 1;
            }
            'E' => {
                // the experts every row draws, assigned to the owners that hold them, and the owner with the most distinct ones
                let chosen = if cfg.real_routes {
                    let start = (rng.next() as usize) % (ROUTE_TOKENS - rows + 1);
                    draw_real(real_routes().expect("the routes file"), e, start, rows)
                } else {
                    draw(&mut rng, rows)
                };
                // what this owner runs: the busiest owner's experts (with the copies' assignment), or, with sliced experts, its slice of every distinct expert of the pass
                let work: Vec<(usize, &Relu2Expert)> = if cfg.sliced {
                    let mut distinct: Vec<usize> = chosen.iter().flatten().copied().collect();
                    distinct.sort_unstable();
                    distinct.dedup();
                    distinct
                        .into_iter()
                        .enumerate()
                        .map(|(i, k)| (k, &owner.sliced[e][i % SLICES_HELD]))
                        .collect()
                } else {
                    let per_owner = assign(&chosen, cfg.copies);
                    let busiest = (0..OWNERS)
                        .max_by_key(|&o| (per_owner[o].len(), OWNERS - o))
                        .unwrap();
                    per_owner[busiest]
                        .iter()
                        .map(|&k| (k, &owner.experts[e][(k / OWNERS) % HELD]))
                        .collect()
                };
                for (k, expert) in work {
                    let sel: Vec<usize> = (0..rows).filter(|&r| chosen[r].contains(&k)).collect();
                    let xs: Vec<f32> = sel
                        .iter()
                        .flat_map(|&r| x[r * HIDDEN..(r + 1) * HIDDEN].to_vec())
                        .collect();
                    let mut o = vec![0_f32; sel.len() * HIDDEN];
                    let s = expert.forward(&xs, sel.len(), cfg.skip, 1, &mut o).unwrap();
                    read += s.neurons_read;
                    seen += s.neurons;
                    ran += 1;
                    sink += o[0];
                }
                let s = owner.shared[e]
                    .forward(&x, rows, cfg.skip, 1, &mut out)
                    .unwrap();
                read += s.neurons_read;
                seen += s.neurons;
                e += 1;
            }
            _ => {
                let att = &owner.attention[a];
                let q = project(&att.wq, HIDDEN, QH * DIM, &x, rows, 1);
                let k = project(&att.wk, HIDDEN, DIM, &x, rows, 1);
                let v = project(&att.wv, HIDDEN, DIM, &x, rows, 1);
                let (keys, values) = &mut caches[a];
                let n = cfg.positions;
                for r in 0..rows {
                    keys[(n + r) * DIM..(n + r + 1) * DIM]
                        .copy_from_slice(&k[r * DIM..(r + 1) * DIM]);
                    values[(n + r) * DIM..(n + r + 1) * DIM]
                        .copy_from_slice(&v[r * DIM..(r + 1) * DIM]);
                }
                let (keys, values) = (&*keys, &*values);
                let key = |p: usize| &keys[p * DIM..(p + 1) * DIM];
                let value = |p: usize| &values[p * DIM..(p + 1) * DIM];
                let mut ctx = vec![0_f32; rows * QH * DIM];
                let mut scratch =
                    Scratch::new_rows(n + rows, DIM, QH, rows.min(ROWS_TOGETHER)).unwrap();
                if cfg.rows_together && rows >= 2 {
                    let mut r0 = 0;
                    while r0 < rows {
                        let rb = ROWS_TOGETHER.min(rows - r0);
                        attend_group_rows::<2>(
                            &q[r0 * QH * DIM..(r0 + rb) * QH * DIM],
                            rb,
                            DIM,
                            n + r0,
                            key,
                            value,
                            &mut scratch,
                            &mut ctx[r0 * QH * DIM..(r0 + rb) * QH * DIM],
                        )
                        .unwrap();
                        r0 += rb;
                    }
                } else {
                    for r in 0..rows {
                        attend_group::<2>(
                            &q[r * QH * DIM..(r + 1) * QH * DIM],
                            DIM,
                            n + r,
                            key,
                            value,
                            &mut scratch,
                            &mut ctx[r * QH * DIM..(r + 1) * QH * DIM],
                        )
                        .unwrap();
                    }
                }
                let o = project(&att.wo, QH * DIM, HIDDEN, &ctx, rows, 1);
                sink += o[0];
                a += 1;
            }
        }
        sink += out[0];
        // the next layer reads the stream again (the exchange is not run here)
        for (xi, oi) in x.iter_mut().zip(&out) {
            *xi = *xi * 0.999 + oi * 1e-6;
        }
        // the exchange: the owner waits, and may bring the next layer's dense weights towards the cache (the experts of a MoE layer are known only when its request arrives)
        let regions: Vec<&[u16]> = match PATTERN.chars().nth(li + 1) {
            Some('M') => owner.mamba[m].weight_slices().to_vec(),
            Some('E') => owner.shared[e].weight_slices().to_vec(),
            Some(_) => {
                let att = &owner.attention[a];
                vec![&att.wq, &att.wk, &att.wv, &att.wo]
            }
            None => vec![&owner.head],
        };
        wait(cfg.gap_us, &regions, cfg.prefetch);
    }
    let h = project(&owner.head, HIDDEN, HEAD_ROWS, &x, rows, 1);
    sink += h[0];
    std::hint::black_box(sink);
    let _ = ran;
    (
        started.elapsed().as_secs_f64(),
        read as f64 / seen.max(1) as f64,
        ran,
    )
}

/// Times the configurations in turns, round after round, keeping each one's best round: (seconds a pass, fraction of the experts' neurons read).
fn run_group(
    owner: &mut Owner,
    rows: usize,
    configs: &[(String, Config)],
    rounds: usize,
    passes: usize,
) -> Vec<(f64, f64)> {
    let mut caches_for: std::collections::HashMap<usize, Caches> = std::collections::HashMap::new();
    for (_, cfg) in configs {
        caches_for.entry(cfg.positions).or_insert_with(|| {
            (0..owner.attention.len())
                .map(|_| {
                    (
                        vec![0.1_f32; (cfg.positions + 128) * DIM],
                        vec![0.2_f32; (cfg.positions + 128) * DIM],
                    )
                })
                .collect()
        });
    }
    let mut best = vec![f64::MAX; configs.len()];
    let mut frac = vec![0.; configs.len()];
    for round in 0..rounds {
        for (i, (_, cfg)) in configs.iter().enumerate() {
            let caches = caches_for.get_mut(&cfg.positions).unwrap();
            let mut total = 0.;
            for step in 0..passes {
                let (t, f, _) = pass(owner, caches, rows, *cfg, 1000 + step as u64);
                total += t;
                frac[i] = f;
            }
            if round > 0 {
                best[i] = best[i].min(total / passes as f64);
            }
        }
    }
    best.into_iter().zip(frac).collect()
}

/// The busiest owner's distinct experts in a MoE layer, averaged over many draws.
fn load_statistics() {
    let mut rng = Lcg(77);
    println!(
        "the busiest owner's distinct experts in a MoE layer (mean of 4000 draws, 6 experts a row, 16 owners):"
    );
    println!(
        "{:>6} {:>10} {:>10} {:>10}",
        "rows", "1 copy", "2 copies", "3 copies"
    );
    for &rows in &[1usize, 6, 16, 64, 128] {
        let mut sums = [0usize; 3];
        for _ in 0..4000 {
            let chosen = draw(&mut rng, rows);
            for (i, copies) in [1usize, 2, 3].iter().enumerate() {
                sums[i] += assign(&chosen, *copies)
                    .iter()
                    .map(|v| v.len())
                    .max()
                    .unwrap();
            }
        }
        println!(
            "{:>6} {:>10.2} {:>10.2} {:>10.2}",
            rows,
            sums[0] as f64 / 4000.,
            sums[1] as f64 / 4000.,
            sums[2] as f64 / 4000.
        );
    }
    println!();
}

/// The same statistic with the real router's choices for consecutive tokens: the mean over the 23 MoE layers and over every 4th start position of the busiest owner's distinct experts.
fn real_load_statistics() {
    let routes = real_routes().expect("the routes file");
    println!(
        "the same with the real router's choices for consecutive tokens (23 MoE layers, every 4th start position of 4,096 tokens):"
    );
    println!(
        "{:>6} {:>10} {:>10} {:>10}",
        "rows", "1 copy", "2 copies", "3 copies"
    );
    for &rows in &[1usize, 6, 16, 64, 128] {
        let (mut sums, mut n) = ([0usize; 3], 0usize);
        for layer in 0..ROUTE_LAYERS {
            for start in (0..=(ROUTE_TOKENS - rows)).step_by(4) {
                let chosen = draw_real(routes, layer, start, rows);
                for (i, copies) in [1usize, 2, 3].iter().enumerate() {
                    sums[i] += assign(&chosen, *copies)
                        .iter()
                        .map(|v| v.len())
                        .max()
                        .unwrap();
                }
                n += 1;
            }
        }
        println!(
            "{:>6} {:>10.2} {:>10.2} {:>10.2}",
            rows,
            sums[0] as f64 / n as f64,
            sums[1] as f64 / n as f64,
            sums[2] as f64 / n as f64
        );
    }
    println!();
}

/// The route file has the shape the emulator reads and every row of it names 6 different experts of 128.
#[test]
fn the_real_routes_file_has_the_shape_the_emulator_reads() {
    let Some(routes) = real_routes() else {
        eprintln!(
            "docs/benchmarks/nemotron-census-routes.u8 is not here or has the wrong size: skipped"
        );
        return;
    };
    assert_eq!(routes.len(), ROUTE_LAYERS * ROUTE_TOKENS * TOP_K);
    for layer in 0..ROUTE_LAYERS {
        for token in 0..ROUTE_TOKENS {
            let at = (layer * ROUTE_TOKENS + token) * TOP_K;
            let mut seen = [false; EXPERTS];
            for &k in &routes[at..at + TOP_K] {
                assert!((k as usize) < EXPERTS, "layer {layer} token {token}");
                assert!(
                    !seen[k as usize],
                    "layer {layer} token {token}: a repeated expert"
                );
                seen[k as usize] = true;
            }
        }
    }
    let one = draw_real(routes, 3, 10, 6);
    assert_eq!(one.len(), 6);
    assert!(one.iter().all(|set| set.len() == TOP_K));
}

/// The slices of an expert (contiguous ranges of its neurons) run apart and summed give the whole expert's output, with and without the zero neurons skipped: the sliced variant computes the same function (not bit for bit: the sum over neurons is in another order).
#[test]
fn neuron_slices_sum_to_the_whole_expert() {
    let (hidden, width, parts, rows) = (128usize, 64usize, 4usize, 3usize);
    let mut rng = Lcg(5);
    let mut weights = |n: usize, shift: f32| -> Vec<u16> {
        (0..n)
            .map(|_| ((((rng.unit() - 0.5) * 0.4 + shift).to_bits()) >> 16) as u16)
            .collect()
    };
    let up = weights(hidden * width, -0.02);
    let down = weights(hidden * width, 0.0);
    let whole = Relu2Expert::new(hidden, width, up.clone(), down.clone()).unwrap();
    let slice = width / parts;
    let x: Vec<f32> = (0..rows * hidden).map(|_| rng.unit() - 0.3).collect();
    for skip in [false, true] {
        let mut expected = vec![0_f32; rows * hidden];
        whole.forward(&x, rows, skip, 1, &mut expected).unwrap();
        let mut summed = vec![0_f32; rows * hidden];
        for p in 0..parts {
            let range = p * slice * hidden..(p + 1) * slice * hidden;
            let part = Relu2Expert::new(
                hidden,
                slice,
                up[range.clone()].to_vec(),
                down[range].to_vec(),
            )
            .unwrap();
            let mut o = vec![0_f32; rows * hidden];
            part.forward(&x, rows, skip, 1, &mut o).unwrap();
            for (s, v) in summed.iter_mut().zip(&o) {
                *s += v;
            }
        }
        let scale = expected.iter().fold(0_f32, |m, v| m.max(v.abs()));
        assert!(
            scale > 1e-3,
            "skip {skip}: the expert's output is all zero, the check would be empty"
        );
        let worst = expected
            .iter()
            .zip(&summed)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 1e-4 * scale,
            "skip {skip}: the slices differ from the whole by {worst} (scale {scale})"
        );
    }
}

#[test]
#[ignore = "timing of a synthetic model, not a check"]
fn hybrid_owner_emulator() {
    emulate(0.84, false, false);
}

/// The same emulator with what the census of the real model measured: 91 percent of the experts' neurons at zero (the mean over the layers) and the real router's choices for consecutive tokens.
#[test]
#[ignore = "timing of a synthetic model, not a check"]
fn hybrid_owner_emulator_measured() {
    emulate(0.909, true, false);
}

/// The measured scenario with one more configuration: neuron-sliced experts (every owner holds 1/16 of the neurons of every expert) in place of the copies; the decode groups only.
#[test]
#[ignore = "timing of a synthetic model, not a check"]
fn hybrid_owner_emulator_sliced() {
    emulate(0.909, true, true);
}

fn emulate(zero: f64, real: bool, sliced: bool) {
    let pct = (zero * 100.).round();
    println!(
        "scenario: {pct}% of the experts' neurons at zero, the experts of the rows {}{}",
        if real {
            "from the real router's choices for consecutive tokens (census 2026-11-18)"
        } else {
            "drawn at random, independently"
        },
        if sliced {
            "; the neuron-sliced experts are run as well (decode groups only)"
        } else {
            ""
        }
    );
    println!(
        "building the owner's share of a synthetic hybrid (about {} GB) ...",
        if sliced { 3 } else { 2 }
    );
    let mut owner = build(sliced, 0);
    let means: Vec<(f64, f32)> = [0.5, zero, 0.95]
        .iter()
        .map(|&t| (t, calibrate(&owner, t)))
        .collect();
    println!(
        "input mean for the fraction of zero neurons asked: {:?}",
        means
    );
    println!(
        "layers: {} Mamba-2, {} MoE, {} attention; the owner holds {} experts of {} MB a MoE layer (4 in memory, the others alias them)\n",
        owner.mamba.len(),
        owner.experts.len(),
        owner.attention.len(),
        LOCAL,
        owner.experts[0][0].weight_bytes() / 1_000_000
    );
    load_statistics();
    if real {
        real_load_statistics();
    }
    let m = means[1].1;
    // the wait of an exchange: the ring's cost model gives about 0.24 ms a layer (177 us of sync and software, 62 us of wire) against an owner that is about 4.3 times slower here than on a ring node
    let gap = 1000.0;
    let cfg = |skip, rows_together, positions, mean, gap_us, prefetch, copies| Config {
        skip,
        rows_together,
        positions,
        mean,
        gap_us,
        prefetch,
        copies,
        real_routes: real,
        sliced: false,
    };
    println!(
        "{:>8} {:>5} | {:>44} | {:>9} {:>9} {:>9}",
        "context",
        "rows",
        "configuration (each adds to the one before)",
        "ms a pass",
        "vs S0",
        "neurons"
    );
    for &context in &[2048usize, 32768] {
        for &rows in &[1usize, 6] {
            let mut configs: Vec<(String, Config)> = vec![
                (
                    "reference: dense, 64 positions, no wait".to_string(),
                    cfg(false, false, 64, m, 0., false, 1),
                ),
                (
                    "S0 dense, rows one at a time, with the wait".to_string(),
                    cfg(false, false, context, m, gap, false, 1),
                ),
                (
                    "S1 + rows together in the attention".to_string(),
                    cfg(false, true, context, m, gap, false, 1),
                ),
                (
                    format!("S2 + zero neurons skipped ({pct}% zero)"),
                    cfg(true, true, context, m, gap, false, 1),
                ),
                (
                    "S3 + positions split among 8 owners".to_string(),
                    cfg(true, true, context / 8, m, gap, false, 1),
                ),
                (
                    "S4 + prefetch of the next dense shard in the wait".to_string(),
                    cfg(true, true, context / 8, m, gap, true, 1),
                ),
                (
                    "S5 + 3 copies of the experts, balanced".to_string(),
                    cfg(true, true, context / 8, m, gap, true, 3),
                ),
            ];
            if sliced {
                // the dense baseline, the split without copies, the copies, and the slices in place of the copies (the same split and prefetch as S5)
                configs.retain(|(name, _)| {
                    ["reference", "S0", "S3", "S5"]
                        .iter()
                        .any(|p| name.starts_with(p))
                });
                configs.push((
                    "S6 sliced experts in place of the copies".to_string(),
                    Config {
                        sliced: true,
                        ..cfg(true, true, context / 8, m, gap, true, 1)
                    },
                ));
            }
            let results = run_group(&mut owner, rows, &configs, 8, 2);
            let s0 = results[1].0;
            for (i, (name, _)) in configs.iter().enumerate() {
                println!(
                    "{context:>8} {rows:>5} | {name:>44} | {:>9.1} {:>8.2}x {:>8.1}%",
                    results[i].0 * 1e3,
                    s0 / results[i].0,
                    100. * results[i].1
                );
            }
            println!();
        }
    }
    if sliced {
        return;
    }
    println!(
        "prompt chunks at 2,048 positions (rows of a chunk go through one pass; ms a row = the pass's time over its rows, the wait included):"
    );
    println!(
        "{:>8} {:>5} | {:>44} | {:>9} {:>9}",
        "context", "rows", "configuration", "ms a row", "vs dense"
    );
    for &rows in &[16usize, 64, 128] {
        let configs: Vec<(String, Config)> = vec![
            (
                "dense, 1 copy".to_string(),
                cfg(false, false, 2048, m, gap, false, 1),
            ),
            (
                format!("rows together, zero neurons skipped ({pct}%)"),
                cfg(true, true, 2048, m, gap, false, 1),
            ),
            (
                "+ 3 copies of the experts, balanced".to_string(),
                cfg(true, true, 2048, m, gap, false, 3),
            ),
        ];
        let results = run_group(&mut owner, rows, &configs, 4, 1);
        let dense = results[0].0 / rows as f64;
        for (i, (name, _)) in configs.iter().enumerate() {
            let per_row = results[i].0 / rows as f64;
            println!(
                "{:>8} {rows:>5} | {name:>44} | {:>9.2} {:>8.2}x",
                2048,
                per_row * 1e3,
                dense / per_row
            );
        }
        println!();
    }
}
