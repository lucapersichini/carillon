//! Development-only (ADR 0100): the attention of SEVERAL rows (the guesses of a pass, the chunk of a prompt) of one key/value head's shard against a long cache, the engine's way
//! (`attend_exact`: one token after the other, each through `attend_group`) against a loop that takes all the rows of a sub-batch together.
//!
//! Why: with the heads of a shard few (an owner of the ring holds 2 query heads), a vector of eight lanes holds two chains of the score of one token and six lanes are empty; with
//! several rows the lanes are the (row, head) pairs and the vectors are full. Nothing else changes inside a result: every score is the same chain `acc = acc + q[i] * k[i]` in the order
//! of `i` (a multiplication and then an addition, nothing fused), the exponentials and their sum are the engine's (an f64 `exp` each, summed in the order of the positions), the weighted
//! values add in the order of the positions. The result must therefore be the same bit for bit; the bench checks it and refuses to time a loop that differs.
//!
//!     cargo run --release -p mesh-engine --example attend-rows-bench -- [CONTEXT ...]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use std::time::Instant;

const DIM: usize = 128;
const SUB: usize = 8; // rows of one sub-batch

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

// ------------------------------------------------------------------ the engine's way (copied from attend_group.rs, over flat caches of one key/value head)
#[inline(always)]
fn old_scores_body<const GH: usize, const P: usize>(
    qt: &[f32],
    keys: &[f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let mut position = 0;
    while position + P <= n {
        let rows: [&[f32]; P] = std::array::from_fn(|p| &keys[(position + p) * DIM..][..DIM]);
        let mut acc = [[0_f32; GH]; P];
        for i in 0..DIM {
            let q: [f32; GH] = qt[i * GH..(i + 1) * GH].try_into().unwrap();
            for p in 0..P {
                let k = rows[p][i];
                for h in 0..GH {
                    acc[p][h] += q[h] * k;
                }
            }
        }
        for p in 0..P {
            for h in 0..GH {
                scores[h * n + position + p] = acc[p][h] * scale;
            }
        }
        position += P;
    }
    while position < n {
        let row = &keys[position * DIM..][..DIM];
        let mut acc = [0_f32; GH];
        for i in 0..DIM {
            let q: [f32; GH] = qt[i * GH..(i + 1) * GH].try_into().unwrap();
            for h in 0..GH {
                acc[h] += q[h] * row[i];
            }
        }
        for h in 0..GH {
            scores[h * n + position] = acc[h] * scale;
        }
        position += 1;
    }
}
#[inline(always)]
fn old_values_body<const GH: usize>(probs: &[f32], values: &[f32], n: usize, out: &mut [f32]) {
    for position in 0..n {
        let row = &values[position * DIM..][..DIM];
        for h in 0..GH {
            let p = probs[h * n + position];
            for (total, x) in out[h * DIM..(h + 1) * DIM].iter_mut().zip(row) {
                *total += p * x;
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn old_scores_avx2<const GH: usize, const P: usize>(
    qt: &[f32],
    keys: &[f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    old_scores_body::<GH, P>(qt, keys, n, scale, scores)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn old_values_avx2<const GH: usize>(
    probs: &[f32],
    values: &[f32],
    n: usize,
    out: &mut [f32],
) {
    old_values_body::<GH>(probs, values, n, out)
}

/// One token (position `end`) of `GH` heads, as `attend_group` does it.
fn old_token<const GH: usize>(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    end: usize,
    avx2: bool,
    out: &mut [f32],
) {
    let n = end + 1;
    let scale = (DIM as f32).sqrt().recip();
    let mut qt = vec![0_f32; DIM * GH];
    for h in 0..GH {
        for i in 0..DIM {
            qt[i * GH + h] = q[h * DIM + i];
        }
    }
    let mut scores = vec![0_f32; GH * n];
    #[cfg(target_arch = "x86_64")]
    if avx2 && GH == 8 {
        unsafe { old_scores_avx2::<GH, 8>(&qt, keys, n, scale, &mut scores) };
    } else {
        old_scores_body::<GH, 4>(&qt, keys, n, scale, &mut scores);
    }
    #[cfg(not(target_arch = "x86_64"))]
    old_scores_body::<GH, 4>(&qt, keys, n, scale, &mut scores);
    assert!(scores.iter().all(|s| s.is_finite()));
    let mut probs = vec![0_f32; GH * n];
    let mut exps = vec![0_f64; n];
    for h in 0..GH {
        let row = &scores[h * n..(h + 1) * n];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (exp, score) in exps.iter_mut().zip(row) {
            *exp = (f64::from(*score) - f64::from(max)).exp();
        }
        let sum: f64 = exps.iter().sum();
        for (p, exp) in probs[h * n..(h + 1) * n].iter_mut().zip(&exps) {
            *p = (exp / sum) as f32;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { old_values_avx2::<GH>(&probs, values, n, out) };
    } else {
        old_values_body::<GH>(&probs, values, n, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    old_values_body::<GH>(&probs, values, n, out);
}
/// The engine's multi-row loop: token after token.
fn old_rows<const GH: usize>(
    q: &[f32],
    rows: usize,
    keys: &[f32],
    values: &[f32],
    prefix: usize,
    avx2: bool,
) -> Vec<f32> {
    let mut out = vec![0_f32; rows * GH * DIM];
    for t in 0..rows {
        old_token::<GH>(
            &q[t * GH * DIM..(t + 1) * GH * DIM],
            keys,
            values,
            prefix + t,
            avx2,
            &mut out[t * GH * DIM..(t + 1) * GH * DIM],
        );
    }
    out
}

// ------------------------------------------------------------------ the rows together
/// The scores of every lane (row `t`, head `h`: lane `t * GH + h`) against the positions `0..prefix`, which every row sees; `qt[i * lw + lane]` is the transposed query, `lw` a multiple of 8.
/// `scores[lane * stride + position]`. The positions go by in blocks of `P`; each block is read once for all the lane groups of eight.
#[inline(always)]
fn rows_scores_body<const P: usize>(
    qt: &[f32],
    lw: usize,
    lanes: usize,
    keys: &[f32],
    prefix: usize,
    scale: f32,
    scores: &mut [f32],
    stride: usize,
) {
    let mut position = 0;
    while position + P <= prefix {
        let krows: [&[f32]; P] = std::array::from_fn(|p| &keys[(position + p) * DIM..][..DIM]);
        for lg in 0..lw / 8 {
            let mut acc = [[0_f32; 8]; P];
            for i in 0..DIM {
                let q8: [f32; 8] = qt[i * lw + lg * 8..][..8].try_into().unwrap();
                for p in 0..P {
                    let k = krows[p][i];
                    for j in 0..8 {
                        acc[p][j] += q8[j] * k;
                    }
                }
            }
            for j in 0..8 {
                let lane = lg * 8 + j;
                if lane < lanes {
                    for p in 0..P {
                        scores[lane * stride + position + p] = acc[p][j] * scale;
                    }
                }
            }
        }
        position += P;
    }
    while position < prefix {
        let krow = &keys[position * DIM..][..DIM];
        for lg in 0..lw / 8 {
            let mut acc = [0_f32; 8];
            for i in 0..DIM {
                let q8: [f32; 8] = qt[i * lw + lg * 8..][..8].try_into().unwrap();
                for j in 0..8 {
                    acc[j] += q8[j] * krow[i];
                }
            }
            for j in 0..8 {
                let lane = lg * 8 + j;
                if lane < lanes {
                    scores[lane * stride + position] = acc[j] * scale;
                }
            }
        }
        position += 1;
    }
}
/// `out[lane][d] += p[lane][position] * v[position][d]`, positions in order, for the lanes that see the position (row `t` sees the positions `<= prefix + t`).
#[inline(always)]
fn rows_values_body<const GH: usize>(
    probs: &[f32],
    stride: usize,
    values: &[f32],
    prefix: usize,
    rows: usize,
    out: &mut [f32],
) {
    for position in 0..prefix + rows {
        let row = &values[position * DIM..][..DIM];
        for t in position.saturating_sub(prefix)..rows {
            for h in 0..GH {
                let lane = t * GH + h;
                let p = probs[lane * stride + position];
                for (total, x) in out[lane * DIM..(lane + 1) * DIM].iter_mut().zip(row) {
                    *total += p * x;
                }
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows_scores_avx2<const P: usize>(
    qt: &[f32],
    lw: usize,
    lanes: usize,
    keys: &[f32],
    prefix: usize,
    scale: f32,
    scores: &mut [f32],
    stride: usize,
) {
    rows_scores_body::<P>(qt, lw, lanes, keys, prefix, scale, scores, stride)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows_values_avx2<const GH: usize>(
    probs: &[f32],
    stride: usize,
    values: &[f32],
    prefix: usize,
    rows: usize,
    out: &mut [f32],
) {
    rows_values_body::<GH>(probs, stride, values, prefix, rows, out)
}

#[derive(Default, Clone, Copy)]
struct Split {
    scores: f64,
    exps: f64,
    values: f64,
}
/// One sub-batch of `rb <= SUB` rows whose first row is at position `prefix` (positions `0..prefix` are seen by all the rows, the rows then see each other causally).
fn rows_sub<const GH: usize>(
    q: &[f32],
    rb: usize,
    keys: &[f32],
    values: &[f32],
    prefix: usize,
    avx2: bool,
    out: &mut [f32],
    split: &mut Split,
) {
    let lanes = rb * GH;
    let lw = lanes.div_ceil(8) * 8;
    let stride = prefix + rb;
    let scale = (DIM as f32).sqrt().recip();
    let started = Instant::now();
    let mut qt = vec![0_f32; DIM * lw];
    for lane in 0..lanes {
        for i in 0..DIM {
            qt[i * lw + lane] = q[lane * DIM + i];
        }
    }
    let mut scores = vec![0_f32; lanes * stride];
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { rows_scores_avx2::<8>(&qt, lw, lanes, keys, prefix, scale, &mut scores, stride) };
    } else {
        rows_scores_body::<4>(&qt, lw, lanes, keys, prefix, scale, &mut scores, stride);
    }
    #[cfg(not(target_arch = "x86_64"))]
    rows_scores_body::<4>(&qt, lw, lanes, keys, prefix, scale, &mut scores, stride);
    // the rows' own positions: row t sees prefix..=prefix + t
    for t in 0..rb {
        for position in prefix..=prefix + t {
            for h in 0..GH {
                let lane = t * GH + h;
                let mut acc = 0_f32;
                for i in 0..DIM {
                    acc += q[lane * DIM + i] * keys[position * DIM + i];
                }
                scores[lane * stride + position] = acc * scale;
            }
        }
    }
    split.scores += started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut probs = vec![0_f32; lanes * stride];
    let mut exps = vec![0_f64; stride];
    for t in 0..rb {
        let n = prefix + t + 1;
        for h in 0..GH {
            let lane = t * GH + h;
            let row = &scores[lane * stride..lane * stride + n];
            assert!(row.iter().all(|s| s.is_finite()));
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (exp, score) in exps[..n].iter_mut().zip(row) {
                *exp = (f64::from(*score) - f64::from(max)).exp();
            }
            let sum: f64 = exps[..n].iter().sum();
            for (p, exp) in probs[lane * stride..lane * stride + n]
                .iter_mut()
                .zip(&exps[..n])
            {
                *p = (exp / sum) as f32;
            }
        }
    }
    split.exps += started.elapsed().as_secs_f64();
    let started = Instant::now();
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { rows_values_avx2::<GH>(&probs, stride, values, prefix, rb, out) };
    } else {
        rows_values_body::<GH>(&probs, stride, values, prefix, rb, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    rows_values_body::<GH>(&probs, stride, values, prefix, rb, out);
    split.values += started.elapsed().as_secs_f64();
}
fn new_rows<const GH: usize>(
    q: &[f32],
    rows: usize,
    keys: &[f32],
    values: &[f32],
    prefix: usize,
    avx2: bool,
    split: &mut Split,
) -> Vec<f32> {
    let mut out = vec![0_f32; rows * GH * DIM];
    let mut r0 = 0;
    while r0 < rows {
        let rb = SUB.min(rows - r0);
        rows_sub::<GH>(
            &q[r0 * GH * DIM..(r0 + rb) * GH * DIM],
            rb,
            keys,
            values,
            prefix + r0,
            avx2,
            &mut out[r0 * GH * DIM..(r0 + rb) * GH * DIM],
            split,
        );
        r0 += rb;
    }
    out
}

fn bench<const GH: usize>(n: usize, rows: usize, avx2: bool) {
    let total = n + rows;
    let mut rng = Lcg(0x5eed ^ (n as u64) ^ ((rows as u64) << 32) ^ GH as u64);
    let keys: Vec<f32> = (0..total * DIM).map(|_| rng.next()).collect();
    let values: Vec<f32> = (0..total * DIM).map(|_| rng.next()).collect();
    let q: Vec<f32> = (0..rows * GH * DIM).map(|_| rng.next() * 4.).collect();
    let old = old_rows::<GH>(&q, rows, &keys, &values, n, avx2);
    let mut split = Split::default();
    let new = new_rows::<GH>(&q, rows, &keys, &values, n, avx2, &mut split);
    let same = old
        .iter()
        .zip(&new)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        same,
        "the rows together differ from the engine's loop (n {n}, rows {rows}, heads {GH})"
    );
    let reps = ((2.0e8 / (n as f64 * rows as f64 * GH as f64)).ceil() as usize).clamp(2, 200);
    let time = |f: &dyn Fn()| {
        f();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            for _ in 0..reps {
                f();
            }
            best = best.min(started.elapsed().as_secs_f64() / reps as f64);
        }
        best
    };
    let t_old = time(&|| {
        std::hint::black_box(old_rows::<GH>(&q, rows, &keys, &values, n, avx2));
    });
    let t_new = time(&|| {
        let mut s = Split::default();
        std::hint::black_box(new_rows::<GH>(&q, rows, &keys, &values, n, avx2, &mut s));
    });
    let mut s = Split::default();
    for _ in 0..reps {
        new_rows::<GH>(&q, rows, &keys, &values, n, avx2, &mut s);
    }
    let r = reps as f64;
    println!(
        "heads {GH} context {n:>6} rows {rows:>2}: engine {:8.3} ms ({:7.3} per row)   together {:8.3} ms ({:7.3} per row)   x{:4.2}   [together: scores {:6.3} exps {:6.3} values {:6.3} ms]   same bits",
        t_old * 1e3,
        t_old * 1e3 / rows as f64,
        t_new * 1e3,
        t_new * 1e3 / rows as f64,
        t_old / t_new,
        s.scores / r * 1e3,
        s.exps / r * 1e3,
        s.values / r * 1e3,
    );
}

fn main() {
    let contexts: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let contexts = if contexts.is_empty() {
        vec![512, 2048, 4000, 16384, 65536]
    } else {
        contexts
    };
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    println!(
        "one key/value head, one thread, AVX2 {avx2}; one layer; times for ONE layer (a decode step is 48 of them)"
    );
    for &n in &contexts {
        for &rows in &[1usize, 2, 4, 6, 8, 16] {
            bench::<2>(n, rows, avx2);
        }
        for &rows in &[1usize, 6, 16] {
            bench::<8>(n, rows, avx2);
        }
    }
}
