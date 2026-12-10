//! PERF-260, an isolated probe: how long the full attention of a node of 16 takes over a long cache of float32 against BF16, and reading the cache alone. `rustc -O qwen36-attention-cache-probe.rs`, then
//! `./qwen36-attention-cache-probe [positions]`. x86-64 with AVX2.
use std::arch::x86_64::*;
use std::time::Instant;

const HD: usize = 256;
const LAYERS: usize = 10;

#[inline(always)]
fn scores_body(q: &[f32], keys: &[f32], scale: f32, scores: &mut [f32]) {
    let reduce = |a: &[f32; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    let mut t = 0;
    while t < scores.len() {
        let width = (scores.len() - t).min(4);
        let mut acc = [[0_f32; 8]; 4];
        let rows: [&[f32]; 4] = std::array::from_fn(|k| &keys[(t + k.min(width - 1)) * HD..][..HD]);
        for (i, chunk) in q.as_chunks::<8>().0.iter().enumerate() {
            for (a, row) in acc.iter_mut().zip(&rows) {
                let row = &row[i * 8..i * 8 + 8];
                for l in 0..8 {
                    a[l] += chunk[l] * row[l];
                }
            }
        }
        for (k, score) in scores[t..t + width].iter_mut().enumerate() {
            *score = reduce(&acc[k]) * scale;
        }
        t += width;
    }
}

#[inline(always)]
fn values_body(weights: &[f32], values: &[f32], out: &mut [f32]) {
    let n = out.len();
    let mut t = 0;
    while t + 4 <= weights.len() {
        let w = [weights[t], weights[t + 1], weights[t + 2], weights[t + 3]];
        let v: [&[f32]; 4] = std::array::from_fn(|k| &values[(t + k) * HD..][..n]);
        for d in 0..n {
            out[d] = (((out[d] + w[0] * v[0][d]) + w[1] * v[1][d]) + w[2] * v[2][d]) + w[3] * v[3][d];
        }
        t += 4;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn f32_scores(q: &[f32], keys: &[f32], s: f32, out: &mut [f32]) { scores_body(q, keys, s, out) }
#[target_feature(enable = "avx2")]
unsafe fn f32_values(w: &[f32], v: &[f32], out: &mut [f32]) { values_body(w, v, out) }

// BF16 cache: the word shifted into the high half is the float
#[target_feature(enable = "avx2")]
unsafe fn bf16_load(p: *const u16) -> __m256 {
    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)), 16))
}
#[target_feature(enable = "avx2")]
unsafe fn bf16_scores(q: &[f32], keys: &[u16], scale: f32, scores: &mut [f32]) {
    let n = scores.len() / 4 * 4;
    for t in (0..n).step_by(4) {
        let mut acc = [_mm256_setzero_ps(); 4];
        let base = keys.as_ptr().add(t * HD);
        for i in (0..HD).step_by(8) {
            let x = _mm256_loadu_ps(q.as_ptr().add(i));
            for k in 0..4 {
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(x, bf16_load(base.add(k * HD + i))));
            }
        }
        for k in 0..4 {
            let mut a = [0_f32; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), acc[k]);
            scores[t + k] = (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))) * scale;
        }
    }
}
#[target_feature(enable = "avx2")]
unsafe fn bf16_values(w: &[f32], v: &[u16], out: &mut [f32]) {
    let n = w.len() / 4 * 4;
    for t in (0..n).step_by(4) {
        let x: [__m256; 4] = std::array::from_fn(|k| _mm256_set1_ps(w[t + k]));
        let base = v.as_ptr().add(t * HD);
        for d in (0..out.len()).step_by(8) {
            let mut o = _mm256_loadu_ps(out.as_ptr().add(d));
            for k in 0..4 {
                o = _mm256_add_ps(o, _mm256_mul_ps(x[k], bf16_load(base.add(k * HD + d))));
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(d), o);
        }
    }
}

// AVX-512-free upper bound of what fewer bytes can give: read only (sum of every word) of the same caches
#[target_feature(enable = "avx2")]
unsafe fn touch(p: &[f32]) -> f32 {
    let mut a = _mm256_setzero_ps();
    for c in p.chunks_exact(8) {
        a = _mm256_add_ps(a, _mm256_loadu_ps(c.as_ptr()));
    }
    let mut x = [0_f32; 8];
    _mm256_storeu_ps(x.as_mut_ptr(), a);
    x.iter().sum()
}

fn softmax(scores: &mut [f32]) {
    let top = scores.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
    let mut sum = 0_f32;
    for s in scores.iter_mut() {
        *s = (*s - top).exp();
        sum += *s;
    }
    scores.iter_mut().for_each(|s| *s /= sum);
}

fn main() {
    let n: usize = std::env::args().nth(1).map_or(4000, |v| v.parse().unwrap());
    let mut seed = 1_u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let q: Vec<f32> = (0..HD).map(|_| next()).collect();
    let caches: Vec<(Vec<f32>, Vec<f32>)> = (0..LAYERS).map(|_| ((0..n * HD).map(|_| next()).collect(), (0..n * HD).map(|_| next()).collect())).collect();
    let words = |v: &[f32]| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
    let small: Vec<(Vec<u16>, Vec<u16>)> = caches.iter().map(|(k, v)| (words(k), words(v))).collect();
    // other memory between two layers, so that a cache is read from the memory as in a node
    let mut other = vec![1_f32; 4 << 20];
    let best = |f: &mut dyn FnMut()| (0..7).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::INFINITY, f64::min);
    let mut scores = vec![0_f32; n];
    let mut out = vec![0_f32; HD];
    let mut sink = 0_f32;
    let (mut ts, mut tx, mut tv) = (0.0_f64, 0.0_f64, 0.0_f64);
    let a = best(&mut || {
        (ts, tx, tv) = (0., 0., 0.);
        for (k, v) in &caches {
            out.fill(0.);
            let t = Instant::now();
            unsafe { f32_scores(&q, k, 0.0625, &mut scores) };
            let t1 = Instant::now();
            softmax(&mut scores);
            let t2 = Instant::now();
            unsafe { f32_values(&scores, v, &mut out) };
            ts += (t1 - t).as_secs_f64() * 1e3;
            tx += (t2 - t1).as_secs_f64() * 1e3;
            tv += t2.elapsed().as_secs_f64() * 1e3;
            sink += out[3];
        }
    });
    println!("f32 cache : {a:.2} ms a token (last round: scores {ts:.2}, softmax {tx:.2}, values {tv:.2})");
    let b = best(&mut || {
        (ts, tx, tv) = (0., 0., 0.);
        for (k, v) in &small {
            out.fill(0.);
            let t = Instant::now();
            unsafe { bf16_scores(&q, k, 0.0625, &mut scores) };
            let t1 = Instant::now();
            softmax(&mut scores);
            let t2 = Instant::now();
            unsafe { bf16_values(&scores, v, &mut out) };
            ts += (t1 - t).as_secs_f64() * 1e3;
            tx += (t2 - t1).as_secs_f64() * 1e3;
            tv += t2.elapsed().as_secs_f64() * 1e3;
            sink += out[3];
        }
    });
    println!("bf16 cache: {b:.2} ms a token (last round: scores {ts:.2}, softmax {tx:.2}, values {tv:.2})");
    let c = best(&mut || for (k, v) in &caches { sink += unsafe { touch(k) + touch(v) }; });
    println!("reading the f32 caches and nothing else: {c:.2} ms ({:.1} GB/s)", (LAYERS * n * HD * 8) as f64 / c / 1e6);
    other[0] += sink;
    println!("(check {})", other[0].is_finite());
}
