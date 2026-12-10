//! PERF-268, an isolated probe of the full attention's work of one node of 16 at a long context, two ways: as today (the node holds every position of the one key/value head its query head reads, and 7 other nodes hold and
//! read the same ones) against the positions split among the 8 nodes of that head (each holds one position in 8 and computes all 8 query heads over its own). The arithmetic is the same; the bytes read are 8 times fewer.
//! Ten layers, one thread or several. `rustc -O -C target-cpu=native qwen36-attention-split-probe.rs`, then `./qwen36-attention-split-probe [positions] [threads]`. x86-64 with AVX2 and FMA. No exchange is in it.
use std::arch::x86_64::*;
use std::time::Instant;

const HD: usize = 256;
const LAYERS: usize = 10;
const HEADS: usize = 8;

#[inline(always)]
unsafe fn sum8(a: __m256) -> f32 {
    let mut x = [0_f32; 8];
    _mm256_storeu_ps(x.as_mut_ptr(), a);
    x.iter().sum()
}

trait Cache: Copy + Sync + Send {
    unsafe fn load(p: *const Self) -> __m256;
    fn of(x: f32) -> Self;
}
impl Cache for f32 {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m256 {
        _mm256_loadu_ps(p)
    }
    fn of(x: f32) -> f32 {
        x
    }
}
impl Cache for u16 {
    #[inline(always)]
    unsafe fn load(p: *const u16) -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i)), 16))
    }
    fn of(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }
}

/// The scores of `H` query heads over the positions of `keys`, the keys read once: four positions at a time, `H` heads side by side.
#[target_feature(enable = "avx2,fma")]
unsafe fn scores<T: Cache, const H: usize>(q: &[f32], keys: &[T], scale: f32, out: &mut [f32]) {
    let n = keys.len() / HD;
    let mut t = 0;
    // 8 heads x 2 positions = 16 accumulators fit the registers badly: one position at a time for many heads, four for one
    let width = if H == 1 { 4 } else { 1 };
    while t + width <= n {
        let base = keys.as_ptr().add(t * HD);
        if H == 1 {
            let mut acc = [_mm256_setzero_ps(); 4];
            for i in (0..HD).step_by(8) {
                let x = _mm256_loadu_ps(q.as_ptr().add(i));
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(x, T::load(base.add(k * HD + i)), *a);
                }
            }
            for (k, a) in acc.iter().enumerate() {
                out[t + k] = sum8(*a) * scale;
            }
        } else {
            let mut acc = [_mm256_setzero_ps(); H];
            for i in (0..HD).step_by(8) {
                let k = T::load(base.add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(h * HD + i)), k, *a);
                }
            }
            for (h, a) in acc.iter().enumerate() {
                out[h * n + t] = sum8(*a) * scale;
            }
        }
        t += width;
    }
}

/// `out[h] += w[h][t] * value[t]`, the values read once for the `H` heads.
#[target_feature(enable = "avx2,fma")]
unsafe fn values<T: Cache, const H: usize>(w: &[f32], v: &[T], out: &mut [f32]) {
    let n = v.len() / HD;
    let mut t = 0;
    if H == 1 {
        while t + 4 <= n {
            let x: [__m256; 4] = std::array::from_fn(|k| _mm256_set1_ps(w[t + k]));
            let base = v.as_ptr().add(t * HD);
            for d in (0..HD).step_by(8) {
                let mut o = _mm256_loadu_ps(out.as_ptr().add(d));
                for (k, x) in x.iter().enumerate() {
                    o = _mm256_fmadd_ps(*x, T::load(base.add(k * HD + d)), o);
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(d), o);
            }
            t += 4;
        }
    } else {
        while t < n {
            let x: [__m256; H] = std::array::from_fn(|h| _mm256_set1_ps(w[h * n + t]));
            let base = v.as_ptr().add(t * HD);
            for d in (0..HD).step_by(8) {
                let value = T::load(base.add(d));
                for (h, x) in x.iter().enumerate() {
                    let o = out.as_mut_ptr().add(h * HD + d);
                    _mm256_storeu_ps(o, _mm256_fmadd_ps(*x, value, _mm256_loadu_ps(o)));
                }
            }
            t += 1;
        }
    }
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

/// One token of ten layers for `H` heads over the positions of each cache, the positions cut among `threads`. (The softmax is per part here: the arithmetic is the same.)
fn token<T: Cache, const H: usize>(q: &[f32], caches: &[(Vec<T>, Vec<T>)], threads: usize) -> f32 {
    // the threads are started once a token (not once a layer): each reads its stretch of every layer
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|i| {
                s.spawn(move || {
                    let mut sink = 0.;
                    for (k, v) in caches {
                        let per = (k.len() / HD).div_ceil(threads).next_multiple_of(4);
                        let Some((k, v)) = k.chunks(per * HD).nth(i).zip(v.chunks(per * HD).nth(i)) else { continue };
                        // in stretches, so that a stretch's scores stay in the first cache
                        let mut out = [0_f32; HEADS * HD];
                        for (k, v) in k.chunks(512 * HD).zip(v.chunks(512 * HD)) {
                            let n = k.len() / HD;
                            let mut w = [0_f32; 512 * HEADS];
                            let w = &mut w[..n * H];
                            // SAFETY: AVX2 and FMA are there (the program is built for this CPU), the slices have the sizes the kernels read.
                            unsafe { scores::<T, H>(q, k, 0.0625, w) };
                            w.chunks_mut(n).for_each(softmax);
                            unsafe { values::<T, H>(w, v, &mut out) };
                        }
                        sink += out[3];
                    }
                    sink
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum::<f32>()
    })
}

fn run<T: Cache>(name: &str, positions: usize, threads: usize, q: &[f32]) {
    let mut seed = 1_u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        T::of((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
    };
    let mut make = |n: usize| (0..LAYERS).map(|_| ((0..n * HD).map(|_| next()).collect::<Vec<T>>(), (0..n * HD).map(|_| next()).collect::<Vec<T>>())).collect::<Vec<_>>();
    let best = |f: &mut dyn FnMut()| {
        (0..9).map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
    };
    let mut sink = 0.;
    let split = {
        let caches = make(positions / HEADS);
        best(&mut || sink += token::<T, HEADS>(q, &caches, threads))
    };
    let whole = {
        let caches = make(positions);
        best(&mut || sink += token::<T, 1>(q, &caches, threads))
    };
    let mb = |n: usize| (LAYERS * n * HD * 2 * std::mem::size_of::<T>()) as f64 / 1e6;
    println!("{positions:>7} positions {name} {threads} threads: as today {whole:8.2} ms ({:7.0} MB read), split among 8 {split:8.2} ms ({:6.0} MB read), {:.1} times   (check {})", mb(positions), mb(positions / HEADS), whole / split, sink.is_finite());
}

fn main() {
    let mut args = std::env::args().skip(1);
    let positions: usize = args.next().map_or(32_768, |v| v.parse().unwrap());
    let threads: usize = args.next().map_or(2, |v| v.parse().unwrap());
    let q: Vec<f32> = (0..HEADS * HD).map(|i| ((i * 37 % 101) as f32 / 101. - 0.5) * 0.3).collect();
    run::<f32>("f32 ", positions, threads, &q);
    run::<u16>("bf16", positions, threads, &q);
}
