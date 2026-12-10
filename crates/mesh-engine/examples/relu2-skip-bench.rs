//! Development-only (ADR 0100): what skipping the zero neurons of a squared-ReLU expert costs and saves, at the real widths of Nemotron 3 Nano (hidden 2688, expert width 1856, BF16).
//!
//! An expert is `y = W_down * relu(W_up * x)^2`. Where a neuron's activation is exactly zero its row of `W_down` adds nothing: `y[h] = y[h] + 0 * w` leaves `y[h]` as it was, so the
//! rows of the zero neurons can be skipped and every result stays the same bit for bit. The up projection has to be read in full to know which neurons are zero. The down matrix is held
//! neuron-major (the 2688 weights of one neuron one after the other) so that a skipped neuron is a skipped contiguous block of 5.4 KB; in the usual layout (the 1856 weights of one
//! output one after the other) the same neurons are scattered through every cache line and nothing is saved.
//!
//! This bench makes the weights up (their values do not change the bytes read), cycles through 96 different experts (1.9 GB) so that every call reads its weights cold from memory as
//! an owner of the ring does, sets the activations with the fraction of zeros asked (each neuron zero with that probability, independently in every row: the union over several rows
//! of a pass is then the worst case), checks that the skipping result equals the dense loop's bit for bit, and times the three parts. Nothing is a measurement of the real zeros of the
//! real model: that fraction is read from the literature for other models (84 to 98 percent) and not yet measured on Nemotron.
//!
//!     cargo run --release -p mesh-engine --example relu2-skip-bench -- [THREADS ...]
#![allow(clippy::needless_range_loop)]
use std::time::Instant;

const H: usize = 2688;
const I: usize = 1856;
const EXPERTS: usize = 96;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 23) as f32
    }
}
fn bf16_of(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}
fn f32_of(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(y: &mut [f32], row: &[u16], a: f32) {
    use std::arch::x86_64::*;
    let av = _mm256_set1_ps(a);
    let mut i = 0;
    while i < y.len() {
        let w16 = unsafe { _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i) };
        let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
        let yv = unsafe { _mm256_loadu_ps(y.as_ptr().add(i)) };
        // a multiplication and then an addition, nothing fused
        unsafe {
            _mm256_storeu_ps(
                y.as_mut_ptr().add(i),
                _mm256_add_ps(yv, _mm256_mul_ps(av, w)),
            )
        };
        i += 8;
    }
}
fn axpy_plain(y: &mut [f32], row: &[u16], a: f32) {
    for (t, &w) in y.iter_mut().zip(row) {
        *t += a * f32_of(w);
    }
}
fn axpy(y: &mut [f32], row: &[u16], a: f32, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: the CPU has AVX2 (checked by the caller) and `y` is a multiple of eight long.
        unsafe { axpy_avx2(y, row, a) };
        return;
    }
    let _ = avx2;
    axpy_plain(y, row, a);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(row: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i < x.len() {
        for k in 0..4 {
            let w16 = unsafe { _mm_loadu_si128(row.as_ptr().add(i + 8 * k) as *const __m128i) };
            let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
            let xv = unsafe { _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)) };
            acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(w, xv));
        }
        i += 32;
    }
    let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut lanes = [0_f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), s) };
    lanes.iter().sum()
}
fn dot(row: &[u16], x: &[f32], avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: the CPU has AVX2 and `x` is a multiple of 32 long.
        return unsafe { dot_avx2(row, x) };
    }
    let _ = avx2;
    row.iter().zip(x).map(|(&w, &v)| f32_of(w) * v).sum()
}

/// The up projection of `rows` input rows through every neuron: `u[r * I + j]`. The weights of a neuron are read once for all the rows.
fn up(wu: &[u16], x: &[f32], rows: usize, threads: usize, avx2: bool) -> Vec<f32> {
    let per = I.div_ceil(threads);
    let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (j0, j1) = (t * per, ((t + 1) * per).min(I));
                    let mut out = vec![0_f32; rows * (j1 - j0)];
                    for j in j0..j1 {
                        let row = &wu[j * H..(j + 1) * H];
                        for r in 0..rows {
                            out[r * (j1 - j0) + (j - j0)] = dot(row, &x[r * H..(r + 1) * H], avx2);
                        }
                    }
                    (j0, out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut u = vec![0_f32; rows * I];
    for (j0, out) in parts {
        let width = out.len() / rows;
        for r in 0..rows {
            u[r * I + j0..r * I + j0 + width].copy_from_slice(&out[r * width..(r + 1) * width]);
        }
    }
    u
}

/// The down projection from the neurons `js` of the activations `act[r * I + j]`: `y[r * H + h] += act * w[j][h]`, the neurons in the order of `js`. With `skip_zero` a row whose activation is
/// zero is not touched. The output columns are shared among the threads (each thread keeps the order of the neurons for its columns).
fn down(
    wd: &[u16],
    act: &[f32],
    rows: usize,
    js: &[usize],
    skip_zero: bool,
    threads: usize,
    avx2: bool,
) -> Vec<f32> {
    let per = H / threads;
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (h0, h1) = (t * per, (t + 1) * per);
                    let mut local = vec![0_f32; rows * per];
                    for &j in js {
                        let row = &wd[j * H + h0..j * H + h1];
                        for r in 0..rows {
                            let a = act[r * I + j];
                            if skip_zero && a == 0. {
                                continue;
                            }
                            axpy(&mut local[r * per..(r + 1) * per], row, a, avx2);
                        }
                    }
                    local
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut y = vec![0_f32; rows * H];
    for (t, local) in parts.into_iter().enumerate() {
        for r in 0..rows {
            y[r * H + t * per..r * H + (t + 1) * per]
                .copy_from_slice(&local[r * per..(r + 1) * per]);
        }
    }
    y
}

fn main() {
    let threads_list: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let threads_list = if threads_list.is_empty() {
        vec![1, 4]
    } else {
        threads_list
    };
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    // the weights: EXPERTS experts of two BF16 matrices of I x H (the up matrix neuron-major as it is stored, the down matrix repacked neuron-major)
    let mut rng = Lcg(0x5eed);
    let block: Vec<u16> = (0..1 << 16).map(|_| bf16_of(rng.unit() - 0.5)).collect();
    let fill = |e: usize, salt: usize| -> Vec<u16> {
        (0..I * H)
            .map(|i| block[(i.wrapping_mul(7) + e * 13 + salt * 101) & 0xFFFF])
            .collect()
    };
    println!(
        "building {EXPERTS} experts of {:.1} MB ...",
        2.0 * (I * H * 2) as f64 / 1e6
    );
    let wu: Vec<Vec<u16>> = (0..EXPERTS).map(|e| fill(e, 1)).collect();
    let wd: Vec<Vec<u16>> = (0..EXPERTS).map(|e| fill(e, 2)).collect();
    println!(
        "AVX2 {avx2}; hidden {H}, expert width {I}; one expert = up {:.2} MB + down {:.2} MB in BF16; every call reads a different expert (1.9 GB in all), so cold\n",
        (I * H * 2) as f64 / 1e6,
        (I * H * 2) as f64 / 1e6
    );
    for &threads in &threads_list {
        for &rows in &[1usize, 4, 6] {
            let x: Vec<f32> = (0..rows * H).map(|_| rng.unit() - 0.5).collect();
            // up projection, dense in every case
            let reps = 2 * EXPERTS;
            let started = Instant::now();
            let mut sink = 0_f32;
            for k in 0..reps {
                let u = up(&wu[k % EXPERTS], &x, rows, threads, avx2);
                sink += u[(k * 31) % u.len()];
            }
            let t_up = started.elapsed().as_secs_f64() / reps as f64;
            std::hint::black_box(sink);
            for &s in &[0.0_f64, 0.5, 0.84, 0.90, 0.95, 0.98] {
                // activations with a fraction `s` of exact zeros in every row
                let act: Vec<f32> = (0..rows * I)
                    .map(|_| {
                        if (rng.unit() as f64) < s {
                            0.
                        } else {
                            rng.unit() * 2. + 0.05
                        }
                    })
                    .collect();
                let all: Vec<usize> = (0..I).collect();
                let union: Vec<usize> = (0..I)
                    .filter(|&j| (0..rows).any(|r| act[r * I + j] != 0.))
                    .collect();
                // the same bits
                let dense_y = down(&wd[0], &act, rows, &all, false, threads, avx2);
                let skip_y = down(&wd[0], &act, rows, &union, true, threads, avx2);
                let same = dense_y
                    .iter()
                    .zip(&skip_y)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "skipping changed a bit (rows {rows}, zeros {s})");
                let time = |js: &[usize], skip: bool| {
                    let started = Instant::now();
                    let mut sink = 0_f32;
                    for k in 0..reps {
                        let y = down(&wd[k % EXPERTS], &act, rows, js, skip, threads, avx2);
                        sink += y[(k * 17) % y.len()];
                    }
                    std::hint::black_box(sink);
                    started.elapsed().as_secs_f64() / reps as f64
                };
                let t_dense = time(&all, false);
                let t_skip = time(&union, true);
                let bytes_dense = (I * H * 2) as f64;
                let bytes_skip = (union.len() * H * 2) as f64;
                println!(
                    "threads {threads} rows {rows} zeros {:4.0}% (neurons read {:5.1}%): up {:6.3} ms | down dense {:6.3} ms ({:5.1} GB/s), skipping {:6.3} ms ({:5.1} GB/s) = x{:4.2} | expert up+down {:6.3} ms -> {:6.3} ms = x{:4.2} | same bits",
                    s * 100.,
                    100. * union.len() as f64 / I as f64,
                    t_up * 1e3,
                    t_dense * 1e3,
                    bytes_dense / t_dense / 1e9,
                    t_skip * 1e3,
                    bytes_skip / t_skip / 1e9,
                    t_dense / t_skip,
                    (t_up + t_dense) * 1e3,
                    (t_up + t_skip) * 1e3,
                    (t_up + t_dense) / (t_up + t_skip),
                );
            }
            println!();
        }
    }
}
