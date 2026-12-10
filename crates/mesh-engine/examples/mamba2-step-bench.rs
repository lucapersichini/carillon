//! Development-only (ADR 0100): one owner's share of the 23 Mamba-2 layers of Nemotron 3 Nano for a decode step (one row, or the rows of a pass of guesses), at the real widths, on a CPU.
//!
//! The share of one of 16 owners: 4 of the 64 heads (head width 64, state 128), the 8 groups of B and C of which one serves those 4 heads, hidden 2688. Per layer the owner reads its rows of
//! the input projection (z 256, x 256, B 128, C 128, dt 4 = 772 rows of 2688 weights) and its columns of the output projection (2688 rows of 256 weights): 5.5 MB in BF16, 127 MB for the 23
//! layers a token goes through (one exchange a layer: the owners' partial outputs are added at the hub, as for the attention shards). The step of a layer is: RMS norm of the input row, the
//! input projection, the causal convolution of width 4 over x, B and C with its 3-position state and SiLU, `dt = softplus(dt + bias)`, `dA = exp(dt * A)`, the state update of every head
//! `S = dA * S + (dt * x) outer B` and its read-out `y = S . C + D * x` (a state of 64 x 128 floats a head), the gate `y * silu(z)`, the RMS norm of the owner's 256 values and the output projection.
//! The rows of a pass go through the recurrence one after the other (each row's state is the previous row's).
//!
//! The weights are made up (their values do not change the bytes read or the time), the input is noise; what is measured is the time of the 23 layers for the owner, the split among the input
//! projection, the recurrence and the output projection, and that the result is the same bit for bit when the bodies are compiled plain, with AVX2 (no FMA) and split among threads.
//!
//!     cargo run --release -p mesh-engine --example mamba2-step-bench -- [THREADS ...]
// The loops index the arrays the way the kernels they stand for do (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use std::time::Instant;

const HID: usize = 2688;
const HEADS: usize = 4;
const HD: usize = 64;
const ST: usize = 128;
const XD: usize = HEADS * HD; // 256
const CONV_CH: usize = XD + 2 * ST; // x, B, C: 512
const IN_ROWS: usize = 2 * XD + 2 * ST + HEADS; // z, x, B, C, dt: 772
const KERNEL: usize = 4;
const LAYERS: usize = 23;

struct Lcg(u64);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / (1u64 << 24) as f32
    }
}
fn bf16_of(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}
fn f32_of(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    (1. + x.exp()).ln()
}

struct Layer {
    w_in: Vec<u16>,
    w_out: Vec<u16>,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    dt_bias: [f32; HEADS],
    a_log: [f32; HEADS],
    d: [f32; HEADS],
    norm: Vec<f32>,
    pre: Vec<f32>,
    ssm: Vec<f32>,
    conv: Vec<f32>,
}

/// A dot product of a BF16 row with an f32 vector in a fixed order (four accumulators of eight lanes, then a fixed tree), so that every compilation gives the same bits.
#[inline(always)]
fn dot_body(row: &[u16], x: &[f32]) -> f32 {
    let mut acc = [[0_f32; 8]; 4];
    let (wchunks, _) = row.as_chunks::<32>();
    let (xchunks, _) = x.as_chunks::<32>();
    for (wc, xc) in wchunks.iter().zip(xchunks) {
        for k in 0..4 {
            for l in 0..8 {
                acc[k][l] += f32_of(wc[8 * k + l]) * xc[8 * k + l];
            }
        }
    }
    let mut lanes = [0_f32; 8];
    for l in 0..8 {
        lanes[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}
/// The weight rows `j0..j1` of a matrix of `cols` columns against `rows` input rows: `out[r * (j1 - j0) + (j - j0)]`.
#[inline(always)]
fn proj_body(
    w: &[u16],
    cols: usize,
    j0: usize,
    j1: usize,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    for j in j0..j1 {
        let row = &w[j * cols..(j + 1) * cols];
        for r in 0..rows {
            out[r * (j1 - j0) + (j - j0)] = dot_body(row, &x[r * cols..(r + 1) * cols]);
        }
    }
}
fn proj_plain(
    w: &[u16],
    cols: usize,
    j0: usize,
    j1: usize,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    proj_body(w, cols, j0, j1, x, rows, out)
}
/// The same dot product with the lanes written out (the same four accumulators and the same tree, so the same bits as `dot_body`).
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
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn proj_avx2(
    w: &[u16],
    cols: usize,
    j0: usize,
    j1: usize,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    for j in j0..j1 {
        let row = &w[j * cols..(j + 1) * cols];
        for r in 0..rows {
            out[r * (j1 - j0) + (j - j0)] = unsafe { dot_avx2(row, &x[r * cols..(r + 1) * cols]) };
        }
    }
}
/// `out[r * n + j]` for the `n` weight rows of `w`, the rows split among `threads`.
fn project(
    w: &[u16],
    cols: usize,
    n: usize,
    x: &[f32],
    rows: usize,
    threads: usize,
    avx2: bool,
) -> Vec<f32> {
    let per = n.div_ceil(threads);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (j0, j1) = (t * per, ((t + 1) * per).min(n));
                    let mut out = vec![0_f32; rows * (j1 - j0)];
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: the CPU has AVX2 (checked by the caller).
                        unsafe { proj_avx2(w, cols, j0, j1, x, rows, &mut out) };
                        return (j0, j1, out);
                    }
                    let _ = avx2;
                    proj_plain(w, cols, j0, j1, x, rows, &mut out);
                    (j0, j1, out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut y = vec![0_f32; rows * n];
    for (j0, j1, out) in parts {
        for r in 0..rows {
            y[r * n + j0..r * n + j1].copy_from_slice(&out[r * (j1 - j0)..(r + 1) * (j1 - j0)]);
        }
    }
    y
}

/// The convolution, the recurrence and the gated norm of `rows` rows through one layer (the rows one after the other): `proj[r * IN_ROWS ..]` in, `yn[r * XD ..]` out.
#[inline(always)]
fn recurrence_body(l: &mut Layer, proj: &[f32], rows: usize, yn: &mut [f32]) {
    for r in 0..rows {
        let p = &proj[r * IN_ROWS..(r + 1) * IN_ROWS];
        let (z, xbc_in, dt_in) = (&p[0..XD], &p[XD..XD + CONV_CH], &p[XD + CONV_CH..]);
        let mut xbc = [0_f32; CONV_CH];
        for c in 0..CONV_CH {
            let mut acc = l.conv_b[c];
            for k in 0..KERNEL - 1 {
                acc += l.conv_w[c * KERNEL + k] * l.conv[k * CONV_CH + c];
            }
            acc += l.conv_w[c * KERNEL + KERNEL - 1] * xbc_in[c];
            xbc[c] = silu(acc);
        }
        for k in 0..KERNEL - 2 {
            for c in 0..CONV_CH {
                l.conv[k * CONV_CH + c] = l.conv[(k + 1) * CONV_CH + c];
            }
        }
        l.conv[(KERNEL - 2) * CONV_CH..(KERNEL - 1) * CONV_CH].copy_from_slice(xbc_in);
        let (x, bc) = xbc.split_at(XD);
        let (b, c) = bc.split_at(ST);
        let mut y = [0_f32; XD];
        for h in 0..HEADS {
            let dt = softplus(dt_in[h] + l.dt_bias[h]);
            let da = (dt * -(l.a_log[h].exp())).exp();
            for q in 0..HD {
                let s = &mut l.ssm[(h * HD + q) * ST..(h * HD + q + 1) * ST];
                let xv = dt * x[h * HD + q];
                let mut lanes = [0_f32; 8];
                let mut n = 0;
                while n < ST {
                    for k in 0..8 {
                        s[n + k] = da * s[n + k] + xv * b[n + k];
                        lanes[k] += s[n + k] * c[n + k];
                    }
                    n += 8;
                }
                let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                    + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
                y[h * HD + q] = sum + l.d[h] * x[h * HD + q];
            }
        }
        let mut gated = [0_f32; XD];
        let mut mean = 0_f32;
        for j in 0..XD {
            gated[j] = y[j] * silu(z[j]);
            mean += gated[j] * gated[j];
        }
        let scale = 1. / (mean / XD as f32 + 1e-5).sqrt();
        for j in 0..XD {
            yn[r * XD + j] = gated[j] * scale * l.norm[j];
        }
    }
}
fn recurrence_plain(l: &mut Layer, proj: &[f32], rows: usize, yn: &mut [f32]) {
    recurrence_body(l, proj, rows, yn)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn recurrence_avx2(l: &mut Layer, proj: &[f32], rows: usize, yn: &mut [f32]) {
    recurrence_body(l, proj, rows, yn)
}

#[derive(Default, Clone, Copy)]
struct Phase {
    input: f64,
    recurrence: f64,
    output: f64,
}
/// One layer for `rows` rows of the residual stream `x` (the owner's partial output in `out`).
fn layer_step(
    l: &mut Layer,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
    threads: usize,
    avx2: bool,
    ph: &mut Phase,
) {
    let mut xn = vec![0_f32; rows * HID];
    for r in 0..rows {
        let row = &x[r * HID..(r + 1) * HID];
        let scale = 1. / (row.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-5).sqrt();
        for j in 0..HID {
            xn[r * HID + j] = row[j] * scale * l.pre[j];
        }
    }
    let started = Instant::now();
    let proj = project(&l.w_in, HID, IN_ROWS, &xn, rows, threads, avx2);
    ph.input += started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut yn = vec![0_f32; rows * XD];
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: the CPU has AVX2 (checked by the caller).
        unsafe { recurrence_avx2(l, &proj, rows, &mut yn) };
    } else {
        recurrence_plain(l, &proj, rows, &mut yn);
    }
    #[cfg(not(target_arch = "x86_64"))]
    recurrence_plain(l, &proj, rows, &mut yn);
    ph.recurrence += started.elapsed().as_secs_f64();
    let started = Instant::now();
    let y = project(&l.w_out, XD, HID, &yn, rows, threads, avx2);
    out.copy_from_slice(&y);
    ph.output += started.elapsed().as_secs_f64();
}

fn make_layer(rng: &mut Lcg) -> Layer {
    let mut w = |n: usize, scale: f32| -> Vec<u16> {
        (0..n)
            .map(|_| bf16_of((rng.unit() - 0.5) * scale))
            .collect()
    };
    let w_in = w(IN_ROWS * HID, 0.1);
    let w_out = w(HID * XD, 0.1);
    let mut f = |n: usize, scale: f32, shift: f32| -> Vec<f32> {
        (0..n).map(|_| rng.unit() * scale + shift).collect()
    };
    Layer {
        w_in,
        w_out,
        conv_w: f(CONV_CH * KERNEL, 0.5, -0.1),
        conv_b: f(CONV_CH, 0.1, -0.05),
        dt_bias: [0.1, 0.2, 0.3, 0.4],
        a_log: [0.0, 0.5, 1.0, 1.5],
        d: [1.0, 1.0, 1.0, 1.0],
        norm: f(XD, 0.2, 0.9),
        pre: f(HID, 0.2, 0.9),
        ssm: vec![0.; HEADS * HD * ST],
        conv: vec![0.; (KERNEL - 1) * CONV_CH],
    }
}
fn reset(layers: &mut [Layer]) {
    for l in layers {
        l.ssm.fill(0.);
        l.conv.fill(0.);
    }
}
/// The 23 layers for one step of `rows` rows (every layer reads the same residual stream rows: the layers' outputs are not summed here, only timed and compared).
fn step(
    layers: &mut [Layer],
    x: &[f32],
    rows: usize,
    threads: usize,
    avx2: bool,
    ph: &mut Phase,
) -> Vec<f32> {
    let mut all = vec![0_f32; rows * HID];
    let mut out = vec![0_f32; rows * HID];
    for l in layers.iter_mut() {
        layer_step(l, x, rows, &mut out, threads, avx2, ph);
        for (a, o) in all.iter_mut().zip(&out) {
            *a += o;
        }
    }
    all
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
    let mut rng = Lcg(0x5eed);
    let mut layers: Vec<Layer> = (0..LAYERS).map(|_| make_layer(&mut rng)).collect();
    let bytes: usize = layers
        .iter()
        .map(|l| (l.w_in.len() + l.w_out.len()) * 2)
        .sum();
    println!(
        "AVX2 {avx2}; owner share: {HEADS} of 64 heads, {IN_ROWS} input rows of {HID}, {HID} output rows of {XD}; {:.2} MB a layer, {:.0} MB for {LAYERS} layers (BF16); state {:.0} KB a layer\n",
        bytes as f64 / LAYERS as f64 / 1e6,
        bytes as f64 / 1e6,
        (layers[0].ssm.len() + layers[0].conv.len()) as f64 * 4. / 1e3
    );
    for &rows in &[1usize, 4, 6] {
        let x: Vec<f32> = (0..rows * HID).map(|_| rng.unit() - 0.5).collect();
        // the same bits plain, AVX2 and split among threads (from the same starting state)
        reset(&mut layers);
        let mut p = Phase::default();
        let want = step(&mut layers, &x, rows, 1, false, &mut p);
        assert!(want.iter().all(|v| v.is_finite()), "non-finite output");
        for (t, a) in [(1, true), (4, true), (4, false)] {
            if a && !avx2 {
                continue;
            }
            reset(&mut layers);
            let got = step(&mut layers, &x, rows, t, a, &mut p);
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "the result differs (threads {t}, avx2 {a}, rows {rows})"
            );
        }
        for &threads in &threads_list {
            let reps = 30;
            let mut times = Vec::new();
            let mut best = Phase::default();
            for _ in 0..3 {
                reset(&mut layers);
                let mut ph = Phase::default();
                let started = Instant::now();
                for _ in 0..reps {
                    std::hint::black_box(step(&mut layers, &x, rows, threads, avx2, &mut ph));
                }
                times.push((started.elapsed().as_secs_f64() / reps as f64, ph));
            }
            times.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let (t, ph) = times[0];
            best.input = ph.input / reps as f64;
            best.recurrence = ph.recurrence / reps as f64;
            best.output = ph.output / reps as f64;
            println!(
                "rows {rows} threads {threads}: the {LAYERS} layers {:7.3} ms ({:5.1} GB/s of weights) = input projection {:6.3} + recurrence {:6.3} + output projection {:6.3} ms | same bits plain/AVX2/threads",
                t * 1e3,
                bytes as f64 / t / 1e9,
                best.input * 1e3,
                best.recurrence * 1e3,
                best.output * 1e3
            );
        }
    }
}
