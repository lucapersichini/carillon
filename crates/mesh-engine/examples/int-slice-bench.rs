//! Development-only (PERF-206): the up projection of a routed expert's slice (116 neurons of 2,688 inputs, the shape of the neuron-sliced design) in BF16 against the integer kernel of `intmat` (4-bit codes against an
//! 8-bit input), at 1, 3 and 6 rows, one thread, COLD (a bank of slices far beyond the cache and a 32 MB sweep before every timed call, as a node that streams gigabytes a token finds them) and WARM (the same slice twice,
//! the second call timed: what the kernel does when the read-ahead has brought the bytes in); and the whole slice (`Relu2Expert::forward`, up and down, the zero neurons skipped, 90.9 percent of them zero as the census
//! found) at 1 and 2 threads. Made-up weights: the figures are the kernels', not the model's.
//!
//!     cargo run --release -p mesh-engine --example int-slice-bench -- [REPS]
use mesh_engine::intmat::{IntInput, IntKernel, IntMatrix};
use mesh_engine::relu2::Relu2Expert;
use std::time::Instant;

const H: usize = 2688;
const SW: usize = 116;
const BANK: usize = 192;
const SWEEP: usize = 8 << 20; // f32 values: 32 MB

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 24
    }
    fn unit(&mut self) -> f32 {
        (self.next() & 0xFF_FFFF) as f32 / (1u32 << 24) as f32
    }
}
fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Reads and writes 32 MB so that nothing of the bank is left in the caches.
fn sweep(buffer: &mut [f32], round: usize) -> f32 {
    let mut s = 0.0;
    for (i, v) in buffer.iter_mut().enumerate() {
        *v += 1.0;
        s += *v * (i & 1) as f32;
    }
    s + round as f32
}

fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(300);
    let mut rng = Lcg(0x1d5);
    let bias = -2.0 * 0.0667 / (H as f32).sqrt();
    println!("building {BANK} slices (BF16 experts, integer experts, integer matrices) ...");
    let mut bf: Vec<Relu2Expert> = Vec::new();
    let mut ints: Vec<Relu2Expert> = Vec::new();
    let mut mats: Vec<IntMatrix> = Vec::new();
    for _ in 0..BANK {
        let up: Vec<u16> = (0..SW * H)
            .map(|_| bf16((rng.unit() - 0.5) * 0.2 + bias))
            .collect();
        let down: Vec<u16> = (0..SW * H)
            .map(|_| bf16((rng.unit() - 0.5) * 0.1))
            .collect();
        mats.push(IntMatrix::from_words(SW, H, &up).unwrap());
        let e = Relu2Expert::new(H, SW, up, down).unwrap();
        ints.push(e.with_int_up().unwrap());
        bf.push(e);
    }
    println!(
        "bytes of one slice's up matrix: BF16 {} KB, integer {} KB",
        bf[0].up_bytes() / 1024,
        ints[0].up_bytes() / 1024
    );
    let kernels: Vec<IntKernel> = IntKernel::ALL
        .into_iter()
        .filter(|k| *k != IntKernel::Plain && k.available())
        .collect();
    let mut x1 = vec![0_f32; H];
    let zero_fraction = |m: f32, x: &mut Vec<f32>| -> f64 {
        let mut r = Lcg(77);
        for v in x.iter_mut() {
            *v = m + (r.unit() - 0.5) * 0.2;
        }
        let mut out = vec![0_f32; H];
        let mut z = 0.0;
        for e in &bf[..8] {
            let st = e.forward(x, 1, true, 1, &mut out).unwrap();
            z += 1.0 - st.neurons_read as f64 / st.neurons as f64;
        }
        z / 8.0
    };
    let (mut lo, mut hi) = (0.0_f32, 2.0_f32);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if zero_fraction(mid, &mut x1) < 0.909 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m = 0.5 * (lo + hi);
    let z = zero_fraction(m, &mut x1);
    println!("input mean {m:.4}: zero fraction of a slice {z:.3}\n");
    let mut xr = vec![0_f32; 6 * H];
    for r in 0..6 {
        let mut g = Lcg(900 + r as u64);
        for i in 0..H {
            xr[r * H + i] = x1[i] + (g.unit() - 0.5) * 0.02;
        }
    }
    let mut buffer = vec![0_f32; SWEEP];
    let mut sink = 0_f32;
    let pick = |k: usize, salt: usize| (k * 37 + salt * 11 + 5) % BANK;
    println!(
        "up projection of one slice, one thread, microseconds (median of {reps}): cold | warm"
    );
    for rows in [1_usize, 3, 6] {
        let x = &xr[..rows * H];
        let inputs: Vec<IntInput> = (0..rows)
            .map(|r| IntInput::of(&x[r * H..(r + 1) * H]).unwrap())
            .collect();
        let refs: Vec<&IntInput> = inputs.iter().collect();
        let mut out = vec![0_f32; rows * SW];
        let mut pre = IntInput::zeros(H).unwrap();
        // series: 0 BF16, 1 integer through the expert (rounds the input, allocates), 2.. raw kernels (input rounded beforehand), last: the rounding of the input alone (warm input)
        let n_series = 2 + kernels.len() + 1;
        let mut cold: Vec<Vec<f64>> = vec![Vec::new(); n_series];
        let mut warm: Vec<Vec<f64>> = vec![Vec::new(); n_series];
        for k in 0..reps + 20 {
            for s in 0..n_series {
                let at = pick(k, s);
                let mut run = |sink: &mut f32| match s {
                    0 => *sink += bf[at].up_projection(x, rows, 1).unwrap()[k % SW],
                    1 => *sink += ints[at].up_projection(x, rows, 1).unwrap()[k % SW],
                    s if s < 2 + kernels.len() => {
                        mats[at].project(kernels[s - 2], &refs, &mut out).unwrap();
                        *sink += out[k % out.len()];
                    }
                    _ => {
                        for r in 0..rows {
                            pre.set(&x[r * H..(r + 1) * H]).unwrap();
                        }
                    }
                };
                sink += sweep(&mut buffer, k);
                let t0 = Instant::now();
                run(&mut sink);
                let c = t0.elapsed().as_secs_f64() * 1e6;
                let t1 = Instant::now();
                run(&mut sink);
                let w = t1.elapsed().as_secs_f64() * 1e6;
                if k >= 20 {
                    cold[s].push(c);
                    warm[s].push(w);
                }
            }
        }
        let name = |s: usize| -> String {
            match s {
                0 => "BF16".to_string(),
                1 => "integer (expert path)".to_string(),
                s if s < 2 + kernels.len() => format!("kernel {}", kernels[s - 2].name()),
                _ => "input rounding alone".to_string(),
            }
        };
        print!("  {rows} rows:");
        for s in 0..n_series {
            print!(
                " {} {:.1} | {:.1};",
                name(s),
                median(&mut cold[s]),
                median(&mut warm[s])
            );
        }
        println!();
    }
    println!("\nthe whole slice (up and down, zero neurons skipped), microseconds (median, cold):");
    for threads in [1_usize, 2] {
        for rows in [1_usize, 3, 6] {
            let x = &xr[..rows * H];
            let mut out = vec![0_f32; rows * H];
            let (mut t_bf, mut t_int) = (Vec::new(), Vec::new());
            for k in 0..reps + 20 {
                sink += sweep(&mut buffer, k);
                let t0 = Instant::now();
                bf[pick(k, 0)]
                    .forward(x, rows, true, threads, &mut out)
                    .unwrap();
                let d_bf = t0.elapsed().as_secs_f64() * 1e6;
                sink += out[k % out.len()];
                sink += sweep(&mut buffer, k);
                let t1 = Instant::now();
                ints[pick(k, 1)]
                    .forward(x, rows, true, threads, &mut out)
                    .unwrap();
                let d_int = t1.elapsed().as_secs_f64() * 1e6;
                sink += out[(k * 3) % out.len()];
                if k >= 20 {
                    t_bf.push(d_bf);
                    t_int.push(d_int);
                }
            }
            let (a, b) = (median(&mut t_bf), median(&mut t_int));
            println!(
                "  {threads} thread(s), {rows} rows: BF16 {a:6.1} | integer up {b:6.1} ({:+.0}%)",
                100.0 * (b / a - 1.0)
            );
        }
    }
    std::hint::black_box(sink);
}
