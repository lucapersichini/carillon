//! Development-only (PERF-200): the busiest PC's routed-expert work in one MoE layer at ONE row, as the 3-copies design does it (one whole expert, 1,856 neurons) against the neuron-sliced design (a slice of 1/16 of the
//! neurons of each of the 6 chosen experts: 6 calls of 116 neurons, or one call over the 6 slices laid out together), with the real kernel (`Relu2Expert::forward`), the real widths (hidden 2,688, expert width 1,856,
//! BF16), 90.9 percent of the neurons zero (the census's fraction; the input is calibrated to it), every call cold (the banks are far larger than the cache). PERF-177 timed this design in the emulator at one thread with one
//! call per slice and found it equal at one row; "a slice kernel that batches a layer's slices" was not measured. Made-up weights: the figures are the kernel's, not the model's.
//!
//!     cargo run --release -p mesh-engine --example slice-vs-expert-bench -- [REPS] [CASES_FILE]
//! With a cases file (lines `R copies c1 c2 .. slices c1 c2 ..`: for R consecutive tokens of the real routes, the row counts of the experts the busiest PC computes with 3 copies and of every distinct expert, see
//! the scratch generator in PERF-200) it also times whole passes of R rows: the copies' busiest PC against a sliced PC, every call given only the rows that chose its expert.
use mesh_engine::relu2::Relu2Expert;
use std::time::Instant;

const H: usize = 2688;
const I: usize = 1856;
const SLICES: usize = 16;
const SW: usize = I / SLICES; // 116 neurons of an expert on each PC
const TOP: usize = 6;
const COPY_BANK: usize = 8; // whole experts (20 MB each) cycled: far beyond the cache
const SLICE_BANK: usize = 128; // the slices of every expert of a layer, as a PC holds them (1.24 MB each)
const SETS: usize = 24; // fixed sets of 6 slices laid out together, cycled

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

struct Blocks {
    up: Vec<u16>,
    down: Vec<u16>,
}
impl Blocks {
    fn new(rng: &mut Lcg) -> Self {
        let bias = -2.0 * 0.0667 / (H as f32).sqrt();
        Self {
            up: (0..1 << 16)
                .map(|_| bf16((rng.unit() - 0.5) * 0.2 + bias))
                .collect(),
            down: (0..1 << 16)
                .map(|_| bf16((rng.unit() - 0.5) * 0.1))
                .collect(),
        }
    }
    fn expert(&self, width: usize, salt: usize) -> Relu2Expert {
        let fill = |b: &[u16], s: usize| -> Vec<u16> {
            (0..width * H)
                .map(|i| b[(i.wrapping_mul(7) + salt * 13 + s * 101) & 0xFFFF])
                .collect()
        };
        Relu2Expert::new(H, width, fill(&self.up, 1), fill(&self.down, 2)).unwrap()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(600);
    let mut rng = Lcg(0x51ce);
    let blocks = Blocks::new(&mut rng);
    println!(
        "building: {COPY_BANK} whole experts, {SLICE_BANK} slices, {SETS} sets of {TOP} slices ..."
    );
    let whole: Vec<Relu2Expert> = (0..COPY_BANK).map(|e| blocks.expert(I, e)).collect();
    let slices: Vec<Relu2Expert> = (0..SLICE_BANK)
        .map(|e| blocks.expert(SW, 1000 + e))
        .collect();
    let sets: Vec<Relu2Expert> = (0..SETS)
        .map(|e| blocks.expert(TOP * SW, 5000 + e))
        .collect();
    // the input: a positive mean so that the up projection (negative-mean weights) is mostly negative; calibrated to 90.9 percent of the whole expert's neurons zero
    let mut out = vec![0_f32; H];
    let mut x = vec![0_f32; H];
    let zero_fraction = |m: f32, x: &mut Vec<f32>, out: &mut Vec<f32>| -> f64 {
        let mut r = Lcg(77);
        for v in x.iter_mut() {
            *v = m + (r.unit() - 0.5) * 0.2;
        }
        let st = whole[0].forward(x, 1, true, 1, out).unwrap();
        1.0 - st.neurons_read as f64 / st.neurons as f64
    };
    let (mut lo, mut hi) = (0.0_f32, 2.0_f32);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        // a larger mean pushes more pre-activations negative: more zeros
        if zero_fraction(mid, &mut x, &mut out) < 0.909 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m = 0.5 * (lo + hi);
    let z = zero_fraction(m, &mut x, &mut out);
    let zs: f64 = (0..4)
        .map(|k| {
            let st = slices[k].forward(&x, 1, true, 1, &mut out).unwrap();
            1.0 - st.neurons_read as f64 / st.neurons as f64
        })
        .sum::<f64>()
        / 4.0;
    println!("input mean {m:.4}: zero fraction of a whole expert {z:.3}, of a slice {zs:.3}");
    let up_whole = (I * H * 2) as f64;
    let up_slice = (SW * H * 2) as f64;
    println!(
        "bytes read one row: whole expert up {:.2} MB + down about {:.2} MB; six slices up {:.2} MB + down about {:.2} MB\n",
        up_whole / 1e6,
        up_whole * (1.0 - z) / 1e6,
        TOP as f64 * up_slice / 1e6,
        TOP as f64 * up_slice * (1.0 - zs) / 1e6
    );
    for &threads in &[1usize, 2, 4] {
        let mut t_whole = Vec::new();
        let mut t_slices = Vec::new();
        let mut t_batched = Vec::new();
        let mut acc = vec![0_f32; H];
        let mut tmp = vec![0_f32; H];
        let mut sink = 0_f32;
        // interleaved in one loop so that the machine's state is the same for all three
        for k in 0..reps + 40 {
            let t0 = Instant::now();
            whole[k % COPY_BANK]
                .forward(&x, 1, true, threads, &mut out)
                .unwrap();
            let a = t0.elapsed().as_secs_f64() * 1e6;
            sink += out[k % H];
            // six distinct slices of the 128, as six chosen experts' slices
            let mut pick = [0usize; TOP];
            let mut n = 0;
            while n < TOP {
                let c = (rng.next() as usize) % SLICE_BANK;
                if !pick[..n].contains(&c) {
                    pick[n] = c;
                    n += 1;
                }
            }
            let t1 = Instant::now();
            acc.fill(0.);
            for &c in &pick {
                slices[c].forward(&x, 1, true, threads, &mut tmp).unwrap();
                for (a, t) in acc.iter_mut().zip(&tmp) {
                    *a += t;
                }
            }
            let b = t1.elapsed().as_secs_f64() * 1e6;
            sink += acc[k % H];
            let t2 = Instant::now();
            sets[k % SETS]
                .forward(&x, 1, true, threads, &mut out)
                .unwrap();
            let c = t2.elapsed().as_secs_f64() * 1e6;
            sink += out[(k * 3) % H];
            if k >= 40 {
                t_whole.push(a);
                t_slices.push(b);
                t_batched.push(c);
            }
        }
        std::hint::black_box(sink);
        let (a, b, c) = (
            median(&mut t_whole),
            median(&mut t_slices),
            median(&mut t_batched),
        );
        println!(
            "threads {threads}: one whole expert (3-copies busiest PC) {a:7.1} us | six slices, six calls {b:7.1} us ({:+.0}%) | six slices in one call (laid out together) {c:7.1} us ({:+.0}%)",
            100.0 * (b / a - 1.0),
            100.0 * (c / a - 1.0)
        );
    }
    if let Some(path) = std::env::args().nth(2) {
        cases(&path, &x, &whole, &slices, &mut rng);
    }
}

/// Whole-layer timings with the real routes' row counts, 2 threads (the base), copies against slices interleaved case by case.
fn cases(path: &str, x1: &[f32], whole: &[Relu2Expert], slices: &[Relu2Expert], rng: &mut Lcg) {
    let text = std::fs::read_to_string(path).expect("cases file");
    // 8 rows of input: the calibrated row with other noise on each (the union of the rows' active neurons is then the worst case for both designs)
    let mut xr = vec![0_f32; 8 * H];
    for r in 0..8 {
        let mut g = Lcg(900 + r as u64);
        for i in 0..H {
            xr[r * H + i] = x1[i] + (g.unit() - 0.5) * 0.02;
        }
    }
    let mut out = vec![0_f32; 8 * H];
    let mut by_r: std::collections::BTreeMap<usize, Vec<(f64, f64)>> = Default::default();
    let threads = 2;
    let (mut w_at, mut s_at) = (0_usize, 0_usize);
    let mut sink = 0_f32;
    println!("
whole layers from the real routes, 2 threads, microseconds a layer's routed-expert work (median / mean over the cases): busiest PC with 3 copies | a sliced PC");
    for (n, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let rest: Vec<&str> = it.collect();
        let sp = rest.iter().position(|w| *w == "slices").unwrap();
        let copies: Vec<usize> = rest[1..sp].iter().map(|w| w.parse().unwrap()).collect();
        let sl: Vec<usize> = rest[sp + 1..].iter().map(|w| w.parse().unwrap()).collect();
        let run_copies = |w_at: &mut usize, out: &mut [f32], sink: &mut f32| -> f64 {
            let t = Instant::now();
            for &k in &copies {
                whole[*w_at % COPY_BANK]
                    .forward(&xr[..k * H], k, true, threads, &mut out[..k * H])
                    .unwrap();
                *w_at += 1;
                *sink += out[0];
            }
            t.elapsed().as_secs_f64() * 1e6
        };
        let run_slices = |s_at: &mut usize, out: &mut [f32], sink: &mut f32| -> f64 {
            let t = Instant::now();
            for &k in &sl {
                slices[(*s_at * 37 + 11) % SLICE_BANK]
                    .forward(&xr[..k * H], k, true, threads, &mut out[..k * H])
                    .unwrap();
                *s_at += 1;
                *sink += out[1];
            }
            t.elapsed().as_secs_f64() * 1e6
        };
        let _ = rng.next();
        // alternate the order so that neither always goes second
        let (a, b) = if n % 2 == 0 {
            let a = run_copies(&mut w_at, &mut out, &mut sink);
            let b = run_slices(&mut s_at, &mut out, &mut sink);
            (a, b)
        } else {
            let b = run_slices(&mut s_at, &mut out, &mut sink);
            let a = run_copies(&mut w_at, &mut out, &mut sink);
            (a, b)
        };
        if n >= 30 {
            by_r.entry(r).or_default().push((a, b));
        }
    }
    std::hint::black_box(sink);
    for (r, v) in &by_r {
        let mut a: Vec<f64> = v.iter().map(|p| p.0).collect();
        let mut b: Vec<f64> = v.iter().map(|p| p.1).collect();
        let (ma, mb) = (
            a.iter().sum::<f64>() / a.len() as f64,
            b.iter().sum::<f64>() / b.len() as f64,
        );
        let (da, db) = (median(&mut a), median(&mut b));
        println!(
            "R = {r}: copies {da:7.1} / {ma:7.1} us | slices {db:7.1} / {mb:7.1} us ({:+.0}% median, {:+.0}% mean) -> over 23 MoE layers {:+.2} ms",
            100.0 * (db / da - 1.0),
            100.0 * (mb / ma - 1.0),
            (mb - ma) * 23.0 / 1000.0
        );
    }
}
