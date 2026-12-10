//! Development-only (ADR 0100, after the independent study): what an expert of Qwen3-30B-A3B costs when its weights are already in the cache against when they are in memory.
//!
//! The study's idea 4 is that an owner could read the experts a layer is likely to ask for while it waits for the attention of that layer, so that the experts' ask finds them
//! warm. Its rule was written before this reading: a warm gain of 1.3 times or more builds the prefetch, less closes the idea whatever the hit rate of the guess. The bound
//! is measured here without any guess: the same three projections of an expert (gate and up 768 x 2048, down 2048 x 768, the real shape), in the layout the owners hold
//! (`split12`, 12 bits a weight) and in plain BF16, with 1, 2 and 4 threads, run
//!
//! - cold: the experts of a bank much larger than the last-level cache in turn, so each one has been evicted when its turn comes (what a token asks for in a layer
//!   whose experts were last read a token ago);
//! - warm: the same expert again at once (its weights are in the caches).
//!
//! The ratio cold / warm is the most a perfect prefetch of an expert could take off its time. Synthetic weights (the time of the kernel does not depend on their values, apart
//! from the escapes of `split12`, which the generator keeps rare like the real ones), no model, no network.
//!
//!     cargo run --release -p mesh-engine --features bf16-cpu --example expert-warm-bench -- [BANK_EXPERTS]
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor, ResidentLayout};
use std::time::Instant;

const HIDDEN: usize = 2048;
const INTERMEDIATE: usize = 768;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 16
    }
}
/// BF16 words with the exponents of ordinary weights: sign, an exponent among the 14 most frequent values of a trained matrix (so that `split12` keeps a 15-entry table and a few
/// escapes), a free mantissa.
fn words(count: usize, rng: &mut Lcg) -> Vec<u16> {
    (0..count)
        .map(|_| {
            let r = rng.next();
            let exponent = if r.is_multiple_of(400) {
                100 + (r >> 4) % 20
            } else {
                112 + (r >> 4) % 12
            } as u16;
            (((r >> 8) & 1) << 15) as u16 | (exponent << 7) | (rng.next() as u16 & 0x7f)
        })
        .collect()
}
struct Expert {
    gate: Bf16Tensor,
    up: Bf16Tensor,
    down: Bf16Tensor,
}
fn expert(layout: ResidentLayout, rng: &mut Lcg) -> Expert {
    let make = |rows: usize, cols: usize, rng: &mut Lcg| {
        Bf16Tensor::new_with_layout(rows, cols, words(rows * cols, rng), usize::MAX, layout)
            .unwrap()
    };
    Expert {
        gate: make(INTERMEDIATE, HIDDEN, rng),
        up: make(INTERMEDIATE, HIDDEN, rng),
        down: make(HIDDEN, INTERMEDIATE, rng),
    }
}
fn run(e: &Expert, input: &[f32], hidden: &mut [f32], threads: usize) -> f32 {
    let kernel = Bf16Kernel::Auto;
    let gate = e
        .gate
        .project_threads(input, 1 << 30, kernel, threads)
        .unwrap();
    let up =
        e.up.project_threads(input, 1 << 30, kernel, threads)
            .unwrap();
    for ((h, g), u) in hidden.iter_mut().zip(&gate).zip(&up) {
        *h = g / (1. + (-g).exp()) * u;
    }
    e.down
        .project_threads(hidden, 1 << 30, kernel, threads)
        .unwrap()[0]
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let bank: usize = std::env::args()
        .nth(1)
        .map_or(24, |a| a.parse().expect("experts in the bank"));
    let mut rng = Lcg(5);
    let input: Vec<f32> = (0..HIDDEN)
        .map(|i| ((i * 13) % 31) as f32 / 31. - 0.5)
        .collect();
    let mut hidden = vec![0_f32; INTERMEDIATE];
    println!(
        "one expert = gate + up + down, {INTERMEDIATE} x {HIDDEN}; bank of {bank} experts; ms for the three projections and the activation; median of the runs"
    );
    println!(
        "{:>8} {:>8} {:>10} | {:>9} {:>9} {:>7} | {:>10} {:>10}",
        "layout", "threads", "MB/expert", "cold", "warm", "cold/warm", "cold GB/s", "warm GB/s"
    );
    for layout in [ResidentLayout::Split12, ResidentLayout::Plain] {
        let experts: Vec<Expert> = (0..bank).map(|_| expert(layout, &mut rng)).collect();
        let bytes = experts[0].gate.payload_bytes()
            + experts[0].up.payload_bytes()
            + experts[0].down.payload_bytes();
        for threads in [1_usize, 2, 4] {
            // A pass over the whole bank first, so that the pages are mapped and the threads started.
            let mut sink = 0_f32;
            for e in &experts {
                sink += run(e, &input, &mut hidden, threads);
            }
            let (mut cold, mut warm) = (Vec::new(), Vec::new());
            for round in 0..(400 / bank).max(6) {
                // Cold: the bank in a shuffled order, one expert after another (each was last touched a bank ago).
                let mut order: Vec<usize> = (0..bank).collect();
                for i in (1..bank).rev() {
                    order.swap(i, rng.next() as usize % (i + 1));
                }
                for &i in &order {
                    let started = Instant::now();
                    sink += run(&experts[i], &input, &mut hidden, threads);
                    cold.push(started.elapsed().as_secs_f64() * 1e3);
                }
                // Warm: one expert asked for five times in a row; the first run is the cold one, the next four are timed.
                let e = &experts[round % bank];
                sink += run(e, &input, &mut hidden, threads);
                for _ in 0..4 {
                    let started = Instant::now();
                    sink += run(e, &input, &mut hidden, threads);
                    warm.push(started.elapsed().as_secs_f64() * 1e3);
                }
            }
            std::hint::black_box(sink);
            let (cold, warm) = (median(cold), median(warm));
            println!(
                "{:>8} {threads:>8} {:>10.2} | {cold:>9.4} {warm:>9.4} {:>9.2} | {:>10.1} {:>10.1}",
                layout.name(),
                bytes as f64 / 1e6,
                cold / warm,
                bytes as f64 / cold / 1e6,
                bytes as f64 / warm / 1e6
            );
        }
    }
}
