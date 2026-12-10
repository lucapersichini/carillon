//! Development-only (ADR 0098): how fast the dense attention matrices of Qwen3-30B-A3B are read as low-bit copies, against the BF16 words, on this machine.
//!
//! One layer's four matrices (q 4096 x 2048, k and v 512 x 2048, o 2048 x 4096; 37.7 MB of BF16 words) as BF16 words and as low-bit copies (`q`, `k`, `v` at
//! 4 bits and `o` at 5, like the experts' gate/up and down; or all four at 4), a bank of 12 layers cycled so that nothing stays in the caches, one token (one
//! vector) through each matrix, on 1, 2 and 4 threads. Prints the time for one layer and for the 48 layers of a token, and the bytes read a second.
//!
//!     cargo run --release -p mesh-engine --features bf16-cpu --example dense-lowbit-bench
use mesh_engine::bf16::{
    Bf16Kernel, Bf16Tensor,
    select::{LowBitFit, LowBitMatrix},
};
use std::{hint::black_box, sync::Arc, time::Instant};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
    }
}
fn words(rng: &mut Lcg, count: usize) -> Vec<u16> {
    (0..count)
        .map(|_| (rng.next().to_bits() >> 16) as u16)
        .collect()
}

const SHAPES: [(&str, usize, usize); 4] = [
    ("q", 4096, 2048),
    ("k", 512, 2048),
    ("v", 512, 2048),
    ("o", 2048, 4096),
];
const LAYERS: usize = 12;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut rng = Lcg(11);
    let inputs: Vec<Vec<f32>> = SHAPES
        .iter()
        .map(|&(_, _, cols)| (0..cols).map(|_| rng.next() * 20.).collect())
        .collect();
    let mut bf16: Vec<Vec<Bf16Tensor>> = Vec::new();
    let mut copies: [Vec<Vec<Arc<LowBitMatrix>>>; 2] = [Vec::new(), Vec::new()];
    let mut bytes = [0usize; 3]; // BF16, 4/5, 4 for one layer
    for _ in 0..LAYERS {
        let mut layer = Vec::new();
        let mut c45 = Vec::new();
        let mut c4 = Vec::new();
        for &(name, rows, cols) in &SHAPES {
            let w = words(&mut rng, rows * cols);
            layer.push(Bf16Tensor::new(rows, cols, w.clone(), usize::MAX).unwrap());
            let bits45 = if name == "o" { 5 } else { 4 };
            let m45 = LowBitMatrix::from_words(bits45, LowBitFit::Largest, rows, cols, &w).unwrap();
            let m4 = LowBitMatrix::from_words(4, LowBitFit::Largest, rows, cols, &w).unwrap();
            bytes[0] += rows * cols * 2;
            bytes[1] += m45.bytes();
            bytes[2] += m4.bytes();
            c45.push(Arc::new(m45));
            c4.push(Arc::new(m4));
        }
        bf16.push(layer);
        copies[0].push(c45);
        copies[1].push(c4);
    }
    for b in &mut bytes {
        *b /= LAYERS;
    }
    println!(
        "bytes a layer: BF16 {:.1} MB, 4/5 copy {:.1} MB ({:.3}), 4-bit copy {:.1} MB ({:.3})",
        bytes[0] as f64 / 1e6,
        bytes[1] as f64 / 1e6,
        bytes[1] as f64 / bytes[0] as f64,
        bytes[2] as f64 / 1e6,
        bytes[2] as f64 / bytes[0] as f64
    );
    println!(
        "{:>7} {:>10} | one layer (4 matrices), median of {} passes: {:>12} {:>12} {:>12} | the 48 layers of a token: {:>9} {:>9} {:>9} | GB/s read: {:>8} {:>8} {:>8}",
        "threads",
        "",
        20,
        "BF16 ms",
        "4/5 ms",
        "4 bit ms",
        "BF16 ms",
        "4/5 ms",
        "4 bit ms",
        "BF16",
        "4/5",
        "4 bit"
    );
    for threads in [1usize, 2, 4] {
        let passes = 20;
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for pass in 0..passes + 2 {
            // BF16
            let started = Instant::now();
            for layer in &bf16 {
                for (i, w) in layer.iter().enumerate() {
                    black_box(
                        w.project_threads(&inputs[i], usize::MAX, Bf16Kernel::Auto, threads)
                            .unwrap(),
                    );
                }
            }
            let t_bf16 = started.elapsed().as_secs_f64() * 1e3 / LAYERS as f64;
            let mut t = [t_bf16, 0., 0.];
            for variant in 0..2 {
                let started = Instant::now();
                for layer in &copies[variant] {
                    for (i, m) in layer.iter().enumerate() {
                        black_box(m.project(&inputs[i], threads).unwrap());
                    }
                }
                t[1 + variant] = started.elapsed().as_secs_f64() * 1e3 / LAYERS as f64;
            }
            if pass >= 2 {
                for (v, time) in t.iter().enumerate() {
                    times[v].push(*time);
                }
            }
        }
        let m: Vec<f64> = times.into_iter().map(median).collect();
        println!(
            "{threads:>7} {:>10} | {:>51.3} {:>12.3} {:>12.3} | {:>33.1} {:>9.1} {:>9.1} | {:>17.1} {:>8.1} {:>8.1}",
            "",
            m[0],
            m[1],
            m[2],
            m[0] * 48.,
            m[1] * 48.,
            m[2] * 48.,
            bytes[0] as f64 / m[0] / 1e6,
            bytes[1] as f64 / m[1] / 1e6,
            bytes[2] as f64 / m[2] / 1e6
        );
    }
}
