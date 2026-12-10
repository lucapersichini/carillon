//! Development-only (the cost of a row, ADR 0101): the integer product alone, on one thread, for 1 to 32 inputs at once, at the shapes of one node's Mamba-2 input projection (772 rows of 2688, 6 bits), its output projection (2688 rows of 256, 6 bits)
//! and a routed expert slice's up projection (116 rows of 2688, 4 bits): the time of the best of many repetitions (a machine something else is using still gives the repetition nothing disturbed), the time a row costs and the multiply-adds a second.
//! If a row costs the same with 1 input and with 32, the kernel gains nothing from the rows it holds together.
//!
//!     cargo run --release -p mesh-engine --example int-rows-bench
use mesh_engine::intmat::{IntInput, IntKernel, IntMatrix};
use std::time::Instant;

fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
        })
        .collect()
}

fn bf16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn main() {
    for kernel in [IntKernel::Avx2, IntKernel::Vnni] {
        if kernel.available() {
            run(kernel);
        }
    }
}

fn run(kernel: IntKernel) {
    println!("==== kernel {} ({})", kernel.name(), kernel.describe());
    for (label, rows, cols, bits) in [
        (
            "Mamba-2 input projection, 6 bits",
            772_usize,
            2688_usize,
            6_u8,
        ),
        ("Mamba-2 output projection, 6 bits", 2688, 256, 6),
        ("expert slice up projection, 4 bits", 116, 2688, 4),
        (
            "ONE block of 8 rows (fits the L1 cache), 6 bits",
            8,
            2688,
            6,
        ),
        ("four blocks (fits the L2 cache), 6 bits", 32, 2688, 6),
    ] {
        let m = IntMatrix::from_words_bits(rows, cols, bits, &bf16(&noise(rows * cols, 3)))
            .expect("matrix");
        println!("{label}: {rows} x {cols}, {} bytes of codes", m.bytes());
        println!(
            "{:>8} {:>12} {:>12} {:>14}",
            "inputs", "best ms", "us a row", "G mult-add/s"
        );
        for tokens in [1_usize, 2, 4, 8, 32] {
            let inputs: Vec<IntInput> = (0..tokens)
                .map(|t| IntInput::of(&noise(cols, 100 + t as u64)).expect("input"))
                .collect();
            let refs: Vec<&IntInput> = inputs.iter().collect();
            let mut out = vec![0_f32; tokens * rows];
            let reps = if tokens <= 4 { 2000 } else { 500 };
            let mut best = f64::MAX;
            for rep in 0..reps + 20 {
                let t = Instant::now();
                m.project(kernel, &refs, &mut out).expect("project");
                std::hint::black_box(&out);
                if rep >= 20 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            let macs = (tokens * rows * cols) as f64;
            println!(
                "{tokens:>8} {:>12.4} {:>12.2} {:>14.1}",
                best * 1e3,
                best * 1e6 / tokens as f64,
                macs / best / 1e9
            );
        }
        println!();
    }
}
