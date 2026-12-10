//! The engine's weight-reading kernels against the memory stream of the same PC (PERF-186): does the owner's arithmetic read weights as fast as the memory can deliver them?
//! In one process, in turns, so that the machine's state is the same for all: (1) a plain read of 1 GiB (the `stream-read-bench` loop), (2) the engine's BF16 projection over a 256 MiB matrix (`Bf16Tensor::project_threads`, the
//! dense kernel of the attention and the Mamba layers' projections), (3) the engine's squared-ReLU expert (`Relu2Expert::forward`, dense: every neuron, as an expert is read when no zero neuron is skipped) over a bank of 16 experts of
//! the Nemotron's shape (2,688 x 1,856, 19 MiB each: 304 MiB, far more than any cache), each at 1 to 4 threads (the engine's cap). GB/s of weights read, best of several windows; 1 GB = 1e9 bytes. Synthetic weights, one row.
//!
//!     cargo run --release -p mesh-engine --example kernel-vs-stream-bench
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor};
use mesh_engine::relu2::Relu2Expert;
use std::time::Instant;

fn words(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as u16 & 0x807f) | 0x3c00
        })
        .collect()
}

fn sum(slice: &[u64]) -> u64 {
    let (chunks, rest) = slice.as_chunks::<8>();
    let mut acc = [0u64; 8];
    for c in chunks {
        for (a, v) in acc.iter_mut().zip(c) {
            *a = a.wrapping_add(*v);
        }
    }
    let rest = rest.iter().fold(0u64, |a, &b| a.wrapping_add(b));
    acc.iter().fold(rest, |a, &b| a.wrapping_add(b))
}

fn stream(buf: &[u64], threads: usize) -> f64 {
    let per = buf.len() / threads;
    let mut best = 0f64;
    for _ in 0..6 {
        let started = Instant::now();
        let total: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|k| {
                    let slice = &buf[k * per..(k + 1) * per];
                    s.spawn(move || sum(slice))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .fold(0u64, |a, b| a.wrapping_add(b))
        });
        std::hint::black_box(total);
        best = best.max((per * threads * 8) as f64 / started.elapsed().as_secs_f64() / 1e9);
    }
    best
}

fn main() {
    let buf: Vec<u64> = (0..(1usize << 30) / 8)
        .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let (rows, cols) = (65536usize, 2048usize);
    let matrix = Bf16Tensor::new(rows, cols, words(rows * cols, 7), rows * cols * 2).unwrap();
    let input: Vec<f32> = (0..cols)
        .map(|i| ((i * 13) % 31) as f32 / 31. - 0.5)
        .collect();
    let (hidden, width) = (2688usize, 1856usize);
    let up = words(hidden * width, 11);
    let down = words(hidden * width, 13);
    let bank: Vec<Relu2Expert> = (0..16)
        .map(|_| Relu2Expert::new(hidden, width, up.clone(), down.clone()).unwrap())
        .collect();
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i * 7) % 19) as f32 / 19. - 0.4)
        .collect();
    let bank_bytes: usize = bank.iter().map(|e| e.weight_bytes()).sum();
    println!(
        "weights read per window: matrix {} MiB, experts {} MiB (bank of 16); GB/s, best of the windows",
        (rows * cols * 2) >> 20,
        bank_bytes >> 20
    );
    println!(
        "{:>7} | {:>12} | {:>16} {:>7} | {:>16} {:>7}",
        "threads", "plain stream", "engine bf16 proj", "of it", "engine expert", "of it"
    );
    for threads in 1..=4usize {
        let s = stream(&buf, threads);
        let mut best_matrix = 0f64;
        for _ in 0..6 {
            let started = Instant::now();
            let mut sink = 0f32;
            for _ in 0..2 {
                sink += matrix
                    .project_threads(&input, 1 << 30, Bf16Kernel::Auto, threads)
                    .unwrap()[0];
            }
            std::hint::black_box(sink);
            best_matrix = best_matrix
                .max((2 * rows * cols * 2) as f64 / started.elapsed().as_secs_f64() / 1e9);
        }
        let mut best_expert = 0f64;
        let mut out = vec![0f32; hidden];
        for _ in 0..6 {
            let started = Instant::now();
            for e in &bank {
                e.forward(&x, 1, false, threads, &mut out).unwrap();
            }
            std::hint::black_box(out[0]);
            best_expert =
                best_expert.max(bank_bytes as f64 / started.elapsed().as_secs_f64() / 1e9);
        }
        // The up projection alone: a zero input leaves every neuron at zero, so with the zero neurons skipped nothing of the down matrix is read.
        let zero = vec![0f32; hidden];
        let mut best_up = 0f64;
        for _ in 0..6 {
            let started = Instant::now();
            for e in &bank {
                e.forward(&zero, 1, true, threads, &mut out).unwrap();
            }
            std::hint::black_box(out[0]);
            best_up = best_up.max((bank_bytes / 2) as f64 / started.elapsed().as_secs_f64() / 1e9);
        }
        println!(
            "{threads:>7} | {s:>12.1} | {best_matrix:>16.1} {:>6.0}% | {best_expert:>16.1} {:>6.0}% | up alone {best_up:>6.1}",
            100. * best_matrix / s,
            100. * best_expert / s
        );
    }
}
