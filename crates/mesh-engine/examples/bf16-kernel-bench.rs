//! Single-thread BF16 projection rate against the size of the matrix, to tell a compute-bound kernel
//! (the rate holds when the weights fit in cache) from a memory-bound one (the rate falls once they
//! do not). Synthetic weights only; no model, network or cloud resource.
//! `bf16-kernel-bench [REPEATS]` prints one JSON object per (kernel, matrix size); the sizes rotate
//! through the timing slots between repeats and the best window is reported with the median.
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor};
use std::time::Instant;

const COLS: usize = 2048;

fn words(count: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as u16 & 0x807f) | 0x3c00
        })
        .collect()
}

fn main() {
    let repeats: usize = std::env::args()
        .nth(1)
        .map_or(15, |a| a.parse().expect("repeats"));
    assert!((3..=60).contains(&repeats));
    let input: Vec<f32> = (0..COLS)
        .map(|i| ((i * 13) % 31) as f32 / 31. - 0.5)
        .collect();
    // 256KB (L2), 4MB (L3), 64MB and 256MB (memory). Each size is projected many times per window.
    let sizes = [128usize, 2048, 32768, 131072];
    let matrices: Vec<Bf16Tensor> = sizes
        .iter()
        .enumerate()
        .map(|(i, rows)| {
            Bf16Tensor::new(
                *rows,
                COLS,
                words(rows * COLS, 7 + i as u32),
                rows * COLS * 2,
            )
            .unwrap()
        })
        .collect();
    for kernel in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
        let mut windows = vec![Vec::new(); sizes.len()];
        for round in 0..repeats {
            for k in 0..sizes.len() {
                let i = (k + round) % sizes.len();
                // About 128MB of weights per window whatever the size, so each window lasts alike.
                let passes = (128 * 1024 * 1024 / (sizes[i] * COLS * 2)).max(1);
                let start = Instant::now();
                let mut sink = 0f32;
                for _ in 0..passes {
                    sink += matrices[i]
                        .project_threads(&input, 1 << 30, kernel, 1)
                        .unwrap()[0];
                }
                let seconds = start.elapsed().as_secs_f64();
                std::hint::black_box(sink);
                let bytes = (passes * sizes[i] * COLS * 2) as f64;
                windows[i].push(bytes / seconds / 1e9);
            }
        }
        for (i, rows) in sizes.iter().enumerate() {
            let mut w = windows[i].clone();
            w.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "{{\"kernel\":\"{}\",\"rows\":{rows},\"matrix_kib\":{},\"best_gb_per_s\":{:.2},\"median_gb_per_s\":{:.2},\"windows\":{repeats}}}",
                kernel.name(),
                rows * COLS * 2 / 1024,
                w[w.len() - 1],
                w[w.len() / 2]
            );
        }
    }
}
