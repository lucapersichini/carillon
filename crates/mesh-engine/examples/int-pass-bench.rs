//! Development-only (PERF-299): the integer product of a PASS (1,024 input rows at once, as a prompt is read) at the shapes of one node's share of a ring of sixteen of Qwen3.6 (the linear layer's two input matrices, its
//! output matrix, the full attention's, an expert's), at 1 and 2 threads, in the same call the node makes (`IntMatrix::project_pooled` over inputs rounded by `IntInput::of`): the best and the median of repetitions,
//! the time a row costs and the multiply-adds a second, alone on the machine. If a node's share of the mixer takes far longer in the ring than here, the matrix product is not where its time goes.
//!
//!     cargo run --release -p mesh-engine --example int-pass-bench
use mesh_engine::intmat::{IntInput, IntKernel, IntMatrix, set_signed};
use std::sync::Arc;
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
    let rows_in = 1024;
    let kernel = IntKernel::best();
    println!("kernel {} ({})", kernel.name(), kernel.describe());
    // (label, matrix rows, columns, bits) of one node of a ring of 16: the linear layer's qkv+z (512 + 256 rows of 2048), its output (2048 rows of 256), an expert's gate_up slice (a sixteenth of 1024 rows of 2048), the full attention's query rows
    for (label, rows, cols, bits) in [
        (
            "linear qkv+z (768 x 2048, 6 bits)",
            768_usize,
            2048_usize,
            6_u8,
        ),
        ("linear out (2048 x 256, 6 bits)", 2048, 256, 6),
        ("full attention q (512 x 2048, 6 bits)", 512, 2048, 6),
        ("expert slice gate_up (128 x 2048, 4 bits)", 128, 2048, 4),
    ] {
        let m = Arc::new(
            IntMatrix::from_words_bits(rows, cols, bits, &bf16(&noise(rows * cols, 3)))
                .expect("matrix"),
        );
        let x = noise(rows_in * cols, 5);
        let started = Instant::now();
        let inputs: Arc<Vec<IntInput>> = Arc::new(
            (0..rows_in)
                .map(|r| IntInput::of(&x[r * cols..(r + 1) * cols]).expect("input"))
                .collect(),
        );
        let round_ms = started.elapsed().as_secs_f64() * 1e3;
        let one: Arc<Vec<IntInput>> = Arc::new(inputs[..1].to_vec());
        for threads in [1_usize, 2] {
            // the two ways of reading the weights (PERF-328) in turn, the order turned each repetition; and one row alone, as a token being written
            let (mut times, mut alone) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
            for repetition in 0..9 {
                for which in if repetition % 2 == 0 { [0, 1] } else { [1, 0] } {
                    set_signed(which == 1);
                    let t = Instant::now();
                    let out = m.project_pooled(kernel, &inputs, threads).expect("product");
                    std::hint::black_box(&out);
                    times[which].push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now();
                    for _ in 0..200 {
                        std::hint::black_box(
                            m.project_pooled(kernel, &one, threads).expect("product"),
                        );
                    }
                    alone[which].push(t.elapsed().as_secs_f64() * 1e6 / 200.);
                }
            }
            set_signed(true);
            let macs = (rows * cols * rows_in) as f64;
            for (which, way) in ["codes", "signed"].iter().enumerate() {
                times[which].sort_by(f64::total_cmp);
                alone[which].sort_by(f64::total_cmp);
                let (best, median) = (times[which][0], times[which][times[which].len() / 2]);
                println!(
                    "{label}, {threads} thread(s), {way:>6}: best {best:.2} ms, median {median:.2} ms for {rows_in} rows: {:.1} us a row, {:.0} G mult-add/s at best; a row alone {:.1} us (median) (rounding the inputs: {round_ms:.2} ms, once)",
                    best * 1e3 / rows_in as f64,
                    macs / best / 1e6,
                    alone[which][alone[which].len() / 2]
                );
            }
        }
    }
}
