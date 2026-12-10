//! Memory read bandwidth of this machine by thread count (PERF-178): every thread sums its own slice of one 1 GiB buffer of u64, with 8 independent accumulators so that the loop is vectorized and bound by memory, not by the add chain.
//! Best of 6 passes per thread count, GB/s with 1 GB = 1e9 bytes. A plain read test, not the engine's kernels (those read 11.7 / 19 / 23 GB/s at 1 / 2 / 4 threads on a cloud node against 31 for a stream, PERF-100 / PERF-106).
//!
//!     cargo run --release -p mesh-engine --example stream-read-bench [threads ...]
use std::time::Instant;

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

fn main() {
    let words: usize = (1usize << 30) / 8;
    let mut buf = vec![0u64; words];
    for (i, v) in buf.iter_mut().enumerate() {
        *v = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let counts = if args.is_empty() {
        vec![1, 2, 4, 6, 8, 10, 12]
    } else {
        args
    };
    println!("buffer 1 GiB, best of 6 passes, GB/s (1 GB = 1e9 bytes) by threads:");
    for &t in &counts {
        let per = words / t;
        let mut best = 0f64;
        let mut check = 0u64;
        for _ in 0..6 {
            let started = Instant::now();
            let total: u64 = std::thread::scope(|s| {
                let handles: Vec<_> = (0..t)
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
            let secs = started.elapsed().as_secs_f64();
            check = check.wrapping_add(total);
            best = best.max((per * t * 8) as f64 / secs / 1e9);
        }
        println!("{t:>3} threads: {best:6.1} GB/s   (check {})", check & 0xFF);
    }
}
