// Scratch micro-benchmark (writing review): the addition of a step of a sum in flight (overlapped.rs `advance`, a closure per
// value over four slices, a new vector a step) against the plain zipped loop of the blocking path (allreduce.rs
// `butterfly_groups`), on one row of 2,048 values. Built as the workspace builds (no target-cpu flags).
use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
fn as_in_flight(own: &[f32], vectors: &[Vec<f32>], mine: usize) -> Vec<f32> {
    let n = own.len();
    let place = |j: usize| -> &[f32] { if j == mine { own } else { &vectors[(j ^ mine) - 1] } };
    (0..n).map(|i| (place(0)[i] + place(1)[i]) + (place(2)[i] + place(3)[i])).collect()
}

#[inline(never)]
fn zipped(own: &[f32], vectors: &[Vec<f32>], mine: usize, out: &mut [f32]) {
    let place = |j: usize| -> &[f32] { if j == mine { own } else { &vectors[(j ^ mine) - 1] } };
    let (a, b, c, d) = (place(0), place(1), place(2), place(3));
    for ((((v, &a), &b), &c), &d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
        *v = (a + b) + (c + d);
    }
}

fn main() {
    const N: usize = 2048;
    const CALLS: usize = 20_000;
    let own: Vec<f32> = (0..N).map(|i| i as f32 * 0.001).collect();
    let vectors: Vec<Vec<f32>> = (0..3).map(|k| (0..N).map(|i| (i + k) as f32 * 0.002).collect()).collect();
    let mut out = vec![0f32; N];
    let mut best = [f64::MAX; 2];
    for rep in 0..15 {
        for w in 0..2 {
            let way = (rep + w) % 2;
            let t = Instant::now();
            for c in 0..CALLS {
                let mine = black_box(c & 3);
                if way == 0 {
                    black_box(as_in_flight(black_box(&own), black_box(&vectors), mine));
                } else {
                    zipped(black_box(&own), black_box(&vectors), mine, black_box(&mut out));
                    black_box(&out);
                }
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / CALLS as f64;
            best[way] = best[way].min(us);
        }
    }
    println!("in flight (closure a value, new vector): {:.3} us a step; zipped in place: {:.3} us", best[0], best[1]);
}
