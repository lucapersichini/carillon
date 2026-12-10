// What the head's certainty costs a draft: the sum of exp(logit - largest) over a node's 15,500 logits, with the libm exp, skipping the far-below ones, and with a polynomial.
use std::time::Instant;

fn fast_exp(x: f32) -> f32 {
    // x <= 0: 2^k * p(r) with x = k ln2 + r
    let x = x.max(-87.0);
    let k = (x * std::f32::consts::LOG2_E).round();
    let r = x - k * std::f32::consts::LN_2;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    f32::from_bits(((k as i32 + 127) << 23) as u32) * p
}

fn main() {
    let n = 15_520;
    let mut state = 12345_u64;
    let logits: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as u32) as f32 / u32::MAX as f32 * 25. - 20.
        })
        .collect();
    let top = logits.iter().copied().fold(f32::MIN, f32::max);
    let reps = 2000;
    let t = Instant::now();
    let mut a = 0.;
    for _ in 0..reps {
        a += std::hint::black_box(&logits).iter().map(|v| (v - top).exp()).sum::<f32>();
    }
    let libm = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let t = Instant::now();
    let mut b = 0.;
    for _ in 0..reps {
        b += std::hint::black_box(&logits).iter().filter(|&&v| v - top > -16.).map(|v| (v - top).exp()).sum::<f32>();
    }
    let skip = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let t = Instant::now();
    let mut c = 0.;
    for _ in 0..reps {
        c += std::hint::black_box(&logits).iter().map(|v| fast_exp(v - top)).sum::<f32>();
    }
    let poly = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    println!("libm exp {libm:.0} us, skipping far-below ones {skip:.0} us, polynomial {poly:.0} us ({} {} {})", a / reps as f32, b / reps as f32, c / reps as f32);
}
