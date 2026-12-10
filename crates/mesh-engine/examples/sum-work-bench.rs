//! Development-only (PERF-304): the processor's work inside one step of a sum on the 4-bit wire, for the rows of a prompt's pass (1,024 rows of 2,048 values): rounding and packing the running sum (`Fine::pack_into`, then
//! `unpack_into` to make the values what the bytes stand for, as `pack_message` does), unpacking what the partner sent, adding it, and a plain copy and add of the same size for scale. Best of many repetitions, one thread.
//!
//!     cargo run --release -p mesh-engine --example sum-work-bench
use mesh_engine::fine::Fine;
use std::time::Instant;

fn main() {
    let (rows, width) = (1024_usize, 2048_usize);
    let n = rows * width;
    let format = Fine::parse("int4-b16").expect("the ring's 4-bit wire");
    let mut state = 7_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
    };
    let values: Vec<f32> = (0..n).map(|_| next() * 3.).collect();
    let other: Vec<f32> = (0..n).map(|_| next() * 3.).collect();
    let (mut work, mut packed, mut received) = (
        values.clone(),
        vec![0_u8; format.wire_bytes(n)],
        vec![0_f32; n],
    );
    let best = |f: &mut dyn FnMut()| -> f64 {
        let mut least = f64::MAX;
        for _ in 0..15 {
            let t = Instant::now();
            f();
            least = least.min(t.elapsed().as_secs_f64() * 1e3);
        }
        least
    };
    let pack = best(&mut || {
        work.copy_from_slice(&values);
        assert!(format.pack_into(&work, &mut packed));
    });
    let copy = best(&mut || work.copy_from_slice(&values));
    let unpack = best(&mut || format.unpack_into(&packed, &mut received));
    let add = best(&mut || {
        for (v, r) in work.iter_mut().zip(&other) {
            *v += *r;
        }
    });
    #[allow(clippy::type_complexity)]
    let round_trip = best(&mut || {
        work.copy_from_slice(&values);
        assert!(format.pack_into(&work, &mut packed));
        format.unpack_into(&packed, &mut work);
    });
    // the step's rounding in one pass (`pack_round_into`: the bytes and the values they stand for)
    let fused = best(&mut || {
        work.copy_from_slice(&values);
        assert!(format.pack_round_into(&mut work, &mut packed));
    });
    println!("1,024 rows of 2,048 values, the 4-bit wire, ms (best of 15, one thread):");
    println!(
        "  the rounding in one pass (`pack_round_into`): {:.2}; against `pack_into` then `unpack_into`: {:.2}; a step's work with it: {:.2}",
        fused - copy,
        round_trip - copy,
        fused - copy + unpack + add
    );
    println!(
        "  copy {copy:.2} (a plain pass over 8 MB), pack {:.2}, unpack {unpack:.2}, add {add:.2}",
        pack - copy
    );
    println!(
        "  pack + unpack of the sender's own values (a step's rounding): {:.2}; a step's work: that + an unpack of the partner's + an add: {:.2}",
        round_trip - copy,
        round_trip - copy + unpack + add
    );
    println!(
        "  per row: {:.1} us a step; a sum has 4 steps (butterfly) and a token 80 sums",
        (round_trip - copy + unpack + add) * 1e3 / rows as f64
    );
}
