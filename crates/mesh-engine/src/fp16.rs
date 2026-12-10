//! IEEE 754 half precision (FP16: 1 sign bit, 5 exponent bits, 10 mantissa bits) for the partial sums that the PCs of a ring exchange, two bytes a value instead of four (ADR 0101, PERF-193, PERF-194).
//!
//! `f32_to_f16_bits` rounds to the nearest representable value, ties to the even mantissa (what the hardware and the `half` crate do), with the subnormals of FP16 kept and the values from 65,520 up (the midpoint between the largest
//! finite value, 65,504, and the next power of two) rounded to infinity. `f16_bits_to_f32` is exact. `round_to_f16` is the value that survives a trip through two bytes: what a PC adds of ITS OWN share in the butterfly, so that
//! both PCs of a swap add the same two numbers (`allreduce::butterfly_sum_wire`).

/// The largest finite FP16 value.
pub const F16_MAX: f32 = 65504.0;

/// `x` rounded to FP16, as the 16 bits. NaN stays a NaN, infinity stays infinity, and a finite `x` of 65,520 or more becomes infinity.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x007F_FFFF;
    if exp == 0xFF {
        return sign
            | 0x7C00
            | if man != 0 {
                0x0200 | (man >> 13) as u16
            } else {
                0
            };
    }
    // the exponent of the FP16 value: rebiased from 127 to 15
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // an FP16 subnormal (a multiple of 2^-24) or zero: round the 24-bit significand
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let remainder = m & ((1 << shift) - 1);
        let half = 1_u32 << (shift - 1);
        let mut h = (m >> shift) as u16;
        if remainder > half || (remainder == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let remainder = man & 0x1FFF;
    if remainder > 0x1000 || (remainder == 0x1000 && (h & 1) == 1) {
        h += 1; // a carry into the exponent is right: 65,520 gives 0x7C00, infinity
    }
    sign | h as u16
}

/// The FP16 value of the 16 bits, exactly.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    if exp == 0 {
        // zero or a subnormal, `man` times 2^-24 (exact in float32)
        let magnitude = man as f32 * (1.0 / 16_777_216.0);
        return f32::from_bits(sign | magnitude.to_bits());
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// `x` as it comes out of two bytes: the nearest FP16 value (infinity above 65,519, NaN stays NaN).
pub fn round_to_f16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

// The slices: eight values at a time with the F16C instructions where the CPU has them (every Intel CPU since Ivy Bridge, every AMD since Piledriver), the functions above otherwise. The instructions round to the nearest, ties
// to even, as the functions above do: the tests compare the two on every kind of value. A first version converted one value at a time with the functions above and cost as much as the bytes it saved on the loopback.

/// Rounds every value of `values` to FP16, in place. Returns whether they are all finite afterwards: false if one was NaN or from 65,520 up (it became infinity).
pub fn round_slice_to_f16(values: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        // SAFETY: the features the function needs were just detected.
        return unsafe { x86::round_slice(values) };
    }
    round_slice_scalar(values)
}

fn round_slice_scalar(values: &mut [f32]) -> bool {
    let mut finite = true;
    for v in values.iter_mut() {
        *v = round_to_f16(*v);
        finite &= v.is_finite();
    }
    finite
}

/// The FP16 bits of `src`, two bytes each little-endian, into `dst` (`2 * src.len()` bytes).
pub fn pack_f16_into(src: &[f32], dst: &mut [u8]) {
    assert_eq!(dst.len(), 2 * src.len(), "a value is two bytes");
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        // SAFETY: the features were just detected and the lengths checked.
        unsafe { x86::pack(src, dst) };
        return;
    }
    pack_scalar(src, dst);
}

fn pack_scalar(src: &[f32], dst: &mut [u8]) {
    for (v, out) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
        *out = f32_to_f16_bits(*v).to_le_bytes();
    }
}

/// The values of the two-byte little-endian FP16 numbers in `src`, into `dst` (`src.len() / 2` values), exactly.
pub fn unpack_f16_into(src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), 2 * dst.len(), "a value is two bytes");
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        // SAFETY: the features were just detected and the lengths checked.
        unsafe { x86::unpack(src, dst) };
        return;
    }
    unpack_scalar(src, dst);
}

fn unpack_scalar(src: &[u8], dst: &mut [f32]) {
    for (word, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
        *out = f16_bits_to_f32(u16::from_le_bytes(*word));
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    // the immediate of the conversion holds only the rounding mode (0 = to nearest even)
    const ROUND_NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT;

    /// # Safety
    /// The CPU must have AVX and F16C.
    #[target_feature(enable = "avx,f16c")]
    pub unsafe fn round_slice(values: &mut [f32]) -> bool {
        let limit = _mm256_set1_ps(super::F16_MAX);
        let sign = _mm256_set1_ps(-0.0);
        let mut all_finite = true;
        let (chunks, rest) = values.as_chunks_mut::<8>();
        for chunk in chunks {
            let x = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
            let r = _mm256_cvtph_ps(_mm256_cvtps_ph::<ROUND_NEAREST>(x));
            unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), r) };
            // finite and in range: |r| <= 65504 (false for infinity and for NaN)
            let ok = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_andnot_ps(sign, r), limit);
            all_finite &= _mm256_movemask_ps(ok) == 0xFF;
        }
        all_finite & super::round_slice_scalar(rest)
    }

    /// # Safety
    /// The CPU must have AVX and F16C; `dst.len() == 2 * src.len()`.
    #[target_feature(enable = "avx,f16c")]
    pub unsafe fn pack(src: &[f32], dst: &mut [u8]) {
        let mut at = 0;
        while at + 8 <= src.len() {
            let x = unsafe { _mm256_loadu_ps(src.as_ptr().add(at)) };
            let h = _mm256_cvtps_ph::<ROUND_NEAREST>(x);
            unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(2 * at).cast::<__m128i>(), h) };
            at += 8;
        }
        super::pack_scalar(&src[at..], &mut dst[2 * at..]);
    }

    /// # Safety
    /// The CPU must have AVX and F16C; `src.len() == 2 * dst.len()`.
    #[target_feature(enable = "avx,f16c")]
    pub unsafe fn unpack(src: &[u8], dst: &mut [f32]) {
        let mut at = 0;
        while at + 8 <= dst.len() {
            let h = unsafe { _mm_loadu_si128(src.as_ptr().add(2 * at).cast::<__m128i>()) };
            let x = _mm256_cvtph_ps(h);
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(at), x) };
            at += 8;
        }
        super::unpack_scalar(&src[2 * at..], &mut dst[at..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fp16_value_survives_the_trip_to_float32_and_back() {
        for h in 0..=u16::MAX {
            let x = f16_bits_to_f32(h);
            let back = f32_to_f16_bits(x);
            if x.is_nan() {
                assert!(f16_bits_to_f32(back).is_nan(), "{h:#06x}");
            } else {
                assert_eq!(back, h, "{h:#06x} = {x}");
            }
        }
    }

    #[test]
    fn known_values() {
        let cases: [(f32, u16); 14] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (0.5, 0x3800),
            (65504.0, 0x7BFF),
            (6.103_515_6e-5, 0x0400), // the smallest normal, 2^-14
            (5.960_464_5e-8, 0x0001), // the smallest subnormal, 2^-24
            (f32::INFINITY, 0x7C00),
            (f32::NEG_INFINITY, 0xFC00),
            (1.000_976_6, 0x3C01), // 1 + 2^-10
            (65520.0, 0x7C00), // the midpoint to the next power of two rounds to infinity (ties to even)
            (65519.996, 0x7BFF),
            (1e10, 0x7C00),
        ];
        for (x, h) in cases {
            assert_eq!(f32_to_f16_bits(x), h, "{x}");
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
        assert_eq!(f16_bits_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x03FF), 1023.0 * 2.0_f32.powi(-24));
    }

    /// The nearest FP16 value, ties to even: checked against the two neighbours of the result on a few million floats of every magnitude, the ties and the boundaries of the subnormals and of the overflow among them.
    #[test]
    fn rounding_is_to_the_nearest_with_ties_to_the_even_mantissa() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut samples: Vec<f32> = Vec::new();
        for _ in 0..3_000_000 {
            samples.push(f32::from_bits(next()));
        }
        // magnitudes inside the FP16 range, and the exact midpoints between neighbours (the ties) and values just beside them
        for _ in 0..2_000_000 {
            let h = (next() % 0x7BFF) as u16;
            let (lo, hi) = (f16_bits_to_f32(h), f16_bits_to_f32(h + 1));
            let mid = ((f64::from(lo) + f64::from(hi)) / 2.0) as f32;
            samples.extend([
                mid,
                f32::from_bits(mid.to_bits() + 1),
                f32::from_bits(mid.to_bits() - 1),
                -mid,
            ]);
        }
        samples.extend([
            65504.0,
            65519.0,
            65520.0,
            65520.004,
            2.0_f32.powi(-25),
            2.0_f32.powi(-25) * 1.000_000_1,
            2.0_f32.powi(-24),
            2.0_f32.powi(-15),
        ]);
        for x in samples {
            let h = f32_to_f16_bits(x);
            if x.is_nan() {
                assert!(f16_bits_to_f32(h).is_nan());
                continue;
            }
            let v = f16_bits_to_f32(h);
            if x.is_infinite() || v.is_infinite() {
                // infinity only for infinity or from 65,520 up
                assert_eq!(
                    v.is_infinite(),
                    x.is_infinite() || x.abs() >= 65520.0,
                    "{x}"
                );
                continue;
            }
            let err = (f64::from(x) - f64::from(v)).abs();
            // the finite neighbours of the result, of the same sign (the magnitude's bit pattern is monotonic)
            let (sign, magnitude) = (h & 0x8000, h & 0x7FFF);
            let mut neighbours = Vec::new();
            if magnitude > 0 {
                neighbours.push(sign | (magnitude - 1));
            }
            if magnitude + 1 < 0x7C00 {
                neighbours.push(sign | (magnitude + 1));
            }
            for neighbour in neighbours {
                let w = f16_bits_to_f32(neighbour);
                let other = (f64::from(x) - f64::from(w)).abs();
                assert!(err <= other, "{x}: {v} is not the nearest, {w} is nearer");
                if err == other {
                    assert_eq!(h & 1, 0, "{x}: a tie must go to the even mantissa");
                }
            }
        }
    }

    /// The slice functions (the F16C instructions where the CPU has them) give the very bits of the scalar functions: on random floats of every magnitude, the ties, the boundaries, infinities and NaN, for lengths that are and are
    /// not multiples of eight.
    #[test]
    fn the_slice_functions_equal_the_scalar_ones_bit_for_bit() {
        let mut state = 0x1234_5678_9ABC_DEF1_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut samples: Vec<f32> = (0..4_000_003).map(|_| f32::from_bits(next())).collect();
        for _ in 0..500_000 {
            let h = (next() % 0x7BFF) as u16;
            let mid =
                ((f64::from(f16_bits_to_f32(h)) + f64::from(f16_bits_to_f32(h + 1))) / 2.0) as f32;
            samples.extend([
                mid,
                f32::from_bits(mid.to_bits() + 1),
                f32::from_bits(mid.to_bits() - 1),
                -mid,
            ]);
        }
        samples.extend([
            0.0,
            -0.0,
            65504.0,
            65519.99,
            65520.0,
            -65520.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-8,
            6e-8,
            5.96e-8,
            2.98e-8,
        ]);
        // rounding in place
        let mut fast = samples.clone();
        let all_finite = round_slice_to_f16(&mut fast);
        let slow: Vec<f32> = samples.iter().map(|&x| round_to_f16(x)).collect();
        for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{} gave {a} against {b}",
                samples[i]
            );
        }
        assert_eq!(all_finite, slow.iter().all(|v| v.is_finite()));
        // packing and unpacking, with every length from 0 to 40 to cover the tails
        for len in 0..=40_usize {
            let src = &samples[1000..1000 + len];
            let (mut fast_bytes, mut slow_bytes) = (vec![0_u8; 2 * len], vec![0_u8; 2 * len]);
            pack_f16_into(src, &mut fast_bytes);
            pack_scalar(src, &mut slow_bytes);
            for (i, x) in src.iter().enumerate() {
                if x.is_nan() {
                    continue;
                }
                assert_eq!(
                    fast_bytes[2 * i..2 * i + 2],
                    slow_bytes[2 * i..2 * i + 2],
                    "{x}"
                );
            }
            let (mut fast_values, mut slow_values) = (vec![0_f32; len], vec![0_f32; len]);
            unpack_f16_into(&slow_bytes, &mut fast_values);
            unpack_scalar(&slow_bytes, &mut slow_values);
            for (a, b) in fast_values.iter().zip(&slow_values) {
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
            }
        }
        // a whole pattern space of FP16 numbers through the unpack: exact
        let all: Vec<u8> = (0..=u16::MAX).flat_map(|h| h.to_le_bytes()).collect();
        let (mut fast_values, mut slow_values) = (vec![0_f32; 65536], vec![0_f32; 65536]);
        unpack_f16_into(&all, &mut fast_values);
        unpack_scalar(&all, &mut slow_values);
        for (a, b) in fast_values.iter().zip(&slow_values) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        // out of range and NaN are reported
        for bad in [65520.0_f32, f32::INFINITY, f32::NAN, -80000.0] {
            for len in [1_usize, 7, 8, 9, 17] {
                let mut v = vec![1.0_f32; len];
                v[len - 1] = bad;
                assert!(!round_slice_to_f16(&mut v), "{bad} in {len}");
            }
        }
        let mut fine = vec![65504.0_f32, -65504.0, 0.5, 3.0, 1e-9, -1e-9, 7.0, 8.0, 9.0];
        assert!(round_slice_to_f16(&mut fine));
    }

    /// Every one of the 2^32 float32 values through the slice function and the scalar one (a few minutes in release): `cargo test --release -p mesh-engine fp16 -- --ignored`.
    #[test]
    #[ignore = "exhaustive, about a minute in release"]
    fn every_float32_value_rounds_the_same_with_the_slice_function() {
        let mut block = vec![0_f32; 1 << 20];
        for high in 0..(1_u32 << 12) {
            for (i, v) in block.iter_mut().enumerate() {
                *v = f32::from_bits((high << 20) | i as u32);
            }
            let original = block.clone();
            round_slice_to_f16(&mut block);
            for (a, x) in block.iter().zip(&original) {
                let b = round_to_f16(*x);
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "{:#010x}",
                    x.to_bits()
                );
            }
        }
    }

    #[test]
    fn rounding_twice_changes_nothing() {
        for h in 0..=u16::MAX {
            let x = f16_bits_to_f32(h);
            if !x.is_nan() {
                assert_eq!(round_to_f16(x).to_bits(), x.to_bits());
            }
        }
    }
}
