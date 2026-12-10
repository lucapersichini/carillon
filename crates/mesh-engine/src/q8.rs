//! Narrow block wires for the ring's exchanges (2026-11-26, the 1 Gbit/s question: `docs/research/gigabit-lan.md`): a vector of values goes as one small signed integer a value and one FP16 scale every `BLOCK` values. The 8-bit
//! wire (`levels` 127) takes a byte a value, 66 bytes for 64 values against 128 on the FP16 wire, and the transport sends it (`pack_q8_into` / `unpack_q8_into`). The 6-bit and 4-bit roundings (`levels` 31 and 7) exist for the
//! quality check only (`round_slice_to_levels`): nothing packs them. All are APPROXIMATIONS of the messages (the weights are not touched) and have to pass the quality rule of ADR 0097 on the real model before they are used:
//! `nemotron-wire-check` measures them.
//!
//! The rounding, which is all the ring needs to know to emulate a wire: a block of values `x` has `amax = max |x|`, its scale is `s = fp16(amax / levels)` and a value becomes `k * s` with the integer
//! `k = clamp(round(x / s), -levels, levels)` (`round` goes half away from zero). A block of zeros stays zeros; a block whose scale is below FP16's smallest number (for 8 bits, `amax` under about 7.6e-6) becomes zeros; a value
//! that is not finite, or a scale that FP16 cannot hold (for 8 bits, `amax` above about 8.3e6), is refused. A value rounded to zero is +0. The result is the same bits on every CPU (IEEE additions, multiplications and divisions,
//! no fused operation, `round_to_f16` of the FP16 module; the AVX2 code is tested against the scalar one). The error of a value is at most half a step, `amax / (2 * levels)`, plus the clamp's `amax / 2048` when the FP16 scale came
//! out a little below `amax / levels`: for 8 bits 0.4 to 0.5 percent of the largest value of the block, where the FP16 wire's is 0.05 percent of each value. (A block of values under 0.0078 has a subnormal FP16 scale, a multiple
//! of 2^-24, which adds at most 127 * 2^-25 = 4e-6 to the error of a value: nothing against a stream whose values are of the order of 1.)
//!
//! The 8-bit message: block after block, each the scale (FP16, two bytes, little-endian) and then its codes `k` (a signed byte each; the last block may have fewer than `BLOCK`). `unpack_q8_into(pack_q8_into(x))` is
//! `round_slice_to_levels(x, 127)` to the bit: the two PCs of a swap, one of which only receives the bytes, add the same two numbers.
use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};

/// Values that share one scale.
pub const BLOCK: usize = 64;

/// The largest code of the 8-bit wire (and of the 6-bit and 4-bit roundings).
pub const LEVELS_8: u8 = 127;
pub const LEVELS_6: u8 = 31;
pub const LEVELS_4: u8 = 7;

/// Bytes a block takes on the 8-bit wire when it is full: its scale and a byte a value.
const FULL: usize = BLOCK + 2;

/// Bytes a vector of `len` values takes on the 8-bit wire: a byte a value and two bytes of scale a block.
pub fn wire_bytes(len: usize) -> usize {
    len + 2 * len.div_ceil(BLOCK)
}

/// The block's scale as FP16 bits, `None` if a value is not finite or the scale does not fit FP16. A scale of zero (a block of zeros, or one too small for FP16) is `Some(0)`.
fn scale_bits(amax: f32, levels: f32) -> Option<u16> {
    if !amax.is_finite() {
        return None;
    }
    let bits = f32_to_f16_bits(amax / levels);
    f16_bits_to_f32(bits).is_finite().then_some(bits)
}

/// The largest magnitude of a block, `+inf` if a value is not finite.
fn amax_scalar(block: &[f32]) -> f32 {
    let mut amax = 0_f32;
    for &v in block {
        if !v.is_finite() {
            return f32::INFINITY;
        }
        amax = amax.max(v.abs());
    }
    amax
}

/// One block's codes with its scale's inverse: `clamp(round(v * inverse), -levels, levels)`.
fn code(v: f32, inverse: f32, levels: f32) -> i8 {
    (v * inverse).round().clamp(-levels, levels) as i8
}

fn pack_block_scalar(block: &[f32], levels: f32, out: &mut [u8]) -> bool {
    let Some(bits) = scale_bits(amax_scalar(block), levels) else {
        return false;
    };
    out[..2].copy_from_slice(&bits.to_le_bytes());
    let scale = f16_bits_to_f32(bits);
    if scale == 0. {
        out[2..].fill(0);
        return true;
    }
    let inverse = 1. / scale;
    for (&v, byte) in block.iter().zip(&mut out[2..]) {
        *byte = code(v, inverse, levels) as u8;
    }
    true
}

fn unpack_block_scalar(block: &[u8], out: &mut [f32]) {
    let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (&byte, v) in block[2..].iter().zip(out) {
        *v = f32::from(byte as i8) * scale;
    }
}

fn pack_scalar(values: &[f32], levels: f32, packed: &mut [u8]) -> bool {
    values
        .chunks(BLOCK)
        .zip(packed.chunks_mut(FULL))
        .all(|(block, out)| pack_block_scalar(block, levels, out))
}

fn unpack_scalar(packed: &[u8], values: &mut [f32]) {
    for (block, out) in packed.chunks(FULL).zip(values.chunks_mut(BLOCK)) {
        unpack_block_scalar(block, out);
    }
}

fn pack_levels_into(values: &[f32], levels: u8, packed: &mut [u8]) -> bool {
    assert_eq!(
        packed.len(),
        wire_bytes(values.len()),
        "a byte a value and two a block"
    );
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was just detected and the lengths checked.
        return unsafe { x86::pack(values, f32::from(levels), packed) };
    }
    pack_scalar(values, f32::from(levels), packed)
}

/// The 8-bit message of `values` into `packed` (`wire_bytes(values.len())` bytes). False (and `packed` partly written) if a value is not finite or a block's scale does not fit FP16: the exchange fails loudly instead of sending it.
pub fn pack_q8_into(values: &[f32], packed: &mut [u8]) -> bool {
    pack_levels_into(values, LEVELS_8, packed)
}

/// The values of an 8-bit message (`packed` of `wire_bytes(values.len())` bytes), exactly `k * s`. Codes of the 6-bit and 4-bit roundings unpack the same way (their messages are as large: only the 8-bit one is sent).
pub fn unpack_q8_into(packed: &[u8], values: &mut [f32]) {
    assert_eq!(
        packed.len(),
        wire_bytes(values.len()),
        "a byte a value and two a block"
    );
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was just detected and the lengths checked.
        unsafe { x86::unpack(packed, values) };
        return;
    }
    unpack_scalar(packed, values);
}

/// Rounds `values` to what a block wire of `levels` (1 to 127) carries, in place. False (and `values` partly rounded) if a value is not finite or a block's scale does not fit FP16.
pub fn round_slice_to_levels(values: &mut [f32], levels: u8) -> bool {
    assert!((1..=LEVELS_8).contains(&levels), "a code is a signed byte");
    let mut packed = [0_u8; FULL];
    for block in values.chunks_mut(BLOCK) {
        let out = &mut packed[..block.len() + 2];
        if !pack_levels_into(block, levels, out) {
            return false;
        }
        unpack_q8_into(out, block);
    }
    true
}

/// Rounds `values` to what the 8-bit wire carries, in place (`round_slice_to_levels(values, 127)`).
pub fn round_slice_to_q8(values: &mut [f32]) -> bool {
    round_slice_to_levels(values, LEVELS_8)
}

// The slices with AVX2: a full block is eight vectors of eight; the short last block of a vector goes through the scalar functions. `round` of Rust goes half away from zero, which the CPU has no instruction for: adding
// `copysign(0.49999997, x)` (the largest float below a half) and truncating gives the same integer for every |x| below 2^23 (here a code before the clamp is under 200).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BLOCK, FULL, pack_block_scalar, scale_bits, unpack_block_scalar};
    use crate::fp16::f16_bits_to_f32;
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU must have AVX2; `packed.len() == wire_bytes(values.len())`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pack(values: &[f32], levels: f32, packed: &mut [u8]) -> bool {
        let sign = _mm256_set1_ps(-0.0);
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let below_half = _mm256_set1_ps(0.499_999_97);
        let (high, low) = (_mm256_set1_ps(levels), _mm256_set1_ps(-levels));
        // the order of the 32-bit lanes after the two packs, which work inside each half of the register
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (block, out) in values.chunks(BLOCK).zip(packed.chunks_mut(FULL)) {
            if block.len() != BLOCK {
                if !pack_block_scalar(block, levels, out) {
                    return false;
                }
                continue;
            }
            let mut x = [_mm256_setzero_ps(); 8];
            let mut amax = _mm256_setzero_ps();
            let mut not_finite = _mm256_setzero_ps();
            for (j, lane) in x.iter_mut().enumerate() {
                // SAFETY: eight values from 8 j of a block of 64.
                *lane = unsafe { _mm256_loadu_ps(block.as_ptr().add(8 * j)) };
                let magnitude = _mm256_andnot_ps(sign, *lane);
                amax = _mm256_max_ps(amax, magnitude);
                // true for infinity and for NaN
                not_finite = _mm256_or_ps(
                    not_finite,
                    _mm256_cmp_ps::<_CMP_NLT_UQ>(magnitude, infinity),
                );
            }
            if _mm256_movemask_ps(not_finite) != 0 {
                return false;
            }
            let half = _mm_max_ps(
                _mm256_castps256_ps128(amax),
                _mm256_extractf128_ps::<1>(amax),
            );
            let quarter = _mm_max_ps(half, _mm_movehl_ps(half, half));
            let largest = _mm_cvtss_f32(_mm_max_ss(quarter, _mm_shuffle_ps::<1>(quarter, quarter)));
            let Some(bits) = scale_bits(largest, levels) else {
                return false;
            };
            out[..2].copy_from_slice(&bits.to_le_bytes());
            let scale = f16_bits_to_f32(bits);
            if scale == 0. {
                out[2..].fill(0);
                continue;
            }
            let inverse = _mm256_set1_ps(1. / scale);
            let mut codes = [_mm256_setzero_si256(); 8];
            for (c, &lane) in codes.iter_mut().zip(&x) {
                let q = _mm256_mul_ps(lane, inverse);
                let away = _mm256_add_ps(q, _mm256_or_ps(below_half, _mm256_and_ps(sign, q)));
                let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(away);
                *c = _mm256_cvttps_epi32(_mm256_max_ps(low, _mm256_min_ps(high, rounded)));
            }
            for j in 0..2 {
                let a = _mm256_packs_epi32(codes[4 * j], codes[4 * j + 1]);
                let b = _mm256_packs_epi32(codes[4 * j + 2], codes[4 * j + 3]);
                let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
                // SAFETY: 32 bytes from 2 + 32 j of a full block's 66.
                unsafe {
                    _mm256_storeu_si256(out.as_mut_ptr().add(2 + 32 * j).cast::<__m256i>(), bytes)
                };
            }
        }
        true
    }

    /// # Safety
    /// The CPU must have AVX2; `packed.len() == wire_bytes(values.len())`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn unpack(packed: &[u8], values: &mut [f32]) {
        for (block, out) in packed.chunks(FULL).zip(values.chunks_mut(BLOCK)) {
            if out.len() != BLOCK {
                unpack_block_scalar(block, out);
                continue;
            }
            let scale = _mm256_set1_ps(f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])));
            for j in 0..8 {
                // SAFETY: eight bytes from 2 + 8 j of a full block's 66, eight values from 8 j of 64.
                let bytes =
                    unsafe { _mm_loadl_epi64(block.as_ptr().add(2 + 8 * j).cast::<__m128i>()) };
                let x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), scale);
                unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * j), x) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The FP16 scale of a block of small values (under 0.0078) is a subnormal, a multiple of 2^-24: its own rounding adds up to 2^-25 to the scale, `levels` times that to a value.
    const SUBNORMAL_STEP: f32 = 1.0 / 33_554_432.0;

    /// What a value may move by in a block of largest value `amax`: half a step, the clamp when the FP16 scale came out a little low, and the subnormal scale's own rounding.
    fn bound(amax: f32, levels: u8) -> f32 {
        let levels = f32::from(levels);
        amax * (0.5 / levels + 1. / 1024.) + levels * SUBNORMAL_STEP + 1e-12
    }

    /// Values of every size and sign, a block at a time of another magnitude (a few outliers among small values, as activations have).
    fn sample(len: usize) -> Vec<f32> {
        let mut state = 11_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        (0..len)
            .map(|i| {
                let unit = (next() & 0xFFFF) as f32 / 65536. - 0.5;
                let magnitude = (1_u32 << (i / BLOCK % 12)) as f32 * 1e-3;
                let outlier = if next() % 200 == 0 { 40. } else { 1. };
                unit * magnitude * outlier
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn the_wire_costs_a_byte_a_value_and_two_bytes_of_scale_a_block() {
        assert_eq!(wire_bytes(2688), 2772);
        assert_eq!(wire_bytes(64), 66);
        assert_eq!(wire_bytes(65), 65 + 4);
        assert_eq!(wire_bytes(0), 0);
    }

    #[test]
    fn a_value_is_within_half_a_step_and_a_clamp_of_what_was_sent_in_every_block() {
        for levels in [LEVELS_8, LEVELS_6, LEVELS_4] {
            for len in [64, 100, 2688] {
                let original = sample(len);
                let mut rounded = original.clone();
                assert!(round_slice_to_levels(&mut rounded, levels));
                for (block_a, block_b) in original.chunks(BLOCK).zip(rounded.chunks(BLOCK)) {
                    let amax = block_a.iter().fold(0_f32, |m, v| m.max(v.abs()));
                    for (a, b) in block_a.iter().zip(block_b) {
                        assert!(
                            (a - b).abs() <= bound(amax, levels),
                            "{a} -> {b} in a block of largest {amax}, {levels} levels"
                        );
                    }
                    // the largest value of a block is carried almost exactly
                    let top = block_a
                        .iter()
                        .copied()
                        .fold(0_f32, |m, v| if v.abs() > m.abs() { v } else { m });
                    let sent = block_b[block_a.iter().position(|&v| v == top).unwrap()];
                    assert!(
                        (top - sent).abs() <= amax / 1000. + f32::from(levels) * SUBNORMAL_STEP,
                        "{top} -> {sent}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_narrower_rounding_takes_no_more_distinct_values_than_its_levels() {
        for levels in [LEVELS_8, LEVELS_6, LEVELS_4] {
            let mut v = sample(BLOCK);
            assert!(round_slice_to_levels(&mut v, levels));
            let mut seen = bits(&v);
            seen.sort_unstable();
            seen.dedup();
            assert!(
                seen.len() <= 2 * usize::from(levels) + 1,
                "{} values for {levels} levels",
                seen.len()
            );
        }
    }

    #[test]
    fn zeros_stay_zeros_tiny_blocks_become_zeros_and_the_sign_is_kept() {
        let mut v = vec![0_f32; 130];
        v[1] = -0.;
        v[70] = 1e-7; // alone in its block: a scale FP16 cannot hold
        v[129] = -3.; // in the short last block of two values
        assert!(round_slice_to_q8(&mut v));
        assert!(
            v[..64].iter().all(|&x| x.to_bits() == 0),
            "zeros come out as +0"
        );
        assert!(
            v[64..128].iter().all(|&x| x == 0.),
            "the block of 1e-7 is zeros"
        );
        assert_eq!(v[128], 0.);
        assert!((v[129] + 3.).abs() < 0.02 && v[129] < 0.);
    }

    #[test]
    fn a_value_that_is_not_finite_or_a_scale_fp16_cannot_hold_is_refused() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e10, -1e10] {
            // in a full block and in the short last one
            for (len, at) in [(70, 3), (70, 69), (128, 127)] {
                let mut v = vec![1_f32; len];
                v[at] = bad;
                let mut packed = vec![0_u8; wire_bytes(len)];
                assert!(
                    !pack_scalar(&v, 127., &mut packed),
                    "{bad} at {at} of {len}, the scalar code"
                );
                assert!(!round_slice_to_q8(&mut v), "{bad} at {at} of {len}");
            }
        }
        let mut edge = vec![8.0e6_f32, 1., 2.];
        assert!(round_slice_to_q8(&mut edge));
    }

    /// The AVX2 code and the scalar code write the same bytes and read the same values, whole blocks and short ones, ties and boundaries among the values.
    #[test]
    fn the_fast_pack_and_unpack_are_the_scalar_ones_to_the_bit() {
        let mut values = sample(2688 + 37);
        // blocks whose scale is exactly 1 (amax = 127), with every half-way value on both sides of zero
        for (i, v) in values[..2 * BLOCK].iter_mut().enumerate() {
            *v = if i % BLOCK == 0 {
                127.
            } else {
                (i as f32 - 64.) + if i % 2 == 0 { 0.5 } else { -0.5 }
            };
        }
        values[3 * BLOCK..4 * BLOCK].fill(0.);
        values[4 * BLOCK..5 * BLOCK].fill(1e-8);
        values[5 * BLOCK] = 4.0e5; // a large block, its scale inside FP16 for every number of levels
        values[6 * BLOCK + 1] = 0.499_999_97;
        values[6 * BLOCK] = 127.;
        values[6 * BLOCK + 2] = -0.499_999_97;
        for levels in [LEVELS_8, LEVELS_6, LEVELS_4] {
            for len in [1, 63, 64, 65, 128, 2688, 2725] {
                let v = &values[..len];
                let mut fast = vec![0xAB_u8; wire_bytes(len)];
                let mut slow = vec![0xCD_u8; wire_bytes(len)];
                assert!(pack_levels_into(v, levels, &mut fast));
                assert!(pack_scalar(v, f32::from(levels), &mut slow));
                assert_eq!(fast, slow, "{len} values, {levels} levels");
                let (mut a, mut b) = (vec![9_f32; len], vec![7_f32; len]);
                unpack_q8_into(&fast, &mut a);
                unpack_scalar(&slow, &mut b);
                assert_eq!(bits(&a), bits(&b), "{len} values, {levels} levels");
            }
        }
    }

    #[test]
    fn what_unpacks_is_the_rounding_to_the_bit() {
        let original = sample(2688 + 5);
        let mut packed = vec![0_u8; wire_bytes(original.len())];
        assert!(pack_q8_into(&original, &mut packed));
        let mut received = vec![0_f32; original.len()];
        unpack_q8_into(&packed, &mut received);
        let mut rounded = original.clone();
        assert!(round_slice_to_q8(&mut rounded));
        assert_eq!(bits(&received), bits(&rounded));
    }

    /// The rounding is a function of the block alone: the same values give the same bits whatever came before them, and a second rounding of rounded values changes them by no more than the first did.
    #[test]
    fn the_rounding_is_deterministic_and_the_second_one_moves_nothing_much() {
        let original = sample(2688);
        let (mut a, mut b) = (original.clone(), original.clone());
        assert!(round_slice_to_q8(&mut a) && round_slice_to_q8(&mut b));
        assert_eq!(bits(&a), bits(&b));
        let mut twice = a.clone();
        assert!(round_slice_to_q8(&mut twice));
        for (block_a, block_b) in a.chunks(BLOCK).zip(twice.chunks(BLOCK)) {
            let amax = block_a.iter().fold(0_f32, |m, v| m.max(v.abs()));
            assert!(
                block_a
                    .iter()
                    .zip(block_b)
                    .all(|(x, y)| (x - y).abs() <= bound(amax, LEVELS_8))
            );
        }
    }
}
