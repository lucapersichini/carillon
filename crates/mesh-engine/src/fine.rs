//! Block formats of 4 and 5 bits for the exchanged sums (PERF-264). The 4-bit integers of an even block (`int4-b16`: inside the quality rule on Qwen3.6, PERF-264) are packed and sent (`Fine::packs`); the floating
//! formats are for the quality check only: nothing packs them, a ring sends them as four bytes a value. They follow the OCP Microscaling block formats (MX): a block of `block` values shares one scale, a value is one
//! of a few magnitudes times it.
//!
//! `Fp4` is E2M1: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6; `Fp5` is E2M2: 0, 0.25, ..., 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7. Their shared scale is a power of two, `2^(floor(log2(max |x|)) - 2)` (a byte on the wire), so
//! values up to `max |x|` land on the grid's upper half and those above its largest magnitude are held at it. `Int4` is the 8-bit wire's rule with 7 levels and the given block (`q8`: an FP16 scale a block). A wider
//! block is cheaper and lets one large value flatten its neighbours more.
//!
//! The packed `Int4` message: block after block, each the scale (FP16, two bytes, little-endian) and then its codes, two to a byte (the first in the low four bits, two's complement, -7 to 7). `unpack_into(pack_into(x))`
//! is `round(x)` to the bit, which is all the ring needs: the PC that only receives the bytes adds the same numbers as the one that sent them.
use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};

/// The kinds of value a block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fp4,
    Fp5,
    Int4,
}

/// A block format: the kind of value and the values that share a scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fine {
    pub kind: Kind,
    pub block: u16,
}

/// Whether the 4-bit wire rounds, packs and unpacks a whole message in one loop (PERF-304). On unless a measurement turns it off.
static ONE_PASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// For measurements: `false` goes back to the way before PERF-304, a block at a time (pack, then unpack what was packed), in the same program; the same bits either way.
pub fn set_one_pass_rounding(on: bool) {
    ONE_PASS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the 4-bit wire rounds a vector in place the vector way (PERF-334). On unless a measurement turns it off.
static VECTOR_ROUNDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// For measurements: `false` rounds a value at a time again, as before PERF-334; the same bits either way.
pub fn set_vector_rounding(on: bool) {
    VECTOR_ROUNDING.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(target_arch = "x86_64")]
fn one_pass() -> bool {
    ONE_PASS.load(std::sync::atomic::Ordering::Relaxed)
}

const FP4: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
const FP5: [f32; 16] = [
    0., 0.25, 0.5, 0.75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5., 6., 7.,
];

impl Fine {
    /// `fp4-bN`, `fp5-bN` or `int4-bN` with N from 1 to 4096.
    pub fn parse(name: &str) -> Option<Self> {
        let (kind, block) = name.split_once("-b")?;
        let kind = match kind {
            "fp4" => Kind::Fp4,
            "fp5" => Kind::Fp5,
            "int4" => Kind::Int4,
            _ => return None,
        };
        let block: u16 = block.parse().ok().filter(|b| (1..=4096).contains(b))?;
        Some(Self { kind, block })
    }

    /// The bytes `len` values would take: the values' bits, and a scale a block (one byte, or two for `Int4`'s FP16).
    pub fn wire_bytes(&self, len: usize) -> usize {
        let (bits, scale) = match self.kind {
            Kind::Fp4 => (4, 1),
            Kind::Fp5 => (5, 1),
            Kind::Int4 => (4, 2),
        };
        (len * bits).div_ceil(8) + len.div_ceil(usize::from(self.block)) * scale
    }

    /// Whether the format's messages are packed into bytes (and not sent as four bytes a value).
    pub fn packs(&self) -> bool {
        self.kind == Kind::Int4 && self.block.is_multiple_of(2)
    }

    /// The message of `values` into `out` (`wire_bytes(values.len())` bytes) of a format that packs. False (and `out` partly written) if a value is not finite or a block's scale does not fit FP16.
    pub fn pack_into(&self, values: &[f32], out: &mut [u8]) -> bool {
        assert!(
            self.packs() && out.len() == self.wire_bytes(values.len()),
            "a format that packs, and room for its message"
        );
        let block = usize::from(self.block);
        values
            .chunks(block)
            .zip(out.chunks_mut(2 + block / 2))
            .all(|(values, out)| {
                #[cfg(target_arch = "x86_64")]
                if values.len() == 16 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 was just detected; the block has sixteen values and its bytes ten.
                    return unsafe { x86::pack16(values, out) };
                }
                pack_block(values, out)
            })
    }

    /// `pack_into` that also puts into `values` what the bytes stand for (what `unpack_into` of them gives, to the bit: the sender adds the same numbers as the partner that only receives the bytes), in one pass:
    /// the step of a sum on this wire. False (and `values` and `out` partly written) if a value is not finite or a block's scale does not fit FP16.
    pub fn pack_round_into(&self, values: &mut [f32], out: &mut [u8]) -> bool {
        assert!(
            self.packs() && out.len() == self.wire_bytes(values.len()),
            "a format that packs, and room for its message"
        );
        #[cfg(target_arch = "x86_64")]
        if one_pass()
            && self.block == 16
            && values.len().is_multiple_of(16)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C were just detected; `values` is whole blocks of sixteen and `out` their ten bytes each.
            return unsafe { x86::pack_run(values, out) };
        }
        if !self.pack_into(values, out) {
            return false;
        }
        self.unpack_into(out, values);
        true
    }

    /// The values of a message `pack_into` wrote (`values.len()` of them).
    pub fn unpack_into(&self, packed: &[u8], values: &mut [f32]) {
        assert!(
            self.packs() && packed.len() == self.wire_bytes(values.len()),
            "a message of this format and length"
        );
        #[cfg(target_arch = "x86_64")]
        if one_pass()
            && self.block == 16
            && values.len().is_multiple_of(16)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 was just detected; `values` is whole blocks of sixteen and `packed` their ten bytes each.
            unsafe { x86::unpack_run(packed, values) };
            return;
        }
        let block = usize::from(self.block);
        for (values, packed) in values.chunks_mut(block).zip(packed.chunks(2 + block / 2)) {
            #[cfg(target_arch = "x86_64")]
            if values.len() == 16 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was just detected; the block has sixteen values and its bytes ten.
                unsafe { x86::unpack16(packed, values) };
                continue;
            }
            unpack_block(packed, values);
        }
    }

    /// Rounds `values` to what the format carries, block by block, in place. False (and `values` partly rounded) if a value is not finite (or, of the integers, a block's scale does not fit FP16).
    /// Whole blocks of sixteen of the 4-bit integers go the vector way (PERF-334: the plain loop below calls the library's rounding for every value, and the halved sum of a long read rounds most of its vector).
    pub fn round(&self, values: &mut [f32]) -> bool {
        #[cfg(target_arch = "x86_64")]
        if VECTOR_ROUNDING.load(std::sync::atomic::Ordering::Relaxed)
            && one_pass()
            && self.kind == Kind::Int4
            && self.block == 16
            && values.len().is_multiple_of(16)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2 and F16C were just detected; `values` is whole blocks of sixteen.
            return unsafe { x86::round_run(values) };
        }
        self.round_plain(values)
    }

    /// `round`, a value at a time.
    fn round_plain(&self, values: &mut [f32]) -> bool {
        for block in values.chunks_mut(usize::from(self.block)) {
            let mut amax = 0_f32;
            for &v in block.iter() {
                if !v.is_finite() {
                    return false;
                }
                amax = amax.max(v.abs());
            }
            if amax == 0. {
                block.fill(0.);
                continue;
            }
            match self.kind {
                Kind::Int4 => {
                    let scale = f16_bits_to_f32(f32_to_f16_bits(amax / 7.));
                    if !scale.is_finite() {
                        return false;
                    }
                    for v in block.iter_mut() {
                        // a value that rounds to no level is +0, as its code unpacks
                        *v = if scale == 0. {
                            0.
                        } else {
                            f32::from(code(*v, scale)) * scale
                        };
                    }
                }
                Kind::Fp4 | Kind::Fp5 => {
                    // floor(log2(amax)) from the exponent field (a subnormal's is the smallest normal's: its values round to the grid's low end)
                    let exponent = ((amax.to_bits() >> 23) as i32 - 127).max(-126) - 2;
                    let scale = 2_f32.powi(exponent);
                    let grid: &[f32] = if self.kind == Kind::Fp4 { &FP4 } else { &FP5 };
                    for v in block.iter_mut() {
                        let x = v.abs() / scale;
                        // the nearest magnitude of the grid (the larger at a tie), the largest above it
                        let nearest = grid.iter().copied().fold(0_f32, |best, g| {
                            if (g - x).abs() <= (best - x).abs() {
                                g
                            } else {
                                best
                            }
                        });
                        *v = (nearest * scale).copysign(if nearest == 0. { 1. } else { *v });
                    }
                }
            }
        }
        true
    }
}

/// A value's level: `v / scale` rounded half away from zero, held within -7 and 7.
fn code(v: f32, scale: f32) -> i8 {
    (v / scale).round().clamp(-7., 7.) as i8
}

fn pack_block(values: &[f32], out: &mut [u8]) -> bool {
    let mut amax = 0_f32;
    for &v in values {
        if !v.is_finite() {
            return false;
        }
        amax = amax.max(v.abs());
    }
    let bits = f32_to_f16_bits(amax / 7.);
    let scale = f16_bits_to_f32(bits);
    if !scale.is_finite() {
        return false;
    }
    out[..2].copy_from_slice(&bits.to_le_bytes());
    for (pair, byte) in values.chunks(2).zip(&mut out[2..]) {
        let nibble = |v: Option<&f32>| {
            v.map_or(0, |&v| {
                if scale == 0. {
                    0
                } else {
                    code(v, scale) as u8 & 15
                }
            })
        };
        *byte = nibble(pair.first()) | nibble(pair.get(1)) << 4;
    }
    true
}

fn unpack_block(packed: &[u8], values: &mut [f32]) {
    let scale = f16_bits_to_f32(u16::from_le_bytes([packed[0], packed[1]]));
    for (i, v) in values.iter_mut().enumerate() {
        let nibble = packed[2 + i / 2] >> (4 * (i % 2)) & 15;
        // two's complement of four bits
        *v = f32::from(((nibble ^ 8) as i8) - 8) * scale;
    }
}

/// The same for a block of sixteen with AVX2: the codes are the scalar ones (the same division, the half added with the value's sign and cut off is rounding half away from zero).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU must have AVX2; `values` has 16 values and `out` 10 bytes.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pack16(values: &[f32], out: &mut [u8]) -> bool {
        assert!(values.len() == 16 && out.len() == 10);
        // SAFETY: sixteen values.
        let (a, b) = unsafe {
            (
                _mm256_loadu_ps(values.as_ptr()),
                _mm256_loadu_ps(values.as_ptr().add(8)),
            )
        };
        let sign = _mm256_set1_ps(-0.0);
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let (abs_a, abs_b) = (_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b));
        // true for infinity and for NaN
        if _mm256_movemask_ps(_mm256_or_ps(
            _mm256_cmp_ps::<_CMP_NLT_UQ>(abs_a, infinity),
            _mm256_cmp_ps::<_CMP_NLT_UQ>(abs_b, infinity),
        )) != 0
        {
            return false;
        }
        let most = _mm256_max_ps(abs_a, abs_b);
        let half = _mm_max_ps(
            _mm256_castps256_ps128(most),
            _mm256_extractf128_ps::<1>(most),
        );
        let quarter = _mm_max_ps(half, _mm_movehl_ps(half, half));
        let amax = _mm_cvtss_f32(_mm_max_ss(quarter, _mm_shuffle_ps::<1>(quarter, quarter)));
        let bits = f32_to_f16_bits(amax / 7.);
        let scale = f16_bits_to_f32(bits);
        if !scale.is_finite() {
            return false;
        }
        out[..2].copy_from_slice(&bits.to_le_bytes());
        if scale == 0. {
            out[2..].fill(0);
            return true;
        }
        let s = _mm256_set1_ps(scale);
        let codes = |x: __m256| {
            let q = _mm256_div_ps(x, s);
            let away = _mm256_add_ps(
                q,
                _mm256_or_ps(_mm256_set1_ps(0.499_999_97), _mm256_and_ps(sign, q)),
            );
            let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(away);
            _mm256_cvttps_epi32(_mm256_max_ps(
                _mm256_set1_ps(-7.),
                _mm256_min_ps(_mm256_set1_ps(7.), rounded),
            ))
        };
        // the packs work inside each half of the register: the middle 64-bit lanes change places
        let words = _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_packs_epi32(codes(a), codes(b)));
        let bytes = _mm_packs_epi16(
            _mm256_castsi256_si128(words),
            _mm256_extracti128_si256::<1>(words),
        );
        let nibbles = _mm_and_si128(bytes, _mm_set1_epi8(15));
        // each pair: the first code plus sixteen times the second
        let pairs = _mm_maddubs_epi16(nibbles, _mm_set1_epi16(0x1001));
        let packed = _mm_packus_epi16(pairs, pairs);
        // SAFETY: eight bytes from the third of ten.
        unsafe { _mm_storel_epi64(out.as_mut_ptr().add(2) as *mut __m128i, packed) };
        true
    }

    /// The blocks of sixteen of `values` (a whole number of them) rounded and packed into `out` (ten bytes each), and `values` made what the bytes stand for, in one loop: the arithmetic of `pack16` then `unpack16` on
    /// every block (the same division, the same rounding half away from zero, the same clamp), the FP16 scale by F16C (round to nearest even, as `f32_to_f16_bits`: the tests compare them). False on a value that is not
    /// finite or a scale that does not fit FP16.
    ///
    /// # Safety
    /// The CPU must have AVX2 and F16C; `values.len()` is a multiple of 16 and `out.len()` is ten bytes a block.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn pack_run(values: &mut [f32], out: &mut [u8]) -> bool {
        assert!(values.len().is_multiple_of(16) && out.len() == values.len() / 16 * 10);
        // SAFETY: as this function's.
        unsafe { run::<true>(values, out) }
    }

    /// `pack_run`'s values alone: the same loop, writing no bytes.
    ///
    /// # Safety
    /// The CPU must have AVX2 and F16C; `values.len()` is a multiple of 16.
    #[target_feature(enable = "avx2,f16c")]
    pub unsafe fn round_run(values: &mut [f32]) -> bool {
        assert!(values.len().is_multiple_of(16));
        // SAFETY: as this function's.
        unsafe { run::<false>(values, &mut []) }
    }

    /// # Safety
    /// The CPU must have AVX2 and F16C; `values.len()` is a multiple of 16 and, with `BYTES`, `out.len()` is ten bytes a block.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn run<const BYTES: bool>(values: &mut [f32], out: &mut [u8]) -> bool {
        let sign = _mm256_set1_ps(-0.0);
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let (low, high) = (_mm256_set1_ps(-7.), _mm256_set1_ps(7.));
        let half_level = _mm256_set1_ps(0.499_999_97);
        let (nibble_mask, pair_weights) = (_mm_set1_epi8(15), _mm_set1_epi16(0x1001));
        let mut spare = [0_u8; 10];
        let mut rest = out;
        for block in values.as_chunks_mut::<16>().0 {
            let bytes: &mut [u8] = if BYTES {
                let (bytes, after) = std::mem::take(&mut rest).split_at_mut(10);
                rest = after;
                bytes
            } else {
                &mut spare
            };
            // SAFETY: sixteen values and ten bytes of this block.
            let (a, b) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr()),
                    _mm256_loadu_ps(block.as_ptr().add(8)),
                )
            };
            let (abs_a, abs_b) = (_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b));
            // true for infinity and for NaN
            if _mm256_movemask_ps(_mm256_or_ps(
                _mm256_cmp_ps::<_CMP_NLT_UQ>(abs_a, infinity),
                _mm256_cmp_ps::<_CMP_NLT_UQ>(abs_b, infinity),
            )) != 0
            {
                return false;
            }
            let most = _mm256_max_ps(abs_a, abs_b);
            let half = _mm_max_ps(
                _mm256_castps256_ps128(most),
                _mm256_extractf128_ps::<1>(most),
            );
            let quarter = _mm_max_ps(half, _mm_movehl_ps(half, half));
            let amax = _mm_cvtss_f32(_mm_max_ss(quarter, _mm_shuffle_ps::<1>(quarter, quarter)));
            // the scale: amax / 7 rounded to FP16 (to nearest, ties to even) and back
            let scale_half = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(amax / 7.));
            let scale = _mm_cvtss_f32(_mm_cvtph_ps(scale_half));
            if !scale.is_finite() {
                return false;
            }
            let bits = _mm_cvtsi128_si32(scale_half) as u16;
            bytes[..2].copy_from_slice(&bits.to_le_bytes());
            if scale == 0. {
                bytes[2..].fill(0);
                // SAFETY: sixteen values.
                unsafe {
                    _mm256_storeu_ps(block.as_mut_ptr(), _mm256_setzero_ps());
                    _mm256_storeu_ps(block.as_mut_ptr().add(8), _mm256_setzero_ps());
                }
                continue;
            }
            let s = _mm256_set1_ps(scale);
            let codes = |x: __m256| {
                let q = _mm256_div_ps(x, s);
                let away = _mm256_add_ps(q, _mm256_or_ps(half_level, _mm256_and_ps(sign, q)));
                let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(away);
                _mm256_cvttps_epi32(_mm256_max_ps(low, _mm256_min_ps(high, rounded)))
            };
            let (code_a, code_b) = (codes(a), codes(b));
            // the values the bytes stand for: the integer level times the scale, as `unpack16` makes them
            // SAFETY: sixteen values.
            unsafe {
                _mm256_storeu_ps(
                    block.as_mut_ptr(),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(code_a), s),
                );
                _mm256_storeu_ps(
                    block.as_mut_ptr().add(8),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(code_b), s),
                );
            }
            if !BYTES {
                continue;
            }
            // the packs work inside each half of the register: the middle 64-bit lanes change places
            let words = _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_packs_epi32(code_a, code_b));
            let packed_bytes = _mm_packs_epi16(
                _mm256_castsi256_si128(words),
                _mm256_extracti128_si256::<1>(words),
            );
            let nibbles = _mm_and_si128(packed_bytes, nibble_mask);
            // each pair: the first code plus sixteen times the second
            let pairs = _mm_maddubs_epi16(nibbles, pair_weights);
            let packed = _mm_packus_epi16(pairs, pairs);
            // SAFETY: eight bytes from the third of ten.
            unsafe { _mm_storel_epi64(bytes.as_mut_ptr().add(2) as *mut __m128i, packed) };
        }
        true
    }

    /// The blocks of sixteen of a message (ten bytes each) into `values`, in one loop: `unpack16` on every block.
    ///
    /// # Safety
    /// The CPU must have AVX2; `values.len()` is a multiple of 16 and `packed.len()` is ten bytes a block.
    #[target_feature(enable = "avx2")]
    pub unsafe fn unpack_run(packed: &[u8], values: &mut [f32]) {
        assert!(values.len().is_multiple_of(16) && packed.len() == values.len() / 16 * 10);
        let (nibble_mask, eight) = (_mm_set1_epi8(15), _mm_set1_epi8(8));
        for (block, bytes) in values.chunks_exact_mut(16).zip(packed.chunks_exact(10)) {
            let s = _mm256_set1_ps(f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])));
            // SAFETY: eight bytes from the third of ten.
            let raw = unsafe { _mm_loadl_epi64(bytes.as_ptr().add(2) as *const __m128i) };
            let low = _mm_and_si128(raw, nibble_mask);
            let high = _mm_and_si128(_mm_srli_epi16::<4>(raw), nibble_mask);
            let nibbles = _mm_unpacklo_epi8(low, high);
            let codes = _mm_sub_epi8(_mm_xor_si128(nibbles, eight), eight);
            let first = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)), s);
            let second = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(codes))),
                s,
            );
            // SAFETY: sixteen values.
            unsafe {
                _mm256_storeu_ps(block.as_mut_ptr(), first);
                _mm256_storeu_ps(block.as_mut_ptr().add(8), second);
            }
        }
    }

    /// # Safety
    /// The CPU must have AVX2; `packed` has 10 bytes and `values` 16 values.
    #[target_feature(enable = "avx2")]
    pub unsafe fn unpack16(packed: &[u8], values: &mut [f32]) {
        assert!(values.len() == 16 && packed.len() == 10);
        let s = _mm256_set1_ps(f16_bits_to_f32(u16::from_le_bytes([packed[0], packed[1]])));
        // SAFETY: eight bytes from the third of ten.
        let bytes = unsafe { _mm_loadl_epi64(packed.as_ptr().add(2) as *const __m128i) };
        let low = _mm_and_si128(bytes, _mm_set1_epi8(15));
        let high = _mm_and_si128(_mm_srli_epi16::<4>(bytes), _mm_set1_epi8(15));
        let nibbles = _mm_unpacklo_epi8(low, high);
        let codes = _mm_sub_epi8(_mm_xor_si128(nibbles, _mm_set1_epi8(8)), _mm_set1_epi8(8));
        let first = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)), s);
        let second = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(codes))),
            s,
        );
        // SAFETY: sixteen values.
        unsafe {
            _mm256_storeu_ps(values.as_mut_ptr(), first);
            _mm256_storeu_ps(values.as_mut_ptr().add(8), second);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rounded(name: &str, values: &[f32]) -> Vec<f32> {
        let mut out = values.to_vec();
        assert!(Fine::parse(name).unwrap().round(&mut out));
        out
    }

    #[test]
    fn values_land_on_the_formats_magnitudes_with_the_blocks_scale() {
        // amax 6.5: floor(log2) 2, scale 2^0: the grid itself
        assert_eq!(
            rounded("fp4-b8", &[6.5, -3.4, 0.74, -0.2, 1.26, 2.6, -5.1, 0.]),
            vec![6., -3., 0.5, 0., 1.5, 3., -6., 0.]
        );
        assert_eq!(
            rounded("fp5-b8", &[6.5, -3.4, 0.74, -0.2, 1.13, 4.4, -5.6, 0.]),
            vec![7., -3.5, 0.75, -0.25, 1.25, 4., -6., 0.]
        );
        // a thousandth as large: the same pattern with a smaller power of two
        let small = rounded("fp4-b4", &[0.0065, -0.0034, 0.00074, 0.]);
        let scale = 2_f32.powi(-10);
        assert_eq!(small, vec![6. * scale, -3. * scale, scale, 0.]);
        // each block has its own scale: a large value flattens only its own block
        assert_eq!(
            rounded("fp4-b2", &[100., 0.3, 0.3, 0.2]),
            vec![96., 0., 0.25, 0.1875]
        );
        // int4: 7 levels of an FP16 scale
        assert_eq!(
            rounded("int4-b4", &[7., -3.4, 0.6, 0.]),
            vec![7., -3., 1., 0.]
        );
        let zero = rounded("fp4-b4", &[0., -0., 0., 0.]);
        assert!(zero.iter().all(|v| v.to_bits() == 0));
        assert!(!Fine::parse("fp4-b4").unwrap().round(&mut [1., f32::NAN]));
    }

    /// A packed message stands for the rounded values to the bit, whatever the length, the magnitudes and the kernel; what the rounding refuses, packing refuses.
    #[test]
    fn a_packed_message_stands_for_the_rounded_values() {
        let mut state = 7_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
        };
        for name in ["int4-b16", "int4-b8", "int4-b64"] {
            let format = Fine::parse(name).unwrap();
            assert!(format.packs());
            for len in [1, 15, 16, 17, 64, 2048, 4096 + 3] {
                // magnitudes from the smallest the scale cannot hold to large ones, some blocks of zeros, some exact halves of a level
                let values: Vec<f32> = (0..len)
                    .map(|i| match (i / 16) % 6 {
                        0 => 0.,
                        1 => next() * 1e-9,
                        2 => next() * 3e-4,
                        3 => next() * 5e4,
                        4 => [7., -3.5, 2.5, -0.5, 0.5, -7., 0., -0.][i % 8],
                        _ => next(),
                    })
                    .collect();
                let mut packed = vec![0_u8; format.wire_bytes(len)];
                assert!(format.pack_into(&values, &mut packed));
                let mut got = vec![f32::NAN; len];
                format.unpack_into(&packed, &mut got);
                let mut want = values.clone();
                assert!(format.round(&mut want));
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{name} {len}");
                // the vector rounding is the plain one, a value at a time
                let mut by_value = values.clone();
                assert!(format.round_plain(&mut by_value));
                assert_eq!(
                    bits(&by_value),
                    bits(&want),
                    "{name} {len}: the rounding a value at a time"
                );
                // and the plain block code writes the same bytes as the vector one
                let block = usize::from(format.block);
                let mut plain = vec![0_u8; format.wire_bytes(len)];
                assert!(
                    values
                        .chunks(block)
                        .zip(plain.chunks_mut(2 + block / 2))
                        .all(|(v, out)| pack_block(v, out))
                );
                assert_eq!(packed, plain, "{name} {len}");
            }
            for bad in [f32::NAN, f32::INFINITY, 5e5] {
                let mut values = vec![1.; 32];
                values[3] = bad;
                assert!(
                    !format.pack_into(&values, &mut vec![0; format.wire_bytes(32)]),
                    "{bad}"
                );
                assert!(!format.round(&mut values), "{bad}");
                let mut values = vec![1.; 32];
                values[3] = bad;
                assert!(!format.round_plain(&mut values), "{bad}");
            }
        }
        assert!(
            !Fine::parse("fp4-b16").unwrap().packs() && !Fine::parse("int4-b3").unwrap().packs()
        );
    }

    /// `pack_round_into` is `pack_into` then `unpack_into` to the bit, in the bytes and in the values, for every length (blocks of sixteen go the vector way, the rest the plain), magnitude, block and the values the
    /// rounding refuses; and the unpacking in one loop is the unpacking block by block.
    #[test]
    fn packing_and_rounding_in_one_pass_is_packing_then_unpacking() {
        let mut state = 11_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for name in ["int4-b16", "int4-b8", "int4-b64"] {
            let format = Fine::parse(name).unwrap();
            for len in [16, 32, 48, 64, 2048, 4096 + 16, 15, 17, 100] {
                for round in 0..6 {
                    let values: Vec<f32> = (0..len)
                        .map(|i| match ((i / 16) + round) % 7 {
                            0 => 0.,
                            1 => next() * 1e-9,
                            2 => next() * 3e-4,
                            3 => next() * 5e4,
                            4 => [7., -3.5, 2.5, -0.5, 0.5, -7., 0., -0.][i % 8],
                            5 => -0.,
                            _ => next(),
                        })
                        .collect();
                    let mut packed_then = vec![0_u8; format.wire_bytes(len)];
                    let mut rounded_then = values.clone();
                    assert!(format.pack_into(&rounded_then, &mut packed_then));
                    format.unpack_into(&packed_then, &mut rounded_then);
                    let mut packed = vec![0_u8; format.wire_bytes(len)];
                    let mut rounded = values.clone();
                    assert!(format.pack_round_into(&mut rounded, &mut packed));
                    assert_eq!(packed, packed_then, "{name} {len} bytes");
                    assert_eq!(bits(&rounded), bits(&rounded_then), "{name} {len} values");
                    // a message of this format: the loop over all the blocks and the block-by-block unpacking agree
                    let mut whole = vec![f32::NAN; len];
                    format.unpack_into(&packed, &mut whole);
                    let by_block: Vec<f32> = values
                        .chunks(usize::from(format.block))
                        .zip(packed.chunks(2 + usize::from(format.block) / 2))
                        .flat_map(|(v, p)| {
                            let mut one = vec![f32::NAN; v.len()];
                            unpack_block(p, &mut one);
                            one
                        })
                        .collect();
                    assert_eq!(bits(&whole), bits(&by_block), "{name} {len} unpacked");
                }
            }
            for bad in [f32::NAN, f32::INFINITY, 5e5] {
                let mut values = vec![1.; 32];
                values[19] = bad;
                assert!(
                    !format.pack_round_into(&mut values, &mut vec![0; format.wire_bytes(32)]),
                    "{bad}"
                );
            }
        }
        // scales around the FP16 range: the largest that fits, the smallest subnormal, below it
        let format = Fine::parse("int4-b16").unwrap();
        for amax in [
            65_504. * 7.,
            65_519. * 7.,
            65_520. * 7.,
            6e-8 * 7.,
            3e-8 * 7.,
            2.9e-8 * 7.,
            6.2e-5 * 7.,
            5.9e-5 * 7.,
        ] {
            let mut values = vec![0.3 * amax; 16];
            values[5] = amax;
            values[9] = -amax;
            let (mut a, mut b) = (values.clone(), values.clone());
            let (mut pa, mut pb) = (vec![0_u8; 10], vec![0_u8; 10]);
            let (ok_then, ok_now) = (
                format.pack_into(&a, &mut pa),
                format.pack_round_into(&mut b, &mut pb),
            );
            assert_eq!(ok_then, ok_now, "{amax}");
            if ok_then {
                format.unpack_into(&pa, &mut a);
                assert_eq!(pa, pb, "{amax} bytes");
                assert_eq!(bits(&a), bits(&b), "{amax} values");
            }
        }
    }

    /// The measurement switch (`set_one_pass_rounding`) changes the way and not the bits. Other tests of this module hold whichever way is on.
    #[test]
    fn the_rounding_gives_the_same_bits_with_one_pass_off() {
        let format = Fine::parse("int4-b16").unwrap();
        let values: Vec<f32> = (0..4096)
            .map(|i| ((i * 7919 % 1009) as f32 - 504.) * 1.3e-3)
            .collect();
        let run = || {
            let (mut rounded, mut packed, mut received) = (
                values.clone(),
                vec![0_u8; format.wire_bytes(values.len())],
                vec![0_f32; values.len()],
            );
            assert!(format.pack_round_into(&mut rounded, &mut packed));
            format.unpack_into(&packed, &mut received);
            (
                packed,
                rounded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                received.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            )
        };
        set_one_pass_rounding(false);
        let before = run();
        set_one_pass_rounding(true);
        assert_eq!(run(), before);
    }

    #[test]
    fn the_names_and_sizes() {
        assert_eq!(
            Fine::parse("fp4-b32"),
            Some(Fine {
                kind: Kind::Fp4,
                block: 32
            })
        );
        assert!(
            ["fp4", "fp6-b8", "fp4-b0", "int4-b9999", "q8"]
                .iter()
                .all(|n| Fine::parse(n).is_none())
        );
        // 2,048 values: 4.25, 4.5 and 5.25 bits a value
        assert_eq!(Fine::parse("fp4-b32").unwrap().wire_bytes(2048), 1088);
        assert_eq!(Fine::parse("fp4-b8").unwrap().wire_bytes(2048), 1280);
        assert_eq!(Fine::parse("fp5-b32").unwrap().wire_bytes(2048), 1344);
        assert_eq!(Fine::parse("int4-b16").unwrap().wire_bytes(2048), 1280);
    }
}
