//! Benchmark-only AVX2/FMA primitives. No external inputs or runtime integration.
//! All pointer ranges are justified by checked slice lengths or immutable plans.

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
pub fn dense(w: &[f32], x: &[f32]) -> Option<f32> {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: feature detection and equal valid slices; kernel bounds all loads.
        return Some(unsafe { x86::dot::<false>(w.as_ptr().cast(), x) });
    }
    None
}
pub fn bf16(w: &[u16], x: &[f32]) -> Option<f32> {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: same range contract, with two bytes per weight instead of four.
        return Some(unsafe { x86::dot::<true>(w.as_ptr().cast(), x) });
    }
    None
}
pub fn decode(sm: &[u8], codes: &[u8], dict: &[u8; 16], out: &mut [f32]) -> usize {
    assert_eq!(sm.len(), out.len());
    assert!(codes.len() >= sm.len().div_ceil(2));
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: input codes start at a low nibble. Caller handles odd starts.
        // Each iteration reads 16 sign/fraction bytes, 8 code bytes, and writes16 f32.
        return unsafe { x86::decode(sm, codes, dict, out) };
    }
    let _ = (dict, codes);
    0
}
/// Only privately compiled plans call these gather wrappers. Construction
/// validates every dictionary ID; code vectors are immutable thereafter.
/// # Safety
/// Every code must be smaller than products.len().
pub unsafe fn add_bytes(codes: &[u8], products: &[f32], out: &mut [f32]) -> usize {
    assert_eq!(codes.len(), out.len());
    debug_assert!(codes.iter().all(|&c| usize::from(c) < products.len()));
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: exact slice length and plan-validated indices into products.
        return unsafe { x86::add::<true>(codes.as_ptr(), products, out) };
    }
    let _ = products;
    0
}
/// # Safety
/// Every code must be smaller than products.len().
pub unsafe fn add_words(codes: &[u16], products: &[f32], out: &mut [f32]) -> usize {
    assert_eq!(codes.len(), out.len());
    debug_assert!(codes.iter().all(|&c| usize::from(c) < products.len()));
    #[cfg(target_arch = "x86_64")]
    if available() {
        // SAFETY: exact slice length and plan-validated indices into products.
        return unsafe { x86::add::<false>(codes.as_ptr().cast(), products, out) };
    }
    let _ = products;
    0
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot<const BF16: bool>(w: *const u8, x: &[f32]) -> f32 {
        // SAFETY: wrappers establish the weight byte range and ISA. Bulk loads
        // remain inside32-element tiles; tail uses valid scalar elements.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 4];
            let end = x.len() / 32 * 32;
            for base in (0..end).step_by(32) {
                for (k, a) in acc.iter_mut().enumerate() {
                    let j = base + k * 8;
                    let weights = if BF16 {
                        let bits = _mm_loadu_si128(w.add(j * 2).cast());
                        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bits)))
                    } else {
                        _mm256_loadu_ps(w.add(j * 4).cast())
                    };
                    *a = _mm256_fmadd_ps(weights, _mm256_loadu_ps(x.as_ptr().add(j)), *a);
                }
            }
            let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
            let mut result = lanes.into_iter().sum::<f32>();
            for (j, &v) in x.iter().enumerate().skip(end) {
                let weight = if BF16 {
                    f32::from_bits(u32::from(w.add(j * 2).cast::<u16>().read_unaligned()) << 16)
                } else {
                    w.add(j * 4).cast::<f32>().read_unaligned()
                };
                result = weight.mul_add(v, result);
            }
            result
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn decode(sm: &[u8], codes: &[u8], dict: &[u8; 16], out: &mut [f32]) -> usize {
        // SAFETY: wrapper checks ranges; only full16-element blocks are touched.
        unsafe {
            let end = sm.len() / 16 * 16;
            let table = _mm_loadu_si128(dict.as_ptr().cast());
            let mask = _mm_set1_epi8(15);
            for j in (0..end).step_by(16) {
                let packed = _mm_loadl_epi64(codes.as_ptr().add(j / 2).cast());
                let ids =
                    _mm_and_si128(_mm_unpacklo_epi8(packed, _mm_srli_epi16::<4>(packed)), mask);
                let exponents = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(table, ids));
                let s = _mm256_cvtepu8_epi16(_mm_loadu_si128(sm.as_ptr().add(j).cast()));
                let sign = _mm256_slli_epi16::<8>(_mm256_and_si256(s, _mm256_set1_epi16(128)));
                let fraction = _mm256_and_si256(s, _mm256_set1_epi16(127));
                let words = _mm256_or_si256(
                    sign,
                    _mm256_or_si256(fraction, _mm256_slli_epi16::<7>(exponents)),
                );
                let lo =
                    _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(words)));
                let hi = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    _mm256_extracti128_si256::<1>(words),
                ));
                _mm256_storeu_ps(out.as_mut_ptr().add(j), _mm256_castsi256_ps(lo));
                _mm256_storeu_ps(out.as_mut_ptr().add(j + 8), _mm256_castsi256_ps(hi));
            }
            end
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn add<const BYTE: bool>(
        codes: *const u8,
        products: &[f32],
        out: &mut [f32],
    ) -> usize {
        // SAFETY: private plan constructors establish every gather index < len;
        // wrapper checks output/code lengths; loads/stores use full8-element tiles.
        unsafe {
            let end = out.len() / 8 * 8;
            for r in (0..end).step_by(8) {
                let ids = if BYTE {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(codes.add(r).cast()))
                } else {
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(codes.add(r * 2).cast()))
                };
                let values = _mm256_i32gather_ps::<4>(products.as_ptr(), ids);
                let p = out.as_mut_ptr().add(r);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), values));
            }
            end
        }
    }
}
