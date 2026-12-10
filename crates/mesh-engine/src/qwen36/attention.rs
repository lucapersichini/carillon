//! One node's part of a full attention over many positions, several query heads at once (the split attention, PERF-268), and the 8-bit cache with its kernels (PERF-270).
//!
//! **The bits do not depend on the number of threads.** The positions go in blocks of `VALUE_BLOCK`: each block's scores, softmax (against its own largest score) and values are worked out on their own, and the
//! blocks are put together by their largest scores, one after the other, as the nodes of a split attention are. Leaving small weights out needs the largest score of all first, so then the blocks' scores come
//! first and, in a second round over the same blocks, what to leave out and the values. The 8-bit cache's scores are exact integer dot products, so every CPU gives the same ones, and its values are added with
//! fused multiply-adds everywhere.

use super::{
    NOTHING, Stored, add_values_many, each, exp_below, has_fma, score_many, softmax_heads,
};
use crate::intmat::{IntKernel, vnni_mode};
use std::sync::Mutex;

/// The positions whose values are added up on their own before the blocks are put together: what a thread takes, whatever the number of threads.
const VALUE_BLOCK: usize = 1024;
/// The work (positions times heads) from which it is shared among threads: below, handing it out costs more than it saves.
const SHARE_FROM: usize = 512;
/// The positions whose 8-bit values are added before the next output values: they stay in the first cache.
const BYTE_TILE: usize = 128;
/// The positions read or skipped together when small weights are dropped.
const SKIP_GROUP: usize = 4;
/// The thresholds a block's dropping chooses among for each head: `lowest * 4^k` for `k` below `THRESHOLDS - 1`, and last everything.
const THRESHOLDS: usize = 9;

/// Keys or values as 8-bit integers: vectors of `hd` values, each with its largest magnitude over 127 as its scale and the sum of its integers (what the dot product on unsigned bytes takes off).
pub(crate) struct Bytes {
    pub(crate) hd: usize,
    pub(crate) data: Vec<i8>,
    pub(crate) scale: Vec<f32>,
    sum: Vec<i32>,
}

/// `row` as integers of at most 127 in magnitude onto `data`; gives the scale that gives it back. A row of zeros, or with a value that is not finite, is zeros.
fn quantise(row: &[f32], data: &mut Vec<i8>) -> f32 {
    let top = row.iter().fold(0_f32, |m, v| m.max(v.abs()));
    if top == 0. || !top.is_finite() {
        data.resize(data.len() + row.len(), 0);
        return 0.;
    }
    let into = 127. / top;
    data.extend(row.iter().map(|v| (v * into).round_ties_even() as i8));
    top / 127.
}

impl Bytes {
    pub(crate) fn new(hd: usize) -> Bytes {
        Bytes {
            hd,
            data: Vec::new(),
            scale: Vec::new(),
            sum: Vec::new(),
        }
    }

    /// What `data` and `scale` held of a cache written out.
    pub(crate) fn from_parts(hd: usize, data: Vec<i8>, scale: Vec<f32>) -> Bytes {
        let sum = data
            .chunks_exact(hd)
            .map(|v| v.iter().map(|&v| i32::from(v)).sum())
            .collect();
        Bytes {
            hd,
            data,
            scale,
            sum,
        }
    }

    /// Adds the vectors of `row`, a whole number of them.
    pub(crate) fn extend(&mut self, row: &[f32]) {
        debug_assert!(row.len().is_multiple_of(self.hd));
        for vector in row.chunks_exact(self.hd) {
            let scale = quantise(vector, &mut self.data);
            self.scale.push(scale);
            self.sum.push(
                self.data[self.data.len() - self.hd..]
                    .iter()
                    .map(|&v| i32::from(v))
                    .sum(),
            );
        }
    }

    /// The values held.
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// Keeps the first `len` values, a whole number of vectors.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.data.truncate(len);
        self.scale.truncate(len / self.hd);
        self.sum.truncate(len / self.hd);
    }

    /// Adds the `len` values of `other` from `at`, whole vectors as they are.
    pub(crate) fn push_from(&mut self, other: &Bytes, at: usize, len: usize) {
        let hd = self.hd;
        self.data.extend_from_slice(&other.data[at..at + len]);
        self.scale
            .extend_from_slice(&other.scale[at / hd..(at + len) / hd]);
        self.sum
            .extend_from_slice(&other.sum[at / hd..(at + len) / hd]);
    }

    /// The vector `index` as the float32 values it stands for (the tests' view).
    #[cfg(test)]
    pub(crate) fn vector(&self, index: usize) -> Vec<f32> {
        self.data[index * self.hd..(index + 1) * self.hd]
            .iter()
            .map(|&v| f32::from(v) * self.scale[index])
            .collect()
    }
}

/// A group of queries as 8-bit integers, in the forms the kernels read.
struct Queries {
    heads: usize,
    hd: usize,
    /// `heads * hd`: each integer plus 128 (VNNI multiplies unsigned bytes by signed ones).
    offset: Vec<u8>,
    /// `heads * hd`: the integers as 16 bits.
    wide: Vec<i16>,
    /// Per head: its scale times the attention's.
    factor: Vec<f32>,
}

impl Queries {
    fn new(q: &[f32], hd: usize, scale: f32) -> Queries {
        let heads = q.len() / hd;
        let (mut offset, mut wide, mut factor, mut ints) = (
            Vec::with_capacity(q.len()),
            Vec::with_capacity(q.len()),
            Vec::with_capacity(heads),
            Vec::with_capacity(hd),
        );
        for head in q.chunks_exact(hd) {
            ints.clear();
            factor.push(quantise(head, &mut ints) * scale);
            offset.extend(ints.iter().map(|&v| (i16::from(v) + 128) as u8));
            wide.extend(ints.iter().map(|&v| i16::from(v)));
        }
        Queries {
            heads,
            hd,
            offset,
            wide,
            factor,
        }
    }

    /// Fewer than four heads made four, the last one repeated.
    fn padded(&self) -> Queries {
        let (hd, last) = (self.hd, self.heads - 1);
        let (mut offset, mut wide, mut factor) =
            (self.offset.clone(), self.wide.clone(), self.factor.clone());
        for _ in self.heads..4 {
            offset.extend_from_slice(&self.offset[last * hd..(last + 1) * hd]);
            wide.extend_from_slice(&self.wide[last * hd..(last + 1) * hd]);
            factor.push(self.factor[last]);
        }
        Queries {
            heads: 4,
            hd,
            offset,
            wide,
            factor,
        }
    }
}

/// Where a head's vectors are in a cache: every `stride`-th, from `offset`.
pub(super) type At = (usize, usize);

/// The sums of the eight lanes of four vectors of integers, one after the other.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sums4(a: [std::arch::x86_64::__m256i; 4]) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: the callers are compiled with AVX2.
    unsafe {
        let all = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
        _mm_add_epi32(
            _mm256_castsi256_si128(all),
            _mm256_extracti128_si256::<1>(all),
        )
    }
}

/// Four heads' scores of a position from their integer dot products: `(dot - offset) as f32 * the key's scale * the head's factor`, in that order, as the plain loop's.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn put4(
    dots: std::arch::x86_64::__m128i,
    offset: i32,
    scale: f32,
    factor: *const f32,
    into: *mut f32,
) {
    use std::arch::x86_64::*;
    // SAFETY: the callers are compiled with AVX2 and give four readable factors and four writable scores.
    unsafe {
        let x = _mm_cvtepi32_ps(_mm_sub_epi32(dots, _mm_set1_epi32(offset)));
        _mm_storeu_ps(
            into,
            _mm_mul_ps(_mm_mul_ps(x, _mm_set1_ps(scale)), _mm_loadu_ps(factor)),
        );
    }
}

/// The scores of the four heads from `head` for every position, by VNNI, two positions at a time: each query's bytes (the integer plus 128) times a key's signed bytes, less 128 times the key's sum.
#[cfg(target_arch = "x86_64")]
macro_rules! vnni_scores {
    ($name:ident, $features:literal, $dot:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(
            q: &Queries,
            keys: &Bytes,
            (stride, offset): At,
            from: usize,
            head: usize,
            scores: &mut [f32],
        ) {
            use std::arch::x86_64::*;
            let (hd, heads) = (q.hd, q.heads);
            let positions = scores.len() / heads;
            if positions == 0 {
                return;
            }
            let vector = |t: usize| (from + t) * stride + offset;
            assert!(
                (vector(positions - 1) + 1) * hd <= keys.data.len()
                    && head + 4 <= heads
                    && hd.is_multiple_of(32)
            );
            let queries = q.offset[head * hd..(head + 4) * hd].as_ptr();
            let factor = q.factor[head..head + 4].as_ptr();
            let mut t = 0;
            while t < positions {
                let other = (t + 1).min(positions - 1);
                let (a, b) = (vector(t), vector(other));
                // SAFETY: by the assertion both keys are `hd` bytes inside the cache, the queries `4 * hd` bytes, and the scores of positions `t` and `other` have four places from `head`.
                unsafe {
                    let keys_at = [
                        keys.data.as_ptr().add(a * hd),
                        keys.data.as_ptr().add(b * hd),
                    ];
                    let mut acc = [[_mm256_setzero_si256(); 4]; 2];
                    for d in (0..hd).step_by(32) {
                        let key = [
                            _mm256_loadu_si256(keys_at[0].add(d).cast()),
                            _mm256_loadu_si256(keys_at[1].add(d).cast()),
                        ];
                        for r in 0..4 {
                            let x = _mm256_loadu_si256(queries.add(r * hd + d).cast());
                            acc[0][r] = $dot(acc[0][r], x, key[0]);
                            acc[1][r] = $dot(acc[1][r], x, key[1]);
                        }
                    }
                    put4(
                        sums4(acc[0]),
                        128 * keys.sum[a],
                        keys.scale[a],
                        factor,
                        scores.as_mut_ptr().add(t * heads + head),
                    );
                    if other != t {
                        put4(
                            sums4(acc[1]),
                            128 * keys.sum[b],
                            keys.scale[b],
                            factor,
                            scores.as_mut_ptr().add(other * heads + head),
                        );
                    }
                }
                t += 2;
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
vnni_scores!(scores_avxvnni, "avx2,avxvnni", _mm256_dpbusd_avx_epi32);
#[cfg(target_arch = "x86_64")]
vnni_scores!(
    scores_avx512vnni,
    "avx2,avx512f,avx512vl,avx512vnni",
    _mm256_dpbusd_epi32
);

/// The scores of the four heads from `head` by AVX2's multiply of 16-bit words in pairs: exact, nothing saturates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scores_avx2_bytes(
    q: &Queries,
    keys: &Bytes,
    (stride, offset): At,
    from: usize,
    head: usize,
    scores: &mut [f32],
) {
    use std::arch::x86_64::*;
    let (hd, heads) = (q.hd, q.heads);
    let positions = scores.len() / heads;
    if positions == 0 {
        return;
    }
    let vector = |t: usize| (from + t) * stride + offset;
    assert!(
        (vector(positions - 1) + 1) * hd <= keys.data.len()
            && head + 4 <= heads
            && hd.is_multiple_of(16)
    );
    let queries = q.wide[head * hd..(head + 4) * hd].as_ptr();
    let factor = q.factor[head..head + 4].as_ptr();
    for t in 0..positions {
        let v = vector(t);
        // SAFETY: by the assertion the key is `hd` bytes inside the cache, the queries `4 * hd` words, and the scores of position `t` have four places from `head`.
        unsafe {
            let key = keys.data.as_ptr().add(v * hd);
            let mut acc = [_mm256_setzero_si256(); 4];
            for d in (0..hd).step_by(16) {
                let k = _mm256_cvtepi8_epi16(_mm_loadu_si128(key.add(d).cast()));
                for (r, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_epi32(
                        *a,
                        _mm256_madd_epi16(_mm256_loadu_si256(queries.add(r * hd + d).cast()), k),
                    );
                }
            }
            put4(
                sums4(acc),
                0,
                keys.scale[v],
                factor,
                scores.as_mut_ptr().add(t * heads + head),
            );
        }
    }
}

/// The scores of every query for the positions `from..from + scores.len() / q.heads`: `scores[position * heads + head] = (query . key) * the key's scale * the head's factor`, the same bits on every CPU.
fn score_bytes(q: &Queries, keys: &Bytes, at: At, from: usize, scores: &mut [f32]) {
    score_bytes_with(IntKernel::best(), q, keys, at, from, scores);
}

/// Whether the 256-bit AVX-512 VNNI scores and values' sums give the plain loop's bits on a small cache made here, as `vnni_mode` checks for the weights' kernel: a CPU or a virtual machine that advertises the
/// instructions and runs them otherwise gets AVX2. Said once either way.
#[cfg(target_arch = "x86_64")]
fn avx512_agrees() -> bool {
    static AGREE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AGREE.get_or_init(|| {
        let (hd, heads, positions) = (64, 4, 7);
        let values: Vec<f32> = (0..positions * hd)
            .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9) >> 12) as f32 / (1 << 20) as f32 - 0.5)
            .collect();
        let mut keys = Bytes::new(hd);
        keys.extend(&values);
        let q = Queries::new(&values[..heads * hd], hd, 0.5);
        let (mut got, mut want) = (
            vec![0_f32; positions * heads],
            vec![0_f32; positions * heads],
        );
        score_bytes_with(IntKernel::Plain, &q, &keys, (1, 0), 0, &mut want);
        // SAFETY: asked only where `vnni_mode` says the CPU has the instructions.
        unsafe { scores_avx512vnni(&q, &keys, (1, 0), 0, 0, &mut got) };
        let mut agree = got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let weights = &values[..positions * heads];
        let (mut got, mut want) = (vec![0.25_f32; heads * hd], vec![0.25_f32; heads * hd]);
        add_bytes_with(
            IntKernel::Plain,
            weights,
            0,
            heads,
            &keys,
            (1, 0),
            0,
            positions,
            &mut want,
        );
        // SAFETY: as above, and the CPUs that have it have FMA.
        unsafe {
            values_avx512vnni::<4>(weights, 0, heads, 0, &keys, (1, 0), 0, positions, &mut got)
        };
        agree &= got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        eprintln!(
            "the 8-bit cache runs on AVX-512 VNNI: {}",
            if agree {
                "it gives the plain loop's bits"
            } else {
                "it does NOT give the plain loop's bits, AVX2 instead"
            }
        );
        agree
    })
}

/// Runs now the check of the 8-bit cache's kernel that otherwise runs, and says its line on the standard error, at the kernel's first use: a ring's node calls it before the ring forms, so that no thread of a pass
/// waits for a log (PERF-350). Does nothing on a CPU whose cache needs no check.
pub fn check_the_cache_kernel() {
    #[cfg(target_arch = "x86_64")]
    if IntKernel::best() == IntKernel::Vnni && vnni_mode() != 1 {
        avx512_agrees();
    }
}

/// `score_bytes` by the kernel asked, which this CPU has.
fn score_bytes_with(
    kernel: IntKernel,
    q: &Queries,
    keys: &Bytes,
    at: At,
    from: usize,
    scores: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if q.heads < 4 && kernel != IntKernel::Plain && q.hd.is_multiple_of(16) {
        // the queries made four by repeating the last, the scores of the repeats thrown away
        let wide = Queries::padded(q);
        let mut four = vec![0_f32; scores.len() / q.heads * 4];
        score_bytes_with(kernel, &wide, keys, at, from, &mut four);
        for (into, from) in scores.chunks_exact_mut(q.heads).zip(four.chunks_exact(4)) {
            into.copy_from_slice(&from[..q.heads]);
        }
        return;
    }
    let (hd, heads) = (q.hd, q.heads);
    // the heads the vector kernels take, four at a time; the rest are the plain loop's, whose scores are the same
    let mut vectored = 0;
    #[cfg(target_arch = "x86_64")]
    {
        let kernel = if kernel == IntKernel::Vnni && !hd.is_multiple_of(32) {
            IntKernel::Avx2
        } else {
            kernel
        };
        while kernel != IntKernel::Plain && hd.is_multiple_of(16) && heads - vectored >= 4 {
            // SAFETY: `kernel` is only what the CPU has (VNNI: what `vnni_mode` says); each function checks its slices.
            unsafe {
                match (kernel, vnni_mode()) {
                    (IntKernel::Vnni, 1) => scores_avxvnni(q, keys, at, from, vectored, scores),
                    (IntKernel::Vnni, _) if avx512_agrees() => {
                        scores_avx512vnni(q, keys, at, from, vectored, scores)
                    }
                    _ => scores_avx2_bytes(q, keys, at, from, vectored, scores),
                }
            }
            vectored += 4;
        }
    }
    if vectored == heads {
        return;
    }
    for (t, scores) in scores.chunks_exact_mut(heads).enumerate() {
        let v = (from + t) * at.0 + at.1;
        let key = &keys.data[v * hd..(v + 1) * hd];
        for (head, score) in scores.iter_mut().enumerate().skip(vectored) {
            let dot: i32 = q.wide[head * hd..(head + 1) * hd]
                .iter()
                .zip(key)
                .map(|(&q, &k)| i32::from(q) * i32::from(k))
                .sum();
            *score = dot as f32 * keys.scale[v] * q.factor[head];
        }
    }
}

// The 8-bit values are summed in integers (PERF-272): the weights of a head over `BYTE_TILE` positions become 16-bit integers, the largest one `WEIGHT_TOP`, so a weight is off by at most 1/65,534 of the
// tile's largest; the products and sums are exact (at most 128 x 127 x 32,767, far under 32 bits), and each output value takes the tile's sum times the head's step. Every kernel, the plain loop too, does these
// same operations: the same bits on every CPU. A multiply-add of 16-bit pairs takes twice the products of a float32 one.

/// The integer a tile's largest weight becomes.
const WEIGHT_TOP: f32 = 32767.;

/// The tiles' weights of the heads `from_head..from_head + H` as 16 bits: `pairs[(pair * H + r) * 2 + side]` is the weight of position `first + 2 * pair + side` (0 beyond the tile), and `back[r]` gives it back.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn weights_to_words<const H: usize>(
    weights: &[f32],
    base: usize,
    heads: usize,
    from_head: usize,
    first: usize,
    n: usize,
    pairs: &mut [i16],
    back: &mut [f32; H],
) {
    let at = |t: usize, r: usize| weights[(first + t - base) * heads + from_head + r];
    let mut into = [0_f32; H];
    for r in 0..H {
        let largest = (0..n).fold(0_f32, |m, t| m.max(at(t, r).abs())).max(1e-30);
        (into[r], back[r]) = (WEIGHT_TOP / largest, largest / WEIGHT_TOP);
    }
    for (pair, words) in pairs.chunks_mut(2 * H).take(n.div_ceil(2)).enumerate() {
        for (r, words) in words.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for (side, word) in words.iter_mut().enumerate() {
                let t = 2 * pair + side;
                *word = if t < n {
                    (at(t, r) * into[r]).round_ties_even() as i16
                } else {
                    0
                };
            }
        }
    }
}

/// `weights_to_words` of four heads by vectors: the same integers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn weights_to_words4(
    weights: &[f32],
    base: usize,
    heads: usize,
    from_head: usize,
    first: usize,
    n: usize,
    pairs: &mut [i16],
    back: &mut [f32; 4],
) {
    use std::arch::x86_64::*;
    assert!(
        n > 0
            && (first + n - base) * heads <= weights.len()
            && from_head + 4 <= heads
            && n.next_multiple_of(2) * 4 <= pairs.len()
    );
    // SAFETY: by the assertion the four weights of every position of the tile are inside `weights`, and the eight words of every pair inside `pairs`.
    unsafe {
        let at = |t: usize| weights.as_ptr().add((first + t - base) * heads + from_head);
        let sign = _mm_set1_ps(-0.);
        let mut largest = _mm_setzero_ps();
        for t in 0..n {
            largest = _mm_max_ps(largest, _mm_andnot_ps(sign, _mm_loadu_ps(at(t))));
        }
        largest = _mm_max_ps(largest, _mm_set1_ps(1e-30));
        let into = _mm_div_ps(_mm_set1_ps(WEIGHT_TOP), largest);
        _mm_storeu_ps(
            back.as_mut_ptr(),
            _mm_div_ps(largest, _mm_set1_ps(WEIGHT_TOP)),
        );
        for pair in 0..n.div_ceil(2) {
            let a = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(at(2 * pair)), into));
            let b = if 2 * pair + 1 < n {
                _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(at(2 * pair + 1)), into))
            } else {
                _mm_setzero_si128()
            };
            // the four words of the first position, then the second's; interleaved into a pair a head
            let both = _mm_packs_epi32(a, b);
            _mm_storeu_si128(
                pairs.as_mut_ptr().add(pair * 8).cast(),
                _mm_unpacklo_epi16(both, _mm_srli_si128::<8>(both)),
            );
        }
    }
}

/// `out[head * hd + d] += sum over t of weight_t[head] * value_t[d]` for the heads `from_head..from_head + H` over the positions `from..to`, the weights in 16 bits a tile at a time, sixteen output values of the
/// `H` heads in registers: two positions' bytes side by side, widened, times a head's two weights.
#[cfg(target_arch = "x86_64")]
macro_rules! words_values {
    ($name:ident, $features:literal, $mac:ident) => {
        #[target_feature(enable = $features)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name<const H: usize>(
            weights: &[f32],
            base: usize,
            heads: usize,
            from_head: usize,
            values: &Bytes,
            (stride, offset): At,
            from: usize,
            to: usize,
            out: &mut [f32],
        ) {
            use std::arch::x86_64::*;
            let hd = values.hd;
            assert!(
                from >= base
                    && (to - base) * heads <= weights.len()
                    && from_head + H <= heads
                    && out.len() == heads * hd
                    && hd.is_multiple_of(16)
            );
            assert!(to == from || ((to - 1) * stride + offset + 1) * hd <= values.data.len());
            let mut pairs = [0_i16; BYTE_TILE * 4];
            let mut back = [0_f32; H];
            for first in (from..to).step_by(BYTE_TILE) {
                let n = BYTE_TILE.min(to - first);
                if H == 4 {
                    let mut four = [0_f32; 4];
                    // SAFETY: the CPU has AVX2; the function checks its slices.
                    unsafe {
                        weights_to_words4(
                            weights, base, heads, from_head, first, n, &mut pairs, &mut four,
                        )
                    };
                    back.copy_from_slice(&four[..H]);
                } else {
                    weights_to_words::<H>(
                        weights, base, heads, from_head, first, n, &mut pairs, &mut back,
                    );
                }
                for d in (0..hd).step_by(16) {
                    // SAFETY (the whole block): by the assertions each position's sixteen bytes are inside the values and the output's sixteen values inside `out`; `pairs` holds `H` words of 32 bits for every pair of the tile.
                    unsafe {
                        let mut acc = [[_mm256_setzero_si256(); 2]; H];
                        for pair in 0..n.div_ceil(2) {
                            let t = first + 2 * pair;
                            let one = _mm_loadu_si128(
                                values
                                    .data
                                    .as_ptr()
                                    .add((t * stride + offset) * hd + d)
                                    .cast(),
                            );
                            let other = if 2 * pair + 1 < n {
                                _mm_loadu_si128(
                                    values
                                        .data
                                        .as_ptr()
                                        .add(((t + 1) * stride + offset) * hd + d)
                                        .cast(),
                                )
                            } else {
                                _mm_setzero_si128()
                            };
                            let low = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(one, other));
                            let high = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(one, other));
                            for (r, acc) in acc.iter_mut().enumerate() {
                                let w = _mm256_set1_epi32(
                                    pairs
                                        .as_ptr()
                                        .add((pair * H + r) * 2)
                                        .cast::<i32>()
                                        .read_unaligned(),
                                );
                                acc[0] = $mac(acc[0], low, w);
                                acc[1] = $mac(acc[1], high, w);
                            }
                        }
                        for (r, acc) in acc.iter().enumerate() {
                            let at = out.as_mut_ptr().add((from_head + r) * hd + d);
                            let step = _mm256_set1_ps(back[r]);
                            _mm256_storeu_ps(
                                at,
                                _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(acc[0]),
                                    step,
                                    _mm256_loadu_ps(at),
                                ),
                            );
                            _mm256_storeu_ps(
                                at.add(8),
                                _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(acc[1]),
                                    step,
                                    _mm256_loadu_ps(at.add(8)),
                                ),
                            );
                        }
                    }
                }
            }
        }
    };
}
/// `_mm256_dpwssd_epi32` by the two AVX2 instructions it stands for: the same sums (nothing saturates here).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn madd_into(
    a: std::arch::x86_64::__m256i,
    x: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_add_epi32(a, _mm256_madd_epi16(x, w))
}
#[cfg(target_arch = "x86_64")]
words_values!(values_avxvnni, "avx2,fma,avxvnni", _mm256_dpwssd_avx_epi32);
#[cfg(target_arch = "x86_64")]
words_values!(
    values_avx512vnni,
    "avx2,fma,avx512f,avx512vl,avx512vnni",
    _mm256_dpwssd_epi32
);
#[cfg(target_arch = "x86_64")]
words_values!(values_avx2, "avx2,fma", madd_into);

/// The values of the positions `from..to` added into `out` (`heads * hd`), the weights already times their value's scale; `weights` starts at position `base`.
#[allow(clippy::too_many_arguments)]
fn add_bytes(
    weights: &[f32],
    base: usize,
    heads: usize,
    values: &Bytes,
    at: At,
    from: usize,
    to: usize,
    out: &mut [f32],
) {
    add_bytes_with(
        IntKernel::best(),
        weights,
        base,
        heads,
        values,
        at,
        from,
        to,
        out,
    );
}

/// `add_bytes` by the kernel asked, which this CPU has: the same bits.
#[allow(clippy::too_many_arguments)]
fn add_bytes_with(
    kernel: IntKernel,
    weights: &[f32],
    base: usize,
    heads: usize,
    values: &Bytes,
    at: At,
    from: usize,
    to: usize,
    out: &mut [f32],
) {
    let hd = values.hd;
    #[cfg(target_arch = "x86_64")]
    if kernel != IntKernel::Plain && has_fma() && hd.is_multiple_of(16) {
        // the same checked kernel as the scores' on a CPU whose VNNI is AVX-512's
        let vnni = if kernel == IntKernel::Vnni {
            vnni_mode()
        } else {
            0
        };
        let wide = vnni != 0 && vnni != 1 && avx512_agrees();
        macro_rules! sum {
            ($h:literal, $head:expr) => {
                // SAFETY: `kernel` is only what the CPU has (VNNI: what `vnni_mode` says), and it has FMA; each function checks its slices.
                unsafe {
                    if vnni == 1 {
                        values_avxvnni::<$h>(weights, base, heads, $head, values, at, from, to, out)
                    } else if wide {
                        values_avx512vnni::<$h>(weights, base, heads, $head, values, at, from, to, out)
                    } else {
                        values_avx2::<$h>(weights, base, heads, $head, values, at, from, to, out)
                    }
                }
            };
        }
        let mut head = 0;
        while heads - head >= 4 {
            sum!(4, head);
            head += 4;
        }
        while head < heads {
            sum!(1, head);
            head += 1;
        }
        return;
    }
    let mut pairs = [0_i16; BYTE_TILE * 2];
    let mut sums = vec![0_i32; hd];
    for first in (from..to).step_by(BYTE_TILE) {
        let n = BYTE_TILE.min(to - first);
        for (head, out) in out.chunks_exact_mut(hd).enumerate() {
            let mut back = [0_f32; 1];
            weights_to_words::<1>(weights, base, heads, head, first, n, &mut pairs, &mut back);
            sums.fill(0);
            // with one head, `pairs` holds the tile's weights in the order of the positions
            for (t, &w) in pairs[..n].iter().enumerate() {
                let v = (first + t) * at.0 + at.1;
                sums.iter_mut()
                    .zip(&values.data[v * hd..(v + 1) * hd])
                    .for_each(|(s, &v)| *s += i32::from(w) * i32::from(v));
            }
            out.iter_mut()
                .zip(&sums)
                .for_each(|(o, &s)| *o = (s as f32).mul_add(back[0], *o));
        }
    }
}

/// The positions a node's attention reads, of one kind of cache.
pub(super) trait Positions: Sync {
    fn count(&self) -> usize;
    /// The scores of the positions `from..from + scores.len() / heads`.
    fn scores(&self, from: usize, scores: &mut [f32]);
    /// What the values' sum takes of each weight (`weights` of the positions from `from`, `heads` a position): the 8-bit cache's values have a scale each, folded into their weights.
    fn fold(&self, _weights: &mut [f32], _heads: usize, _from: usize) {}
    /// The values of the positions `from..to` weighed and added into `out`; `weights` starts at position `base`.
    fn add(&self, weights: &[f32], base: usize, from: usize, to: usize, out: &mut [f32]);
}

/// A float32 or BF16 cache holding only the positions read.
pub(super) struct WordPositions<'a, T: Stored> {
    pub(super) queries: &'a [f32],
    pub(super) keys: &'a [T],
    pub(super) values: &'a [T],
    pub(super) hd: usize,
    pub(super) scale: f32,
}

impl<T: Stored> Positions for WordPositions<'_, T> {
    fn count(&self) -> usize {
        self.keys.len() / self.hd
    }

    fn scores(&self, from: usize, scores: &mut [f32]) {
        let n = scores.len() / (self.queries.len() / self.hd);
        score_many(
            self.queries,
            &self.keys[from * self.hd..(from + n) * self.hd],
            self.hd,
            self.scale,
            scores,
        );
    }

    fn add(&self, weights: &[f32], base: usize, from: usize, to: usize, out: &mut [f32]) {
        let heads = self.queries.len() / self.hd;
        add_values_many(
            &weights[(from - base) * heads..(to - base) * heads],
            &self.values[from * self.hd..to * self.hd],
            self.hd,
            heads,
            0,
            out,
        );
    }
}

/// An 8-bit cache, whose vectors of a head are at `at`.
pub(super) struct BytePositions<'a> {
    queries: Queries,
    keys: &'a Bytes,
    values: &'a Bytes,
    at: At,
    count: usize,
}

impl<'a> BytePositions<'a> {
    pub(super) fn new(
        queries: &[f32],
        keys: &'a Bytes,
        values: &'a Bytes,
        scale: f32,
        at: At,
    ) -> Self {
        let count = keys.scale.len() / at.0;
        BytePositions {
            queries: Queries::new(queries, keys.hd, scale),
            keys,
            values,
            at,
            count,
        }
    }
}

impl Positions for BytePositions<'_> {
    fn count(&self) -> usize {
        self.count
    }

    fn scores(&self, from: usize, scores: &mut [f32]) {
        score_bytes(&self.queries, self.keys, self.at, from, scores);
    }

    fn fold(&self, weights: &mut [f32], heads: usize, from: usize) {
        for (t, row) in weights.chunks_exact_mut(heads).enumerate() {
            let scale = self.values.scale[(from + t) * self.at.0 + self.at.1];
            row.iter_mut().for_each(|w| *w *= scale);
        }
    }

    fn add(&self, weights: &[f32], base: usize, from: usize, to: usize, out: &mut [f32]) {
        add_bytes(
            weights,
            base,
            self.queries.heads,
            self.values,
            self.at,
            from,
            to,
            out,
        );
    }
}

/// What dropping small weights left, counted over the calls: the weights kept of all of them, and the groups of `SKIP_GROUP` positions whose values were read (a group is read when any head keeps one of its weights).
#[derive(Clone, Copy, Debug, Default)]
pub struct Tally {
    pub weights: u64,
    pub kept: u64,
    pub groups: u64,
    pub read: u64,
}

impl Tally {
    pub fn add(&mut self, other: &Tally) {
        self.weights += other.weights;
        self.kept += other.kept;
        self.groups += other.groups;
        self.read += other.read;
    }
}

/// The most heads `drop_block` goes through together.
const LANES: usize = 8;

/// Per head of the lanes: the sum, for each threshold, of the weights below it in `block` (`heads` a position, the heads `first..first + n` of them).
#[inline(always)]
fn below_body(
    block: &[f32],
    heads: usize,
    first: usize,
    n: usize,
    thresholds: &[[f32; LANES]; THRESHOLDS],
) -> [[f32; LANES]; THRESHOLDS] {
    let mut sums = [[0_f32; LANES]; THRESHOLDS];
    for row in block.chunks_exact(heads) {
        let mut w = [0_f32; LANES];
        w[..n].copy_from_slice(&row[first..first + n]);
        for (sum, threshold) in sums.iter_mut().zip(thresholds) {
            for lane in 0..LANES {
                sum[lane] += if w[lane] < threshold[lane] {
                    w[lane]
                } else {
                    0.
                };
            }
        }
    }
    sums
}

/// Zeroes in `block` the weights below each head's threshold; per head of the lanes, the sum of what is left and how many are.
#[inline(always)]
fn drop_body(
    block: &mut [f32],
    heads: usize,
    first: usize,
    n: usize,
    chosen: &[f32; LANES],
) -> ([f32; LANES], [u32; LANES]) {
    let (mut left, mut kept) = ([0_f32; LANES], [0_u32; LANES]);
    for row in block.chunks_exact_mut(heads) {
        let mut w = [0_f32; LANES];
        w[..n].copy_from_slice(&row[first..first + n]);
        for lane in 0..LANES {
            let below = w[lane] < chosen[lane];
            w[lane] = if below { 0. } else { w[lane] };
            left[lane] += w[lane];
            kept[lane] += u32::from(!below);
        }
        row[first..first + n].copy_from_slice(&w[..n]);
    }
    (left, kept)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn below_avx2(
    block: &[f32],
    heads: usize,
    first: usize,
    n: usize,
    thresholds: &[[f32; LANES]; THRESHOLDS],
) -> [[f32; LANES]; THRESHOLDS] {
    below_body(block, heads, first, n, thresholds)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn drop_avx2(
    block: &mut [f32],
    heads: usize,
    first: usize,
    n: usize,
    chosen: &[f32; LANES],
) -> ([f32; LANES], [u32; LANES]) {
    drop_body(block, heads, first, n, chosen)
}

/// Drops from a block of weights (`heads` a position, against the head's largest score of all) each head's smallest ones whose sum is at most `lowest` of that head times the block's positions: every weight below a
/// threshold chosen among `lowest * 4^k` and everything. Puts in `left` each head's sum of what stays and counts in `tally` what was kept. Whether anything of the block is left.
fn drop_block(
    block: &mut [f32],
    heads: usize,
    lowest: &[f32],
    left: &mut [f32],
    tally: &mut Tally,
) -> bool {
    let positions = block.len() / heads;
    let mut any = false;
    for first in (0..heads).step_by(LANES) {
        let n = LANES.min(heads - first);
        let low: [f32; LANES] =
            std::array::from_fn(|lane| if lane < n { lowest[first + lane] } else { 0. });
        // each weight under `lowest` and they are all within the budget, `positions` of them at most
        let budget = low.map(|l| l * positions as f32);
        let thresholds: [[f32; LANES]; THRESHOLDS] = std::array::from_fn(|k| {
            low.map(|l| {
                if k + 1 == THRESHOLDS {
                    f32::INFINITY
                } else {
                    l * (1_u32 << (2 * k)) as f32
                }
            })
        });
        #[cfg(target_arch = "x86_64")]
        let vectors = crate::rowkernels::has_avx2();
        #[cfg(not(target_arch = "x86_64"))]
        let vectors = false;
        let sums = if vectors {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the CPU has AVX2; every access is a checked slice.
            unsafe {
                below_avx2(block, heads, first, n, &thresholds)
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!()
        } else {
            below_body(block, heads, first, n, &thresholds)
        };
        // below a threshold of 0 nothing is dropped
        let chosen: [f32; LANES] = std::array::from_fn(|lane| {
            (0..THRESHOLDS)
                .rev()
                .find(|&k| sums[k][lane] <= budget[lane])
                .map_or(0., |k| thresholds[k][lane])
        });
        let (stays, kept) = if vectors {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above.
            unsafe {
                drop_avx2(block, heads, first, n, &chosen)
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!()
        } else {
            drop_body(block, heads, first, n, &chosen)
        };
        for lane in 0..n {
            left[first + lane] = stays[lane];
            tally.kept += u64::from(kept[lane]);
            tally.weights += positions as u64;
            any |= kept[lane] > 0;
        }
    }
    any
}

/// `attend` leaving small weights out: first every block's scores and softmax, which give each head's largest score and sum of all; then, block by block, the weights against that largest score, what to drop of them
/// (each head at most `skip` of its sum, shared among the blocks by their positions), and the values of the groups of positions some head keeps. A block no head keeps anything of is not read at all.
#[allow(clippy::too_many_arguments)]
fn attend_leaving_out<P: Positions>(
    p: &P,
    hd: usize,
    heads: usize,
    skip: f32,
    scratch: &mut Scratch,
    out: &mut [f32],
    slot: &mut [f32],
    parts: usize,
    tally: &mut Tally,
) {
    let positions = p.count();
    let blocks = positions.div_ceil(VALUE_BLOCK);
    scratch.weights.resize(positions * heads, 0.);
    scratch.slots.clear();
    scratch.slots.resize(blocks * heads * 2, 0.);
    {
        let cut: Vec<Mutex<(&mut [f32], &mut [f32])>> = scratch
            .weights
            .chunks_mut(VALUE_BLOCK * heads)
            .zip(scratch.slots.chunks_mut(heads * 2))
            .map(Mutex::new)
            .collect();
        each(cut.len(), parts, &|index| {
            let (weights, slots) = &mut *cut[index].lock().expect("a block of the scores");
            p.scores(index * VALUE_BLOCK, weights);
            softmax_heads(weights, heads, slots);
        });
    }
    let of = |slots: &[f32], block: usize, head: usize| {
        (
            slots[(block * heads + head) * 2],
            slots[(block * heads + head) * 2 + 1],
        )
    };
    // per head: the largest score of all, and the sum of the weights against it
    let mut lowest = vec![0_f32; heads];
    for head in 0..heads {
        let top = (0..blocks).fold(f32::NEG_INFINITY, |m, block| {
            m.max(of(&scratch.slots, block, head).0)
        });
        let sum = (0..blocks)
            .map(|block| of(&scratch.slots, block, head))
            .fold(0_f32, |sum, (largest, total)| {
                sum + total * exp_below(largest - top)
            });
        slot[head * 2] = top;
        lowest[head] = skip * sum / positions as f32;
    }
    scratch.partials.clear();
    scratch.partials.resize(blocks * heads * hd, 0.);
    scratch.left.clear();
    scratch.left.resize(blocks * heads, 0.);
    let mut counted = vec![Tally::default(); blocks];
    {
        let (slots, tops): (&[f32], Vec<f32>) = (
            &scratch.slots,
            (0..heads).map(|head| slot[head * 2]).collect(),
        );
        #[allow(clippy::type_complexity)]
        let cut: Vec<Mutex<(&mut [f32], &mut [f32], &mut [f32], &mut Tally)>> = scratch
            .weights
            .chunks_mut(VALUE_BLOCK * heads)
            .zip(scratch.partials.chunks_mut(heads * hd))
            .zip(scratch.left.chunks_mut(heads).zip(counted.iter_mut()))
            .map(|((weights, partial), (left, tally))| Mutex::new((weights, partial, left, tally)))
            .collect();
        each(cut.len(), parts, &|index| {
            let (weights, partial, left, tally) =
                &mut *cut[index].lock().expect("a block of the output");
            let (first, end) = (
                index * VALUE_BLOCK,
                positions.min((index + 1) * VALUE_BLOCK),
            );
            let factors: Vec<f32> = (0..heads)
                .map(|head| exp_below(of(slots, index, head).0 - tops[head]))
                .collect();
            for row in weights.chunks_exact_mut(heads) {
                row.iter_mut().zip(&factors).for_each(|(w, &f)| *w *= f);
            }
            let groups = (end - first).div_ceil(SKIP_GROUP);
            tally.groups += groups as u64;
            if !drop_block(weights, heads, &lowest, left, tally) {
                return;
            }
            // which groups are read is decided on the weights themselves, before a value's scale is folded in
            let read: Vec<bool> = weights
                .chunks(SKIP_GROUP * heads)
                .map(|group| group.iter().any(|&w| w != 0.))
                .collect();
            tally.read += read.iter().filter(|&&r| r).count() as u64;
            p.fold(weights, heads, first);
            // the runs of groups read, one after the other
            let mut from = None;
            for (group, &wanted) in read.iter().enumerate() {
                let at = first + group * SKIP_GROUP;
                match (wanted, from) {
                    (true, None) => from = Some(at),
                    (false, Some(start)) => {
                        p.add(weights, first, start, at, partial);
                        from = None;
                    }
                    _ => {}
                }
            }
            if let Some(start) = from {
                p.add(weights, first, start, end, partial);
            }
        });
    }
    for head in 0..heads {
        slot[head * 2 + 1] =
            (0..blocks).fold(0_f32, |sum, block| sum + scratch.left[block * heads + head]);
    }
    for partial in scratch.partials.chunks_exact(heads * hd) {
        out.iter_mut().zip(partial).for_each(|(o, &v)| *o += v);
    }
    counted.iter().for_each(|c| tally.add(c));
}

thread_local! {
    /// A block's scores and weights, one buffer a thread.
    static BLOCK: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The first `1` positions of `0`'s: what a row of a pass sees of a cache that already holds the later rows'.
pub(super) struct Upto<P>(pub(super) P, pub(super) usize);

impl<P: Positions> Positions for Upto<P> {
    fn count(&self) -> usize {
        self.1.min(self.0.count())
    }

    fn scores(&self, from: usize, scores: &mut [f32]) {
        self.0.scores(from, scores);
    }

    fn fold(&self, weights: &mut [f32], heads: usize, from: usize) {
        self.0.fold(weights, heads, from);
    }

    fn add(&self, weights: &[f32], base: usize, from: usize, to: usize, out: &mut [f32]) {
        self.0.add(weights, base, from, to, out);
    }
}

/// The rows of a pass that go through a block of positions one after the other (PERF-272), so that the block's keys and values come from memory once for all of them.
pub(super) const ROW_GROUP: usize = 16;
/// The rows of a block a thread takes at a time.
const ROW_TASK: usize = 4;

/// `attend` with nothing left out, for each row of `rows` over its own positions: one pass over the blocks, every row's part of a block worked out on its own (its softmax against its own largest score there),
/// then each row's blocks put together in order. A row's bits do not depend on the rows beside it. `out` is `rows * heads * hd`, zeroed, `slot` `rows * heads * 2`.
fn attend_blocks<P: Positions>(
    rows: &[P],
    hd: usize,
    heads: usize,
    scratch: &mut Scratch,
    out: &mut [f32],
    slot: &mut [f32],
    parts: usize,
) {
    let g = rows.len();
    let blocks = rows
        .iter()
        .map(|p| p.count().div_ceil(VALUE_BLOCK))
        .max()
        .unwrap_or(0);
    scratch.partials.clear();
    scratch.partials.resize(blocks * g * heads * hd, 0.);
    scratch.slots.clear();
    scratch.slots.resize(blocks * g * heads * 2, 0.);
    if blocks > 0 {
        // block after block, in a block `ROW_TASK` rows at a time
        let cut: Vec<Mutex<(&mut [f32], &mut [f32])>> = scratch
            .partials
            .chunks_mut(g * heads * hd)
            .zip(scratch.slots.chunks_mut(g * heads * 2))
            .flat_map(|(partials, slots)| {
                partials
                    .chunks_mut(ROW_TASK * heads * hd)
                    .zip(slots.chunks_mut(ROW_TASK * heads * 2))
            })
            .map(Mutex::new)
            .collect();
        let tasks = g.div_ceil(ROW_TASK);
        each(cut.len(), parts, &|index| {
            let (partials, slots) = &mut *cut[index].lock().expect("a block of the output");
            let first = index / tasks * VALUE_BLOCK;
            let mine = &rows[index % tasks * ROW_TASK..];
            for ((p, partial), slots) in mine
                .iter()
                .zip(partials.chunks_exact_mut(heads * hd))
                .zip(slots.chunks_exact_mut(heads * 2))
            {
                let end = p.count().min(first + VALUE_BLOCK);
                if end <= first {
                    continue;
                }
                BLOCK.with_borrow_mut(|weights| {
                    weights.resize((end - first) * heads, 0.);
                    p.scores(first, weights);
                    softmax_heads(weights, heads, slots);
                    p.fold(weights, heads, first);
                    p.add(weights, first, first, end, partial);
                });
            }
        });
    }
    for (r, p) in rows.iter().enumerate() {
        let blocks = p.count().div_ceil(VALUE_BLOCK);
        if blocks == 0 {
            continue;
        }
        for head in 0..heads {
            let at = |block: usize| (block * g + r) * heads + head;
            let of = |block: usize| {
                (
                    scratch.slots[at(block) * 2],
                    scratch.slots[at(block) * 2 + 1],
                )
            };
            let top = (0..blocks).fold(f32::NEG_INFINITY, |m, block| m.max(of(block).0));
            let (mut sum, out) = (0_f32, &mut out[(r * heads + head) * hd..][..hd]);
            for block in 0..blocks {
                let (largest, total) = of(block);
                let factor = exp_below(largest - top);
                sum += total * factor;
                for (o, &v) in out
                    .iter_mut()
                    .zip(&scratch.partials[at(block) * hd..][..hd])
                {
                    *o += v * factor;
                }
            }
            slot[(r * heads + head) * 2] = top;
            slot[(r * heads + head) * 2 + 1] = sum;
        }
    }
}

/// The buffers of `attend`, kept between calls.
#[derive(Default)]
pub(super) struct Scratch {
    weights: Vec<f32>,
    partials: Vec<f32>,
    slots: Vec<f32>,
    left: Vec<f32>,
}

/// Every head of `heads` over the positions: into `out` (`heads * hd`, zeroed by the caller) the values weighed by `exp(score - the head's largest here)`, NOT divided, and into `slot` for each head that largest
/// score and the sum of the weights. `skip` above 0 drops each head's smallest weights, together at most that share of its sum, and the values of groups of positions no head keeps are not read; the sum is then of
/// what was kept. The same bits at any number of threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend<P: Positions>(
    p: &P,
    hd: usize,
    heads: usize,
    skip: f32,
    scratch: &mut Scratch,
    out: &mut [f32],
    slot: &mut [f32],
    threads: usize,
    tally: &mut Tally,
) {
    attend_rows(
        std::slice::from_ref(p),
        hd,
        heads,
        skip,
        scratch,
        out,
        slot,
        threads,
        tally,
    );
}

/// `attend` for several rows at once, each over its own positions: `out` is `rows * heads * hd`, zeroed, `slot` `rows * heads * 2`; the bits of one row at a time. A row that sees no position gets the largest
/// score of a node that holds none and a sum of 0. Leaving weights out takes the rows one after the other.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_rows<P: Positions>(
    rows: &[P],
    hd: usize,
    heads: usize,
    skip: f32,
    scratch: &mut Scratch,
    out: &mut [f32],
    slot: &mut [f32],
    threads: usize,
    tally: &mut Tally,
) {
    for (row, slot) in rows.iter().zip(slot.chunks_exact_mut(heads * 2)) {
        if row.count() == 0 {
            slot.as_chunks_mut::<2>()
                .0
                .iter_mut()
                .for_each(|s| *s = [NOTHING, 0.]);
        }
    }
    let work = rows.iter().map(|p| p.count()).sum::<usize>() * heads;
    let parts = if work >= SHARE_FROM {
        threads.min(crate::pool::max_parts())
    } else {
        1
    };
    if skip > 0. {
        for ((p, out), slot) in rows
            .iter()
            .zip(out.chunks_exact_mut(heads * hd))
            .zip(slot.chunks_exact_mut(heads * 2))
        {
            if p.count() > 0 {
                let parts = if p.count() * heads >= SHARE_FROM {
                    parts
                } else {
                    1
                };
                attend_leaving_out(p, hd, heads, skip, scratch, out, slot, parts, tally);
            }
        }
    } else {
        attend_blocks(rows, hd, heads, scratch, out, slot, parts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed * 2 + 1;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
            })
            .collect()
    }

    fn bytes(hd: usize, vectors: usize, seed: u64) -> Bytes {
        let mut b = Bytes::new(hd);
        b.extend(&noise(vectors * hd, seed));
        b
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Eight bits keep a vector within half a step of its largest value; rows of zeros stay zeros; cut and copied like the other caches.
    #[test]
    fn the_8_bit_cache_keeps_a_vector_within_half_a_step_of_its_largest() {
        let row: Vec<f32> = noise(64, 1)
            .iter()
            .map(|x| x * 3.)
            .chain([0.; 64])
            .collect();
        let mut kept = Bytes::new(64);
        kept.extend(&row);
        let top = row[..64].iter().fold(0_f32, |m, v| m.max(v.abs()));
        assert!(
            kept.vector(0)
                .iter()
                .zip(&row)
                .all(|(a, b)| (a - b).abs() <= top / 254. * 1.001)
        );
        assert!(kept.vector(1).iter().all(|&v| v == 0.));
        let mut copy = Bytes::new(64);
        copy.push_from(&kept, 64, 64);
        assert_eq!((copy.len(), copy.vector(0)), (64, kept.vector(1)));
        kept.truncate(64);
        assert_eq!((kept.len(), kept.scale.len()), (64, 1));
        // what is read back from storage is what was held
        let again = Bytes::from_parts(64, kept.data.clone(), kept.scale.clone());
        assert_eq!((again.data, again.sum), (kept.data, kept.sum));
    }

    /// Every integer kernel this CPU has gives the plain loop's scores to the bit, and its sum of the values the plain loop's bits: one and several heads, odd counts of positions, several tiles, a stride and an offset.
    #[test]
    fn every_8_bit_kernel_gives_the_plain_loops_bits() {
        for (hd, heads, positions, at) in [
            (32, 1, 5, (1, 0)),
            (64, 3, 8, (2, 1)),
            (256, 8, 33, (1, 0)),
            (256, 5, 1, (1, 0)),
            (48, 6, 2 * BYTE_TILE + 77, (3, 2)),
            (256, 8, 3 * BYTE_TILE, (1, 0)),
        ] {
            let q = Queries::new(&noise(heads * hd, 2), hd, 0.0625);
            let (keys, values) = (
                bytes(hd, positions * at.0, 3),
                bytes(hd, positions * at.0, 4),
            );
            let mut plain = vec![0_f32; positions * heads];
            score_bytes_with(IntKernel::Plain, &q, &keys, at, 0, &mut plain);
            for kernel in IntKernel::ALL.into_iter().filter(|k| k.available()) {
                let mut got = vec![0_f32; positions * heads];
                score_bytes_with(kernel, &q, &keys, at, 0, &mut got);
                assert_eq!(
                    bits(&got),
                    bits(&plain),
                    "{kernel:?} {hd} {heads} {positions}"
                );
            }
            // the same from a later position
            if positions > 2 {
                let mut later = vec![0_f32; (positions - 2) * heads];
                score_bytes(&q, &keys, at, 2, &mut later);
                assert_eq!(bits(&later), bits(&plain[2 * heads..]), "from position 2");
            }
            // a score is the dot product of the two sets of integers, scaled
            let k = keys.vector(at.1);
            let exact: f32 = q.wide[..hd]
                .iter()
                .zip(&k)
                .map(|(&q, &k)| f32::from(q) * k)
                .sum::<f32>()
                * q.factor[0];
            assert!(
                (plain[0] - exact).abs() <= 1e-4 * exact.abs().max(1.),
                "{} {exact}",
                plain[0]
            );
            // the sum of the values: the weights from one position, as a block's are, and a sum from a later one; positive and negative ones
            let base = positions / 5;
            let weights: Vec<f32> = noise((positions - base) * heads, 5)
                .iter()
                .enumerate()
                .map(|(i, w)| if i % 7 == 0 { w * 40. } else { w * w })
                .collect();
            let (from, to) = (positions / 3, positions);
            let mut want = noise(heads * hd, 6);
            add_bytes_with(
                IntKernel::Plain,
                &weights,
                base,
                heads,
                &values,
                at,
                from,
                to,
                &mut want,
            );
            for kernel in IntKernel::ALL.into_iter().filter(|k| k.available()) {
                let mut got = noise(heads * hd, 6);
                add_bytes_with(
                    kernel, &weights, base, heads, &values, at, from, to, &mut got,
                );
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "values {kernel:?} {hd} {heads} {positions}"
                );
            }
        }
    }

    /// The sum with 16-bit weights is the float32 sum of the same weights and values to within a weight's rounding: at most 1/65,534 of a tile's largest weight on each of its positions.
    #[test]
    fn the_16_bit_weights_sum_as_the_float32_ones_do() {
        let (hd, heads, positions) = (64, 5, 3 * BYTE_TILE + 9);
        let values = bytes(hd, positions, 11);
        // spread like a softmax's: most far under the largest
        let weights: Vec<f32> = noise(positions * heads, 12)
            .iter()
            .map(|x| (x * 8. - 8.).exp())
            .collect();
        let mut got = vec![0_f32; heads * hd];
        add_bytes(&weights, 0, heads, &values, (1, 0), 0, positions, &mut got);
        for head in 0..heads {
            for d in 0..hd {
                let want: f64 = (0..positions)
                    .map(|t| {
                        f64::from(weights[t * heads + head]) * f64::from(values.data[t * hd + d])
                    })
                    .sum();
                let bound: f64 = (0..positions)
                    .step_by(BYTE_TILE)
                    .map(|first| {
                        let tile = first..positions.min(first + BYTE_TILE);
                        let largest = tile
                            .clone()
                            .fold(0_f32, |m, t| m.max(weights[t * heads + head]));
                        tile.map(|t| f64::from(values.data[t * hd + d]).abs())
                            .sum::<f64>()
                            * f64::from(largest)
                            / 65_534.
                    })
                    .sum();
                let off = (f64::from(got[head * hd + d]) - want).abs();
                assert!(
                    off <= bound * 1.01 + want.abs() * 1e-6 + 1e-9,
                    "head {head}, value {d}: {off} over {bound}"
                );
            }
        }
    }

    fn run<P: Positions>(
        p: &P,
        hd: usize,
        heads: usize,
        skip: f32,
        threads: usize,
    ) -> (Vec<u32>, Vec<u32>, Tally) {
        let (mut out, mut slot, mut tally) = (
            vec![0_f32; heads * hd],
            vec![0_f32; 2 * heads],
            Tally::default(),
        );
        attend(
            p,
            hd,
            heads,
            skip,
            &mut Scratch::default(),
            &mut out,
            &mut slot,
            threads,
            &mut tally,
        );
        (bits(&out), bits(&slot), tally)
    }

    /// The same bits and the same tally at any number of threads, over several blocks of positions, for both kinds of cache, with and without leaving weights out.
    #[test]
    fn the_attention_gives_the_same_bits_at_any_number_of_threads() {
        let (hd, heads) = (64, 8);
        let q: Vec<f32> = noise(heads * hd, 7).iter().map(|x| x * 2.).collect();
        for positions in [3, VALUE_BLOCK - 1, VALUE_BLOCK * 3 + 5] {
            let (keys, values) = (noise(positions * hd, 8), noise(positions * hd, 9));
            let (small_keys, small_values) = (bytes(hd, positions, 8), bytes(hd, positions, 9));
            for skip in [0., 0.05] {
                let words = WordPositions {
                    queries: &q,
                    keys: &keys,
                    values: &values,
                    hd,
                    scale: 0.5,
                };
                let eight = BytePositions::new(&q, &small_keys, &small_values, 0.5, (1, 0));
                let one = (
                    run(&words, hd, heads, skip, 1),
                    run(&eight, hd, heads, skip, 1),
                );
                for threads in [2, 3, 4] {
                    let got = (
                        run(&words, hd, heads, skip, threads),
                        run(&eight, hd, heads, skip, threads),
                    );
                    assert!(
                        got.0.0 == one.0.0 && got.0.1 == one.0.1,
                        "f32, {positions} positions, {threads} threads, skip {skip}"
                    );
                    assert!(
                        got.1.0 == one.1.0 && got.1.1 == one.1.1,
                        "8 bits, {positions} positions, {threads} threads, skip {skip}"
                    );
                    assert_eq!((got.1.2.kept, got.1.2.read), (one.1.2.kept, one.1.2.read));
                }
                // the 8-bit cache is the float32 one rounded: close
                let floats = |v: &[u32]| v.iter().map(|&v| f32::from_bits(v)).collect::<Vec<_>>();
                let (a, b) = (floats(&one.0.0), floats(&one.1.0));
                let largest = a.iter().fold(0_f32, |m, v| m.max(v.abs()));
                let gap = a
                    .iter()
                    .zip(&b)
                    .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    gap < 0.05 * largest,
                    "{positions} positions, skip {skip}: {gap} of {largest}"
                );
            }
        }
    }

    /// Rows read together, each over its own positions (none, a few, up to inside a later block), give each row the bits of reading it alone: both kinds of cache, with and without leaving out, at several thread counts.
    #[test]
    fn rows_read_together_give_the_bits_of_one_at_a_time() {
        let (hd, heads, positions) = (64, 4, 2 * VALUE_BLOCK + 321);
        let (keys, values) = (noise(positions * hd, 41), noise(positions * hd, 42));
        let (small_keys, small_values) = (bytes(hd, positions, 41), bytes(hd, positions, 42));
        // more rows than a thread's task and than none: nothing, one position, a block's edge on either side, all
        let seen = [
            0,
            1,
            7,
            VALUE_BLOCK - 1,
            VALUE_BLOCK,
            VALUE_BLOCK + 1,
            2 * VALUE_BLOCK,
            positions,
            positions,
            5,
            positions + 9,
        ];
        let queries: Vec<f32> = noise(seen.len() * heads * hd, 43)
            .iter()
            .map(|x| x * 2.)
            .collect();
        for (skip, threads) in [(0., 1), (0., 3), (0.05, 2)] {
            let words: Vec<_> = queries
                .chunks_exact(heads * hd)
                .zip(seen)
                .map(|(queries, n)| {
                    Upto(
                        WordPositions {
                            queries,
                            keys: &keys,
                            values: &values,
                            hd,
                            scale: 0.5,
                        },
                        n,
                    )
                })
                .collect();
            let eight: Vec<_> = queries
                .chunks_exact(heads * hd)
                .zip(seen)
                .map(|(queries, n)| {
                    Upto(
                        BytePositions::new(queries, &small_keys, &small_values, 0.5, (1, 0)),
                        n,
                    )
                })
                .collect();
            fn together<P: Positions>(
                rows: &[P],
                hd: usize,
                heads: usize,
                skip: f32,
                threads: usize,
            ) -> (Vec<u32>, Vec<u32>) {
                let (mut out, mut slot) = (
                    vec![0_f32; rows.len() * heads * hd],
                    vec![0_f32; rows.len() * heads * 2],
                );
                attend_rows(
                    rows,
                    hd,
                    heads,
                    skip,
                    &mut Scratch::default(),
                    &mut out,
                    &mut slot,
                    threads,
                    &mut Tally::default(),
                );
                (bits(&out), bits(&slot))
            }
            let got = [
                together(&words, hd, heads, skip, threads),
                together(&eight, hd, heads, skip, threads),
            ];
            for (kind, got) in got.iter().enumerate() {
                for (r, &n) in seen.iter().enumerate() {
                    let (out, slot) = (
                        &got.0[r * heads * hd..][..heads * hd],
                        &got.1[r * heads * 2..][..heads * 2],
                    );
                    if n == 0 {
                        assert!(
                            out.iter().all(|&v| v == 0)
                                && slot
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .all(|s| *s == [NOTHING.to_bits(), 0]),
                            "a row that sees nothing"
                        );
                        continue;
                    }
                    let alone = if kind == 0 {
                        together(&words[r..=r], hd, heads, skip, 1)
                    } else {
                        together(&eight[r..=r], hd, heads, skip, 1)
                    };
                    assert!(
                        out == alone.0 && slot == alone.1,
                        "kind {kind}, row {r} of {n} positions, skip {skip}, {threads} threads"
                    );
                    // and the positions the row sees are all it reads: the same as a cache that ends there
                    let cut = n.min(positions);
                    let (mut only, mut only_slot) =
                        (vec![0_f32; heads * hd], vec![0_f32; heads * 2]);
                    if kind == 0 {
                        let p = WordPositions {
                            queries: &queries[r * heads * hd..][..heads * hd],
                            keys: &keys[..cut * hd],
                            values: &values[..cut * hd],
                            hd,
                            scale: 0.5,
                        };
                        attend(
                            &p,
                            hd,
                            heads,
                            skip,
                            &mut Scratch::default(),
                            &mut only,
                            &mut only_slot,
                            1,
                            &mut Tally::default(),
                        );
                        assert!(
                            out == bits(&only) && slot == bits(&only_slot),
                            "row {r} against a cache of {cut} positions"
                        );
                    }
                }
            }
        }
    }

    /// What a block drops of a head is at most its budget, the smallest weights first, and what stays is counted and summed; a block under the budget whole is dropped whole.
    #[test]
    fn leaving_out_keeps_to_the_share_asked() {
        let (heads, positions) = (11, VALUE_BLOCK);
        for share in [0.001_f32, 0.05, 0.5] {
            let weights: Vec<f32> = noise(positions * heads, 10)
                .iter()
                .map(|x| (x * 12. - 12.).exp())
                .collect();
            let sum = |of: &[f32], h: usize| {
                of.iter()
                    .skip(h)
                    .step_by(heads)
                    .map(|&w| f64::from(w))
                    .sum::<f64>()
            };
            let lowest: Vec<f32> = (0..heads)
                .map(|h| share * sum(&weights, h) as f32 / positions as f32)
                .collect();
            let (mut block, mut left, mut tally) =
                (weights.clone(), vec![0_f32; heads], Tally::default());
            assert!(drop_block(
                &mut block, heads, &lowest, &mut left, &mut tally
            ));
            #[allow(clippy::needless_range_loop)]
            for h in 0..heads {
                let (mut largest_dropped, mut smallest_kept) = (0_f32, f32::INFINITY);
                for (&before, &after) in weights.iter().zip(&block).skip(h).step_by(heads) {
                    if after == 0. {
                        largest_dropped = largest_dropped.max(before);
                    } else {
                        assert_eq!(after, before);
                        smallest_kept = smallest_kept.min(before);
                    }
                }
                let dropped = sum(&weights, h) - sum(&block, h);
                assert!(
                    dropped > 0. && dropped <= f64::from(share) * sum(&weights, h) * 1.001,
                    "{share}: {dropped} of {}",
                    sum(&weights, h)
                );
                assert!(largest_dropped < smallest_kept);
                assert!((f64::from(left[h]) - sum(&block, h)).abs() <= 1e-4 * sum(&weights, h));
            }
            assert!(tally.kept < tally.weights && tally.weights == (positions * heads) as u64);
        }
        // a block of weights far under the budget
        let (mut block, mut left, mut tally) = (
            vec![1e-9_f32; 64 * heads],
            vec![0_f32; heads],
            Tally::default(),
        );
        assert!(!drop_block(
            &mut block,
            heads,
            &vec![1e-3; heads],
            &mut left,
            &mut tally
        ));
        assert!(block.iter().all(|&w| w == 0.) && left.iter().all(|&l| l == 0.) && tally.kept == 0);
    }

    /// Over many blocks with a few positions that matter far more than the rest, what is left out is at most the share asked of each head's weight, whole blocks are left unread, and the output stays close.
    #[test]
    fn leaving_out_skips_the_blocks_that_do_not_matter() {
        let (hd, heads, positions) = (64, 8, VALUE_BLOCK * 6);
        // keys small everywhere but in one stretch of the second block, which every query points along
        let q: Vec<f32> = (0..heads * hd)
            .map(|i| if i % hd == 0 { 8. } else { 0. })
            .collect();
        let mut keys: Vec<f32> = noise(positions * hd, 31).iter().map(|x| x * 0.1).collect();
        let values = noise(positions * hd, 32);
        for t in VALUE_BLOCK + 8..VALUE_BLOCK + 40 {
            keys[t * hd] = 4.;
        }
        let words = WordPositions {
            queries: &q,
            keys: &keys,
            values: &values,
            hd,
            scale: 1.,
        };
        let (mut all, mut all_slot, mut some, mut slot) = (
            vec![0_f32; heads * hd],
            vec![0_f32; 2 * heads],
            vec![0_f32; heads * hd],
            vec![0_f32; 2 * heads],
        );
        attend(
            &words,
            hd,
            heads,
            0.,
            &mut Scratch::default(),
            &mut all,
            &mut all_slot,
            2,
            &mut Tally::default(),
        );
        let mut tally = Tally::default();
        attend(
            &words,
            hd,
            heads,
            0.01,
            &mut Scratch::default(),
            &mut some,
            &mut slot,
            2,
            &mut tally,
        );
        for head in 0..heads {
            let (top, sum, all_top, all_sum) = (
                slot[2 * head],
                slot[2 * head + 1],
                all_slot[2 * head],
                all_slot[2 * head + 1],
            );
            let (kept, whole) = (
                f64::from(sum),
                f64::from(all_sum) * f64::from((all_top - top).exp()),
            );
            assert!(
                kept <= whole * 1.0001 && kept >= whole * 0.989,
                "head {head}: {kept} of {whole}"
            );
            let (a, b) = (
                &all[head * hd..(head + 1) * hd],
                &some[head * hd..(head + 1) * hd],
            );
            let gap = a
                .iter()
                .zip(b)
                .fold(0_f32, |m, (a, b)| m.max((a / all_sum - b / sum).abs()));
            assert!(gap < 0.05, "head {head}: {gap}");
        }
        assert!(tally.read * 3 < tally.groups, "{tally:?}");
    }
}
