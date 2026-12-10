//! Resident 12-bit split form of original BF16 matrices (ADR 0069). It is derived from the BF16 words,
//! reconstructs every one of them exactly, and its AVX2/FMA kernel is bit-identical to `dot_avx2`: same
//! tiles of 32 weights, same four 8-lane accumulators, same order, same reduction.
//!
//! A row is cut into tiles of 32 weights. Per tile the form keeps
//!
//! * a byte plane, 32 bytes: the low byte of each word (exponent LSB and mantissa), in the order the decoder
//!   emits vectors in;
//! * a nibble plane, 16 bytes: 4 bits per weight, the index of the weight's high byte (sign and upper seven
//!   exponent bits) in a 15-entry table of the most frequent high bytes of this matrix, or 15 when it is not
//!   in the table;
//! * outside the tile stream, per row, the original word of each weight that is not in the table.
//!
//! That is 12 bits per weight plus the escapes. The decode is a broadcast of the nibble bytes, a per-half
//! variable shift and mask, one byte shuffle on the 16-entry table and byte and word unpacks that put the
//! high and low bytes in the top half of each 32-bit lane. A tile with escaped weights is decoded the same
//! way and the original words are put back in registers before the multiply-adds; clean tiles have no test.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::{mem::MaybeUninit, ops::Range};

pub(super) const TILE: usize = 32;
/// Most tokens the kernel decodes a tile for at once (2 by default; the laboratory raises it to 4 to measure whether more tokens per decode pay).
static GROUP_MAX: AtomicUsize = AtomicUsize::new(2);
/// Sets the most tokens a tile is decoded for at once, 1 to 4. Laboratory attribution: the result of a projection is bit-identical for any group.
pub(super) fn set_group_max(tokens: usize) {
    GROUP_MAX.store(tokens.clamp(1, 4), Ordering::Relaxed);
}
const ESCAPE: u8 = 15;
/// A matrix keeps the layout only if it is at least this much smaller than its plain BF16 words ...
const MIN_SAVING: f64 = 0.20;
/// ... and at most this share of its tiles hold a weight outside the table (PERF-102: 0.8% for the experts,
/// +4-7% time on the cloud CPU at 24%).
const MAX_ESCAPED_TILES: f64 = 0.02;

/// Storage position inside a tile of the weight at logical position `l`: the decoder unpacks bytes within
/// each 128-bit half, so vector `v` (logical weights 8v..8v+8) takes four weights from each half.
const fn position(l: usize) -> usize {
    4 * (l / 8) + l % 4 + 16 * ((l % 8) / 4)
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line(#[allow(dead_code)] [u8; 64]);

/// Bytes aligned to a cache line, so that 32-byte loads on tile boundaries never straddle two lines.
struct Plane {
    lines: Vec<MaybeUninit<Line>>,
    len: usize,
}
impl Plane {
    /// Zeroed, for the element-by-element reference derivation of the tests.
    #[cfg(test)]
    fn zeroed(len: usize) -> Self {
        Self {
            lines: (0..len.div_ceil(64))
                .map(|_| MaybeUninit::new(Line([0; 64])))
                .collect(),
            len,
        }
    }
    /// Not initialised: the derivation writes every byte of the plane before anything reads it, and zeroing
    /// megabytes first would cost as much as the derivation itself.
    fn uninit(len: usize) -> Self {
        let mut lines = Vec::with_capacity(len.div_ceil(64));
        // SAFETY: the elements are `MaybeUninit`, which may hold any bytes.
        unsafe { lines.set_len(len.div_ceil(64)) };
        Self { lines, len }
    }
    /// The bytes before they are written.
    fn spare(&mut self) -> &mut [MaybeUninit<u8>] {
        // SAFETY: `lines` owns at least `len` bytes, `MaybeUninit<u8>` has no alignment requirement and
        // exclusive access comes through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
    /// Only valid once every byte has been written (`uninit` planes, after the derivation).
    fn bytes(&self) -> &[u8] {
        // SAFETY: `lines` owns at least `len` bytes, which the derivation initialised.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
    #[cfg(test)]
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as `bytes`, for a zeroed plane, with exclusive access through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// A weight whose high byte is outside the table.
#[derive(Clone, Copy)]
struct Escape {
    column: u16,
    word: u16,
}

pub(super) struct Split12 {
    rows: usize,
    cols: usize,
    low: Plane,
    codes: Plane,
    table: [u8; 16],
    row_escapes: Vec<u32>,
    escapes: Vec<Escape>,
}
impl std::fmt::Debug for Split12 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Split12")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("bytes", &self.bytes())
            .field("escapes", &self.escapes.len())
            .finish()
    }
}

pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// What the table of a matrix covers: the 15 most frequent high bytes and the weights outside them.
#[derive(Clone, Copy)]
struct Analysis {
    lookup: [u8; 256],
    table: [u8; 16],
    /// Entries of the table in use (fewer than 15 when the matrix has fewer distinct high bytes).
    used: usize,
    escaped_weights: usize,
}
impl Analysis {
    /// `bits.len()` is a multiple of `TILE`.
    fn of(bits: &[u16], threads: usize) -> Self {
        let counts = histogram(bits, threads);
        let mut keys: Vec<usize> = (0..256).collect();
        keys.sort_by_key(|&k| (std::cmp::Reverse(counts[k]), k));
        let mut lookup = [ESCAPE; 256];
        let mut table = [0u8; 16];
        let mut used = 0;
        for (code, &key) in keys.iter().take(15).enumerate() {
            if counts[key] == 0 {
                break;
            }
            lookup[key] = code as u8;
            table[code] = key as u8;
            used += 1;
        }
        Self {
            lookup,
            table,
            used,
            escaped_weights: bits.len() - keys.iter().take(15).map(|&k| counts[k]).sum::<usize>(),
        }
    }
    /// Tiles of 32 weights that hold at least one weight outside the table.
    fn escaped_tiles(&self, bits: &[u16], threads: usize) -> usize {
        let count = |part: &[u16]| {
            part.as_chunks::<TILE>()
                .0
                .iter()
                .filter(|tile| {
                    tile.iter()
                        .any(|&w| self.lookup[usize::from(w >> 8)] == ESCAPE)
                })
                .count()
        };
        let tiles = bits.len() / TILE;
        if threads <= 1 {
            return count(bits);
        }
        let per = tiles.div_ceil(threads) * TILE;
        std::thread::scope(|scope| {
            let jobs: Vec<_> = bits
                .chunks(per)
                .map(|part| scope.spawn(move || count(part)))
                .collect();
            jobs.into_iter()
                .map(|job| job.join().expect("tile scan"))
                .sum()
        })
    }
}

/// How many times each high byte occurs, counted by `threads` threads.
fn histogram(bits: &[u16], threads: usize) -> [usize; 256] {
    // Four partial histograms per thread: consecutive words often share a high byte, and one table would make
    // every increment wait for the previous one.
    let count = |part: &[u16]| {
        let mut c = [[0usize; 256]; 4];
        let (quads, tail) = part.as_chunks::<4>();
        for q in quads {
            c[0][usize::from(q[0] >> 8)] += 1;
            c[1][usize::from(q[1] >> 8)] += 1;
            c[2][usize::from(q[2] >> 8)] += 1;
            c[3][usize::from(q[3] >> 8)] += 1;
        }
        for &w in tail {
            c[0][usize::from(w >> 8)] += 1;
        }
        std::array::from_fn::<usize, 256, _>(|k| c[0][k] + c[1][k] + c[2][k] + c[3][k])
    };
    if threads <= 1 {
        return count(bits);
    }
    let per = bits.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = bits
            .chunks(per)
            .map(|part| scope.spawn(move || count(part)))
            .collect();
        let mut total = [0usize; 256];
        for job in jobs {
            for (t, c) in total.iter_mut().zip(job.join().expect("histogram")) {
                *t += c;
            }
        }
        total
    })
}

/// Threads used to derive a matrix of `weights` words: one below a million weights (a thread costs more than it
/// saves), otherwise the CPUs this process may use, at most four.
fn workers(weights: usize) -> usize {
    if weights < (1 << 20) {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
    }
}

impl Split12 {
    /// The split form of `rows` x `cols` words, or `None` when the matrix does not qualify: no AVX2/FMA,
    /// columns not a multiple of 32 or above 65535, fewer than 20% of the bytes saved, or more than 2% of
    /// the tiles holding a weight outside the table. `bits` is not modified.
    pub(super) fn compile(rows: usize, cols: usize, bits: &[u16]) -> Option<Self> {
        if !available()
            || rows == 0
            || cols == 0
            || !cols.is_multiple_of(TILE)
            || cols > 65_535
            || bits.len() != rows * cols
        {
            return None;
        }
        let threads = workers(bits.len());
        let analysis = Analysis::of(bits, threads);
        let bytes = bits.len() * 3 / 2 + 4 * analysis.escaped_weights + 4 * (rows + 1);
        if (bytes as f64) > (1. - MIN_SAVING) * (2 * bits.len()) as f64 {
            return None;
        }
        // Escaped tiles are at least a 32nd of the escaped weights and at most as many: the exact count is only
        // needed when the limit falls between them.
        let limit = MAX_ESCAPED_TILES * (bits.len() / TILE) as f64;
        let escaped = analysis.escaped_weights as f64;
        if escaped / TILE as f64 > limit
            || (escaped > limit && analysis.escaped_tiles(bits, threads) as f64 > limit)
        {
            return None;
        }
        Some(Self::build(rows, cols, bits, &analysis, threads))
    }

    /// The form of a matrix whose shape is valid and whose policy was checked (tests build it at any
    /// escape rate). Row ranges are derived by `threads` threads into disjoint parts of the planes.
    fn build(rows: usize, cols: usize, bits: &[u16], analysis: &Analysis, threads: usize) -> Self {
        let mut s = Self {
            rows,
            cols,
            low: Plane::uninit(rows * cols),
            codes: Plane::uninit(rows * cols / 2),
            table: analysis.table,
            row_escapes: Vec::with_capacity(rows + 1),
            escapes: Vec::with_capacity(analysis.escaped_weights),
        };
        let per = rows.div_ceil(threads.clamp(1, rows));
        let (low, codes) = (s.low.spare(), s.codes.spare());
        let parts: Vec<(Vec<Escape>, Vec<u32>)> = if per >= rows {
            vec![build_rows(bits, cols, 0..rows, analysis, low, codes)]
        } else {
            std::thread::scope(|scope| {
                let jobs: Vec<_> = low
                    .chunks_mut(per * cols)
                    .zip(codes.chunks_mut(per * cols / 2))
                    .enumerate()
                    .map(|(i, (low, codes))| {
                        let rows = i * per..(i * per + per).min(rows);
                        scope.spawn(move || build_rows(bits, cols, rows, analysis, low, codes))
                    })
                    .collect();
                jobs.into_iter()
                    .map(|job| job.join().expect("derivation"))
                    .collect()
            })
        };
        s.row_escapes.push(0);
        for (escapes, counts) in parts {
            let base = s.escapes.len() as u32;
            s.row_escapes.extend(counts.iter().map(|c| base + c));
            s.escapes.extend(escapes);
        }
        s
    }

    /// Planning estimate of the bytes the form of a `rows x cols` matrix occupies, or `None` when the shape cannot
    /// use the layout: 12 bits per weight, the row offsets and the table, and 1% for the escapes.
    pub(super) fn estimated_bytes(rows: usize, cols: usize) -> Option<usize> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(TILE) || cols > 65_535 {
            return None;
        }
        let planes = rows.checked_mul(cols)?.checked_mul(3)? / 2;
        let raw = planes.checked_add(4 * (rows + 1) + 16)?;
        raw.checked_add(raw.div_ceil(100))
    }

    /// Bytes this form occupies: both planes, the table, the row offsets and the escapes.
    pub(super) fn bytes(&self) -> usize {
        self.low.len
            + self.codes.len
            + 16
            + 4 * self.row_escapes.len()
            + std::mem::size_of::<Escape>() * self.escapes.len()
    }

    /// The original words of `row` (scalar), for the portable kernel and for verification.
    pub(super) fn decode_row(&self, row: usize, out: &mut [u16]) {
        assert!(row < self.rows && out.len() == self.cols);
        let (low, codes) = (self.low.bytes(), self.codes.bytes());
        for t in 0..self.cols / TILE {
            for l in 0..TILE {
                let p = position(l);
                let b = low[row * self.cols + t * TILE + p];
                let code = (codes[row * self.cols / 2 + t * 16 + p % 16] >> (4 * (p / 16))) & 15;
                out[t * TILE + l] = u16::from(self.table[usize::from(code)]) << 8 | u16::from(b);
            }
        }
        for e in &self.escapes[self.row_escapes[row] as usize..self.row_escapes[row + 1] as usize] {
            out[usize::from(e.column)] = e.word;
        }
    }

    /// Rows `range` of `self * x_t` for each of the `tokens` inputs laid out one after the other in `xs`, into
    /// `out` as `[row][token]`: every tile is decoded once for two tokens at a time, and each result is bit-identical
    /// to `project_rows` of that token alone. The caller has checked AVX2/FMA, as for `project_rows`.
    pub(super) fn project_rows_tokens(
        &self,
        range: Range<usize>,
        xs: &[f32],
        tokens: usize,
        out: &mut [f32],
    ) {
        assert!(tokens > 0 && xs.len() == tokens * self.cols);
        assert!(range.end <= self.rows && out.len() == range.len() * tokens);
        #[cfg(target_arch = "x86_64")]
        {
            assert!(available());
            let mut t0 = 0;
            while t0 < tokens {
                let group = (tokens - t0).min(GROUP_MAX.load(Ordering::Relaxed));
                // SAFETY: AVX2/FMA checked; the ranges and lengths were checked above.
                unsafe {
                    match group {
                        1 => x86::project_tokens::<1>(self, range.clone(), xs, tokens, t0, out),
                        2 => x86::project_tokens::<2>(self, range.clone(), xs, tokens, t0, out),
                        3 => x86::project_tokens::<3>(self, range.clone(), xs, tokens, t0, out),
                        _ => x86::project_tokens::<4>(self, range.clone(), xs, tokens, t0, out),
                    }
                }
                t0 += group;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (range, xs, out);
            unreachable!("the split form is only built where AVX2 is available");
        }
    }

    /// The rows of `rows`, in that order, of `self * x` into `out`: each value bit-identical to `project_rows` of that one row, with the
    /// first lines of the row after the next asked for while a row is read. Same conditions as `project_rows`.
    pub(super) fn project_list(&self, rows: &[u32], x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert!(rows.len() == out.len() && rows.iter().all(|&r| (r as usize) < self.rows));
        #[cfg(target_arch = "x86_64")]
        {
            assert!(available());
            // SAFETY: AVX2/FMA checked; rows and lengths checked above; every tile offset stays inside the planes.
            unsafe { x86::project(self, rows.iter().map(|&r| r as usize), Some(rows), x, out) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rows, x, out);
            unreachable!("the split form is only built where AVX2 is available");
        }
    }

    /// Rows `range` of `self * x` into `out` (`range.len()` long), bit-identical to `dot_avx2` on the
    /// original words. The caller has checked AVX2/FMA (a `Split12` only exists where they are present).
    pub(super) fn project_rows(&self, range: Range<usize>, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert!(range.end <= self.rows && out.len() == range.len());
        #[cfg(target_arch = "x86_64")]
        {
            assert!(available());
            // SAFETY: AVX2/FMA checked; ranges and lengths checked above; the planes hold `rows * cols`
            // and `rows * cols / 2` bytes and every tile offset stays inside them.
            unsafe { x86::project(self, range, None, x, out) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (range, out);
            unreachable!("the split form is only built where AVX2 is available");
        }
    }

    /// Asks the memory system for both planes of `row`, line by line.
    pub(super) fn prefetch_row(&self, row: usize) {
        #[cfg(target_arch = "x86_64")]
        if row < self.rows {
            for (plane, per_row) in [
                (self.low.bytes(), self.cols),
                (self.codes.bytes(), self.cols / 2),
            ] {
                for i in 0..per_row.div_ceil(64) {
                    // SAFETY: a prefetch never faults, whatever the address; the pointer is inside the plane.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                            plane.as_ptr().wrapping_add(row * per_row + 64 * i).cast(),
                        );
                    }
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = row;
    }

    /// Adds `coeffs[i]` times the tiles `tiles` of row `rows[i]` to `out` (`tiles.len() * TILE` values), row after row in the order of
    /// the list, one fused multiply-add per value: the sum a neuron-major down projection takes over the neurons it keeps. The
    /// caller has checked AVX2/FMA (a `Split12` only exists where they are present).
    pub(super) fn axpy_rows(
        &self,
        rows: &[u32],
        coeffs: &[f32],
        tiles: Range<usize>,
        out: &mut [f32],
    ) {
        assert!(rows.len() == coeffs.len() && out.len() == tiles.len() * TILE);
        assert!(tiles.end <= self.cols / TILE && rows.iter().all(|&r| (r as usize) < self.rows));
        #[cfg(target_arch = "x86_64")]
        {
            assert!(available());
            // SAFETY: AVX2/FMA checked; rows, tiles and lengths checked above; every tile offset stays inside the planes.
            unsafe { x86::axpy(self, rows, coeffs, tiles, out) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rows, coeffs, tiles, out);
            unreachable!("the split form is only built where AVX2 is available");
        }
    }
}

/// Storage position back to the logical position inside a tile.
const INVERSE: [usize; TILE] = {
    let mut inverse = [0; TILE];
    let mut l = 0;
    while l < TILE {
        inverse[position(l)] = l;
        l += 1;
    }
    inverse
};

/// Derives rows `rows` into `low` and `codes`, which hold exactly those rows. Returns the escaped weights of the
/// rows in column order and, for each row, how many escapes the rows so far hold.
fn build_rows(
    bits: &[u16],
    cols: usize,
    rows: std::ops::Range<usize>,
    analysis: &Analysis,
    low: &mut [MaybeUninit<u8>],
    codes: &mut [MaybeUninit<u8>],
) -> (Vec<Escape>, Vec<u32>) {
    assert!(low.len() == rows.len() * cols && codes.len() == rows.len() * cols / 2);
    assert!(rows.end * cols <= bits.len() && cols.is_multiple_of(TILE));
    #[cfg(target_arch = "x86_64")]
    {
        assert!(available());
        // SAFETY: AVX2 checked; the slices were checked above to cover exactly these rows, `low` starts on a
        // 32-byte boundary (a multiple of 32 bytes into a 64-byte aligned plane) and every tile offset stays inside.
        unsafe { x86::build_rows(bits, cols, rows, analysis, low, codes) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (bits, rows, analysis, low, codes);
        unreachable!("the split form is only built where AVX2 is available");
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Analysis, ESCAPE, Escape, INVERSE, Split12, TILE};
    use std::arch::x86_64::*;
    use std::{mem::MaybeUninit, ops::Range};

    struct Constants {
        table: __m256i,
        shifts: __m256i,
        nibble: __m256i,
        zero: __m256i,
        /// Logical positions of the four vectors of a tile, to find the lane of an escaped weight.
        lanes: [__m256i; 4],
    }

    /// Decodes one tile to four vectors of eight f32 words (logical weights 0-7, 8-15, 16-23, 24-31).
    #[inline(always)]
    unsafe fn decode(k: &Constants, low: *const u8, codes: *const u8) -> [__m256i; 4] {
        // SAFETY: the caller guarantees 32 readable, 32-byte aligned bytes at `low` and 16 at `codes`.
        unsafe {
            let packed = _mm256_broadcastsi128_si256(_mm_loadu_si128(codes.cast()));
            // The first half takes the low nibbles, the second half the high ones.
            let index = _mm256_and_si256(_mm256_srlv_epi32(packed, k.shifts), k.nibble);
            let high = _mm256_shuffle_epi8(k.table, index);
            let plane = _mm256_load_si256(low.cast());
            let lo = _mm256_unpacklo_epi8(plane, high);
            let hi = _mm256_unpackhi_epi8(plane, high);
            [
                _mm256_unpacklo_epi16(k.zero, lo),
                _mm256_unpackhi_epi16(k.zero, lo),
                _mm256_unpacklo_epi16(k.zero, hi),
                _mm256_unpackhi_epi16(k.zero, hi),
            ]
        }
    }

    /// See `super::build_rows`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn build_rows(
        bits: &[u16],
        cols: usize,
        rows: Range<usize>,
        analysis: &Analysis,
        low: &mut [MaybeUninit<u8>],
        codes: &mut [MaybeUninit<u8>],
    ) -> (Vec<Escape>, Vec<u32>) {
        // SAFETY: see the caller: slice lengths cover the rows, `low` is 32-byte aligned.
        unsafe {
            let (low, codes) = (
                low.as_mut_ptr().cast::<u8>(),
                codes.as_mut_ptr().cast::<u8>(),
            );
            // Packing the low (or high) bytes of two loads gives vector order within each half; one dword
            // permutation then puts the tile in storage order.
            let order = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
            let byte = _mm256_set1_epi16(0x00ff);
            let none = _mm256_set1_epi8(ESCAPE as i8);
            let keys: [__m256i; 15] =
                std::array::from_fn(|i| _mm256_set1_epi8(analysis.table[i] as i8));
            let ids: [__m256i; 15] = std::array::from_fn(|i| _mm256_set1_epi8(i as i8));
            let tiles = cols / TILE;
            let mut escapes = Vec::new();
            let mut counts = Vec::with_capacity(rows.len());
            for (local, r) in rows.enumerate() {
                let row = r * cols;
                for t in 0..tiles {
                    let src = bits.as_ptr().add(row + t * TILE);
                    let w0 = _mm256_loadu_si256(src.cast());
                    let w1 = _mm256_loadu_si256(src.add(16).cast());
                    let lows = _mm256_permutevar8x32_epi32(
                        _mm256_packus_epi16(_mm256_and_si256(w0, byte), _mm256_and_si256(w1, byte)),
                        order,
                    );
                    let highs = _mm256_permutevar8x32_epi32(
                        _mm256_packus_epi16(_mm256_srli_epi16::<8>(w0), _mm256_srli_epi16::<8>(w1)),
                        order,
                    );
                    _mm256_store_si256(low.add(local * cols + t * TILE).cast(), lows);
                    let mut code = none;
                    for i in 0..analysis.used {
                        code = _mm256_blendv_epi8(code, ids[i], _mm256_cmpeq_epi8(highs, keys[i]));
                    }
                    let mut out = _mm256_movemask_epi8(_mm256_cmpeq_epi8(code, none)) as u32;
                    if out != 0 {
                        let first = escapes.len();
                        while out != 0 {
                            let column = t * TILE + INVERSE[out.trailing_zeros() as usize];
                            out &= out - 1;
                            escapes.push(Escape {
                                column: column as u16,
                                word: bits[row + column],
                            });
                        }
                        escapes[first..].sort_unstable_by_key(|e| e.column);
                    }
                    let packed = _mm_or_si128(
                        _mm256_castsi256_si128(code),
                        _mm_slli_epi16::<4>(_mm256_extracti128_si256::<1>(code)),
                    );
                    _mm_storeu_si128(codes.add(local * cols / 2 + t * 16).cast(), packed);
                }
                counts.push(escapes.len() as u32);
            }
            (escapes, counts)
        }
    }

    /// `G` tokens (`t0..t0 + G` of the `tokens` laid out in `xs`) against the rows `range`, results at
    /// `out[row * tokens + token]`. Same tiles, accumulators and reduction as `project`, once per token.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn project_tokens<const G: usize>(
        s: &Split12,
        range: Range<usize>,
        xs: &[f32],
        tokens: usize,
        t0: usize,
        out: &mut [f32],
    ) {
        // SAFETY: the caller checked ISA, row range and slice lengths; tile offsets stay inside the planes.
        unsafe {
            let k = Constants {
                table: _mm256_broadcastsi128_si256(_mm_loadu_si128(s.table.as_ptr().cast())),
                shifts: _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4),
                nibble: _mm256_set1_epi8(0x0f),
                zero: _mm256_setzero_si256(),
                lanes: [
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15),
                    _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23),
                    _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31),
                ],
            };
            let tiles = s.cols / TILE;
            let (low, codes) = (s.low.bytes().as_ptr(), s.codes.bytes().as_ptr());
            let first = range.start;
            for r in range {
                let mut acc = [[_mm256_setzero_ps(); 4]; G];
                let row_low = low.add(r * s.cols);
                let row_codes = codes.add(r * s.cols / 2);
                let mut e = s.row_escapes[r] as usize;
                let e_end = s.row_escapes[r + 1] as usize;
                let mut t = 0;
                while t < tiles {
                    let stop = if e < e_end {
                        usize::from(s.escapes[e].column) / TILE
                    } else {
                        tiles
                    };
                    while t < stop {
                        let v = decode(&k, row_low.add(t * TILE), row_codes.add(t * 16));
                        for (g, group) in acc.iter_mut().enumerate() {
                            let x = xs.as_ptr().add((t0 + g) * s.cols + t * TILE);
                            for (i, a) in group.iter_mut().enumerate() {
                                let f = _mm256_castsi256_ps(v[i]);
                                *a = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.add(i * 8)), *a);
                            }
                        }
                        t += 1;
                    }
                    if t < tiles {
                        let mut v = decode(&k, row_low.add(t * TILE), row_codes.add(t * 16));
                        while e < e_end && usize::from(s.escapes[e].column) / TILE == t {
                            let escape = s.escapes[e];
                            let column =
                                _mm256_set1_epi32((usize::from(escape.column) % TILE) as i32);
                            let word = _mm256_set1_epi32((u32::from(escape.word) << 16) as i32);
                            for (i, lane) in v.iter_mut().enumerate() {
                                let here = _mm256_cmpeq_epi32(k.lanes[i], column);
                                *lane = _mm256_blendv_epi8(*lane, word, here);
                            }
                            e += 1;
                        }
                        for (g, group) in acc.iter_mut().enumerate() {
                            let x = xs.as_ptr().add((t0 + g) * s.cols + t * TILE);
                            for (i, a) in group.iter_mut().enumerate() {
                                let f = _mm256_castsi256_ps(v[i]);
                                *a = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.add(i * 8)), *a);
                            }
                        }
                        t += 1;
                    }
                }
                for (g, group) in acc.iter().enumerate() {
                    let sum = _mm256_add_ps(
                        _mm256_add_ps(group[0], group[1]),
                        _mm256_add_ps(group[2], group[3]),
                    );
                    let mut lanes = [0f32; 8];
                    _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
                    out[(r - first) * tokens + t0 + g] = lanes.into_iter().sum::<f32>();
                }
            }
        }
    }

    /// See `super::Split12::axpy_rows`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy(
        s: &Split12,
        rows: &[u32],
        coeffs: &[f32],
        tiles: Range<usize>,
        out: &mut [f32],
    ) {
        // SAFETY: the caller checked ISA, rows, tiles and slice lengths; tile offsets stay inside the planes.
        unsafe {
            let k = Constants {
                table: _mm256_broadcastsi128_si256(_mm_loadu_si128(s.table.as_ptr().cast())),
                shifts: _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4),
                nibble: _mm256_set1_epi8(0x0f),
                zero: _mm256_setzero_si256(),
                lanes: [
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15),
                    _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23),
                    _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31),
                ],
            };
            let (low, codes) = (s.low.bytes().as_ptr(), s.codes.bytes().as_ptr());
            for (i, (&r, &h)) in rows.iter().zip(coeffs).enumerate() {
                if let Some(&ahead) = rows.get(i + 2) {
                    s.prefetch_row(ahead as usize);
                }
                let r = r as usize;
                let h = _mm256_set1_ps(h);
                let (row_low, row_codes) = (low.add(r * s.cols), codes.add(r * s.cols / 2));
                let (mut e, e_end) = (s.row_escapes[r] as usize, s.row_escapes[r + 1] as usize);
                // The first escape at or after the first tile.
                while e < e_end && usize::from(s.escapes[e].column) / TILE < tiles.start {
                    e += 1;
                }
                for t in tiles.clone() {
                    let mut v = decode(&k, row_low.add(t * TILE), row_codes.add(t * 16));
                    while e < e_end && usize::from(s.escapes[e].column) / TILE == t {
                        let escape = s.escapes[e];
                        let column = _mm256_set1_epi32((usize::from(escape.column) % TILE) as i32);
                        let word = _mm256_set1_epi32((u32::from(escape.word) << 16) as i32);
                        for (i, lane) in v.iter_mut().enumerate() {
                            let here = _mm256_cmpeq_epi32(k.lanes[i], column);
                            *lane = _mm256_blendv_epi8(*lane, word, here);
                        }
                        e += 1;
                    }
                    let target = out.as_mut_ptr().add((t - tiles.start) * TILE);
                    for (i, lane) in v.iter().enumerate() {
                        let at = target.add(i * 8);
                        _mm256_storeu_ps(
                            at,
                            _mm256_fmadd_ps(_mm256_castsi256_ps(*lane), h, _mm256_loadu_ps(at)),
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn project(
        s: &Split12,
        range: impl Iterator<Item = usize>,
        list: Option<&[u32]>,
        x: &[f32],
        out: &mut [f32],
    ) {
        // SAFETY: the caller checked ISA, row range and slice lengths; tile offsets stay inside the planes.
        unsafe {
            let k = Constants {
                table: _mm256_broadcastsi128_si256(_mm_loadu_si128(s.table.as_ptr().cast())),
                shifts: _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4),
                nibble: _mm256_set1_epi8(0x0f),
                zero: _mm256_setzero_si256(),
                lanes: [
                    _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                    _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15),
                    _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23),
                    _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31),
                ],
            };
            let tiles = s.cols / TILE;
            let (low, codes) = (s.low.bytes().as_ptr(), s.codes.bytes().as_ptr());
            for (i, (slot, r)) in out.iter_mut().zip(range).enumerate() {
                if let Some(&ahead) = list.and_then(|rows| rows.get(i + 2)) {
                    s.prefetch_row(ahead as usize);
                }
                let mut acc = [_mm256_setzero_ps(); 4];
                let row_low = low.add(r * s.cols);
                let row_codes = codes.add(r * s.cols / 2);
                let mut e = s.row_escapes[r] as usize;
                let e_end = s.row_escapes[r + 1] as usize;
                let mut t = 0;
                while t < tiles {
                    let stop = if e < e_end {
                        usize::from(s.escapes[e].column) / TILE
                    } else {
                        tiles
                    };
                    // Clean tiles: nothing but the decode and the four fused multiply-adds.
                    while t < stop {
                        let v = decode(&k, row_low.add(t * TILE), row_codes.add(t * 16));
                        for (i, a) in acc.iter_mut().enumerate() {
                            let f = _mm256_castsi256_ps(v[i]);
                            *a = _mm256_fmadd_ps(
                                f,
                                _mm256_loadu_ps(x.as_ptr().add(t * TILE + i * 8)),
                                *a,
                            );
                        }
                        t += 1;
                    }
                    if t < tiles {
                        // A tile with escaped weights: decode, put the original words back in registers
                        // (a store of one word then a vector load would not forward), then add.
                        let mut v = decode(&k, row_low.add(t * TILE), row_codes.add(t * 16));
                        while e < e_end && usize::from(s.escapes[e].column) / TILE == t {
                            let escape = s.escapes[e];
                            let column =
                                _mm256_set1_epi32((usize::from(escape.column) % TILE) as i32);
                            let word = _mm256_set1_epi32((u32::from(escape.word) << 16) as i32);
                            for (i, lane) in v.iter_mut().enumerate() {
                                let here = _mm256_cmpeq_epi32(k.lanes[i], column);
                                *lane = _mm256_blendv_epi8(*lane, word, here);
                            }
                            e += 1;
                        }
                        for (i, a) in acc.iter_mut().enumerate() {
                            let f = _mm256_castsi256_ps(v[i]);
                            *a = _mm256_fmadd_ps(
                                f,
                                _mm256_loadu_ps(x.as_ptr().add(t * TILE + i * 8)),
                                *a,
                            );
                        }
                        t += 1;
                    }
                }
                let sum =
                    _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
                let mut lanes = [0f32; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
                *slot = lanes.into_iter().sum::<f32>();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }
    fn finite(w: u16) -> bool {
        f32::from_bits(u32::from(w) << 16).is_finite()
    }
    /// `exponents` common exponents plus `rare` per mille of weights anywhere in the finite range.
    fn words(n: usize, seed: u64, exponents: u16, rare_per_mille: u64) -> Vec<u16> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|_| {
                let a = rng.next();
                let e = if a % 1000 < rare_per_mille {
                    (a >> 20) % 255
                } else {
                    120 + (a >> 20) % u64::from(exponents)
                };
                ((a >> 32) as u16 & 0x8000) | (e as u16) << 7 | (a >> 44) as u16 & 0x7f
            })
            .collect()
    }
    fn input(n: usize) -> Vec<f32> {
        (0..n)
            .map(|j| ((j * 29 + 7) % 113) as f32 / 113. - 0.5)
            .collect()
    }
    /// A `Split12` regardless of the adoption policy, to test the kernel at any escape rate.
    fn forced(rows: usize, cols: usize, bits: &[u16]) -> Split12 {
        Split12::build(rows, cols, bits, &Analysis::of(bits, 1), 1)
    }
    /// The element-by-element derivation that the vector one replaced, kept as the reference.
    fn scalar(rows: usize, cols: usize, bits: &[u16]) -> Split12 {
        let analysis = Analysis::of(bits, 1);
        let mut s = Split12 {
            rows,
            cols,
            low: Plane::zeroed(rows * cols),
            codes: Plane::zeroed(rows * cols / 2),
            table: analysis.table,
            row_escapes: vec![0],
            escapes: Vec::new(),
        };
        let (low, codes) = (
            s.low.bytes_mut().as_mut_ptr(),
            s.codes.bytes_mut().as_mut_ptr(),
        );
        for r in 0..rows {
            for t in 0..cols / TILE {
                for l in 0..TILE {
                    let column = t * TILE + l;
                    let w = bits[r * cols + column];
                    let p = position(l);
                    let code = analysis.lookup[usize::from(w >> 8)];
                    // SAFETY: the indices are below the plane lengths.
                    unsafe {
                        *low.add(r * cols + t * TILE + p) = w as u8;
                        *codes.add(r * cols / 2 + t * 16 + p % 16) |= code << (4 * (p / 16));
                    }
                    if code == ESCAPE {
                        s.escapes.push(Escape {
                            column: column as u16,
                            word: w,
                        });
                    }
                }
            }
            s.row_escapes.push(s.escapes.len() as u32);
        }
        s
    }
    /// The engine's own BF16 kernel row by row, as the gold.
    fn gold(bits: &[u16], cols: usize, x: &[f32]) -> Vec<f32> {
        bits.chunks_exact(cols)
            .map(|row| super::super::dot_row(true, row, x))
            .collect()
    }

    #[test]
    fn positions_are_a_permutation_of_each_tile() {
        let mut seen = [false; TILE];
        for l in 0..TILE {
            let p = position(l);
            assert!(!seen[p]);
            seen[p] = true;
        }
    }

    #[test]
    fn every_finite_word_round_trips() {
        let all: Vec<u16> = (0..=u16::MAX).filter(|&w| finite(w)).collect();
        let cols = 255 * 32;
        let rows = all.len() / cols;
        assert_eq!(rows * cols, all.len());
        let s = forced(rows, cols, &all);
        assert!(!s.escapes.is_empty());
        let mut row = vec![0u16; cols];
        for r in 0..rows {
            s.decode_row(r, &mut row);
            assert_eq!(row, all[r * cols..(r + 1) * cols]);
        }
    }

    #[test]
    fn kernel_is_bit_identical_to_the_bf16_kernel_with_and_without_escapes() {
        if !available() {
            return;
        }
        for (rare, exponents) in [(0, 6), (0, 3), (3, 6), (200, 6), (1000, 6)] {
            for cols in [32, 64, 96, 1024] {
                let rows = 19;
                let bits = words(rows * cols, 42 + rare, exponents, rare);
                let x = input(cols);
                let want = gold(&bits, cols, &x);
                let s = forced(rows, cols, &bits);
                let mut y = vec![0f32; rows];
                s.project_rows(0..rows, &x, &mut y);
                for (a, b) in want.iter().zip(&y) {
                    assert_eq!(a.to_bits(), b.to_bits(), "rare {rare} cols {cols}");
                }
                // Any row range gives the same bits as the same rows of the full projection.
                let mut part = vec![0f32; 7];
                s.project_rows(5..12, &x, &mut part);
                for (a, b) in part.iter().zip(&want[5..12]) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }

    #[test]
    fn the_axpy_kernel_adds_the_decoded_rows_in_order_at_any_escape_rate_and_tile_range() {
        if !available() {
            return;
        }
        for (rare, exponents) in [(0, 6), (3, 6), (200, 6), (1000, 6)] {
            for cols in [32, 96, 512] {
                let rows = 23;
                let bits = words(rows * cols, 17 + rare, exponents, rare);
                let s = forced(rows, cols, &bits);
                let list: Vec<u32> = vec![22, 0, 5, 6, 7, 13, 21];
                let coeffs: Vec<f32> = input(list.len()).iter().map(|v| v * 3.).collect();
                let tiles_total = cols / TILE;
                for tiles in [0..tiles_total, tiles_total - 1..tiles_total, 0..1] {
                    let mut want = vec![0.25f32; tiles.len() * TILE];
                    for (&r, &h) in list.iter().zip(&coeffs) {
                        for (k, o) in want.iter_mut().enumerate() {
                            let w = bits[r as usize * cols + tiles.start * TILE + k];
                            *o = f32::from_bits(u32::from(w) << 16).mul_add(h, *o);
                        }
                    }
                    let mut got = vec![0.25f32; tiles.len() * TILE];
                    s.axpy_rows(&list, &coeffs, tiles.clone(), &mut got);
                    for (a, b) in want.iter().zip(&got) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "rare {rare} cols {cols} {tiles:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_vector_derivation_equals_the_scalar_one_for_any_thread_count_shape_and_escape_rate() {
        if !available() {
            return;
        }
        for (rows, cols) in [(1, 32), (3, 64), (7, 96), (19, 1024), (64, 256)] {
            for (rare, exponents) in [(0, 6), (0, 1), (3, 6), (200, 3), (1000, 6), (0, 14)] {
                let bits = words(rows * cols, 9 + rare, exponents, rare);
                let want = scalar(rows, cols, &bits);
                for threads in [1, 2, 3, 8] {
                    let analysis = Analysis::of(&bits, threads);
                    let got = Split12::build(rows, cols, &bits, &analysis, threads);
                    assert_eq!(
                        got.table, want.table,
                        "{rows}x{cols} rare {rare} threads {threads}"
                    );
                    assert_eq!(
                        got.low.bytes(),
                        want.low.bytes(),
                        "{rows}x{cols} rare {rare} threads {threads}"
                    );
                    assert_eq!(
                        got.codes.bytes(),
                        want.codes.bytes(),
                        "{rows}x{cols} rare {rare} threads {threads}"
                    );
                    assert_eq!(
                        got.row_escapes, want.row_escapes,
                        "{rows}x{cols} rare {rare} threads {threads}"
                    );
                    assert_eq!(
                        got.escapes
                            .iter()
                            .map(|e| (e.column, e.word))
                            .collect::<Vec<_>>(),
                        want.escapes
                            .iter()
                            .map(|e| (e.column, e.word))
                            .collect::<Vec<_>>(),
                        "{rows}x{cols} rare {rare} threads {threads}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_histogram_and_the_tile_scan_do_not_depend_on_the_thread_count() {
        let bits = words(7 * 64 * 33, 5, 9, 40);
        let one = histogram(&bits, 1);
        assert_eq!(one.iter().sum::<usize>(), bits.len());
        let analysis = Analysis::of(&bits, 1);
        for threads in [2, 3, 5, 16] {
            assert_eq!(histogram(&bits, threads), one);
            assert_eq!(
                analysis.escaped_tiles(&bits, threads),
                analysis.escaped_tiles(&bits, 1)
            );
        }
    }

    #[test]
    fn the_policy_keeps_rare_escapes_and_refuses_heavy_tails_and_bad_shapes() {
        if !available() {
            return;
        }
        let (rows, cols) = (64, 1024);
        let rare = words(rows * cols, 7, 6, 0);
        let s = Split12::compile(rows, cols, &rare).expect("no escapes qualifies");
        assert!(s.escapes.is_empty());
        let saved = 1. - s.bytes() as f64 / (2 * rows * cols) as f64;
        assert!((0.24..0.25).contains(&saved), "{saved}");
        // 0.3% of the weights escaped is about 10% of the tiles: refused.
        assert!(Split12::compile(rows, cols, &words(rows * cols, 7, 6, 3)).is_none());
        assert!(Split12::compile(rows, cols, &words(rows * cols, 7, 6, 1000)).is_none());
        assert!(Split12::compile(1, 48, &[0x3f80; 48]).is_none());
        assert!(Split12::compile(0, 32, &[]).is_none());
        assert!(Split12::compile(2, 32, &[0x3f80; 63]).is_none());
    }
}
