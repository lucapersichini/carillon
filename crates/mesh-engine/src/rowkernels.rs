//! BF16 weight rows against f32 vectors (ADR 0100, PERF-174/175): the two loops the hybrid layers are made of, each in a fixed order of operations so that the plain compilation, the AVX2 one
//! (no FMA: a fused multiply-add rounds once and would change the bits) and any split among threads give the same bits.
//!
//! - `dot`: a BF16 row against an f32 vector: four accumulators of eight lanes (`acc[k][l] += w[8k + l] * x[8k + l]` over blocks of 32), then the tree `(a0 + a1) + (a2 + a3)` per lane and a
//!   fixed tree over the lanes. The length is a multiple of 32.
//! - `axpy`: `y[i] = y[i] + a * w[i]` (a multiplication and then an addition) over a BF16 row.
// The loops index the arrays the way the kernels they stand for do (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]

/// A flag that only the thread that sets it sees, with the calls of an `AtomicBool`. Tests flip the plain-kernel switches below
/// while other tests run on other threads; a process-wide flag made those tests read each other's setting (and fail, rarely and under
/// load). Every region a test runs with a switch set is single-threaded, so the thread's own flag is the one the code reads.
#[cfg(test)]
pub(crate) struct ThreadFlag(pub(crate) &'static std::thread::LocalKey<std::cell::Cell<bool>>);

#[cfg(test)]
impl ThreadFlag {
    pub(crate) fn store(&self, value: bool, _: std::sync::atomic::Ordering) {
        self.0.with(|flag| flag.set(value));
    }

    pub(crate) fn load(&self, _: std::sync::atomic::Ordering) -> bool {
        self.0.with(std::cell::Cell::get)
    }
}

#[cfg(test)]
thread_local! {
    static PLAIN_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests set this to run the plain bodies on a CPU that has AVX2 (both must give the same bits).
#[cfg(test)]
pub(crate) static FORCE_PLAIN: ThreadFlag = ThreadFlag(&PLAIN_HERE);

pub(crate) fn has_avx2() -> bool {
    #[cfg(test)]
    if FORCE_PLAIN.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline(always)]
fn f32_of(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}

#[inline(always)]
fn dot_plain(row: &[u16], x: &[f32]) -> f32 {
    let mut acc = [[0_f32; 8]; 4];
    let (wchunks, _) = row.as_chunks::<32>();
    let (xchunks, _) = x.as_chunks::<32>();
    for (wc, xc) in wchunks.iter().zip(xchunks) {
        for k in 0..4 {
            for l in 0..8 {
                acc[k][l] += f32_of(wc[8 * k + l]) * xc[8 * k + l];
            }
        }
    }
    let mut lanes = [0_f32; 8];
    for l in 0..8 {
        lanes[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

// The dot product of one row alone, kept for the tests as the reference that `dot_block` must match bit for bit (the engine computes up to four rows at a time).
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(row: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= x.len() {
        for k in 0..4 {
            // SAFETY: `i + 8 * k + 8 <= x.len() <= row.len()`.
            let w16 = unsafe { _mm_loadu_si128(row.as_ptr().add(i + 8 * k) as *const __m128i) };
            let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
            let xv = unsafe { _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)) };
            acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(w, xv));
        }
        i += 32;
    }
    let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let mut lanes = [0_f32; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), s) };
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

/// `N` dot products at once, one for each of `N` BF16 rows against the same `x`: every row is computed with the very operations of `dot_avx2` in the very order (four accumulators of eight lanes, the same
/// trees), so each result has the bits of `dot` of that row alone; what changes is that `N` rows stream from memory at the same time and `x` is loaded once for all of them (PERF-187).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_rows_avx2<const N: usize>(rows: [&[u16]; N], x: &[f32]) -> [f32; N] {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); 4]; N];
    let mut i = 0;
    while i + 32 <= x.len() {
        for k in 0..4 {
            // SAFETY: `i + 8 * k + 8 <= x.len() <= rows[n].len()`.
            let xv = unsafe { _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)) };
            for n in 0..N {
                let w16 =
                    unsafe { _mm_loadu_si128(rows[n].as_ptr().add(i + 8 * k) as *const __m128i) };
                let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
                acc[n][k] = _mm256_add_ps(acc[n][k], _mm256_mul_ps(w, xv));
            }
        }
        i += 32;
    }
    let mut out = [0_f32; N];
    for n in 0..N {
        let s = _mm256_add_ps(
            _mm256_add_ps(acc[n][0], acc[n][1]),
            _mm256_add_ps(acc[n][2], acc[n][3]),
        );
        let mut lanes = [0_f32; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), s) };
        out[n] = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    }
    out
}

/// Rows of weight rows computed together by `project_range` (PERF-187).
const DOT_BLOCK: usize = 4;

/// `dot` of 1 to `DOT_BLOCK` BF16 rows against `x`, into `out`: the bits of each `dot` alone.
pub(crate) fn dot_block(rows: &[&[u16]], x: &[f32], avx2: bool, out: &mut [f32]) {
    debug_assert!(rows.len() == out.len() && !rows.is_empty() && rows.len() <= DOT_BLOCK);
    macro_rules! run {
        ($n:literal) => {{
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                let r: [&[u16]; $n] = std::array::from_fn(|k| rows[k]);
                // SAFETY: the caller got `avx2` from `has_avx2`.
                out.copy_from_slice(&unsafe { dot_rows_avx2::<$n>(r, x) });
                return;
            }
        }};
    }
    match rows.len() {
        1 => run!(1),
        2 => run!(2),
        3 => run!(3),
        _ => run!(4),
    }
    for (o, row) in out.iter_mut().zip(rows) {
        *o = dot_plain(row, x);
    }
}

/// The dot product of a BF16 row with `x` (`x.len()` a multiple of 32, `row` at least as long): the reference of `dot_block` in the tests.
#[cfg(test)]
pub(crate) fn dot(row: &[u16], x: &[f32], avx2: bool) -> f32 {
    debug_assert!(x.len().is_multiple_of(32) && row.len() >= x.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: the caller got `avx2` from `has_avx2`.
        return unsafe { dot_avx2(row, x) };
    }
    let _ = avx2;
    dot_plain(row, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(y: &mut [f32], row: &[u16], a: f32) {
    use std::arch::x86_64::*;
    let av = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= y.len() {
        // SAFETY: `i + 8 <= y.len() <= row.len()`.
        let w16 = unsafe { _mm_loadu_si128(row.as_ptr().add(i) as *const __m128i) };
        let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
        let yv = unsafe { _mm256_loadu_ps(y.as_ptr().add(i)) };
        // a multiplication and then an addition, nothing fused
        unsafe {
            _mm256_storeu_ps(
                y.as_mut_ptr().add(i),
                _mm256_add_ps(yv, _mm256_mul_ps(av, w)),
            )
        };
        i += 8;
    }
    while i < y.len() {
        y[i] += a * f32_of(row[i]);
        i += 1;
    }
}

/// `y[i] = y[i] + a * w[i]` over the first `y.len()` weights of a BF16 row.
pub(crate) fn axpy(y: &mut [f32], row: &[u16], a: f32, avx2: bool) {
    debug_assert!(row.len() >= y.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: the caller got `avx2` from `has_avx2`.
        unsafe { axpy_avx2(y, row, a) };
        return;
    }
    let _ = avx2;
    for (t, &w) in y.iter_mut().zip(row) {
        *t += a * f32_of(w);
    }
}

/// `y[i] = (((y[i] + a0 * w0[i]) + a1 * w1[i]) + ...)` for `M` BF16 rows at once: the same two roundings a term, in the same order, as `M` calls of `axpy` one after the other, so the same bits, with `y` loaded and stored once
/// instead of `M` times (PERF-187).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_multi_avx2<const M: usize>(y: &mut [f32], rows: [&[u16]; M], a: [f32; M]) {
    use std::arch::x86_64::*;
    let av: [__m256; M] = std::array::from_fn(|k| _mm256_set1_ps(a[k]));
    let mut i = 0;
    while i + 8 <= y.len() {
        // SAFETY: `i + 8 <= y.len() <= rows[k].len()`.
        let mut t = unsafe { _mm256_loadu_ps(y.as_ptr().add(i)) };
        for k in 0..M {
            let w16 = unsafe { _mm_loadu_si128(rows[k].as_ptr().add(i) as *const __m128i) };
            let w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
            // a multiplication and then an addition, nothing fused
            t = _mm256_add_ps(t, _mm256_mul_ps(av[k], w));
        }
        unsafe { _mm256_storeu_ps(y.as_mut_ptr().add(i), t) };
        i += 8;
    }
    while i < y.len() {
        let mut t = y[i];
        for k in 0..M {
            t += a[k] * f32_of(rows[k][i]);
        }
        y[i] = t;
        i += 1;
    }
}

fn axpy_multi_plain<const M: usize>(y: &mut [f32], rows: [&[u16]; M], a: [f32; M]) {
    for (i, t) in y.iter_mut().enumerate() {
        let mut v = *t;
        for k in 0..M {
            v += a[k] * f32_of(rows[k][i]);
        }
        *t = v;
    }
}

/// `axpy` of 1 to 4 BF16 rows in one pass over `y` (`rows.len() == a.len()`, each row at least as long as `y`): the bits of the calls one after the other.
pub(crate) fn axpy_multi(y: &mut [f32], rows: &[&[u16]], a: &[f32], avx2: bool) {
    debug_assert!(rows.len() == a.len() && rows.iter().all(|r| r.len() >= y.len()));
    macro_rules! run {
        ($m:literal) => {{
            let rows: [&[u16]; $m] = std::array::from_fn(|k| rows[k]);
            let a: [f32; $m] = std::array::from_fn(|k| a[k]);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: the caller got `avx2` from `has_avx2`.
                unsafe { axpy_multi_avx2::<$m>(y, rows, a) };
                return;
            }
            axpy_multi_plain::<$m>(y, rows, a);
        }};
    }
    match rows.len() {
        0 => {}
        1 => axpy(y, rows[0], a[0], avx2),
        2 => run!(2),
        3 => run!(3),
        4 => run!(4),
        _ => {
            // More than four: four at a time, in order.
            for (r, a) in rows.chunks(4).zip(a.chunks(4)) {
                axpy_multi(y, r, a, avx2);
            }
        }
    }
}

/// Rows `j0..j1` of a matrix of `cols` columns against `rows` input rows: `out[r * (j1 - j0) + (j - j0)]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_range(
    w: &[u16],
    cols: usize,
    j0: usize,
    j1: usize,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
    avx2: bool,
) {
    let mut j = j0;
    while j < j1 {
        // Up to four weight rows at a time (their dot products are independent: each has the bits of `dot` alone, four streams from memory instead of one).
        let take = (j1 - j).min(DOT_BLOCK);
        let mut block: [&[u16]; DOT_BLOCK] = [&[]; DOT_BLOCK];
        for (q, slot) in block.iter_mut().enumerate().take(take) {
            *slot = &w[(j + q) * cols..(j + q + 1) * cols];
        }
        let mut result = [0_f32; DOT_BLOCK];
        for r in 0..rows {
            dot_block(
                &block[..take],
                &x[r * cols..(r + 1) * cols],
                avx2,
                &mut result[..take],
            );
            for (q, v) in result[..take].iter().enumerate() {
                out[r * (j1 - j0) + (j + q - j0)] = *v;
            }
        }
        j += take;
    }
}

/// Chunks each thread's own part of a pooled projection or expert is cut into, the unit another thread may steal when it is done first (PERF-202).
pub(crate) const STEAL_CHUNKS: usize = 4;

/// `project` with the weight rows split among the caller and parked workers instead of threads started for the call (PERF-187): the same bits for any `threads` and any thief, as every value is one dot product.
pub(crate) fn project_pooled(
    w: &std::sync::Arc<[u16]>,
    cols: usize,
    n: usize,
    x: &[f32],
    rows: usize,
    threads: usize,
) -> Vec<f32> {
    // the pool runs at most `max_parts()` parts: asking for more must split the rows into that many, not leave the others undone
    let threads = threads.min(crate::pool::max_parts());
    if threads <= 1 {
        return project(w, cols, n, x, rows, 1);
    }
    let avx2 = has_avx2();
    // each thread's own part is the `per` rows the read-ahead reads for it, cut into `STEAL_CHUNKS` chunks that a faster thread may take over (`pool::run_stealing`)
    let per = n.div_ceil(threads);
    let size = per.div_ceil(STEAL_CHUNKS).max(1);
    let (w, x): (std::sync::Arc<[u16]>, std::sync::Arc<[f32]>) =
        (w.clone(), std::sync::Arc::from(x));
    let parts = crate::pool::run_stealing(
        threads,
        STEAL_CHUNKS,
        std::sync::Arc::new(move |c: usize| {
            let (t, k) = (c / STEAL_CHUNKS, c % STEAL_CHUNKS);
            let j0 = (t * per + k * size).min(n);
            let j1 = (t * per + (k + 1) * size).min((t + 1) * per).min(n).max(j0);
            let mut out = vec![0_f32; rows * (j1 - j0)];
            if j1 > j0 {
                project_range(&w, cols, j0, j1, &x, rows, &mut out, avx2);
            }
            (j0, j1, out)
        }),
    );
    let mut y = vec![0_f32; rows * n];
    for (j0, j1, out) in parts {
        for r in 0..rows {
            y[r * n + j0..r * n + j1].copy_from_slice(&out[r * (j1 - j0)..(r + 1) * (j1 - j0)]);
        }
    }
    y
}

/// Reads one value of every 64 bytes of the weight rows that each part of `project_pooled(w, cols, n, .., threads)` will read, ON THE THREAD that will read them (so that the lines land in the cache of its core): called while a
/// node waits for an exchange, it makes the next layer's projections find their weights in cache (PERF-196). Reads only; the result of the projection does not change.
pub(crate) fn prefetch_pooled(w: &std::sync::Arc<[u16]>, cols: usize, n: usize, threads: usize) {
    fn touch(weights: &[u16]) -> u64 {
        let mut sink = 0_u64;
        for line in weights.chunks(32) {
            sink = sink.wrapping_add(u64::from(line[0]));
        }
        std::hint::black_box(sink)
    }
    let threads = threads.clamp(1, crate::pool::max_parts());
    if threads <= 1 {
        touch(&w[..n * cols]);
        return;
    }
    let per = n.div_ceil(threads);
    let w = w.clone();
    let _ = crate::pool::run_parts(
        threads,
        std::sync::Arc::new(move |t: usize| {
            let (j0, j1) = ((t * per).min(n), ((t + 1) * per).min(n));
            touch(&w[j0 * cols..j1 * cols])
        }),
    );
}

/// `prefetch_pooled` without waiting: each part of the projection but the first (the caller's, which is busy with something else) is handed to the pool worker that will compute it and the call returns at once. Returns how
/// many parts were handed over.
pub(crate) fn prefetch_detached(
    w: &std::sync::Arc<[u16]>,
    cols: usize,
    n: usize,
    threads: usize,
    live: &std::sync::Arc<dyn Fn() -> bool + Send + Sync>,
) -> usize {
    let threads = threads.clamp(1, crate::pool::max_parts());
    let per = n.div_ceil(threads);
    let mut handed = 0;
    for t in 1..threads {
        let (j0, j1) = ((t * per).min(n), ((t + 1) * per).min(n));
        let (w, live) = (w.clone(), live.clone());
        if crate::pool::run_on_worker(t - 1, move || {
            let mut sink = 0_u64;
            // `live` says whether the reason for reading ahead (the exchange still lasting) is still there: asked every 64 cache lines, so a job that finds it gone stops within a microsecond instead of holding up the
            // compute job behind it (a read-ahead longer than the wait made the pass worse: PERF-196)
            for block in w[j0 * cols..j1 * cols].chunks(32 * 64) {
                if !live() {
                    break;
                }
                for line in block.chunks(32) {
                    sink = sink.wrapping_add(u64::from(line[0]));
                }
            }
            std::hint::black_box(sink);
        }) {
            handed += 1;
        }
    }
    handed
}

/// `prefetch_detached` for an f32 matrix of `n` rows of `cols` values (the experts' router, PERF-230): rows `per..` in parts of `n.div_ceil(threads)` rows go to the parked workers, the first part is the caller's (`part_zero_range`
/// holds its range, in values). Returns how many parts were handed over.
pub(crate) fn prefetch_floats_detached(
    w: &std::sync::Arc<[f32]>,
    cols: usize,
    n: usize,
    threads: usize,
    live: &std::sync::Arc<dyn Fn() -> bool + Send + Sync>,
) -> usize {
    let threads = threads.clamp(1, crate::pool::max_parts());
    let per = n.div_ceil(threads);
    let mut handed = 0;
    for t in 1..threads {
        let (j0, j1) = ((t * per).min(n), ((t + 1) * per).min(n));
        let (w, live) = (w.clone(), live.clone());
        if crate::pool::run_on_worker(t - 1, move || {
            let mut sink = 0_u32;
            // asked every 64 cache lines (16 values a line), like `prefetch_detached`
            for block in w[j0 * cols..j1 * cols].chunks(16 * 64) {
                if !live() {
                    break;
                }
                for line in block.chunks(16) {
                    sink = sink.wrapping_add(line[0].to_bits());
                }
            }
            std::hint::black_box(sink);
        }) {
            handed += 1;
        }
    }
    handed
}

/// The rows of `w` that part 0 (the calling thread's own) of `project_pooled(w, cols, n, .., threads)` reads, as the range of elements.
pub(crate) fn part_zero_range(cols: usize, n: usize, threads: usize) -> std::ops::Range<usize> {
    let threads = threads.clamp(1, crate::pool::max_parts());
    0..n.div_ceil(threads).min(n) * cols
}

/// `out[r * n + j]` for the `n` weight rows of `w`, the rows split among `threads` (every dot product is independent of the split, so the bits do not depend on it).
pub(crate) fn project(
    w: &[u16],
    cols: usize,
    n: usize,
    x: &[f32],
    rows: usize,
    threads: usize,
) -> Vec<f32> {
    let avx2 = has_avx2();
    let mut y = vec![0_f32; rows * n];
    if threads <= 1 {
        project_range(w, cols, 0, n, x, rows, &mut y, avx2);
        return y;
    }
    let per = n.div_ceil(threads);
    let parts: Vec<(usize, usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let (j0, j1) = ((t * per).min(n), ((t + 1) * per).min(n));
                    let mut out = vec![0_f32; rows * (j1 - j0)];
                    project_range(w, cols, j0, j1, x, rows, &mut out, avx2);
                    (j0, j1, out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a projection thread panicked"))
            .collect()
    });
    for (j0, j1, out) in parts {
        for r in 0..rows {
            y[r * n + j0..r * n + j1].copy_from_slice(&out[r * (j1 - j0)..(r + 1) * (j1 - j0)]);
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }
    fn bf16s(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    }

    #[test]
    fn the_plain_and_the_avx2_kernels_give_the_same_bits() {
        for len in [32, 64, 96, 2688] {
            let row = bf16s(&noise(len, len as u64));
            let x = noise(len, len as u64 + 1);
            assert_eq!(
                dot(&row, &x, false).to_bits(),
                dot(&row, &x, has_avx2()).to_bits(),
                "dot of {len}"
            );
        }
        for n in [8, 24, 2688, 21] {
            let row = bf16s(&noise(n, n as u64 + 3));
            for a in [0., 0.5, -3.25] {
                let mut p = noise(n, 5);
                let mut q = p.clone();
                axpy(&mut p, &row, a, false);
                axpy(&mut q, &row, a, has_avx2());
                assert!(
                    p.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "axpy of {n} by {a}"
                );
            }
        }
    }

    #[test]
    fn dot_products_of_one_to_four_rows_together_give_the_bits_of_each_dot_alone() {
        for len in [32, 64, 96, 2688] {
            let rows: Vec<Vec<u16>> = (0..4)
                .map(|k| bf16s(&noise(len, (len * 7 + k) as u64)))
                .collect();
            let refs: Vec<&[u16]> = rows.iter().map(|r| r.as_slice()).collect();
            let x = noise(len, len as u64 + 9);
            for take in 1..=4usize {
                for avx2 in [false, has_avx2()] {
                    let mut got = vec![f32::NAN; take];
                    dot_block(&refs[..take], &x, avx2, &mut got);
                    for k in 0..take {
                        assert_eq!(
                            got[k].to_bits(),
                            dot(refs[k], &x, false).to_bits(),
                            "{take} rows of {len}, avx2 {avx2}, row {k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn several_rows_in_one_pass_give_the_bits_of_the_axpy_calls_one_after_the_other() {
        // One to seven rows (seven: a block of four and a block of three), lengths with and without a tail of fewer than eight, the plain bodies and AVX2, weights and factors of both signs and zero.
        for n in [8, 21, 24, 2688] {
            for m in 1..=7usize {
                let rows: Vec<Vec<u16>> = (0..m)
                    .map(|k| bf16s(&noise(n, (n * 10 + k) as u64)))
                    .collect();
                let refs: Vec<&[u16]> = rows.iter().map(|r| r.as_slice()).collect();
                let a: Vec<f32> = (0..m)
                    .map(|k| [0.5, -3.25, 0., 1.75, -0.125, 2., 0.3][k])
                    .collect();
                for avx2 in [false, has_avx2()] {
                    let mut want = noise(n, 5);
                    for k in 0..m {
                        axpy(&mut want, refs[k], a[k], avx2);
                    }
                    let mut got = noise(n, 5);
                    axpy_multi(&mut got, &refs, &a, avx2);
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{m} rows of {n}, avx2 {avx2}"
                    );
                }
            }
        }
        // No rows: nothing changes.
        let mut y = noise(16, 1);
        let before = y.clone();
        axpy_multi(&mut y, &[], &[], has_avx2());
        assert_eq!(y, before);
    }

    #[test]
    fn the_projection_does_not_depend_on_the_split_among_threads() {
        let (cols, n, rows) = (96, 37, 3);
        let w = bf16s(&noise(cols * n, 7));
        let x = noise(rows * cols, 8);
        let one = project(&w, cols, n, &x, rows, 1);
        for threads in [2, 4, 7] {
            let many = project(&w, cols, n, &x, rows, threads);
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads"
            );
        }
        // and each value is the dot product of its row
        for r in 0..rows {
            for j in 0..n {
                let want = dot(
                    &w[j * cols..(j + 1) * cols],
                    &x[r * cols..(r + 1) * cols],
                    false,
                );
                assert_eq!(one[r * n + j].to_bits(), want.to_bits());
            }
        }
    }

    /// Reading the weights ahead (on the pool threads, waiting or not) changes nothing a projection computes, hands one part to each worker but the first, and a job handed to a worker runs.
    #[test]
    fn reading_ahead_changes_nothing_and_a_detached_job_runs() {
        let (cols, n, rows) = (96, 37, 3);
        let w: std::sync::Arc<[u16]> = bf16s(&noise(cols * n, 7)).into();
        let x = noise(rows * cols, 8);
        let before = project_pooled(&w, cols, n, &x, rows, 4);
        for threads in [1, 2, 3, 4, 8] {
            prefetch_pooled(&w, cols, n, threads);
            let alive: std::sync::Arc<dyn Fn() -> bool + Send + Sync> =
                std::sync::Arc::new(|| true);
            let handed = prefetch_detached(&w, cols, n, threads, &alive);
            assert_eq!(
                handed,
                threads.clamp(1, crate::pool::max_parts()) - 1,
                "{threads} threads"
            );
        }
        let dead: std::sync::Arc<dyn Fn() -> bool + Send + Sync> = std::sync::Arc::new(|| false);
        assert_eq!(prefetch_detached(&w, cols, n, 4, &dead), 3);
        assert_eq!(
            part_zero_range(cols, n, 4),
            0..10 * cols,
            "part 0 of 37 rows in 4 parts is 10 rows"
        );
        assert_eq!(part_zero_range(cols, n, 1), 0..n * cols);
        let after = project_pooled(&w, cols, n, &x, rows, 4);
        assert!(
            before
                .iter()
                .zip(&after)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(crate::pool::run_on_worker(0, move || tx.send(7).unwrap()));
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap(),
            7
        );
        assert!(!crate::pool::run_on_worker(99, || {}));
    }

    /// The pooled projection runs at most `max_parts()` parts: asking for more threads (8, 16) must still give every value (a first version split the rows into `threads` ranges and ran four of them).
    #[test]
    fn the_pooled_projection_gives_every_value_for_any_number_of_threads() {
        let (cols, n, rows) = (96, 37, 3);
        let w: std::sync::Arc<[u16]> = bf16s(&noise(cols * n, 7)).into();
        let x = noise(rows * cols, 8);
        let one = project(&w, cols, n, &x, rows, 1);
        for threads in [1, 2, 3, 4, 5, 8, 16] {
            let many = project_pooled(&w, cols, n, &x, rows, threads);
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads"
            );
        }
    }
}
