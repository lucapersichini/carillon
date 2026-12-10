//! The attention of the query heads that share a key/value head, computed together (ADR 0100, after the independent study of the ceiling; measured in
//! `examples/attend-group-bench.rs` and `docs/benchmarks/context-cost.md`). `attend_exact` handled one query head at a time: the eight heads of a Qwen3-30B-A3B
//! group each read the same key and value rows again, and the scores of eight positions were gathered from eight rows. Here the `GH` heads of a group go through the
//! cache once:
//!
//! - the scores: for one position the `GH` heads advance together, `acc[h] = acc[h] + q[h][i] * k[i]` in the order of `i`, as `dot_reference` does for each of them (a
//!   multiplication and then an addition of the same two numbers, nothing fused), several positions at once so that the chains overlap;
//! - the exponentials and their sum are the ones of `attend_exact` (an f64 `exp` each, summed in the order of the positions), and the probability of a position is
//!   `(exp / sum) as f32`, as there;
//! - the weighted values: for each position in order the value row is added to the `GH` outputs, `out[h][d] = out[h][d] + p[h] * v[d]`.
//!
//! Every result is therefore the same bit for bit as `attend_exact`'s and `attend_reference`'s (`prefill_tests`). Only the order of the loops changes. The bodies are
//! compiled twice, plainly and with AVX2 (no FMA: a fused multiply-add rounds once and would change the bits), and the second is used when the CPU has it.
use crate::{EngineError, Result, finite};

/// The heads taken together in one piece when `group` query heads share a key/value head: a group is cut into pieces of 8, 4 and 2 heads and a rest of one.
pub(crate) fn piece(group: usize) -> usize {
    match group {
        8.. => 8,
        4..=7 => 4,
        2..=3 => 2,
        _ => 1,
    }
}
/// The rows of a chunk taken together by `attend_group_rows`, at most (a longer chunk goes through in sub-batches of this many rows).
pub(crate) const ROWS_TOGETHER: usize = 8;

/// Whether `attend_exact` takes the rows of a chunk of `rows` tokens together for a piece of `width` heads: a piece of two or four heads leaves most of the eight lanes of a vector
/// empty when the rows go one after the other, and the rows fill them; a piece of eight heads already fills them and keeps `attend_group`.
pub(crate) fn rows_pay(width: usize, rows: usize) -> bool {
    rows >= 2 && (width == 2 || width == 4)
}
/// The lanes the scores of a call keep: for each piece of the group the heads of the piece (one row at a time), or the rows of a sub-batch times the heads of the piece when the rows
/// go together; the widest of them.
fn lanes_for(group: usize, rows: usize) -> usize {
    let (mut left, mut widest) = (group, 1);
    while left > 0 {
        let width = piece(left);
        widest = widest.max(if rows_pay(width, rows) {
            rows.min(ROWS_TOGETHER) * width
        } else {
            width
        });
        left -= width;
    }
    widest
}
/// What a call keeps besides its inputs and outputs, in `f32` for each position of the context: the scores and the probabilities of the widest piece (of every row of a sub-batch
/// when `rows` tokens go together) and the exponentials of one head (an `f64`, two `f32`).
pub(crate) fn scratch_f32_per_position(group: usize, rows: usize) -> usize {
    2 * lanes_for(group, rows) + 2
}

/// The scratch of one `attend_exact`: scores and probabilities of the widest piece, the exponentials of one head and the transposed queries of a piece.
pub(crate) struct Scratch {
    pub(crate) scores: Vec<f32>,
    probabilities: Vec<f32>,
    pub(crate) exps: Vec<f64>,
    queries: Vec<f32>,
}
impl Scratch {
    pub(crate) fn new(positions: usize, dim: usize, group: usize, rows: usize) -> Result<Self> {
        Self::with_lanes(positions, dim, lanes_for(group, rows))
    }
    /// A scratch for `attend_rows_core` over every piece of the group, whatever its width (the rows of a sub-batch times the heads of the widest piece).
    pub(crate) fn new_rows(
        positions: usize,
        dim: usize,
        group: usize,
        rows: usize,
    ) -> Result<Self> {
        Self::with_lanes(positions, dim, rows.min(ROWS_TOGETHER) * piece(group))
    }
    fn with_lanes(positions: usize, dim: usize, widest: usize) -> Result<Self> {
        let floats = |len: usize| -> Result<Vec<f32>> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| EngineError::AllocationFailed)?;
            v.resize(len, 0.);
            Ok(v)
        };
        let mut exps = Vec::new();
        exps.try_reserve_exact(positions)
            .map_err(|_| EngineError::AllocationFailed)?;
        exps.resize(positions, 0.);
        Ok(Self {
            scores: floats(crate::mul(positions, widest)?)?,
            probabilities: floats(crate::mul(positions, widest)?)?,
            exps,
            // the transposed queries are padded to a whole number of lane groups of eight
            queries: floats(crate::mul(dim, widest.div_ceil(8) * 8)?)?,
        })
    }
}

/// `acc[h] += q[h][i] * k[i]` for `GH` heads over `P` positions at once; `scores[h * n + position]` gets `acc[h] * scale`.
#[inline(always)]
fn scores_body<'a, const GH: usize, const P: usize>(
    queries: &[f32],
    dim: usize,
    key: impl Fn(usize) -> &'a [f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let mut position = 0;
    while position + P <= n {
        let rows: [&[f32]; P] = std::array::from_fn(|p| &key(position + p)[..dim]);
        let mut acc = [[0_f32; GH]; P];
        for i in 0..dim {
            let q: [f32; GH] = queries[i * GH..(i + 1) * GH].try_into().unwrap();
            for p in 0..P {
                let k = rows[p][i];
                for h in 0..GH {
                    acc[p][h] += q[h] * k;
                }
            }
        }
        for p in 0..P {
            for h in 0..GH {
                scores[h * n + position + p] = acc[p][h] * scale;
            }
        }
        position += P;
    }
    while position < n {
        let row = &key(position)[..dim];
        let mut acc = [0_f32; GH];
        for i in 0..dim {
            let q: [f32; GH] = queries[i * GH..(i + 1) * GH].try_into().unwrap();
            for h in 0..GH {
                acc[h] += q[h] * row[i];
            }
        }
        for h in 0..GH {
            scores[h * n + position] = acc[h] * scale;
        }
        position += 1;
    }
}
/// `out[h][d] += p[h] * v[d]` for each position in order.
#[inline(always)]
fn values_body<'a, const GH: usize>(
    probabilities: &[f32],
    dim: usize,
    value: impl Fn(usize) -> &'a [f32],
    n: usize,
    out: &mut [f32],
) {
    for position in 0..n {
        let row = &value(position)[..dim];
        for h in 0..GH {
            let p = probabilities[h * n + position];
            for (total, x) in out[h * dim..(h + 1) * dim].iter_mut().zip(row) {
                *total += p * x;
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scores_avx2<'a, const GH: usize, const P: usize>(
    queries: &[f32],
    dim: usize,
    key: impl Fn(usize) -> &'a [f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    scores_body::<GH, P>(queries, dim, key, n, scale, scores)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn values_avx2<'a, const GH: usize>(
    probabilities: &[f32],
    dim: usize,
    value: impl Fn(usize) -> &'a [f32],
    n: usize,
    out: &mut [f32],
) {
    values_body::<GH>(probabilities, dim, value, n, out)
}
#[cfg(test)]
thread_local! {
    static PLAIN_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests set this to run the plain bodies on a CPU that has AVX2 (both must give the same bits).
#[cfg(test)]
pub(crate) static FORCE_PLAIN: crate::rowkernels::ThreadFlag =
    crate::rowkernels::ThreadFlag(&PLAIN_HERE);
fn has_avx2() -> bool {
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

/// The scores of every lane (row `t`, head `h` of a piece: lane `t * GH + h`) against the positions `0..prefix`, which every row of the sub-batch sees; `qt[i * lw + lane]` is the
/// transposed query (`lw` a multiple of eight, the lanes past `lanes` zero), `scores[lane * stride + position]`. The positions go by in blocks of `P`; each block of keys is read once
/// for all the lane groups of eight. Each lane is the chain `acc = acc + q[i] * k[i]` in the order of `i`, as `dot_reference` computes it.
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn rows_scores_body<'a, const P: usize>(
    qt: &[f32],
    lw: usize,
    lanes: usize,
    dim: usize,
    key: impl Fn(usize) -> &'a [f32],
    prefix: usize,
    scale: f32,
    scores: &mut [f32],
    stride: usize,
) {
    let mut position = 0;
    while position + P <= prefix {
        let krows: [&[f32]; P] = std::array::from_fn(|p| &key(position + p)[..dim]);
        for lg in 0..lw / 8 {
            let mut acc = [[0_f32; 8]; P];
            for i in 0..dim {
                let q8: [f32; 8] = qt[i * lw + lg * 8..i * lw + lg * 8 + 8].try_into().unwrap();
                for p in 0..P {
                    let k = krows[p][i];
                    for j in 0..8 {
                        acc[p][j] += q8[j] * k;
                    }
                }
            }
            for j in 0..8 {
                let lane = lg * 8 + j;
                if lane < lanes {
                    for p in 0..P {
                        scores[lane * stride + position + p] = acc[p][j] * scale;
                    }
                }
            }
        }
        position += P;
    }
    while position < prefix {
        let krow = &key(position)[..dim];
        for lg in 0..lw / 8 {
            let mut acc = [0_f32; 8];
            for i in 0..dim {
                let q8: [f32; 8] = qt[i * lw + lg * 8..i * lw + lg * 8 + 8].try_into().unwrap();
                for j in 0..8 {
                    acc[j] += q8[j] * krow[i];
                }
            }
            for j in 0..8 {
                let lane = lg * 8 + j;
                if lane < lanes {
                    scores[lane * stride + position] = acc[j] * scale;
                }
            }
        }
        position += 1;
    }
}
/// `out[lane][d] += p[lane][position] * v[position][d]`, the positions in order, for the lanes that see the position (row `t` sees the first `counts[t]` positions; `counts` ascends).
#[inline(always)]
fn rows_values_body<'a, const GH: usize>(
    probabilities: &[f32],
    stride: usize,
    dim: usize,
    value: impl Fn(usize) -> &'a [f32],
    counts: &[usize],
    out: &mut [f32],
) {
    let rows = counts.len();
    for position in 0..stride {
        let row = &value(position)[..dim];
        for t in counts.partition_point(|&c| c <= position)..rows {
            for h in 0..GH {
                let lane = t * GH + h;
                let p = probabilities[lane * stride + position];
                for (total, x) in out[lane * dim..(lane + 1) * dim].iter_mut().zip(row) {
                    *total += p * x;
                }
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_scores_avx2<'a, const P: usize>(
    qt: &[f32],
    lw: usize,
    lanes: usize,
    dim: usize,
    key: impl Fn(usize) -> &'a [f32],
    dense: usize,
    scale: f32,
    scores: &mut [f32],
    stride: usize,
) {
    rows_scores_body::<P>(qt, lw, lanes, dim, key, dense, scale, scores, stride)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rows_values_avx2<'a, const GH: usize>(
    probabilities: &[f32],
    stride: usize,
    dim: usize,
    value: impl Fn(usize) -> &'a [f32],
    counts: &[usize],
    out: &mut [f32],
) {
    rows_values_body::<GH>(probabilities, stride, dim, value, counts, out)
}

/// The context of consecutive tokens (at most `ROWS_TOGETHER`), for `GH` query heads that share a key/value head: the first token is at position `prefix`, and token `t`
/// attends to the positions `0..=prefix + t`. `queries` holds the tokens one after the other, each with its `GH` heads one after the other (`dim` values each); the context is added to
/// `out` (same layout, zero on entry). Every lane (token, head) is the computation `attend_group` does for that token alone, in the same order of operations, so every result is the
/// same bit for bit; what changes is that the vectors of the scores are filled by the tokens (for `GH` of 2 or 4) and that a key row is read once for all the tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_group_rows<'a, const GH: usize>(
    queries: &[f32],
    rows: usize,
    dim: usize,
    prefix: usize,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
    out: &mut [f32],
) -> Result<()> {
    let mut counts = [0_usize; ROWS_TOGETHER];
    for (t, count) in counts[..rows].iter_mut().enumerate() {
        *count = prefix + t + 1;
    }
    attend_rows_core::<GH>(
        queries,
        dim,
        prefix,
        &counts[..rows],
        key,
        value,
        scratch,
        out,
        None,
    )
}

/// The general form of `attend_group_rows`: row `t` attends to the first `counts[t]` positions (`counts` ascends and every count is at least `dense`); the first `dense` positions are seen
/// by every row. `stats`, when given, receives for every lane (`t * GH + h`) the largest score and the sum of the exponentials (an f64) of the lane's softmax: with no position
/// at all (`counts[t]` of zero) a lane has the largest score minus infinity, a sum of zero and a context of zeros. The probability of a position is `exp / sum` of that lane (`as f32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_rows_core<'a, const GH: usize>(
    queries: &[f32],
    dim: usize,
    dense: usize,
    counts: &[usize],
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
    out: &mut [f32],
    mut stats: Option<(&mut [f32], &mut [f64])>,
) -> Result<()> {
    let rows = counts.len();
    let lanes = rows * GH;
    let lw = lanes.div_ceil(8) * 8;
    let stride = counts[rows - 1];
    let scale = (dim as f32).sqrt().recip();
    if stride > 0 {
        let qt = &mut scratch.queries[..dim * lw];
        qt.fill(0.);
        for lane in 0..lanes {
            for i in 0..dim {
                qt[i * lw + lane] = queries[lane * dim + i];
            }
        }
        let scores = &mut scratch.scores[..lanes * stride];
        let avx2 = has_avx2();
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: the CPU has AVX2 (checked just above).
            unsafe {
                rows_scores_avx2::<8>(qt, lw, lanes, dim, &key, dense, scale, scores, stride)
            };
        } else {
            rows_scores_body::<4>(qt, lw, lanes, dim, &key, dense, scale, scores, stride);
        }
        #[cfg(not(target_arch = "x86_64"))]
        rows_scores_body::<4>(qt, lw, lanes, dim, &key, dense, scale, scores, stride);
        // The positions that only some of the rows see (the tokens themselves): one chain each, as `dot_reference` does.
        for (t, &count) in counts.iter().enumerate() {
            for position in dense..count {
                let k = &key(position)[..dim];
                for h in 0..GH {
                    let lane = t * GH + h;
                    let q = &queries[lane * dim..(lane + 1) * dim];
                    let mut acc = 0_f32;
                    for i in 0..dim {
                        acc += q[i] * k[i];
                    }
                    scores[lane * stride + position] = acc * scale;
                }
            }
        }
    }
    for (t, &n) in counts.iter().enumerate() {
        for h in 0..GH {
            let lane = t * GH + h;
            if n == 0 {
                if let Some((max, sum)) = stats.as_mut() {
                    max[lane] = f32::NEG_INFINITY;
                    sum[lane] = 0.;
                }
                continue;
            }
            let row = &scratch.scores[lane * stride..lane * stride + n];
            finite(row, "attention scores")?;
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps = &mut scratch.exps[..n];
            for (exp, score) in exps.iter_mut().zip(row) {
                *exp = (f64::from(*score) - f64::from(max)).exp();
            }
            let sum: f64 = exps.iter().sum();
            for (probability, exp) in scratch.probabilities[lane * stride..lane * stride + n]
                .iter_mut()
                .zip(exps.iter())
            {
                *probability = (exp / sum) as f32;
            }
            if let Some((maxes, sums)) = stats.as_mut() {
                maxes[lane] = max;
                sums[lane] = sum;
            }
        }
    }
    if stride > 0 {
        let probabilities = &scratch.probabilities[..lanes * stride];
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the CPU has AVX2 (checked just above).
            unsafe { rows_values_avx2::<GH>(probabilities, stride, dim, &value, counts, out) };
        } else {
            rows_values_body::<GH>(probabilities, stride, dim, &value, counts, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        rows_values_body::<GH>(probabilities, stride, dim, &value, counts, out);
    }
    Ok(())
}

/// The context of `GH` query heads that share a key/value head, for a query at position `end` (attending to the positions `0..=end`). `queries` holds the heads one after the
/// other (`dim` values each); `key(position)` and `value(position)` are the `dim` values of the key/value head at a position; the context is added to `out` (`GH * dim`
/// values, zero on entry).
pub(crate) fn attend_group<'a, const GH: usize>(
    queries: &[f32],
    dim: usize,
    end: usize,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
    out: &mut [f32],
) -> Result<()> {
    attend_group_with::<GH>(queries, dim, end, key, value, scratch, out, None)
}
/// `attend_group`, and `stats`, when given, receives for each head the largest score and the sum of the exponentials (an f64) of its softmax (the pieces of `attend_streams`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_group_with<'a, const GH: usize>(
    queries: &[f32],
    dim: usize,
    end: usize,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
    out: &mut [f32],
    mut stats: Option<(&mut [f32], &mut [f64])>,
) -> Result<()> {
    let n = end + 1;
    let scale = (dim as f32).sqrt().recip();
    let transposed = &mut scratch.queries[..GH * dim];
    for h in 0..GH {
        for i in 0..dim {
            transposed[i * GH + h] = queries[h * dim + i];
        }
    }
    let scores = &mut scratch.scores[..GH * n];
    let avx2 = has_avx2();
    #[cfg(target_arch = "x86_64")]
    if avx2 && GH == 8 {
        // SAFETY: the CPU has AVX2 (checked just above).
        unsafe { scores_avx2::<GH, 8>(transposed, dim, &key, n, scale, scores) };
    } else {
        scores_body::<GH, 4>(transposed, dim, &key, n, scale, scores);
    }
    #[cfg(not(target_arch = "x86_64"))]
    scores_body::<GH, 4>(transposed, dim, &key, n, scale, scores);
    finite(scores, "attention scores")?;
    for h in 0..GH {
        let row = &scores[h * n..(h + 1) * n];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps = &mut scratch.exps[..n];
        for (exp, score) in exps.iter_mut().zip(row) {
            *exp = (f64::from(*score) - f64::from(max)).exp();
        }
        let sum: f64 = exps.iter().sum();
        for (probability, exp) in scratch.probabilities[h * n..(h + 1) * n]
            .iter_mut()
            .zip(exps.iter())
        {
            *probability = (exp / sum) as f32;
        }
        if let Some((maxes, sums)) = stats.as_mut() {
            maxes[h] = max;
            sums[h] = sum;
        }
    }
    let probabilities = &scratch.probabilities[..GH * n];
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: as above.
        unsafe { values_avx2::<GH>(probabilities, dim, &value, n, out) };
    } else {
        values_body::<GH>(probabilities, dim, &value, n, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    values_body::<GH>(probabilities, dim, &value, n, out);
    Ok(())
}
