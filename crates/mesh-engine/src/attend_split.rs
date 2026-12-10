//! Attention over streams of positions (ADR 0100, PERF-173): the positions of a context are cut in blocks of `SPLIT_BLOCK`, block `b` belongs to stream `b % SPLIT_STREAMS`, and the
//! attention of a lane (token, head) is defined as
//!
//! 1. for each stream that holds positions up to the token: the scores against its positions (the chain `acc = acc + q[i] * k[i]`, nothing fused), the largest score `m_s`, the
//!    exponentials `exp(score - m_s)` (f64), their sum `Z_s` in the order of the positions, the probabilities `(exp / Z_s) as f32` and the context `O_s` (the values added in the order of
//!    the positions, in f32): this is `attend_group`'s computation over the stream's positions alone;
//! 2. the merge, in the order of the streams: `m` the largest of the `m_s`, `w_s = Z_s * exp(m_s - m)` (f64), `W = sum w_s`, `c_s = (w_s / W) as f32`, and the context is `sum c_s * O_s` added in
//!    the order of the streams (f32, a multiplication and then an addition).
//!
//! The definition does not depend on who computes a stream: the four owners that share a key/value head can each hold the blocks of one stream, compute its triple `(m_s, Z_s, O_s)` for
//! the query heads of the whole group, and send the triples to wherever the merge is done; the context is the same bit for bit as one node computing all four streams
//! (`attend_streams_exact`). With one stream only (a context of at most `SPLIT_BLOCK` positions) `c_s` is exactly 1 and the context is `attend_group`'s, bit for bit; beyond that it
//! differs from the single-stream softmax by rounding only (the tests bound it). The cost of a stream is that of its own positions, a quarter of the context's.
use crate::attend_group::{ROWS_TOGETHER, Scratch, attend_rows_core, piece};
use crate::{AttentionConfig, EngineError, Result, Tensor, add, vector_with};

/// Positions in a block: a block belongs to one stream.
pub(crate) const SPLIT_BLOCK: usize = 256;
/// Streams, one per owner that shares a key/value head in the ring of ADR 0100 (32 query heads over 16 owners of two heads, four owners to a key/value head).
pub(crate) const SPLIT_STREAMS: usize = 4;

/// The stream that holds `position`.
pub(crate) fn stream_of(position: usize) -> usize {
    (position / SPLIT_BLOCK) % SPLIT_STREAMS
}
/// How many positions of `stream` there are among the positions `0..end`.
pub(crate) fn stream_count(stream: usize, end: usize) -> usize {
    let cycle = SPLIT_STREAMS * SPLIT_BLOCK;
    (end / cycle) * SPLIT_BLOCK
        + (end % cycle)
            .saturating_sub(stream * SPLIT_BLOCK)
            .min(SPLIT_BLOCK)
}
/// The position of the `i`-th position of `stream`.
pub(crate) fn stream_position(stream: usize, i: usize) -> usize {
    ((i / SPLIT_BLOCK) * SPLIT_STREAMS + stream) * SPLIT_BLOCK + i % SPLIT_BLOCK
}

/// What one stream gives for the lanes of a call: per lane the largest score and the sum of the exponentials (f64) of the stream's softmax, and the stream's context (`dim` values a
/// lane). A stream with no position up to a token gives that lane a sum of zero.
pub(crate) struct StreamPartial {
    pub(crate) max: Vec<f32>,
    pub(crate) sum: Vec<f64>,
    pub(crate) out: Vec<f32>,
}
impl StreamPartial {
    pub(crate) fn new(lanes: usize, dim: usize) -> Result<Self> {
        Ok(Self {
            max: vector_with(lanes, || f32::NEG_INFINITY)?,
            sum: {
                let mut v = Vec::new();
                v.try_reserve_exact(lanes)
                    .map_err(|_| EngineError::AllocationFailed)?;
                v.resize(lanes, 0.);
                v
            },
            out: vector_with(crate::mul(lanes, dim)?, || 0.)?,
        })
    }
}

/// The triple of one stream for the `rows` consecutive tokens starting at position `prefix`, for `GH` query heads that share a key/value head (`queries` laid out as for
/// `attend_group_rows`). `key(position)` and `value(position)` take the position in the whole context; only the positions of `stream` are read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_stream_partial<'a, const GH: usize>(
    queries: &[f32],
    rows: usize,
    dim: usize,
    prefix: usize,
    stream: usize,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
    partial: &mut StreamPartial,
) -> Result<()> {
    let mut counts = [0_usize; ROWS_TOGETHER];
    for (t, count) in counts[..rows].iter_mut().enumerate() {
        *count = stream_count(stream, prefix + t + 1);
    }
    let dense = stream_count(stream, prefix);
    let lanes = rows * GH;
    partial.out[..lanes * dim].fill(0.);
    if rows == 1 {
        // One row (a decode step) leaves most lanes of the rows kernel empty: the heads go through the cache together, as `attend_group` does, over the stream's positions.
        if counts[0] == 0 {
            partial.max[..GH].fill(f32::NEG_INFINITY);
            partial.sum[..GH].fill(0.);
            return Ok(());
        }
        return crate::attend_group::attend_group_with::<GH>(
            queries,
            dim,
            counts[0] - 1,
            |i| key(stream_position(stream, i)),
            |i| value(stream_position(stream, i)),
            scratch,
            &mut partial.out[..GH * dim],
            Some((&mut partial.max[..GH], &mut partial.sum[..GH])),
        );
    }
    attend_rows_core::<GH>(
        queries,
        dim,
        dense,
        &counts[..rows],
        |i| key(stream_position(stream, i)),
        |i| value(stream_position(stream, i)),
        scratch,
        &mut partial.out[..lanes * dim],
        Some((&mut partial.max[..lanes], &mut partial.sum[..lanes])),
    )
}

/// The context of `lanes` lanes from the triples of the streams (`parts[s]` is stream `s`), merged in the order of the streams as described above; `out` has `lanes * dim` values.
pub(crate) fn merge_partials(parts: &[&StreamPartial], lanes: usize, dim: usize, out: &mut [f32]) {
    debug_assert!(parts.len() <= SPLIT_STREAMS);
    for lane in 0..lanes {
        let mut largest = f32::NEG_INFINITY;
        for part in parts {
            if part.sum[lane] > 0. {
                largest = largest.max(part.max[lane]);
            }
        }
        let mut weights = [0_f64; SPLIT_STREAMS];
        let mut total = 0_f64;
        for (s, part) in parts.iter().enumerate() {
            if part.sum[lane] > 0. {
                weights[s] =
                    part.sum[lane] * (f64::from(part.max[lane]) - f64::from(largest)).exp();
                total += weights[s];
            }
        }
        let context = &mut out[lane * dim..(lane + 1) * dim];
        context.fill(0.);
        if total > 0. {
            for (s, part) in parts.iter().enumerate() {
                if weights[s] > 0. {
                    let c = (weights[s] / total) as f32;
                    for (d, x) in context.iter_mut().enumerate() {
                        *x += c * part.out[lane * dim + d];
                    }
                }
            }
        }
    }
}

/// `attend_exact`'s job with the attention defined by streams: all four streams computed here and merged. `rows(position)` gives the key and value rows of the whole context
/// (`prefix` cached positions, then the tokens of the chunk). The context is the same bit for bit however the rows are grouped, and whoever computes the streams.
pub(crate) fn attend_streams_exact<'a>(
    q: &Tensor,
    config: AttentionConfig,
    prefix: usize,
    rows: impl Fn(usize) -> (&'a [f32], &'a [f32]),
) -> Result<Tensor> {
    let dim = q.cols / config.query_heads;
    let group = config.query_heads / config.kv_heads;
    let mut context = Tensor::new(q.rows, q.cols, vector_with(q.data.len(), || 0.)?)?;
    let positions = stream_count(0, add(prefix, q.rows)?);
    let mut scratch = Scratch::new_rows(positions.max(1), dim, group, q.rows)?;
    let batch = ROWS_TOGETHER.min(q.rows) * 8 * dim;
    let mut gathered = vector_with(batch, || 0.)?;
    let mut produced = vector_with(batch, || 0.)?;
    let lanes_max = ROWS_TOGETHER.min(q.rows) * 8;
    let mut parts: Vec<StreamPartial> = (0..SPLIT_STREAMS)
        .map(|_| StreamPartial::new(lanes_max, dim))
        .collect::<Result<_>>()?;
    for kv_head in 0..config.kv_heads {
        let kv_range = kv_head * dim..(kv_head + 1) * dim;
        let key = |past: usize| &rows(past).0[kv_range.clone()];
        let value = |past: usize| &rows(past).1[kv_range.clone()];
        let mut first = 0;
        while first < group {
            let width = piece(group - first);
            let mut r0 = 0;
            while r0 < q.rows {
                let rb = ROWS_TOGETHER.min(q.rows - r0);
                let used = rb * width * dim;
                for t in 0..rb {
                    let start = (r0 + t) * q.cols + (kv_head * group + first) * dim;
                    gathered[t * width * dim..(t + 1) * width * dim]
                        .copy_from_slice(&q.data[start..start + width * dim]);
                }
                for (stream, part) in parts.iter_mut().enumerate() {
                    macro_rules! run {
                        ($gh:literal) => {
                            attend_stream_partial::<$gh>(
                                &gathered[..used],
                                rb,
                                dim,
                                prefix + r0,
                                stream,
                                key,
                                value,
                                &mut scratch,
                                part,
                            )?
                        };
                    }
                    match width {
                        8 => run!(8),
                        4 => run!(4),
                        2 => run!(2),
                        _ => run!(1),
                    }
                }
                let refs: Vec<&StreamPartial> = parts.iter().collect();
                merge_partials(&refs, rb * width, dim, &mut produced[..used]);
                for t in 0..rb {
                    let start = (r0 + t) * q.cols + (kv_head * group + first) * dim;
                    context.data[start..start + width * dim]
                        .copy_from_slice(&produced[t * width * dim..(t + 1) * width * dim]);
                }
                r0 += rb;
            }
            first += width;
        }
    }
    crate::finite(&context.data, "attention context")?;
    Ok(context)
}

#[cfg(test)]
#[path = "attend_split_tests.rs"]
mod tests;
