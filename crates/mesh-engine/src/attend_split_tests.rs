// The oracles index the arrays the way the definition does (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use super::*;
use crate::dot_reference;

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
fn bit_words(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn config(heads: usize, kv: usize) -> AttentionConfig {
    AttentionConfig {
        query_heads: heads,
        kv_heads: kv,
        rope_theta: 10000.,
        max_positions: 1 << 20,
    }
}

/// The definition of the module header, one lane at a time and with nothing shared with the kernels: the oracle.
fn definition(
    q: &[f32],
    heads: usize,
    kv: usize,
    dim: usize,
    prefix: usize,
    tokens: usize,
    keys: &[f32],
    values: &[f32],
) -> Vec<f32> {
    let (cols, kv_cols, group) = (heads * dim, kv * dim, heads / kv);
    let scale = (dim as f32).sqrt().recip();
    let mut out = vec![0_f32; tokens * cols];
    for token in 0..tokens {
        let end = prefix + token;
        for head in 0..heads {
            let g = head / group;
            let query = &q[token * cols + head * dim..token * cols + (head + 1) * dim];
            let mut parts: Vec<(f32, f64, Vec<f32>)> = Vec::new();
            for stream in 0..SPLIT_STREAMS {
                let positions: Vec<usize> = (0..=end).filter(|&p| stream_of(p) == stream).collect();
                if positions.is_empty() {
                    parts.push((f32::NEG_INFINITY, 0., vec![0.; dim]));
                    continue;
                }
                let scores: Vec<f32> = positions
                    .iter()
                    .map(|&p| dot_reference(query, &keys[p * kv_cols + g * dim..][..dim]) * scale)
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f64> = scores
                    .iter()
                    .map(|&s| (f64::from(s) - f64::from(max)).exp())
                    .collect();
                let sum: f64 = exps.iter().sum();
                let mut context = vec![0_f32; dim];
                for (i, &p) in positions.iter().enumerate() {
                    let probability = (exps[i] / sum) as f32;
                    for d in 0..dim {
                        context[d] += probability * values[p * kv_cols + g * dim + d];
                    }
                }
                parts.push((max, sum, context));
            }
            let largest = parts
                .iter()
                .filter(|p| p.1 > 0.)
                .map(|p| p.0)
                .fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f64> = parts
                .iter()
                .map(|p| {
                    if p.1 > 0. {
                        p.1 * (f64::from(p.0) - f64::from(largest)).exp()
                    } else {
                        0.
                    }
                })
                .collect();
            let total: f64 = weights.iter().sum();
            let context = &mut out[token * cols + head * dim..token * cols + (head + 1) * dim];
            for (s, part) in parts.iter().enumerate() {
                if weights[s] > 0. {
                    let c = (weights[s] / total) as f32;
                    for d in 0..dim {
                        context[d] += c * part.2[d];
                    }
                }
            }
        }
    }
    out
}
/// The ordinary softmax over all the positions, in the arithmetic of `attend_reference`.
fn plain(
    q: &[f32],
    heads: usize,
    kv: usize,
    dim: usize,
    prefix: usize,
    tokens: usize,
    keys: &[f32],
    values: &[f32],
) -> Vec<f32> {
    let (cols, kv_cols, group) = (heads * dim, kv * dim, heads / kv);
    let scale = (dim as f32).sqrt().recip();
    let mut out = vec![0_f32; tokens * cols];
    for token in 0..tokens {
        let end = prefix + token;
        for head in 0..heads {
            let g = head / group;
            let query = &q[token * cols + head * dim..token * cols + (head + 1) * dim];
            let scores: Vec<f32> = (0..=end)
                .map(|p| dot_reference(query, &keys[p * kv_cols + g * dim..][..dim]) * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = scores
                .iter()
                .map(|s| (f64::from(*s) - f64::from(max)).exp())
                .sum();
            for (p, s) in scores.iter().enumerate() {
                let probability = ((f64::from(*s) - f64::from(max)).exp() / sum) as f32;
                for d in 0..dim {
                    out[token * cols + head * dim + d] +=
                        probability * values[p * kv_cols + g * dim + d];
                }
            }
        }
    }
    out
}

struct Case {
    q: Tensor,
    keys: Vec<f32>,
    values: Vec<f32>,
    heads: usize,
    kv: usize,
    dim: usize,
    prefix: usize,
    tokens: usize,
}
fn case(heads: usize, kv: usize, dim: usize, prefix: usize, tokens: usize) -> Case {
    let seed = (heads * 1000 + prefix * 10 + tokens) as u64;
    let (cols, kv_cols) = (heads * dim, kv * dim);
    Case {
        q: Tensor::new(
            tokens,
            cols,
            noise(tokens * cols, seed).iter().map(|x| x * 3.).collect(),
        )
        .unwrap(),
        keys: noise((prefix + tokens) * kv_cols, seed + 1),
        values: noise((prefix + tokens) * kv_cols, seed + 2),
        heads,
        kv,
        dim,
        prefix,
        tokens,
    }
}

#[test]
fn the_stream_positions_are_consistent() {
    for end in [0, 1, 255, 256, 257, 511, 512, 1023, 1024, 1025, 2047, 5000] {
        let total: usize = (0..SPLIT_STREAMS).map(|s| stream_count(s, end)).sum();
        assert_eq!(
            total, end,
            "the streams partition the first {end} positions"
        );
    }
    for stream in 0..SPLIT_STREAMS {
        let mut last = None;
        for i in 0..3 * SPLIT_BLOCK * SPLIT_STREAMS {
            let position = stream_position(stream, i);
            assert_eq!(stream_of(position), stream);
            assert_eq!(stream_count(stream, position), i);
            assert!(last.is_none_or(|l| position > l));
            last = Some(position);
        }
    }
}

#[test]
fn the_streams_equal_their_definition_bit_for_bit() {
    // heads, kv heads, head width, positions cached, tokens: inside the first block, across the boundaries of the blocks and of the cycle of four, groups of 1, 2, 3, 4, 6, 8 and 12 heads, chunks that
    // leave a short last sub-batch.
    for (heads, kv, dim, prefix, tokens) in [
        (2, 1, 8, 0, 1),
        (2, 1, 8, 300, 1),
        (2, 1, 8, 255, 6),
        (4, 2, 8, 520, 9),
        (8, 2, 8, 1100, 3),
        (2, 1, 16, 1030, 17),
        (12, 2, 8, 700, 5),
        (3, 1, 4, 256, 2),
        (1, 1, 8, 600, 3),
        (8, 1, 8, 1023, 9),
        (16, 2, 8, 2050, 2),
    ] {
        let c = case(heads, kv, dim, prefix, tokens);
        let kv_cols = kv * dim;
        let rows = |past: usize| {
            (
                &c.keys[past * kv_cols..(past + 1) * kv_cols],
                &c.values[past * kv_cols..(past + 1) * kv_cols],
            )
        };
        let want = definition(
            &c.q.data, heads, kv, dim, prefix, tokens, &c.keys, &c.values,
        );
        let got = attend_streams_exact(&c.q, config(heads, kv), prefix, rows).unwrap();
        assert_eq!(
            bit_words(&got.data),
            bit_words(&want),
            "{heads} heads, {prefix} cached, {tokens} tokens"
        );
    }
}

#[test]
fn the_context_does_not_depend_on_how_the_rows_are_grouped_or_where_the_streams_run() {
    let (heads, kv, dim, prefix, tokens) = (2, 1, 8, 1100, 12);
    let c = case(heads, kv, dim, prefix, tokens);
    let kv_cols = kv * dim;
    let rows = |past: usize| {
        (
            &c.keys[past * kv_cols..(past + 1) * kv_cols],
            &c.values[past * kv_cols..(past + 1) * kv_cols],
        )
    };
    let all = attend_streams_exact(&c.q, config(heads, kv), prefix, rows).unwrap();
    // One token at a time.
    for t in 0..tokens {
        let q = Tensor::new(
            1,
            c.q.cols,
            c.q.data[t * c.q.cols..(t + 1) * c.q.cols].to_vec(),
        )
        .unwrap();
        let one = attend_streams_exact(&q, config(heads, kv), prefix + t, rows).unwrap();
        assert_eq!(
            bit_words(&one.data),
            bit_words(&all.data[t * c.q.cols..(t + 1) * c.q.cols]),
            "token {t} alone"
        );
    }
    // The streams computed apart, as four owners would, each from its own blocks only, and merged: the keys and values of the other streams are not even present.
    let lanes = tokens * heads;
    let mut parts = Vec::new();
    let mut scratch = Scratch::new_rows(prefix + tokens, dim, heads, tokens).unwrap();
    for stream in 0..SPLIT_STREAMS {
        let mut own_keys = vec![f32::NAN; (prefix + tokens) * kv_cols];
        let mut own_values = vec![f32::NAN; (prefix + tokens) * kv_cols];
        for p in (0..prefix + tokens).filter(|&p| stream_of(p) == stream) {
            own_keys[p * kv_cols..(p + 1) * kv_cols]
                .copy_from_slice(&c.keys[p * kv_cols..(p + 1) * kv_cols]);
            own_values[p * kv_cols..(p + 1) * kv_cols]
                .copy_from_slice(&c.values[p * kv_cols..(p + 1) * kv_cols]);
        }
        let mut part = StreamPartial::new(lanes, dim).unwrap();
        let (key, value) = (
            |p: usize| &own_keys[p * kv_cols..(p + 1) * kv_cols],
            |p: usize| &own_values[p * kv_cols..(p + 1) * kv_cols],
        );
        // two sub-batches, a different grouping from the call above
        let split = 5;
        let (a, b) = c.q.data.split_at(split * c.q.cols);
        let mut first = StreamPartial::new(split * heads, dim).unwrap();
        attend_stream_partial::<2>(
            a,
            split,
            dim,
            prefix,
            stream,
            key,
            value,
            &mut scratch,
            &mut first,
        )
        .unwrap();
        let mut second = StreamPartial::new((tokens - split) * heads, dim).unwrap();
        attend_stream_partial::<2>(
            b,
            tokens - split,
            dim,
            prefix + split,
            stream,
            key,
            value,
            &mut scratch,
            &mut second,
        )
        .unwrap();
        part.max[..split * heads].copy_from_slice(&first.max);
        part.sum[..split * heads].copy_from_slice(&first.sum);
        part.out[..split * heads * dim].copy_from_slice(&first.out);
        part.max[split * heads..].copy_from_slice(&second.max);
        part.sum[split * heads..].copy_from_slice(&second.sum);
        part.out[split * heads * dim..].copy_from_slice(&second.out);
        parts.push(part);
    }
    let refs: Vec<&StreamPartial> = parts.iter().collect();
    let mut merged = vec![0_f32; lanes * dim];
    merge_partials(&refs, lanes, dim, &mut merged);
    assert_eq!(bit_words(&merged), bit_words(&all.data));
}

#[test]
fn the_streams_agree_with_the_plain_softmax() {
    // Up to one block there is one stream and the bits are the plain softmax's; beyond it the two differ by rounding only.
    for (heads, kv, dim, prefix, tokens) in [
        (2, 1, 8, 0, 1),
        (2, 1, 8, 200, 5),
        (4, 2, 8, 250, 6),
        (2, 1, 8, 255, 1),
        (2, 1, 16, 600, 4),
        (8, 2, 8, 1500, 3),
        (2, 1, 8, 3000, 2),
    ] {
        let c = case(heads, kv, dim, prefix, tokens);
        let kv_cols = kv * dim;
        let rows = |past: usize| {
            (
                &c.keys[past * kv_cols..(past + 1) * kv_cols],
                &c.values[past * kv_cols..(past + 1) * kv_cols],
            )
        };
        let got = attend_streams_exact(&c.q, config(heads, kv), prefix, rows).unwrap();
        let want = plain(
            &c.q.data, heads, kv, dim, prefix, tokens, &c.keys, &c.values,
        );
        if prefix + tokens <= SPLIT_BLOCK {
            assert_eq!(
                bit_words(&got.data),
                bit_words(&want),
                "{prefix} cached, {tokens} tokens: one stream"
            );
        } else {
            let worst = got
                .data
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs() / (1. + b.abs()))
                .fold(0_f32, f32::max);
            assert!(worst < 2e-6, "{prefix} cached, {tokens} tokens: {worst}");
        }
        assert_eq!(c.tokens, tokens);
        assert_eq!(c.dim, dim);
    }
}

/// How much of the cost is left to one stream (what an owner computes) of the cost of all four (run with `--release --ignored --nocapture`).
#[test]
#[ignore = "timing, not a check"]
fn timing_of_one_stream_against_all_four() {
    use std::time::Instant;
    for (prefix, tokens) in [(4096, 6), (16384, 6), (16384, 1), (65536, 6)] {
        let c = case(2, 1, 128, prefix, tokens);
        let kv_cols = c.kv * c.dim;
        let rows = |past: usize| {
            (
                &c.keys[past * kv_cols..(past + 1) * kv_cols],
                &c.values[past * kv_cols..(past + 1) * kv_cols],
            )
        };
        let reps = (4.0e8 / (prefix as f64 * tokens as f64))
            .ceil()
            .clamp(2., 50.) as usize;
        let started = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(
                attend_streams_exact(&c.q, config(c.heads, c.kv), c.prefix, rows).unwrap(),
            );
        }
        let all = started.elapsed().as_secs_f64() / reps as f64;
        let mut scratch = Scratch::new_rows(prefix + tokens, c.dim, c.heads, tokens).unwrap();
        let mut part = StreamPartial::new(tokens * c.heads, c.dim).unwrap();
        let started = Instant::now();
        for _ in 0..reps {
            attend_stream_partial::<2>(
                &c.q.data,
                tokens,
                c.dim,
                c.prefix,
                0,
                |p| &c.keys[p * kv_cols..(p + 1) * kv_cols],
                |p| &c.values[p * kv_cols..(p + 1) * kv_cols],
                &mut scratch,
                &mut part,
            )
            .unwrap();
            std::hint::black_box(&part);
        }
        let one = started.elapsed().as_secs_f64() / reps as f64;
        // The same rows through one node's ordinary kernels over every position (one stream of the whole context): the cost an owner has today.
        let mut plain_scratch = Scratch::new_rows(prefix + tokens, c.dim, c.heads, tokens).unwrap();
        let mut out = vec![0_f32; tokens * c.heads * c.dim];
        let started = Instant::now();
        for _ in 0..reps {
            out.fill(0.);
            if tokens == 1 {
                crate::attend_group::attend_group::<2>(
                    &c.q.data,
                    c.dim,
                    c.prefix,
                    |p| &c.keys[p * kv_cols..(p + 1) * kv_cols],
                    |p| &c.values[p * kv_cols..(p + 1) * kv_cols],
                    &mut plain_scratch,
                    &mut out,
                )
                .unwrap();
            } else {
                crate::attend_group::attend_group_rows::<2>(
                    &c.q.data,
                    tokens,
                    c.dim,
                    c.prefix,
                    |p| &c.keys[p * kv_cols..(p + 1) * kv_cols],
                    |p| &c.values[p * kv_cols..(p + 1) * kv_cols],
                    &mut plain_scratch,
                    &mut out,
                )
                .unwrap();
            }
            std::hint::black_box(&out);
        }
        let unsplit = started.elapsed().as_secs_f64() / reps as f64;
        println!(
            "{prefix:>6} positions, {tokens} rows, 2 heads, one layer: today's kernel over all positions {:8.3} ms | split in four streams: all four {:8.3} ms, one stream (an owner's share) {:8.3} ms = x{:4.2} less than today",
            unsplit * 1e3,
            all * 1e3,
            one * 1e3,
            unsplit / one
        );
    }
}
