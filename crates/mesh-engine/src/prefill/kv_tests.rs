use super::*;
fn matrix(rows: usize, cols: usize, values: &[f32]) -> Tensor {
    Tensor::new(rows, cols, values.to_vec()).unwrap()
}
fn identity(n: usize) -> Tensor {
    Tensor::new(
        n,
        n,
        (0..n * n)
            .map(|i| if i / n == i % n { 1. } else { 0. })
            .collect(),
    )
    .unwrap()
}
fn config(heads: usize, kv: usize, positions: usize) -> AttentionConfig {
    AttentionConfig {
        query_heads: heads,
        kv_heads: kv,
        rope_theta: 10000.,
        max_positions: positions,
    }
}
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-6 + 1e-5 * y.abs(), "{x} != {y}");
    }
}
#[test]
fn tokenwise_and_mixed_chunks_match_full_attention_for_mha_gqa_and_norms() {
    for kv in [1, 2] {
        let h = 8;
        let width = kv * 4;
        let w = |rows| {
            Tensor::new(
                rows,
                h,
                (0..rows * h)
                    .map(|i| ((i * 7 % 23) as f32 - 11.) / 13.)
                    .collect(),
            )
            .unwrap()
        };
        let mut layer = CausalAttention::new(
            config(2, kv, 32),
            [w(h), w(width), w(width), w(h)],
            Some(RmsNorm::new(vec![0.7; h], 1e-5).unwrap()),
            Some(RmsNorm::new(vec![1.1; width], 1e-5).unwrap()),
        )
        .unwrap();
        let input = Tensor::new(
            7,
            h,
            (0..7 * h)
                .map(|i| ((i * 13 % 41) as f32 - 20.) / 17.)
                .collect(),
        )
        .unwrap();
        let full = layer.forward(&input, 0, 10000).unwrap();
        for kernel in [
            ProjectionKernel::Reference,
            ProjectionKernel::MatrixMultiply,
            #[cfg(feature = "faer-cpu")]
            ProjectionKernel::Faer,
        ] {
            layer.set_projection_kernel(kernel);
            close(layer.forward(&input, 0, 10000).unwrap().data(), full.data());
            for chunks in [vec![1; 7], vec![2, 1, 4], vec![7]] {
                let mut session = layer.session(7, 10000).unwrap();
                let fixed = session.payload_bytes();
                let mut start = 0;
                for n in chunks {
                    let piece = matrix(n, h, &input.data[start * h..(start + n) * h]);
                    let output = session
                        .append(&piece, session.workspace_bytes(n).unwrap())
                        .unwrap();
                    close(output.data(), &full.data[start * h..(start + n) * h]);
                    start += n;
                    assert_eq!(session.len(), start);
                    assert_eq!(session.payload_bytes(), fixed);
                }
                assert_eq!(session.capacity(), 7);
                assert!(session.append(&matrix(1, h, &[0.; 8]), 10000).is_err());
                assert_eq!(session.len(), 7);
            }
        }
    }
}
#[test]
fn admission_and_shape_failures_preserve_existing_prefix() {
    let layer = CausalAttention::new(
        config(1, 1, 8),
        [identity(2), identity(2), identity(2), identity(2)],
        None,
        None,
    )
    .unwrap();
    assert!(layer.session(0, 100).is_err());
    assert!(layer.session(9, 1000).is_err());
    assert!(layer.session(8, 127).is_err());
    let mut session = layer.session(8, 128).unwrap();
    let first = matrix(1, 2, &[0.3, 0.4]);
    assert!(session.is_empty());
    session.append(&first, 1000).unwrap();
    let keys = session.keys.clone();
    let values = session.values.clone();
    let budget = session.workspace_bytes(1).unwrap();
    assert!(session.append(&first, budget - 1).is_err());
    assert!(session.append(&identity(3), 10000).is_err());
    assert!(session.workspace_bytes(0).is_err());
    assert!(session.workspace_bytes(usize::MAX).is_err());
    assert_eq!(session.len(), 1);
    assert_eq!(session.keys, keys);
    assert_eq!(session.values, values);
    let full = matrix(2, 2, &[0.3, 0.4, 0.3, 0.4]);
    close(
        session.append(&first, budget).unwrap().data(),
        &layer.forward(&full, 0, 1000).unwrap().data[2..],
    );
}
#[test]
fn final_projection_failure_does_not_commit_new_keys_or_values() {
    let zero = || matrix(2, 2, &[0.; 4]);
    let layer = CausalAttention::new(
        config(1, 1, 4),
        [
            zero(),
            zero(),
            identity(2),
            matrix(2, 2, &[f32::MAX, 0., 0., f32::MAX]),
        ],
        None,
        None,
    )
    .unwrap();
    let mut session = layer.session(4, 64).unwrap();
    let first = matrix(1, 2, &[0.1, 0.1]);
    session.append(&first, 1000).unwrap();
    let keys = session.keys.clone();
    let values = session.values.clone();
    assert!(matches!(
        session.append(&matrix(1, 2, &[4., 4.]), 1000),
        Err(EngineError::NonFinite(_))
    ));
    assert_eq!(session.len(), 1);
    assert_eq!(session.keys, keys);
    assert_eq!(session.values, values);
    assert!(session.append(&first, 1000).is_ok());
    assert_eq!(session.len(), 2);
}
#[test]
fn reset_and_independent_sessions_do_not_reuse_previous_prefixes() {
    let layer = CausalAttention::new(
        config(1, 1, 4),
        [identity(2), identity(2), identity(2), identity(2)],
        None,
        None,
    )
    .unwrap();
    let mut a = layer.session(4, 64).unwrap();
    let mut b = layer.session(4, 64).unwrap();
    a.append(&matrix(1, 2, &[10., 20.]), 1000).unwrap();
    let input = matrix(1, 2, &[0.1, -0.2]);
    let expected = layer.forward(&input, 0, 1000).unwrap();
    close(b.append(&input, 1000).unwrap().data(), expected.data());
    a.reset();
    assert!(a.is_empty());
    assert_eq!(a.payload_bytes(), 64);
    assert!(a.keys.iter().chain(&a.values).all(|x| *x == 0.));
    close(a.append(&input, 1000).unwrap().data(), expected.data());
    assert_eq!(b.len(), 1);
}
#[test]
fn cache_context_can_exceed_prefill_chunk_limit_without_repeating_kv_heads() {
    let layer = CausalAttention::new(
        config(2, 1, 160),
        [
            matrix(4, 4, &[0.; 16]),
            matrix(2, 4, &[0.; 8]),
            matrix(2, 4, &[1., 0., 0., 0., 0., 1., 0., 0.]),
            identity(4),
        ],
        None,
        None,
    )
    .unwrap();
    let mut s = layer.session(160, 2560).unwrap(); // 160 * 2KV * K/V * 4bytes
    for i in 0..160 {
        let output = s
            .append(&matrix(1, 4, &[i as f32, 2., 0., 0.]), 10000)
            .unwrap();
        close(output.data(), &[i as f32 / 2., 2., i as f32 / 2., 2.]);
    }
    assert_eq!(s.len(), 160);
    assert_eq!(s.payload_bytes(), 2560);
    assert!(s.append(&identity(4), 10000).is_err());
    let large = CausalAttention::new(
        config(1, 1, 8192),
        [identity(2), identity(2), identity(2), identity(2)],
        None,
        None,
    )
    .unwrap();
    assert!(large.session(4097, usize::MAX).is_err());
}

/// A layer with grouped-query attention, both normalizations and non-trivial weights.
fn batch_layer(kernel: ProjectionKernel) -> CausalAttention {
    let (h, kv) = (16, 2);
    let width = kv * 8;
    let w = |rows, salt: usize| {
        Tensor::new(
            rows,
            h,
            (0..rows * h)
                .map(|i| (((i * 7 + salt * 5) % 29) as f32 - 14.) / 17.)
                .collect(),
        )
        .unwrap()
    };
    let mut layer = CausalAttention::new(
        config(2, kv, 64),
        [w(h, 1), w(width, 2), w(width, 3), w(h, 4)],
        Some(RmsNorm::new(vec![0.7; h], 1e-5).unwrap()),
        Some(RmsNorm::new(vec![1.1; width], 1e-5).unwrap()),
    )
    .unwrap();
    layer.set_projection_kernel(kernel);
    layer
}
fn token(salt: usize, h: usize) -> Vec<f32> {
    (0..h)
        .map(|i| (((i * 13 + salt * 11) % 41) as f32 - 20.) / 17.)
        .collect()
}
#[test]
fn a_detached_session_only_counts_positions_and_refuses_every_step_that_needs_a_cache() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut s = layer.detached_session(32).unwrap();
    assert_eq!((s.len(), s.capacity(), s.payload_bytes()), (0, 32, 0));
    // The capacity is checked as for a session: none, and over the layer's limit.
    assert!(layer.detached_session(0).is_err());
    assert!(layer.detached_session(5000).is_err());
    s.advance(10).unwrap();
    assert_eq!(s.len(), 10);
    s.truncate(4).unwrap();
    assert_eq!(s.len(), 4);
    assert!(s.truncate(5).is_err());
    assert!(s.advance(29).is_err());
    s.advance(28).unwrap();
    assert_eq!(s.len(), 32);
    // A step that reads or writes the cache is refused, not a panic.
    let row = matrix(1, h, &token(1, h));
    assert!(s.append(&row, 1 << 20).is_err());
    let full = layer.session(8, 100_000).unwrap();
    let (_, pending) = layer.attend_next_tokens(&[&full], &row, 1 << 20).unwrap();
    assert!(s.commit(&pending, 0).is_err());
    assert!(layer.attend_next_tokens(&[&s], &row, 1 << 20).is_err());
    s.reset();
    assert_eq!(s.len(), 0);
    assert!(s.grow(64, usize::MAX).is_err());
}
#[test]
fn a_cache_that_grew_holds_what_a_session_of_the_final_size_holds_bit_for_bit() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut big = layer.session(40, 1 << 20).unwrap();
    let mut grown = layer.session(4, 1 << 20).unwrap();
    for step in 0..36 {
        // Doubling when the cache is full, as the owners do.
        if grown.len() == grown.capacity() {
            let before = (grown.len(), grown.keys.clone());
            grown.grow(grown.capacity() * 2, 1 << 20).unwrap();
            assert_eq!(grown.len(), before.0);
            assert_eq!(&grown.keys[..before.1.len()], &before.1[..]);
            assert!(grown.keys[before.1.len()..].iter().all(|x| *x == 0.));
        }
        let row = matrix(1, h, &token(step, h));
        let want = big.append(&row, 100_000).unwrap();
        let got = grown.append(&row, 100_000).unwrap();
        assert_eq!(
            got.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "step {step}"
        );
    }
    assert_eq!(grown.capacity(), 64);
    assert_eq!(&grown.keys[..big.keys.len()], &big.keys[..]);
    // A cache does not shrink and does not pass the layer's limit; a refusal leaves it as it was.
    assert!(grown.grow(8, usize::MAX).is_err());
    assert!(grown.grow(5000, usize::MAX).is_err());
    assert_eq!(grown.capacity(), 64);
    // Nor does it pass the budget it is given.
    let mut small = layer.session(4, 1 << 20).unwrap();
    let before = (small.len(), small.capacity(), small.payload_bytes());
    assert!(matches!(
        small.grow(16, 100),
        Err(EngineError::MemoryBudget { .. })
    ));
    assert_eq!(
        (small.len(), small.capacity(), small.payload_bytes()),
        before
    );
}
#[test]
fn one_step_over_several_sessions_equals_each_session_alone() {
    let h = 16;
    // Sessions at different positions: 0, 3, 5 and 1 tokens already cached.
    let lengths = [0usize, 3, 5, 1];
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut together: Vec<_> = lengths
        .iter()
        .map(|_| layer.session(16, 100_000).unwrap())
        .collect();
    let mut alone: Vec<_> = lengths
        .iter()
        .map(|_| layer.session(16, 100_000).unwrap())
        .collect();
    for (i, &len) in lengths.iter().enumerate() {
        for p in 0..len {
            let row = matrix(1, h, &token(100 * i + p, h));
            together[i].append(&row, 10_000).unwrap();
            alone[i].append(&row, 10_000).unwrap();
        }
    }
    for step in 0..4 {
        let rows: Vec<f32> = (0..lengths.len())
            .flat_map(|i| token(7 + 31 * step + i, h))
            .collect();
        let input = matrix(lengths.len(), h, &rows);
        let borrowed: Vec<&AttentionSession<'_>> = together.iter().collect();
        let (batch, pending) = layer
            .attend_next_tokens(&borrowed, &input, 1 << 20)
            .unwrap();
        assert_eq!(
            (batch.rows(), pending.rows()),
            (lengths.len(), lengths.len())
        );
        for (i, session) in alone.iter_mut().enumerate() {
            let want = session
                .append(&matrix(1, h, &rows[i * h..(i + 1) * h]), 10_000)
                .unwrap();
            let got: Vec<u32> = batch.data()[i * h..(i + 1) * h]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(
                got,
                want.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "step {step} session {i}"
            );
        }
        // Nothing moved until the rows are committed.
        for (session, &len) in together.iter().zip(&lengths) {
            assert_eq!(session.len(), len + step);
        }
        for (i, session) in together.iter_mut().enumerate() {
            session.commit(&pending, i).unwrap();
        }
        // The caches are the ones of the sessions that ran alone.
        for (a, b) in together.iter().zip(&alone) {
            assert_eq!(a.len(), b.len());
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
        }
    }
}
#[test]
fn the_attention_of_several_sessions_on_several_threads_is_the_same_bits_as_on_one() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    // Twelve sessions of different lengths, 521 positions together (the threads start from 512): the context of every row and the rows to cache are the same
    // whether one thread or three or more than there are sessions compute them.
    let lengths = [60usize, 10, 40, 63, 22, 8, 55, 62, 48, 59, 33, 61];
    let mut sessions: Vec<_> = lengths
        .iter()
        .map(|_| layer.session(64, 1 << 20).unwrap())
        .collect();
    // A key/value cache is filled one position at a time, which also makes the rotary positions differ from session to session.
    for (i, &len) in lengths.iter().enumerate() {
        for p in 0..len {
            let row = matrix(1, h, &token(100 * i + p, h));
            sessions[i].append(&row, 10_000).unwrap();
        }
    }
    assert!(lengths.iter().sum::<usize>() >= super::PARALLEL_POSITIONS);
    let borrowed: Vec<&AttentionSession<'_>> = sessions.iter().collect();
    let rows: Vec<f32> = (0..lengths.len()).flat_map(|i| token(900 + i, h)).collect();
    let input = matrix(lengths.len(), h, &rows);
    let bits = |t: &Tensor| t.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (want, want_pending) = layer
        .attend_next_tokens_threads(&borrowed, &input, 1 << 20, 1)
        .unwrap();
    for threads in [2usize, 3, 4, 7, 16] {
        let (got, pending) = layer
            .attend_next_tokens_threads(&borrowed, &input, 1 << 20, threads)
            .unwrap();
        assert_eq!(bits(&got), bits(&want), "{threads} threads");
        assert_eq!(bits(&pending.keys), bits(&want_pending.keys));
        assert_eq!(bits(&pending.values), bits(&want_pending.values));
    }
}
#[test]
fn a_step_over_several_sessions_refuses_bad_shapes_foreign_sessions_and_full_caches() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let other = batch_layer(ProjectionKernel::Reference);
    let (a, b) = (
        layer.session(2, 100_000).unwrap(),
        other.session(2, 100_000).unwrap(),
    );
    let input = matrix(2, h, &[0.1; 32]);
    assert!(
        layer
            .attend_next_tokens(&[&a, &b], &input, 1 << 20)
            .is_err()
    );
    assert!(layer.attend_next_tokens(&[&a], &input, 1 << 20).is_err());
    assert!(
        layer
            .attend_next_tokens(&[], &matrix(1, h, &[0.1; 16]), 1 << 20)
            .is_err()
    );
    assert!(
        layer
            .attend_next_tokens(&[&a], &matrix(1, 8, &[0.1; 8]), 1 << 20)
            .is_err()
    );
    // The workspace of every session counts.
    let one = a.workspace_bytes(1).unwrap();
    let c = layer.session(2, 100_000).unwrap();
    assert!(
        layer
            .attend_next_tokens(&[&a, &c], &input, 2 * one - 1)
            .is_err()
    );
    let (_, pending) = layer
        .attend_next_tokens(&[&a, &c], &input, 2 * one)
        .unwrap();
    let (mut a, mut c) = (a, c);
    a.commit(&pending, 0).unwrap();
    a.commit(&pending, 0).unwrap();
    // Full: no room for a third; a row that does not exist is refused.
    assert!(a.commit(&pending, 0).is_err());
    assert!(c.commit(&pending, 2).is_err());
    assert_eq!((a.len(), c.len()), (2, 0));
    // A session with no room cannot take part in a step.
    assert!(
        layer
            .attend_next_tokens(&[&a], &matrix(1, h, &[0.1; 16]), 1 << 20)
            .is_err()
    );
}

/// The rows of the query, key and value matrices of `layer`, as the local projection gives them for one token.
fn local_qkv(layer: &CausalAttention, row: &[f32]) -> Result<[Vec<f32>; 3]> {
    let input = matrix(1, row.len(), row);
    let kernel = layer.projection_kernel;
    Ok([0, 1, 2].map(|i| {
        project(&layer.weights[i], &input, kernel)
            .unwrap()
            .data
            .clone()
    }))
}
#[test]
fn a_one_token_step_with_supplied_rows_equals_the_local_step_and_longer_chunks_ignore_them() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let calls = std::cell::Cell::new(0);
    let supplied = |row: &[f32]| {
        calls.set(calls.get() + 1);
        local_qkv(&layer, row)
    };
    let mut with = layer.session(16, 100_000).unwrap();
    let mut without = layer.session(16, 100_000).unwrap();
    // A prompt of three tokens in one chunk, then single tokens.
    let prompt = matrix(3, h, &(0..3).flat_map(|i| token(i, h)).collect::<Vec<_>>());
    let first = with
        .append_with_qkv(&prompt, 10_000, Some(&supplied), Ok::<_, EngineError>)
        .unwrap();
    assert_eq!(
        calls.get(),
        0,
        "a chunk of several tokens uses the local matrices"
    );
    let want = without.append(&prompt, 10_000).unwrap();
    assert_eq!(first.data, want.data);
    for step in 0..4 {
        let row = matrix(1, h, &token(40 + step, h));
        let got = with
            .append_with_qkv(&row, 10_000, Some(&supplied), Ok::<_, EngineError>)
            .unwrap();
        let want = without.append(&row, 10_000).unwrap();
        assert_eq!(
            got.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "step {step}"
        );
        assert_eq!(calls.get(), step + 1);
    }
    assert_eq!((with.keys, with.values), (without.keys, without.values));
}
#[test]
fn supplied_rows_that_fail_or_have_the_wrong_shape_fail_the_step_and_change_nothing() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut session = layer.session(8, 100_000).unwrap();
    let row = matrix(1, h, &token(1, h));
    session.append(&row, 10_000).unwrap();
    let before = (session.len(), session.keys.clone(), session.values.clone());
    let failing =
        |_: &[f32]| -> Result<[Vec<f32>; 3]> { Err(EngineError::Provider("owner gone".into())) };
    let short = |row: &[f32]| -> Result<[Vec<f32>; 3]> {
        let [q, mut k, v] = local_qkv(&layer, row)?;
        k.pop();
        Ok([q, k, v])
    };
    let nonfinite = |row: &[f32]| -> Result<[Vec<f32>; 3]> {
        let [mut q, k, v] = local_qkv(&layer, row)?;
        q[0] = f32::NAN;
        Ok([q, k, v])
    };
    assert!(matches!(
        session.append_with_qkv(&row, 10_000, Some(&failing), Ok::<_, EngineError>),
        Err(EngineError::Provider(_))
    ));
    assert!(matches!(
        session.append_with_qkv(&row, 10_000, Some(&short), Ok::<_, EngineError>),
        Err(EngineError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        session.append_with_qkv(&row, 10_000, Some(&nonfinite), Ok::<_, EngineError>),
        Err(EngineError::NonFinite(_))
    ));
    assert_eq!(
        before,
        (session.len(), session.keys.clone(), session.values.clone())
    );
}

/// The rows of the three matrices of `layer` for `tokens` normalized input rows laid out one after the other, token after token, as the
/// local projection gives them.
fn local_qkv_tokens(layer: &CausalAttention, rows: &[f32], tokens: usize) -> Result<[Vec<f32>; 3]> {
    let input = matrix(tokens, rows.len() / tokens, rows);
    let kernel = layer.projection_kernel;
    Ok([0, 1, 2].map(|i| {
        project(&layer.weights[i], &input, kernel)
            .unwrap()
            .data
            .clone()
    }))
}
#[test]
fn a_chunk_with_supplied_rows_equals_the_local_chunk_and_a_single_token_ignores_them() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let calls = std::cell::Cell::new(0);
    let supplied = |rows: &[f32], tokens: usize| {
        calls.set(calls.get() + 1);
        assert_eq!(rows.len(), tokens * h);
        local_qkv_tokens(&layer, rows, tokens)
    };
    let mut with = layer.session(16, 100_000).unwrap();
    let mut without = layer.session(16, 100_000).unwrap();
    // A prompt of three tokens in one chunk, a second chunk of two, then single tokens.
    for (chunk, start) in [(3, 0), (2, 3)] {
        let rows = matrix(
            chunk,
            h,
            &(start..start + chunk)
                .flat_map(|i| token(i, h))
                .collect::<Vec<_>>(),
        );
        let got = with
            .append_with_prompt(
                &rows,
                10_000,
                None,
                Some(&supplied),
                None,
                Ok::<_, EngineError>,
            )
            .unwrap();
        let want = without.append(&rows, 10_000).unwrap();
        assert_eq!(
            got.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "chunk of {chunk}"
        );
    }
    assert_eq!(calls.get(), 2, "each chunk of several tokens asks once");
    for step in 0..3 {
        let row = matrix(1, h, &token(40 + step, h));
        let got = with
            .append_with_prompt(
                &row,
                10_000,
                None,
                Some(&supplied),
                None,
                Ok::<_, EngineError>,
            )
            .unwrap();
        let want = without.append(&row, 10_000).unwrap();
        assert_eq!(got.data, want.data, "step {step}");
    }
    assert_eq!(calls.get(), 2, "a single token never asks for a chunk");
    assert_eq!((with.keys, with.values), (without.keys, without.values));
}
#[test]
fn supplied_chunk_rows_that_fail_or_have_the_wrong_shape_fail_the_step_and_change_nothing() {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut session = layer.session(16, 100_000).unwrap();
    session.append(&matrix(1, h, &token(1, h)), 10_000).unwrap();
    let before = (session.len(), session.keys.clone(), session.values.clone());
    let chunk = matrix(
        3,
        h,
        &(0..3).flat_map(|i| token(7 + i, h)).collect::<Vec<_>>(),
    );
    let failing = |_: &[f32], _: usize| -> Result<[Vec<f32>; 3]> {
        Err(EngineError::Provider("owner gone".into()))
    };
    // The rows of one token only, where three are asked for.
    let short = |rows: &[f32], tokens: usize| -> Result<[Vec<f32>; 3]> {
        let [q, mut k, v] = local_qkv_tokens(&layer, rows, tokens)?;
        k.truncate(k.len() / tokens);
        Ok([q, k, v])
    };
    let nonfinite = |rows: &[f32], tokens: usize| -> Result<[Vec<f32>; 3]> {
        let [mut q, k, v] = local_qkv_tokens(&layer, rows, tokens)?;
        let last = q.len() - 1;
        q[last] = f32::INFINITY;
        Ok([q, k, v])
    };
    assert!(matches!(
        session.append_with_prompt(
            &chunk,
            10_000,
            None,
            Some(&failing),
            None,
            Ok::<_, EngineError>
        ),
        Err(EngineError::Provider(_))
    ));
    assert!(matches!(
        session.append_with_prompt(
            &chunk,
            10_000,
            None,
            Some(&short),
            None,
            Ok::<_, EngineError>
        ),
        Err(EngineError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        session.append_with_prompt(
            &chunk,
            10_000,
            None,
            Some(&nonfinite),
            None,
            Ok::<_, EngineError>
        ),
        Err(EngineError::NonFinite(_))
    ));
    assert_eq!(
        before,
        (session.len(), session.keys.clone(), session.values.clone())
    );
}

/// The output row of the layer's own projection for one attention context row.
fn local_out(layer: &CausalAttention, context: &[f32]) -> Result<Vec<f32>> {
    let input = matrix(1, context.len(), context);
    Ok(project(&layer.weights[3], &input, layer.projection_kernel)
        .unwrap()
        .data
        .clone())
}
#[test]
fn a_one_token_step_with_a_supplied_output_projection_equals_the_local_step_and_longer_chunks_ignore_it()
 {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let calls = std::cell::Cell::new(0);
    let supplied = |context: &[f32]| {
        calls.set(calls.get() + 1);
        local_out(&layer, context)
    };
    let mut with = layer.session(16, 100_000).unwrap();
    let mut without = layer.session(16, 100_000).unwrap();
    let prompt = matrix(3, h, &(0..3).flat_map(|i| token(i, h)).collect::<Vec<_>>());
    let first = with
        .append_with_remote(&prompt, 10_000, None, Some(&supplied), Ok::<_, EngineError>)
        .unwrap();
    assert_eq!(
        calls.get(),
        0,
        "a chunk of several tokens uses the local matrix"
    );
    assert_eq!(first.data, without.append(&prompt, 10_000).unwrap().data);
    for step in 0..4 {
        let row = matrix(1, h, &token(40 + step, h));
        let got = with
            .append_with_remote(&row, 10_000, None, Some(&supplied), Ok::<_, EngineError>)
            .unwrap();
        let want = without.append(&row, 10_000).unwrap();
        assert_eq!(
            got.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "step {step}"
        );
        assert_eq!(calls.get(), step + 1);
    }
    assert_eq!((with.keys, with.values), (without.keys, without.values));
}
#[test]
fn a_supplied_output_projection_that_fails_or_has_the_wrong_shape_fails_the_step_and_changes_nothing()
 {
    let h = 16;
    let layer = batch_layer(ProjectionKernel::Reference);
    let mut session = layer.session(8, 100_000).unwrap();
    let row = matrix(1, h, &token(1, h));
    session.append(&row, 10_000).unwrap();
    let before = (session.len(), session.keys.clone(), session.values.clone());
    let failing =
        |_: &[f32]| -> Result<Vec<f32>> { Err(EngineError::Provider("owner gone".into())) };
    let short = |context: &[f32]| -> Result<Vec<f32>> {
        let mut out = local_out(&layer, context)?;
        out.pop();
        Ok(out)
    };
    let nonfinite = |context: &[f32]| -> Result<Vec<f32>> {
        let mut out = local_out(&layer, context)?;
        out[0] = f32::NAN;
        Ok(out)
    };
    assert!(matches!(
        session.append_with_remote(&row, 10_000, None, Some(&failing), Ok::<_, EngineError>),
        Err(EngineError::Provider(_))
    ));
    assert!(matches!(
        session.append_with_remote(&row, 10_000, None, Some(&short), Ok::<_, EngineError>),
        Err(EngineError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        session.append_with_remote(&row, 10_000, None, Some(&nonfinite), Ok::<_, EngineError>),
        Err(EngineError::NonFinite(_))
    ));
    assert_eq!(
        before,
        (session.len(), session.keys.clone(), session.values.clone())
    );
}
