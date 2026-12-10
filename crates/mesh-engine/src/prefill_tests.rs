use super::*;
fn matrix(rows: usize, cols: usize, data: &[f32]) -> Tensor {
    Tensor::new(rows, cols, data.to_vec()).unwrap()
}
fn identity(size: usize) -> Tensor {
    Tensor::new(
        size,
        size,
        (0..size * size)
            .map(|i| if i / size == i % size { 1. } else { 0. })
            .collect(),
    )
    .unwrap()
}
fn config(heads: usize, kv: usize) -> AttentionConfig {
    AttentionConfig {
        query_heads: heads,
        kv_heads: kv,
        rope_theta: 10000.,
        max_positions: 16,
    }
}
fn mha() -> CausalAttention {
    CausalAttention::new(
        config(1, 1),
        [identity(2), identity(2), identity(2), identity(2)],
        None,
        None,
    )
    .unwrap()
}
#[test]
fn embedding_selection_is_ordered_repeatable_and_admitted_before_allocation() {
    let table = matrix(2, 2, &[1., 2., 3., 4.]);
    let out = gather_embeddings(&table, &[10, 99], &[99, 10, 99], 24).unwrap();
    assert_eq!(out.data(), &[3., 4., 1., 2., 3., 4.]);
    assert!(matches!(
        gather_embeddings(&table, &[10, 99], &[99, 10, 99], 23),
        Err(EngineError::MemoryBudget { .. })
    ));
    for ids in [&[99, 10][..], &[10, 10], &[10]] {
        assert!(gather_embeddings(&table, ids, &[10], 100).is_err());
    }
    assert!(gather_embeddings(&table, &[10, 99], &[11], 100).is_err());
    assert!(gather_embeddings(&table, &[10, 99], &[], 100).is_err());
    assert!(gather_embeddings(&table, &[10, 99], &[10; 129], 10000).is_err());
}
#[test]
fn rms_normalizes_each_row_with_weights_and_finite_extremes() {
    let norm = RmsNorm::new(vec![2., 0.5], 0.01).unwrap();
    let x = matrix(2, 2, &[3., 4., 0., 0.]);
    let y = norm.apply(&x, 16).unwrap();
    assert!((f64::from(y.data[0]) - 6. / 12.51_f64.sqrt()).abs() < 1e-6);
    assert!((f64::from(y.data[1]) - 2. / 12.51_f64.sqrt()).abs() < 1e-6);
    assert_eq!(&y.data[2..], &[0., 0.]);
    assert_eq!(x.data(), &[3., 4., 0., 0.]);
    assert!(norm.apply(&x, 15).is_err());
    assert!(norm.apply(&identity(3), 100).is_err());
    let large = RmsNorm::new(vec![1.; 2], 1e-5)
        .unwrap()
        .apply(&matrix(1, 2, &[f32::MAX; 2]), 8)
        .unwrap();
    assert!(large.data.iter().all(|x| (*x - 1.).abs() < 1e-6));
    for epsilon in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(RmsNorm::new(vec![1.], epsilon).is_err());
    }
    assert!(RmsNorm::new(vec![f32::NAN], 1e-5).is_err());
}
#[test]
fn grouped_uniform_attention_is_causal_and_repeats_only_kv_heads() {
    let zeros = matrix(4, 4, &[0.; 16]);
    let kv = matrix(2, 4, &[1., 0., 0., 0., 0., 1., 0., 0.]);
    let layer = CausalAttention::new(
        config(2, 1),
        [zeros, matrix(2, 4, &[0.; 8]), kv, identity(4)],
        None,
        None,
    )
    .unwrap();
    let input = matrix(3, 4, &[1., 2., 9., 8., 3., 4., 6., 5., 7., 8., 0., -1.]);
    let out = layer.forward(&input, 0, 1000).unwrap();
    let expected = [
        1.,
        2.,
        1.,
        2.,
        2.,
        3.,
        2.,
        3.,
        11. / 3.,
        14. / 3.,
        11. / 3.,
        14. / 3.,
    ];
    for (actual, expected) in out.data.iter().zip(expected) {
        assert!((*actual - expected).abs() < 1e-6);
    }
    let changed_future = matrix(3, 4, &[1., 2., 9., 8., 3., 4., 6., 5., -50., 100., 4., 3.]);
    assert_eq!(
        &layer.forward(&changed_future, 0, 1000).unwrap().data[..8],
        &out.data[..8]
    );
}
#[test]
fn split_half_rope_matches_two_token_analytic_attention() {
    let input = identity(2);
    let out = mha().forward(&input, 0, 1000).unwrap();
    let a = (-1_f64.sin() / 2_f64.sqrt()).exp();
    let b = (1. / 2_f64.sqrt()).exp();
    let probability = a / (a + b);
    assert_eq!(&out.data[..2], &[1., 0.]);
    assert!((f64::from(out.data[2]) - probability).abs() < 1e-6);
    assert!((f64::from(out.data[3]) - (1. - probability)).abs() < 1e-6);
    let shifted = mha().forward(&input, 3, 1000).unwrap();
    for (a, b) in out.data.iter().zip(shifted.data) {
        assert!((a - b).abs() < 1e-6);
    }
}
#[test]
fn attention_rejects_invalid_geometry_positions_budget_and_overflow() {
    let attention = mha();
    let required = attention.workspace_bytes(2).unwrap();
    assert!(attention.forward(&identity(2), 0, required).is_ok());
    assert!(matches!(
        attention.forward(&identity(2), 0, required - 1),
        Err(EngineError::MemoryBudget { .. })
    ));
    assert!(attention.forward(&identity(2), 15, 1000).is_err());
    assert!(attention.forward(&identity(2), usize::MAX, 1000).is_err());
    assert!(attention.forward(&identity(3), 0, 1000).is_err());
    assert!(attention.workspace_bytes(0).is_err());
    assert!(attention.workspace_bytes(129).is_err());
    for cfg in [
        config(0, 1),
        config(1, 2),
        config(3, 1),
        AttentionConfig {
            rope_theta: f32::NAN,
            ..config(1, 1)
        },
    ] {
        assert!(
            CausalAttention::new(
                cfg,
                [identity(2), identity(2), identity(2), identity(2)],
                None,
                None
            )
            .is_err()
        );
    }
    let huge = matrix(2, 2, &[f32::MAX; 4]);
    let bad = CausalAttention::new(
        config(1, 1),
        [huge, identity(2), identity(2), identity(2)],
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        bad.forward(&matrix(1, 2, &[2., 2.]), 0, 1000),
        Err(EngineError::NonFinite(_))
    ));
}
#[test]
fn residual_checks_shapes_payload_and_numeric_overflow() {
    let a = identity(2);
    assert_eq!(add_residual(&a, &a, 16).unwrap().data(), &[2., 0., 0., 2.]);
    assert!(add_residual(&a, &a, 15).is_err());
    assert!(add_residual(&a, &identity(3), 100).is_err());
    let huge = matrix(1, 1, &[f32::MAX]);
    assert!(matches!(
        add_residual(&huge, &huge, 4),
        Err(EngineError::NonFinite(_))
    ));
}

/// Reproducible values in [-1, 1).
fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as u32) as f32 / 8388608. - 1.
        })
        .collect()
}
fn bit_words(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
#[test]
fn the_side_by_side_attention_equals_the_reference_bit_for_bit() {
    // heads, kv heads, head width, positions already cached, tokens in the chunk: below, at and above the eight positions taken together.
    for (heads, kv, dim, prefix, tokens) in [
        (4, 2, 16, 0, 1),
        (4, 2, 16, 7, 1),
        (4, 2, 16, 8, 1),
        (4, 2, 16, 9, 3),
        (2, 2, 4, 1, 5),
        (16, 16, 8, 40, 1),
        (16, 16, 128, 24, 1),
        (16, 16, 128, 0, 5),
        // The heads that share a key/value head are taken together in groups of 8, 4 and 2 with a rest of one (ADR 0100): 8, 6, 5, 3, 2 and 24 to a key/value head,
        // at the lengths where the positions taken together (4 or 8) leave a rest, with a chunk of several tokens, and at the model's width.
        (32, 4, 128, 0, 1),
        (32, 4, 128, 37, 1),
        (32, 4, 128, 40, 3),
        (8, 1, 16, 9, 2),
        (12, 2, 8, 5, 2),
        (10, 2, 8, 7, 1),
        (9, 3, 4, 8, 2),
        (16, 2, 8, 20, 4),
        (2, 1, 8, 3, 1),
        (24, 1, 8, 2, 1),
        (2, 1, 128, 100, 2),
        // The rows of a chunk go together through the pieces of two and four heads (ADR 0100): in sub-batches of eight rows (9, 11, 17 and 20 rows leave a short last one), with
        // a rest of one head, with a piece of eight beside a piece of four, and at the owners' shard (two heads to a key/value head, 128 wide).
        (2, 1, 8, 5, 9),
        (4, 2, 16, 13, 17),
        (8, 2, 16, 12, 11),
        (16, 2, 8, 31, 20),
        (24, 2, 8, 6, 10),
        (12, 2, 8, 9, 8),
        (10, 2, 8, 7, 5),
        (6, 2, 8, 3, 16),
        (4, 1, 8, 0, 4),
        (2, 1, 128, 100, 16),
        (2, 1, 128, 0, 8),
    ] {
        let (cols, kv_cols) = (heads * dim, kv * dim);
        let seed = (heads * 1000 + prefix * 10 + tokens) as u64;
        let q = Tensor::new(tokens, cols, noise(tokens * cols, seed)).unwrap();
        let keys = noise((prefix + tokens) * kv_cols, seed + 1);
        let values = noise((prefix + tokens) * kv_cols, seed + 2);
        let rows = |past: usize| {
            (
                &keys[past * kv_cols..(past + 1) * kv_cols],
                &values[past * kv_cols..(past + 1) * kv_cols],
            )
        };
        let config = AttentionConfig {
            query_heads: heads,
            kv_heads: kv,
            rope_theta: 10000.,
            max_positions: 4096,
        };
        let want = attend_reference(&q, config, prefix, rows).unwrap();
        let got = attend_exact(&q, config, prefix, rows).unwrap();
        assert_eq!(
            bit_words(&got.data),
            bit_words(&want.data),
            "{heads} heads, {prefix} cached, {tokens} tokens"
        );
    }
    // A score that is not finite fails both the same way.
    let mut query = noise(8, 1);
    query[0] = 4.;
    let q = Tensor::new(1, 8, query).unwrap();
    let mut keys = noise(10 * 8, 2);
    keys[3 * 8] = 3e38;
    let values = noise(10 * 8, 3);
    let rows = |past: usize| {
        (
            &keys[past * 8..(past + 1) * 8],
            &values[past * 8..(past + 1) * 8],
        )
    };
    let config = AttentionConfig {
        query_heads: 2,
        kv_heads: 2,
        rope_theta: 10000.,
        max_positions: 64,
    };
    assert!(attend_reference(&q, config, 9, rows).is_err());
    assert!(attend_exact(&q, config, 9, rows).is_err());
    // The same with eight heads to a key/value head (the group path): the score of one head of the group overflows.
    let q = Tensor::new(1, 64, noise(64, 5).iter().map(|x| x * 4.).collect()).unwrap();
    let mut keys = noise(10 * 8, 6);
    keys[5 * 8 + 2] = 3e38;
    let values = noise(10 * 8, 7);
    let rows = |past: usize| {
        (
            &keys[past * 8..(past + 1) * 8],
            &values[past * 8..(past + 1) * 8],
        )
    };
    let config = AttentionConfig {
        query_heads: 8,
        kv_heads: 1,
        rope_theta: 10000.,
        max_positions: 64,
    };
    assert!(attend_reference(&q, config, 9, rows).is_err());
    assert!(matches!(
        attend_exact(&q, config, 9, rows),
        Err(EngineError::NonFinite("attention scores"))
    ));
    // The rows going together (two heads to a key/value head, three rows): a score of a lane that overflows fails the same way, in the cached part and in the rows' own part.
    for (bad, rows_total) in [(5_usize, 3_usize), (11, 3)] {
        let q = Tensor::new(
            rows_total,
            16,
            noise(rows_total * 16, 8).iter().map(|x| x * 4.).collect(),
        )
        .unwrap();
        let mut keys = noise((9 + rows_total) * 8, 9);
        keys[bad * 8 + 2] = 3e38;
        let values = noise((9 + rows_total) * 8, 10);
        let rows = |past: usize| {
            (
                &keys[past * 8..(past + 1) * 8],
                &values[past * 8..(past + 1) * 8],
            )
        };
        let config = AttentionConfig {
            query_heads: 2,
            kv_heads: 1,
            rope_theta: 10000.,
            max_positions: 64,
        };
        assert!(attend_reference(&q, config, 9, rows).is_err());
        assert!(matches!(
            attend_exact(&q, config, 9, rows),
            Err(EngineError::NonFinite("attention scores"))
        ));
    }
}
#[test]
fn the_plain_group_bodies_equal_the_reference_bit_for_bit_too() {
    // The same shapes with the AVX2 bodies switched off (on a CPU without AVX2 these are the only ones): the eight-head group then takes four positions at once.
    for (heads, kv, dim, prefix, tokens) in [
        (32, 4, 128, 37, 1),
        (32, 4, 128, 40, 3),
        (8, 1, 16, 9, 2),
        (12, 2, 8, 5, 2),
        (24, 1, 8, 2, 1),
        (2, 1, 8, 13, 9),
        (8, 2, 16, 12, 11),
        (12, 2, 8, 9, 8),
    ] {
        let (cols, kv_cols) = (heads * dim, kv * dim);
        let seed = (heads * 77 + prefix * 10 + tokens) as u64;
        let q = Tensor::new(tokens, cols, noise(tokens * cols, seed)).unwrap();
        let keys = noise((prefix + tokens) * kv_cols, seed + 1);
        let values = noise((prefix + tokens) * kv_cols, seed + 2);
        let rows = |past: usize| {
            (
                &keys[past * kv_cols..(past + 1) * kv_cols],
                &values[past * kv_cols..(past + 1) * kv_cols],
            )
        };
        let config = AttentionConfig {
            query_heads: heads,
            kv_heads: kv,
            rope_theta: 10000.,
            max_positions: 4096,
        };
        let want = attend_reference(&q, config, prefix, rows).unwrap();
        crate::attend_group::FORCE_PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        let got = attend_exact(&q, config, prefix, rows);
        crate::attend_group::FORCE_PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            bit_words(&got.unwrap().data),
            bit_words(&want.data),
            "{heads} heads, {prefix} cached, {tokens} tokens, plain bodies"
        );
    }
}
#[test]
fn the_rotation_with_one_table_a_position_equals_the_reference_bit_for_bit() {
    for (rows, heads, dim, positions) in [
        (1, 16, 128, vec![0]),
        (1, 16, 128, vec![25]),
        (3, 4, 16, vec![0, 5, 1000]),
        (2, 2, 8, vec![7, 7]),
        (1, 1, 2, vec![3]),
    ] {
        let data = noise(rows * heads * dim, (rows * heads) as u64);
        let mut got = Tensor::new(rows, heads * dim, data.clone()).unwrap();
        let mut want = Tensor::new(rows, heads * dim, data).unwrap();
        rotate_positions(&mut got, dim, &positions, 10000.);
        rotate_positions_reference(&mut want, dim, &positions, 10000.);
        assert_eq!(
            bit_words(&got.data),
            bit_words(&want.data),
            "{rows} rows, {heads} heads of {dim}"
        );
    }
}

/// Angles of the rotary embedding and the bits that musl gives for their sine and cosine (ADR 0093); the first twelve are angles where glibc gives other bits.
const MUSL: [(u32, u32, u32); 16] = [
    (0x3f7953cf, 0x3f53bd13, 0x3f0fe275),
    (0x40d2a1da, 0x3e96da33, 0x3f74a2e1),
    (0x40ae8cfe, 0xbf3ca589, 0x3f2d0e63),
    (0x403fe1a3, 0x3e1262a6, 0xbf7d5ee6),
    (0x3e83172a, 0x3e81a9b4, 0x3f77a79f),
    (0x4290332a, 0x3e1fce60, 0xbf7cdd05),
    (0x42439c59, 0xbf7a7b78, 0x3e5374e5),
    (0x43196510, 0x3f0455bf, 0xbf5b247f),
    (0x41f5ef11, 0xbf1fd010, 0x3f47fd5e),
    (0x4325ba0b, 0x3f339dec, 0xbf366938),
    (0x42983881, 0x3f27489d, 0x3f41c8aa),
    (0x42910fa3, 0xbe8a7e9b, 0xbf7674de),
    (0x40000000, 0x3f68c7b7, 0xbed51133),
    (0x41295bd6, 0xbf6ab759, 0xbecc650e),
    (0x41ac2cfc, 0x3ee78148, 0xbf645608),
    (0x42779ec4, 0xbf4cb9a8, 0x3f19b31d),
];
/// Whole positions (the angle at frequency 1 is the position itself), with the bits that musl gives for their sine and cosine; glibc differs at each.
const MUSL_WHOLE: [(usize, u32, u32); 6] = [
    (34, 0x3f0771f7, 0xbf593be7),
    (98, 0xbf12c928, 0xbf51bce0),
    (193, 0xbf7a7c21, 0xbe536858),
    (270, 0xbe344563, 0x3f7c0075),
    (359, 0x3f41bf19, 0x3f2753b1),
    (467, 0x3f63d5da, 0xbee9784d),
];
#[test]
fn the_sine_and_cosine_of_the_rotation_are_the_bits_that_musl_gives_on_every_system() {
    for (angle, sin, cos) in MUSL {
        let (s, c) = sin_cos(f32::from_bits(angle));
        assert_eq!(
            (s.to_bits(), c.to_bits()),
            (sin, cos),
            "angle {angle:#010x}"
        );
    }
}
#[test]
fn the_rotation_and_its_reference_apply_those_sines_and_cosines() {
    // One head of two values (1, 0) rotated at a whole position: the angle is the position, exactly, and the pair becomes (cosine, sine).
    type Rotate = fn(&mut Tensor, usize, &[usize], f32);
    for (position, sin, cos) in MUSL_WHOLE {
        for rotate in [
            rotate_positions as Rotate,
            rotate_positions_reference as Rotate,
        ] {
            let mut t = Tensor::new(1, 2, vec![1., 0.]).unwrap();
            rotate(&mut t, 2, &[position], 10000.);
            assert_eq!(
                (t.data[0].to_bits(), t.data[1].to_bits()),
                (cos, sin),
                "position {position}"
            );
        }
    }
}

/// Wall time of the side-by-side paths against the reference ones on the shapes of a decode step of OLMoE (run with `--release --ignored --nocapture`).
#[test]
#[ignore = "timing, not a check"]
fn timing_of_the_side_by_side_paths() {
    use std::time::Instant;
    let time = |label: &str, repeat: usize, mut work: Box<dyn FnMut()>| -> f64 {
        work();
        let start = Instant::now();
        for _ in 0..repeat {
            work();
        }
        let ms = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
        println!("{label:<34} {ms:8.4} ms");
        ms
    };
    // The router: 64 rows of 2048.
    let router = noise(64 * 2048, 1);
    let input = noise(2048, 2);
    let mut out = vec![0_f32; 64];
    let reference = time(
        "router, one row at a time",
        2000,
        Box::new({
            let (router, input) = (router.clone(), input.clone());
            move || {
                let mut sink = [0_f32; 64];
                for (value, row) in sink.iter_mut().zip(router.as_chunks::<2048>().0.iter()) {
                    *value = dot_reference(row, &input);
                }
                std::hint::black_box(sink);
            }
        }),
    );
    let exact = time(
        "router, eight rows at a time",
        2000,
        Box::new({
            let (router, input) = (router.clone(), input.clone());
            move || {
                let mut sink = [0_f32; 64];
                crate::exact::dot_rows(&router, &input, &mut sink);
                std::hint::black_box(sink);
            }
        }),
    );
    out[0] = reference as f32 / exact as f32;
    println!("  -> router speed-up x{:.2}", out[0]);
    let router_t = crate::exact::transpose(&router, 64, 2048);
    let transposed = time(
        "router, transposed 32 at a time",
        2000,
        Box::new({
            let (router_t, input) = (router_t.clone(), input.clone());
            move || {
                let mut sink = [0_f32; 64];
                crate::exact::project_transposed(&router_t, &input, &mut sink);
                std::hint::black_box(sink);
            }
        }),
    );
    println!(
        "  -> router transposed speed-up x{:.2}",
        reference / transposed
    );
    // The scores of one layer of a decode step: 16 heads of 128, 25 cached positions.
    let (heads, dim, prefix) = (16, 128, 25);
    let cols = heads * dim;
    let q = Tensor::new(1, cols, noise(cols, 3)).unwrap();
    let keys = noise((prefix + 1) * cols, 4);
    let values = noise((prefix + 1) * cols, 5);
    let config = AttentionConfig {
        query_heads: heads,
        kv_heads: heads,
        rope_theta: 10000.,
        max_positions: 4096,
    };
    let rows = |past: usize| {
        (
            &keys[past * cols..(past + 1) * cols],
            &values[past * cols..(past + 1) * cols],
        )
    };
    let a = time(
        "attention, one position at a time",
        500,
        Box::new(|| {
            std::hint::black_box(attend_reference(&q, config, prefix, rows).unwrap());
        }),
    );
    let b = time(
        "attention, eight positions at a time",
        500,
        Box::new(|| {
            std::hint::black_box(attend_exact(&q, config, prefix, rows).unwrap());
        }),
    );
    println!("  -> attention speed-up x{:.2}", a / b);
    // The rotary embedding of the query: 16 heads of 128.
    let data = noise(cols, 6);
    let a = time(
        "rotation, a table for each head",
        2000,
        Box::new({
            let data = data.clone();
            move || {
                let mut t = Tensor::new(1, cols, data.clone()).unwrap();
                rotate_positions_reference(&mut t, dim, &[25], 10000.);
                std::hint::black_box(t);
            }
        }),
    );
    let b = time(
        "rotation, one table for the row",
        2000,
        Box::new({
            let data = data.clone();
            move || {
                let mut t = Tensor::new(1, cols, data.clone()).unwrap();
                rotate_positions(&mut t, dim, &[25], 10000.);
                std::hint::black_box(t);
            }
        }),
    );
    println!("  -> rotation speed-up x{:.2}", a / b);
}

#[test]
#[ignore = "timing, not a check"]
fn timing_of_the_parts_of_the_attention() {
    use std::time::Instant;
    let (heads, dim, positions) = (16, 128, 26);
    let cols = heads * dim;
    let query = noise(cols, 3);
    let keys = noise(positions * cols, 4);
    let values = noise(positions * cols, 5);
    let mut scores = vec![0_f32; positions];
    let repeat = 2000;
    // The scores, one dot product at a time.
    let start = Instant::now();
    for _ in 0..repeat {
        for head in 0..heads {
            let q = &query[head * dim..(head + 1) * dim];
            for (past, score) in scores.iter_mut().enumerate() {
                *score = dot_reference(
                    q,
                    &keys[past * cols + head * dim..past * cols + (head + 1) * dim],
                ) * 0.088;
            }
            std::hint::black_box(&scores);
        }
    }
    let one = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
    // The scores, eight positions at a time.
    let start = Instant::now();
    for _ in 0..repeat {
        for head in 0..heads {
            let q = &query[head * dim..(head + 1) * dim];
            let mut past = 0;
            while past + 8 <= positions {
                let ks: [&[f32]; 8] = std::array::from_fn(|j| {
                    &keys[(past + j) * cols + head * dim..(past + j) * cols + (head + 1) * dim]
                });
                let d = crate::exact::dot_eight(q, ks);
                for (s, v) in scores[past..past + 8].iter_mut().zip(d) {
                    *s = v * 0.088;
                }
                past += 8;
            }
            for p in past..positions {
                scores[p] =
                    dot_reference(q, &keys[p * cols + head * dim..p * cols + (head + 1) * dim])
                        * 0.088;
            }
            std::hint::black_box(&scores);
        }
    }
    let eight = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
    // The softmax with two exponentials a score, and with one.
    let start = Instant::now();
    for _ in 0..repeat {
        for _ in 0..heads {
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = scores
                .iter()
                .map(|s| (f64::from(*s) - f64::from(max)).exp())
                .sum();
            let mut acc = 0_f32;
            for s in &scores {
                acc += ((f64::from(*s) - f64::from(max)).exp() / sum) as f32;
            }
            std::hint::black_box(acc);
        }
    }
    let twice = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
    let mut exps = vec![0_f64; positions];
    let start = Instant::now();
    for _ in 0..repeat {
        for _ in 0..heads {
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (e, s) in exps.iter_mut().zip(&scores) {
                *e = (f64::from(*s) - f64::from(max)).exp();
            }
            let sum: f64 = exps.iter().sum();
            let mut acc = 0_f32;
            for e in &exps {
                acc += (e / sum) as f32;
            }
            std::hint::black_box(acc);
        }
    }
    let once = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
    // The weighted values.
    let mut context = vec![0_f32; cols];
    let start = Instant::now();
    for _ in 0..repeat {
        for head in 0..heads {
            let out = &mut context[head * dim..(head + 1) * dim];
            for past in 0..positions {
                let p = scores[past];
                let v = &values[past * cols + head * dim..past * cols + (head + 1) * dim];
                for (o, x) in out.iter_mut().zip(v) {
                    *o += p * x;
                }
            }
        }
        std::hint::black_box(&context);
    }
    let weighted = start.elapsed().as_secs_f64() * 1000. / repeat as f64;
    println!(
        "scores one at a time {one:.4} ms, eight at a time {eight:.4} ms; softmax two exp {twice:.4} ms, one exp {once:.4} ms; weighted values {weighted:.4} ms"
    );
}

/// The attention of a layer written out in f64 straight from its definition: the four matrices, the norms of the query and the key (over
/// every head on its own when the weights are as wide as a head, over the whole row otherwise), split-half rotary embedding, grouped
/// heads, causal softmax. One row of output for each token of `x`.
fn plain_attention(
    x: &Tensor,
    weights: [&Tensor; 4],
    norms: (&[f32], &[f32]),
    epsilon: f64,
    heads: usize,
    kv_heads: usize,
    theta: f64,
) -> Vec<Vec<f64>> {
    let [wq, wk, wv, wo] = weights;
    let dim = wq.rows() / heads;
    let times = |w: &Tensor, t: &[f64]| -> Vec<f64> {
        (0..w.rows())
            .map(|r| {
                (0..w.cols())
                    .map(|c| f64::from(w.data()[r * w.cols() + c]) * t[c])
                    .sum()
            })
            .collect()
    };
    let norm = |v: &mut [f64], weights: &[f32]| {
        for chunk in v.chunks_exact_mut(weights.len()) {
            let mean = chunk.iter().map(|a| a * a).sum::<f64>() / chunk.len() as f64;
            let scale = (mean + epsilon).sqrt().recip();
            for (a, w) in chunk.iter_mut().zip(weights) {
                *a = *a * scale * f64::from(*w);
            }
        }
    };
    let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..x.rows() {
        let input: Vec<f64> = x.data()[t * x.cols()..(t + 1) * x.cols()]
            .iter()
            .map(|a| f64::from(*a))
            .collect();
        let (mut q, mut k, v) = (times(wq, &input), times(wk, &input), times(wv, &input));
        norm(&mut q, norms.0);
        norm(&mut k, norms.1);
        for vector in [&mut q, &mut k] {
            for head in vector.chunks_exact_mut(dim) {
                for i in 0..dim / 2 {
                    let angle = t as f64 * theta.powf(-((2 * i) as f64) / dim as f64);
                    let (sin, cos) = angle.sin_cos();
                    let (a, b) = (head[i], head[i + dim / 2]);
                    head[i] = a * cos - b * sin;
                    head[i + dim / 2] = b * cos + a * sin;
                }
            }
        }
        qs.push(q);
        ks.push(k);
        vs.push(v);
    }
    (0..x.rows())
        .map(|t| {
            let mut context = vec![0.; wq.rows()];
            for head in 0..heads {
                let group = head / (heads / kv_heads);
                let query = &qs[t][head * dim..(head + 1) * dim];
                let scores: Vec<f64> = (0..=t)
                    .map(|j| {
                        query
                            .iter()
                            .zip(&ks[j][group * dim..(group + 1) * dim])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / (dim as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for (j, e) in exps.iter().enumerate() {
                    for i in 0..dim {
                        context[head * dim + i] += e / sum * vs[j][group * dim + i];
                    }
                }
            }
            times(wo, &context)
        })
        .collect()
}
#[test]
fn a_head_wider_than_the_hidden_size_over_the_heads_matches_a_plain_version_with_either_norm() {
    // Qwen3-30B-A3B in small: 4 query heads and 2 key heads of 4 over a hidden size of 8, so the query matrix (16 rows) is wider than
    // the hidden size and the output matrix reads 16 columns back to 8 rows.
    let (hidden, heads, kv_heads, dim, tokens) = (8usize, 4usize, 2usize, 4usize, 5usize);
    let scaled = |count: usize, seed: u64| -> Vec<f32> {
        noise(count, seed).into_iter().map(|x| x * 0.6).collect()
    };
    let around_one = |count: usize, seed: u64| -> Vec<f32> {
        noise(count, seed)
            .into_iter()
            .map(|x| 1. + 0.5 * x)
            .collect()
    };
    let weights = || {
        [
            Tensor::new(heads * dim, hidden, scaled(heads * dim * hidden, 1)).unwrap(),
            Tensor::new(kv_heads * dim, hidden, scaled(kv_heads * dim * hidden, 2)).unwrap(),
            Tensor::new(kv_heads * dim, hidden, scaled(kv_heads * dim * hidden, 3)).unwrap(),
            Tensor::new(hidden, heads * dim, scaled(hidden * heads * dim, 4)).unwrap(),
        ]
    };
    let config = AttentionConfig {
        query_heads: heads,
        kv_heads,
        rope_theta: 1_000_000.,
        max_positions: 16,
    };
    let x = Tensor::new(tokens, hidden, noise(tokens * hidden, 5)).unwrap();
    let epsilon = 1e-6_f32;
    // (query norm, key norm): each head on its own (Qwen3), then the whole projection (OLMoE).
    for (query_norm, key_norm) in [
        (around_one(dim, 6), around_one(dim, 7)),
        (around_one(heads * dim, 8), around_one(kv_heads * dim, 9)),
    ] {
        let layer = CausalAttention::new(
            config,
            weights(),
            Some(RmsNorm::new(query_norm.clone(), epsilon).unwrap()),
            Some(RmsNorm::new(key_norm.clone(), epsilon).unwrap()),
        )
        .unwrap();
        let [wq, wk, wv, wo] = weights();
        let plain = plain_attention(
            &x,
            [&wq, &wk, &wv, &wo],
            (&query_norm, &key_norm),
            f64::from(epsilon),
            heads,
            kv_heads,
            1_000_000.,
        );
        let out = layer.forward(&x, 0, 1 << 20).unwrap();
        assert_eq!((out.rows(), out.cols()), (tokens, hidden));
        for (t, expected) in plain.iter().enumerate() {
            for (i, e) in expected.iter().enumerate() {
                let got = f64::from(out.data()[t * hidden + i]);
                assert!(
                    (got - e).abs() < 2e-5,
                    "token {t} value {i}: {got} against {e}"
                );
            }
        }
        // The cached steps give the rows of the one-shot forward, and the batch step the rows of each session's own step.
        let rows_of = |from: usize, to: usize| {
            Tensor::new(
                to - from,
                hidden,
                x.data()[from * hidden..to * hidden].to_vec(),
            )
            .unwrap()
        };
        let mut one_by_one = layer.session(16, 1 << 20).unwrap();
        for t in 0..tokens {
            let step = one_by_one.append(&rows_of(t, t + 1), 1 << 20).unwrap();
            for (a, b) in step
                .data()
                .iter()
                .zip(&out.data()[t * hidden..(t + 1) * hidden])
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
        let (mut a, mut b) = (
            layer.session(16, 1 << 20).unwrap(),
            layer.session(16, 1 << 20).unwrap(),
        );
        b.append(&rows_of(0, 2), 1 << 20).unwrap();
        let (mut own_a, mut own_b) = (
            layer.session(16, 1 << 20).unwrap(),
            layer.session(16, 1 << 20).unwrap(),
        );
        own_b.append(&rows_of(0, 2), 1 << 20).unwrap();
        let (batch, pending) = layer
            .attend_next_tokens(&[&a, &b], &rows_of(2, 4), 1 << 20)
            .unwrap();
        a.commit(&pending, 0).unwrap();
        b.commit(&pending, 1).unwrap();
        let alone_a = own_a.append(&rows_of(2, 3), 1 << 20).unwrap();
        let alone_b = own_b.append(&rows_of(3, 4), 1 << 20).unwrap();
        assert_eq!(
            bit_words(&batch.data()[..hidden]),
            bit_words(alone_a.data())
        );
        assert_eq!(
            bit_words(&batch.data()[hidden..]),
            bit_words(alone_b.data())
        );
        assert_eq!((a.len(), b.len()), (1, 3));
    }
    // A matrix of another shape, or a norm of neither width, is refused.
    let [wq, wk, wv, _] = weights();
    let square = Tensor::new(hidden, hidden, scaled(hidden * hidden, 10)).unwrap();
    assert!(CausalAttention::new(config, [wq, wk, wv, square], None, None).is_err());
    for width in [3, hidden, kv_heads * dim + 1] {
        let norm = || Some(RmsNorm::new(vec![1.; width], 1e-6).unwrap());
        assert!(
            CausalAttention::new(config, weights(), norm(), None).is_err(),
            "query norm of {width}"
        );
    }
    assert!(
        CausalAttention::new(
            config,
            weights(),
            None,
            Some(RmsNorm::new(vec![1.; 5], 1e-6).unwrap())
        )
        .is_err()
    );
}

#[cfg(feature = "bf16-cpu")]
#[test]
fn an_attention_with_low_bit_copies_is_a_small_approximation_the_same_for_tokens_alone_and_together_and_for_any_thread_count()
 {
    use crate::bf16::{
        Bf16Tensor,
        select::{LowBitFit, LowBitMatrix},
    };
    use std::sync::Arc;
    // Qwen3's geometry at a smaller size (ADR 0098): 8 query heads and 2 key/value heads of 32 over a hidden size of 128, so the output matrix reads the query width back.
    let (hidden, heads, kv_heads, dim) = (128usize, 8usize, 2usize, 32usize);
    let shapes = [
        (heads * dim, hidden),
        (kv_heads * dim, hidden),
        (kv_heads * dim, hidden),
        (hidden, heads * dim),
    ];
    let words: Vec<Vec<u16>> = shapes
        .iter()
        .enumerate()
        .map(|(i, &(r, c))| {
            noise(r * c, 100 + i as u64)
                .iter()
                .map(|v| ((v * 0.2).to_bits() >> 16) as u16)
                .collect()
        })
        .collect();
    let config = AttentionConfig {
        query_heads: heads,
        kv_heads,
        rope_theta: 10000.,
        max_positions: 64,
    };
    let norm = || Some(RmsNorm::new(vec![1.; dim], 1e-6).unwrap());
    let exact = CausalAttention::new_bf16(
        config,
        std::array::from_fn(|i| {
            Bf16Tensor::new(shapes[i].0, shapes[i].1, words[i].clone(), usize::MAX).unwrap()
        }),
        norm(),
        norm(),
    )
    .unwrap();
    let copies: [Arc<LowBitMatrix>; 4] = std::array::from_fn(|i| {
        Arc::new(
            LowBitMatrix::from_words(5, LowBitFit::Largest, shapes[i].0, shapes[i].1, &words[i])
                .unwrap(),
        )
    });
    let low = CausalAttention::new_lowbit(config, copies, norm(), norm()).unwrap();
    // The codes of a narrow row are padded to whole vectors, so a tiny matrix is not a third of the BF16 words (Qwen3's are 0.32); it is smaller.
    assert!(low.payload_bytes().unwrap() < exact.payload_bytes().unwrap());
    let tokens = 7;
    let input = Tensor::new(tokens, hidden, noise(tokens * hidden, 7)).unwrap();
    let together = low
        .session(16, usize::MAX)
        .unwrap()
        .append(&input, usize::MAX)
        .unwrap();
    let reference = exact
        .session(16, usize::MAX)
        .unwrap()
        .append(&input, usize::MAX)
        .unwrap();
    // An approximation of the BF16 attention: not its bits, and not far off.
    let diff: Vec<f32> = together
        .data()
        .iter()
        .zip(reference.data())
        .map(|(a, b)| a - b)
        .collect();
    let rms =
        |v: &[f32]| (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let error = rms(&diff) / rms(reference.data());
    assert!(error > 1e-4 && error < 0.1, "{error}");
    // The tokens one after the other (the decode steps) are the tokens together (the prompt step).
    let mut session = low.session(16, usize::MAX).unwrap();
    let mut alone = Vec::new();
    for t in 0..tokens {
        let row = Tensor::new(
            1,
            hidden,
            input.data()[t * hidden..(t + 1) * hidden].to_vec(),
        )
        .unwrap();
        alone.extend_from_slice(session.append(&row, usize::MAX).unwrap().data());
    }
    assert_eq!(bit_words(&alone), bit_words(together.data()));
    // Any thread count gives the same bits.
    #[cfg(feature = "faer-cpu")]
    for threads in 1..=4 {
        let mut other = CausalAttention::new_lowbit(
            config,
            std::array::from_fn(|i| {
                Arc::new(
                    LowBitMatrix::from_words(
                        5,
                        LowBitFit::Largest,
                        shapes[i].0,
                        shapes[i].1,
                        &words[i],
                    )
                    .unwrap(),
                )
            }),
            norm(),
            norm(),
        )
        .unwrap();
        other.set_projection_kernel(ProjectionKernel::faer_threads(threads).unwrap());
        let got = other
            .session(16, usize::MAX)
            .unwrap()
            .append(&input, usize::MAX)
            .unwrap();
        assert_eq!(
            bit_words(got.data()),
            bit_words(together.data()),
            "{threads} threads"
        );
    }
    // The setting of the lab switch is read back and refuses bits outside 2 to 5 (it is not used here: the tests run side by side).
    assert!(crate::set_dense_lowbit(Some([4, 4, 6, 5])).is_err());
    assert!(crate::set_dense_lowbit(Some([1, 4, 5, 5])).is_err());
}

/// A layer of 8 query heads of 8, 2 key/value heads, a hidden size of 32, with per-head norms, from noise.
fn sharded_layer() -> (AttentionConfig, [Tensor; 4], RmsNorm, RmsNorm) {
    let config = AttentionConfig {
        query_heads: 8,
        kv_heads: 2,
        rope_theta: 10000.,
        max_positions: 64,
    };
    let weights = [
        matrix(64, 32, &noise(64 * 32, 1)),
        matrix(16, 32, &noise(16 * 32, 2)),
        matrix(16, 32, &noise(16 * 32, 3)),
        matrix(32, 64, &noise(32 * 64, 4)),
    ];
    let norm =
        |seed| RmsNorm::new(noise(8, seed).iter().map(|x| 1. + x * 0.3).collect(), 1e-6).unwrap();
    (config, weights, norm(5), norm(6))
}

fn copy_of(norm: &RmsNorm) -> RmsNorm {
    RmsNorm::new(norm.weights.clone(), norm.epsilon).unwrap()
}

fn whole_layer(
    config: AttentionConfig,
    weights: &[Tensor; 4],
    q: &RmsNorm,
    k: &RmsNorm,
) -> CausalAttention {
    CausalAttention::new(
        config,
        [
            weights[0].clone(),
            weights[1].clone(),
            weights[2].clone(),
            weights[3].clone(),
        ],
        Some(copy_of(q)),
        Some(copy_of(k)),
    )
    .unwrap()
}

#[test]
fn the_heads_of_a_layer_split_into_shards_that_sit_in_a_group_or_hold_whole_groups_and_other_splits_are_refused()
 {
    let config = AttentionConfig {
        query_heads: 32,
        kv_heads: 4,
        rope_theta: 10000.,
        max_positions: 64,
    };
    // Qwen3-30B-A3B: 32 heads of 128, 4 key/value heads, so groups of 8. Sixteen shards of 2 heads sit inside a group.
    let r = config.head_range(5, 16).unwrap();
    assert_eq!(
        (r.query_start, r.query_heads, r.kv_start, r.kv_heads),
        (10, 2, 1, 1)
    );
    assert_eq!(
        config.head_range(15, 16).unwrap(),
        HeadRange {
            query_start: 30,
            query_heads: 2,
            kv_start: 3,
            kv_heads: 1
        }
    );
    // Four shards of 8 heads are one group each, two shards hold two groups each, one shard holds all.
    assert_eq!(
        config.head_range(2, 4).unwrap(),
        HeadRange {
            query_start: 16,
            query_heads: 8,
            kv_start: 2,
            kv_heads: 1
        }
    );
    assert_eq!(
        config.head_range(1, 2).unwrap(),
        HeadRange {
            query_start: 16,
            query_heads: 16,
            kv_start: 2,
            kv_heads: 2
        }
    );
    assert_eq!(
        config.head_range(0, 1).unwrap(),
        HeadRange {
            query_start: 0,
            query_heads: 32,
            kv_start: 0,
            kv_heads: 4
        }
    );
    for (shard, shards) in [(0, 0), (4, 4), (0, 3), (0, 64)] {
        assert!(
            config.head_range(shard, shards).is_err(),
            "{shard} of {shards}"
        );
    }
    // Every head is served by exactly one shard, in order, and reads the key/value head of its group.
    for shards in [1, 2, 4, 8, 16, 32] {
        let mut next = 0;
        for shard in 0..shards {
            let r = config.head_range(shard, shards).unwrap();
            assert_eq!(r.query_start, next);
            for head in r.query_start..r.query_start + r.query_heads {
                let kv = head / (config.query_heads / config.kv_heads);
                assert!(
                    (r.kv_start..r.kv_start + r.kv_heads).contains(&kv),
                    "head {head} of shard {shard}/{shards}"
                );
            }
            next += r.query_heads;
        }
        assert_eq!(next, 32);
    }
    // A head count that does not divide, or a shard of 3 heads in a group of 4, is refused.
    let odd = AttentionConfig {
        query_heads: 12,
        kv_heads: 3,
        rope_theta: 10000.,
        max_positions: 64,
    };
    assert!(odd.head_range(0, 4).is_err());
}

#[test]
fn the_outputs_of_the_shards_add_up_to_the_output_of_the_layer_for_tokens_alone_and_in_chunks() {
    let (config, weights, q, k) = sharded_layer();
    let whole = whole_layer(config, &weights, &q, &k);
    // Chunks of 3, 1, 1, 2, 1 tokens: a prompt, decode steps, a verification pass.
    let chunks = [3, 1, 1, 2, 1];
    for shards in [1, 2, 4, 8] {
        let layers: Vec<CausalAttention> = (0..shards)
            .map(|i| {
                CausalAttention::shard_f32(config, &weights, Some(&q), Some(&k), i, shards).unwrap()
            })
            .collect();
        let mut full = whole.session(16, 1 << 20).unwrap();
        let mut parts: Vec<_> = layers
            .iter()
            .map(|l| l.session(16, 1 << 20).unwrap())
            .collect();
        for (n, tokens) in chunks.iter().enumerate() {
            let input = matrix(*tokens, 32, &noise(tokens * 32, 100 + n as u64));
            let expected = full.append(&input, 1 << 20).unwrap();
            let mut sum = vec![0f32; tokens * 32];
            for part in &mut parts {
                let out = part.append(&input, 1 << 20).unwrap();
                for (s, x) in sum.iter_mut().zip(out.data()) {
                    *s += x;
                }
            }
            let scale = expected.data().iter().fold(0f32, |m, x| m.max(x.abs()));
            let worst = sum
                .iter()
                .zip(expected.data())
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                worst <= 1e-5 * scale.max(1.),
                "{shards} shards, chunk {n}: {worst} against a scale of {scale}"
            );
        }
        assert!(parts.iter().all(|p| p.len() == 8) && full.len() == 8);
    }
}

#[test]
fn a_session_taken_back_to_a_length_gives_what_it_gave_the_first_time_and_advance_only_counts() {
    let (config, weights, q, k) = sharded_layer();
    let layer = CausalAttention::shard_f32(config, &weights, Some(&q), Some(&k), 3, 4).unwrap();
    let mut a = layer.session(16, 1 << 20).unwrap();
    let mut b = layer.session(16, 1 << 20).unwrap();
    let rows = |n: usize, seed: u64| matrix(n, 32, &noise(n * 32, seed));
    let first = rows(3, 7);
    a.append(&first, 1 << 20).unwrap();
    b.append(&first, 1 << 20).unwrap();
    // Five more tokens in one pass, then back to three positions, then the two the pass would have accepted, then another.
    a.append(&rows(5, 8), 1 << 20).unwrap();
    assert_eq!(a.len(), 8);
    a.truncate(3).unwrap();
    assert_eq!(a.len(), 3);
    assert!(a.truncate(4).is_err());
    let again = rows(2, 9);
    let (x, y) = (
        a.append(&again, 1 << 20).unwrap(),
        b.append(&again, 1 << 20).unwrap(),
    );
    assert_eq!(
        bit_words(x.data()),
        bit_words(y.data()),
        "after a rollback the session is the one that never held the rejected tokens"
    );
    let next = rows(1, 10);
    assert_eq!(
        bit_words(a.append(&next, 1 << 20).unwrap().data()),
        bit_words(b.append(&next, 1 << 20).unwrap().data())
    );
    // `advance` moves the position and nothing else; it cannot pass the capacity.
    let mut c = layer.session(4, 1 << 20).unwrap();
    c.advance(3).unwrap();
    assert_eq!(c.len(), 3);
    assert!(c.advance(2).is_err());
    c.advance(1).unwrap();
    assert_eq!(c.len(), 4);
}

#[cfg(feature = "bf16-cpu")]
#[test]
fn the_bf16_shards_add_up_to_the_bf16_layer_and_a_norm_over_the_whole_projection_cannot_be_split() {
    use crate::bf16::Bf16Tensor;
    let (config, weights, q, k) = sharded_layer();
    let to_bf16 = |t: &Tensor| {
        let words: Vec<u16> = t
            .data()
            .iter()
            .map(|x| (x.to_bits() >> 16) as u16)
            .collect();
        Bf16Tensor::new(t.rows(), t.cols(), words, t.rows() * t.cols() * 2).unwrap()
    };
    let bf = [
        to_bf16(&weights[0]),
        to_bf16(&weights[1]),
        to_bf16(&weights[2]),
        to_bf16(&weights[3]),
    ];
    let whole = CausalAttention::new_bf16(
        config,
        [
            to_bf16(&weights[0]),
            to_bf16(&weights[1]),
            to_bf16(&weights[2]),
            to_bf16(&weights[3]),
        ],
        Some(copy_of(&q)),
        Some(copy_of(&k)),
    )
    .unwrap();
    for shards in [2, 8] {
        let mut full = whole.session(16, 1 << 20).unwrap();
        let layers: Vec<_> = (0..shards)
            .map(|i| {
                CausalAttention::shard_bf16(config, &bf, Some(&q), Some(&k), i, shards).unwrap()
            })
            .collect();
        let mut parts: Vec<_> = layers
            .iter()
            .map(|l| l.session(16, 1 << 20).unwrap())
            .collect();
        for (n, tokens) in [4, 1, 1].iter().enumerate() {
            let input = matrix(*tokens, 32, &noise(tokens * 32, 50 + n as u64));
            let expected = full.append(&input, 1 << 20).unwrap();
            let mut sum = vec![0f32; tokens * 32];
            for part in &mut parts {
                for (s, x) in sum
                    .iter_mut()
                    .zip(part.append(&input, 1 << 20).unwrap().data())
                {
                    *s += x;
                }
            }
            let scale = expected.data().iter().fold(0f32, |m, x| m.max(x.abs()));
            let worst = sum
                .iter()
                .zip(expected.data())
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                worst <= 1e-4 * scale.max(1.),
                "{shards} shards, chunk {n}: {worst} against {scale}"
            );
        }
    }
    // A norm over the whole projection (OLMoE) is refused.
    let wide = RmsNorm::new(vec![1.; 64], 1e-6).unwrap();
    assert!(CausalAttention::shard_f32(config, &weights, Some(&wide), Some(&k), 0, 2).is_err());
}
