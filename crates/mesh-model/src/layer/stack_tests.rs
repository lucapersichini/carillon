use super::*;
use mesh_engine::AttentionConfig;
fn layer(h: usize, kv_heads: usize, positions: usize, zero: bool) -> DecoderLayer {
    let q_heads = if h == 4 { 2 } else { 1 };
    let d = h / q_heads * kv_heads;
    let weight = |rows| {
        Tensor::new(
            rows,
            h,
            (0..rows * h)
                .map(|i| if !zero && i / h == i % h { 1. } else { 0. })
                .collect(),
        )
        .unwrap()
    };
    DecoderLayer::new(
        CausalAttention::new(
            AttentionConfig {
                query_heads: q_heads,
                kv_heads,
                rope_theta: 10000.,
                max_positions: positions,
            },
            [weight(h), weight(d), weight(d), weight(h)],
            None,
            None,
        )
        .unwrap(),
        RmsNorm::new(vec![1.; h], 1.).unwrap(),
        RmsNorm::new(vec![1.; h], 1.).unwrap(),
        Tensor::new(2, h, vec![0.; 2 * h]).unwrap(),
        2,
        RoutingNormalization::FullSoftmax,
    )
    .unwrap()
}
fn provider(layer: usize, id: usize, x: &[f32]) -> Result<Vec<f32>> {
    Ok(x.iter()
        .map(|v| v * ((layer + 1) * (id + 2)) as f32)
        .collect())
}
fn tensor(rows: usize, h: usize, v: &[f32]) -> Tensor {
    Tensor::new(rows, h, v.to_vec()).unwrap()
}
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-5 + 1e-5 * y.abs(), "{x} != {y}");
    }
}
#[test]
fn independent_analytic_three_layer_residual_formula() {
    let stack = DecoderStack::new((0..3).map(|_| layer(2, 1, 8, true)).collect()).unwrap();
    let input = tensor(2, 2, &[0.2, 0.7, -0.4, 0.3]);
    let mut expected = input.data().to_vec();
    for l in 0..3 {
        for row in expected.as_chunks_mut::<2>().0 {
            let scale = (1. + (f64::from(row[0]).powi(2) + f64::from(row[1]).powi(2)) / 2.).sqrt();
            for v in row {
                *v = (f64::from(*v) * (1. + 2.5 * (l + 1) as f64 / scale)) as f32;
            }
        }
    }
    close(
        stack
            .forward(&input, stack.workspace_bytes(2).unwrap(), provider)
            .unwrap()
            .data(),
        &expected,
    );
}
#[test]
fn full_tokenwise_and_mixed_gqa_mha_stacks_have_identical_outputs_and_positions() {
    let stack = DecoderStack::new(vec![
        layer(4, 1, 8, false),
        layer(4, 2, 8, false),
        layer(4, 1, 8, false),
    ])
    .unwrap();
    let input = tensor(
        4,
        4,
        &[
            0.1, 0.2, -0.4, 0.8, 1., 0., 2., 1., 0.3, -0.2, 0.5, 0.7, 0.1, 0.3, 0.2, -0.4,
        ],
    );
    let full = stack.forward(&input, 100000, provider).unwrap();
    assert_eq!(stack.cache_payload_bytes(4).unwrap(), 256);
    for chunks in [vec![1; 4], vec![2, 1, 1], vec![4]] {
        let mut s = stack.session(4, 256).unwrap();
        let mut start = 0;
        for n in chunks {
            let out = s
                .append(
                    &tensor(n, 4, &input.data()[start * 4..(start + n) * 4]),
                    s.workspace_bytes(n).unwrap(),
                    provider,
                )
                .unwrap();
            close(out.data(), &full.data()[start * 4..(start + n) * 4]);
            start += n;
            assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![start; 3]);
            assert_eq!(s.cache_payload_bytes(), 256);
        }
        assert_eq!(s.capacity(), 4);
        assert_eq!(s.len(), 4);
    }
}
#[test]
fn last_layer_late_failure_preserves_all_previous_prefixes_without_replay() {
    let stack = DecoderStack::new((0..3).map(|_| layer(2, 1, 8, false)).collect()).unwrap();
    let input = tensor(3, 2, &[0.1, 0.4, 0.3, 0.2, -0.1, 0.8]);
    let mut s = stack.session(3, 144).unwrap();
    s.append(&tensor(1, 2, &input.data()[..2]), 100000, provider)
        .unwrap();
    let mut calls = Vec::new();
    let mut last_calls = 0;
    let failed = s.append(&tensor(2, 2, &input.data()[2..]), 100000, |l, id, x| {
        calls.push((l, id));
        if l == 2 {
            last_calls += 1;
        }
        if last_calls == 3 {
            Err("last layer unavailable".into())
        } else {
            provider(l, id, x)
        }
    });
    assert!(
        failed
            .unwrap_err()
            .to_string()
            .contains("last layer unavailable")
    );
    assert_eq!(calls.len(), 11);
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![1; 3]);
    let full = stack.forward(&input, 100000, provider).unwrap();
    close(
        s.append(&tensor(2, 2, &input.data()[2..]), 100000, provider)
            .unwrap()
            .data(),
        &full.data()[2..],
    );
}
#[test]
fn final_residual_numeric_failure_does_not_commit_earlier_layers() {
    let stack = DecoderStack::new((0..3).map(|_| layer(2, 1, 8, true)).collect()).unwrap();
    let mut s = stack.session(1, 48).unwrap();
    let err = s
        .append(&tensor(1, 2, &[f32::MAX; 2]), 100000, |l, _, _| {
            Ok(vec![if l == 2 { f32::MAX } else { 0. }; 2])
        })
        .unwrap_err();
    assert!(err.to_string().contains("nonfinite decoder residual"));
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![0; 3]);
}
#[test]
fn aggregate_cache_scratch_and_context_admission_precede_provider_calls() {
    let stack = DecoderStack::new(vec![layer(2, 1, 8, false), layer(2, 1, 2, false)]).unwrap();
    assert!(stack.session(3, 100000).is_err());
    assert!(stack.session(0, 100000).is_err());
    assert!(stack.session(2, 63).is_err());
    let mut s = stack.session(2, 64).unwrap();
    let input = tensor(1, 2, &[0.2, 0.7]);
    let needed = s.workspace_bytes(1).unwrap();
    assert!(
        s.append(&input, needed - 1, |_, _, _| panic!("preflight required"))
            .is_err()
    );
    assert!(
        s.append(&tensor(1, 3, &[0.; 3]), 100000, |_, _, _| panic!(
            "wrong width"
        ))
        .is_err()
    );
    assert!(
        stack
            .forward(
                &input,
                stack.workspace_bytes(1).unwrap() - 1,
                |_, _, _| panic!("full preflight")
            )
            .is_err()
    );
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![0; 2]);
    s.append(&tensor(2, 2, &[0.; 4]), 100000, provider).unwrap();
    assert!(
        s.append(&input, 100000, |_, _, _| panic!("full context"))
            .is_err()
    );
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![2; 2]);
}
#[test]
fn reset_and_independent_sessions_do_not_share_state() {
    let stack = DecoderStack::new(vec![layer(2, 1, 8, false), layer(2, 1, 8, false)]).unwrap();
    let mut a = stack.session(3, 96).unwrap();
    let mut b = stack.session(3, 96).unwrap();
    a.append(&tensor(2, 2, &[1., 2., 3., 4.]), 100000, provider)
        .unwrap();
    let input = tensor(1, 2, &[0.2, 0.3]);
    let full = stack.forward(&input, 100000, provider).unwrap();
    close(
        b.append(&input, 100000, provider).unwrap().data(),
        full.data(),
    );
    a.reset();
    assert!(a.is_empty());
    assert_eq!(a.cache_payload_bytes(), 96);
    close(
        a.append(&input, 100000, provider).unwrap().data(),
        full.data(),
    );
    assert_eq!(b.layer_positions().collect::<Vec<_>>(), vec![1; 2]);
}
#[test]
fn layer_count_widths_and_maximum_continuation_depth_are_bounded() {
    assert!(DecoderStack::new(vec![]).is_err());
    assert!(DecoderStack::new((0..129).map(|_| layer(2, 1, 1, true)).collect()).is_err());
    assert!(DecoderStack::new(vec![layer(2, 1, 1, true), layer(4, 1, 1, true)]).is_err());
    let stack = DecoderStack::new((0..32).map(|_| layer(2, 1, 1, true)).collect()).unwrap();
    let mut s = stack.session(1, 512).unwrap();
    s.append(&tensor(1, 2, &[0.1, -0.2]), 100000, |_, _, _| {
        Ok(vec![0.; 2])
    })
    .unwrap();
    assert_eq!(stack.layer_count(), 32);
    assert!(s.layer_positions().all(|n| n == 1));
}

#[test]
fn downstream_head_failure_preserves_nonempty_prefix_then_explicit_retry_matches() {
    use mesh_engine::OutputHead;
    let stack = DecoderStack::new(vec![layer(2, 1, 8, false), layer(2, 1, 8, false)]).unwrap();
    let head = OutputHead::new(
        RmsNorm::new(vec![1.; 2], 1.).unwrap(),
        Tensor::new(3, 2, vec![1., 0., 0., 1., -1., 2.]).unwrap(),
    )
    .unwrap();
    let input = tensor(2, 2, &[0.1, 0.3, -0.2, 0.4]);
    let mut s = stack.session(2, 64).unwrap();
    s.append(&tensor(1, 2, &input.data()[..2]), 100000, provider)
        .unwrap();
    let chunk = tensor(1, 2, &input.data()[2..]);
    let mut calls = 0;
    assert!(
        s.append_with(
            &chunk,
            100000,
            |l, id, x| {
                calls += 1;
                provider(l, id, x)
            },
            |x| Ok(head.forward(&x, 19)?)
        )
        .is_err()
    );
    assert_eq!(calls, 4);
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![1, 1]);
    let expected = head
        .forward(&stack.forward(&input, 100000, provider).unwrap(), 40)
        .unwrap();
    let actual = s
        .append_with(&chunk, 100000, provider, |x| Ok(head.forward(&x, 20)?))
        .unwrap();
    close(actual.data(), &expected.data()[3..]);
    assert_eq!(s.layer_positions().collect::<Vec<_>>(), vec![2, 2]);
    s.reset();
    let bad = OutputHead::new(
        RmsNorm::new(vec![f32::MAX; 2], 1.).unwrap(),
        Tensor::new(1, 2, vec![f32::MAX; 2]).unwrap(),
    )
    .unwrap();
    assert!(
        s.append_with(&chunk, 100000, provider, |x| Ok(bad.forward(&x, 100)?))
            .is_err()
    );
    assert!(s.layer_positions().all(|p| p == 0));
}
