use super::*;
use mesh_engine::AttentionConfig;
fn tensor(rows: usize, values: &[f32]) -> Tensor {
    Tensor::new(rows, 2, values.to_vec()).unwrap()
}
fn identity() -> Tensor {
    tensor(2, &[1., 0., 0., 1.])
}
fn layer(zero: bool) -> DecoderLayer {
    let weights = if zero {
        std::array::from_fn(|_| tensor(2, &[0.; 4]))
    } else {
        std::array::from_fn(|_| identity())
    };
    DecoderLayer::new(
        CausalAttention::new(
            AttentionConfig {
                query_heads: 1,
                kv_heads: 1,
                rope_theta: 10000.,
                max_positions: 16,
            },
            weights,
            None,
            None,
        )
        .unwrap(),
        RmsNorm::new(vec![1.; 2], 1.).unwrap(),
        RmsNorm::new(vec![1.; 2], 1.).unwrap(),
        tensor(2, &[0.; 4]),
        2,
        RoutingNormalization::FullSoftmax,
    )
    .unwrap()
}
fn provider(id: usize, x: &[f32]) -> Result<Vec<f32>> {
    Ok(x.iter().map(|v| v * (2 + 2 * id) as f32).collect())
}
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-5, "{x} != {y}");
    }
}
#[test]
fn every_token_gets_full_routing_aggregation_and_both_residuals() {
    let layer = layer(true);
    let input = tensor(3, &[1., 2., 3., 4., 0., 0.]);
    let mut calls = Vec::new();
    let output = layer
        .forward(&input, layer.workspace_bytes(3).unwrap(), |id, x| {
            calls.push(id);
            provider(id, x)
        })
        .unwrap();
    let expected: Vec<_> = input
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|row| {
            let norm = (1. + (f64::from(row[0]).powi(2) + f64::from(row[1]).powi(2)) / 2.).sqrt();
            row.iter()
                .map(move |x| (*x as f64 + 3. * f64::from(*x) / norm) as f32)
        })
        .collect();
    close(output.data(), &expected);
    assert_eq!(calls, vec![0, 1, 0, 1, 0, 1]);
}
#[test]
fn cached_single_and_mixed_chunks_match_whole_layer() {
    let layer = layer(false);
    let input = tensor(4, &[0.1, 0.4, 1., -0.5, 2., 1., -1., 0.3]);
    let full = layer.forward(&input, 10000, provider).unwrap();
    for chunks in [vec![1; 4], vec![2, 2], vec![4]] {
        let mut session = layer.session(4, 64).unwrap();
        let mut start = 0;
        for n in chunks {
            let result = session
                .append(
                    &tensor(n, &input.data()[start * 2..(start + n) * 2]),
                    10000,
                    provider,
                )
                .unwrap();
            close(result.data(), &full.data()[start * 2..(start + n) * 2]);
            start += n;
        }
        assert_eq!(session.len(), 4);
        assert_eq!(session.capacity(), 4);
        assert_eq!(session.cache_payload_bytes(), 64);
        session.reset();
        assert!(session.is_empty());
        close(
            session.append(&input, 10000, provider).unwrap().data(),
            full.data(),
        );
    }
}
#[test]
fn late_provider_failure_preserves_previous_cache_without_replaying_work() {
    let layer = layer(false);
    let input = tensor(3, &[0.3, 0.7, 1., -0.2, 0.4, 0.5]);
    let mut session = layer.session(3, 48).unwrap();
    session
        .append(&tensor(1, &input.data()[..2]), 10000, provider)
        .unwrap();
    let mut calls = 0;
    let failed = session.append(&tensor(2, &input.data()[2..]), 10000, |id, x| {
        calls += 1;
        if calls == 3 {
            Err("provider unavailable".into())
        } else {
            provider(id, x)
        }
    });
    assert!(
        failed
            .unwrap_err()
            .to_string()
            .contains("provider unavailable")
    );
    assert_eq!(calls, 3);
    assert_eq!(session.len(), 1);
    let full = layer.forward(&input, 10000, provider).unwrap();
    close(
        session
            .append(&tensor(2, &input.data()[2..]), 10000, provider)
            .unwrap()
            .data(),
        &full.data()[2..],
    );
}
#[test]
fn invalid_admission_and_final_residual_never_commit_a_prefix() {
    let layer = layer(true);
    let mut session = layer.session(2, 32).unwrap();
    let input = identity();
    let budget = session.workspace_bytes(2).unwrap();
    assert!(
        session
            .append(&input, budget - 1, |_, _| panic!("must preflight"))
            .is_err()
    );
    assert!(
        session
            .append(
                &Tensor::new(1, 3, vec![0.; 3]).unwrap(),
                10000,
                |_, _| panic!("must reject width")
            )
            .is_err()
    );
    assert!(session.is_empty());
    for bad in [vec![], vec![f32::NAN; 2], vec![1.; 3]] {
        assert!(
            session
                .append(&input, 10000, |_, _| Ok(bad.clone()))
                .is_err()
        );
        assert!(session.is_empty());
    }
    assert!(
        session
            .append(&tensor(1, &[f32::MAX; 2]), 10000, |_, _| Ok(vec![
                f32::MAX;
                2
            ]))
            .unwrap_err()
            .to_string()
            .contains("nonfinite decoder residual")
    );
    assert!(session.is_empty());
    assert!(session.append(&input, budget, provider).is_ok());
    assert!(
        session
            .append(&tensor(1, &[0.; 2]), 10000, |_, _| panic!("full context"))
            .is_err()
    );
}
#[test]
fn incompatible_layer_geometry_and_topk_are_rejected() {
    let attention = || {
        CausalAttention::new(
            AttentionConfig {
                query_heads: 1,
                kv_heads: 1,
                rope_theta: 10000.,
                max_positions: 16,
            },
            std::array::from_fn(|_| identity()),
            None,
            None,
        )
        .unwrap()
    };
    assert!(
        DecoderLayer::new(
            attention(),
            RmsNorm::new(vec![1.; 3], 1.).unwrap(),
            RmsNorm::new(vec![1.; 2], 1.).unwrap(),
            identity(),
            1,
            RoutingNormalization::FullSoftmax
        )
        .is_err()
    );
    assert!(
        DecoderLayer::new(
            attention(),
            RmsNorm::new(vec![1.; 2], 1.).unwrap(),
            RmsNorm::new(vec![1.; 2], 1.).unwrap(),
            identity(),
            3,
            RoutingNormalization::FullSoftmax
        )
        .is_err()
    );
}
