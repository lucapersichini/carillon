use mesh_engine::{
    EngineError, Tensor,
    gated::{GatedExpert, RoutingNormalization, route},
};

fn tensor(rows: usize, cols: usize, values: &[f32]) -> Tensor {
    Tensor::new(rows, cols, values.to_vec()).unwrap()
}

#[test]
fn swiglu_matches_independent_f64_oracle_for_odd_shapes() {
    let gate = [0.3, -0.7, 0.2, -1.1, 0.8, 0.5];
    let up = [-0.4, 0.9, 0.1, 0.2, -0.6, 1.2];
    let down = [0.5, -0.1, -0.9, 0.7, 0.4, 0.3];
    let expert =
        GatedExpert::new(tensor(2, 3, &gate), tensor(2, 3, &up), tensor(3, 2, &down)).unwrap();
    assert_eq!(expert.payload_bytes().unwrap(), 72);
    assert_eq!(expert.workspace_bytes().unwrap(), 28);
    for input in [[0.2, -0.8, 0.5], [-1., 0., 2.], [0., 0., 0.]] {
        let actual = expert.execute(&input, 28).unwrap();
        // Independent column loops and double precision, no production helpers.
        let mut hidden = [0_f64; 2];
        for h in 0..2 {
            let mut g = 0.;
            let mut u = 0.;
            for i in 0..3 {
                g += gate[h * 3 + i] as f64 * input[i] as f64;
                u += up[h * 3 + i] as f64 * input[i] as f64;
            }
            hidden[h] = g / (1. + (-g).exp()) * u;
        }
        for o in 0..3 {
            let expected = down[o * 2] as f64 * hidden[0] + down[o * 2 + 1] as f64 * hidden[1];
            assert!((actual[o] as f64 - expected).abs() <= 1e-6 + 1e-5 * expected.abs());
        }
    }
    assert!(matches!(
        expert.execute(&[0.; 3], 27),
        Err(EngineError::MemoryBudget { .. })
    ));
    assert!(expert.execute(&[0.; 2], 28).is_err());
    assert!(expert.execute(&[f32::NAN; 3], 28).is_err());
}

#[test]
fn router_preserves_or_normalizes_selected_probability_mass() {
    let gate = tensor(3, 2, &[1., 0., 0., 1., -1., 0.]);
    let full = route(&gate, &[2., 1.], 2, RoutingNormalization::FullSoftmax, 1024).unwrap();
    let selected = route(
        &gate,
        &[2., 1.],
        2,
        RoutingNormalization::SelectedSoftmax,
        1024,
    )
    .unwrap();
    assert_eq!(
        full.iter().map(|r| r.expert).collect::<Vec<_>>(),
        vec![0, 1]
    );
    let denom = 2_f64.exp() + 1_f64.exp() + (-2_f64).exp();
    for (i, logit) in [2_f64, 1.].iter().enumerate() {
        assert!((full[i].weight as f64 - logit.exp() / denom).abs() < 1e-7);
        assert!(
            (selected[i].weight as f64 - logit.exp() / (2_f64.exp() + 1_f64.exp())).abs() < 1e-7
        );
    }
    assert!(full.iter().map(|r| r.weight).sum::<f32>() < 1.);
    assert!((selected.iter().map(|r| r.weight).sum::<f32>() - 1.).abs() < 1e-7);
    let one = route(&gate, &[2., 1.], 1, RoutingNormalization::FullSoftmax, 1024).unwrap();
    assert!(one[0].weight < 1.);
    assert_eq!(
        route(
            &gate,
            &[2., 1.],
            1,
            RoutingNormalization::SelectedSoftmax,
            1024
        )
        .unwrap()[0]
            .weight,
        1.
    );
}

#[test]
fn extreme_values_and_invalid_shapes_are_bounded() {
    let expert = GatedExpert::new(
        tensor(1, 1, &[-1000.]),
        tensor(1, 1, &[1.]),
        tensor(1, 1, &[1.]),
    )
    .unwrap();
    assert_eq!(expert.execute(&[1.], 12).unwrap()[0], 0.);
    assert!(
        GatedExpert::new(
            tensor(1, 2, &[1.; 2]),
            tensor(2, 1, &[1.; 2]),
            tensor(2, 1, &[1.; 2])
        )
        .is_err()
    );
    let overflow = GatedExpert::new(
        tensor(1, 1, &[f32::MAX]),
        tensor(1, 1, &[1.]),
        tensor(1, 1, &[1.]),
    )
    .unwrap();
    assert!(matches!(
        overflow.execute(&[2.], 12),
        Err(EngineError::NonFinite(_))
    ));
    let activation_overflow = GatedExpert::new(
        tensor(1, 1, &[1e20]),
        tensor(1, 1, &[1e20]),
        tensor(1, 1, &[1.]),
    )
    .unwrap();
    assert!(matches!(
        activation_overflow.execute(&[1.], 12),
        Err(EngineError::NonFinite(_))
    ));
    let extreme = tensor(2, 1, &[f32::MAX, -f32::MAX]);
    let r = route(&extreme, &[1.], 2, RoutingNormalization::FullSoftmax, 1024).unwrap();
    assert_eq!(r[0].weight, 1.);
    assert_eq!(r[1].weight, 0.);
    for top_k in [0, 3] {
        assert!(
            route(
                &extreme,
                &[1.],
                top_k,
                RoutingNormalization::FullSoftmax,
                1024
            )
            .is_err()
        );
    }
    assert!(route(&extreme, &[1.], 1, RoutingNormalization::FullSoftmax, 0).is_err());
    assert!(
        route(
            &extreme,
            &[f32::INFINITY],
            1,
            RoutingNormalization::FullSoftmax,
            1024
        )
        .is_err()
    );
}

#[test]
fn tie_policy_and_all_expert_routing_are_reproducible() {
    let gate = tensor(3, 1, &[0.; 3]);
    for _ in 0..10 {
        let r = route(&gate, &[1.], 3, RoutingNormalization::FullSoftmax, 1024).unwrap();
        assert_eq!(
            r.iter().map(|r| r.expert).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        for entry in r {
            assert!((entry.weight - 1. / 3.).abs() < 1e-7);
        }
    }
}
