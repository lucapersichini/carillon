use super::*;
fn c(d: usize, h: usize) -> Config {
    Config {
        experts: 16,
        top_k: 2,
        input_size: d,
        hidden_size: h,
        seed: 42,
        memory_budget_bytes: 64 * 1024 * 1024,
    }
}
#[test]
fn all_backends_modes_and_odd_shapes_preserve_outputs_and_reuse_storage() {
    for (d, h) in [(1, 1), (7, 13), (32, 128), (129, 257)] {
        let model = Model::new(c(d, h)).unwrap();
        let mut workspace = InferenceWorkspace::new(model.config(), 1024 * 1024).unwrap();
        let pointers = (
            workspace.hidden.as_ptr(),
            workspace.scratch.as_ptr(),
            workspace.output.as_ptr(),
            workspace.routes.as_ptr(),
        );
        let bytes = workspace.payload_bytes();
        for backend in [
            &ReferenceBackend as &dyn WorkspaceBackend,
            &BlockedBackend,
            &MatrixBackend,
        ] {
            for index in 0..12 {
                let input = trace_input(model.config(), index).unwrap();
                let reference = model.infer(&input, &ReferenceBackend).unwrap();
                let owned = model.infer(&input, backend).unwrap();
                for mode in [WorkspaceMode::Buffered, WorkspaceMode::Fused] {
                    let out = model
                        .infer_into(&input, backend, &mut workspace, mode)
                        .unwrap();
                    assert_eq!(out.len(), d);
                    for ((a, b), r) in out.iter().zip(&owned).zip(&reference) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "same-backend arithmetic/order must be preserved"
                        );
                        assert!((a - r).abs() <= 1e-6 + 1e-4 * a.abs().max(r.abs()));
                    }
                }
            }
        }
        assert_eq!(workspace.payload_bytes(), bytes);
        assert_eq!(
            (
                workspace.hidden.as_ptr(),
                workspace.scratch.as_ptr(),
                workspace.output.as_ptr(),
                workspace.routes.as_ptr()
            ),
            pointers
        );
    }
}
#[test]
fn budgets_shapes_and_failed_calls_do_not_poison_next_inference() {
    let model = Model::new(c(7, 13)).unwrap();
    let cfg = model.config();
    let required = InferenceWorkspace::required_bytes(cfg).unwrap();
    assert!(matches!(
        InferenceWorkspace::new(cfg, required - 1),
        Err(EngineError::MemoryBudget { .. })
    ));
    let mut workspace = InferenceWorkspace::new(cfg, required).unwrap();
    let input = model.input();
    let expected = model.infer(&input, &ReferenceBackend).unwrap();
    for bad in [vec![0.; 6], vec![f32::NAN; 7], vec![f32::INFINITY; 7]] {
        assert!(
            model
                .infer_into(
                    &bad,
                    &ReferenceBackend,
                    &mut workspace,
                    WorkspaceMode::Fused
                )
                .is_err()
        );
        assert_eq!(
            model
                .infer_into(
                    &input,
                    &ReferenceBackend,
                    &mut workspace,
                    WorkspaceMode::Fused
                )
                .unwrap(),
            expected
        );
    }
    let mut wrong = InferenceWorkspace::new(&c(8, 13), 1024).unwrap();
    assert!(
        model
            .infer_into(
                &input,
                &ReferenceBackend,
                &mut wrong,
                WorkspaceMode::Buffered
            )
            .is_err()
    );
    let mut overflow = c(7, 13);
    overflow.input_size = usize::MAX;
    assert!(InferenceWorkspace::required_bytes(&overflow).is_err());
    overflow = c(7, 13);
    overflow.top_k = 17;
    assert!(InferenceWorkspace::new(&overflow, usize::MAX).is_err());
}
#[test]
fn analytic_epilogue_negative_bias_and_nonfinite_arithmetic_are_checked() {
    let e = ExpertWeights::new(
        Tensor::new(3, 2, vec![1., 0., 0., 1., -1., -1.]).unwrap(),
        vec![0., 1., 0.],
        Tensor::new(2, 3, vec![1., 2., 3., -1., 0., 1.]).unwrap(),
        vec![0.5, -0.5],
    )
    .unwrap();
    for backend in [
        &ReferenceBackend as &dyn WorkspaceBackend,
        &BlockedBackend,
        &MatrixBackend,
    ] {
        let mut hidden = vec![0.; 3];
        let mut scratch = vec![0.; 2];
        let mut output = vec![1., 2.];
        backend
            .accumulate_into(&e, &[2., -3.], 0.25, &mut hidden, &mut scratch, &mut output)
            .unwrap();
        assert_eq!(output, vec![2.375, 1.625]);
        assert!(
            backend
                .execute_into(&e, &[2., -3.], &mut hidden[..2], &mut scratch)
                .is_err()
        );
        assert!(
            backend
                .accumulate_into(
                    &e,
                    &[2., -3.],
                    f32::NAN,
                    &mut hidden,
                    &mut scratch,
                    &mut output
                )
                .is_err()
        );
        let e = ExpertWeights::new(
            Tensor::new(1, 1, vec![f32::MAX]).unwrap(),
            vec![0.],
            Tensor::new(1, 1, vec![1.]).unwrap(),
            vec![0.],
        )
        .unwrap();
        assert!(
            backend
                .execute_into(&e, &[2.], &mut hidden[..1], &mut scratch[..1])
                .is_err()
        );
        assert!(
            backend
                .accumulate_into(
                    &e,
                    &[2.],
                    1.,
                    &mut hidden[..1],
                    &mut scratch[..1],
                    &mut output[..1]
                )
                .is_err()
        );
    }
}
#[test]
fn concurrent_calls_have_independent_mutable_workspaces() {
    let model = Model::new(c(7, 13)).unwrap();
    std::thread::scope(|scope| {
        let model = &model;
        let jobs: Vec<_> = (0..4)
            .map(|index| {
                scope.spawn(move || {
                    let mut workspace = InferenceWorkspace::new(model.config(), 4096).unwrap();
                    let input = trace_input(model.config(), index).unwrap();
                    let expected = model.infer(&input, &ReferenceBackend).unwrap();
                    assert_eq!(
                        model
                            .infer_into(
                                &input,
                                &ReferenceBackend,
                                &mut workspace,
                                WorkspaceMode::Fused
                            )
                            .unwrap(),
                        expected
                    );
                })
            })
            .collect();
        for job in jobs {
            job.join().unwrap();
        }
    });
}
