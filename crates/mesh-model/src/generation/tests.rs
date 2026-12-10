use super::*;
use mesh_engine::{AttentionConfig, CausalAttention, RmsNorm, gated::RoutingNormalization};
fn fixture() -> (Tensor, DecoderStack, OutputHead) {
    fixture_attention(false)
}
fn fixture_attention(attention: bool) -> (Tensor, DecoderStack, OutputHead) {
    let zero = || Tensor::new(2, 2, vec![0.; 4]).unwrap();
    let weight = || {
        if attention {
            Tensor::new(2, 2, vec![0.25, 0., 0., 0.25]).unwrap()
        } else {
            zero()
        }
    };
    let layer = crate::DecoderLayer::new(
        CausalAttention::new(
            AttentionConfig {
                query_heads: 1,
                kv_heads: 1,
                rope_theta: 10000.,
                max_positions: 256,
            },
            [weight(), weight(), weight(), weight()],
            None,
            None,
        )
        .unwrap(),
        RmsNorm::new(vec![1.; 2], 1e-5).unwrap(),
        RmsNorm::new(vec![1.; 2], 1e-5).unwrap(),
        zero(),
        1,
        RoutingNormalization::FullSoftmax,
    )
    .unwrap();
    // Zero attention/expert leaves residual unchanged. Head swaps token0/1;
    // token2 is an exact tie, which must resolve to the lowest ID.
    (
        Tensor::new(3, 2, vec![1., 0., 0., 1., 0., 0.]).unwrap(),
        DecoderStack::new(vec![layer]).unwrap(),
        OutputHead::new(
            RmsNorm::new(vec![1.; 2], 1e-5).unwrap(),
            Tensor::new(3, 2, vec![0., 1., 1., 0., -1., -1.]).unwrap(),
        )
        .unwrap(),
    )
}
fn limits() -> GenerationLimits {
    GenerationLimits {
        max_new_tokens: 4,
        eos_token: None,
        cache_bytes: 8192,
        stack_workspace_bytes: 65536,
        embedding_bytes: 1024,
        head_workspace_bytes: 1024,
    }
}
fn provider(_: usize, ids: &[usize], x: &[f32]) -> Result<Vec<Vec<f32>>> {
    Ok(ids.iter().map(|_| vec![0.; x.len()]).collect())
}
#[test]
fn feedback_uses_generated_ids_and_last_prompt_position() {
    let (emb, stack, head) = fixture();
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let mut observed = Vec::new();
    let result = model
        .generate(&[1, 0], limits(), provider, |step, logits, id| {
            assert_eq!(logits.len(), 3);
            observed.push((step, id));
            Ok(())
        })
        .unwrap();
    assert_eq!(result.tokens, vec![1, 0, 1, 0]);
    assert_eq!(observed, vec![(0, 1), (1, 0), (2, 1), (3, 0)]);
    assert_eq!(result.context_tokens, 5);
    assert!(!result.reached_eos);
    let tie = model
        .generate(&[2], limits(), provider, |_, _, _| Ok(()))
        .unwrap();
    assert_eq!(tie.tokens[0], 0);
}
#[test]
fn eos_stops_without_feeding_it_back_and_sessions_are_isolated() {
    let (emb, stack, head) = fixture();
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let mut l = limits();
    l.eos_token = Some(1);
    for _ in 0..2 {
        let mut calls = 0;
        let out = model
            .generate(
                &[0],
                l,
                |layer, ids, x| {
                    calls += 1;
                    provider(layer, ids, x)
                },
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, vec![1]);
        assert_eq!(calls, 1);
        assert_eq!(out.context_tokens, 1);
        assert!(out.reached_eos);
    }
}
#[test]
fn invalid_requests_and_budgets_never_call_provider() {
    let (emb, stack, head) = fixture();
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let mut requests = vec![
        (vec![], limits()),
        (vec![3], limits()),
        (vec![0; 129], limits()),
    ];
    for value in [0, 65, usize::MAX] {
        let mut l = limits();
        l.max_new_tokens = value;
        requests.push((vec![0], l));
    }
    for field in 0..5 {
        let mut l = limits();
        match field {
            0 => l.cache_bytes = 0,
            1 => l.stack_workspace_bytes = 0,
            2 => l.embedding_bytes = 0,
            3 => l.head_workspace_bytes = 0,
            _ => l.eos_token = Some(3),
        }
        requests.push((vec![0], l));
    }
    for (prompt, l) in requests {
        assert!(
            model
                .generate(
                    &prompt,
                    l,
                    |_, _, _| panic!("not admitted"),
                    |_, _, _| panic!("not admitted")
                )
                .is_err()
        );
    }
}
#[test]
fn failures_abort_without_implicit_retry_and_next_request_is_clean() {
    let (emb, stack, head) = fixture();
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let mut calls = 0;
    let err = model
        .generate(
            &[0],
            limits(),
            |_, _, _| {
                calls += 1;
                Err("provider failed".into())
            },
            |_, _, _| Ok(()),
        )
        .unwrap_err();
    assert!(err.to_string().contains("provider failed"));
    assert_eq!(calls, 1);
    let mut steps = 0;
    let err = model
        .generate(&[0], limits(), provider, |_, _, _| {
            steps += 1;
            Err("observer failed".into())
        })
        .unwrap_err();
    assert!(err.to_string().contains("observer failed"));
    assert_eq!(steps, 1);
    assert_eq!(
        model
            .generate(&[0], limits(), provider, |_, _, _| Ok(()))
            .unwrap()
            .tokens,
        vec![1, 0, 1, 0]
    );
}
#[test]
fn incompatible_embedding_table_rejected() {
    let (_, stack, head) = fixture();
    assert!(GreedyModel::new(&Tensor::new(2, 2, vec![0.; 4]).unwrap(), &stack, &head).is_err());
    assert!(GreedyModel::new(&Tensor::new(3, 1, vec![0.; 3]).unwrap(), &stack, &head).is_err());
}

#[test]
fn cached_generation_matches_full_prefix_recomputation_with_nonzero_attention() {
    let (emb, stack, head) = fixture_attention(true);
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let mut prefix = vec![1, 0, 1];
    let mut expected = Vec::new();
    for _ in 0..4 {
        let input = model.embed(&prefix).unwrap();
        let hidden = stack
            .forward(&input, 65536, |_, _, x| Ok(vec![0.; x.len()]))
            .unwrap();
        let last = Tensor::new(1, 2, hidden.data()[hidden.data().len() - 2..].to_vec()).unwrap();
        let logits = head.forward(&last, 1024).unwrap();
        let mut best = 0;
        for id in 1..3 {
            if logits.data()[id] > logits.data()[best] {
                best = id;
            }
        }
        expected.push((logits.data().to_vec(), best as u32));
        prefix.push(best as u32);
    }
    let result = model
        .generate(&[1, 0, 1], limits(), provider, |step, logits, id| {
            assert_eq!(id, expected[step].1);
            for (a, b) in logits.iter().zip(&expected[step].0) {
                assert!((a - b).abs() < 1e-5);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(
        result.tokens,
        expected.iter().map(|e| e.1).collect::<Vec<_>>()
    );
    assert_eq!(result.context_tokens, 6);
}

#[test]
fn dense_policy_switch_between_requests_preserves_complete_generation() {
    let (emb, mut stack, mut head) = fixture_attention(true);
    let mut reference = Vec::new();
    let expected = GreedyModel::new(&emb, &stack, &head)
        .unwrap()
        .generate(&[1, 0], limits(), provider, |_, logits, _| {
            reference.push(logits.to_vec());
            Ok(())
        })
        .unwrap();
    stack.set_projection_kernel(mesh_engine::ProjectionKernel::MatrixMultiply);
    head.set_projection_kernel(mesh_engine::ProjectionKernel::MatrixMultiply);
    let mut observed = 0;
    let actual = GreedyModel::new(&emb, &stack, &head)
        .unwrap()
        .generate(&[1, 0], limits(), provider, |step, logits, _| {
            for (a, b) in reference[step].iter().zip(logits) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
            }
            observed += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(observed, 4);
}

#[test]
fn caller_supplied_logits_drive_the_choice_and_agree_with_the_head_when_they_are_its_own() {
    let (emb, stack, head) = fixture();
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let local = model
        .generate(&[1, 0], limits(), provider, |_, _, _| Ok(()))
        .unwrap();
    // The caller computes the logits itself from the normalized row, as a row-sharded head does.
    let same = model
        .generate_with_head(
            &[1, 0],
            limits(),
            provider,
            |head, last| {
                let normalized = head.normalize(last, 1024)?;
                Ok(head.forward(&normalized, 1024)?)
            },
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(same, local);
    // Logits that favor token 2 win whatever the head would have said.
    let forced = model
        .generate_with_head(
            &[1, 0],
            limits(),
            provider,
            |_, _| Ok(Tensor::new(1, 3, vec![0., 0., 5.])?),
            |_, logits, id| {
                assert_eq!(logits, [0., 0., 5.]);
                assert_eq!(id, 2);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(forced.tokens, vec![2, 2, 2, 2]);
    // Wrong shapes and caller failures abort the step.
    for bad in [
        Tensor::new(1, 2, vec![0., 1.]).unwrap(),
        Tensor::new(2, 3, vec![0.; 6]).unwrap(),
    ] {
        let mut bad = Some(bad);
        assert!(
            model
                .generate_with_head(
                    &[1],
                    limits(),
                    provider,
                    |_, _| Ok(bad.take().unwrap()),
                    |_, _, _| Ok(())
                )
                .is_err()
        );
    }
    assert!(
        model
            .generate_with_head(
                &[1],
                limits(),
                provider,
                |_, _| Err("peer unavailable".into()),
                |_, _, _| Ok(())
            )
            .is_err()
    );
}

#[test]
fn caller_supplied_query_key_value_rows_drive_decode_steps_and_agree_with_the_model_when_they_are_its_own()
 {
    let (emb, stack, head) = fixture_attention(true);
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let head_of = |head: &OutputHead, last: &Tensor| -> Result<Tensor> {
        let normalized = head.normalize(last, 1024)?;
        Ok(head.forward(&normalized, 1024)?)
    };
    let mut want = Vec::new();
    let local = model
        .generate_with_head(&[1, 0], limits(), provider, head_of, |_, logits, _| {
            want.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            Ok(())
        })
        .unwrap();
    // The three matrices of the fixture are a quarter of the identity: each row is the input times 0.25, exactly.
    let calls = std::cell::RefCell::new(Vec::new());
    let rows = |layer: usize, x: &[f32]| -> Result<[Vec<f32>; 3]> {
        calls.borrow_mut().push(layer);
        let one: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
        Ok([one.clone(), one.clone(), one])
    };
    let mut got = Vec::new();
    let supplied = model
        .generate_with_parts(
            &[1, 0],
            limits(),
            provider,
            head_of,
            Some(&rows),
            |_, logits, _| {
                got.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(supplied, local);
    assert_eq!(got, want);
    // The two prompt tokens use the model's matrices; each of the three later steps asks once per layer.
    assert_eq!(*calls.borrow(), [0, 0, 0]);
    // Rows that fail, or of another length, abort the step.
    let failing =
        |_: usize, _: &[f32]| -> Result<[Vec<f32>; 3]> { Err("owner unavailable".into()) };
    let short =
        |_: usize, x: &[f32]| -> Result<[Vec<f32>; 3]> { Ok([x.to_vec(), x.to_vec(), vec![0.]]) };
    for bad in [&failing as &LayerQkv<'_>, &short] {
        assert!(
            model
                .generate_with_parts(
                    &[1, 0],
                    limits(),
                    provider,
                    head_of,
                    Some(bad),
                    |_, _, _| Ok(())
                )
                .is_err()
        );
    }
    // A prompt of one token followed by no decode step never asks.
    let never = |_: usize, _: &[f32]| -> Result<[Vec<f32>; 3]> { panic!("asked") };
    let one_step = GenerationLimits {
        max_new_tokens: 1,
        ..limits()
    };
    model
        .generate_with_parts(
            &[1, 0],
            one_step,
            provider,
            head_of,
            Some(&never),
            |_, _, _| Ok(()),
        )
        .unwrap();
}

#[test]
fn caller_supplied_prompt_rows_drive_the_prompt_step_and_agree_with_the_model_when_they_are_its_own()
 {
    let (emb, stack, head) = fixture_attention(true);
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let head_of = |head: &OutputHead, last: &Tensor| -> Result<Tensor> {
        let normalized = head.normalize(last, 1024)?;
        Ok(head.forward(&normalized, 1024)?)
    };
    let mut want = Vec::new();
    let local = model
        .generate_with_head(&[1, 0, 1], limits(), provider, head_of, |_, logits, _| {
            want.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            Ok(())
        })
        .unwrap();
    // The three matrices of the fixture are a quarter of the identity: each row is the input times 0.25, exactly.
    let calls = std::cell::RefCell::new(Vec::new());
    let rows = |layer: usize, x: &[f32], tokens: usize| -> Result<[Vec<f32>; 3]> {
        calls.borrow_mut().push((layer, tokens));
        let one: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
        Ok([one.clone(), one.clone(), one])
    };
    let mut got = Vec::new();
    let supplied = model
        .generate_with_prompt(
            &[1, 0, 1],
            limits(),
            provider,
            head_of,
            None,
            Some(&rows),
            None,
            |_, logits, _| {
                got.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(supplied, local);
    assert_eq!(got, want);
    // The prompt step asks once per layer for its three tokens; the later steps are of one token and never ask for a chunk.
    assert_eq!(*calls.borrow(), [(0, 3)]);
    // Rows that fail, of another length or not finite abort the step.
    let failing = |_: usize, _: &[f32], _: usize| -> Result<[Vec<f32>; 3]> {
        Err("owner unavailable".into())
    };
    let short = |_: usize, x: &[f32], _: usize| -> Result<[Vec<f32>; 3]> {
        Ok([x.to_vec(), x.to_vec(), vec![0.]])
    };
    let nonfinite = |_: usize, x: &[f32], _: usize| -> Result<[Vec<f32>; 3]> {
        Ok([vec![f32::NAN; x.len()], x.to_vec(), x.to_vec()])
    };
    for bad in [&failing as &LayerQkvTokens<'_>, &short, &nonfinite] {
        assert!(
            model
                .generate_with_prompt(
                    &[1, 0, 1],
                    limits(),
                    provider,
                    head_of,
                    None,
                    Some(bad),
                    None,
                    |_, _, _| Ok(())
                )
                .is_err()
        );
    }
    // A prompt of one token is a step of one token: it never asks for a chunk.
    let never = |_: usize, _: &[f32], _: usize| -> Result<[Vec<f32>; 3]> { panic!("asked") };
    model
        .generate_with_prompt(
            &[1],
            limits(),
            provider,
            head_of,
            None,
            Some(&never),
            None,
            |_, _, _| Ok(()),
        )
        .unwrap();
}

#[test]
fn teacher_forcing_feeds_the_text_and_agrees_with_a_fresh_prefill_of_the_text_so_far() {
    let (emb, stack, head) = fixture_attention(true);
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let head_of = |head: &OutputHead, last: &Tensor| -> Result<Tensor> {
        let normalized = head.normalize(last, 1024)?;
        Ok(head.forward(&normalized, 1024)?)
    };
    let mut free = Vec::new();
    let output = model
        .generate_with_head(&[1, 0], limits(), provider, head_of, |_, logits, _| {
            free.push(logits.to_vec());
            Ok(())
        })
        .unwrap();
    // Forced with the model's own choices: the same logits as the free run.
    let mut same = Vec::new();
    let forced = model
        .generate_teacher(
            &[1, 0],
            &output.tokens,
            limits(),
            provider,
            head_of,
            None,
            |_, logits, _| {
                same.push(logits.to_vec());
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(same, free);
    assert_eq!(
        forced.tokens, output.tokens,
        "the prediction is what the observer sees, whatever is fed"
    );
    // Forced with another text: every step is conditioned on it, as a fresh prefill of the prompt and the text so far.
    let text = [2u32, 1, 2, 0];
    let mut got = Vec::new();
    model
        .generate_teacher(
            &[1, 0],
            &text,
            limits(),
            provider,
            head_of,
            None,
            |_, logits, id| {
                got.push((logits.to_vec(), id));
                Ok(())
            },
        )
        .unwrap();
    for (step, (logits, id)) in got.iter().enumerate() {
        let prefix: Vec<u32> = [1, 0].iter().chain(&text[..step]).copied().collect();
        let one_step = GenerationLimits {
            max_new_tokens: 1,
            ..limits()
        };
        let mut fresh = Vec::new();
        model
            .generate_with_head(&prefix, one_step, provider, head_of, |_, l, _| {
                fresh.push(l.to_vec());
                Ok(())
            })
            .unwrap();
        for (a, b) in logits.iter().zip(&fresh[0]) {
            assert!(
                (a - b).abs() <= 1e-5 + 2e-4 * b.abs(),
                "step {step}: {a} against {b}"
            );
        }
        let best = logits
            .iter()
            .enumerate()
            .fold(0, |m, (i, v)| if *v > logits[m] { i } else { m });
        assert_eq!(*id as usize, best);
    }
    // Too few forced tokens, one outside the vocabulary, or an end-of-sequence id that must not stop it.
    assert!(
        model
            .generate_teacher(
                &[1, 0],
                &[0, 1, 2],
                limits(),
                provider,
                head_of,
                None,
                |_, _, _| Ok(())
            )
            .is_err()
    );
    assert!(
        model
            .generate_teacher(
                &[1, 0],
                &[0, 1, 2, 9],
                limits(),
                provider,
                head_of,
                None,
                |_, _, _| Ok(())
            )
            .is_err()
    );
    let with_eos = GenerationLimits {
        eos_token: Some(2),
        ..limits()
    };
    let mut steps = 0;
    model
        .generate_teacher(
            &[1, 0],
            &[2, 2, 2, 2],
            with_eos,
            provider,
            head_of,
            None,
            |_, _, _| {
                steps += 1;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        steps, 4,
        "forced text is never cut short by an end-of-sequence id"
    );
}

#[test]
fn caller_supplied_output_projections_drive_decode_steps_and_agree_with_the_model_when_they_are_its_own()
 {
    let (emb, stack, head) = fixture_attention(true);
    let model = GreedyModel::new(&emb, &stack, &head).unwrap();
    let head_of = |head: &OutputHead, last: &Tensor| -> Result<Tensor> {
        let normalized = head.normalize(last, 1024)?;
        Ok(head.forward(&normalized, 1024)?)
    };
    let mut want = Vec::new();
    let local = model
        .generate_with_head(&[1, 0], limits(), provider, head_of, |_, logits, _| {
            want.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            Ok(())
        })
        .unwrap();
    // The output matrix of the fixture is a quarter of the identity: each row is the context times 0.25, exactly.
    let calls = std::cell::RefCell::new(Vec::new());
    let rows = |layer: usize, x: &[f32]| -> Result<Vec<f32>> {
        calls.borrow_mut().push(layer);
        Ok(x.iter().map(|v| v * 0.25).collect())
    };
    let mut got = Vec::new();
    let supplied = model
        .generate_with_remote(
            &[1, 0],
            limits(),
            provider,
            head_of,
            None,
            Some(&rows),
            |_, logits, _| {
                got.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(supplied, local);
    assert_eq!(got, want);
    // The two prompt tokens use the model's matrix; each of the three later steps asks once per layer.
    assert_eq!(*calls.borrow(), [0, 0, 0]);
    // Together with caller-supplied query, key and value rows the result is the same.
    let qkv = |_: usize, x: &[f32]| -> Result<[Vec<f32>; 3]> {
        let one: Vec<f32> = x.iter().map(|v| v * 0.25).collect();
        Ok([one.clone(), one.clone(), one])
    };
    let both = model
        .generate_with_remote(
            &[1, 0],
            limits(),
            provider,
            head_of,
            Some(&qkv),
            Some(&rows),
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(both, local);
    // A projection that fails, or of another length, aborts the step.
    let failing = |_: usize, _: &[f32]| -> Result<Vec<f32>> { Err("owner unavailable".into()) };
    let short = |_: usize, x: &[f32]| -> Result<Vec<f32>> { Ok(x[..1].to_vec()) };
    for bad in [&failing as &LayerOut<'_>, &short] {
        assert!(
            model
                .generate_with_remote(
                    &[1, 0],
                    limits(),
                    provider,
                    head_of,
                    None,
                    Some(bad),
                    |_, _, _| Ok(())
                )
                .is_err()
        );
    }
    // A prompt of one token followed by no decode step never asks.
    let never = |_: usize, _: &[f32]| -> Result<Vec<f32>> { panic!("asked") };
    let one_step = GenerationLimits {
        max_new_tokens: 1,
        ..limits()
    };
    model
        .generate_with_remote(
            &[1, 0],
            one_step,
            provider,
            head_of,
            None,
            Some(&never),
            |_, _, _| Ok(()),
        )
        .unwrap();
}

/// A model of 2 layers (hidden size 32, 8 query heads of 8, 2 key/value heads, per-head norms) from noise, with a router of 4 experts: the same layers whole and as shards.
mod attend_fixture {
    use super::*;
    use mesh_engine::HeadRange;
    pub const HIDDEN: usize = 32;
    pub const CONFIG: AttentionConfig = AttentionConfig {
        query_heads: 8,
        kv_heads: 2,
        rope_theta: 10000.,
        max_positions: 1024,
    };
    pub fn noise(count: usize, seed: u64) -> Vec<f32> {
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
    pub fn tensor(rows: usize, cols: usize, seed: u64) -> Tensor {
        Tensor::new(rows, cols, noise(rows * cols, seed)).unwrap()
    }
    fn norm(seed: u64) -> RmsNorm {
        RmsNorm::new(noise(8, seed).iter().map(|x| 1. + x * 0.3).collect(), 1e-6).unwrap()
    }
    pub fn attention_weights(layer: u64) -> [Tensor; 4] {
        [
            tensor(64, HIDDEN, layer * 10 + 1),
            tensor(16, HIDDEN, layer * 10 + 2),
            tensor(16, HIDDEN, layer * 10 + 3),
            tensor(HIDDEN, 64, layer * 10 + 4),
        ]
    }
    pub fn stack() -> DecoderStack {
        let layers = (0..2u64)
            .map(|l| {
                crate::DecoderLayer::new(
                    CausalAttention::new(
                        CONFIG,
                        attention_weights(l),
                        Some(norm(5)),
                        Some(norm(6)),
                    )
                    .unwrap(),
                    RmsNorm::new(
                        noise(HIDDEN, 40 + l).iter().map(|x| 1. + x * 0.2).collect(),
                        1e-5,
                    )
                    .unwrap(),
                    RmsNorm::new(
                        noise(HIDDEN, 50 + l).iter().map(|x| 1. + x * 0.2).collect(),
                        1e-5,
                    )
                    .unwrap(),
                    tensor(4, HIDDEN, 60 + l),
                    2,
                    RoutingNormalization::FullSoftmax,
                )
                .unwrap()
            })
            .collect();
        DecoderStack::new(layers).unwrap()
    }
    /// `shards` owners, each with the shard of both layers.
    pub fn shards(shards: usize) -> Vec<Vec<CausalAttention>> {
        (0..shards)
            .map(|s| {
                (0..2u64)
                    .map(|l| {
                        CausalAttention::shard_f32(
                            CONFIG,
                            &attention_weights(l),
                            Some(&norm(5)),
                            Some(&norm(6)),
                            s,
                            shards,
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect()
    }
    pub fn _unused(_: HeadRange) {}
    /// `experts` for the rows of a pass asked together: each group's rows, in order, through the same function.
    pub fn grouped(layer: usize, groups: &[TokenGroup], hidden: &Tensor) -> Result<Vec<Vec<f32>>> {
        groups
            .iter()
            .map(|g| {
                let mut out = Vec::new();
                for &t in &g.tokens {
                    let row = &hidden.data()[t * HIDDEN..(t + 1) * HIDDEN];
                    out.extend_from_slice(&experts(layer, &[g.expert], row)?[0]);
                }
                Ok(out)
            })
            .collect()
    }
    /// Experts that answer with a fixed function of the input and the expert, the same for every run.
    pub fn experts(_: usize, ids: &[usize], x: &[f32]) -> Result<Vec<Vec<f32>>> {
        Ok(ids
            .iter()
            .map(|id| {
                x.iter()
                    .map(|v| v * (0.05 * (*id as f32 + 1.)) + 0.01 * *id as f32)
                    .collect()
            })
            .collect())
    }
}

#[test]
fn a_model_whose_attention_is_computed_by_shards_generates_what_the_model_with_its_own_attention_generates()
 {
    use attend_fixture::*;
    use mesh_engine::AttentionSession;
    use std::cell::RefCell;
    let embeddings = tensor(11, HIDDEN, 70);
    let head = OutputHead::new(
        RmsNorm::new(vec![1.; HIDDEN], 1e-5).unwrap(),
        tensor(11, HIDDEN, 71),
    )
    .unwrap();
    let stack = stack();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    let limits = GenerationLimits {
        max_new_tokens: 6,
        eos_token: None,
        cache_bytes: 1 << 20,
        stack_workspace_bytes: 1 << 20,
        embedding_bytes: 1 << 16,
        head_workspace_bytes: 1 << 16,
    };
    let prompt = [3u32, 7, 1, 9];
    let mut local_logits: Vec<Vec<f32>> = Vec::new();
    let local = model
        .generate(&prompt, limits, experts, |_, logits, _| {
            local_logits.push(logits.to_vec());
            Ok(())
        })
        .unwrap();
    for owners in [1usize, 2, 4, 8] {
        let layers = shards(owners);
        // The owners' caches: one session per shard and layer, as the owners keep them.
        let caches: RefCell<Vec<Vec<AttentionSession<'_>>>> = RefCell::new(
            layers
                .iter()
                .map(|per_layer| {
                    per_layer
                        .iter()
                        .map(|l| l.session(16, 1 << 20).unwrap())
                        .collect()
                })
                .collect(),
        );
        let asked = RefCell::new(0usize);
        let attend =
            |layer: usize, start: usize, rows: &[f32], tokens: usize| -> Result<Vec<f32>> {
                *asked.borrow_mut() += 1;
                let mut sum = vec![0f32; tokens * HIDDEN];
                for owner in caches.borrow_mut().iter_mut() {
                    let cache = &mut owner[layer];
                    if start < cache.len() {
                        cache.truncate(start).map_err(|e| format!("{e:?}"))?;
                    }
                    assert_eq!(
                        cache.len(),
                        start,
                        "the owner and the session peer keep step"
                    );
                    let part = cache
                        .append(&Tensor::new(tokens, HIDDEN, rows.to_vec())?, 1 << 20)
                        .map_err(|e| format!("{e:?}"))?;
                    for (s, x) in sum.iter_mut().zip(part.data()) {
                        *s += x;
                    }
                }
                Ok(sum)
            };
        let mut remote_logits: Vec<Vec<f32>> = Vec::new();
        let remote = model
            .generate_attend(
                &prompt,
                limits,
                experts,
                |head, last| Ok(head.forward(last, limits.head_workspace_bytes)?),
                &attend,
                |_, logits, _| {
                    remote_logits.push(logits.to_vec());
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(remote.tokens, local.tokens, "{owners} owners");
        assert_eq!(remote.context_tokens, local.context_tokens);
        // Two layers, the prompt and five more steps: one ask of every owner for each.
        assert_eq!(*asked.borrow(), 2 * 6);
        for (a, b) in remote_logits.iter().zip(&local_logits) {
            let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.);
            assert!(
                a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * scale),
                "{owners} owners: logits differ"
            );
        }
        // The owners hold what the session peer counted: 4 prompt tokens and 5 fed back.
        assert!(
            caches
                .borrow()
                .iter()
                .all(|o| o.iter().all(|c| c.len() == 9))
        );
    }
}

#[test]
fn a_step_whose_attention_fails_is_not_counted_and_the_session_can_ask_the_same_step_again() {
    use attend_fixture::*;
    let stack = stack();
    let mut session = stack.session(8, 1 << 20).unwrap();
    let row = Tensor::new(1, HIDDEN, noise(HIDDEN, 90)).unwrap();
    let fails = |_: usize, _: usize, _: &[f32], _: usize| -> Result<Vec<f32>> {
        Err("the owner did not answer".into())
    };
    assert!(
        session
            .append_grouped_attend(&row, 1 << 20, experts, &fails, Ok)
            .is_err()
    );
    assert_eq!(session.len(), 0);
    // Failing in the second layer leaves the positions uncounted in both.
    let second = |layer: usize, _: usize, rows: &[f32], _: usize| -> Result<Vec<f32>> {
        if layer == 1 {
            Err("the owner did not answer".into())
        } else {
            Ok(rows.to_vec())
        }
    };
    assert!(
        session
            .append_grouped_attend(&row, 1 << 20, experts, &second, Ok)
            .is_err()
    );
    assert_eq!(session.len(), 0);
    let works =
        |_: usize, _: usize, rows: &[f32], _: usize| -> Result<Vec<f32>> { Ok(rows.to_vec()) };
    session
        .append_grouped_attend(&row, 1 << 20, experts, &works, Ok)
        .unwrap();
    assert_eq!(session.len(), 1);
    // A chunk of three tokens counts three.
    let chunk = Tensor::new(3, HIDDEN, noise(3 * HIDDEN, 91)).unwrap();
    session
        .append_grouped_attend(&chunk, 1 << 20, experts, &works, Ok)
        .unwrap();
    assert_eq!(session.len(), 4);
}

/// What the owners of the heads keep for a run: one session of every shard and layer, taken back to `start` at each ask, and the number of asks.
struct Owners<'a> {
    caches: std::cell::RefCell<Vec<Vec<mesh_engine::AttentionSession<'a>>>>,
    asked: std::cell::Cell<usize>,
}
impl<'a> Owners<'a> {
    fn new(layers: &'a [Vec<CausalAttention>]) -> Self {
        Self::with_capacity(layers, 32)
    }
    fn with_capacity(layers: &'a [Vec<CausalAttention>], capacity: usize) -> Self {
        Self {
            caches: std::cell::RefCell::new(
                layers
                    .iter()
                    .map(|per_layer| {
                        per_layer
                            .iter()
                            .map(|l| l.session(capacity, 1 << 24).unwrap())
                            .collect()
                    })
                    .collect(),
            ),
            asked: std::cell::Cell::new(0),
        }
    }
    fn attend(&self, layer: usize, start: usize, rows: &[f32], tokens: usize) -> Result<Vec<f32>> {
        use attend_fixture::HIDDEN;
        self.asked.set(self.asked.get() + 1);
        let mut sum = vec![0f32; tokens * HIDDEN];
        for owner in self.caches.borrow_mut().iter_mut() {
            let cache = &mut owner[layer];
            if start < cache.len() {
                cache.truncate(start).map_err(|e| format!("{e:?}"))?;
            }
            assert_eq!(
                cache.len(),
                start,
                "the owner and the session peer keep step"
            );
            let part = cache
                .append(&Tensor::new(tokens, HIDDEN, rows.to_vec())?, 1 << 20)
                .map_err(|e| format!("{e:?}"))?;
            for (s, x) in sum.iter_mut().zip(part.data()) {
                *s += x;
            }
        }
        Ok(sum)
    }
}

/// Guesses the tokens that plain decoding generated, from `from_wrong` on replaced by a token that is not the right one (or all right when it is `usize::MAX`).
struct Oracle {
    truth: Vec<u32>,
    prompt: usize,
    wrong_from: usize,
}
impl Drafter for Oracle {
    fn propose(&mut self, context: &[u32], max: usize) -> Vec<u32> {
        let generated = context.len() - self.prompt;
        (generated..(generated + max).min(self.truth.len()))
            .map(|i| {
                if i >= self.wrong_from {
                    (self.truth[i] + 1) % 11
                } else {
                    self.truth[i]
                }
            })
            .collect()
    }
}

fn speculative_model() -> (Tensor, DecoderStack, OutputHead) {
    use attend_fixture::*;
    (
        tensor(11, HIDDEN, 70),
        stack(),
        OutputHead::new(
            RmsNorm::new(vec![1.; HIDDEN], 1e-5).unwrap(),
            tensor(11, HIDDEN, 71),
        )
        .unwrap(),
    )
}

fn speculative_limits(max_new: usize, eos: Option<u32>) -> GenerationLimits {
    GenerationLimits {
        max_new_tokens: max_new,
        eos_token: eos,
        cache_bytes: 1 << 20,
        stack_workspace_bytes: 1 << 20,
        embedding_bytes: 1 << 16,
        head_workspace_bytes: 1 << 16,
    }
}

#[test]
fn verifying_guessed_tokens_generates_the_tokens_of_plain_decoding_whatever_the_guesses_and_the_width()
 {
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    let prompt = [3u32, 7, 1, 9];
    let max_new = 12;
    let mut plain_logits: Vec<Vec<f32>> = Vec::new();
    let plain = model
        .generate(
            &prompt,
            speculative_limits(max_new, None),
            experts,
            |_, logits, _| {
                plain_logits.push(logits.to_vec());
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(plain.tokens.len(), max_new);
    // From where the guesses start to be wrong: none wrong, wrong from the second, wrong from the start, wrong from the fifth.
    for wrong_from in [usize::MAX, 1, 0, 5] {
        for k in [1usize, 2, 3, 5, 15] {
            let layers = shards(4);
            let owners = Owners::new(&layers);
            let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
                owners.attend(layer, start, rows, tokens)
            };
            let mut drafter = Oracle {
                truth: plain.tokens.clone(),
                prompt: prompt.len(),
                wrong_from,
            };
            let mut logits: Vec<Vec<f32>> = Vec::new();
            let (out, stats) = model
                .generate_speculative(
                    &prompt,
                    speculative_limits(max_new, None),
                    k,
                    &mut drafter,
                    grouped,
                    |head, rows| Ok(head.forward(rows, 1 << 16)?),
                    &attend,
                    |step, l, _| {
                        assert_eq!(step, logits.len());
                        logits.push(l.to_vec());
                        Ok(())
                    },
                )
                .unwrap();
            let label = format!("wrong from {wrong_from}, k {k}");
            assert_eq!(out.tokens, plain.tokens, "{label}");
            assert_eq!(out.context_tokens, plain.context_tokens, "{label}");
            assert!(!out.reached_eos);
            // The logits that gave each token are those of plain decoding to the tolerance of the sums over the shards.
            assert_eq!(logits.len(), plain_logits.len());
            for (a, b) in logits.iter().zip(&plain_logits) {
                let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.);
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * scale),
                    "{label}: logits"
                );
            }
            assert!(
                stats.accepted <= stats.drafted && stats.passes >= 1,
                "{label}: {stats:?}"
            );
            // One ask of every layer for the prompt and one for each pass.
            assert_eq!(owners.asked.get(), 2 * (1 + stats.passes), "{label}");
            if wrong_from == usize::MAX {
                // Every guess confirmed: a pass keeps k + 1 tokens, so the 11 tokens after the first take ceil(11 / (k + 1)) passes.
                assert_eq!(stats.passes, 11usize.div_ceil(k + 1), "{label}");
                assert_eq!(stats.accepted, stats.drafted, "{label}");
            }
            if wrong_from == 0 {
                // No guess confirmed: one token a pass, as plain decoding.
                assert_eq!(stats.passes, 11, "{label}");
                assert_eq!(stats.accepted, 0, "{label}");
            }
        }
    }
}

#[test]
fn a_prompt_of_hundreds_of_tokens_goes_to_the_owners_in_chunks_and_gives_the_tokens_of_decoding_it_whole()
 {
    use crate::MAX_CHUNKED_PROMPT_TOKENS;
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    // 300 tokens: more than the 128 rows a stack takes in one chunk and than the 16 rows of a request to an owner.
    let prompt: Vec<u32> = (0..300).map(|i| ((i * 7 + i / 3) % 11) as u32).collect();
    let max_new = 8;
    // The reference: the model's own attention, the prompt in chunks of 100 rows (the engine takes 128 at most), then one token a step.
    let embed = |ids: &[u32]| {
        let width = embeddings.cols();
        Tensor::new(
            ids.len(),
            width,
            ids.iter()
                .flat_map(|&id| {
                    embeddings.data()[id as usize * width..(id as usize + 1) * width]
                        .iter()
                        .copied()
                })
                .collect(),
        )
        .unwrap()
    };
    let next =
        |session: &mut crate::DecoderStackSession<'_>, ids: &[u32], wanted: bool| -> Option<u32> {
            session
                .append_grouped_with(&embed(ids), 1 << 24, experts, |hidden| {
                    if !wanted {
                        return Ok(None);
                    }
                    let last = Tensor::new(
                        1,
                        HIDDEN,
                        hidden.data()[hidden.data().len() - HIDDEN..].to_vec(),
                    )?;
                    let logits = head.forward(&last, 1 << 16)?;
                    let mut best = 0;
                    for id in 1..logits.cols() {
                        if logits.data()[id] > logits.data()[best] {
                            best = id;
                        }
                    }
                    Ok(Some(best as u32))
                })
                .unwrap()
        };
    let mut session = stack.session(prompt.len() + max_new, 1 << 24).unwrap();
    let chunks: Vec<&[u32]> = prompt.chunks(100).collect();
    let mut want = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if let Some(id) = next(&mut session, chunk, i + 1 == chunks.len()) {
            want.push(id);
        }
    }
    while want.len() < max_new {
        let last = *want.last().unwrap();
        want.push(next(&mut session, &[last], true).unwrap());
    }
    // Without guesses: one ask of each of the 2 layers for each chunk of 16 rows and for each of the steps that follow.
    let layers = shards(4);
    let owners = Owners::with_capacity(&layers, 320);
    let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
        owners.attend(layer, start, rows, tokens)
    };
    let out = model
        .generate_attend(
            &prompt,
            speculative_limits(max_new, None),
            experts,
            |h, r| Ok(h.forward(r, 1 << 16)?),
            &attend,
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(out.tokens, want);
    assert_eq!(out.context_tokens, prompt.len() + max_new - 1);
    assert_eq!(
        owners.asked.get(),
        2 * (prompt.len().div_ceil(16) + max_new - 1)
    );
    // The rows of the prompt reach the experts together (PERF-165: the plain run asked once a row, 16 x 48 round trips a chunk of 16 rows where a pass of guessed tokens asks 48): the tokens are
    // the same, the experts are asked once a layer for each chunk of 16 rows of the prompt, and a row at a time only for the decode steps that follow.
    let layers = shards(4);
    let owners = Owners::with_capacity(&layers, 320);
    let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
        owners.attend(layer, start, rows, tokens)
    };
    let per_row = std::cell::Cell::new(0usize);
    let per_pass = std::cell::Cell::new(0usize);
    let out = model
        .generate_attend_tokens(
            &prompt,
            speculative_limits(max_new, None),
            |layer, ids, x| {
                per_row.set(per_row.get() + 1);
                experts(layer, ids, x)
            },
            |layer, groups, hidden| {
                per_pass.set(per_pass.get() + 1);
                grouped(layer, groups, hidden)
            },
            |h, r| Ok(h.forward(r, 1 << 16)?),
            &attend,
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(out.tokens, want);
    assert_eq!(out.context_tokens, prompt.len() + max_new - 1);
    assert_eq!(per_pass.get(), 2 * prompt.len().div_ceil(16));
    assert_eq!(per_row.get(), 2 * (max_new - 1));
    assert_eq!(
        owners.asked.get(),
        2 * (prompt.len().div_ceil(16) + max_new - 1)
    );
    // With guesses, right and wrong ones.
    for (wrong_from, k) in [(usize::MAX, 5usize), (2, 3)] {
        let layers = shards(2);
        let owners = Owners::with_capacity(&layers, 340);
        let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
            owners.attend(layer, start, rows, tokens)
        };
        let mut drafter = Oracle {
            truth: want.clone(),
            prompt: prompt.len(),
            wrong_from,
        };
        let (out, _) = model
            .generate_speculative(
                &prompt,
                speculative_limits(max_new, None),
                k,
                &mut drafter,
                grouped,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, want, "wrong from {wrong_from}, k {k}");
    }
    // The bounds: a prompt that would not fit a cache is refused, and a run that feeds it in one chunk still takes 128 tokens at most.
    let too_long = vec![1u32; MAX_CHUNKED_PROMPT_TOKENS + 1];
    let layers = shards(1);
    let owners = Owners::new(&layers);
    let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
        owners.attend(layer, start, rows, tokens)
    };
    assert!(
        model
            .generate_attend(
                &too_long,
                speculative_limits(2, None),
                experts,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(())
            )
            .is_err()
    );
    assert!(
        model
            .generate(&prompt, speculative_limits(2, None), experts, |_, _, _| Ok(
                ()
            ))
            .is_err()
    );
    assert_eq!(owners.asked.get(), 0);
}

#[test]
fn a_stop_token_inside_a_pass_ends_the_generation_there_and_the_limit_bounds_the_guesses() {
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    let prompt = [3u32, 7, 1, 9];
    let free = model
        .generate(&prompt, speculative_limits(10, None), experts, |_, _, _| {
            Ok(())
        })
        .unwrap();
    // A stop token that plain decoding generates as its fourth token.
    let eos = free.tokens[3];
    let first = free.tokens.iter().position(|t| *t == eos).unwrap();
    let plain = model
        .generate(
            &prompt,
            speculative_limits(10, Some(eos)),
            experts,
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(plain.tokens.len(), first + 1);
    assert!(plain.reached_eos);
    for k in [1usize, 3, 6] {
        let layers = shards(2);
        let owners = Owners::new(&layers);
        let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
            owners.attend(layer, start, rows, tokens)
        };
        let mut drafter = Oracle {
            truth: free.tokens.clone(),
            prompt: prompt.len(),
            wrong_from: usize::MAX,
        };
        let (out, _) = model
            .generate_speculative(
                &prompt,
                speculative_limits(10, Some(eos)),
                k,
                &mut drafter,
                grouped,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, plain.tokens, "k {k}");
        assert!(out.reached_eos);
        assert_eq!(out.context_tokens, plain.context_tokens);
    }
    // With three tokens wanted, one is generated by the prompt and a pass keeps at most one guess and adds its own, whatever k.
    let layers = shards(2);
    let owners = Owners::new(&layers);
    let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
        owners.attend(layer, start, rows, tokens)
    };
    let mut drafter = Oracle {
        truth: free.tokens.clone(),
        prompt: prompt.len(),
        wrong_from: usize::MAX,
    };
    let (out, stats) = model
        .generate_speculative(
            &prompt,
            speculative_limits(3, None),
            6,
            &mut drafter,
            grouped,
            |h, r| Ok(h.forward(r, 1 << 16)?),
            &attend,
            |_, _, _| Ok(()),
        )
        .unwrap();
    assert_eq!(out.tokens, free.tokens[..3].to_vec());
    assert_eq!((stats.passes, stats.drafted), (1, 1));
    // Invalid widths and requests are refused before anything is asked.
    for k in [0usize, 16, 40] {
        let mut d = Oracle {
            truth: vec![],
            prompt: 4,
            wrong_from: 0,
        };
        assert!(
            model
                .generate_speculative(
                    &prompt,
                    speculative_limits(4, None),
                    k,
                    &mut d,
                    grouped,
                    |h, r| Ok(h.forward(r, 1 << 16)?),
                    &attend,
                    |_, _, _| Ok(())
                )
                .is_err(),
            "k {k}"
        );
    }
    assert_eq!(owners.asked.get(), 2 * 2);
}

#[test]
fn the_guess_by_repetition_generates_plain_tokens_on_a_prompt_that_repeats_itself() {
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    // A prompt that repeats a short phrase, so that the guess has something to find.
    let prompt = [2u32, 5, 8, 2, 5, 8, 2, 5];
    let plain = model
        .generate(&prompt, speculative_limits(16, None), experts, |_, _, _| {
            Ok(())
        })
        .unwrap();
    for k in [2usize, 4] {
        let layers = shards(4);
        let owners = Owners::new(&layers);
        let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
            owners.attend(layer, start, rows, tokens)
        };
        let mut drafter = crate::RepetitionDrafter::default();
        let (out, stats) = model
            .generate_speculative(
                &prompt,
                speculative_limits(16, None),
                k,
                &mut drafter,
                grouped,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, plain.tokens, "k {k}");
        assert!(
            stats.drafted > 0,
            "the guess found nothing to repeat: {stats:?}"
        );
        assert!(stats.passes <= 15);
    }
}

#[test]
fn the_cost_aware_guess_generates_plain_tokens_whatever_it_chooses_to_send() {
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    let prompt = [2u32, 5, 8, 2, 5, 8, 2, 5];
    let plain = model
        .generate(&prompt, speculative_limits(16, None), experts, |_, _, _| {
            Ok(())
        })
        .unwrap();
    // Rows that cost nothing (it sends all it can), rows that cost a lot (it sends little or nothing): the tokens are the plain ones either way.
    for (cost, k) in [
        (crate::RowCost::new(1.0, 0.0), 3usize),
        (crate::RowCost::new(1.0, 0.0), 4),
        (crate::RowCost::default(), 4),
        (crate::RowCost::new(10.0, 1000.0), 4),
    ] {
        let layers = shards(4);
        let owners = Owners::new(&layers);
        let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
            owners.attend(layer, start, rows, tokens)
        };
        let mut drafter = crate::CostAwareDrafter::new(cost);
        let (out, stats) = model
            .generate_speculative(
                &prompt,
                speculative_limits(16, None),
                k,
                &mut drafter,
                grouped,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, plain.tokens, "{cost:?}, k {k}");
        if cost.per_row_ms == 0.0 {
            assert!(
                stats.drafted > 0,
                "rows are free yet nothing was sent: {stats:?}"
            );
        }
        if cost.per_row_ms >= 1000.0 {
            assert_eq!(
                stats.drafted, 0,
                "a row costs 100 passes yet guesses were sent"
            );
        }
    }
}

#[test]
fn a_prompt_longer_than_a_chunk_goes_through_the_stack_in_chunks_and_generates_the_plain_tokens() {
    use attend_fixture::*;
    let (embeddings, stack, head) = speculative_model();
    let model = GreedyModel::new(&embeddings, &stack, &head).unwrap();
    // 20 tokens: a chunk of 16 and one of 4.
    let prompt: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 11).collect();
    let plain = model
        .generate(&prompt, speculative_limits(4, None), experts, |_, _, _| {
            Ok(())
        })
        .unwrap();
    for k in [1usize, 3] {
        let layers = shards(2);
        let owners = Owners::new(&layers);
        let attend = |layer: usize, start: usize, rows: &[f32], tokens: usize| {
            owners.attend(layer, start, rows, tokens)
        };
        let mut drafter = crate::RepetitionDrafter::default();
        let (out, _) = model
            .generate_speculative(
                &prompt,
                speculative_limits(4, None),
                k,
                &mut drafter,
                grouped,
                |h, r| Ok(h.forward(r, 1 << 16)?),
                &attend,
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(out.tokens, plain.tokens, "k {k}");
        assert_eq!(out.context_tokens, plain.context_tokens, "k {k}");
        // Two asks of every layer for the prompt's two chunks, then one for each pass.
        assert!(owners.asked.get() >= 2 * 2, "k {k}");
    }
}
