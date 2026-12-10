use super::*;
use crate::DecoderLayer;
use mesh_engine::{AttentionConfig, CausalAttention, RmsNorm, gated::RoutingNormalization};

fn stack() -> DecoderStack {
    DecoderStack::new(
        (0..2)
            .map(|_| {
                let matrix = || Tensor::new(2, 2, vec![1., 0., 0., 1.]).unwrap();
                DecoderLayer::new(
                    CausalAttention::new(
                        AttentionConfig {
                            query_heads: 1,
                            kv_heads: 1,
                            rope_theta: 10000.,
                            max_positions: 4,
                        },
                        [matrix(), matrix(), matrix(), matrix()],
                        None,
                        None,
                    )
                    .unwrap(),
                    RmsNorm::new(vec![1.; 2], 1.).unwrap(),
                    RmsNorm::new(vec![1.; 2], 1.).unwrap(),
                    Tensor::new(2, 2, vec![0.; 4]).unwrap(),
                    2,
                    RoutingNormalization::FullSoftmax,
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap()
}
fn input(a: f32) -> Tensor {
    Tensor::new(1, 2, vec![a, 0.3 - a]).unwrap()
}
fn provider(l: usize, id: usize, x: &[f32]) -> Result<Vec<f32>> {
    Ok(x.iter().map(|v| v * ((l + 1) * (id + 1)) as f32).collect())
}
fn error<T>(result: Result<T>, expected: PoolError) {
    let e = result.err().expect("expected rejection");
    assert_eq!(e.downcast_ref::<PoolError>(), Some(&expected));
}

#[test]
fn admission_checks_exact_global_payload_and_releases_without_reusing_ids() {
    let s = stack();
    let bytes = s.cache_payload_bytes(2).unwrap();
    error(SessionPool::new(&s, 0, bytes), PoolError::InvalidLimits);
    error(SessionPool::new(&s, 65, bytes), PoolError::InvalidLimits);
    error(SessionPool::new(&s, 2, 0), PoolError::InvalidLimits);
    let mut p = SessionPool::new(&s, 2, 2 * bytes - 1).unwrap();
    let a = p.admit(2).unwrap();
    error(
        p.admit(2),
        PoolError::CacheBudget {
            required: 2 * bytes,
            budget: 2 * bytes - 1,
        },
    );
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![a]);
    assert_eq!(p.cache_payload_bytes(), bytes);
    p.remove(a).unwrap();
    assert!(p.is_empty());
    assert_eq!(p.cache_payload_bytes(), 0);
    let b = p.admit(2).unwrap();
    assert_ne!(a, b);
    error(p.position(a), PoolError::Missing);
    let c = p.admit(1).unwrap();
    error(p.admit(1), PoolError::Full);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![b, c]);
    p.remove(c).unwrap();
    p.remove(b).unwrap();
    assert_eq!(p.cache_payload_bytes(), 0);
    p.next_id = u64::MAX;
    error(p.admit(1), PoolError::Overflow);
    assert!(p.is_empty());
    assert_eq!(p.cache_payload_bytes(), 0);
}

#[test]
fn failed_provider_and_head_yield_turn_without_committing_any_layer() {
    let s = stack();
    let mut p = SessionPool::new(&s, 3, 1024).unwrap();
    let a = p.admit(4).unwrap();
    let b = p.admit(4).unwrap();
    let c = p.admit(4).unwrap();
    error(
        p.append_with(
            b,
            &input(0.2),
            100000,
            |_, _, _| panic!("out-of-turn computation"),
            Ok,
        ),
        PoolError::NotTurn,
    );
    let chunk = Tensor::new(2, 2, vec![0.; 4]).unwrap();
    error(
        p.append_with(a, &chunk, 100000, provider, Ok),
        PoolError::OneTokenRequired,
    );
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![a, b, c]);
    p.append_with(a, &input(0.2), 100000, provider, Ok).unwrap();
    let failed = p.append_with(
        b,
        &input(0.7),
        100000,
        |l, id, x| {
            if l == 1 {
                Err("provider failure".into())
            } else {
                provider(l, id, x)
            }
        },
        Ok,
    );
    assert!(failed.is_err());
    assert_eq!(p.layer_positions(b).unwrap(), vec![0, 0]);
    let failed: Result<Tensor> = p.append_with(c, &input(-0.1), 100000, provider, |_| {
        Err("head failure".into())
    });
    assert!(failed.is_err());
    assert_eq!(p.layer_positions(c).unwrap(), vec![0, 0]);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![a, b, c]);
    assert_eq!(p.layer_positions(a).unwrap(), vec![1, 1]);
    p.remove(a).unwrap();
    p.append_with(b, &input(0.7), 100000, provider, Ok).unwrap();
    assert_eq!(p.layer_positions(b).unwrap(), vec![1, 1]);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![c, b]);
    p.append_with(c, &input(-0.1), 100000, provider, Ok)
        .unwrap();
    let failed: Result<Tensor> = p.append_with(b, &input(0.9), 100000, provider, |_| {
        Err("head failure at nonempty prefix".into())
    });
    assert!(failed.is_err());
    assert_eq!(p.layer_positions(b).unwrap(), vec![1, 1]);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![c, b]);
}

#[test]
fn interleaved_distinct_sequences_match_isolated_sessions_and_late_join_is_tail() {
    let s = stack();
    let mut p = SessionPool::new(&s, 3, 1024).unwrap();
    let a = p.admit(4).unwrap();
    let b = p.admit(4).unwrap();
    let mut independent_a = s.session(4, 1024).unwrap();
    let mut independent_b = s.session(4, 1024).unwrap();
    for step in 0..3 {
        for (id, independent, value) in [
            (a, &mut independent_a, 0.2 + step as f32),
            (b, &mut independent_b, -0.7 - step as f32),
        ] {
            let x = input(value);
            let expected = independent.append(&x, 100000, provider).unwrap();
            let actual = p.append_with(id, &x, 100000, provider, Ok).unwrap();
            assert_eq!(actual.data(), expected.data());
            assert_eq!(p.position(id).unwrap(), step + 1);
        }
    }
    let c = p.admit(1).unwrap();
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![a, b, c]);
    assert_eq!(p.layer_positions(c).unwrap(), vec![0, 0]);
}

#[test]
fn failed_budget_and_full_context_cannot_block_other_ready_sessions() {
    let s = stack();
    let mut p = SessionPool::new(&s, 2, 1024).unwrap();
    assert!(p.admit(0).is_err());
    assert!(p.admit(5).is_err());
    assert!(p.is_empty());
    let a = p.admit(1).unwrap();
    let b = p.admit(1).unwrap();
    assert!(p.append_with(a, &input(0.2), 0, provider, Ok).is_err());
    assert_eq!(p.position(a).unwrap(), 0);
    p.append_with(b, &input(0.3), 100000, provider, Ok).unwrap();
    p.append_with(a, &input(0.2), 100000, provider, Ok).unwrap();
    assert!(p.append_with(b, &input(0.4), 100000, provider, Ok).is_err());
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![a, b]);
    p.remove(a).unwrap();
    p.remove(b).unwrap();
    assert_eq!(p.len(), 0);
}

#[test]
fn paused_context_keeps_budget_without_blocking_ready_work_and_resume_joins_tail() {
    let s = stack();
    let mut p = SessionPool::new(&s, 3, 1024).unwrap();
    let a = p.admit_paused(2).unwrap();
    let b = p.admit(2).unwrap();
    let c = p.admit(2).unwrap();
    let bytes = p.cache_payload_bytes();
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![b, c]);
    p.append_with(b, &input(0.2), 100000, provider, Ok).unwrap();
    p.resume(a).unwrap();
    p.resume(a).unwrap();
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![c, b, a]);
    p.pause(c).unwrap();
    p.pause(c).unwrap();
    assert_eq!(p.cache_payload_bytes(), bytes);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), vec![b, a]);
    p.remove(c).unwrap();
    error(p.resume(c), PoolError::Missing);
    error(p.pause(c), PoolError::Missing);
    p.pause(a).unwrap();
    error(
        p.append_with(a, &input(0.1), 100000, provider, Ok),
        PoolError::NotTurn,
    );
    assert_eq!(p.layer_positions(a).unwrap(), vec![0, 0]);
}

#[test]
fn grouped_turns_preserve_nonempty_prefix_and_match_scalar_retry() {
    let s = stack();
    let mut scalar = s.session(2, 1024).unwrap();
    let budget = 4096;
    assert!(scalar.grouped_workspace_bytes(1).unwrap() <= budget);
    let mut p = SessionPool::new(&s, 2, 2048).unwrap();
    let a = p.admit(2).unwrap();
    let b = p.admit(2).unwrap();
    let grouped = |l: usize, ids: &[usize], x: &[f32]| {
        ids.iter()
            .map(|i| provider(l, *i, x))
            .collect::<Result<Vec<_>>>()
    };
    let first = p
        .append_grouped_with(a, &input(0.2), budget, grouped, Ok)
        .unwrap();
    assert_eq!(
        first.data(),
        scalar.append(&input(0.2), budget, provider).unwrap().data()
    );
    assert!(
        p.append_grouped_with(
            b,
            &input(0.3),
            budget,
            |l, ids, x| {
                if l == 1 {
                    Err("injected group failure".into())
                } else {
                    grouped(l, ids, x)
                }
            },
            Ok
        )
        .is_err()
    );
    assert_eq!(p.layer_positions(b).unwrap(), [0, 0]);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), [a, b]);
    let fault: Result<()> = p.append_grouped_with(a, &input(0.4), budget, grouped, |_| {
        Err("injected head failure".into())
    });
    assert!(fault.is_err());
    assert_eq!(p.layer_positions(a).unwrap(), [1, 1]);
    assert_eq!(p.ready_order().collect::<Vec<_>>(), [b, a]);
    p.append_grouped_with(b, &input(0.3), budget, grouped, Ok)
        .unwrap();
    let retry = p
        .append_grouped_with(a, &input(0.4), budget, grouped, Ok)
        .unwrap();
    assert_eq!(
        retry.data(),
        scalar.append(&input(0.4), budget, provider).unwrap().data()
    );
    p.remove(a).unwrap();
    p.remove(b).unwrap();
    assert_eq!(p.cache_payload_bytes(), 0);
}
