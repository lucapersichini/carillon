//! Sessions generated together equal sessions generated one by one, bit for bit. A two-layer model with grouped
//! routing over six experts, so that tokens really do share experts.
use super::*;
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm,
    gated::{GatedExpert, RoutingNormalization},
};
use std::cell::RefCell;

const HIDDEN: usize = 8;
const VOCAB: usize = 11;
const LAYERS: usize = 2;
const EXPERTS: usize = 6;
const INTERMEDIATE: usize = 6;

fn weights(rows: usize, cols: usize, salt: usize) -> Tensor {
    Tensor::new(
        rows,
        cols,
        (0..rows * cols)
            .map(|i| (((i * 7 + salt * 5) % 23) as f32 - 11.) / 23.)
            .collect(),
    )
    .unwrap()
}
struct Model {
    embeddings: Tensor,
    stack: DecoderStack,
    head: OutputHead,
    experts: Vec<Vec<GatedExpert>>,
}
fn model() -> Model {
    let layers = (0..LAYERS)
        .map(|l| {
            crate::DecoderLayer::new(
                CausalAttention::new(
                    AttentionConfig {
                        query_heads: 2,
                        kv_heads: 2,
                        rope_theta: 10000.,
                        max_positions: 256,
                    },
                    [
                        weights(HIDDEN, HIDDEN, 10 * l + 1),
                        weights(HIDDEN, HIDDEN, 10 * l + 2),
                        weights(HIDDEN, HIDDEN, 10 * l + 3),
                        weights(HIDDEN, HIDDEN, 10 * l + 4),
                    ],
                    Some(RmsNorm::new(vec![0.9; HIDDEN], 1e-5).unwrap()),
                    Some(RmsNorm::new(vec![1.1; HIDDEN], 1e-5).unwrap()),
                )
                .unwrap(),
                RmsNorm::new(vec![1.; HIDDEN], 1e-5).unwrap(),
                RmsNorm::new(vec![1.; HIDDEN], 1e-5).unwrap(),
                weights(EXPERTS, HIDDEN, 10 * l + 5),
                2,
                RoutingNormalization::FullSoftmax,
            )
            .unwrap()
        })
        .collect();
    Model {
        embeddings: weights(VOCAB, HIDDEN, 77),
        stack: DecoderStack::new(layers).unwrap(),
        head: OutputHead::new(
            RmsNorm::new(vec![1.; HIDDEN], 1e-5).unwrap(),
            weights(VOCAB, HIDDEN, 78),
        )
        .unwrap(),
        experts: (0..LAYERS)
            .map(|l| {
                (0..EXPERTS)
                    .map(|e| {
                        GatedExpert::new(
                            weights(INTERMEDIATE, HIDDEN, 100 + 10 * l + e),
                            weights(INTERMEDIATE, HIDDEN, 200 + 10 * l + e),
                            weights(HIDDEN, INTERMEDIATE, 300 + 10 * l + e),
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect(),
    }
}
fn limits(eos: Option<u32>) -> GenerationLimits {
    GenerationLimits {
        max_new_tokens: 6,
        eos_token: eos,
        cache_bytes: 1 << 16,
        stack_workspace_bytes: 1 << 20,
        embedding_bytes: 1 << 12,
        head_workspace_bytes: 1 << 12,
    }
}
impl Model {
    fn one(&self, layer: usize, ids: &[usize], x: &[f32]) -> Result<Vec<Vec<f32>>> {
        Ok(ids
            .iter()
            .map(|&id| self.experts[layer][id].execute(x, 1 << 20).unwrap())
            .collect())
    }
    fn many(&self, layer: usize, groups: &[TokenGroup], hidden: &Tensor) -> Result<Vec<Vec<f32>>> {
        Ok(groups
            .iter()
            .map(|g| {
                g.tokens
                    .iter()
                    .flat_map(|&t| {
                        self.experts[layer][g.expert]
                            .execute(&hidden.data()[t * HIDDEN..(t + 1) * HIDDEN], 1 << 20)
                            .unwrap()
                    })
                    .collect()
            })
            .collect())
    }
}
type Trace = Vec<(usize, u32, Vec<u32>)>;
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
/// Each prompt generated alone: tokens, outputs and the (step, id, logits) it observed.
fn sequential(
    m: &Model,
    prompts: &[&[u32]],
    l: GenerationLimits,
) -> (Vec<GenerationOutput>, Vec<Trace>) {
    let greedy = GreedyModel::new(&m.embeddings, &m.stack, &m.head).unwrap();
    let mut outputs = Vec::new();
    let mut traces = Vec::new();
    for prompt in prompts {
        let mut trace = Trace::new();
        outputs.push(
            greedy
                .generate(
                    prompt,
                    l,
                    |layer, ids, x| m.one(layer, ids, x),
                    |step, logits, id| {
                        trace.push((step, id, bits(logits)));
                        Ok(())
                    },
                )
                .unwrap(),
        );
        traces.push(trace);
    }
    (outputs, traces)
}
struct BatchRun {
    outputs: Vec<GenerationOutput>,
    traces: Vec<Trace>,
    /// Calls of the token provider, groups handed to it and expert executions it was asked for.
    calls: usize,
    groups: usize,
    expert_tokens: usize,
}
fn batched(m: &Model, prompts: &[&[u32]], l: GenerationLimits) -> BatchRun {
    let greedy = GreedyModel::new(&m.embeddings, &m.stack, &m.head).unwrap();
    let traces = RefCell::new(vec![Trace::new(); prompts.len()]);
    let (mut calls, mut groups, mut expert_tokens) = (0, 0, 0);
    let outputs = greedy
        .generate_batch(
            prompts,
            l,
            |_, layer, ids, x| m.one(layer, ids, x),
            |layer, g, hidden| {
                calls += 1;
                groups += g.len();
                expert_tokens += g.iter().map(|g| g.tokens.len()).sum::<usize>();
                assert!(g.windows(2).all(|w| w[0].expert < w[1].expert));
                assert!(g.iter().all(|g| g.tokens.windows(2).all(|w| w[0] < w[1])));
                m.many(layer, g, hidden)
            },
            |head, hidden| Ok(head.forward(hidden, 1 << 20)?),
            |session, step, logits, id| {
                traces.borrow_mut()[session].push((step, id, bits(logits)));
                Ok(())
            },
        )
        .unwrap();
    BatchRun {
        outputs,
        traces: traces.into_inner(),
        calls,
        groups,
        expert_tokens,
    }
}

#[test]
fn sessions_generated_together_equal_sessions_generated_one_by_one() {
    let m = model();
    let prompt_sets: [&[&[u32]]; 4] = [
        &[&[1, 2, 3]],
        &[&[1, 2, 3], &[4, 5]],
        &[&[0, 7, 3, 9], &[4], &[10, 1]],
        &[&[3, 3], &[3, 3], &[3, 3], &[8, 2, 5, 6, 1]],
    ];
    for prompts in prompt_sets {
        let l = limits(None);
        let (want, want_traces) = sequential(&m, prompts, l);
        let got = batched(&m, prompts, l);
        assert_eq!(got.outputs, want, "{prompts:?}");
        assert_eq!(got.traces, want_traces, "{prompts:?}");
        for output in &want {
            assert_eq!(output.tokens.len(), 6);
        }
    }
}

#[test]
fn a_session_that_reaches_eos_leaves_and_the_others_carry_on() {
    let m = model();
    let prompts: [&[u32]; 3] = [&[1, 2, 3], &[4, 5], &[6, 7, 8]];
    let (free, _) = sequential(&m, &prompts, limits(None));
    // Stop session 1 at its third token, and make sure the other two do not stop there.
    let eos = free[1].tokens[2];
    let l = limits(Some(eos));
    let (want, want_traces) = sequential(&m, &prompts, l);
    let got = batched(&m, &prompts, l);
    assert_eq!(got.outputs, want);
    assert_eq!(got.traces, want_traces);
    assert!(want[1].reached_eos && want[1].tokens.len() <= 3);
    // A one-token limit finishes every session at its prefill and never runs a lockstep step.
    let mut l = limits(None);
    l.max_new_tokens = 1;
    let (want, _) = sequential(&m, &prompts, l);
    let got = batched(&m, &prompts, l);
    assert_eq!(got.outputs, want);
    assert_eq!(got.calls, 0);
}

#[test]
fn tokens_that_choose_the_same_expert_share_one_call_of_it() {
    let m = model();
    // Two identical prompts route identically: every expert is asked for once, with both tokens.
    let same: [&[u32]; 2] = [&[2, 4, 6], &[2, 4, 6]];
    let got = batched(&m, &same, limits(None));
    assert_eq!(got.traces[0], got.traces[1]);
    // Five lockstep steps, each over two layers.
    assert_eq!(got.calls, 5 * LAYERS);
    assert_eq!(got.expert_tokens, 2 * got.groups);
    // Different prompts have more groups than one session but never more than the experts they choose in total.
    let four: [&[u32]; 4] = [&[1, 2], &[3, 4], &[5, 6], &[7, 8]];
    let got = batched(&m, &four, limits(None));
    assert_eq!(got.calls, 5 * LAYERS);
    assert!(
        got.groups < got.expert_tokens,
        "{} {}",
        got.groups,
        got.expert_tokens
    );
    assert_eq!(got.expert_tokens, 4 * 2 * 5 * LAYERS);
}

#[test]
fn a_failed_step_leaves_every_session_unchanged() {
    let m = model();
    let sessions_input = Tensor::new(
        2,
        HIDDEN,
        (0..2 * HIDDEN).map(|i| i as f32 / 9. - 0.4).collect(),
    )
    .unwrap();
    let mut a = m.stack.session(8, 1 << 16).unwrap();
    let mut b = m.stack.session(8, 1 << 16).unwrap();
    let mut seen = 0;
    let failed = m.stack.append_batch(
        &mut [&mut a, &mut b],
        &sessions_input,
        1 << 20,
        |layer, groups, hidden| {
            seen += 1;
            if layer == 1 {
                return Err("provider failure".into());
            }
            m.many(layer, groups, hidden)
        },
    );
    assert!(failed.is_err());
    assert_eq!(seen, 2);
    assert_eq!((a.len(), b.len()), (0, 0));
    assert!(a.layer_positions().all(|p| p == 0) && b.layer_positions().all(|p| p == 0));
    let ok = m
        .stack
        .append_batch(
            &mut [&mut a, &mut b],
            &sessions_input,
            1 << 20,
            |layer, groups, hidden| m.many(layer, groups, hidden),
        )
        .unwrap();
    assert_eq!((ok.rows(), ok.cols(), a.len(), b.len()), (2, HIDDEN, 1, 1));
    // A session of another stack, a wrong number of rows, and a full session are refused.
    let other = model();
    let mut foreign = other.stack.session(8, 1 << 16).unwrap();
    assert!(
        m.stack
            .append_batch(
                &mut [&mut a, &mut foreign],
                &sessions_input,
                1 << 20,
                |l, g, h| m.many(l, g, h)
            )
            .is_err()
    );
    assert!(
        m.stack
            .append_batch(&mut [&mut a], &sessions_input, 1 << 20, |l, g, h| m
                .many(l, g, h))
            .is_err()
    );
    assert!(
        m.stack
            .append_batch(&mut [], &sessions_input, 1 << 20, |l, g, h| m.many(l, g, h))
            .is_err()
    );
    let mut full = m.stack.session(1, 1 << 16).unwrap();
    let one = Tensor::new(1, HIDDEN, vec![0.1; HIDDEN]).unwrap();
    m.stack
        .append_batch(&mut [&mut full], &one, 1 << 20, |l, g, h| m.many(l, g, h))
        .unwrap();
    assert!(
        m.stack
            .append_batch(&mut [&mut full], &one, 1 << 20, |l, g, h| m.many(l, g, h))
            .is_err()
    );
    assert_eq!(full.len(), 1);
}

#[test]
fn invalid_batches_never_call_a_provider() {
    let m = model();
    let greedy = GreedyModel::new(&m.embeddings, &m.stack, &m.head).unwrap();
    let ok: [&[u32]; 2] = [&[1], &[2]];
    let many = vec![&ok[0]; MAX_BATCH_SESSIONS + 1];
    let many: Vec<&[u32]> = many.into_iter().copied().collect();
    let bad_cases: Vec<(Vec<&[u32]>, GenerationLimits)> = vec![
        (vec![], limits(None)),
        (many, limits(None)),
        (vec![&[], &[1]], limits(None)),
        (vec![&[VOCAB as u32], &[1]], limits(None)),
        (
            ok.to_vec(),
            GenerationLimits {
                head_workspace_bytes: 1,
                ..limits(None)
            },
        ),
        (
            ok.to_vec(),
            GenerationLimits {
                cache_bytes: 1,
                ..limits(None)
            },
        ),
        (
            ok.to_vec(),
            GenerationLimits {
                max_new_tokens: 0,
                ..limits(None)
            },
        ),
        (
            ok.to_vec(),
            GenerationLimits {
                eos_token: Some(VOCAB as u32),
                ..limits(None)
            },
        ),
    ];
    for (prompts, l) in bad_cases {
        assert!(
            greedy
                .generate_batch(
                    &prompts,
                    l,
                    |_, _, _, _| panic!("not admitted"),
                    |_, _, _| panic!("not admitted"),
                    |_, _| panic!("not admitted"),
                    |_, _, _, _| panic!("not admitted"),
                )
                .is_err()
        );
    }
    // A head that returns the wrong number of rows is an error, not a silent misattribution.
    let wrong = greedy.generate_batch(
        &ok,
        limits(None),
        |_, layer, ids, x| m.one(layer, ids, x),
        |layer, g, hidden| m.many(layer, g, hidden),
        |head, hidden| {
            let rows = head.forward(hidden, 1 << 20)?;
            Ok(Tensor::new(
                1,
                rows.cols(),
                rows.data()[..rows.cols()].to_vec(),
            )?)
        },
        |_, _, _, _| Ok(()),
    );
    assert!(wrong.is_err());
}
