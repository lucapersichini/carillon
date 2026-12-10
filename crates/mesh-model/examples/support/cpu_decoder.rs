//! Resident synthetic Transformer/MoE comparison; no checkpoint or network I/O.
use mesh_engine::{
    AttentionConfig, CausalAttention, OutputHead, ProjectionKernel, RmsNorm, Tensor,
    gated::{GatedExpert, GatedKernel, RoutingNormalization},
};
use mesh_model::{DecoderLayer, DecoderStack, GenerationLimits, GreedyModel, Result};
use std::{hint::black_box, time::Instant};

pub struct Fixture {
    pub emb: Tensor,
    pub stack: DecoderStack,
    pub head: OutputHead,
    pub experts: Vec<Vec<GatedExpert>>,
    pub payload: usize,
    pub top_k: usize,
}
pub fn build(h: usize, vocab: usize) -> Result<Fixture> {
    build_top_k(h, vocab, 2)
}
pub fn build_top_k(h: usize, vocab: usize, top_k: usize) -> Result<Fixture> {
    build_precision(h, vocab, top_k, false)
}
#[allow(dead_code)]
pub fn build_bf16(h: usize, vocab: usize) -> Result<Fixture> {
    build_precision(h, vocab, 2, true)
}
fn build_precision(h: usize, vocab: usize, top_k: usize, expert_bf16: bool) -> Result<Fixture> {
    let (layers, experts, inter) = (2, 8, h * 2);
    let mut seed = 42u64;
    let mut tensor = |rows: usize, cols: usize, bf16: bool| {
        let data = (0..rows * cols)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if bf16 {
                    let exponent = 125usize.saturating_sub(cols.ilog2().div_ceil(2) as usize);
                    let word = (((seed >> 32) & 1) as u16) << 15
                        | (exponent as u16) << 7
                        | ((seed >> 40) & 127) as u16;
                    f32::from_bits(u32::from(word) << 16)
                } else {
                    ((seed >> 32) as u32 as f32 / u32::MAX as f32 - 0.5) / (cols as f32).sqrt()
                }
            })
            .collect();
        Tensor::new(rows, cols, data)
    };
    let emb = tensor(vocab, h, false)?;
    let mut blocks = Vec::new();
    let mut bank = Vec::new();
    for _ in 0..layers {
        let attention = CausalAttention::new(
            AttentionConfig {
                query_heads: 4,
                kv_heads: 4,
                rope_theta: 10000.,
                max_positions: 32,
            },
            [
                tensor(h, h, false)?,
                tensor(h, h, false)?,
                tensor(h, h, false)?,
                tensor(h, h, false)?,
            ],
            Some(RmsNorm::new(vec![1.; h], 1e-5)?),
            Some(RmsNorm::new(vec![1.; h], 1e-5)?),
        )?;
        blocks.push(DecoderLayer::new(
            attention,
            RmsNorm::new(vec![1.; h], 1e-5)?,
            RmsNorm::new(vec![1.; h], 1e-5)?,
            tensor(experts, h, false)?,
            top_k,
            RoutingNormalization::FullSoftmax,
        )?);
        let mut weights = Vec::new();
        for _ in 0..experts {
            weights.push(GatedExpert::new(
                tensor(inter, h, expert_bf16)?,
                tensor(inter, h, expert_bf16)?,
                tensor(h, inter, expert_bf16)?,
            )?);
        }
        bank.push(weights);
    }
    let head = OutputHead::new(RmsNorm::new(vec![1.; h], 1e-5)?, tensor(vocab, h, false)?)?;
    let payload =
        (2 * vocab * h + layers * (4 * h * h + experts * h + experts * 3 * h * inter + 4 * h) + h)
            * 4;
    Ok(Fixture {
        emb,
        stack: DecoderStack::new(blocks)?,
        head,
        experts: bank,
        payload,
        top_k,
    })
}
pub type Routes = Vec<(usize, Vec<usize>)>;
pub struct Run {
    pub routes: Routes,
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
    pub wall_ms: f64,
    pub step_ms: Vec<f64>,
}
pub fn run(
    f: &mut Fixture,
    kernel: ProjectionKernel,
    capture: bool,
    expected_routes: Option<&[(usize, Vec<usize>)]>,
) -> Result<Run> {
    run_with(
        f,
        kernel,
        capture,
        expected_routes,
        |bank, layer, ids, x, kernel| {
            ids.iter()
                .map(|id| {
                    let e = &bank[layer][*id];
                    Ok(e.execute_with_kernel(x, e.workspace_bytes()?, kernel)?)
                })
                .collect()
        },
    )
}
pub fn run_with(
    f: &mut Fixture,
    kernel: ProjectionKernel,
    capture: bool,
    expected_routes: Option<&[(usize, Vec<usize>)]>,
    mut execute: impl FnMut(
        &[Vec<GatedExpert>],
        usize,
        &[usize],
        &[f32],
        GatedKernel,
    ) -> Result<Vec<Vec<f32>>>,
) -> Result<Run> {
    f.stack.set_projection_kernel(kernel);
    f.head.set_projection_kernel(kernel);
    let expert_kernel = match kernel {
        ProjectionKernel::Reference => GatedKernel::Reference,
        ProjectionKernel::MatrixMultiply => GatedKernel::MatrixMultiply,
        // The dense thread budget does not change the sequential expert kernel.
        #[cfg(feature = "faer-cpu")]
        ProjectionKernel::Faer | ProjectionKernel::FaerThreads(_) => GatedKernel::Faer,
    };
    let limits = GenerationLimits {
        max_new_tokens: 4,
        eos_token: None,
        cache_bytes: f.stack.cache_payload_bytes(7)?,
        // Conservative seven-row bound covers prefix scores plus retained group outputs.
        stack_workspace_bytes: f.stack.workspace_bytes(7)?
            + f.stack.layer_count()
                * mesh_model::grouped_workspace_extra(f.head.hidden_size(), f.top_k)?,
        embedding_bytes: 4 * f.head.hidden_size() * 4,
        head_workspace_bytes: f.head.workspace_bytes(1)? + f.head.hidden_size() * 4,
    };
    let model = GreedyModel::new(&f.emb, &f.stack, &f.head)?;
    let mut logits = Vec::new();
    let mut routes = Vec::new();
    let mut route_index = 0;
    let mut times = Vec::with_capacity(4);
    let start = Instant::now();
    let mut previous = start;
    let output = model.generate(
        &[1, 7, 3, 9],
        limits,
        |layer, ids, x| {
            if let Some(expected) = expected_routes
                && expected
                    .get(route_index)
                    .is_none_or(|(l, selected)| *l != layer || selected != ids)
            {
                return Err("selected expert work changed".into());
            }
            route_index += 1;
            if capture {
                routes.push((layer, ids.to_vec()));
            }
            execute(&f.experts, layer, ids, x, expert_kernel)
        },
        |_, values, id| {
            let now = Instant::now();
            times.push(now.duration_since(previous).as_secs_f64() * 1000.);
            previous = now;
            black_box(values);
            black_box(id);
            if capture {
                logits.push(values.to_vec());
            }
            Ok(())
        },
    )?;
    if expected_routes.is_some_and(|expected| expected.len() != route_index) {
        return Err("route count changed".into());
    }
    Ok(Run {
        routes,
        tokens: output.tokens,
        logits,
        wall_ms: start.elapsed().as_secs_f64() * 1000.,
        step_ms: times,
    })
}
pub fn check(a: &Run, b: &Run) -> Result<f32> {
    if a.routes != b.routes || a.tokens != b.tokens || a.logits.len() != 4 || b.logits.len() != 4 {
        return Err("synthetic generation mismatch".into());
    }
    let mut maximum = 0f32;
    for (a, b) in a.logits.iter().zip(&b.logits) {
        if a.len() != b.len() {
            return Err("logit shape mismatch".into());
        }
        for (&a, &b) in a.iter().zip(b) {
            let error = (a - b).abs();
            if !a.is_finite() || !b.is_finite() || error > 1e-5 + 2e-4 * a.abs() {
                return Err("logit tolerance exceeded".into());
            }
            maximum = maximum.max(error);
        }
    }
    Ok(maximum)
}
