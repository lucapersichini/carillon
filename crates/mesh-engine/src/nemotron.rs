//! The Nemotron-H model (Nemotron 3 Nano 30B-A3B and its tiny test twin) in one process: embeddings, the blocks of the hybrid pattern, the final norm and the output head, with the state of a sequence (the Mamba-2 recurrences and
//! the attention caches) carried between calls, so that a prompt and then one token at a time give the logits of the whole sequence.
//!
//! This is the REAL model, not the made-up owner of `hybrid_owner`: it computes what the model's own code (`modeling_nemotron_h.py`) computes, and the tests compare it with that code's outputs on a tiny random model
//! (`docs/benchmarks/nemotron-tiny-reference.py`, `crates/mesh-model/tests/data/nemotron-tiny`) and with an independent numpy derivation (`nemotron-tiny-mirror.py`).
//!
//! A block is `h = h + mixer(rms_norm(h))` with the mixer of its letter in the pattern: `M` a Mamba-2 layer (`mamba2::Mamba2Shard`, one share per GROUP of heads: the model's gated RMS norm is over a group of
//! `inner / n_groups` values, so a share that is a whole group computes it exactly), `*` attention (grouped-query, causal, NO position encoding), `E` a mixture of squared-ReLU experts (a sigmoid router that picks with a
//! per-expert bias and weighs with the raw scores, normalised and scaled, plus a shared expert). The weights are the checkpoint's, as BF16 words (`u16`) for the matrices and `f32` for the small tensors; the arithmetic is float32.
//! The matrices of the experts and of the Mamba-2 layers go through the engine's kernels, so the bits of a run do not depend on the number of threads.
// The loops index the arrays the way the model's definition does (a head, a group, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]
use crate::hybrid_owner::IntParts;
use crate::intmat::{IntInput, IntKernel, IntMatrix};
use crate::mamba2::{Mamba2Shard, Mamba2ShardConfig, Mamba2ShardWeights};
use crate::relu2::Relu2Expert;
use crate::rowkernels::{project, project_pooled};
use crate::{EngineError, Result};
use std::sync::Arc;

/// The epsilon of every RMS norm of the model (the Mamba-2 share's own norms use this value).
pub const NORM_EPS: f32 = 1e-5;

/// The sizes of the model (`config.json` of the checkpoint).
#[derive(Clone, Debug, PartialEq)]
pub struct NemotronConfig {
    pub hidden: usize,
    /// One letter a block: `M` Mamba-2, `*` attention, `E` mixture of experts.
    pub pattern: String,
    pub vocab: usize,
    pub mamba_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state: usize,
    pub n_groups: usize,
    pub conv_kernel: usize,
    pub attention_heads: usize,
    pub kv_heads: usize,
    pub attention_head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub moe_width: usize,
    pub shared_width: usize,
    pub routed_scale: f32,
    pub norm_topk_prob: bool,
}
impl NemotronConfig {
    /// The width of the Mamba-2 `x` (and `z`) of a layer.
    pub fn mamba_inner(&self) -> usize {
        self.mamba_heads * self.mamba_head_dim
    }
    /// The rows of a Mamba-2 layer's input projection: `z`, `x`, `B`, `C`, `dt`.
    pub fn mamba_in_rows(&self) -> usize {
        2 * self.mamba_inner() + 2 * self.n_groups * self.ssm_state + self.mamba_heads
    }
    /// The channels of a Mamba-2 layer's convolution: `x`, `B`, `C`.
    pub fn mamba_conv_channels(&self) -> usize {
        self.mamba_inner() + 2 * self.n_groups * self.ssm_state
    }
    fn validate(&self) -> Result<()> {
        let bad = |what: &'static str| Err(EngineError::InvalidConfig(what));
        if self.pattern.is_empty() || !self.pattern.chars().all(|c| "M*E".contains(c)) {
            return bad("the pattern of blocks has the letters M, * and E only");
        }
        if self.hidden == 0 || self.vocab == 0 {
            return bad("the hidden size and the vocabulary are not empty");
        }
        if self.n_groups == 0 || !self.mamba_heads.is_multiple_of(self.n_groups) {
            return bad("the Mamba-2 heads split evenly among the groups");
        }
        if self.kv_heads == 0 || !self.attention_heads.is_multiple_of(self.kv_heads) {
            return bad("the attention heads split evenly among the key/value heads");
        }
        if self.top_k == 0 || self.top_k > self.experts {
            return bad("the experts a token uses are at least one and at most the experts");
        }
        Ok(())
    }
}

/// One expert (or the shared expert) as the checkpoint holds it: `up` is `width` rows of `hidden` (the `up_proj` weight), `down` is `hidden` rows of `width` (the `down_proj` weight).
#[derive(Clone)]
pub struct ExpertWeights {
    pub up: Vec<u16>,
    pub down: Vec<u16>,
}

/// A Mamba-2 layer as the checkpoint holds it. `in_proj` is `mamba_in_rows` rows of `hidden` in the order `z`, `x`, `B`, `C`, `dt`; `conv_w` is `mamba_conv_channels` rows of `conv_kernel` taps
/// (`conv1d.weight` without its middle axis); `out_proj` is `hidden` rows of `mamba_inner`.
#[derive(Clone)]
pub struct MambaWeights {
    pub norm: Vec<f32>,
    pub in_proj: Vec<u16>,
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    pub d: Vec<f32>,
    pub gated_norm: Vec<f32>,
    pub out_proj: Vec<u16>,
}

/// An attention layer: `wq` is `heads * head_dim` rows of `hidden`, `wk` and `wv` `kv_heads * head_dim` rows, `wo` is `hidden` rows of `heads * head_dim`.
#[derive(Clone)]
pub struct AttentionWeights {
    pub norm: Vec<f32>,
    pub wq: Vec<u16>,
    pub wk: Vec<u16>,
    pub wv: Vec<u16>,
    pub wo: Vec<u16>,
}

/// A mixture-of-experts layer: the router's `experts` rows of `hidden` (float32) and its per-expert bias for the choice, the experts and the shared expert.
#[derive(Clone)]
pub struct MoeWeights {
    pub norm: Vec<f32>,
    pub router: Vec<f32>,
    pub router_bias: Vec<f32>,
    pub experts: Vec<ExpertWeights>,
    pub shared: ExpertWeights,
}

#[derive(Clone)]
pub enum LayerWeights {
    Mamba(MambaWeights),
    Attention(AttentionWeights),
    Moe(MoeWeights),
}

/// The multi-token-prediction layer of Nemotron 3.5 Lightning (`mtp.layers.0` and `mtp.layers.1` of the checkpoint; vLLM's `nemotron_h_mtp.py` is its definition): the draft of the token AFTER the next one, from the next token and the
/// final hidden state of the position before it. `eh_proj` is `hidden` rows of `2 * hidden` (the input is the normed embedding of the next token, then the normed hidden state); then an attention block and a mixture-of-experts
/// block, each `h = h + mixer(rms_norm(h))` as the trunk's, a final norm, and the trunk's own output head.
#[derive(Clone)]
pub struct MtpWeights {
    pub eh_proj: Vec<u16>,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub attention: AttentionWeights,
    pub moe: MoeWeights,
    pub final_norm: Vec<f32>,
}

/// All the weights of the model: the embedding table (`vocab` rows of `hidden`), the layers, the final norm and the output head (`vocab` rows of `hidden`).
#[derive(Clone)]
pub struct NemotronWeights {
    pub embed: Vec<u16>,
    pub layers: Vec<LayerWeights>,
    pub norm_f: Vec<f32>,
    pub head: Vec<u16>,
}

/// What a forward pass saw, for the tests that compare it with the model's own code: the stream after the embeddings and after every block (`rows * hidden` values each), after the final norm, and the experts each MoE layer chose
/// (`(layer, rows * top_k indices)`, in the order of the router's choice).
#[derive(Default, Clone, Debug)]
pub struct Trace {
    pub embeddings: Vec<f32>,
    pub blocks: Vec<Vec<f32>>,
    pub routes: Vec<(usize, Vec<u32>)>,
    pub final_norm: Vec<f32>,
}

/// A projection matrix of a layer: BF16 words, or the engine's integer matrix (`intmat`) once the model went to the integer stack.
#[derive(Clone)]
pub(crate) enum Matrix {
    Words(Arc<[u16]>),
    Int(Arc<IntMatrix>),
}
impl Matrix {
    /// The `n` rows of this matrix against one row `x` of `cols` values.
    pub(crate) fn project_row(
        &self,
        cols: usize,
        n: usize,
        x: &[f32],
        threads: usize,
    ) -> Result<Vec<f32>> {
        match self {
            Matrix::Words(w) => Ok(project_words(w, cols, n, x, 1, threads)),
            Matrix::Int(m) => {
                let inputs = Arc::new(vec![IntInput::of(x)?]);
                m.project_pooled(IntKernel::best(), &inputs, threads)
            }
        }
    }
    /// The `n` rows of this matrix against `rows` rows `x` of `cols` values: `rows * n` values, row after row (the integer matrix rounds each input row to 8 bits once).
    pub(crate) fn project_rows(
        &self,
        cols: usize,
        n: usize,
        x: &[f32],
        rows: usize,
        threads: usize,
    ) -> Result<Vec<f32>> {
        match self {
            Matrix::Words(w) => Ok(project_words(w, cols, n, x, rows, threads)),
            Matrix::Int(m) => {
                let inputs = Arc::new(
                    (0..rows)
                        .map(|r| IntInput::of(&x[r * cols..(r + 1) * cols]))
                        .collect::<Result<Vec<_>>>()?,
                );
                m.project_pooled(IntKernel::best(), &inputs, threads)
            }
        }
    }
    /// The matrix as shared words with the words of a row (of a block of 8 rows when integer) and the number of rows (blocks): what the read-ahead of the next layer's weights needs.
    pub(crate) fn read_geometry(&self, cols: usize, n: usize) -> (Arc<[u16]>, usize, usize) {
        match self {
            Matrix::Words(w) => (w.clone(), cols, n),
            Matrix::Int(m) => (m.words(), m.block_words(), m.blocks()),
        }
    }
    pub(crate) fn convert_to_int(&mut self, rows: usize, cols: usize, bits: u8) -> Result<()> {
        if let Matrix::Words(w) = self {
            *self = Matrix::Int(Arc::new(IntMatrix::from_words_bits(rows, cols, bits, w)?));
        }
        Ok(())
    }

    /// An integer matrix of 6-bit codes keeps them packed too (`IntMatrix::pack`): 1 if it now does, else 0.
    pub(crate) fn pack_int(&mut self) -> usize {
        match self {
            Matrix::Int(m) if m.bits() == 6 => usize::from(Arc::make_mut(m).pack()),
            _ => 0,
        }
    }
}

enum Layer {
    Mamba {
        /// One share a group of heads: the model's gated norm is over a group.
        shares: Vec<Mamba2Shard>,
    },
    Attention {
        norm: Vec<f32>,
        wq: Matrix,
        wk: Matrix,
        wv: Matrix,
        wo: Matrix,
        /// The keys and the values of every position so far, `kv_heads * head_dim` values each.
        keys: Vec<f32>,
        values: Vec<f32>,
    },
    Moe {
        norm: Vec<f32>,
        router: Vec<f32>,
        router_bias: Vec<f32>,
        experts: Vec<Relu2Expert>,
        shared: Relu2Expert,
    },
}

/// The draft layer as the model holds it, with its own attention cache (the keys and values of the rows it has run).
struct Mtp {
    eh_proj: Matrix,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_norm: Vec<f32>,
    wq: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    keys: Vec<f32>,
    values: Vec<f32>,
    moe_norm: Vec<f32>,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    experts: Vec<Relu2Expert>,
    shared: Relu2Expert,
    final_norm: Vec<f32>,
}

pub struct NemotronModel {
    cfg: NemotronConfig,
    mtp: Option<Mtp>,
    embed: Vec<u16>,
    layers: Vec<Layer>,
    norm_f: Vec<f32>,
    head: Vec<u16>,
    positions: usize,
    /// The threads the projections and the experts use (the same bits at any number).
    threads: usize,
    /// The parts of the model that went to the integer stack (`with_integer_stack`).
    int: IntParts,
    /// `parallel[l]`: layer `l + 1` reads the stream layer `l` read, not the one layer `l` wrote, and the stream after the pair is the stream plus both layers' outputs (PERF-231, an APPROXIMATION of the model: the two
    /// layers need no exchange between them on a ring). Empty: the model as it is.
    parallel: Vec<bool>,
}

/// One layer of the model on `stream` (`rows` rows): the layer's output is added to the stream. The loop of `run` calls it for every layer, and twice on the same input for a parallel pair (`set_parallel_pairs`).
fn step_layer(
    cfg: &NemotronConfig,
    threads: usize,
    rows: usize,
    index: usize,
    layer: &mut Layer,
    stream: &mut [f32],
    trace: Option<&mut Trace>,
) -> Result<()> {
    let h = cfg.hidden;
    match layer {
        Layer::Mamba { shares } => {
            // every share reads the same stream; the layer's output is the sum of the shares' outputs
            let (mut part, mut total) = (vec![0_f32; rows * h], vec![0_f32; rows * h]);
            for share in shares.iter_mut() {
                share.step(&stream[..], rows, threads, &mut part)?;
                for (t, p) in total.iter_mut().zip(&part) {
                    *t += p;
                }
            }
            for (s, t) in stream.iter_mut().zip(&total) {
                *s += t;
            }
        }
        Layer::Attention {
            norm,
            wq,
            wk,
            wv,
            wo,
            keys,
            values,
        } => attention(cfg, norm, [wq, wk, wv, wo], keys, values, stream, threads)?,
        Layer::Moe {
            norm,
            router,
            router_bias,
            experts,
            shared,
        } => {
            let chosen = moe(
                cfg,
                norm,
                router,
                router_bias,
                experts,
                shared,
                stream,
                threads,
            )?;
            if let Some(t) = trace {
                t.routes.push((index, chosen));
            }
        }
    }
    Ok(())
}

/// `n` BF16 rows of `cols` weights against `rows` input rows through the engine's kernel, which reads `cols` in blocks of 32 (a width that is not a multiple of 32 would lose its tail): those widths (the attention's
/// output projection of a node holding one 16-wide head of a tiny model) take a plain loop.
pub(crate) fn project_words(
    w: &Arc<[u16]>,
    cols: usize,
    n: usize,
    x: &[f32],
    rows: usize,
    threads: usize,
) -> Vec<f32> {
    if cols.is_multiple_of(32) {
        return project_pooled(w, cols, n, x, rows, threads);
    }
    let mut out = vec![0_f32; rows * n];
    for r in 0..rows {
        for j in 0..n {
            let mut sum = 0_f32;
            for c in 0..cols {
                sum += widen(w[j * cols + c]) * x[r * cols + c];
            }
            out[r * n + j] = sum;
        }
    }
    out
}

pub(crate) fn widen(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

pub(crate) fn rms_norm(row: &[f32], weight: &[f32], out: &mut [f32]) {
    let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    let scale = 1. / (mean + NORM_EPS).sqrt();
    for j in 0..row.len() {
        out[j] = weight[j] * (row[j] * scale);
    }
}

pub(crate) fn check_len(expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(EngineError::DimensionMismatch { expected, actual })
    }
}

/// The sizes of a Mamba-2 layer's weights are those of the configuration.
pub(crate) fn check_mamba(cfg: &NemotronConfig, w: &MambaWeights) -> Result<()> {
    let (h, k) = (cfg.hidden, cfg.conv_kernel);
    let (inner, ch) = (cfg.mamba_inner(), cfg.mamba_conv_channels());
    check_len(h, w.norm.len())?;
    check_len(cfg.mamba_in_rows() * h, w.in_proj.len())?;
    check_len(ch * k, w.conv_w.len())?;
    check_len(ch, w.conv_b.len())?;
    check_len(cfg.mamba_heads, w.dt_bias.len())?;
    check_len(cfg.mamba_heads, w.a_log.len())?;
    check_len(cfg.mamba_heads, w.d.len())?;
    check_len(inner, w.gated_norm.len())?;
    check_len(h * inner, w.out_proj.len())?;
    Ok(())
}

/// The weights of the share that is GROUP `gi` of a Mamba-2 layer's heads (`mamba_heads / n_groups` heads, its `B` and `C`): the rows of the input projection and the channels of the convolution of the group's heads, its
/// `B` and `C`, and the columns of the output projection of its heads. The gated norm over the share's own values is the model's, as the share is the whole group.
pub(crate) fn mamba_group_weights(
    cfg: &NemotronConfig,
    w: &MambaWeights,
    gi: usize,
) -> Result<(Mamba2ShardConfig, Mamba2ShardWeights)> {
    check_mamba(cfg, w)?;
    let (h, hd, st, g, k) = (
        cfg.hidden,
        cfg.mamba_head_dim,
        cfg.ssm_state,
        cfg.n_groups,
        cfg.conv_kernel,
    );
    let inner = cfg.mamba_inner();
    let per = cfg.mamba_heads / g;
    let share_cfg = Mamba2ShardConfig {
        hidden: h,
        heads: per,
        head_dim: hd,
        state: st,
        kernel: k,
    };
    let (h0, share_inner) = (gi * per, per * hd);
    let rows = |start: usize, count: usize| &w.in_proj[start * h..(start + count) * h];
    let mut in_proj = Vec::with_capacity(share_cfg.in_rows() * h);
    in_proj.extend_from_slice(rows(h0 * hd, share_inner)); // z
    in_proj.extend_from_slice(rows(inner + h0 * hd, share_inner)); // x
    in_proj.extend_from_slice(rows(2 * inner + gi * st, st)); // B
    in_proj.extend_from_slice(rows(2 * inner + g * st + gi * st, st)); // C
    in_proj.extend_from_slice(rows(2 * inner + 2 * g * st + h0, per)); // dt
    // the convolution's channels are x (all heads), then B (all groups), then C
    let channels = [
        (h0 * hd, share_inner),
        (inner + gi * st, st),
        (inner + g * st + gi * st, st),
    ];
    let (mut conv_w, mut conv_b) = (Vec::new(), Vec::new());
    for (start, count) in channels {
        conv_w.extend_from_slice(&w.conv_w[start * k..(start + count) * k]);
        conv_b.extend_from_slice(&w.conv_b[start..start + count]);
    }
    let mut out_proj = Vec::with_capacity(h * share_inner);
    for r in 0..h {
        out_proj.extend_from_slice(&w.out_proj[r * inner + h0 * hd..r * inner + (h0 + per) * hd]);
    }
    Ok((
        share_cfg,
        Mamba2ShardWeights {
            in_proj: in_proj.into(),
            out_proj: out_proj.into(),
            conv_w,
            conv_b,
            dt_bias: w.dt_bias[h0..h0 + per].to_vec(),
            a_log: w.a_log[h0..h0 + per].to_vec(),
            d: w.d[h0..h0 + per].to_vec(),
            norm: w.gated_norm[h0 * hd..(h0 + per) * hd].to_vec(),
            pre_norm: w.norm.clone(),
        },
    ))
}

/// The shares of a Mamba-2 layer, one a group of heads: the model's gated RMS norm is over a group, so a share that is a whole group computes it exactly.
fn mamba_shares(cfg: &NemotronConfig, w: &MambaWeights) -> Result<Vec<Mamba2Shard>> {
    check_mamba(cfg, w)?;
    (0..cfg.n_groups)
        .map(|gi| {
            let (share_cfg, weights) = mamba_group_weights(cfg, w, gi)?;
            Mamba2Shard::new(share_cfg, weights)
        })
        .collect()
}

/// An expert of the engine from the checkpoint's matrices, taken by value (the up matrix is moved, not copied): the engine keeps the down projection neuron-major (`width` rows of `hidden`), the checkpoint `hidden` rows of `width`.
pub(crate) fn expert(hidden: usize, width: usize, w: ExpertWeights) -> Result<Relu2Expert> {
    check_len(width * hidden, w.up.len())?;
    check_len(hidden * width, w.down.len())?;
    let mut down = vec![0_u16; width * hidden];
    for r in 0..hidden {
        for n in 0..width {
            down[n * hidden + r] = w.down[r * width + n];
        }
    }
    Relu2Expert::new(hidden, width, w.up, down)
}

/// One layer of the engine from the weights of one layer of the checkpoint (taken by value).
fn build_layer(cfg: &NemotronConfig, letter: char, layer: LayerWeights) -> Result<Layer> {
    let h = cfg.hidden;
    Ok(match (letter, layer) {
        ('M', LayerWeights::Mamba(w)) => Layer::Mamba {
            shares: mamba_shares(cfg, &w)?,
        },
        ('*', LayerWeights::Attention(w)) => {
            let (q, kv) = (
                cfg.attention_heads * cfg.attention_head_dim,
                cfg.kv_heads * cfg.attention_head_dim,
            );
            check_len(h, w.norm.len())?;
            check_len(q * h, w.wq.len())?;
            check_len(kv * h, w.wk.len())?;
            check_len(kv * h, w.wv.len())?;
            check_len(h * q, w.wo.len())?;
            Layer::Attention {
                norm: w.norm,
                wq: Matrix::Words(w.wq.into()),
                wk: Matrix::Words(w.wk.into()),
                wv: Matrix::Words(w.wv.into()),
                wo: Matrix::Words(w.wo.into()),
                keys: Vec::new(),
                values: Vec::new(),
            }
        }
        ('E', LayerWeights::Moe(w)) => {
            check_len(h, w.norm.len())?;
            check_len(cfg.experts * h, w.router.len())?;
            check_len(cfg.experts, w.router_bias.len())?;
            check_len(cfg.experts, w.experts.len())?;
            Layer::Moe {
                norm: w.norm,
                router: w.router,
                router_bias: w.router_bias,
                experts: w
                    .experts
                    .into_iter()
                    .map(|e| expert(h, cfg.moe_width, e))
                    .collect::<Result<_>>()?,
                shared: expert(h, cfg.shared_width, w.shared)?,
            }
        }
        _ => {
            return Err(EngineError::InvalidConfig(
                "a layer's weights are not those of its letter in the pattern",
            ));
        }
    })
}

/// The model built layer by layer: the layers of a checkpoint are pushed one at a time as they are read, each taken by value and converted at once, so that the raw weights of more than one layer are never held beside
/// the model (the real model's 63 GB would not fit twice in a node's memory).
pub struct NemotronBuilder {
    cfg: NemotronConfig,
    embed: Vec<u16>,
    norm_f: Vec<f32>,
    head: Vec<u16>,
    layers: Vec<Layer>,
}
impl NemotronBuilder {
    pub fn new(
        cfg: NemotronConfig,
        embed: Vec<u16>,
        norm_f: Vec<f32>,
        head: Vec<u16>,
    ) -> Result<Self> {
        cfg.validate()?;
        check_len(cfg.vocab * cfg.hidden, embed.len())?;
        check_len(cfg.vocab * cfg.hidden, head.len())?;
        check_len(cfg.hidden, norm_f.len())?;
        Ok(Self {
            cfg,
            embed,
            norm_f,
            head,
            layers: Vec::new(),
        })
    }
    /// The next layer of the pattern.
    pub fn push_layer(&mut self, weights: LayerWeights) -> Result<()> {
        let letter =
            self.cfg
                .pattern
                .chars()
                .nth(self.layers.len())
                .ok_or(EngineError::InvalidConfig(
                    "more layers than the pattern has",
                ))?;
        let layer = build_layer(&self.cfg, letter, weights)?;
        self.layers.push(layer);
        Ok(())
    }
    /// The layers pushed so far.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }
    pub fn finish(self) -> Result<NemotronModel> {
        check_len(self.cfg.pattern.len(), self.layers.len())?;
        Ok(NemotronModel {
            cfg: self.cfg,
            mtp: None,
            embed: self.embed,
            layers: self.layers,
            norm_f: self.norm_f,
            head: self.head,
            positions: 0,
            threads: 1,
            int: IntParts::default(),
            parallel: Vec::new(),
        })
    }
}

impl NemotronModel {
    /// Runs the layers `l` and `l + 1` of every `l` in `pairs` on the SAME input (PERF-231): layer `l + 1` reads the stream layer `l` read, and the stream after the pair is that stream plus both layers' outputs. An
    /// APPROXIMATION of the model, for measuring what merging the exchanges of two layers would cost in quality (on a ring the two layers then share one exchange). Errors when a pair is outside the model or two pairs
    /// overlap; an empty list is the model as it is.
    pub fn set_parallel_pairs(&mut self, pairs: &[usize]) -> Result<()> {
        let mut parallel = vec![false; self.layers.len()];
        for &l in pairs {
            if l + 1 >= self.layers.len()
                || parallel[l]
                || (l > 0 && parallel[l - 1])
                || parallel.get(l + 1).copied().unwrap_or(false)
            {
                return Err(EngineError::InvalidConfig(
                    "a parallel pair is outside the model or overlaps another",
                ));
            }
            parallel[l] = true;
        }
        self.parallel = if pairs.is_empty() {
            Vec::new()
        } else {
            parallel
        };
        Ok(())
    }

    /// The model of `weights`, at the start of a sequence.
    pub fn new(cfg: NemotronConfig, weights: NemotronWeights) -> Result<Self> {
        let mut builder = NemotronBuilder::new(cfg, weights.embed, weights.norm_f, weights.head)?;
        for layer in weights.layers {
            builder.push_layer(layer)?;
        }
        builder.finish()
    }

    /// The threads the projections and the experts use (at least one); the bits of a run do not depend on it.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// The parts that went to the integer stack so far.
    pub fn integer_parts(&self) -> IntParts {
        self.int
    }

    /// The model with the parts `parts` says on the engine's INTEGER kernel (`intmat`, the base of the sliced ring, ADR 0101 decision 5): the routed experts' and the shared expert's up projection and the attention's four projections
    /// at 4 bits (the attention at `parts.attention_bits`), the Mamba-2 projections at `parts.mamba_bits` (4 to 7, 0 stands for 4), the inputs rounded to 8 bits; the router, the norms and the output head stay as they are. An approximation of the model; the parts already
    /// converted stay as they are, so a model can be taken to the stack one part at a time (the BF16 matrices of a converted part are dropped).
    pub fn with_integer_stack(mut self, parts: IntParts) -> Result<Self> {
        let bits = if parts.mamba_bits == 0 {
            4
        } else {
            parts.mamba_bits
        };
        let attention_bits = if parts.attention_bits == 0 {
            4
        } else {
            parts.attention_bits
        };
        let (h, hd) = (self.cfg.hidden, self.cfg.attention_head_dim);
        let (q, kv) = (self.cfg.attention_heads * hd, self.cfg.kv_heads * hd);
        let done = self.int;
        for layer in &mut self.layers {
            match layer {
                Layer::Mamba { shares } if parts.mamba && !done.mamba => {
                    *shares = std::mem::take(shares)
                        .into_iter()
                        .map(|share| share.with_int_projections_bits(bits))
                        .collect::<Result<_>>()?;
                }
                Layer::Attention { wq, wk, wv, wo, .. } if parts.attention && !done.attention => {
                    for (m, rows, cols) in [(wq, q, h), (wk, kv, h), (wv, kv, h), (wo, h, q)] {
                        m.convert_to_int(rows, cols, attention_bits)?;
                    }
                }
                Layer::Moe {
                    experts, shared, ..
                } => {
                    if parts.routed && !done.routed {
                        for e in experts.iter_mut() {
                            *e = e.with_int_up()?;
                        }
                    }
                    if parts.shared && !done.shared {
                        *shared = shared.with_int_up()?;
                    }
                }
                _ => {}
            }
        }
        self.int = IntParts {
            routed: done.routed || parts.routed,
            shared: done.shared || parts.shared,
            mamba: done.mamba || parts.mamba,
            attention: done.attention || parts.attention,
            mamba_bits: if parts.mamba && !done.mamba {
                bits
            } else {
                done.mamba_bits
            },
            attention_bits: if parts.attention && !done.attention {
                attention_bits
            } else {
                done.attention_bits
            },
        };
        Ok(self)
    }

    pub fn config(&self) -> &NemotronConfig {
        &self.cfg
    }

    /// The tokens the sequence holds so far.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Back to the start of a sequence: the recurrences and the caches are emptied.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                Layer::Mamba { shares } => shares.iter_mut().for_each(Mamba2Shard::reset),
                Layer::Attention { keys, values, .. } => {
                    keys.clear();
                    values.clear();
                }
                Layer::Moe { .. } => {}
            }
        }
        self.positions = 0;
        self.mtp_truncate(0);
    }

    /// Gives the model its draft layer (Lightning's MTP): the weights are checked against the configuration and converted at once. The layer starts with an empty cache.
    pub fn set_mtp(&mut self, w: MtpWeights) -> Result<()> {
        let (h, cfg) = (self.cfg.hidden, &self.cfg);
        let (q, kv) = (
            cfg.attention_heads * cfg.attention_head_dim,
            cfg.kv_heads * cfg.attention_head_dim,
        );
        check_len(h * 2 * h, w.eh_proj.len())?;
        check_len(h, w.enorm.len())?;
        check_len(h, w.hnorm.len())?;
        check_len(h, w.final_norm.len())?;
        check_len(h, w.attention.norm.len())?;
        check_len(q * h, w.attention.wq.len())?;
        check_len(kv * h, w.attention.wk.len())?;
        check_len(kv * h, w.attention.wv.len())?;
        check_len(h * q, w.attention.wo.len())?;
        check_len(h, w.moe.norm.len())?;
        check_len(cfg.experts * h, w.moe.router.len())?;
        check_len(cfg.experts, w.moe.router_bias.len())?;
        check_len(cfg.experts, w.moe.experts.len())?;
        let (moe_width, shared_width) = (cfg.moe_width, cfg.shared_width);
        self.mtp = Some(Mtp {
            eh_proj: Matrix::Words(w.eh_proj.into()),
            enorm: w.enorm,
            hnorm: w.hnorm,
            attn_norm: w.attention.norm,
            wq: Matrix::Words(w.attention.wq.into()),
            wk: Matrix::Words(w.attention.wk.into()),
            wv: Matrix::Words(w.attention.wv.into()),
            wo: Matrix::Words(w.attention.wo.into()),
            keys: Vec::new(),
            values: Vec::new(),
            moe_norm: w.moe.norm,
            router: w.moe.router,
            router_bias: w.moe.router_bias,
            experts: w
                .moe
                .experts
                .into_iter()
                .map(|e| expert(h, moe_width, e))
                .collect::<Result<_>>()?,
            shared: expert(h, shared_width, w.moe.shared)?,
            final_norm: w.final_norm,
        });
        Ok(())
    }

    /// Whether the model has a draft layer.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The positions the draft layer's cache holds.
    pub fn mtp_positions(&self) -> usize {
        let kv = self.cfg.kv_heads * self.cfg.attention_head_dim;
        self.mtp.as_ref().map_or(0, |m| m.keys.len() / kv)
    }

    /// Cuts the draft layer's cache back to `positions` positions (0: empty).
    pub fn mtp_truncate(&mut self, positions: usize) {
        let kv = self.cfg.kv_heads * self.cfg.attention_head_dim;
        if let Some(m) = self.mtp.as_mut() {
            m.keys.truncate(positions * kv);
            m.values.truncate(positions * kv);
        }
    }

    /// The draft layer on `tokens.len()` rows: row `r` is the NEXT token of position `p` (`tokens[r]`) and the final hidden state of the trunk at `p` (`hidden`, `rows * hidden` values, after the trunk's final norm). Returns the
    /// logits of the draft of the token after `tokens[r]` (`rows * vocab`) and the layer's output rows (`rows * hidden`, what the next draft of a chain takes as its hidden state). The rows go into the layer's cache, which is
    /// what a sequence of verified positions does; `keep` false cuts them out again afterwards (the rows of a chain of drafts that is not verified).
    pub fn mtp_rows(
        &mut self,
        tokens: &[u32],
        hidden: &[f32],
        keep: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (h, rows) = (self.cfg.hidden, tokens.len());
        if rows == 0 || hidden.len() != rows * h {
            return Err(EngineError::InvalidConfig(
                "the draft layer's rows have the wrong shape",
            ));
        }
        let cfg = self.cfg.clone();
        let threads = self.threads;
        let before = self.mtp_positions();
        let m = self
            .mtp
            .as_mut()
            .ok_or(EngineError::InvalidConfig("the model has no draft layer"))?;
        // the normed embedding of the next token, then the normed hidden state, fused by `eh_proj`
        let mut fused = vec![0_f32; rows * 2 * h];
        let mut e = vec![0_f32; h];
        for (r, &id) in tokens.iter().enumerate() {
            let id = id as usize;
            if id >= cfg.vocab {
                return Err(EngineError::InvalidConfig(
                    "a token is outside the vocabulary",
                ));
            }
            for j in 0..h {
                e[j] = widen(self.embed[id * h + j]);
            }
            rms_norm(&e, &m.enorm, &mut fused[r * 2 * h..r * 2 * h + h]);
            rms_norm(
                &hidden[r * h..(r + 1) * h],
                &m.hnorm,
                &mut fused[r * 2 * h + h..(r + 1) * 2 * h],
            );
        }
        let mut stream = m.eh_proj.project_rows(2 * h, h, &fused, rows, threads)?;
        attention(
            &cfg,
            &m.attn_norm,
            [&m.wq, &m.wk, &m.wv, &m.wo],
            &mut m.keys,
            &mut m.values,
            &mut stream,
            threads,
        )?;
        moe(
            &cfg,
            &m.moe_norm,
            &m.router,
            &m.router_bias,
            &m.experts,
            &m.shared,
            &mut stream,
            threads,
        )?;
        let mut out = vec![0_f32; rows * h];
        for r in 0..rows {
            rms_norm(
                &stream[r * h..(r + 1) * h],
                &m.final_norm,
                &mut out[r * h..(r + 1) * h],
            );
        }
        let logits = project(&self.head, h, cfg.vocab, &out, rows, threads);
        if !keep {
            self.mtp_truncate(before);
        }
        Ok((logits, out))
    }

    /// `forward` that also gives the trunk's final hidden state (after the final norm) of every row, `rows * hidden` values: what the draft layer takes. Returns (logits, hidden).
    pub fn forward_with_hidden(&mut self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = self.run(ids, None)?;
        let logits = project(
            &self.head,
            self.cfg.hidden,
            self.cfg.vocab,
            &out,
            ids.len(),
            self.threads,
        );
        Ok((logits, out))
    }

    /// The stream after the final norm for the rows of `ids` (the next tokens of the sequence), `rows * hidden` values; the state of the sequence moves on by `ids.len()` positions.
    fn run(&mut self, ids: &[u32], mut trace: Option<&mut Trace>) -> Result<Vec<f32>> {
        let (h, rows) = (self.cfg.hidden, ids.len());
        if rows == 0 {
            return Err(EngineError::InvalidConfig(
                "a forward pass needs at least one token",
            ));
        }
        let mut stream = vec![0_f32; rows * h];
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= self.cfg.vocab {
                return Err(EngineError::InvalidConfig(
                    "a token is outside the vocabulary",
                ));
            }
            for j in 0..h {
                stream[r * h + j] = widen(self.embed[id * h + j]);
            }
        }
        if let Some(t) = trace.as_deref_mut() {
            *t = Trace {
                embeddings: stream.clone(),
                ..Trace::default()
            };
        }
        let cfg = self.cfg.clone();
        let threads = self.threads;
        let count = self.layers.len();
        let mut index = 0;
        while index < count {
            let paired = index + 1 < count && self.parallel.get(index).copied().unwrap_or(false);
            if paired {
                // two layers on the same input: the second reads the stream the first read, and the stream after the pair is the stream plus both outputs
                let before = stream.clone();
                step_layer(
                    &cfg,
                    threads,
                    rows,
                    index,
                    &mut self.layers[index],
                    &mut stream,
                    trace.as_deref_mut(),
                )?;
                if let Some(t) = trace.as_deref_mut() {
                    t.blocks.push(stream.clone());
                }
                let mut second = before.clone();
                step_layer(
                    &cfg,
                    threads,
                    rows,
                    index + 1,
                    &mut self.layers[index + 1],
                    &mut second,
                    trace.as_deref_mut(),
                )?;
                for ((s, b), x) in stream.iter_mut().zip(&before).zip(&second) {
                    *s += x - b;
                }
                if let Some(t) = trace.as_deref_mut() {
                    t.blocks.push(stream.clone());
                }
                index += 2;
            } else {
                step_layer(
                    &cfg,
                    threads,
                    rows,
                    index,
                    &mut self.layers[index],
                    &mut stream,
                    trace.as_deref_mut(),
                )?;
                if let Some(t) = trace.as_deref_mut() {
                    t.blocks.push(stream.clone());
                }
                index += 1;
            }
        }
        let mut out = vec![0_f32; rows * h];
        for r in 0..rows {
            rms_norm(
                &stream[r * h..(r + 1) * h],
                &self.norm_f,
                &mut out[r * h..(r + 1) * h],
            );
        }
        if let Some(t) = trace {
            t.final_norm = out.clone();
        }
        self.positions += rows;
        Ok(out)
    }

    /// The logits of every row of `ids` (`ids.len() * vocab` values): row `r` is what the model says follows the sequence up to and including `ids[r]`. The state of the sequence moves on by `ids.len()` positions;
    /// calling this on the next tokens gives the logits of the whole sequence however it is cut.
    pub fn forward(&mut self, ids: &[u32], trace: Option<&mut Trace>) -> Result<Vec<f32>> {
        let out = self.run(ids, trace)?;
        Ok(project(
            &self.head,
            self.cfg.hidden,
            self.cfg.vocab,
            &out,
            ids.len(),
            self.threads,
        ))
    }

    /// The logits of the last row of `ids` only (`vocab` values), for a prompt: the output head is read once instead of once a row.
    pub fn next_token_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let out = self.run(ids, None)?;
        let h = self.cfg.hidden;
        Ok(project(
            &self.head,
            h,
            self.cfg.vocab,
            &out[(ids.len() - 1) * h..],
            1,
            self.threads,
        ))
    }

    /// The greedy continuation of `prompt` by `tokens` tokens (the sequence starts over from the prompt). The token with the largest logit wins; the first of equal ones.
    pub fn generate_greedy(&mut self, prompt: &[u32], tokens: usize) -> Result<Vec<u32>> {
        self.reset();
        let mut out = Vec::with_capacity(tokens);
        if tokens == 0 {
            return Ok(out);
        }
        let mut logits = self.next_token_logits(prompt)?;
        loop {
            let next = argmax(&logits) as u32;
            out.push(next);
            if out.len() == tokens {
                return Ok(out);
            }
            logits = self.next_token_logits(&[next])?;
        }
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// A grouped-query causal attention layer over the rows of `stream` (the next positions of the sequence): `h = h + o_proj(attend(q, k, v))`, no position encoding.
#[allow(clippy::too_many_arguments)]
fn attention(
    cfg: &NemotronConfig,
    norm: &[f32],
    w: [&Matrix; 4],
    keys: &mut Vec<f32>,
    values: &mut Vec<f32>,
    stream: &mut [f32],
    threads: usize,
) -> Result<()> {
    let (h, nh, nkv, hd) = (
        cfg.hidden,
        cfg.attention_heads,
        cfg.kv_heads,
        cfg.attention_head_dim,
    );
    let (q_width, kv_width) = (nh * hd, nkv * hd);
    let rows = stream.len() / h;
    let group = nh / nkv;
    let scale = 1. / (hd as f32).sqrt();
    let mut x = vec![0_f32; h];
    for r in 0..rows {
        rms_norm(&stream[r * h..(r + 1) * h], norm, &mut x);
        let q = w[0].project_row(h, q_width, &x, threads)?;
        keys.extend_from_slice(&w[1].project_row(h, kv_width, &x, threads)?);
        values.extend_from_slice(&w[2].project_row(h, kv_width, &x, threads)?);
        let positions = keys.len() / kv_width;
        let mut context = vec![0_f32; q_width];
        let mut scores = vec![0_f32; positions];
        for head in 0..nh {
            let kv = head / group;
            let qh = &q[head * hd..(head + 1) * hd];
            let mut top = f32::NEG_INFINITY;
            for t in 0..positions {
                let kt = &keys[t * kv_width + kv * hd..t * kv_width + (kv + 1) * hd];
                let mut dot = 0_f32;
                for j in 0..hd {
                    dot += qh[j] * kt[j];
                }
                scores[t] = dot * scale;
                top = top.max(scores[t]);
            }
            let mut sum = 0_f32;
            for s in scores.iter_mut() {
                *s = (*s - top).exp();
                sum += *s;
            }
            for t in 0..positions {
                let weight = scores[t] / sum;
                let vt = &values[t * kv_width + kv * hd..t * kv_width + (kv + 1) * hd];
                for j in 0..hd {
                    context[head * hd + j] += weight * vt[j];
                }
            }
        }
        let out = w[3].project_row(q_width, h, &context, threads)?;
        for j in 0..h {
            stream[r * h + j] += out[j];
        }
    }
    Ok(())
}

/// A mixture-of-experts layer over the rows of `stream`: the router scores the normed row with a sigmoid, the `top_k` experts with the largest score plus the expert's bias run, their outputs are weighed by their own scores
/// (normalised to sum to one, times the scale), and the shared expert's output is added. Returns the experts chosen for every row, in the order of the choice.
#[allow(clippy::too_many_arguments)]
fn moe(
    cfg: &NemotronConfig,
    norm: &[f32],
    router: &[f32],
    router_bias: &[f32],
    experts: &[Relu2Expert],
    shared: &Relu2Expert,
    stream: &mut [f32],
    threads: usize,
) -> Result<Vec<u32>> {
    let (h, e, k) = (cfg.hidden, cfg.experts, cfg.top_k);
    let rows = stream.len() / h;
    let mut chosen = Vec::with_capacity(rows * k);
    let (mut x, mut scores) = (vec![0_f32; h], vec![0_f32; e]);
    let mut out = vec![0_f32; h];
    for r in 0..rows {
        rms_norm(&stream[r * h..(r + 1) * h], norm, &mut x);
        for ex in 0..e {
            let mut logit = 0_f32;
            for j in 0..h {
                logit += x[j] * router[ex * h + j];
            }
            scores[ex] = 1. / (1. + (-logit).exp());
        }
        // the largest `scores + bias`, the lower index first among equal ones
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| {
            (scores[b] + router_bias[b])
                .total_cmp(&(scores[a] + router_bias[a]))
                .then(a.cmp(&b))
        });
        let picked = &order[..k];
        let mut weights: Vec<f32> = picked.iter().map(|&i| scores[i]).collect();
        if cfg.norm_topk_prob {
            let total = weights.iter().sum::<f32>() + 1e-20;
            weights.iter_mut().for_each(|w| *w /= total);
        }
        let mut acc = vec![0_f32; h];
        for (&i, w) in picked.iter().zip(&weights) {
            experts[i].forward(&x, 1, false, threads, &mut out)?;
            for j in 0..h {
                acc[j] += (w * cfg.routed_scale) * out[j];
            }
            chosen.push(i as u32);
        }
        shared.forward(&x, 1, false, threads, &mut out)?;
        for j in 0..h {
            stream[r * h + j] += acc[j] + out[j];
        }
    }
    Ok(chosen)
}
