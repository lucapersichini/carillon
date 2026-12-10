//! One node of a RING that runs the REAL Nemotron-H model (ADR 0102, phase 3): the node's share of every layer of the checkpoint's weights, the layer's partial output, and the pass of a token through the ring.
//!
//! `hybrid_owner` is the timing model of the ring (made-up weights, routes replayed, no router, no norms, no embeddings, no head); `nemotron` is the model in one process. This is the model of `nemotron` cut the way the ring cuts it,
//! so that the product's speed can be measured on the real model:
//!
//! - **Mamba-2** (`M`): a node holds `heads / nodes` heads. With up to `n_groups` nodes a node holds WHOLE groups (the model's gated norm is over a group of 512 values, so each share's own norm is the model's); with
//!   exactly `2 * n_groups` nodes (16 for the real model) two nodes share a group and put its norm right after the first butterfly step (`allreduce::butterfly_sum_wire_group_norm`, PERF-209).
//! - **Attention** (`*`): a node holds `heads / nodes` query heads, the key/value head(s) they read, and the matching columns of the output projection.
//! - **Mixture of experts** (`E`): a node holds ITS SLICE OF THE NEURONS of EVERY routed expert and of the shared expert (PERF-200); the router (a sigmoid over 128 f32 rows) and the norm are replicated, so every node
//!   chooses the same experts, and the layer's partial output is the node's slices' contribution.
//! - **Head** (`vocab / nodes` rows of the output head a node) and the embedding table (replicated): a pass ends with the node's slice of the logits, and `next_tokens` finds the greedy token of every row with a
//!   small butterfly of (value, index) pairs.
//!
//! The residual stream is the same on every node (the butterfly gives every node the same bits), a layer is `x = x + sum over nodes of the partials` computed from the normed `x`. The arithmetic is the model's (float32); the
//! order of its sums differs from the single-process model's (a sum over nodes of sums over neurons), so the logits agree to float32 rounding, not bit for bit. The integer stack (`with_integer_stack`) quantises the node's own
//! slices with the same groups of 32 as the model's integer stack (the slices start at multiples of 32 along the input axis), so the two approximate the same way.
// The loops index the arrays the way the model's definition does (a head, a group, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]
use crate::allreduce::{Exchange, Wire, butterfly_sum_wire, butterfly_sum_wire_group_norm};
use crate::attend_group::{
    ROWS_TOGETHER, Scratch, attend_group, attend_group_rows, piece, rows_pay,
};
use crate::choice::{MOST_TOP_K, RowChoice, draw_token, keep_best, merge_best};
use crate::hybrid_owner::IntParts;
use crate::intmat::IntInput;
use crate::mamba2::Mamba2Shard;
use crate::mamba2::{Mamba2ShardConfig, Mamba2ShardWeights};
use crate::nemotron::{
    AttentionWeights, ExpertWeights, LayerWeights, MambaWeights, Matrix, MoeWeights, MtpWeights,
    NemotronConfig, check_len, mamba_group_weights, rms_norm, widen,
};
use crate::read_ahead::{ReadAheadCursor, ReadAheadGate};
use crate::relu2::Relu2Expert;
use crate::rowkernels::{
    part_zero_range, prefetch_detached, prefetch_floats_detached, project_pooled,
};
use crate::{EngineError, Result};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

mod bundle;
pub use bundle::{BundleWriters, read_bundle};
mod conversation;
pub use conversation::{
    Command, Conversation, Reply, RingSequence, RingSnapshot, lookup_guess, share_command,
};

/// Which part of every layer a node holds, from the model's sizes and the ring's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    nodes: usize,
    me: usize,
    /// The groups of Mamba-2 heads a node holds whole (`first..first + count`), or, when `half`, half of group `first` (the lower half for an even node).
    group_first: usize,
    group_count: usize,
    half: bool,
    /// The query heads a node holds and the key/value heads they read.
    q_first: usize,
    q_count: usize,
    kv_first: usize,
    kv_count: usize,
    /// The neurons of every routed expert and of the shared expert a node holds.
    moe_first: usize,
    moe_len: usize,
    shared_first: usize,
    shared_len: usize,
    /// The rows of the output head a node holds.
    vocab_first: usize,
    vocab_len: usize,
}

fn shape(cfg: &NemotronConfig, nodes: usize, me: usize) -> Result<Shape> {
    let bad = |what: &'static str| Err(EngineError::InvalidConfig(what));
    if nodes == 0 || !nodes.is_power_of_two() || me >= nodes {
        return bad("a ring has a power-of-two number of nodes and a node is one of them");
    }
    let g = cfg.n_groups;
    let (group_first, group_count, half) = if nodes <= g {
        if !g.is_multiple_of(nodes) {
            return bad("the groups of Mamba-2 heads split evenly among the nodes");
        }
        (me * (g / nodes), g / nodes, false)
    } else if nodes == 2 * g {
        if !(cfg.mamba_heads / g).is_multiple_of(2) {
            return bad("a group of Mamba-2 heads split in two has an even number of heads");
        }
        (me / 2, 1, true)
    } else {
        return bad("a ring has at most two nodes a group of Mamba-2 heads");
    };
    if !cfg.attention_heads.is_multiple_of(nodes) {
        return bad("the attention heads split evenly among the nodes");
    }
    let q_count = cfg.attention_heads / nodes;
    let q_first = me * q_count;
    let group_size = cfg.attention_heads / cfg.kv_heads;
    let (kv_first, kv_last) = (q_first / group_size, (q_first + q_count - 1) / group_size);
    if !cfg.moe_width.is_multiple_of(nodes)
        || !cfg.shared_width.is_multiple_of(nodes)
        || !cfg.vocab.is_multiple_of(nodes)
    {
        return bad("the neurons of the experts and the vocabulary split evenly among the nodes");
    }
    let (moe_len, shared_len, vocab_len) = (
        cfg.moe_width / nodes,
        cfg.shared_width / nodes,
        cfg.vocab / nodes,
    );
    Ok(Shape {
        nodes,
        me,
        group_first,
        group_count,
        half,
        q_first,
        q_count,
        kv_first,
        kv_count: kv_last - kv_first + 1,
        moe_first: me * moe_len,
        moe_len,
        shared_first: me * shared_len,
        shared_len,
        vocab_first: me * vocab_len,
        vocab_len,
    })
}

enum NodeLayer {
    Mamba {
        shards: Vec<Mamba2Shard>,
    },
    Attention {
        norm: Vec<f32>,
        wq: Matrix,
        wk: Matrix,
        wv: Matrix,
        wo: Matrix,
        /// The keys and values of every position so far, `kv_count * head_dim` values each.
        keys: Vec<f32>,
        values: Vec<f32>,
    },
    Moe {
        norm: Vec<f32>,
        /// Shared (`Arc`) so that the next layer's read-ahead can read it on the pool's workers too (PERF-230).
        router: Arc<[f32]>,
        router_bias: Vec<f32>,
        /// This node's slice of every routed expert, in the order of the experts.
        slices: Vec<Relu2Expert>,
        shared: Relu2Expert,
    },
}

/// The neurons `first..first + len` of an expert of the checkpoint: `up` rows are contiguous, the checkpoint's down matrix is `hidden` rows of `width` and the engine's is neuron-major.
fn expert_slice(
    hidden: usize,
    width: usize,
    w: &ExpertWeights,
    first: usize,
    len: usize,
) -> Result<Relu2Expert> {
    check_len(width * hidden, w.up.len())?;
    check_len(hidden * width, w.down.len())?;
    let up = w.up[first * hidden..(first + len) * hidden].to_vec();
    let mut down = vec![0_u16; len * hidden];
    for r in 0..hidden {
        for j in 0..len {
            down[j * hidden + r] = w.down[r * width + first + j];
        }
    }
    Relu2Expert::new(hidden, len, up, down)
}

fn mamba_layer(cfg: &NemotronConfig, s: &Shape, w: &MambaWeights) -> Result<NodeLayer> {
    let mut shards = Vec::with_capacity(s.group_count);
    for gi in s.group_first..s.group_first + s.group_count {
        let (share_cfg, weights) = mamba_group_weights(cfg, w, gi)?;
        if s.half {
            let half = share_cfg.heads / 2;
            let (small, half_weights) = weights.heads(share_cfg, (s.me % 2) * half, half)?;
            shards.push(Mamba2Shard::new(small, half_weights)?);
        } else {
            shards.push(Mamba2Shard::new(share_cfg, weights)?);
        }
    }
    Ok(NodeLayer::Mamba { shards })
}

fn attention_layer(cfg: &NemotronConfig, s: &Shape, w: &AttentionWeights) -> Result<NodeLayer> {
    let (h, hd) = (cfg.hidden, cfg.attention_head_dim);
    let (q, kv) = (cfg.attention_heads * hd, cfg.kv_heads * hd);
    check_len(h, w.norm.len())?;
    check_len(q * h, w.wq.len())?;
    check_len(kv * h, w.wk.len())?;
    check_len(kv * h, w.wv.len())?;
    check_len(h * q, w.wo.len())?;
    let (qa, qb) = (s.q_first * hd, (s.q_first + s.q_count) * hd);
    let (ka, kb) = (s.kv_first * hd, (s.kv_first + s.kv_count) * hd);
    let mut wo = Vec::with_capacity(h * (qb - qa));
    for r in 0..h {
        wo.extend_from_slice(&w.wo[r * q + qa..r * q + qb]);
    }
    Ok(NodeLayer::Attention {
        norm: w.norm.clone(),
        wq: Matrix::Words(w.wq[qa * h..qb * h].to_vec().into()),
        wk: Matrix::Words(w.wk[ka * h..kb * h].to_vec().into()),
        wv: Matrix::Words(w.wv[ka * h..kb * h].to_vec().into()),
        wo: Matrix::Words(wo.into()),
        keys: Vec::new(),
        values: Vec::new(),
    })
}

fn moe_layer(cfg: &NemotronConfig, s: &Shape, w: &MoeWeights) -> Result<NodeLayer> {
    let h = cfg.hidden;
    check_len(h, w.norm.len())?;
    check_len(cfg.experts * h, w.router.len())?;
    check_len(cfg.experts, w.router_bias.len())?;
    check_len(cfg.experts, w.experts.len())?;
    Ok(NodeLayer::Moe {
        norm: w.norm.clone(),
        router: Arc::from(w.router.as_slice()),
        router_bias: w.router_bias.clone(),
        slices: w
            .experts
            .iter()
            .map(|e| expert_slice(h, cfg.moe_width, e, s.moe_first, s.moe_len))
            .collect::<Result<_>>()?,
        shared: expert_slice(h, cfg.shared_width, &w.shared, s.shared_first, s.shared_len)?,
    })
}

/// A node's share of the draft layer of Nemotron 3.5 Lightning (`MtpWeights`; the model's own definition is `NemotronModel::mtp_rows`): the fused input `eh_proj(cat(enorm(embed(next token)), hnorm(hidden)))` is a sum over its
/// `2 * hidden` input columns, so a node holds `2 * hidden / nodes` of them (the first half of the columns are the embedding's, the second half the hidden state's) and the nodes' partial outputs are summed over the ring; then
/// the layer's attention and mixture of experts are cut as the trunk's own (`attention_layer`, `moe_layer`), with a cache of their own, and the final norm and the output head are the trunk's.
struct NodeMtp {
    eh: Matrix,
    eh_first: usize,
    eh_cols: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    final_norm: Vec<f32>,
    attention: NodeLayer,
    moe: NodeLayer,
}

fn mtp_share(cfg: &NemotronConfig, s: &Shape, w: &MtpWeights) -> Result<NodeMtp> {
    let h = cfg.hidden;
    check_len(h * 2 * h, w.eh_proj.len())?;
    check_len(h, w.enorm.len())?;
    check_len(h, w.hnorm.len())?;
    check_len(h, w.final_norm.len())?;
    if !(2 * h).is_multiple_of(s.nodes) {
        return Err(EngineError::InvalidConfig(
            "the draft layer's fused input splits evenly among the nodes",
        ));
    }
    let cols = 2 * h / s.nodes;
    let first = s.me * cols;
    let mut eh = Vec::with_capacity(h * cols);
    for r in 0..h {
        eh.extend_from_slice(&w.eh_proj[r * 2 * h + first..r * 2 * h + first + cols]);
    }
    Ok(NodeMtp {
        eh: Matrix::Words(eh.into()),
        eh_first: first,
        eh_cols: cols,
        enorm: w.enorm.clone(),
        hnorm: w.hnorm.clone(),
        final_norm: w.final_norm.clone(),
        attention: attention_layer(cfg, s, &w.attention)?,
        moe: moe_layer(cfg, s, &w.moe)?,
    })
}

/// A node of the ring, built from the checkpoint's weights (`RingBuilder`).
pub struct RingNode {
    cfg: NemotronConfig,
    shape: Shape,
    /// The draft layer (Lightning's MTP), when the checkpoint has one.
    mtp: Option<NodeMtp>,
    /// The trunk's final hidden state (after the final norm) of every row of the last pass, kept while the node has a draft layer: what the draft layer takes.
    last_hidden: Vec<f32>,
    embed: Arc<[u16]>,
    norm_f: Vec<f32>,
    /// This node's rows of the output head.
    head: Arc<[u16]>,
    layers: Vec<NodeLayer>,
    positions: usize,
    threads: usize,
    expert_threads: usize,
    /// The threads the experts of a layer are shared among (1: one after the other on the node's thread, as before; used only for a pass of two rows or more; PERF-223).
    expert_parallel: usize,
    /// Threads of the output head (the pool's parts, up to 4): the head is the largest matrix of a pass at one row and the node has nothing else to do while it runs.
    head_threads: usize,
    skip_zero: bool,
    int: IntParts,
    /// The next layer's weights are read into the caches while the exchange of this one waits (when the link steps a cursor).
    read_ahead: bool,
    /// Whether that read-ahead includes the router of a layer of experts (1.38 MB of f32 a layer, read by every node: PERF-230).
    router_ahead: bool,
    gate: ReadAheadGate,
    /// The rows of the last pass, and whether the node keeps what it takes to take rows back (`set_speculative`).
    last_rows: usize,
    speculative: bool,
}

/// The nodes of a ring built layer by layer from a checkpoint read layer by layer: the layers are pushed one at a time (taken by value, as the checkpoint reader has them) and every node of `which` keeps its share of each.
pub struct RingBuilder {
    cfg: NemotronConfig,
    nodes: Vec<RingNode>,
}
impl RingBuilder {
    /// The ring of `nodes` nodes, of which this builder makes the nodes of `which` (all of them in one process, or one in a PC of its own). `embed` is shared by the nodes (every node holds the whole embedding table).
    pub fn new(
        cfg: NemotronConfig,
        embed: Vec<u16>,
        norm_f: Vec<f32>,
        head: &[u16],
        nodes: usize,
        which: &[usize],
    ) -> Result<Self> {
        check_len(cfg.vocab * cfg.hidden, embed.len())?;
        check_len(cfg.vocab * cfg.hidden, head.len())?;
        check_len(cfg.hidden, norm_f.len())?;
        let embed: Arc<[u16]> = embed.into();
        let mut built = Vec::with_capacity(which.len());
        for &me in which {
            let shape = shape(&cfg, nodes, me)?;
            let h = cfg.hidden;
            built.push(RingNode {
                cfg: cfg.clone(),
                shape,
                mtp: None,
                last_hidden: Vec::new(),
                embed: embed.clone(),
                norm_f: norm_f.clone(),
                head: head[shape.vocab_first * h..(shape.vocab_first + shape.vocab_len) * h]
                    .to_vec()
                    .into(),
                layers: Vec::new(),
                positions: 0,
                threads: 1,
                expert_threads: 1,
                expert_parallel: 1,
                head_threads: 1,
                skip_zero: true,
                int: IntParts::default(),
                read_ahead: true,
                router_ahead: true,
                gate: ReadAheadGate::new(),
                last_rows: 0,
                speculative: false,
            });
        }
        Ok(Self { cfg, nodes: built })
    }

    /// The next layer of the pattern: every node of this builder keeps its share and the rest is dropped.
    pub fn push_layer(&mut self, weights: LayerWeights) -> Result<()> {
        let index = self.nodes.first().map_or(0, |n| n.layers.len());
        let letter = self
            .cfg
            .pattern
            .chars()
            .nth(index)
            .ok_or(EngineError::InvalidConfig(
                "more layers than the pattern has",
            ))?;
        for node in &mut self.nodes {
            let layer = match (letter, &weights) {
                ('M', LayerWeights::Mamba(w)) => mamba_layer(&self.cfg, &node.shape, w)?,
                ('*', LayerWeights::Attention(w)) => attention_layer(&self.cfg, &node.shape, w)?,
                ('E', LayerWeights::Moe(w)) => moe_layer(&self.cfg, &node.shape, w)?,
                _ => {
                    return Err(EngineError::InvalidConfig(
                        "a layer's weights are not those of its letter in the pattern",
                    ));
                }
            };
            node.layers.push(layer);
        }
        Ok(())
    }

    pub fn layers(&self) -> usize {
        self.nodes.first().map_or(0, |n| n.layers.len())
    }

    /// The draft layer of the checkpoint (after every layer of the pattern): every node keeps its share.
    pub fn set_mtp(&mut self, weights: &MtpWeights) -> Result<()> {
        for node in &mut self.nodes {
            node.mtp = Some(mtp_share(&self.cfg, &node.shape, weights)?);
        }
        Ok(())
    }

    /// The next layer, a mixture of experts, whose experts are given ONE AT A TIME (`MoeLayerBuilder::add_expert`) so that the raw weights of the whole layer (2.6 GB for the real model) are never held: every node keeps its
    /// slice of each expert and the expert is dropped. `begin_moe`, then `add_expert` for the experts in order and `set_shared`, then `finish_moe`.
    pub fn begin_moe(
        &self,
        norm: Vec<f32>,
        router: Vec<f32>,
        router_bias: Vec<f32>,
    ) -> Result<MoeLayerBuilder> {
        let index = self.nodes.first().map_or(0, |n| n.layers.len());
        if self.cfg.pattern.chars().nth(index) != Some('E') {
            return Err(EngineError::InvalidConfig(
                "the next layer of the pattern is not a mixture of experts",
            ));
        }
        let h = self.cfg.hidden;
        check_len(h, norm.len())?;
        check_len(self.cfg.experts * h, router.len())?;
        check_len(self.cfg.experts, router_bias.len())?;
        Ok(MoeLayerBuilder {
            cfg: self.cfg.clone(),
            shapes: self.nodes.iter().map(|n| n.shape).collect(),
            norm,
            router,
            router_bias,
            slices: self.nodes.iter().map(|_| Vec::new()).collect(),
            shared: self.nodes.iter().map(|_| None).collect(),
        })
    }

    pub fn finish_moe(&mut self, layer: MoeLayerBuilder) -> Result<()> {
        check_len(
            self.cfg.experts,
            layer.slices.first().map_or(self.cfg.experts, Vec::len),
        )?;
        // one router for every node of a process that holds several (a test, a big machine)
        let router: Arc<[f32]> = Arc::from(layer.router.as_slice());
        for ((node, slices), shared) in self.nodes.iter_mut().zip(layer.slices).zip(layer.shared) {
            node.layers.push(NodeLayer::Moe {
                norm: layer.norm.clone(),
                router: router.clone(),
                router_bias: layer.router_bias.clone(),
                slices,
                shared: shared.ok_or(EngineError::InvalidConfig(
                    "the shared expert of the layer was not set",
                ))?,
            });
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<RingNode>> {
        for node in &self.nodes {
            check_len(self.cfg.pattern.len(), node.layers.len())?;
        }
        Ok(self.nodes)
    }
}

/// A mixture-of-experts layer being built expert by expert (`RingBuilder::begin_moe`).
pub struct MoeLayerBuilder {
    cfg: NemotronConfig,
    shapes: Vec<Shape>,
    norm: Vec<f32>,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    /// per node, the slices of the experts added so far
    slices: Vec<Vec<Relu2Expert>>,
    shared: Vec<Option<Relu2Expert>>,
}
impl MoeLayerBuilder {
    /// The next routed expert (in the order of the experts): every node keeps its slice.
    pub fn add_expert(&mut self, expert: &ExpertWeights) -> Result<()> {
        if self.slices.first().map_or(0, Vec::len) >= self.cfg.experts {
            return Err(EngineError::InvalidConfig(
                "more experts than the layer has",
            ));
        }
        let (h, width) = (self.cfg.hidden, self.cfg.moe_width);
        for (shape, slices) in self.shapes.iter().zip(&mut self.slices) {
            slices.push(expert_slice(
                h,
                width,
                expert,
                shape.moe_first,
                shape.moe_len,
            )?);
        }
        Ok(())
    }

    /// The shared expert: every node keeps its slice.
    pub fn set_shared(&mut self, expert: &ExpertWeights) -> Result<()> {
        let (h, width) = (self.cfg.hidden, self.cfg.shared_width);
        for (shape, shared) in self.shapes.iter().zip(&mut self.shared) {
            *shared = Some(expert_slice(
                h,
                width,
                expert,
                shape.shared_first,
                shape.shared_len,
            )?);
        }
        Ok(())
    }
}

/// For measurements only: true makes `router_logits_rows` use the generic loop on every CPU (the bits are the same either way).
static ROUTER_GENERIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For measurements only (the node bench, `MESH_BENCH_ROUTER=generic`): the router computed by the generic loop a row at a time instead of the AVX2 one.
#[doc(hidden)]
pub fn force_generic_router(on: bool) {
    ROUTER_GENERIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Where the time of a layer of experts goes (PERF-230): the phases `moe` times while profiling is on.
pub const MOE_PHASES: [&str; 6] = ["norm", "router", "select", "quantise", "shared", "routed"];
static MOE_PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOE_NS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
static MOE_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Turns the timing of the phases of a layer of experts on or off (off by default: a layer then costs one relaxed load more).
pub fn set_moe_profile(on: bool) {
    MOE_PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The layers of experts timed since the last call and the nanoseconds each phase (`MOE_PHASES`) took in them, and starts again from zero.
pub fn take_moe_profile() -> (u64, [u64; 6]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MOE_LAYERS.swap(0, Relaxed),
        std::array::from_fn(|i| MOE_NS[i].swap(0, Relaxed)),
    )
}

/// The indices of the experts in the order of their score plus bias, largest first, the lower index first among equal ones (a total order, NaN included): the first `k` entries are the `k` best, in order, the rest is in no
/// order. The same first `k` as sorting all of them (the sort of 128 scores was 15 to 19 us of a layer's 340 to 430 on the node bench, PERF-230): the `k` best are selected, then only those are sorted.
pub(crate) fn top_experts(scores: &[f32], bias: &[f32], k: usize) -> Vec<usize> {
    let biased: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
    let by_score = |&a: &usize, &b: &usize| biased[b].total_cmp(&biased[a]).then(a.cmp(&b));
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if k >= 1 && k < order.len() {
        order.select_nth_unstable_by(k - 1, by_score);
        order[..k].sort_by(by_score);
    } else {
        order.sort_by(by_score);
    }
    order
}

/// The clock of one layer of experts' phases: `None` (nothing timed) unless `set_moe_profile(true)`.
struct Laps(Option<Instant>);

impl Laps {
    fn start() -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        if MOE_PROFILE.load(Relaxed) {
            MOE_LAYERS.fetch_add(1, Relaxed);
            Self(Some(Instant::now()))
        } else {
            Self(None)
        }
    }

    /// Adds the time since the last lap (or the start) to `phase`.
    fn lap(&mut self, phase: usize) {
        if let Some(t) = self.0.as_mut() {
            MOE_NS[phase].fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            *t = Instant::now();
        }
    }
}

/// The router's logits of every row of `normed` (`rows * h` values): `rows` calls of `router_logits`, or, on a CPU with AVX2, the same sums with the unit's 256-bit registers and two rows of a layer at a time sharing every
/// read of a router row. The order of the additions of every sum is the one of `router_logits` (eight partial sums, a multiply and an add each, never a fused multiply-add), so the bits are the same on every CPU: the nodes must
/// choose the same experts.
pub(crate) fn router_logits_rows(
    router: &[f32],
    normed: &[f32],
    rows: usize,
    h: usize,
    experts: usize,
) -> Vec<Vec<f32>> {
    #[cfg(target_arch = "x86_64")]
    if !ROUTER_GENERIC.load(std::sync::atomic::Ordering::Relaxed)
        && std::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the CPU has AVX2 (just checked); the slices hold `experts * h` and `rows * h` values (the caller's shapes are checked at load and by `layer`)
        return unsafe { router_logits_rows_avx2(router, normed, rows, h, experts) };
    }
    (0..rows)
        .map(|r| router_logits(router, &normed[r * h..(r + 1) * h], h, experts))
        .collect()
}

/// One router row's dot product with `x`, in the order of `router_logits` (for the rows that do not make a group of four).
fn router_one(router: &[f32], x: &[f32], h: usize, e: usize) -> f32 {
    let blocks = h / 8;
    let mut acc = [0_f32; 8];
    for b in 0..blocks {
        for l in 0..8 {
            acc[l] += x[b * 8 + l] * router[e * h + b * 8 + l];
        }
    }
    let mut tail = 0_f32;
    for j in blocks * 8..h {
        tail += x[j] * router[e * h + j];
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn router_logits_rows_avx2(
    router: &[f32],
    normed: &[f32],
    rows: usize,
    h: usize,
    experts: usize,
) -> Vec<Vec<f32>> {
    use std::arch::x86_64::*;
    /// `R` rows against four router rows: for each block of eight values the four router rows are loaded once and meet every row.
    #[target_feature(enable = "avx2")]
    unsafe fn group<const R: usize>(
        router: &[f32],
        xs: [&[f32]; R],
        h: usize,
        e: usize,
        outs: &mut [&mut [f32]; R],
    ) {
        let blocks = h / 8;
        let mut acc = [[_mm256_setzero_ps(); 4]; R];
        let base = [e * h, (e + 1) * h, (e + 2) * h, (e + 3) * h];
        for b in 0..blocks {
            let mut w = [_mm256_setzero_ps(); 4];
            for k in 0..4 {
                // SAFETY: `e + 4` router rows exist (the caller's loop) and `b * 8 + 8 <= h`, so the eight values are inside the router
                w[k] = unsafe { _mm256_loadu_ps(router.as_ptr().add(base[k] + b * 8)) };
            }
            for r in 0..R {
                // SAFETY: `xs[r]` has `h` values and `b * 8 + 8 <= h`
                let xv = unsafe { _mm256_loadu_ps(xs[r].as_ptr().add(b * 8)) };
                for k in 0..4 {
                    // a multiply and an add, as the scalar loop does: no fused multiply-add, the same bits
                    acc[r][k] = _mm256_add_ps(acc[r][k], _mm256_mul_ps(xv, w[k]));
                }
            }
        }
        for r in 0..R {
            for k in 0..4 {
                let mut a = [0_f32; 8];
                // SAFETY: `a` holds eight values
                unsafe { _mm256_storeu_ps(a.as_mut_ptr(), acc[r][k]) };
                let mut tail = 0_f32;
                for j in blocks * 8..h {
                    tail += xs[r][j] * router[(e + k) * h + j];
                }
                outs[r][e + k] =
                    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])) + tail;
            }
        }
    }
    let mut out: Vec<Vec<f32>> = vec![vec![0_f32; experts]; rows];
    let mut r = 0;
    while r < rows {
        let x = |i: usize| &normed[i * h..(i + 1) * h];
        let mut e = 0;
        if r + 2 <= rows {
            let (first, rest) = out[r..].split_at_mut(1);
            let mut outs = [&mut first[0][..], &mut rest[0][..]];
            while e + 4 <= experts {
                // SAFETY: AVX2 is enabled for this function, which is the feature `group` needs
                unsafe { group::<2>(router, [x(r), x(r + 1)], h, e, &mut outs) };
                e += 4;
            }
            for k in e..experts {
                outs[0][k] = router_one(router, x(r), h, k);
                outs[1][k] = router_one(router, x(r + 1), h, k);
            }
            r += 2;
        } else {
            let mut outs = [&mut out[r][..]];
            while e + 4 <= experts {
                // SAFETY: as above
                unsafe { group::<1>(router, [x(r)], h, e, &mut outs) };
                e += 4;
            }
            for k in e..experts {
                outs[0][k] = router_one(router, x(r), h, k);
            }
            r += 1;
        }
    }
    out
}

/// The dot products of `rows` router rows (`h` values each) with `x`, four rows at a time with eight independent partial sums each, so that the compiler can use the vector unit and the chains of additions overlap; the
/// order of the additions is fixed, so every node gets the same bits whatever its CPU.
fn router_logits(router: &[f32], x: &[f32], h: usize, experts: usize) -> Vec<f32> {
    let mut out = vec![0_f32; experts];
    let blocks = h / 8;
    let mut e = 0;
    while e + 4 <= experts {
        let mut acc = [[0_f32; 8]; 4];
        for b in 0..blocks {
            let xv = &x[b * 8..b * 8 + 8];
            for (k, a) in acc.iter_mut().enumerate() {
                let w = &router[(e + k) * h + b * 8..(e + k) * h + b * 8 + 8];
                for l in 0..8 {
                    a[l] += xv[l] * w[l];
                }
            }
        }
        for (k, a) in acc.iter().enumerate() {
            let mut tail = 0_f32;
            for j in blocks * 8..h {
                tail += x[j] * router[(e + k) * h + j];
            }
            out[e + k] = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])) + tail;
        }
        e += 4;
    }
    while e < experts {
        let mut acc = [0_f32; 8];
        for b in 0..blocks {
            for l in 0..8 {
                acc[l] += x[b * 8 + l] * router[e * h + b * 8 + l];
            }
        }
        let mut tail = 0_f32;
        for j in blocks * 8..h {
            tail += x[j] * router[e * h + j];
        }
        out[e] = ((acc[0] + acc[4]) + (acc[1] + acc[5]))
            + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
            + tail;
        e += 1;
    }
    out
}

/// The weights a layer of a node holds, in bytes (`RingNode::layer_weight_bytes`): `dense` for a Mamba-2 or attention layer, `shared` and `per_expert` (up and down) for a layer of experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerBytes {
    pub dense: usize,
    pub shared: usize,
    pub per_expert: usize,
}

/// Where a pass of a node spent its time, in microseconds: the embeddings, each layer's compute and its exchange (which includes the wait for the slowest node), the final norm and the node's rows of the head, and the exchange
/// that finds the greedy tokens.
#[derive(Clone, Debug, Default)]
pub struct PassTimes {
    pub embed_us: f64,
    pub layer_compute_us: Vec<f32>,
    pub layer_exchange_us: Vec<f32>,
    pub head_us: f64,
    pub argmax_us: f64,
    pub total_us: f64,
}

/// The rows of the output head a pass computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadRows {
    /// The logits of every row of the pass.
    All,
    /// The last row's only.
    Last,
}

/// What a node's pass did that the caller needs: whether `rho` of the layer's output is meaningful (a half group's norm scales, `butterfly_sum_wire_group_norm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    /// The standard butterfly.
    Plain,
    /// The butterfly with the group norm after its first step.
    GroupNorm,
}

impl RingNode {
    pub fn config(&self) -> &NemotronConfig {
        &self.cfg
    }
    pub fn me(&self) -> usize {
        self.shape.me
    }
    pub fn nodes(&self) -> usize {
        self.shape.nodes
    }
    /// The first token and the number of tokens of the vocabulary this node's slice of the logits covers.
    pub fn vocab_slice(&self) -> (usize, usize) {
        (self.shape.vocab_first, self.shape.vocab_len)
    }
    /// The threads of the dense projections and of the experts (at least one each); the bits of a run do not depend on them.
    /// Shares the experts of a layer (the shared one and each distinct routed one of the rows) among `threads` threads (the node's and parked workers): the outputs are added in the order of the experts as before, so the bits are the
    /// same for any number. 1 (the default) runs them one after the other on the node's thread.
    pub fn set_expert_parallel(&mut self, threads: usize) {
        self.expert_parallel = threads.max(1);
    }

    pub fn set_threads(&mut self, dense: usize, experts: usize) {
        self.threads = dense.max(1);
        self.expert_threads = experts.max(1);
    }
    /// Keeps, for the passes of more than one row, the states `rollback` needs to take back the rows of guesses that were not accepted (the Mamba-2 shares keep their state after every row). Off by default: a prompt of
    /// hundreds of rows must not copy a state a row.
    pub fn set_speculative(&mut self, on: bool) {
        self.speculative = on;
        for layer in &mut self.layers {
            if let NodeLayer::Mamba { shards } = layer {
                shards.iter_mut().for_each(|share| share.set_record(on));
            }
        }
    }

    /// Makes the Mamba-2 rollback the way it was before PERF-219 (the whole state copied after every row) or the new way (one copy and the rows made again): for measuring both in one run, the same bits. Call it before `set_speculative`.
    pub fn set_copy_rollback(&mut self, on: bool) {
        for layer in &mut self.layers {
            if let NodeLayer::Mamba { shards } = layer {
                shards
                    .iter_mut()
                    .for_each(|share| share.set_copy_rollback(on));
            }
        }
    }

    /// Takes the sequence back to its state after the first `keep` rows of the last pass (`1 <= keep <= rows`): the Mamba-2 states from their checkpoints, the attention caches cut. Only after a pass run with
    /// `set_speculative(true)` (or of one row, `keep` 1).
    pub fn rollback(&mut self, keep: usize) -> Result<()> {
        let rows = self.last_rows;
        if keep == 0 || keep > rows {
            return Err(EngineError::InvalidConfig(
                "a rollback keeps at least one row of the last pass and at most all of them",
            ));
        }
        if rows > 1 && !self.speculative {
            return Err(EngineError::InvalidConfig(
                "a pass of several rows can be taken back only when the node was set speculative",
            ));
        }
        let kvn = self.shape.kv_count * self.cfg.attention_head_dim;
        for layer in &mut self.layers {
            match layer {
                NodeLayer::Mamba { shards } => {
                    for share in shards.iter_mut() {
                        share.rollback(keep)?;
                    }
                }
                NodeLayer::Attention { keys, values, .. } => {
                    let cut = (rows - keep) * kvn;
                    keys.truncate(keys.len() - cut);
                    values.truncate(values.len() - cut);
                }
                NodeLayer::Moe { .. } => {}
            }
        }
        self.positions -= rows - keep;
        self.last_rows = keep;
        Ok(())
    }

    /// One pass of guesses: the last token of the sequence and the `drafts` that something guessed to follow it go through the ring as rows of one pass; the model's own greedy token after each row is found; the longest
    /// prefix of the guesses that the model would have generated itself is kept, with one token of the model's own after it, and the rows of the guesses that were not right are taken back (`rollback`). Returns the new
    /// tokens (the accepted guesses and the model's token after them: at least one) and the number of guesses accepted. The tokens are those greedy decoding gives, one token a pass or several. Needs `set_speculative(true)`
    /// when there are guesses.
    pub fn speculative_step<E: Exchange>(
        &mut self,
        last: u32,
        drafts: &[u32],
        link: &mut E,
        wire: Wire,
        times: Option<&mut PassTimes>,
    ) -> Result<(Vec<u32>, usize)> {
        let mut ids = Vec::with_capacity(1 + drafts.len());
        ids.push(last);
        ids.extend_from_slice(drafts);
        let next = self.next_tokens_with(&ids, link, wire, times, HeadRows::All)?;
        let accepted = drafts
            .iter()
            .zip(&next)
            .take_while(|(draft, got)| draft == got)
            .count();
        self.rollback(accepted + 1)?;
        Ok((next[..=accepted].to_vec(), accepted))
    }

    /// The threads of the output head (at least one; the same bits at any number).
    pub fn set_head_threads(&mut self, threads: usize) {
        self.head_threads = threads.max(1);
    }
    /// The adaptive read-ahead of the next layer's weights during the exchange (on by default: the base of the ring, PERF-197); it reads only, no bit of a result changes.
    /// Whether the read-ahead reads the router of the next layer of experts too (on by default; off for a side by side on the same nodes, PERF-230).
    pub fn set_router_ahead(&mut self, on: bool) {
        self.router_ahead = on;
    }

    pub fn set_read_ahead(&mut self, on: bool) {
        self.read_ahead = on;
    }
    /// Skip the neurons that are zero in every row (the same bits as without; the experts' down rows are not read).
    pub fn set_skip_zero(&mut self, skip: bool) {
        self.skip_zero = skip;
    }
    pub fn integer_parts(&self) -> IntParts {
        self.int
    }
    pub fn positions(&self) -> usize {
        self.positions
    }
    /// Layers of the model.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
    /// The letter of layer `li` in the pattern.
    pub fn letter(&self, li: usize) -> char {
        self.cfg.pattern.as_bytes()[li] as char
    }

    /// Back to the start of a sequence.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match layer {
                NodeLayer::Mamba { shards } => shards.iter_mut().for_each(Mamba2Shard::reset),
                NodeLayer::Attention { keys, values, .. } => {
                    keys.clear();
                    values.clear();
                }
                NodeLayer::Moe { .. } => {}
            }
        }
        if let Some(NodeMtp {
            attention: NodeLayer::Attention { keys, values, .. },
            ..
        }) = self.mtp.as_mut()
        {
            keys.clear();
            values.clear();
        }
        self.last_hidden.clear();
        self.positions = 0;
    }

    /// The node on the engine's integer kernel for the parts `parts` says, as `NemotronModel::with_integer_stack` does for the whole model (the same widths, a part converted once).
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
        let (h, hd, s) = (self.cfg.hidden, self.cfg.attention_head_dim, self.shape);
        let (qn, kvn) = (s.q_count * hd, s.kv_count * hd);
        let done = self.int;
        // a trunk layer and the draft layer's two are converted alike (the draft layer is held to the same widths: its acceptance is what the product gets)
        let convert = |layer: &mut NodeLayer| -> Result<()> {
            match layer {
                NodeLayer::Mamba { shards } if parts.mamba && !done.mamba => {
                    *shards = std::mem::take(shards)
                        .into_iter()
                        .map(|share| share.with_int_projections_bits(bits))
                        .collect::<Result<_>>()?;
                }
                NodeLayer::Attention { wq, wk, wv, wo, .. }
                    if parts.attention && !done.attention =>
                {
                    for (m, rows, cols) in [(wq, qn, h), (wk, kvn, h), (wv, kvn, h), (wo, h, qn)] {
                        m.convert_to_int(rows, cols, attention_bits)?;
                    }
                }
                NodeLayer::Moe { slices, shared, .. } => {
                    if parts.routed && !done.routed {
                        for e in slices.iter_mut() {
                            *e = e.with_int_up()?;
                        }
                    }
                    if parts.shared && !done.shared {
                        *shared = shared.with_int_up()?;
                    }
                }
                _ => {}
            }
            Ok(())
        };
        for layer in &mut self.layers {
            convert(layer)?;
        }
        if let Some(m) = self.mtp.as_mut() {
            convert(&mut m.attention)?;
            convert(&mut m.moe)?;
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

    /// The residual stream at the start of a pass: the embeddings of `ids`, `ids.len() * hidden` values.
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut stream = vec![0_f32; ids.len() * h];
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
        Ok(stream)
    }

    /// This node's partial output of layer `li` for the `rows` rows of the stream `x` into `out` (`rows * hidden` values). The caller sums the partials of all the nodes (`Reduce::Plain`: `butterfly_sum_wire`;
    /// `Reduce::GroupNorm`: `butterfly_sum_wire_group_norm` with `rho`, `rows` values filled here) and adds the sum to the stream. Layers run in order, once each a pass.
    pub fn layer(
        &mut self,
        li: usize,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
        rho: &mut [f32],
    ) -> Result<Reduce> {
        let h = self.cfg.hidden;
        if rows == 0 || x.len() != rows * h || out.len() != rows * h || rho.len() != rows {
            return Err(EngineError::InvalidConfig(
                "a layer's rows have the wrong shape",
            ));
        }
        let Self {
            cfg,
            shape: s,
            layers,
            threads,
            expert_threads,
            expert_parallel,
            skip_zero: skip,
            ..
        } = self;
        let (s, threads, expert_threads, skip, parallel) =
            (*s, *threads, *expert_threads, *skip, *expert_parallel);
        match layers
            .get_mut(li)
            .ok_or(EngineError::InvalidConfig("a layer outside the model"))?
        {
            NodeLayer::Mamba { shards } => {
                if s.half {
                    shards[0].step_scaled(x, rows, threads, out, rho)?;
                    return Ok(Reduce::GroupNorm);
                }
                let mut part = vec![0_f32; rows * h];
                for (i, share) in shards.iter_mut().enumerate() {
                    if i == 0 {
                        share.step(x, rows, threads, out)?;
                    } else {
                        share.step(x, rows, threads, &mut part)?;
                        for (o, p) in out.iter_mut().zip(&part) {
                            *o += p;
                        }
                    }
                }
                Ok(Reduce::Plain)
            }
            NodeLayer::Attention {
                norm,
                wq,
                wk,
                wv,
                wo,
                keys,
                values,
            } => {
                attention(
                    cfg,
                    &s,
                    norm,
                    [wq, wk, wv, wo],
                    keys,
                    values,
                    x,
                    rows,
                    threads,
                    out,
                )?;
                Ok(Reduce::Plain)
            }
            NodeLayer::Moe {
                norm,
                router,
                router_bias,
                slices,
                shared,
            } => {
                moe(
                    cfg,
                    norm,
                    router,
                    router_bias,
                    slices,
                    shared,
                    x,
                    rows,
                    (expert_threads, skip, parallel),
                    out,
                )?;
                Ok(Reduce::Plain)
            }
        }
    }

    /// The weights of layer `li` that are known before its input is (the Mamba-2 projections, the attention's four matrices, the shared expert's up projection; the routed experts wait for the router): each as its shared
    /// words, the words of a row, the rows, and whether the experts' thread count splits it (else the dense one).
    fn read_ahead_targets(&self, li: usize) -> Vec<(Arc<[u16]>, usize, usize, bool)> {
        let (h, hd, s) = (self.cfg.hidden, self.cfg.attention_head_dim, &self.shape);
        let (qn, kvn) = (s.q_count * hd, s.kv_count * hd);
        match &self.layers[li] {
            NodeLayer::Mamba { shards } => shards
                .iter()
                .flat_map(|share| share.read_geometry())
                .map(|(words, cols, rows)| (words, cols, rows, false))
                .collect(),
            NodeLayer::Attention { wq, wk, wv, wo, .. } => {
                [(wq, h, qn), (wk, h, kvn), (wv, h, kvn), (wo, qn, h)]
                    .into_iter()
                    .map(|(m, cols, rows)| {
                        let (words, c, r) = m.read_geometry(cols, rows);
                        (words, c, r, false)
                    })
                    .collect()
            }
            NodeLayer::Moe { shared, .. } => {
                let (up, cols, rows) = shared.up_read_geometry();
                vec![(up, cols, rows, true)]
            }
        }
    }

    /// The bytes of weights layer `li` of this node holds, for a bandwidth reading of its compute (`LayerBytes`): a Mamba-2 or attention layer's matrices as they are stored (the integer ones as their codes and scales); for a
    /// layer of experts the shared expert's two matrices and, apart, one routed expert's (a pass of one row reads `top_k` of them; the down matrices are BF16 and a pass skips the rows of the neurons that are zero, so the sum is
    /// an upper bound there).
    pub fn layer_weight_bytes(&self, li: usize) -> LayerBytes {
        match &self.layers[li] {
            NodeLayer::Moe { slices, shared, .. } => LayerBytes {
                dense: 0,
                shared: shared.weight_bytes(),
                per_expert: slices.first().map_or(0, |e| e.weight_bytes()),
            },
            _ => LayerBytes {
                dense: self
                    .read_ahead_targets(li)
                    .iter()
                    .map(|(words, ..)| words.len() * 2)
                    .sum(),
                shared: 0,
                per_expert: 0,
            },
        }
    }

    /// Reads one value of every cache line of the router of layer `li` (a layer of experts; any other layer: nothing), so that the layer finds it in cache: what a read-ahead of the router during the exchange would do
    /// (PERF-230, the node bench's `MESH_BENCH_ROUTER_AHEAD`). Reads only.
    #[doc(hidden)]
    pub fn touch_router(&self, li: usize) {
        if let Some(NodeLayer::Moe { router, .. }) = self.layers.get(li) {
            let mut sink = 0_f32;
            for line in router.chunks(16) {
                sink += line[0];
            }
            std::hint::black_box(sink);
        }
    }

    /// The bytes of this node's rows of the output head (BF16).
    pub fn head_bytes(&self) -> usize {
        self.head.len() * 2
    }

    /// Starts reading the weights of layer `li` ahead WITHOUT waiting (PERF-196, PERF-197): the parts the pool workers will compute are handed to them, which read them until the gate is cancelled when the exchange is over; the
    /// part of the calling thread itself comes back as a cursor that the link steps while it polls for the partner's message.
    fn read_ahead_cursor(&self, li: usize) -> ReadAheadCursor {
        let live = self.gate.live_token();
        let mut ranges = Vec::new();
        for (weights, cols, rows, experts) in self.read_ahead_targets(li) {
            let threads = if experts {
                self.expert_threads
            } else {
                self.threads
            };
            prefetch_detached(&weights, cols, rows, threads, &live);
            let range = part_zero_range(cols, rows, threads);
            ranges.push((weights, range));
        }
        // the router of a layer of experts (f32, the same on every node, read by the node's thread alone): half to the parked worker, half to the cursor (PERF-230)
        let mut floats = Vec::new();
        if self.router_ahead
            && let Some(NodeLayer::Moe { router, .. }) = self.layers.get(li)
        {
            let (cols, rows) = (self.cfg.hidden, self.cfg.experts);
            prefetch_floats_detached(router, cols, rows, self.threads, &live);
            floats.push((router.clone(), part_zero_range(cols, rows, self.threads)));
        }
        ReadAheadCursor::new(ranges, live).with_floats(floats)
    }

    /// The node's slice of the logits for the rows of the final stream `x`: the final norm (replicated) and this node's rows of the head, `rows * vocab_len` values.
    pub fn logits_slice(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let h = self.cfg.hidden;
        let mut normed = vec![0_f32; rows * h];
        for r in 0..rows {
            rms_norm(
                &x[r * h..(r + 1) * h],
                &self.norm_f,
                &mut normed[r * h..(r + 1) * h],
            );
        }
        project_pooled(
            &self.head,
            h,
            self.shape.vocab_len,
            &normed,
            rows,
            self.head_threads,
        )
    }

    /// One pass of `ids` (the next tokens of the sequence) through the ring over `link`: every layer's partial summed over the nodes on the wire `wire` and added to the stream. Returns this node's slice of the
    /// logits (`ids.len() * vocab_len`). All the nodes call it with the same `ids`.
    pub fn forward<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        self.forward_timed(ids, link, wire, None)
    }

    /// `forward` that also says where the pass spent its time (`times`, filled when given).
    pub fn forward_timed<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        times: Option<&mut PassTimes>,
    ) -> Result<Vec<f32>> {
        self.forward_with(ids, link, wire, times, HeadRows::All)
    }

    /// `forward_timed` with the rows of the head the caller needs: all of them (the logits of every row), or the last one (a prompt wants the token that follows it, and the head is read once for one row instead of a row a
    /// token of the prompt).
    pub fn forward_with<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        mut times: Option<&mut PassTimes>,
        head: HeadRows,
    ) -> Result<Vec<f32>> {
        let (h, rows) = (self.cfg.hidden, ids.len());
        if rows == 0 {
            return Err(EngineError::InvalidConfig(
                "a forward pass needs at least one token",
            ));
        }
        let started = Instant::now();
        let mut x = self.embed(ids)?;
        if let Some(t) = times.as_deref_mut() {
            *t = PassTimes {
                embed_us: started.elapsed().as_secs_f64() * 1e6,
                ..PassTimes::default()
            };
        }
        let (mut out, mut rho) = (vec![0_f32; rows * h], vec![0_f32; rows]);
        let (me, nodes) = (self.shape.me, self.shape.nodes);
        for li in 0..self.layers.len() {
            let t0 = Instant::now();
            let kind = self.layer(li, &x, rows, &mut out, &mut rho)?;
            let t1 = Instant::now();
            // while the exchange waits, the next layer's weights are read into the caches (the cursor is stepped by the link, the pool workers read their parts until the gate is cancelled)
            let reading = self.read_ahead && nodes > 1 && link.supports_read_ahead();
            if reading {
                let cursor = self.read_ahead_cursor((li + 1) % self.layers.len());
                link.set_read_ahead(Some(cursor));
            }
            let exchanged = match kind {
                Reduce::Plain => butterfly_sum_wire(me, nodes, &mut out, link, wire),
                Reduce::GroupNorm => {
                    butterfly_sum_wire_group_norm(me, nodes, &mut out, &rho, link, wire)
                }
            };
            if reading {
                drop(link.take_read_ahead());
                self.gate.cancel();
            }
            exchanged?;
            let t2 = Instant::now();
            for (v, o) in x.iter_mut().zip(&out) {
                *v += o;
            }
            if let Some(t) = times.as_deref_mut() {
                t.layer_compute_us.push((t1 - t0).as_secs_f32() * 1e6);
                t.layer_exchange_us.push((t2 - t1).as_secs_f32() * 1e6);
            }
        }
        self.positions += rows;
        self.last_rows = rows;
        if self.mtp.is_some() {
            let mut hidden = vec![0_f32; rows * h];
            for r in 0..rows {
                rms_norm(
                    &x[r * h..(r + 1) * h],
                    &self.norm_f,
                    &mut hidden[r * h..(r + 1) * h],
                );
            }
            self.last_hidden = hidden;
        }
        let t0 = Instant::now();
        let logits = match head {
            HeadRows::All => self.logits_slice(&x, rows),
            HeadRows::Last => self.logits_slice(&x[(rows - 1) * h..], 1),
        };
        if let Some(t) = times {
            t.head_us = t0.elapsed().as_secs_f64() * 1e6;
            t.total_us = started.elapsed().as_secs_f64() * 1e6;
        }
        Ok(logits)
    }

    /// The greedy token of every row of a pass: `forward`, then the largest logit of the whole vocabulary (the lower token among equal ones) found with a butterfly of (value, token) pairs over `link`.
    pub fn next_tokens<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<u32>> {
        self.next_tokens_timed(ids, link, wire, None)
    }

    /// `next_tokens` that also says where the pass spent its time.
    pub fn next_tokens_timed<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        times: Option<&mut PassTimes>,
    ) -> Result<Vec<u32>> {
        self.next_tokens_with(ids, link, wire, times, HeadRows::All)
    }

    /// The greedy token that follows the LAST row of `ids` (the head is read for that row only): what a prompt needs.
    pub fn next_token_after<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        times: Option<&mut PassTimes>,
    ) -> Result<u32> {
        let tokens = self.next_tokens_with(ids, link, wire, times, HeadRows::Last)?;
        tokens
            .last()
            .copied()
            .ok_or(EngineError::InvalidConfig("no token"))
    }

    /// The greedy tokens of the rows `head` says (the last row's token alone, or every row's).
    pub fn next_tokens_with<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        mut times: Option<&mut PassTimes>,
        head: HeadRows,
    ) -> Result<Vec<u32>> {
        let rows = if head == HeadRows::All { ids.len() } else { 1 };
        let started = Instant::now();
        let slice = self.forward_with(ids, link, wire, times.as_deref_mut(), head)?;
        let argmax_started = Instant::now();
        let tokens = ring_argmax(
            &slice,
            rows,
            (self.shape.vocab_first, self.shape.vocab_len),
            (self.shape.me, self.shape.nodes),
            link,
        )?;
        if let Some(t) = times {
            t.argmax_us = argmax_started.elapsed().as_secs_f64() * 1e6;
            t.total_us = started.elapsed().as_secs_f64() * 1e6;
        }
        Ok(tokens)
    }

    /// Whether the node has a draft layer (the checkpoint of Nemotron 3.5 Lightning has one, the Nano's has none).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The positions the draft layer's cache holds.
    pub fn mtp_positions(&self) -> usize {
        let kvn = self.shape.kv_count * self.cfg.attention_head_dim;
        match self.mtp.as_ref().map(|m| &m.attention) {
            Some(NodeLayer::Attention { keys, .. }) => keys.len() / kvn,
            _ => 0,
        }
    }

    /// One pass of the draft layer over the ring: row `r` is the NEXT token of a position (`tokens[r]`) and the trunk's final hidden state at that position (`hidden`, `rows * hidden` values, after the final norm: `last_hidden` of the
    /// pass that made them). Every node calls it with the same rows. Returns the greedy token the layer drafts after the LAST row's next token and the layer's output row (`hidden` values, what the next draft of a chain takes as its
    /// hidden state). The rows go into the layer's cache (what verified positions do); `keep` false takes them out again (the rows of a chain of drafts that is not verified). Three exchanges and the head's.
    pub fn mtp_pass<E: Exchange>(
        &mut self,
        tokens: &[u32],
        hidden: &[f32],
        link: &mut E,
        wire: Wire,
        keep: bool,
    ) -> Result<(u32, Vec<f32>)> {
        let (h, rows) = (self.cfg.hidden, tokens.len());
        if rows == 0 || hidden.len() != rows * h {
            return Err(EngineError::InvalidConfig(
                "the draft layer's rows have the wrong shape",
            ));
        }
        let Self {
            cfg,
            shape: s,
            embed,
            head,
            mtp,
            threads,
            expert_threads,
            expert_parallel,
            skip_zero,
            head_threads,
            ..
        } = self;
        let m = mtp
            .as_mut()
            .ok_or(EngineError::InvalidConfig("the node has no draft layer"))?;
        let (s, threads, expert_threads, skip, parallel, head_threads) = (
            *s,
            *threads,
            *expert_threads,
            *skip_zero,
            *expert_parallel,
            *head_threads,
        );
        let (me, nodes, cols) = (s.me, s.nodes, m.eh_cols);
        // this node's columns of the fused input of every row: the normed embedding of the next token, then the normed hidden state
        let mut slice = vec![0_f32; rows * cols];
        let (mut e, mut fused) = (vec![0_f32; h], vec![0_f32; 2 * h]);
        for (r, &id) in tokens.iter().enumerate() {
            let id = id as usize;
            if id >= cfg.vocab {
                return Err(EngineError::InvalidConfig(
                    "a token is outside the vocabulary",
                ));
            }
            for j in 0..h {
                e[j] = widen(embed[id * h + j]);
            }
            rms_norm(&e, &m.enorm, &mut fused[..h]);
            rms_norm(&hidden[r * h..(r + 1) * h], &m.hnorm, &mut fused[h..]);
            slice[r * cols..(r + 1) * cols].copy_from_slice(&fused[m.eh_first..m.eh_first + cols]);
        }
        let mut x = m.eh.project_rows(cols, h, &slice, rows, threads)?;
        butterfly_sum_wire(me, nodes, &mut x, link, wire)?;
        let mut out = vec![0_f32; rows * h];
        match &mut m.attention {
            NodeLayer::Attention {
                norm,
                wq,
                wk,
                wv,
                wo,
                keys,
                values,
            } => {
                attention(
                    cfg,
                    &s,
                    norm,
                    [wq, wk, wv, wo],
                    keys,
                    values,
                    &x,
                    rows,
                    threads,
                    &mut out,
                )?;
            }
            _ => {
                return Err(EngineError::InvalidConfig(
                    "the draft layer's attention is not an attention layer",
                ));
            }
        }
        butterfly_sum_wire(me, nodes, &mut out, link, wire)?;
        for (v, o) in x.iter_mut().zip(&out) {
            *v += o;
        }
        match &m.moe {
            NodeLayer::Moe {
                norm,
                router,
                router_bias,
                slices,
                shared,
            } => {
                moe(
                    cfg,
                    norm,
                    router,
                    router_bias,
                    slices,
                    shared,
                    &x,
                    rows,
                    (expert_threads, skip, parallel),
                    &mut out,
                )?;
            }
            _ => {
                return Err(EngineError::InvalidConfig(
                    "the draft layer's mixture of experts is not one",
                ));
            }
        }
        butterfly_sum_wire(me, nodes, &mut out, link, wire)?;
        for (v, o) in x.iter_mut().zip(&out) {
            *v += o;
        }
        let mut last = vec![0_f32; h];
        rms_norm(&x[(rows - 1) * h..], &m.final_norm, &mut last);
        let logits = project_pooled(head, h, s.vocab_len, &last, 1, head_threads);
        let token = ring_argmax(
            &logits,
            1,
            (s.vocab_first, s.vocab_len),
            (s.me, s.nodes),
            link,
        )?[0];
        if !keep && let NodeLayer::Attention { keys, values, .. } = &mut m.attention {
            let cut = rows * s.kv_count * cfg.attention_head_dim;
            keys.truncate(keys.len() - cut);
            values.truncate(values.len() - cut);
        }
        Ok((token, last))
    }

    /// The drafts after `tokens` (the new tokens of the last pass, or the prompt's own tokens after the first and the first token the model made, after the prefill): the rows `tokens[r]` with the trunk's hidden states of the last
    /// pass go through the draft layer as verified positions, which gives the first draft; the next `depth - 1` drafts follow from it one pass each (the draft token and the layer's own output as the next row, not kept).
    pub fn mtp_draft<E: Exchange>(
        &mut self,
        tokens: &[u32],
        link: &mut E,
        wire: Wire,
        depth: usize,
    ) -> Result<Vec<u32>> {
        let h = self.cfg.hidden;
        let rows = tokens.len();
        if rows == 0 || self.last_hidden.len() < rows * h {
            return Err(EngineError::InvalidConfig(
                "the draft layer needs the hidden states of the last pass",
            ));
        }
        if depth == 0 {
            // the rows are still committed to the layer's cache
            let hidden = self.last_hidden[..rows * h].to_vec();
            self.mtp_pass(tokens, &hidden, link, wire, true)?;
            return Ok(Vec::new());
        }
        let hidden = self.last_hidden[..rows * h].to_vec();
        let (mut token, mut out) = self.mtp_pass(tokens, &hidden, link, wire, true)?;
        let mut drafts = vec![token];
        for _ in 1..depth {
            let (next, next_out) = self.mtp_pass(&[token], &out, link, wire, false)?;
            token = next;
            out = next_out;
            drafts.push(token);
        }
        Ok(drafts)
    }

    /// `speculative_step` whose guesses came from the draft layer, and which drafts again: the pass carries `last` and `drafts`, the longest right prefix is kept with the model's own token after it, and the draft layer takes the
    /// kept rows and drafts the next `depth` tokens. Returns the new tokens, how many drafts were accepted and the next drafts. The tokens are those of greedy decoding whatever the drafts are.
    pub fn mtp_speculative_step<E: Exchange>(
        &mut self,
        last: u32,
        drafts: &[u32],
        link: &mut E,
        wire: Wire,
        times: Option<&mut PassTimes>,
        depth: usize,
    ) -> Result<(Vec<u32>, usize, Vec<u32>)> {
        let (new, accepted) = self.speculative_step(last, drafts, link, wire, times)?;
        let next = self.mtp_draft(&new, link, wire, depth)?;
        Ok((new, accepted, next))
    }
}

/// The greedy token of every row of `slice` (this node's `vocab_len` logits a row) over the whole vocabulary: the largest logit (the lower token among equal ones) found with a butterfly of (value, token) pairs over `link`.
pub(crate) fn ring_argmax<E: Exchange>(
    slice: &[f32],
    rows: usize,
    (first, len): (usize, usize),
    (me, nodes): (usize, usize),
    link: &mut E,
) -> Result<Vec<u32>> {
    // every row's (value, token) pair, two f32 a row (a token is below 2^24)
    let mut pairs = vec![0_f32; rows * 2];
    for r in 0..rows {
        let row = &slice[r * len..(r + 1) * len];
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        pairs[r * 2] = row[best];
        pairs[r * 2 + 1] = (first + best) as f32;
    }
    let mut received = vec![0_f32; rows * 2];
    let mut step = 1;
    while step < nodes {
        link.swap(me ^ step, &pairs, &mut received)?;
        for r in 0..rows {
            let (v, t) = (pairs[r * 2], pairs[r * 2 + 1]);
            let (ov, ot) = (received[r * 2], received[r * 2 + 1]);
            if ov > v || (ov == v && ot < t) {
                pairs[r * 2] = ov;
                pairs[r * 2 + 1] = ot;
            }
        }
        step <<= 1;
    }
    Ok((0..rows).map(|r| pairs[r * 2 + 1] as u32).collect())
}

/// The token of every row of `slice` (this node's `vocab_len` logits a row) as `choices` say (`crate::choice`): where all are
/// greedy, `ring_argmax` itself (the same message and bits); else every node sends, a row at a time, its `k` likeliest
/// (logit, token) pairs (`k` the largest `top_k` asked), the pairs of nodes keep the `k` likeliest of both as the butterfly
/// goes (the same list on both sides of a step), and every node draws each row's token from the same list with the same
/// number: the same tokens on every node. A message of `rows * k * 2` floats a step instead of `rows * 2`.
pub(crate) fn ring_choose<E: Exchange>(
    slice: &[f32],
    rows: usize,
    (first, len): (usize, usize),
    (me, nodes): (usize, usize),
    choices: &[RowChoice],
    link: &mut E,
) -> Result<Vec<u32>> {
    if choices.len() != rows {
        return Err(EngineError::InvalidConfig("a choice for every row"));
    }
    if choices.iter().all(|c| c.choice.is_greedy()) {
        return ring_argmax(slice, rows, (first, len), (me, nodes), link);
    }
    let k = choices
        .iter()
        .map(|c| c.choice.top_k)
        .max()
        .unwrap_or(1)
        .clamp(1, MOST_TOP_K) as usize;
    // every row's k likeliest pairs, then a row's list as k (logit, token) pairs of floats (a token is below 2^24); a list
    // shorter than k is filled with pairs that never win
    let none = (f32::NEG_INFINITY, (1_u32 << 24) - 1);
    let mut lists: Vec<Vec<(f32, u32)>> = (0..rows)
        .map(|r| {
            let mut best = Vec::with_capacity(k + 1);
            // the k-th logit once the list is full: the tokens come in increasing order, so one whose logit only equals it
            // never goes before it, and a full list takes only a larger logit (one comparison a logit, the same list; about
            // 20 us less a row of 62,080 logits than `keep_best` on every one, PERF-364)
            let mut worst = f32::NEG_INFINITY;
            for (i, &v) in slice[r * len..(r + 1) * len].iter().enumerate() {
                if best.len() == k && v <= worst {
                    continue;
                }
                keep_best(&mut best, k, v, (first + i) as u32);
                if best.len() == k {
                    worst = best[k - 1].0;
                }
            }
            best.resize(k, none);
            best
        })
        .collect();
    let flat = |lists: &[Vec<(f32, u32)>]| -> Vec<f32> {
        lists
            .iter()
            .flat_map(|l| l.iter().flat_map(|&(v, t)| [v, t as f32]))
            .collect()
    };
    let mut received = vec![0_f32; rows * k * 2];
    let mut step = 1;
    while step < nodes {
        link.swap(me ^ step, &flat(&lists), &mut received)?;
        for (r, list) in lists.iter_mut().enumerate() {
            let theirs: Vec<(f32, u32)> = received[r * k * 2..(r + 1) * k * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[v, t]| (v, t as u32))
                .collect();
            *list = merge_best(list, &theirs, k);
        }
        step <<= 1;
    }
    Ok(lists
        .iter()
        .zip(choices)
        .map(|(list, &row)| draw_token(list, row))
        .collect())
}

/// `ring_argmax` for one row that also gives how sure the largest logit is: its share of the softmax over the whole vocabulary, `1 / sum(exp(logit - largest))`. Every node sends its share's (largest, token, sum of
/// exp(logit - largest)) and the pairs of nodes merge them as the butterfly goes; an addition does not depend on the order of its two terms, so both sides of a step get the same bits and every node ends with the same
/// token and certainty. The sum is an exponential a logit of the node's share (about 40 us on 15,500 logits). `extra` rides in the same message and comes back SUMMED over the nodes: a number node 0 means to give to
/// all (the others pass 0), exactly, as adding a zero changes nothing.
pub(crate) fn ring_argmax_certain<E: Exchange>(
    slice: &[f32],
    (first, len): (usize, usize),
    (me, nodes): (usize, usize),
    extra: f32,
    link: &mut E,
) -> Result<(u32, f32, f32)> {
    let row = &slice[..len];
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    let top = row[best];
    let sum: f32 = row.iter().map(|v| (v - top).exp()).sum();
    let mut have = [top, (first + best) as f32, sum, extra];
    let mut received = [0_f32; 4];
    let mut step = 1;
    while step < nodes {
        link.swap(me ^ step, &have, &mut received)?;
        let ((v, t, s), (ov, ot, os)) = (
            (have[0], have[1], have[2]),
            (received[0], received[1], received[2]),
        );
        let given = have[3] + received[3];
        let larger = v.max(ov);
        let merged = s * (v - larger).exp() + os * (ov - larger).exp();
        let (nv, nt) = if ov > v || (ov == v && ot < t) {
            (ov, ot)
        } else {
            (v, t)
        };
        have = [nv, nt, merged, given];
        step <<= 1;
    }
    Ok((have[1] as u32, 1. / have[2], have[3]))
}

/// `ring_argmax_certain` of several rows (`slice`: `rows` rows of this node's share of the logits) in one message a step: the token and the certainty of each, the same bits as one row at a time.
pub(crate) fn ring_argmax_certain_rows<E: Exchange>(
    slice: &[f32],
    rows: usize,
    (first, len): (usize, usize),
    (me, nodes): (usize, usize),
    link: &mut E,
) -> Result<Vec<(u32, f32)>> {
    // of every row: (largest, token, sum of exp(logit - largest))
    let mut have: Vec<[f32; 3]> = slice
        .chunks_exact(len)
        .take(rows)
        .map(|row| {
            let best = (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best });
            let top = row[best];
            [
                top,
                (first + best) as f32,
                row.iter().map(|v| (v - top).exp()).sum(),
            ]
        })
        .collect();
    let mut received = vec![[0_f32; 3]; have.len()];
    let mut step = 1;
    while step < nodes {
        link.swap(me ^ step, have.as_flattened(), received.as_flattened_mut())?;
        for (mine, &[ov, ot, os]) in have.iter_mut().zip(&received) {
            let [v, t, s] = *mine;
            let larger = v.max(ov);
            let merged = s * (v - larger).exp() + os * (ov - larger).exp();
            let (nv, nt) = if ov > v || (ov == v && ot < t) {
                (ov, ot)
            } else {
                (v, t)
            };
            *mine = [nv, nt, merged];
        }
        step <<= 1;
    }
    Ok(have
        .iter()
        .map(|&[_, token, sum]| (token as u32, 1. / sum))
        .collect())
}

/// This node's heads of a grouped-query causal attention layer over the `rows` rows `x` (the next positions): the partial `o_proj` of its heads' context into `out`. No position encoding. The heads that read one key/value head
/// go through the cache together on the engine's group kernel (`attend_group`, PERF-161: pieces of 8, 4 and 2 heads, the rows of a chunk together for pieces of 2 and 4; the bits of the exact reference); a head left alone takes
/// the plain loop, and a head width the kernel does not take (not a multiple of 16) takes it for all.
#[allow(clippy::too_many_arguments)]
fn attention(
    cfg: &NemotronConfig,
    s: &Shape,
    norm: &[f32],
    w: [&Matrix; 4],
    keys: &mut Vec<f32>,
    values: &mut Vec<f32>,
    x: &[f32],
    rows: usize,
    threads: usize,
    out: &mut [f32],
) -> Result<()> {
    let (h, hd) = (cfg.hidden, cfg.attention_head_dim);
    let (qn, kvn) = (s.q_count * hd, s.kv_count * hd);
    let group_size = cfg.attention_heads / cfg.kv_heads;
    let mut normed = vec![0_f32; rows * h];
    for r in 0..rows {
        rms_norm(
            &x[r * h..(r + 1) * h],
            norm,
            &mut normed[r * h..(r + 1) * h],
        );
    }
    let q = w[0].project_rows(h, qn, &normed, rows, threads)?;
    let k = w[1].project_rows(h, kvn, &normed, rows, threads)?;
    let v = w[2].project_rows(h, kvn, &normed, rows, threads)?;
    // every row's key and value go into the cache first: row `t` of the pass reads the positions up to its own
    let base = keys.len() / kvn;
    for r in 0..rows {
        keys.extend_from_slice(&k[r * kvn..(r + 1) * kvn]);
        values.extend_from_slice(&v[r * kvn..(r + 1) * kvn]);
    }
    let (keys, values) = (&*keys, &*values);
    let kernel = hd.is_multiple_of(16);
    let mut context = vec![0_f32; rows * qn];
    for kvi in 0..s.kv_count {
        // this node's heads that read key/value head `kvi` are consecutive
        let reads = |head: usize| (s.q_first + head) / group_size - s.kv_first == kvi;
        let lo = (0..s.q_count).find(|&head| reads(head)).unwrap_or(0);
        let hi = (lo..s.q_count)
            .take_while(|&head| reads(head))
            .last()
            .map_or(lo, |l| l + 1);
        let key = |p: usize| &keys[p * kvn + kvi * hd..p * kvn + (kvi + 1) * hd];
        let value = |p: usize| &values[p * kvn + kvi * hd..p * kvn + (kvi + 1) * hd];
        let mut scratch = if kernel {
            Some(Scratch::new_rows(base + rows, hd, hi - lo, rows)?)
        } else {
            None
        };
        let mut at = lo;
        while at < hi {
            let width = if kernel { piece(hi - at) } else { 1 };
            if width == 1 {
                for r in 0..rows {
                    let qh = &q[r * qn + at * hd..r * qn + (at + 1) * hd];
                    attend_head_plain(
                        qh,
                        hd,
                        base + r + 1,
                        &key,
                        &value,
                        &mut context[r * qn + at * hd..r * qn + (at + 1) * hd],
                    );
                }
                at += 1;
                continue;
            }
            // the piece's queries gathered row after row, its context scattered back
            let mut gathered = vec![0_f32; rows * width * hd];
            for r in 0..rows {
                gathered[r * width * hd..(r + 1) * width * hd]
                    .copy_from_slice(&q[r * qn + at * hd..r * qn + (at + width) * hd]);
            }
            let mut piece_out = vec![0_f32; rows * width * hd];
            let scratch = scratch
                .as_mut()
                .ok_or(EngineError::InvalidConfig("no scratch"))?;
            match width {
                8 => run_piece::<8>(
                    &gathered,
                    &mut piece_out,
                    rows,
                    hd,
                    base,
                    &key,
                    &value,
                    scratch,
                )?,
                4 => run_piece::<4>(
                    &gathered,
                    &mut piece_out,
                    rows,
                    hd,
                    base,
                    &key,
                    &value,
                    scratch,
                )?,
                _ => run_piece::<2>(
                    &gathered,
                    &mut piece_out,
                    rows,
                    hd,
                    base,
                    &key,
                    &value,
                    scratch,
                )?,
            }
            for r in 0..rows {
                context[r * qn + at * hd..r * qn + (at + width) * hd]
                    .copy_from_slice(&piece_out[r * width * hd..(r + 1) * width * hd]);
            }
            at += width;
        }
    }
    let result = w[3].project_rows(qn, h, &context, rows, threads)?;
    out.copy_from_slice(&result);
    Ok(())
}

/// One head over the `count` positions `0..count` (the plain float32 loop of the model's definition).
fn attend_head_plain<'a>(
    qh: &[f32],
    hd: usize,
    count: usize,
    key: &impl Fn(usize) -> &'a [f32],
    value: &impl Fn(usize) -> &'a [f32],
    out: &mut [f32],
) {
    let scale = 1. / (hd as f32).sqrt();
    let mut scores = vec![0_f32; count];
    let mut top = f32::NEG_INFINITY;
    for (t, score) in scores.iter_mut().enumerate() {
        let kt = key(t);
        let mut dot = 0_f32;
        for j in 0..hd {
            dot += qh[j] * kt[j];
        }
        *score = dot * scale;
        top = top.max(*score);
    }
    let mut sum = 0_f32;
    for p in scores.iter_mut() {
        *p = (*p - top).exp();
        sum += *p;
    }
    out.fill(0.);
    for (t, p) in scores.iter().enumerate() {
        let weight = p / sum;
        let vt = value(t);
        for j in 0..hd {
            out[j] += weight * vt[j];
        }
    }
}

/// A piece of `GH` heads that read one key/value head, over the `rows` rows of a pass that begins after `base` cached positions: `queries` and `out` hold `rows` rows of `GH * hd` values.
#[allow(clippy::too_many_arguments)]
fn run_piece<'a, const GH: usize>(
    queries: &[f32],
    out: &mut [f32],
    rows: usize,
    hd: usize,
    base: usize,
    key: &impl Fn(usize) -> &'a [f32],
    value: &impl Fn(usize) -> &'a [f32],
    scratch: &mut Scratch,
) -> Result<()> {
    let row = GH * hd;
    if rows_pay(GH, rows) {
        let mut r0 = 0;
        while r0 < rows {
            let rb = ROWS_TOGETHER.min(rows - r0);
            attend_group_rows::<GH>(
                &queries[r0 * row..(r0 + rb) * row],
                rb,
                hd,
                base + r0,
                key,
                value,
                scratch,
                &mut out[r0 * row..(r0 + rb) * row],
            )?;
            r0 += rb;
        }
    } else {
        for r in 0..rows {
            attend_group::<GH>(
                &queries[r * row..(r + 1) * row],
                hd,
                base + r,
                key,
                value,
                scratch,
                &mut out[r * row..(r + 1) * row],
            )?;
        }
    }
    Ok(())
}

/// This node's slices of a mixture-of-experts layer over the `rows` rows `x`: the router (replicated) scores the normed rows with a sigmoid, the `top_k` experts with the largest score plus the expert's bias run, their
/// outputs are weighed by their own scores (normalised, times the scale) and the shared expert's slice is added. `out` is the node's partial.
#[allow(clippy::too_many_arguments)]
fn moe(
    cfg: &NemotronConfig,
    norm: &[f32],
    router: &[f32],
    router_bias: &[f32],
    slices: &[Relu2Expert],
    shared: &Relu2Expert,
    x: &[f32],
    rows: usize,
    (expert_threads, skip, parallel): (usize, bool, usize),
    out: &mut [f32],
) -> Result<()> {
    let (h, e, k) = (cfg.hidden, cfg.experts, cfg.top_k);
    let mut laps = Laps::start();
    let mut normed = vec![0_f32; rows * h];
    for r in 0..rows {
        rms_norm(
            &x[r * h..(r + 1) * h],
            norm,
            &mut normed[r * h..(r + 1) * h],
        );
    }
    laps.lap(0);
    // the experts of every row and their weights: identical on every node, as `normed` is
    let mut picks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(rows);
    let all_logits = router_logits_rows(router, &normed, rows, h, e);
    laps.lap(1);
    for r in 0..rows {
        let logits = &all_logits[r];
        let scores: Vec<f32> = logits.iter().map(|l| 1. / (1. + (-l).exp())).collect();
        let order = top_experts(&scores, router_bias, k);
        let mut weights: Vec<f32> = order[..k].iter().map(|&i| scores[i]).collect();
        if cfg.norm_topk_prob {
            let total = weights.iter().sum::<f32>() + 1e-20;
            weights.iter_mut().for_each(|w| *w /= total);
        }
        picks.push(
            order[..k]
                .iter()
                .zip(&weights)
                .map(|(&i, w)| (i, w * cfg.routed_scale))
                .collect(),
        );
    }
    laps.lap(2);
    let integer = shared.has_int_up() || slices.iter().any(|e| e.has_int_up());
    let inputs: Vec<IntInput> = if integer {
        (0..rows)
            .map(|r| IntInput::of(&normed[r * h..(r + 1) * h]))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    laps.lap(3);
    // from two rows on: with one row the hand-off to the workers costs more than the second thread saves (a layer's experts 0.25 ms on the laptop against 0.30 to 0.40 on two threads; 4 rows 1.1 against 0.76, 8 rows 2.2 against 1.5)
    if parallel >= 2 && integer && rows >= 2 {
        let done = moe_parallel(slices, shared, inputs, &picks, h, rows, skip, parallel, out);
        laps.lap(5);
        return done;
    }
    // the shared expert's slice first (it writes `out`), then the routed slices of the experts the rows chose, each row's output weighed by its own score
    if shared.has_int_up() {
        let all: Vec<&IntInput> = inputs.iter().collect();
        shared.forward_int(&all, skip, expert_threads, out)?;
    } else {
        shared.forward(&normed, rows, skip, expert_threads, out)?;
    }
    laps.lap(4);
    let mut distinct: Vec<usize> = picks.iter().flatten().map(|&(i, _)| i).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let (mut sel, mut xs, mut o): (Vec<(usize, f32)>, Vec<f32>, Vec<f32>) =
        (Vec::new(), Vec::new(), Vec::new());
    for i in distinct {
        sel.clear();
        for r in 0..rows {
            if let Some(&(_, w)) = picks[r].iter().find(|&&(ex, _)| ex == i) {
                sel.push((r, w));
            }
        }
        o.clear();
        o.resize(sel.len() * h, 0.0);
        let expert = &slices[i];
        if expert.has_int_up() {
            let chosen: Vec<&IntInput> = sel.iter().map(|&(r, _)| &inputs[r]).collect();
            expert.forward_int(&chosen, skip, expert_threads, &mut o)?;
        } else {
            xs.clear();
            for &(r, _) in &sel {
                xs.extend_from_slice(&normed[r * h..(r + 1) * h]);
            }
            expert.forward(&xs, sel.len(), skip, expert_threads, &mut o)?;
        }
        for (j, &(r, w)) in sel.iter().enumerate() {
            for (y, v) in out[r * h..(r + 1) * h]
                .iter_mut()
                .zip(&o[j * h..(j + 1) * h])
            {
                *y += w * v;
            }
        }
    }
    laps.lap(5);
    Ok(())
}

/// The experts of a layer on several threads (PERF-223), for the integer experts: one task for the shared expert (all the rows) and one for each distinct routed expert (the rows that chose it), run on the node's thread and the
/// parked workers (`pool::run_stealing`, the shared expert first: it is the biggest), each into a buffer of its own; then the node's thread writes the shared expert's output into `out` and adds each routed expert's, weighed by
/// the rows' scores, in the ascending order of the experts: exactly what the one-thread loop does, so the bits are the same.
#[allow(clippy::too_many_arguments)]
fn moe_parallel(
    slices: &[Relu2Expert],
    shared: &Relu2Expert,
    inputs: Vec<IntInput>,
    picks: &[Vec<(usize, f32)>],
    h: usize,
    rows: usize,
    skip: bool,
    parallel: usize,
    out: &mut [f32],
) -> Result<()> {
    let mut distinct: Vec<usize> = picks.iter().flatten().map(|&(i, _)| i).collect();
    distinct.sort_unstable();
    distinct.dedup();
    // task 0: the shared expert over every row; tasks 1..: the routed experts, each with the rows that chose it (`routed` keeps those rows and their weights here, for the sums afterwards)
    let mut jobs: Vec<(Relu2Expert, Vec<usize>)> = Vec::with_capacity(1 + distinct.len());
    jobs.push((shared.clone(), (0..rows).collect()));
    let mut routed: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(distinct.len());
    for &i in &distinct {
        let (mut chosen, mut w) = (Vec::new(), Vec::new());
        for r in 0..rows {
            if let Some(&(_, weight)) = picks[r].iter().find(|&&(ex, _)| ex == i) {
                chosen.push(r);
                w.push(weight);
            }
        }
        jobs.push((slices[i].clone(), chosen.clone()));
        routed.push((chosen, w));
    }
    let count = jobs.len();
    let parallel = parallel.min(count);
    let per = count.div_ceil(parallel);
    let (inputs, jobs) = (std::sync::Arc::new(inputs), std::sync::Arc::new(jobs));
    let results = crate::pool::run_stealing(
        parallel,
        per,
        std::sync::Arc::new(move |c: usize| -> Result<Vec<f32>> {
            let Some((expert, chosen)) = jobs.get(c) else {
                return Ok(Vec::new());
            };
            let refs: Vec<&IntInput> = chosen.iter().map(|&r| &inputs[r]).collect();
            let mut o = vec![0_f32; chosen.len() * h];
            expert.forward_int(&refs, skip, 1, &mut o)?;
            Ok(o)
        }),
    );
    let mut results = results.into_iter();
    // the shared expert's output is `out` (`forward_int` overwrites its output), then the routed experts' in the ascending order of the experts, as the loop on one thread does
    out.copy_from_slice(
        &results
            .next()
            .ok_or(EngineError::InvalidConfig("the experts' tasks"))??,
    );
    for (o, (chosen, w)) in results.zip(&routed) {
        let o = o?;
        for (j, (&r, &weight)) in chosen.iter().zip(w).enumerate() {
            for (y, v) in out[r * h..(r + 1) * h]
                .iter_mut()
                .zip(&o[j * h..(j + 1) * h])
            {
                *y += weight * v;
            }
        }
    }
    Ok(())
}

/// The links of one node of an in-process ring over channels: a sender to and a receiver from every other node (a ring of threads in one process, for tests and for the compute of a ring on one machine).
pub struct ChannelLinks {
    to: Vec<Option<Sender<Vec<f32>>>>,
    from: Vec<Option<Receiver<Vec<f32>>>>,
    /// 2, the plain butterfly, or 4, groups of four (`set_radix`).
    radix: usize,
    /// The longest message, bytes, that goes by `radix`: a longer one goes by the butterfly (`set_radix_up_to`).
    radix_up_to: usize,
    /// Long sums halved (`set_halving`).
    halve: bool,
    /// Sums in flight together (`set_overlapping`).
    overlap: bool,
    /// The most messages a link takes unacknowledged (`set_in_flight`).
    in_flight: usize,
    /// Every sum that can be cut among the nodes scattered (`set_scatter`).
    scatter: bool,
    /// What arrived of a message in pieces, a partner each.
    pieces_in: Vec<std::collections::VecDeque<u8>>,
}

impl ChannelLinks {
    /// The sums in groups of four (4) instead of the butterfly (2, the default), for EVERY message: the rounding of a rounding wire is then that of the groups (`mesh_engine::allreduce`; a network sends only short
    /// messages that way). Every node of the ring must be told the same.
    pub fn set_radix(&mut self, radix: usize) {
        self.radix = radix;
    }

    /// Only messages of at most `bytes` bytes go as `set_radix` says, longer ones by the butterfly, as on a network where only short messages go by groups of four. Every node of the ring must be told the same.
    pub fn set_radix_up_to(&mut self, bytes: usize) {
        self.radix_up_to = bytes;
    }

    /// Every sum of a wire that packs that can be cut among the nodes scattered (`allreduce::sum_scattered`): the rounding of sums by shares on every sum, for the quality check. Every node of the ring must be told
    /// the same.
    pub fn set_scatter(&mut self, on: bool) {
        self.scatter = on;
    }

    /// Whether sums may be in flight together (`overlapped`: the same bits); on unless turned off.
    pub fn set_overlapping(&mut self, on: bool) {
        self.overlap = on;
    }

    /// What `Exchange::in_flight` says, as a network's links with a window of this many messages would; unlimited unless told. Every node of the ring must be told the same.
    pub fn set_in_flight(&mut self, messages: usize) {
        self.in_flight = messages;
    }

    /// Whether a sum that can go halved does (`allreduce::butterfly_halved`: the same bits).
    pub fn set_halving(&mut self, on: bool) {
        self.halve = on;
    }
}

impl Exchange for ChannelLinks {
    fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let tx = self.to[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link to the partner"))?;
        tx.send(send.to_vec())
            .map_err(|_| EngineError::InvalidConfig("the partner left the ring"))?;
        let got = self.from[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link from the partner"))?
            .recv()
            .map_err(|_| EngineError::InvalidConfig("the partner left the ring"))?;
        check_len(recv.len(), got.len())?;
        recv.copy_from_slice(&got);
        Ok(())
    }

    fn radix_for(&self, bytes: usize) -> usize {
        if bytes <= self.radix_up_to {
            self.radix
        } else {
            2
        }
    }

    fn scatters(&self, _bytes: usize) -> bool {
        self.scatter
    }

    fn halves(&self, _bytes: usize) -> bool {
        self.halve
    }

    fn swap_packed(&mut self, partner: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
        crate::allreduce::swap_bytes_as_floats(self, partner, send, recv)
    }

    fn overlaps(&self, _bytes: usize) -> bool {
        self.overlap
    }

    fn in_flight(&self, _bytes: usize) -> usize {
        self.in_flight
    }

    // a message in pieces travels as its length and then its bytes, one a value
    fn send_piece(&mut self, partner: usize, bytes: &[u8]) -> Result<()> {
        let tx = self.to[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link to the partner"))?;
        tx.send(bytes.iter().map(|&b| f32::from(b)).collect())
            .map_err(|_| EngineError::InvalidConfig("the partner left the ring"))
    }

    fn recv_piece(&mut self, partner: usize, bytes: &mut [u8]) -> Result<()> {
        let rx = self.from[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link from the partner"))?;
        let waiting = &mut self.pieces_in[partner];
        while waiting.len() < bytes.len() {
            let message = rx
                .recv()
                .map_err(|_| EngineError::InvalidConfig("the partner left the ring"))?;
            waiting.extend(message.iter().map(|&v| v as u8));
        }
        bytes
            .iter_mut()
            .for_each(|b| *b = waiting.pop_front().expect("enough has arrived"));
        Ok(())
    }

    fn poll_datagram(&mut self, partner: usize) -> Result<Option<Vec<u8>>> {
        let rx = self.from[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link from the partner"))?;
        match rx.try_recv() {
            Ok(message) => Ok(Some(message.iter().map(|&v| v as u8).collect())),
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
            Err(_) => Err(EngineError::InvalidConfig("the partner left the ring")),
        }
    }

    fn poll_piece(&mut self, partner: usize, bytes: &mut [u8], filled: &mut usize) -> Result<bool> {
        let rx = self.from[partner]
            .as_ref()
            .ok_or(EngineError::InvalidConfig("no link from the partner"))?;
        let waiting = &mut self.pieces_in[partner];
        while waiting.len() < bytes.len() - *filled {
            match rx.try_recv() {
                Ok(message) => waiting.extend(message.iter().map(|&v| v as u8)),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(_) => return Err(EngineError::InvalidConfig("the partner left the ring")),
            }
        }
        while *filled < bytes.len()
            && let Some(b) = waiting.pop_front()
        {
            bytes[*filled] = b;
            *filled += 1;
        }
        Ok(*filled == bytes.len())
    }
}

/// The channel links of an in-process ring of `n` nodes.
pub fn channel_links(n: usize) -> Vec<ChannelLinks> {
    let mut links: Vec<ChannelLinks> = (0..n)
        .map(|_| ChannelLinks {
            to: (0..n).map(|_| None).collect(),
            from: (0..n).map(|_| None).collect(),
            radix: 2,
            radix_up_to: usize::MAX,
            halve: false,
            overlap: true,
            in_flight: usize::MAX,
            scatter: false,
            pieces_in: (0..n).map(|_| std::collections::VecDeque::new()).collect(),
        })
        .collect();
    for a in 0..n {
        for b in 0..n {
            if a != b {
                let (tx, rx) = channel();
                links[a].to[b] = Some(tx);
                links[b].from[a] = Some(rx);
            }
        }
    }
    links
}

/// One pass of `ids` through a ring of `nodes` run as threads of this process over channels: the logits of every row, the nodes' slices put one after the other (`ids.len() * vocab` values, a row's logits in token order).
pub fn forward_in_threads(nodes: &mut [RingNode], ids: &[u32], wire: Wire) -> Result<Vec<f32>> {
    let n = nodes.len();
    let (rows, vocab) = (ids.len(), nodes.first().map_or(0, |n| n.cfg.vocab));
    let slices: Vec<Result<Vec<f32>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| scope.spawn(move || node.forward(ids, &mut link, wire)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    });
    let mut logits = vec![0_f32; rows * vocab];
    for (node, slice) in nodes.iter().zip(slices) {
        let slice = slice?;
        let (first, len) = node.vocab_slice();
        for r in 0..rows {
            logits[r * vocab + first..r * vocab + first + len]
                .copy_from_slice(&slice[r * len..(r + 1) * len]);
        }
    }
    Ok(logits)
}

/// The greedy continuation of `prompt` by `tokens` tokens through a ring run as threads of this process over channels (the sequence starts over from the prompt).
pub fn generate_in_threads(
    nodes: &mut [RingNode],
    prompt: &[u32],
    tokens: usize,
    wire: Wire,
) -> Result<Vec<u32>> {
    let n = nodes.len();
    for node in nodes.iter_mut() {
        node.reset();
    }
    if tokens == 0 {
        return Ok(Vec::new());
    }
    let results: Vec<Result<Vec<u32>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                scope.spawn(move || -> Result<Vec<u32>> {
                    let mut out = Vec::with_capacity(tokens);
                    let mut next = vec![node.next_token_after(prompt, &mut link, wire, None)?];
                    loop {
                        let token = *next.last().ok_or(EngineError::InvalidConfig("no token"))?;
                        out.push(token);
                        if out.len() == tokens {
                            return Ok(out);
                        }
                        next = node.next_tokens(&[token], &mut link, wire)?;
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    });
    let mut all = results.into_iter().collect::<Result<Vec<_>>>()?;
    let first = all.swap_remove(0);
    if all.iter().any(|other| *other != first) {
        return Err(EngineError::InvalidConfig(
            "the nodes of the ring disagree on the tokens",
        ));
    }
    Ok(first)
}

/// The greedy continuation of `prompt` by `tokens` tokens through a ring run as threads of this process, with the DRAFT LAYER's guesses of `depth` tokens a step (`RingNode::mtp_speculative_step`). Returns the tokens, the number of
/// passes, the guesses made and the guesses accepted. The tokens are the greedy ones whatever the draft layer says.
pub fn generate_mtp_in_threads(
    nodes: &mut [RingNode],
    prompt: &[u32],
    tokens: usize,
    wire: Wire,
    depth: usize,
) -> Result<(Vec<u32>, usize, usize, usize)> {
    let n = nodes.len();
    for node in nodes.iter_mut() {
        node.reset();
        node.set_speculative(false);
    }
    if tokens == 0 {
        return Ok((Vec::new(), 0, 0, 0));
    }
    type Run = Result<(Vec<u32>, usize, usize, usize)>;
    let results: Vec<Run> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                scope.spawn(move || -> Run {
                    let first = node.next_token_after(prompt, &mut link, wire, None)?;
                    node.set_speculative(true);
                    // the prompt's rows go into the draft layer: the next token of every position (the prompt's own, then the first the model made) with the hidden states of the prefill
                    let mut committed: Vec<u32> = prompt[1..].to_vec();
                    committed.push(first);
                    let mut drafts = node.mtp_draft(&committed, &mut link, wire, depth)?;
                    let mut out = vec![first];
                    let (mut passes, mut drafted, mut accepted_total) = (0, 0, 0);
                    while out.len() < tokens {
                        let last = *out.last().ok_or(EngineError::InvalidConfig("no token"))?;
                        drafted += drafts.len();
                        let (new, accepted, next) =
                            node.mtp_speculative_step(last, &drafts, &mut link, wire, None, depth)?;
                        accepted_total += accepted;
                        out.extend_from_slice(&new);
                        drafts = next;
                        passes += 1;
                    }
                    out.truncate(tokens);
                    Ok((out, passes, drafted, accepted_total))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    });
    let mut all = results.into_iter().collect::<Result<Vec<_>>>()?;
    let first = all.swap_remove(0);
    if all.iter().any(|other| *other != first) {
        return Err(EngineError::InvalidConfig(
            "the nodes of the ring disagree on the tokens",
        ));
    }
    Ok(first)
}

/// The greedy continuation of `prompt` by `tokens` tokens through a ring run as threads of this process, with GUESSES: at every step `plan(step, context)` says which tokens to try after the context's last token (the same
/// function on every node, as the drafter of a ring is); the passes carry the last token and the guesses, the wrong guesses are taken back. Returns the tokens and the number of passes. The tokens are the greedy ones
/// whatever the guesses are.
pub fn generate_speculative_in_threads(
    nodes: &mut [RingNode],
    prompt: &[u32],
    tokens: usize,
    wire: Wire,
    plan: &(dyn Fn(usize, &[u32]) -> Vec<u32> + Sync),
) -> Result<(Vec<u32>, usize)> {
    let n = nodes.len();
    for node in nodes.iter_mut() {
        node.reset();
        node.set_speculative(true);
    }
    if tokens == 0 {
        return Ok((Vec::new(), 0));
    }
    let results: Vec<Result<(Vec<u32>, usize)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                scope.spawn(move || -> Result<(Vec<u32>, usize)> {
                    let mut context = prompt.to_vec();
                    let mut out = vec![node.next_token_after(prompt, &mut link, wire, None)?];
                    context.push(out[0]);
                    let (mut step, mut passes) = (0, 0);
                    while out.len() < tokens {
                        let last = *context
                            .last()
                            .ok_or(EngineError::InvalidConfig("no token"))?;
                        let drafts = plan(step, &context);
                        let (new, _) =
                            node.speculative_step(last, &drafts, &mut link, wire, None)?;
                        context.extend_from_slice(&new);
                        out.extend_from_slice(&new);
                        step += 1;
                        passes += 1;
                    }
                    out.truncate(tokens);
                    Ok((out, passes))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    });
    let mut all = results.into_iter().collect::<Result<Vec<_>>>()?;
    let first = all.swap_remove(0);
    if all.iter().any(|other| *other != first) {
        return Err(EngineError::InvalidConfig(
            "the nodes of the ring disagree on the tokens",
        ));
    }
    Ok(first)
}

#[cfg(test)]
mod certainty_tests {
    use super::{channel_links, ring_argmax, ring_argmax_certain};

    /// The token is the largest logit's (the lowest index of equal ones) and the certainty its share of the softmax over all the logits, the same bits on every node, for rings of 1 to 16 nodes and logits that are spread,
    /// peaked, or all alike.
    #[test]
    fn the_argmax_with_certainty_gives_the_token_and_the_softmax_share_on_every_node() {
        let mut state = 7_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for nodes in [1_usize, 2, 4, 8, 16] {
            let per = 37;
            for case in 0..6 {
                let logits: Vec<f32> = (0..nodes * per)
                    .map(|i| match case {
                        0 => next() as f32 / u32::MAX as f32 * 8. - 4.,
                        1 => {
                            (if i == 5 * per / 2 { 30. } else { 0. })
                                + next() as f32 / u32::MAX as f32
                        }
                        2 => 1.5,
                        3 => ((next() % 5) as f32) * 0.5,
                        4 => next() as f32 / u32::MAX as f32 * 40. - 20.,
                        _ => -((next() % 100) as f32),
                    })
                    .collect();
                let top = logits.iter().copied().fold(f32::MIN, f32::max);
                let first_best = logits.iter().position(|&v| v == top).unwrap();
                let share = 1.
                    / logits
                        .iter()
                        .map(|&v| f64::from(v - top).exp())
                        .sum::<f64>();
                let got: Vec<(u32, f32)> = std::thread::scope(|scope| {
                    let handles: Vec<_> = channel_links(nodes)
                        .into_iter()
                        .enumerate()
                        .map(|(me, mut link)| {
                            let shard = &logits[me * per..(me + 1) * per];
                            scope.spawn(move || {
                                let plain =
                                    ring_argmax(shard, 1, (me * per, per), (me, nodes), &mut link)
                                        .unwrap()[0];
                                let certain = ring_argmax_certain(
                                    shard,
                                    (me * per, per),
                                    (me, nodes),
                                    if me == 0 { 0.625 } else { 0. },
                                    &mut link,
                                )
                                .unwrap();
                                assert_eq!(plain, certain.0, "the token is the argmax's");
                                assert_eq!(
                                    certain.2, 0.625,
                                    "node 0's number comes back to every node as it was"
                                );
                                (certain.0, certain.1)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                assert!(
                    got.iter().all(
                        |&(t, c)| t as usize == first_best && c.to_bits() == got[0].1.to_bits()
                    ),
                    "{nodes} nodes, case {case}: {got:?} against token {first_best}"
                );
                assert!(
                    (f64::from(got[0].1) - share).abs() <= 1e-5 * share + 1e-9,
                    "{nodes} nodes, case {case}: {} against {share}",
                    got[0].1
                );
            }
        }
    }
}

#[cfg(test)]
mod choose_tests {
    use super::{channel_links, ring_argmax, ring_choose};
    use crate::choice::{Choice, RowChoice, draw_token, keep_best};

    fn numbers(seed: u64) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        }
    }

    /// Every node draws the token the draw gives from the k likeliest of the whole vocabulary (`keep_best` over every logit), for rings of 1 to 8 nodes, logits that are spread, few and
    /// equal, all alike or partly minus infinity, and rows that draw differently or not at all in the same call.
    #[test]
    fn every_node_draws_what_the_whole_vocabulary_gives() {
        let mut next = numbers(11);
        let choices = [
            RowChoice {
                choice: Choice::draw(0.6, 20, 0.95, 7).unwrap(),
                position: 100,
            },
            RowChoice {
                choice: Choice::draw(1.0, 5, 1.0, 9).unwrap(),
                position: 3,
            },
            RowChoice::greedy(),
            RowChoice {
                choice: Choice::draw(2.0, 64, 0.5, 1).unwrap(),
                position: 77,
            },
        ];
        let rows = choices.len();
        for nodes in [1_usize, 2, 4, 8] {
            let per = 53;
            let vocab = nodes * per;
            for case in 0..5 {
                for turn in 0..4_u64 {
                    let choices: Vec<RowChoice> = choices
                        .iter()
                        .map(|c| RowChoice {
                            position: c.position + turn,
                            ..*c
                        })
                        .collect();
                    let whole: Vec<f32> = (0..rows * vocab)
                        .map(|_| match case {
                            0 => next() as f32 / u32::MAX as f32 * 8. - 4.,
                            1 => (next() % 4) as f32 * 0.5,
                            2 => 1.5,
                            3 => -((next() % 100) as f32) / 7.,
                            _ if next().is_multiple_of(3) => f32::NEG_INFINITY,
                            _ => next() as f32 / u32::MAX as f32 * 3.,
                        })
                        .collect();
                    let want: Vec<u32> = (0..rows)
                        .map(|r| {
                            let mut best = Vec::new();
                            for (t, &v) in whole[r * vocab..(r + 1) * vocab].iter().enumerate() {
                                keep_best(&mut best, 64, v, t as u32);
                            }
                            draw_token(&best, choices[r])
                        })
                        .collect();
                    let got: Vec<Vec<u32>> = std::thread::scope(|scope| {
                        let handles: Vec<_> = channel_links(nodes)
                            .into_iter()
                            .enumerate()
                            .map(|(me, mut link)| {
                                let shard: Vec<f32> = (0..rows)
                                    .flat_map(|r| {
                                        whole[r * vocab + me * per..r * vocab + (me + 1) * per]
                                            .to_vec()
                                    })
                                    .collect();
                                let choices = &choices;
                                scope.spawn(move || {
                                    ring_choose(
                                        &shard,
                                        rows,
                                        (me * per, per),
                                        (me, nodes),
                                        choices,
                                        &mut link,
                                    )
                                    .unwrap()
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    assert!(
                        got.iter().all(|g| *g == want),
                        "{nodes} nodes, case {case}, turn {turn}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    /// What the choice's own work costs one node of four with the real vocabulary (62,080 logits a row): the draw against the largest logit alone (`ring_argmax`).
    /// One node, so no exchange; the logits are random and spread, so few after the first hundreds enter the list (as with a model's logits, where only a few
    /// tokens are likely). A laboratory measure (PERF-364): `cargo test --release -p mesh-engine --lib the_choice_costs -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn the_choice_costs() {
        const REPS: usize = 400;
        let len = 248_320 / 4;
        let mut next = numbers(5);
        let logits: Vec<f32> = (0..len)
            .map(|_| (0..4).map(|_| next() as f32 / u32::MAX as f32).sum::<f32>() * 6. - 12.)
            .collect();
        let draw = [RowChoice {
            choice: Choice::draw(0.6, 20, 0.95, 7).unwrap(),
            position: 9,
        }];
        let mut link = channel_links(1).pop().unwrap();
        let mut times: [Vec<f64>; 2] = Default::default();
        for round in 0..9 {
            for way in [round % 2, 1 - round % 2] {
                let logits = std::hint::black_box(&logits[..]);
                let start = std::time::Instant::now();
                for _ in 0..REPS {
                    std::hint::black_box(match way {
                        0 => ring_argmax(logits, 1, (0, len), (0, 1), &mut link).unwrap()[0],
                        _ => ring_choose(logits, 1, (0, len), (0, 1), &draw, &mut link).unwrap()[0],
                    });
                }
                times[way].push(start.elapsed().as_secs_f64() / REPS as f64 * 1e6);
            }
        }
        for (name, t) in ["the largest logit (ring_argmax)", "the draw (ring_choose)"]
            .iter()
            .zip(&mut times)
        {
            t.sort_by(f64::total_cmp);
            println!(
                "{name}: {:.1} us a row (median of 9 rounds of {REPS}; {:.1} to {:.1})",
                t[4], t[0], t[8]
            );
        }
    }
}

#[cfg(test)]
mod router_tests {
    use super::{router_logits, router_logits_rows, top_experts};

    /// The `k` best experts in order are the first `k` of sorting all of them with the same comparison (a score plus a bias, the lower index first among equal ones), whatever the scores: random ones, many ties, NaN, every `k`.
    #[test]
    fn the_k_best_experts_are_the_prefix_of_the_full_sort() {
        let mut state = 99_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for case in 0..400 {
            let e = [128_usize, 128, 7, 33, 1, 2][case % 6];
            let (scores, bias): (Vec<f32>, Vec<f32>) = (0..e)
                .map(|_| match case % 4 {
                    0 => (next() as f32 / u32::MAX as f32, (next() % 7) as f32 * 0.01),
                    1 => ((next() % 5) as f32 * 0.25, 0.0), // many equal scores
                    2 => (
                        if next() % 9 == 0 {
                            f32::NAN
                        } else {
                            (next() % 11) as f32 * 0.1
                        },
                        (next() % 3) as f32 * 0.1,
                    ),
                    _ => (0.5, 0.0), // all equal: the order is the index order
                })
                .unzip();
            let biased: Vec<f32> = scores.iter().zip(&bias).map(|(s, b)| s + b).collect();
            let mut full: Vec<usize> = (0..e).collect();
            full.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]).then(a.cmp(&b)));
            for k in [1_usize, 2, 6, 8, e.min(6), e] {
                if k > e {
                    continue;
                }
                let got = top_experts(&scores, &bias, k);
                assert_eq!(got.len(), e);
                assert_eq!(got[..k], full[..k], "case {case}, e {e}, k {k}");
            }
        }
    }

    fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * scale
            })
            .collect()
    }

    /// The router's logits are the same bits whichever way they are computed (the generic loop a row at a time, or the AVX2 two rows at a time where the CPU has it): the nodes choose the experts from them and must agree.
    #[test]
    fn the_router_logits_of_every_row_are_the_bits_of_the_generic_loop() {
        for (experts, h, rows) in [
            (128_usize, 2688_usize, 1_usize),
            (128, 2688, 2),
            (128, 2688, 3),
            (128, 2688, 4),
            (128, 2688, 5),
            (130, 2688, 3),
            (7, 100, 4),
            (4, 8, 2),
            (3, 16, 1),
            (9, 13, 5),
        ] {
            let router = noise(experts * h, 11 + experts as u64, 0.2);
            let normed = noise(rows * h, 5 + rows as u64, 8.0);
            let got = router_logits_rows(&router, &normed, rows, h, experts);
            assert_eq!(got.len(), rows);
            for r in 0..rows {
                let want = router_logits(&router, &normed[r * h..(r + 1) * h], h, experts);
                assert!(
                    want.iter()
                        .zip(&got[r])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "experts {experts} h {h} rows {rows}: row {r} differs"
                );
            }
        }
    }
}
