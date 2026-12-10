//! The Qwen3.5 / Qwen3.6 mixture-of-experts text model (`qwen3_5_moe`) in one process, as the reference's `modeling_qwen3_5_moe.py` computes it (ADR 0103, step 2): the tests compare it with that code's outputs on a
//! tiny random model (`docs/benchmarks/qwen36-tiny-reference.py`, `crates/mesh-model/tests/data/qwen36-tiny`).
//!
//! A layer is `h = h + mixer(norm(h))` and `h = h + experts(norm(h))`, the norms being `x / rms(x) * (1 + w)`. The mixer is either
//!  * a gated delta-net ("linear attention"): projections to q, k and v, a causal depthwise convolution over them and SiLU, then for every value head a state of `key_dim * value_dim` values that decays, is corrected towards
//!    the new value by the delta rule and is read by the query; the head's output is normalised (`w * x / rms(x)`), gated by SiLU of its own projection and the heads together go through the output matrix; or
//!  * full attention: causal, grouped keys and values, a norm per head on q and k, a rotary embedding on the first `rotary_dim` values of a head, and a sigmoid gate per head on what it read.
//!
//! The experts are SiLU-gated (`silu(gate x) * (up x)`, then down); the router's softmax is over all experts and the `top_k` largest are renormalised; a shared expert, weighed by its own sigmoid, is added.
//!
//! The state of a sequence is carried between calls (the convolution's last inputs, the delta-net's states, the attention's keys and values): reading a sequence in one call or in pieces gives the same bits.
//!
//! A layer is built as a node's SHARE of it (`ring`): the model in one process is the share of the only node of a ring of one, so both run the same code.

mod attention;
pub mod ring;

use crate::hybrid_owner::IntParts;
use crate::intmat::{IntInput, IntKernel, IntMatrix, bf16_round};
use crate::nemotron::{Matrix, check_len, project_words, widen};
use crate::nemotron_ring::top_experts;
use crate::rowkernels::{axpy_multi, has_avx2, project};
use crate::{EngineError, Result};
pub use attention::{Tally as AttentionTally, check_the_cache_kernel};
use std::sync::{Arc, Mutex};

/// What mixes the tokens in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    Linear,
    Full,
}

#[derive(Clone, Debug)]
pub struct Qwen36Config {
    pub vocab: usize,
    pub hidden: usize,
    pub blocks: Vec<Block>,
    /// Full attention: query heads, key/value heads, the width of a head, the values of a head that the rotary embedding turns and its base.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    /// Linear attention: key heads, value heads (each key head serves the same number of consecutive value heads), the width of one of each and the length of the convolution.
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    /// Experts: how many, how many a token takes, the neurons of one and of the shared expert.
    pub experts: usize,
    pub top_k: usize,
    pub width: usize,
    pub shared_width: usize,
    pub eps: f32,
}

impl Qwen36Config {
    pub fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }
    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }
    /// The channels of the convolution: q, then k, then v.
    pub fn conv_channels(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }
    /// The sizes checked against each other and against what the kernels need.
    pub fn validate(&self) -> Result<()> {
        let sizes = [
            self.vocab,
            self.hidden,
            self.blocks.len(),
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.key_heads,
            self.value_heads,
            self.key_dim,
            self.value_dim,
            self.conv_kernel,
            self.experts,
            self.top_k,
            self.width,
            self.shared_width,
        ];
        if sizes.contains(&0) {
            return Err(EngineError::InvalidConfig("a size of the model is zero"));
        }
        if !self.heads.is_multiple_of(self.kv_heads)
            || !self.value_heads.is_multiple_of(self.key_heads)
        {
            return Err(EngineError::InvalidConfig("the heads do not group evenly"));
        }
        if self.rotary_dim > self.head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidConfig(
                "the rotary embedding turns an even number of a head's values",
            ));
        }
        if !self.head_dim.is_multiple_of(8) {
            return Err(EngineError::InvalidConfig(
                "the width of an attention head is not a multiple of 8, which its kernel needs",
            ));
        }
        if !self.hidden.is_multiple_of(32) {
            return Err(EngineError::InvalidConfig(
                "the hidden width is not a multiple of 32, which the row kernels need",
            ));
        }
        if self.top_k > self.experts {
            return Err(EngineError::InvalidConfig(
                "more experts a token than experts",
            ));
        }
        Ok(())
    }
}

/// The weights of a delta-net layer: matrices as BF16 words, row-major `[output, input]`; the convolution as `[channel][tap]`, the oldest tap first.
pub struct LinearWeights {
    pub in_qkv: Vec<u16>,
    pub in_z: Vec<u16>,
    pub in_a: Vec<u16>,
    pub in_b: Vec<u16>,
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub out: Vec<u16>,
}

/// The weights of a full-attention layer. `q` gives, head after head, the query and then the gate of the head.
pub struct FullWeights {
    pub q: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub o: Vec<u16>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub enum MixerWeights {
    Linear(LinearWeights),
    Full(FullWeights),
}

/// The weights of the experts of a layer, in the checkpoint's layout: `gate_up` is `[expert][2 * width][hidden]` (the gate's rows first), `down` is `[expert][hidden][width]`.
pub struct ExpertsWeights {
    pub router: Vec<u16>,
    pub gate_up: Vec<u16>,
    pub down: Vec<u16>,
    pub shared_gate: Vec<u16>,
    pub shared_up: Vec<u16>,
    pub shared_down: Vec<u16>,
    pub shared_scalar: Vec<f32>,
}

pub struct Qwen36Layer {
    pub norm: Vec<f32>,
    pub mixer: MixerWeights,
    pub experts_norm: Vec<f32>,
    pub experts: ExpertsWeights,
}

pub struct Qwen36Weights {
    pub embed: Vec<u16>,
    pub layers: Vec<Qwen36Layer>,
    pub norm: Vec<f32>,
    pub head: Vec<u16>,
}

/// The weights of the model's own DRAFT HEAD (`mtp.*` of the checkpoint, PERF-280): one full-attention layer with its experts that, at every position, takes the NEXT token's embedding and the model's hidden state
/// there (after its final norm) and gives, through the model's output head, the token after that next one. Its drafts are only guesses: the model reads them and says what really follows.
pub struct Qwen36MtpWeights {
    /// The norms of the embedding and of the hidden state, before they are joined.
    pub embedding_norm: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    /// `hidden` rows of `2 * hidden` weights: the joined pair (the embedding first) back to the hidden size.
    pub join: Vec<u16>,
    /// The full-attention layer with its experts.
    pub layer: Qwen36Layer,
    /// The norm after the layer.
    pub norm: Vec<f32>,
}

/// The sizes of the draft head's layer: the model's, as one full-attention layer.
pub(crate) fn draft_config(cfg: &Qwen36Config) -> Qwen36Config {
    Qwen36Config {
        blocks: vec![Block::Full],
        ..cfg.clone()
    }
}

/// What node `me` of `nodes` holds of the draft head: its share of the layer; the joining matrix and the norms whole (every node has both of their inputs).
pub fn share_of_draft_head(
    cfg: &Qwen36Config,
    w: &Qwen36MtpWeights,
    me: usize,
    nodes: usize,
) -> Result<Qwen36MtpWeights> {
    Ok(Qwen36MtpWeights {
        embedding_norm: w.embedding_norm.clone(),
        hidden_norm: w.hidden_norm.clone(),
        join: w.join.clone(),
        layer: share_of_layer(&draft_config(cfg), 0, &w.layer, me, nodes)?,
        norm: w.norm.clone(),
    })
}

/// `share_of_draft_head` for a node of a split attention: its layer holds the queries and output columns of every node of its group.
pub fn share_of_draft_head_split(
    cfg: &Qwen36Config,
    w: &Qwen36MtpWeights,
    me: usize,
    nodes: usize,
) -> Result<Qwen36MtpWeights> {
    Ok(Qwen36MtpWeights {
        embedding_norm: w.embedding_norm.clone(),
        hidden_norm: w.hidden_norm.clone(),
        join: w.join.clone(),
        layer: share_of_layer_split(&draft_config(cfg), 0, &w.layer, me, nodes)?,
        norm: w.norm.clone(),
    })
}

/// The draft head ready to run. Its layer has keys and values of its own, one for every position it holds; `positions` counts the positions it has read or skipped (a long read is not read whole: `skip`), and `base` is
/// the first position it holds: the keys and values are those of positions `base..positions`, numbered from 0 inside the head (only distances count to it).
pub(crate) struct DraftHead {
    embedding_norm: Vec<f32>,
    hidden_norm: Vec<f32>,
    join: Matrix,
    layer: Layer,
    norm: Vec<f32>,
    positions: usize,
    base: usize,
    /// This node's share of `join` for rows read many at a time: the first output unit it computes, and the matrix of its rows (`Qwen36Node::add_draft_share`); `None` on a ring of one.
    join_part: Option<(usize, Matrix)>,
}

impl DraftHead {
    /// `cfg`: the sizes of the share the layer was cut to (the whole model's for a ring of one).
    fn build(cfg: &Qwen36Config, w: &Qwen36MtpWeights) -> Result<DraftHead> {
        DraftHead::with_layer(cfg, w, Layer::build(&draft_config(cfg), 0, &w.layer)?)
    }

    /// The head around `layer`, built from the same share (whole or of a split attention).
    fn with_layer(cfg: &Qwen36Config, w: &Qwen36MtpWeights, layer: Layer) -> Result<DraftHead> {
        let h = cfg.hidden;
        for norm in [&w.embedding_norm, &w.hidden_norm, &w.norm] {
            check_len(h, norm.len())?;
        }
        check_len(2 * h * h, w.join.len())?;
        Ok(DraftHead {
            embedding_norm: w.embedding_norm.clone(),
            hidden_norm: w.hidden_norm.clone(),
            join: Matrix::Words(w.join.clone().into()),
            layer,
            norm: w.norm.clone(),
            positions: 0,
            base: 0,
            join_part: None,
        })
    }

    /// The positions the head holds keys and values of.
    fn held(&self) -> usize {
        self.positions - self.base
    }

    /// Passes over the next `rows` positions without reading them: what the head held is forgotten (its cache would have a gap) and it holds nothing until it reads the rows after them.
    fn skip(&mut self, cfg: &Qwen36Config, rows: usize) {
        self.layer.shrink(cfg, 0);
        self.positions += rows;
        self.base = self.positions;
    }

    /// The two normed halves of the layer's input for rows of (the next token's embedding, `rows * hidden`; the model's hidden state there, `rows * hidden`): `rows * 2 * hidden` values, and the number of rows.
    fn joined(
        &self,
        cfg: &Qwen36Config,
        embedded: &[f32],
        hidden: &[f32],
    ) -> Result<(Vec<f32>, usize)> {
        let h = cfg.hidden;
        check_len(embedded.len(), hidden.len())?;
        let rows = hidden.len() / h;
        let mut joined = vec![0_f32; rows * 2 * h];
        for (r, out) in joined.chunks_exact_mut(2 * h).enumerate() {
            let (first, second) = out.split_at_mut(h);
            centred_norm(
                &embedded[r * h..(r + 1) * h],
                &self.embedding_norm,
                cfg.eps,
                first,
            );
            centred_norm(
                &hidden[r * h..(r + 1) * h],
                &self.hidden_norm,
                cfg.eps,
                second,
            );
        }
        Ok((joined, rows))
    }

    /// The layer's input for rows of (the next token's embedding, `rows * hidden`; the model's hidden state there, `rows * hidden`).
    fn input(
        &self,
        cfg: &Qwen36Config,
        embedded: &[f32],
        hidden: &[f32],
        threads: usize,
    ) -> Result<Vec<f32>> {
        let h = cfg.hidden;
        let (joined, rows) = self.joined(cfg, embedded, hidden)?;
        self.join.project_rows(2 * h, h, &joined, rows, threads)
    }

    fn reset(&mut self) {
        self.positions = 0;
        self.base = 0;
        self.layer.reset();
    }

    /// Forgets the positions from `positions` on (drafts the model did not accept). A point before the first position the head holds (it skipped a long read since) leaves it holding nothing, at that point.
    fn back(&mut self, cfg: &Qwen36Config, positions: usize) -> Result<()> {
        if positions > self.positions {
            return Err(EngineError::InvalidConfig(
                "the draft head has not read that far",
            ));
        }
        if positions <= self.base {
            self.layer.shrink(cfg, 0);
            self.base = positions;
        } else {
            self.layer.shrink(cfg, positions - self.base);
        }
        self.positions = positions;
        Ok(())
    }
}

/// What a pass saw, for the comparison with the reference: `rows * hidden` values after the embedding, after the mixer of every layer, after every layer and after the final norm, and the experts each row took with their
/// weights, the largest first.
#[derive(Default, Clone, Debug)]
pub struct Qwen36Trace {
    pub embeddings: Vec<f32>,
    pub mixers: Vec<Vec<f32>>,
    pub blocks: Vec<Vec<f32>>,
    pub routes: Vec<Vec<u32>>,
    pub route_weights: Vec<Vec<f32>>,
    pub final_norm: Vec<f32>,
}

type Words = Arc<[u16]>;

/// An expert's down projection: its rows neuron by neuron as BF16 words (added one into the output at a time), or the matrix `hidden x width` on the integer kernel (`more_integers`).
#[derive(Clone)]
enum Down {
    Rows(Words),
    Int(Arc<IntMatrix>),
}

enum Mixer {
    Linear {
        /// The rows of `in_proj_qkv` and then those of `in_proj_z`: one call.
        inputs: Matrix,
        /// The rows of `in_proj_a` and then those of `in_proj_b`.
        decays: Words,
        conv: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        out_norm: Vec<f32>,
        out: Matrix,
        /// The last `conv_kernel - 1` inputs of the convolution, the oldest first.
        history: Vec<f32>,
        /// `[value head][key value][value value]`. Shared: a snapshot of a round (or a saved point) holds the same buffer, and a row that finds it held writes its new state into another buffer (`spare`) instead of changing it.
        state: Arc<Vec<f32>>,
    },
    Full {
        q: Matrix,
        k: Matrix,
        v: Matrix,
        o: Matrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        /// For every query head held here, which of the key/value heads held here it reads.
        kv_of: Vec<usize>,
        /// The positions split among the nodes that read the same key/value head from a context length on (`AttentionSplit`); `None`: every position held and read by this node.
        split: Option<Box<Split>>,
        /// The keys (normed and turned) and the values of every position so far (of a split attention, of those below its `from`), `kv_heads * head_dim` values each; both float32 or both BF16.
        keys: Kept,
        values: Kept,
    },
}

/// The full attention's positions split among the nodes that read the same key/value head, from a context length on (`SPLIT_ATTENTION_AFTER`): this node keeps position `p` when `p % of == place` and computes EVERY query
/// head of that group over its own positions. The nodes exchange, per row and head, their largest score and their sum of exponentials, and each weighs its part by them: what every node adds to the layer's output is
/// its part, so the sum over the ring is the attention's, up to the order of the float additions. Each node reads `of` times fewer cache bytes a token; it projects `of` times more queries and output columns, which is
/// why below that length it computes the attention whole, as without a split (the same bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSplit {
    pub place: usize,
    pub of: usize,
}

impl AttentionSplit {
    /// How many of the first `positions` positions this node keeps.
    pub fn kept_of(&self, positions: usize) -> usize {
        (positions + self.of - 1 - self.place) / self.of
    }
}

/// The context from which a split attention is computed over each node's own positions, unless told otherwise (`Qwen36Node::set_attention_split_from`).
pub const SPLIT_ATTENTION_AFTER: usize = 8192;

/// What a layer of a split attention holds beside the whole attention's.
pub(crate) struct Split {
    pub(crate) of: AttentionSplit,
    /// Below this position the attention is computed whole; from it on, over each node's own positions.
    pub(crate) from: usize,
    /// The queries and output columns of every node of the group by its place; `None` at this node's own place (the layer's `q` and `o`).
    others: Vec<Option<(Matrix, Matrix)>>,
    /// This node's positions (`p % of == place`) once the context has passed `from`: first those taken from the layer's whole cache, then those it reads.
    pub(crate) keys: Kept,
    pub(crate) values: Kept,
    /// The share of each head's weight a node may leave out of its own positions (0: nothing).
    pub(crate) skip: f32,
    /// What leaving out did, summed since the sequence began.
    pub(crate) tally: AttentionTally,
    scratch: attention::Scratch,
}

/// The largest score of a node that holds no position yet: its exponential against any real one is zero.
const NOTHING: f32 = -1e30;

/// When the context passes the split's length `from`, this node's own positions below it are taken from the whole cache (`keys`, `values`) into its split cache; nothing once they are there.
fn take_own_below(
    of: AttentionSplit,
    from: usize,
    hd: usize,
    (keys, values): (&Kept, &Kept),
    (own_keys, own_values): (&mut Kept, &mut Kept),
) -> Result<()> {
    if own_keys.len() >= of.kept_of(from) * hd {
        return Ok(());
    }
    if keys.len() != from * hd {
        return Err(EngineError::InvalidConfig(
            "the whole cache does not reach the split's length",
        ));
    }
    own_keys.truncate(0);
    own_values.truncate(0);
    for p in (of.place..from).step_by(of.of) {
        own_keys.push_from(keys, p * hd, hd);
        own_values.push_from(values, p * hd, hd);
    }
    Ok(())
}

/// A split attention before the nodes' scales are put together.
pub(crate) struct OwnAttention {
    /// The partial output of the rows read whole (those below the split's `from`), which come before the others.
    whole: Vec<f32>,
    /// This node's part of every head of every split row, gated and not yet divided.
    context: Vec<f32>,
    /// To sum among the group (`rows * of * heads * 2`): in this node's slots the largest score and the sum of exponentials, zero elsewhere.
    pub(crate) table: Vec<f32>,
    /// The rows read over the split positions; none: nothing to sum.
    pub(crate) rows: usize,
}

/// How the full attention keeps the keys and values of the positions it has read. What is not float32 gives other bits: BF16 holds and reads half the bytes; 8-bit integers (a scale every `head_dim` values,
/// PERF-270) a quarter, and their scores are integer dot products.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheKind {
    #[default]
    F32,
    Bf16,
    Int8,
}

impl CacheKind {
    pub fn name(self) -> &'static str {
        match self {
            CacheKind::F32 => "f32",
            CacheKind::Bf16 => "bf16",
            CacheKind::Int8 => "int8",
        }
    }

    pub fn parse(name: &str) -> Option<CacheKind> {
        [CacheKind::F32, CacheKind::Bf16, CacheKind::Int8]
            .into_iter()
            .find(|kind| kind.name() == name)
    }
}

/// What the full attention keeps of the positions it has read, of one of the `CacheKind`s.
pub(crate) enum Kept {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    Int8(attention::Bytes),
}

impl Kept {
    /// Nothing kept yet, of the kind asked; `hd`: the values of one head's key or value.
    pub(crate) fn empty(kind: CacheKind, hd: usize) -> Kept {
        match kind {
            CacheKind::F32 => Kept::F32(Vec::new()),
            CacheKind::Bf16 => Kept::Bf16(Vec::new()),
            CacheKind::Int8 => Kept::Int8(attention::Bytes::new(hd)),
        }
    }

    pub(crate) fn kind(&self) -> CacheKind {
        match self {
            Kept::F32(_) => CacheKind::F32,
            Kept::Bf16(_) => CacheKind::Bf16,
            Kept::Int8(_) => CacheKind::Int8,
        }
    }

    /// Adds the `len` values of `other` from `at` (a cache of the same kind).
    fn push_from(&mut self, other: &Kept, at: usize, len: usize) {
        match (self, other) {
            (Kept::F32(v), Kept::F32(o)) => v.extend_from_slice(&o[at..at + len]),
            (Kept::Bf16(v), Kept::Bf16(o)) => v.extend_from_slice(&o[at..at + len]),
            (Kept::Int8(v), Kept::Int8(o)) => v.push_from(o, at, len),
            _ => unreachable!("a layer keeps its caches alike"),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Kept::F32(v) => v.len(),
            Kept::Bf16(v) => v.len(),
            Kept::Int8(v) => v.len(),
        }
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        match self {
            Kept::F32(v) => v.truncate(len),
            Kept::Bf16(v) => v.truncate(len),
            Kept::Int8(v) => v.truncate(len),
        }
    }

    fn extend(&mut self, row: &[f32]) {
        match self {
            Kept::F32(v) => v.extend_from_slice(row),
            Kept::Bf16(v) => v.extend(row.iter().map(|&x| bf16_round(x))),
            Kept::Int8(v) => v.extend(row),
        }
    }
}

/// A value of the cache as it is read.
trait Stored: Copy + Send + Sync {
    fn read(self) -> f32;

    /// Eight values from `at`, as `read` gives them.
    ///
    /// # Safety
    /// The CPU has AVX2 and eight values are readable at `at`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn read8(at: *const Self) -> std::arch::x86_64::__m256;
}

impl Stored for f32 {
    #[inline(always)]
    fn read(self) -> f32 {
        self
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn read8(at: *const f32) -> std::arch::x86_64::__m256 {
        // SAFETY: the caller's promise.
        unsafe { std::arch::x86_64::_mm256_loadu_ps(at) }
    }
}

impl Stored for u16 {
    #[inline(always)]
    fn read(self) -> f32 {
        widen(self)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn read8(at: *const u16) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // SAFETY: the caller's promise. The word goes to the high half of its lane, which is the float.
        unsafe {
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                _mm_loadu_si128(at.cast()),
            )))
        }
    }
}

struct Layer {
    norm: Vec<f32>,
    mixer: Mixer,
    experts_norm: Vec<f32>,
    router: Matrix,
    /// `(gate_up, down)` of every expert: `2 * width` rows of `hidden` weights (the gate's first), and `width` rows of `hidden` (what a neuron adds to every output, neuron by neuron).
    experts: Vec<(Matrix, Down)>,
    /// The shared expert, in the same shape.
    shared: (Matrix, Down),
    shared_scalar: Vec<f32>,
}

/// A copy of `from` in a buffer of `pool` that is big enough (the smallest that is), a new one if none is: a linear layer's state is copied after every row of a round but the last, and made new each time (131 KB a
/// layer on the ring of 16, 30 layers) the copy cost the first row of every stage about 130 us (PERF-294); the buffers come back to the pool when the round is over.
fn copied(from: &[f32], pool: &mut Vec<Vec<f32>>) -> Vec<f32> {
    let best = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= from.len())
        .min_by_key(|(_, b)| b.capacity())
        .map(|(at, _)| at);
    let mut buffer = match best {
        Some(at) => pool.swap_remove(at),
        None => Vec::with_capacity(from.len()),
    };
    buffer.clear();
    buffer.extend_from_slice(from);
    buffer
}

/// A linear layer's history and state as a row leaves them (the state shared with the layer and with the rows after, never changed while it is held): what a sequence goes back to.
pub(crate) type Snap = (Vec<f32>, Arc<Vec<f32>>);

/// A buffer of `len` values from `pool`, with whatever values it held (the caller writes every one): one of that very length if there is, else the smallest that is big enough, else a new one. Taken back by
/// `Arc::try_unwrap` and the pool when a round is over.
fn spare(len: usize, pool: &mut Vec<Vec<f32>>) -> Vec<f32> {
    let exact = pool.iter().position(|b| b.len() == len);
    let at = exact.or_else(|| {
        pool.iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(at, _)| at)
    });
    let mut buffer = match at {
        Some(at) => pool.swap_remove(at),
        None => Vec::with_capacity(len),
    };
    buffer.resize(len, 0.);
    buffer
}

/// One row of a linear mixer on a sequence's history and state: `row` holds its convolution input, output gate and rate (the projections of the row), `weights` the convolution, the decays' logs, the time-step
/// biases and the output norm. The key heads work side by side on `threads`; the row's read-out goes into `context`, and the sequence's state and history go on by the row. A state nobody else holds is changed in
/// place; one a snapshot or a saved point holds is left as it is and the row's new state is written into another buffer (no copy of 131 KB a layer on the ring).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn linear_row(
    cfg: &Qwen36Config,
    row: (&[f32], &[f32], &[f32]),
    weights: (&[f32], &[f32], &[f32], &[f32]),
    history: &mut [f32],
    state: &mut Arc<Vec<f32>>,
    context: &mut [f32],
    threads: usize,
    pool: &mut Vec<Vec<f32>>,
) {
    let (channels, kd, vd) = (cfg.conv_channels(), cfg.key_dim, cfg.value_dim);
    let (taps, ratio) = (cfg.conv_kernel, cfg.value_heads / cfg.key_heads);
    let (input, z, rate) = row;
    let (conv, a_log, dt_bias, out_norm) = weights;
    let held = if Arc::strong_count(state) > 1 {
        Some(Arc::clone(state))
    } else {
        None
    };
    let mut fresh = if held.is_some() {
        spare(state.len(), pool)
    } else {
        Vec::new()
    };
    {
        let target: &mut [f32] = if held.is_some() {
            &mut fresh[..]
        } else {
            &mut Arc::get_mut(state).expect("held by nobody else")[..]
        };
        let source: Option<&[f32]> = held.as_ref().map(|old| &old[..]);
        let per = ratio * kd * vd;
        let parts: Vec<Mutex<(&mut [f32], &mut [f32])>> = target
            .chunks_exact_mut(per)
            .zip(context.chunks_exact_mut(ratio * vd))
            .map(Mutex::new)
            .collect();
        let past: &[f32] = history;
        each(cfg.key_heads, threads, &|g| {
            let mut part = parts[g].lock().expect("a head's part");
            let (state, read) = &mut *part;
            linear_head(
                cfg,
                g,
                (input, z, rate),
                (conv, past),
                (a_log, dt_bias, out_norm),
                (source.map(|old| &old[g * per..(g + 1) * per]), state),
                read,
            );
        });
    }
    if held.is_some() {
        *state = Arc::new(fresh);
    }
    if taps > 1 {
        history.copy_within(channels.., 0);
        let last = (taps - 2) * channels;
        history[last..].copy_from_slice(input);
    }
}

impl Layer {
    /// The mixer of a linear layer over rows of different sequences, one row each (`users`: each row's history and state): the matrices work on all the rows together, each row's convolution and state update on its
    /// own sequence, the sequences side by side on the threads. Each row's bits are those of the row read alone. One row alone takes the new state's buffer, where it needs one, from `pool`.
    pub(crate) fn mix_users(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        mut users: Vec<(&mut Vec<f32>, &mut Arc<Vec<f32>>)>,
        threads: usize,
        pool: &mut Vec<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let Mixer::Linear {
            inputs,
            decays,
            conv,
            a_log,
            dt_bias,
            out_norm,
            out,
            ..
        } = &self.mixer
        else {
            return Err(EngineError::InvalidConfig(
                "only a linear layer takes rows of several sequences at once",
            ));
        };
        let (h, rows) = (cfg.hidden, users.len());
        if x.len() != rows * h {
            return Err(EngineError::InvalidConfig("a row for every sequence"));
        }
        let (channels, vw, heads) = (cfg.conv_channels(), cfg.value_width(), cfg.value_heads);
        let width = channels + vw;
        let projected = inputs.project_rows(h, width, x, rows, threads)?;
        let rates = project_words(decays, h, 2 * heads, x, rows, 1);
        let mut context = vec![0_f32; rows * vw];
        if let [(history, state)] = &mut users[..] {
            let (input, z) = projected.split_at(channels);
            linear_row(
                cfg,
                (input, z, &rates),
                (conv, a_log, dt_bias, out_norm),
                history,
                state,
                &mut context,
                threads,
                pool,
            );
        } else {
            #[allow(clippy::type_complexity)]
            let work: Vec<Mutex<((&mut Vec<f32>, &mut Arc<Vec<f32>>), &mut [f32])>> = users
                .into_iter()
                .zip(context.chunks_exact_mut(vw))
                .map(Mutex::new)
                .collect();
            let (projected, rates): (&[f32], &[f32]) = (&projected, &rates);
            each(rows, threads, &|r| {
                let mut work = work[r].lock().expect("a sequence's row");
                let ((history, state), read) = &mut *work;
                let (input, z) = projected[r * width..(r + 1) * width].split_at(channels);
                linear_row(
                    cfg,
                    (input, z, &rates[r * 2 * heads..(r + 1) * 2 * heads]),
                    (conv, a_log, dt_bias, out_norm),
                    history,
                    state,
                    read,
                    1,
                    &mut Vec::new(),
                );
            });
        }
        out.project_rows(vw, h, &context, rows, threads)
    }

    /// The mixer of a full-attention layer over rows of different sequences, one row each (`users`: each row's keys, values and position), none beyond a split's length (PERF-316): the query, key, value and
    /// output matrices work on all the rows together, each sequence reads its own cache, the sequences side by side on the threads. Each row's bits are those of the row read alone.
    pub(crate) fn mix_users_full(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        users: Vec<(&mut Kept, &mut Kept, usize)>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let Mixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv_of,
            split,
            ..
        } = &self.mixer
        else {
            return Err(EngineError::InvalidConfig(
                "only a full attention reads caches",
            ));
        };
        let (h, rows) = (cfg.hidden, users.len());
        if x.len() != rows * h
            || split.as_ref().is_some_and(|split| {
                users
                    .iter()
                    .any(|(_, _, position)| position + 1 > split.from)
            })
        {
            return Err(EngineError::InvalidConfig(
                "a row for every sequence, none beyond the split's length",
            ));
        }
        let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (q_width, kv_width) = (nh * hd, nkv * hd);
        let scale = 1. / (hd as f32).sqrt();
        let queries = q.project_rows(h, 2 * q_width, x, rows, threads)?;
        let new_keys = k.project_rows(h, kv_width, x, rows, threads)?;
        let new_values = v.project_rows(h, kv_width, x, rows, threads)?;
        let mut context = vec![0_f32; rows * q_width];
        {
            #[allow(clippy::type_complexity)]
            let work: Vec<Mutex<((&mut Kept, &mut Kept, usize), &mut [f32])>> = users
                .into_iter()
                .zip(context.chunks_exact_mut(q_width))
                .map(Mutex::new)
                .collect();
            let (queries, new_keys, new_values): (&[f32], &[f32], &[f32]) =
                (&queries, &new_keys, &new_values);
            let (kv_of, q_norm, k_norm): (&[usize], &[f32], &[f32]) = (kv_of, q_norm, k_norm);
            each(rows, threads, &|r| {
                let mut work = work[r].lock().expect("a sequence's row");
                let ((keys, values, position), context) = &mut *work;
                let position = *position;
                let mut turned = vec![0_f32; hd];
                for kv in 0..nkv {
                    centred_norm(
                        &new_keys[r * kv_width + kv * hd..r * kv_width + (kv + 1) * hd],
                        k_norm,
                        cfg.eps,
                        &mut turned,
                    );
                    rotate(&mut turned, cfg.rotary_dim, position, cfg.rope_theta);
                    keys.extend(&turned);
                }
                values.extend(&new_values[r * kv_width..(r + 1) * kv_width]);
                let seen = keys.len() / kv_width;
                for (head, read) in context.chunks_exact_mut(hd).enumerate().take(kv_of.len()) {
                    let kv = kv_of[head];
                    let at = r * 2 * q_width + head * 2 * hd;
                    let mut scores = vec![0_f32; seen];
                    centred_norm(&queries[at..at + hd], q_norm, cfg.eps, &mut turned);
                    rotate(&mut turned, cfg.rotary_dim, position, cfg.rope_theta);
                    let at_kv = (kv_width, kv * hd);
                    match (&**keys, &**values) {
                        (Kept::F32(k), Kept::F32(v)) => {
                            attend(&turned, k, v, at_kv, scale, &mut scores, read, 1)
                        }
                        (Kept::Bf16(k), Kept::Bf16(v)) => {
                            attend(&turned, k, v, at_kv, scale, &mut scores, read, 1)
                        }
                        (Kept::Int8(k), Kept::Int8(v)) => {
                            let positions =
                                attention::BytePositions::new(&turned, k, v, scale, (nkv, kv));
                            let mut slot = [0_f32; 2];
                            attention::attend(
                                &positions,
                                hd,
                                1,
                                0.,
                                &mut attention::Scratch::default(),
                                read,
                                &mut slot,
                                1,
                                &mut AttentionTally::default(),
                            );
                            read.iter_mut().for_each(|v| *v /= slot[1]);
                        }
                        _ => unreachable!("a layer keeps its keys and values alike"),
                    }
                    for (value, &g) in read.iter_mut().zip(&queries[at + hd..at + 2 * hd]) {
                        *value *= sigmoid(g);
                    }
                }
            });
        }
        o.project_rows(q_width, h, &context, rows, threads)
    }

    /// The mixer's matrices at 6 bits keep their codes packed too (`Matrix::pack_int`): how many do.
    pub(crate) fn pack_mixer(&mut self) -> usize {
        match &mut self.mixer {
            Mixer::Linear { inputs, out, .. } => inputs.pack_int() + out.pack_int(),
            Mixer::Full {
                q, k, v, o, split, ..
            } => {
                let others: usize = split
                    .iter_mut()
                    .flat_map(|split| split.others.iter_mut().flatten())
                    .map(|(q, o)| q.pack_int() + o.pack_int())
                    .sum();
                q.pack_int() + k.pack_int() + v.pack_int() + o.pack_int() + others
            }
        }
    }

    /// Whether the layer's mixer is a linear one.
    pub(crate) fn is_linear(&self) -> bool {
        matches!(self.mixer, Mixer::Linear { .. })
    }
}

impl Layer {
    /// The weights the mixer reads, in the order it reads them: (words, the words of a row, rows) each. Known before the layer's input is, so they can be read ahead.
    fn mixer_geometry(&self, cfg: &Qwen36Config) -> Vec<(Words, usize, usize)> {
        let h = cfg.hidden;
        match &self.mixer {
            Mixer::Linear {
                inputs,
                decays,
                out,
                ..
            } => {
                let (values, rows) = (cfg.value_width(), cfg.conv_channels() + cfg.value_width());
                vec![
                    inputs.read_geometry(h, rows),
                    (decays.clone(), h, 2 * cfg.value_heads),
                    out.read_geometry(values, h),
                ]
            }
            Mixer::Full {
                q, k, v, o, kv_of, ..
            } => {
                let (queries, kv) = (kv_of.len() * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                vec![
                    q.read_geometry(h, 2 * queries),
                    k.read_geometry(h, kv),
                    v.read_geometry(h, kv),
                    o.read_geometry(queries, h),
                ]
            }
        }
    }

    /// The weights of the experts' part that are known before its input is: the router, then the shared expert (which routed experts run is not).
    fn experts_geometry(&self, cfg: &Qwen36Config) -> Vec<(Words, usize, usize)> {
        let (h, width) = (cfg.hidden, cfg.shared_width);
        let down = match &self.shared.1 {
            Down::Rows(rows) => (rows.clone(), h, width),
            Down::Int(m) => (m.words(), m.block_words(), m.blocks()),
        };
        vec![
            self.router.read_geometry(h, cfg.experts),
            self.shared.0.read_geometry(h, 2 * width),
            down,
        ]
    }
}

pub struct Qwen36Model {
    cfg: Qwen36Config,
    embed: Vec<u16>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    head: Matrix,
    positions: usize,
    threads: usize,
    draft: Option<Box<DraftHead>>,
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20. { x } else { x.exp().ln_1p() }
}

/// `x / rms(x) * (1 + w)` of one row.
fn centred_norm(row: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    let scale = 1. / (mean + eps).sqrt();
    for j in 0..row.len() {
        out[j] = row[j] * scale * (1. + weight[j]);
    }
}

fn norm_rows(stream: &[f32], weight: &[f32], eps: f32, h: usize) -> Vec<f32> {
    let mut out = vec![0_f32; stream.len()];
    for (row, o) in stream.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
        centred_norm(row, weight, eps, o);
    }
    out
}

/// Turns the pairs `(i, i + dim / 2)` of the first `dim` values by the angle `position / theta^(2i / dim)`.
fn rotate(values: &mut [f32], dim: usize, position: usize, theta: f32) {
    let half = dim / 2;
    for i in 0..half {
        let frequency = 1. / theta.powf((2 * i) as f32 / dim as f32);
        let (sin, cos) = libm::sincosf(position as f32 * frequency);
        let (x, y) = (values[i], values[i + half]);
        values[i] = x * cos - y * sin;
        values[i + half] = y * cos + x * sin;
    }
}

/// `f(0)`, ..., `f(count - 1)` shared among up to `threads` threads (the caller and the pool's), returning when every one has run. `f` may borrow from the caller.
fn each(count: usize, threads: usize, f: &(dyn Fn(usize) + Sync)) {
    let threads = threads.min(crate::pool::max_parts());
    if threads <= 1 || count <= 1 {
        (0..count).for_each(f);
        return;
    }
    // SAFETY: only the lifetime is erased. `run_stealing` returns after every call it handed out has returned, and no thread of the pool calls `f` afterwards.
    let f: &'static (dyn Fn(usize) + Sync) = unsafe {
        std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f)
    };
    crate::pool::run_stealing(
        threads,
        count.div_ceil(threads),
        Arc::new(move |i: usize| {
            if i < count {
                f(i)
            }
        }),
    );
}

/// One key head of the linear attention for one row, with its value heads: their channels of the causal convolution over the last inputs (`past`) and this row's (`input`), q and k to unit length (q divided by the root
/// of its width), then each value head's update of its `state` and its gated, normed read into `read`. `old`: the state to update, when it is not `state` itself (which is then written whole): the same bits.
fn linear_head(
    cfg: &Qwen36Config,
    g: usize,
    (input, z, rate): (&[f32], &[f32], &[f32]),
    (conv, past): (&[f32], &[f32]),
    (a_log, dt_bias, out_norm): (&[f32], &[f32], &[f32]),
    (old, state): (Option<&[f32]>, &mut [f32]),
    read: &mut [f32],
) {
    let (channels, kw, kd, vd, taps, ratio) = (
        cfg.conv_channels(),
        cfg.key_width(),
        cfg.key_dim,
        cfg.value_dim,
        cfg.conv_kernel,
        cfg.value_heads / cfg.key_heads,
    );
    let convolved = |c: usize| {
        let weights = &conv[c * taps..(c + 1) * taps];
        let mut sum = 0_f32;
        for i in 0..taps - 1 {
            sum += weights[i] * past[i * channels + c];
        }
        sum += weights[taps - 1] * input[c];
        silu(sum)
    };
    let mut query: Vec<f32> = (g * kd..(g + 1) * kd).map(convolved).collect();
    let mut key: Vec<f32> = (kw + g * kd..kw + (g + 1) * kd).map(convolved).collect();
    let values: Vec<f32> = (2 * kw + g * ratio * vd..2 * kw + (g + 1) * ratio * vd)
        .map(convolved)
        .collect();
    for head in [&mut query, &mut key] {
        let scale = 1. / (head.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        head.iter_mut().for_each(|v| *v *= scale);
    }
    let query_scale = 1. / (kd as f32).sqrt();
    query.iter_mut().for_each(|v| *v *= query_scale);
    let mut memory = vec![0_f32; vd];
    for t in 0..ratio {
        let j = g * ratio + t;
        let beta = sigmoid(rate[cfg.value_heads + j]);
        let decay = (-a_log[j].exp() * softplus(rate[j] + dt_bias[j])).exp();
        let o = &mut read[t * vd..(t + 1) * vd];
        let at = t * kd * vd..(t + 1) * kd * vd;
        match old {
            Some(old) => delta_step_to(
                &old[at.clone()],
                &mut state[at],
                (&key, &query, &values[t * vd..(t + 1) * vd]),
                (beta, decay),
                &mut memory,
                o,
            ),
            None => delta_step(
                &mut state[at],
                (&key, &query, &values[t * vd..(t + 1) * vd]),
                (beta, decay),
                &mut memory,
                o,
            ),
        }
        let mean = o.iter().map(|v| v * v).sum::<f32>() / vd as f32;
        let scale = 1. / (mean + cfg.eps).sqrt();
        let gate = &z[j * vd..(j + 1) * vd];
        for n in 0..vd {
            o[n] = out_norm[n] * (o[n] * scale) * silu(gate[n]);
        }
    }
}

/// `linear_head` for ONE value head `t` of key head `g` (its `ratio` value heads share the key head's q and k, which each then works out for itself): the same arithmetic in the same order as that head's turn in
/// `linear_head`, so the same bits. `state` is the value head's own (`key_dim * value_dim`), updated in place; `read` its `value_dim` values.
#[allow(clippy::too_many_arguments)]
fn linear_value_head(
    cfg: &Qwen36Config,
    (g, t): (usize, usize),
    (input, z, rate): (&[f32], &[f32], &[f32]),
    (conv, past): (&[f32], &[f32]),
    (a_log, dt_bias, out_norm): (&[f32], &[f32], &[f32]),
    state: &mut [f32],
    read: &mut [f32],
) {
    let (channels, kw, kd, vd, taps, ratio) = (
        cfg.conv_channels(),
        cfg.key_width(),
        cfg.key_dim,
        cfg.value_dim,
        cfg.conv_kernel,
        cfg.value_heads / cfg.key_heads,
    );
    let convolved = |c: usize| {
        let weights = &conv[c * taps..(c + 1) * taps];
        let mut sum = 0_f32;
        for i in 0..taps - 1 {
            sum += weights[i] * past[i * channels + c];
        }
        sum += weights[taps - 1] * input[c];
        silu(sum)
    };
    let j = g * ratio + t;
    let mut query: Vec<f32> = (g * kd..(g + 1) * kd).map(convolved).collect();
    let mut key: Vec<f32> = (kw + g * kd..kw + (g + 1) * kd).map(convolved).collect();
    let values: Vec<f32> = (2 * kw + j * vd..2 * kw + (j + 1) * vd)
        .map(convolved)
        .collect();
    for head in [&mut query, &mut key] {
        let scale = 1. / (head.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        head.iter_mut().for_each(|v| *v *= scale);
    }
    let query_scale = 1. / (kd as f32).sqrt();
    query.iter_mut().for_each(|v| *v *= query_scale);
    let mut memory = vec![0_f32; vd];
    let beta = sigmoid(rate[cfg.value_heads + j]);
    let decay = (-a_log[j].exp() * softplus(rate[j] + dt_bias[j])).exp();
    delta_step(
        state,
        (&key, &query, &values),
        (beta, decay),
        &mut memory,
        read,
    );
    let mean = read.iter().map(|v| v * v).sum::<f32>() / vd as f32;
    let scale = 1. / (mean + cfg.eps).sqrt();
    let gate = &z[j * vd..(j + 1) * vd];
    for n in 0..vd {
        read[n] = out_norm[n] * (read[n] * scale) * silu(gate[n]);
    }
}

/// The rows from which a pass through a linear layer goes by value head (`mix_keeping`).
const BY_HEAD_ROWS: usize = 16;

/// Whether a pass of many rows goes through the linear layers by value head (on): a program turns it off, for the whole process, to time the row-by-row way (`set_state_by_head`).
static STATE_BY_HEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// For measurements: turns the pass by value head on or off (it is on, and gives the same bits either way) for every node of this process.
pub fn set_state_by_head(on: bool) {
    STATE_BY_HEAD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The sizes of what one node of `nodes` computes: its heads, the neurons of every expert it holds. The hidden width, the vocabulary and the experts' count are the model's.
pub fn share_config(cfg: &Qwen36Config, me: usize, nodes: usize) -> Result<Qwen36Config> {
    if nodes == 0 || me >= nodes {
        return Err(EngineError::InvalidConfig("the node is not of the ring"));
    }
    if [
        cfg.heads,
        cfg.key_heads,
        cfg.width,
        cfg.shared_width,
        cfg.vocab,
    ]
    .iter()
    .any(|n| !n.is_multiple_of(nodes))
    {
        return Err(EngineError::InvalidConfig(
            "the heads, the experts' neurons and the vocabulary split evenly among the nodes",
        ));
    }
    let heads = cfg.heads / nodes;
    let group = cfg.heads / cfg.kv_heads;
    let first = me * heads;
    Ok(Qwen36Config {
        heads,
        kv_heads: (first + heads - 1) / group - first / group + 1,
        key_heads: cfg.key_heads / nodes,
        value_heads: cfg.key_heads / nodes * (cfg.value_heads / cfg.key_heads),
        width: cfg.width / nodes,
        shared_width: cfg.shared_width / nodes,
        ..cfg.clone()
    })
}

/// The sizes of a node's full-attention layers when the attention's positions are split among the nodes that read the same key/value head (`AttentionSplit`), and this node's place among them: it holds the queries and the
/// output columns of every head of that group.
pub fn split_attention_config(
    cfg: &Qwen36Config,
    me: usize,
    nodes: usize,
) -> Result<(Qwen36Config, AttentionSplit)> {
    let local = share_config(cfg, me, nodes)?;
    let of = nodes / cfg.kv_heads;
    if !nodes.is_multiple_of(cfg.kv_heads) || of < 2 || local.kv_heads != 1 {
        return Err(EngineError::InvalidConfig(
            "a split attention needs two nodes or more for every key/value head",
        ));
    }
    Ok((
        Qwen36Config {
            heads: cfg.heads / cfg.kv_heads,
            ..local
        },
        AttentionSplit { place: me % of, of },
    ))
}

/// Whether a ring of `nodes` splits the full attention's positions (`split_attention_config`: two nodes or more for every key/value head). Node files and a node that reads the checkpoint do, unless told otherwise.
pub fn splits_attention(cfg: &Qwen36Config, nodes: usize) -> bool {
    split_attention_config(cfg, 0, nodes).is_ok()
}

/// `share_of_layer` for a split attention: of a full-attention layer, the queries and output columns of every head of the node's group (a linear layer's share is the same).
pub fn share_of_layer_split(
    cfg: &Qwen36Config,
    index: usize,
    w: &Qwen36Layer,
    me: usize,
    nodes: usize,
) -> Result<Qwen36Layer> {
    let (group, split) = split_attention_config(cfg, me, nodes)?;
    let mut share = share_of_layer(cfg, index, w, me, nodes)?;
    if let (MixerWeights::Full(whole), MixerWeights::Full(mine)) = (&w.mixer, &mut share.mixer) {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let first = me / split.of * group.heads;
        mine.q = rows_of(&whole.q, h, first * 2 * hd, group.heads * 2 * hd).to_vec();
        mine.o = columns_of(&whole.o, cfg.heads * hd, first * hd, group.heads * hd);
    }
    Ok(share)
}

/// The columns `first..first + len` of a row-major matrix of `cols` columns, turned: column after column, each of its rows.
fn turned_columns(w: &[u16], cols: usize, first: usize, len: usize) -> Vec<u16> {
    let rows = w.len() / cols;
    let mut out = vec![0_u16; len * rows];
    for (r, row) in w.chunks_exact(cols).enumerate() {
        for (j, &value) in row[first..first + len].iter().enumerate() {
            out[j * rows + r] = value;
        }
    }
    out
}

/// The rows a job of the experts takes at most: they meet one expert's weights one after the other.
const EXPERT_ROWS: usize = 32;

/// The rows of the experts' sums a thread adds at a time.
const SUM_ROWS: usize = 64;

thread_local! {
    /// What each expert gave each of its rows, kept between passes so that a long pass does not ask the system for the memory again: `rows * (top_k + 1) * hidden` values of the longest pass this thread computed.
    static EXPERT_PARTS: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
}

/// What a SiLU-gated expert adds to the output for the rows at `places` (each `row * slots + slot`, whose weight is `picks[place].1`), into `out` (`hidden` values a place): `weight * silu(gate x) * (up x)` per neuron, then the
/// neurons' down rows. `rounded`: the rows as the integer kernel takes them (empty when the experts are BF16). The bits of a row do not depend on which other rows are with it.
fn gated_expert_rows(
    gate_up: &Matrix,
    down: &Down,
    (x, rounded): (&[f32], &[IntInput]),
    h: usize,
    (places, slots): (&[usize], usize),
    picks: &[(usize, f32)],
    out: &mut [f32],
) -> Result<()> {
    let (n, avx2) = (places.len(), has_avx2());
    let width = match down {
        Down::Rows(rows) => rows.len() / h,
        Down::Int(m) => m.cols(),
    };
    let projected = match gate_up {
        Matrix::Words(w) => {
            let rows: Vec<f32> = places
                .iter()
                .flat_map(|&at| &x[at / slots * h..(at / slots + 1) * h])
                .copied()
                .collect();
            project(w, h, 2 * width, &rows, n, 1)
        }
        Matrix::Int(m) => {
            let inputs: Option<Vec<&IntInput>> =
                places.iter().map(|&at| rounded.get(at / slots)).collect();
            let mut values = vec![0_f32; n * 2 * width];
            m.project(
                IntKernel::best(),
                &inputs.ok_or(EngineError::InvalidConfig(
                    "an integer expert without its rounded input",
                ))?,
                &mut values,
            )?;
            values
        }
    };
    let mut neurons = vec![0_f32; n * width];
    for ((row, gate_up), &at) in neurons
        .chunks_exact_mut(width)
        .zip(projected.chunks_exact(2 * width))
        .zip(places)
    {
        let scale = picks[at].1;
        for (k, value) in row.iter_mut().enumerate() {
            *value = scale * (silu(gate_up[k]) * gate_up[width + k]);
        }
    }
    match down {
        Down::Rows(down) => {
            out.fill(0.);
            // four neurons' rows at a time, met by every row before the next four
            for first in (0..width).step_by(4) {
                let count = (width - first).min(4);
                let mut rows: [&[u16]; 4] = [&[]; 4];
                for (k, row) in rows.iter_mut().enumerate().take(count) {
                    *row = &down[(first + k) * h..(first + k + 1) * h];
                }
                for (out, neurons) in out.chunks_exact_mut(h).zip(neurons.chunks_exact(width)) {
                    axpy_multi(out, &rows[..count], &neurons[first..first + count], avx2);
                }
            }
        }
        Down::Int(m) => {
            let inputs: Vec<IntInput> = neurons
                .chunks_exact(width)
                .map(IntInput::of)
                .collect::<Result<_>>()?;
            m.project(IntKernel::best(), &inputs.iter().collect::<Vec<_>>(), out)?;
        }
    }
    Ok(())
}

/// The rows `first..first + len` of a row-major matrix of `cols` columns.
fn rows_of(w: &[u16], cols: usize, first: usize, len: usize) -> &[u16] {
    &w[first * cols..(first + len) * cols]
}

/// The columns `first..first + len` of every row of a row-major matrix of `cols` columns.
fn columns_of(w: &[u16], cols: usize, first: usize, len: usize) -> Vec<u16> {
    w.chunks_exact(cols)
        .flat_map(|row| row[first..first + len].iter().copied())
        .collect()
}

/// One value head's step of the delta rule: the state (`key values x value values`) decays, is moved towards the value for this key, and is read with the query into `out`.
#[inline(always)]
fn delta_body(
    state: &mut [f32],
    (k, q, v): (&[f32], &[f32], &[f32]),
    (beta, decay): (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    let n = v.len();
    state.iter_mut().for_each(|s| *s *= decay);
    memory.fill(0.);
    for (row, &km) in state.chunks_exact(n).zip(k) {
        for (m, &s) in memory.iter_mut().zip(row) {
            *m += s * km;
        }
    }
    for (m, &v) in memory.iter_mut().zip(v) {
        *m = (v - *m) * beta;
    }
    out.fill(0.);
    for (row, (&km, &qm)) in state.chunks_exact_mut(n).zip(k.iter().zip(q)) {
        for ((s, &m), o) in row.iter_mut().zip(memory.iter()).zip(out.iter_mut()) {
            *s += km * m;
            *o += *s * qm;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn delta_avx2(
    state: &mut [f32],
    kqv: (&[f32], &[f32], &[f32]),
    rates: (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    delta_body(state, kqv, rates, memory, out);
}

/// `delta_body` from an `old` state into a `new` one: the decay is written to `new` in the same pass that sums the memory (the same values in the same order as `delta_body`'s two passes, so the same bits), then the update.
#[inline(always)]
fn delta_body_to(
    old: &[f32],
    new: &mut [f32],
    (k, q, v): (&[f32], &[f32], &[f32]),
    (beta, decay): (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    let n = v.len();
    memory.fill(0.);
    for ((row, old_row), &km) in new.chunks_exact_mut(n).zip(old.chunks_exact(n)).zip(k) {
        for ((s, &o), m) in row.iter_mut().zip(old_row).zip(memory.iter_mut()) {
            *s = o * decay;
            *m += *s * km;
        }
    }
    for (m, &v) in memory.iter_mut().zip(v) {
        *m = (v - *m) * beta;
    }
    out.fill(0.);
    for (row, (&km, &qm)) in new.chunks_exact_mut(n).zip(k.iter().zip(q)) {
        for ((s, &m), o) in row.iter_mut().zip(memory.iter()).zip(out.iter_mut()) {
            *s += km * m;
            *o += *s * qm;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn delta_to_avx2(
    old: &[f32],
    new: &mut [f32],
    kqv: (&[f32], &[f32], &[f32]),
    rates: (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    delta_body_to(old, new, kqv, rates, memory, out);
}

/// `delta_body_to`, with the vector unit when the CPU has it.
fn delta_step_to(
    old: &[f32],
    new: &mut [f32],
    kqv: (&[f32], &[f32], &[f32]),
    rates: (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU has AVX2; every access is a bounds-checked slice.
        unsafe { delta_to_avx2(old, new, kqv, rates, memory, out) };
        return;
    }
    delta_body_to(old, new, kqv, rates, memory, out);
}

/// `delta_body`, with the vector unit when the CPU has it (the same bits: no reordering and no fused multiply-add).
fn delta_step(
    state: &mut [f32],
    kqv: (&[f32], &[f32], &[f32]),
    rates: (f32, f32),
    memory: &mut [f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU has AVX2; every access is a bounds-checked slice.
        unsafe { delta_avx2(state, kqv, rates, memory, out) };
        return;
    }
    delta_body(state, kqv, rates, memory, out);
}

/// The scores of a query against the keys of the positions (`stride` values apart, the first at `offset`): `scale * (q . k)`, the dot product in eight partial sums (the same order, so the same bits, with or without the
/// vector unit), four positions at a time.
#[inline(always)]
fn scores_body<T: Stored>(
    q: &[f32],
    keys: &[T],
    (stride, offset): (usize, usize),
    scale: f32,
    scores: &mut [f32],
) {
    let n = q.len() / 8 * 8;
    let reduce = |a: &[f32; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    let mut t = 0;
    while t < scores.len() {
        let width = (scores.len() - t).min(4);
        let mut acc = [[0_f32; 8]; 4];
        let rows: [&[T]; 4] =
            std::array::from_fn(|k| &keys[(t + k.min(width - 1)) * stride + offset..][..n]);
        for (i, chunk) in q[..n].as_chunks::<8>().0.iter().enumerate() {
            for (a, row) in acc.iter_mut().zip(&rows) {
                let row = &row[i * 8..i * 8 + 8];
                for l in 0..8 {
                    a[l] += chunk[l] * row[l].read();
                }
            }
        }
        for (k, score) in scores[t..t + width].iter_mut().enumerate() {
            *score = reduce(&acc[k]) * scale;
        }
        t += width;
    }
}

/// `out += weights[t] * value(t)` for every position in order, four positions a pass over `out` (the bits of one position after the other).
#[inline(always)]
fn values_body<T: Stored>(
    weights: &[f32],
    values: &[T],
    (stride, offset): (usize, usize),
    out: &mut [f32],
) {
    let n = out.len();
    let mut t = 0;
    while t + 4 <= weights.len() {
        let w = [weights[t], weights[t + 1], weights[t + 2], weights[t + 3]];
        let v: [&[T]; 4] = std::array::from_fn(|k| &values[(t + k) * stride + offset..][..n]);
        for d in 0..n {
            out[d] = (((out[d] + w[0] * v[0][d].read()) + w[1] * v[1][d].read())
                + w[2] * v[2][d].read())
                + w[3] * v[3][d].read();
        }
        t += 4;
    }
    for (t, &w) in weights.iter().enumerate().skip(t) {
        for (o, &v) in out.iter_mut().zip(&values[t * stride + offset..][..n]) {
            *o += w * v.read();
        }
    }
}

/// `scores_body` on vectors of eight: the same eight partial sums in the same order (a multiplication, then an addition), so the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scores_avx2<T: Stored>(
    q: &[f32],
    keys: &[T],
    (stride, offset): (usize, usize),
    scale: f32,
    scores: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = q.len() / 8 * 8;
    let reduce = |a: &[f32; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    let mut t = 0;
    while t < scores.len() {
        let width = (scores.len() - t).min(4);
        let rows: [&[T]; 4] =
            std::array::from_fn(|k| &keys[(t + k.min(width - 1)) * stride + offset..][..n]);
        let mut acc = [_mm256_setzero_ps(); 4];
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= n`, the length of `q`'s stretch and of every row.
            unsafe {
                let x = _mm256_loadu_ps(q.as_ptr().add(i));
                for (a, row) in acc.iter_mut().zip(&rows) {
                    *a = _mm256_add_ps(*a, _mm256_mul_ps(x, T::read8(row.as_ptr().add(i))));
                }
            }
        }
        for (a, score) in acc.iter().zip(&mut scores[t..t + width]) {
            let mut lanes = [0_f32; 8];
            // SAFETY: eight floats.
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), *a) };
            *score = reduce(&lanes) * scale;
        }
        t += width;
    }
}

/// `values_body` compiled for the vector unit. Left to the compiler: written out by hand it was slower for both kinds of cache (PERF-260).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn values_avx2<T: Stored>(
    weights: &[f32],
    values: &[T],
    at: (usize, usize),
    out: &mut [f32],
) {
    values_body(weights, values, at, out);
}

/// `scores_body`, with the vector unit when the CPU has it.
fn score_positions<T: Stored>(
    q: &[f32],
    keys: &[T],
    at: (usize, usize),
    scale: f32,
    scores: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU has AVX2; every access is a bounds-checked slice.
        unsafe { scores_avx2(q, keys, at, scale, scores) };
        return;
    }
    scores_body(q, keys, at, scale, scores);
}

/// `values_body`, with the vector unit when the CPU has it.
fn add_values<T: Stored>(weights: &[f32], values: &[T], at: (usize, usize), out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the CPU has AVX2; every access is a bounds-checked slice.
        unsafe { values_avx2(weights, values, at, out) };
        return;
    }
    values_body(weights, values, at, out);
}

/// The positions from which one head's attention is shared among threads: below, handing the parts out costs more than it saves.
const SPLIT_ATTENTION_FROM: usize = 512;

/// One query head over the positions `0..scores.len()`: the softmax of its scaled scores weighs the values into `out` (zeroed by the caller). `q.len()` is a multiple of 8.
/// With `threads` above 1 and a long cache the work is shared and the bits stay those of one thread: a score is its own sum, so the positions can be cut anywhere, and a value of the output is a sum over the positions in
/// order, so the output is cut by its values, each thread reading its stretch of every position. The softmax between the two is one thread's.
#[allow(clippy::too_many_arguments)]
fn attend<T: Stored>(
    q: &[f32],
    keys: &[T],
    values: &[T],
    (stride, offset): (usize, usize),
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
    threads: usize,
) {
    let parts = if scores.len() >= SPLIT_ATTENTION_FROM {
        threads.min(crate::pool::max_parts())
    } else {
        1
    };
    if parts > 1 {
        let per = scores.len().div_ceil(parts);
        let cut: Vec<Mutex<&mut [f32]>> = scores.chunks_mut(per).map(Mutex::new).collect();
        each(cut.len(), parts, &|i| {
            let mut part = cut[i].lock().expect("a part of the scores");
            score_positions(
                q,
                keys,
                (stride, offset + i * per * stride),
                scale,
                &mut part,
            );
        });
    } else {
        score_positions(q, keys, (stride, offset), scale, scores);
    }
    let top = scores.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
    let mut sum = 0_f32;
    for score in scores.iter_mut() {
        *score = (*score - top).exp();
        sum += *score;
    }
    scores.iter_mut().for_each(|s| *s /= sum);
    if parts > 1 {
        let per = out.len().div_ceil(parts).next_multiple_of(8);
        let weights: &[f32] = scores;
        let cut: Vec<Mutex<&mut [f32]>> = out.chunks_mut(per).map(Mutex::new).collect();
        each(cut.len(), parts, &|i| {
            let mut part = cut[i].lock().expect("a part of the output");
            add_values(weights, values, (stride, offset + i * per), &mut part);
        });
    } else {
        add_values(scores, values, (stride, offset), out);
    }
}

/// Whether the CPU has AVX2 and the fused multiply-add the split attention's kernels are written with.
fn has_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2() && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The scores of the `H` queries at `q` (one after the other) over the positions of `keys`, into `scores[position * heads + head]` from `at` (the first head's place): the keys are read once for the `H`. The eight
/// partial sums a score of `scores_body`, in the same order, each multiplied and added in one rounding (so not its bits to the last).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scores_block_fma<T: Stored, const H: usize>(
    q: &[f32],
    keys: &[T],
    hd: usize,
    scale: f32,
    scores: &mut [f32],
    heads: usize,
    at: usize,
) {
    use std::arch::x86_64::*;
    let n = hd / 8 * 8;
    let reduce = |a: &[f32; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (key, score) in keys.chunks_exact(hd).zip(scores.chunks_exact_mut(heads)) {
        let mut acc = [_mm256_setzero_ps(); H];
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= n <= hd`, the length of the key and of every query.
            unsafe {
                let k = T::read8(key.as_ptr().add(i));
                for (head, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(head * hd + i)), k, *a);
                }
            }
        }
        if H.is_multiple_of(4) {
            // `reduce` of four heads at once: the same pairs added in the same order, so the same bits
            for (four, score) in acc
                .chunks_exact(4)
                .zip(score[at..at + H].chunks_exact_mut(4))
            {
                let all = _mm256_hadd_ps(
                    _mm256_hadd_ps(four[0], four[1]),
                    _mm256_hadd_ps(four[2], four[3]),
                );
                let sums = _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps::<1>(all));
                // SAFETY: four floats.
                unsafe { _mm_storeu_ps(score.as_mut_ptr(), _mm_mul_ps(sums, _mm_set1_ps(scale))) };
            }
        } else {
            for (a, score) in acc.iter().zip(&mut score[at..at + H]) {
                let mut lanes = [0_f32; 8];
                // SAFETY: eight floats.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), *a) };
                *score = reduce(&lanes) * scale;
            }
        }
    }
}

/// The scores of the `q.len() / hd` queries over the positions of `keys`, into `scores[position * heads + head]`.
fn score_many<T: Stored>(q: &[f32], keys: &[T], hd: usize, scale: f32, scores: &mut [f32]) {
    let heads = q.len() / hd;
    #[cfg(target_arch = "x86_64")]
    if has_fma() && hd.is_multiple_of(8) {
        let mut at = 0;
        // SAFETY: the CPU has AVX2 and FMA; every access is within the slices' lengths.
        unsafe {
            while heads - at >= 8 {
                scores_block_fma::<T, 8>(
                    &q[at * hd..(at + 8) * hd],
                    keys,
                    hd,
                    scale,
                    scores,
                    heads,
                    at,
                );
                at += 8;
            }
            while heads - at >= 2 {
                scores_block_fma::<T, 2>(
                    &q[at * hd..(at + 2) * hd],
                    keys,
                    hd,
                    scale,
                    scores,
                    heads,
                    at,
                );
                at += 2;
            }
            if heads > at {
                scores_block_fma::<T, 1>(&q[at * hd..], keys, hd, scale, scores, heads, at);
            }
        }
        return;
    }
    let positions = keys.len() / hd;
    let mut one = vec![0_f32; positions];
    for (head, q) in q.chunks_exact(hd).enumerate() {
        scores_body(q, keys, (hd, 0), scale, &mut one);
        for (score, &s) in scores.chunks_exact_mut(heads).zip(&one) {
            score[head] = s;
        }
    }
}

/// `out[head * len + d] += weights[position * heads + head] * values[position * hd + first + d]`, the positions in order and read once for all the heads, four a pass (the bits of one position after the other).
#[inline(always)]
fn values_many_body<T: Stored>(
    weights: &[f32],
    values: &[T],
    hd: usize,
    heads: usize,
    first: usize,
    out: &mut [f32],
) {
    let len = out.len() / heads;
    let positions = weights.len() / heads;
    let mut t = 0;
    while t + 4 <= positions {
        let v: [&[T]; 4] = std::array::from_fn(|k| &values[(t + k) * hd + first..][..len]);
        for (head, out) in out.chunks_exact_mut(len).enumerate() {
            let w: [f32; 4] = std::array::from_fn(|k| weights[(t + k) * heads + head]);
            for d in 0..len {
                out[d] = (((out[d] + w[0] * v[0][d].read()) + w[1] * v[1][d].read())
                    + w[2] * v[2][d].read())
                    + w[3] * v[3][d].read();
            }
        }
        t += 4;
    }
    for t in t..positions {
        for (head, out) in out.chunks_exact_mut(len).enumerate() {
            let w = weights[t * heads + head];
            for (o, &v) in out.iter_mut().zip(&values[t * hd + first..][..len]) {
                *o += w * v.read();
            }
        }
    }
}

/// The positions whose values a tile reads before the next output values: their rows stay in the first cache while eight output values of every head are added up over them.
const TILE: usize = 32;

/// `values_many_body` for the `H` heads from `at`, by hand: tile after tile of positions, in each eight output values at a time with the heads' sums in registers. The positions in order, each multiplied and added in
/// one rounding.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn values_block_fma<T: Stored, const H: usize>(
    weights: &[f32],
    values: &[T],
    (hd, heads, at): (usize, usize, usize),
    first: usize,
    len: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let positions = weights.len() / heads;
    assert!(
        len.is_multiple_of(8)
            && at + H <= heads
            && out.len() == heads * len
            && first + len <= hd
            && values.len() >= positions * hd
    );
    for from in (0..positions).step_by(TILE) {
        let to = positions.min(from + TILE);
        for d in (0..len).step_by(8) {
            // SAFETY: by the assertion every offset is within its slice: `(at + h) * len + d + 8 <= heads * len`, `t * hd + first + d + 8 <= positions * hd`, `t * heads + at + h < positions * heads`.
            unsafe {
                let mut acc: [__m256; H] =
                    std::array::from_fn(|h| _mm256_loadu_ps(out.as_ptr().add((at + h) * len + d)));
                for t in from..to {
                    let v = T::read8(values.as_ptr().add(t * hd + first + d));
                    for (h, a) in acc.iter_mut().enumerate() {
                        *a = _mm256_fmadd_ps(
                            _mm256_broadcast_ss(&*weights.as_ptr().add(t * heads + at + h)),
                            v,
                            *a,
                        );
                    }
                }
                for (h, a) in acc.iter().enumerate() {
                    _mm256_storeu_ps(out.as_mut_ptr().add((at + h) * len + d), *a);
                }
            }
        }
    }
}

fn add_values_many<T: Stored>(
    weights: &[f32],
    values: &[T],
    hd: usize,
    heads: usize,
    first: usize,
    out: &mut [f32],
) {
    let len = out.len() / heads;
    #[cfg(target_arch = "x86_64")]
    if has_fma() && len.is_multiple_of(8) {
        let mut at = 0;
        // SAFETY: the CPU has AVX2 and FMA; the kernel checks its slices.
        unsafe {
            while heads - at >= 8 {
                values_block_fma::<T, 8>(weights, values, (hd, heads, at), first, len, out);
                at += 8;
            }
            while heads - at >= 2 {
                values_block_fma::<T, 2>(weights, values, (hd, heads, at), first, len, out);
                at += 2;
            }
            if heads > at {
                values_block_fma::<T, 1>(weights, values, (hd, heads, at), first, len, out);
            }
        }
        return;
    }
    values_many_body(weights, values, hd, heads, first, out);
}

/// The coefficients of e^r for |r| <= ln 2 / 2: its series to the seventh power.
const EXP: [f32; 8] = [
    1.,
    1.,
    0.5,
    1. / 6.,
    1. / 24.,
    1. / 120.,
    1. / 720.,
    1. / 5040.,
];
/// ln 2 in two parts, the first of them short, so that `x - n ln 2` loses nothing.
const LN2: (f32, f32) = (0.693_359_4, -2.121_944_4e-4);

/// e^x for x <= 0 (a score less the largest): e^(x - n ln 2) by a polynomial, times 2^n by the exponent's bits, n the whole number nearest x / ln 2; below 2^-126, zero. The same bits as `softmax_eight_avx2`.
#[inline(always)]
fn exp_below(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    if n < -126. {
        return 0.;
    }
    let r = (x - n * LN2.0) - n * LN2.1;
    let p = EXP.iter().rev().skip(1).fold(EXP[7], |p, &c| p * r + c);
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// The eight heads from `at` of `scores[position * heads + head]`: each score becomes the exponential of itself less the head's largest, and `slot` gets each head's largest and the sum of its exponentials, added in the
/// order of the positions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn softmax_eight_avx2(scores: &mut [f32], heads: usize, at: usize, slot: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut top = _mm256_set1_ps(f32::NEG_INFINITY);
    for row in scores.chunks_exact(heads) {
        // SAFETY: a row has `heads >= at + 8` values.
        top = unsafe { _mm256_max_ps(top, _mm256_loadu_ps(row.as_ptr().add(at))) };
    }
    let mut sum = _mm256_setzero_ps();
    for row in scores.chunks_exact_mut(heads) {
        // SAFETY: as above.
        unsafe {
            let x = _mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(at)), top);
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
            );
            let kept = _mm256_cmp_ps::<_CMP_GE_OQ>(n, _mm256_set1_ps(-126.));
            let r = _mm256_sub_ps(
                _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(LN2.0))),
                _mm256_mul_ps(n, _mm256_set1_ps(LN2.1)),
            );
            let mut p = _mm256_set1_ps(EXP[7]);
            for &c in EXP.iter().rev().skip(1) {
                p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c));
            }
            let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
                _mm256_cvtps_epi32(n),
                _mm256_set1_epi32(127),
            )));
            let e = _mm256_and_ps(_mm256_mul_ps(p, power), kept);
            _mm256_storeu_ps(row.as_mut_ptr().add(at), e);
            sum = _mm256_add_ps(sum, e);
        }
    }
    let (mut tops, mut sums) = ([0_f32; 8], [0_f32; 8]);
    // SAFETY: eight floats each.
    unsafe {
        _mm256_storeu_ps(tops.as_mut_ptr(), top);
        _mm256_storeu_ps(sums.as_mut_ptr(), sum);
    }
    for lane in 0..8 {
        slot[(at + lane) * 2] = tops[lane];
        slot[(at + lane) * 2 + 1] = sums[lane];
    }
}

/// Every head's `softmax_eight_avx2`, not divided: eight heads at a time where the CPU has it, one at a time for the rest.
fn softmax_heads(scores: &mut [f32], heads: usize, slot: &mut [f32]) {
    let mut at = 0;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        while heads - at >= 8 {
            // SAFETY: the CPU has AVX2, and there are eight heads from `at`.
            unsafe { softmax_eight_avx2(scores, heads, at, slot) };
            at += 8;
        }
    }
    for head in at..heads {
        let top = scores
            .iter()
            .skip(head)
            .step_by(heads)
            .fold(f32::NEG_INFINITY, |m, &s| m.max(s));
        let mut sum = 0_f32;
        for score in scores.iter_mut().skip(head).step_by(heads) {
            *score = exp_below(*score - top);
            sum += *score;
        }
        slot[head * 2] = top;
        slot[head * 2 + 1] = sum;
    }
}

/// What node `me` of `nodes` holds of the weights of layer `index`: the weights of a layer of the smaller sizes `share_config` gives (its heads, its neurons of every expert), the experts' router and the norms whole.
/// `down` stays `[expert][hidden][width]`, as in the checkpoint.
pub fn share_of_layer(
    cfg: &Qwen36Config,
    index: usize,
    w: &Qwen36Layer,
    me: usize,
    nodes: usize,
) -> Result<Qwen36Layer> {
    check_layer(cfg, index, w)?;
    let local = share_config(cfg, me, nodes)?;
    let h = cfg.hidden;
    let mixer = match &w.mixer {
        MixerWeights::Linear(m) => {
            // the channels of this node: the q and the k of its key heads, then the v of their value heads
            let (kd, vd, kw) = (cfg.key_dim, cfg.value_dim, cfg.key_width());
            let (kh, kh_n) = (me * local.key_heads, local.key_heads);
            let (vh, vh_n) = (me * local.value_heads, local.value_heads);
            let ranges = [
                (kh * kd, kh_n * kd),
                (kw + kh * kd, kh_n * kd),
                (2 * kw + vh * vd, vh_n * vd),
            ];
            MixerWeights::Linear(LinearWeights {
                in_qkv: ranges
                    .iter()
                    .flat_map(|&(a, n)| rows_of(&m.in_qkv, h, a, n).iter().copied())
                    .collect(),
                in_z: rows_of(&m.in_z, h, vh * vd, vh_n * vd).to_vec(),
                in_a: rows_of(&m.in_a, h, vh, vh_n).to_vec(),
                in_b: rows_of(&m.in_b, h, vh, vh_n).to_vec(),
                conv: ranges
                    .iter()
                    .flat_map(|&(a, n)| {
                        m.conv[a * cfg.conv_kernel..(a + n) * cfg.conv_kernel]
                            .iter()
                            .copied()
                    })
                    .collect(),
                a_log: m.a_log[vh..vh + vh_n].to_vec(),
                dt_bias: m.dt_bias[vh..vh + vh_n].to_vec(),
                out_norm: m.out_norm.clone(),
                out: columns_of(&m.out, cfg.value_width(), vh * vd, vh_n * vd),
            })
        }
        MixerWeights::Full(m) => {
            let hd = cfg.head_dim;
            let first = me * local.heads;
            let kv_first = first / (cfg.heads / cfg.kv_heads);
            MixerWeights::Full(FullWeights {
                q: rows_of(&m.q, h, first * 2 * hd, local.heads * 2 * hd).to_vec(),
                k: rows_of(&m.k, h, kv_first * hd, local.kv_heads * hd).to_vec(),
                v: rows_of(&m.v, h, kv_first * hd, local.kv_heads * hd).to_vec(),
                o: columns_of(&m.o, cfg.heads * hd, first * hd, local.heads * hd),
                q_norm: m.q_norm.clone(),
                k_norm: m.k_norm.clone(),
            })
        }
    };
    let e = &w.experts;
    let (width, shared) = (cfg.width, cfg.shared_width);
    let (n0, n) = (me * local.width, local.width);
    let (s0, sn) = (me * local.shared_width, local.shared_width);
    Ok(Qwen36Layer {
        norm: w.norm.clone(),
        mixer,
        experts_norm: w.experts_norm.clone(),
        experts: ExpertsWeights {
            router: e.router.clone(),
            gate_up: e
                .gate_up
                .chunks_exact(2 * width * h)
                .flat_map(|g| {
                    rows_of(g, h, n0, n)
                        .iter()
                        .chain(rows_of(g, h, width + n0, n))
                        .copied()
                })
                .collect(),
            down: e
                .down
                .chunks_exact(h * width)
                .flat_map(|d| columns_of(d, width, n0, n))
                .collect(),
            shared_gate: rows_of(&e.shared_gate, h, s0, sn).to_vec(),
            shared_up: rows_of(&e.shared_up, h, s0, sn).to_vec(),
            shared_down: columns_of(&e.shared_down, shared, s0, sn),
            shared_scalar: e.shared_scalar.clone(),
        },
    })
}

/// What node `me` of `nodes` holds of the weights of layer `index`, made of what the nodes `me * k .. (me + 1) * k` of a ring of `k * nodes` hold of it (`parts`, in that order): the words `share_of_layer` (with
/// `split`, `share_of_layer_split`) cuts from the whole layer, without the whole layer. `cfg`: the whole model's sizes. `parts_split`: the parts were cut for a split attention. A split share cannot be made of
/// parts that are not (they lack the queries of the rest of their group). Parts that disagree about what every node holds whole, or about what nodes of a group both hold, are refused.
pub fn join_shares_of_layer(
    cfg: &Qwen36Config,
    index: usize,
    parts: &[&Qwen36Layer],
    me: usize,
    nodes: usize,
    parts_split: bool,
    split: bool,
) -> Result<Qwen36Layer> {
    let k = parts.len();
    let target = if split {
        split_attention_config(cfg, me, nodes)?.0
    } else {
        share_config(cfg, me, nodes)?
    };
    if k == 0 {
        return Err(EngineError::InvalidConfig(
            "a share is made of one part or more",
        ));
    }
    let finer = nodes
        .checked_mul(k)
        .ok_or(EngineError::InvalidConfig("too many parts"))?;
    let block = *cfg
        .blocks
        .get(index)
        .ok_or(EngineError::InvalidConfig("more layers than the model has"))?;
    if split && !parts_split && block == Block::Full {
        return Err(EngineError::InvalidConfig(
            "a split attention's share cannot be made of shares that are not split",
        ));
    }
    // the sizes of each part, against which its arrays are checked
    let fine = share_config(cfg, me * k, finer)?;
    for (j, part) in parts.iter().enumerate() {
        let sizes = if parts_split && block == Block::Full {
            split_attention_config(cfg, me * k + j, finer)?.0
        } else {
            share_config(cfg, me * k + j, finer)?
        };
        check_layer(&sizes, index, part)?;
    }
    let first = parts[0];
    let (h, e) = (cfg.hidden, cfg.experts);
    let mixer = match &first.mixer {
        MixerWeights::Linear(_) => {
            let m: Vec<&LinearWeights> = parts
                .iter()
                .filter_map(|p| {
                    if let MixerWeights::Linear(m) = &p.mixer {
                        Some(m)
                    } else {
                        None
                    }
                })
                .collect();
            // the channels of a node: the q of its key heads, their k, the v of its value heads
            let sections = [
                fine.key_heads * cfg.key_dim,
                fine.key_heads * cfg.key_dim,
                fine.value_heads * cfg.value_dim,
            ];
            MixerWeights::Linear(LinearWeights {
                in_qkv: join_sections(
                    &m.iter().map(|m| &m.in_qkv[..]).collect::<Vec<_>>(),
                    &sections,
                    h,
                ),
                in_z: join_rows(m.iter().map(|m| &m.in_z)),
                in_a: join_rows(m.iter().map(|m| &m.in_a)),
                in_b: join_rows(m.iter().map(|m| &m.in_b)),
                conv: join_sections(
                    &m.iter().map(|m| &m.conv[..]).collect::<Vec<_>>(),
                    &sections,
                    cfg.conv_kernel,
                ),
                a_log: join_rows(m.iter().map(|m| &m.a_log)),
                dt_bias: join_rows(m.iter().map(|m| &m.dt_bias)),
                out_norm: held_whole(m.iter().map(|m| &m.out_norm[..]), |v| v.to_bits())?,
                out: side_by_side(&m.iter().map(|m| &m.out[..]).collect::<Vec<_>>(), h),
            })
        }
        MixerWeights::Full(_) => {
            let m: Vec<&FullWeights> = parts
                .iter()
                .filter_map(|p| {
                    if let MixerWeights::Full(m) = &p.mixer {
                        Some(m)
                    } else {
                        None
                    }
                })
                .collect();
            let (hd, group) = (cfg.head_dim, cfg.heads / cfg.kv_heads);
            // the query heads and the key/value heads each part holds, by their numbers in the whole model
            let holds = |j: usize| -> Result<(std::ops::Range<usize>, std::ops::Range<usize>)> {
                let p = me * k + j;
                Ok(if parts_split {
                    let (sizes, place) = split_attention_config(cfg, p, finer)?;
                    let g = p / place.of;
                    (g * sizes.heads..(g + 1) * sizes.heads, g..g + 1)
                } else {
                    let sizes = share_config(cfg, p, finer)?;
                    let at = p * sizes.heads;
                    (
                        at..at + sizes.heads,
                        at / group..at / group + sizes.kv_heads,
                    )
                })
            };
            let held: Vec<_> = (0..k).map(holds).collect::<Result<_>>()?;
            let (heads, kvs) = if split {
                let g = me / split_attention_config(cfg, me, nodes)?.1.of;
                (g * target.heads..(g + 1) * target.heads, g..g + 1)
            } else {
                let at = me * target.heads;
                (
                    at..at + target.heads,
                    at / group..at / group + target.kv_heads,
                )
            };
            // for every head asked for, the first part that holds it; every other part that holds it must hold the same
            let queries: Vec<(usize, usize)> = heads
                .clone()
                .map(|t| {
                    held.iter()
                        .position(|(q, _)| q.contains(&t))
                        .map(|j| (j, t - held[j].0.start))
                        .ok_or(EngineError::InvalidConfig(
                            "no part holds one of the share's heads",
                        ))
                })
                .collect::<Result<_>>()?;
            let keys: Vec<(usize, usize)> = kvs
                .clone()
                .map(|c| {
                    held.iter()
                        .position(|(_, kv)| kv.contains(&c))
                        .map(|j| (j, c - held[j].1.start))
                        .ok_or(EngineError::InvalidConfig(
                            "no part holds one of the share's key heads",
                        ))
                })
                .collect::<Result<_>>()?;
            for (j, (q, kv)) in held.iter().enumerate() {
                for (t, &(from, at)) in heads.clone().zip(&queries) {
                    if q.contains(&t)
                        && rows_of(&m[j].q, h, (t - q.start) * 2 * hd, 2 * hd)
                            != rows_of(&m[from].q, h, at * 2 * hd, 2 * hd)
                    {
                        return Err(EngineError::InvalidConfig(
                            "two parts hold different weights of one head",
                        ));
                    }
                }
                for (c, &(from, at)) in kvs.clone().zip(&keys) {
                    if kv.contains(&c)
                        && (rows_of(&m[j].k, h, (c - kv.start) * hd, hd)
                            != rows_of(&m[from].k, h, at * hd, hd)
                            || rows_of(&m[j].v, h, (c - kv.start) * hd, hd)
                                != rows_of(&m[from].v, h, at * hd, hd))
                    {
                        return Err(EngineError::InvalidConfig(
                            "two parts hold different weights of one key head",
                        ));
                    }
                }
            }
            let mut o = Vec::with_capacity(h * heads.len() * hd);
            for r in 0..h {
                for &(j, at) in &queries {
                    let cols = held[j].0.len() * hd;
                    o.extend_from_slice(&m[j].o[r * cols + at * hd..r * cols + (at + 1) * hd]);
                }
            }
            MixerWeights::Full(FullWeights {
                q: queries
                    .iter()
                    .flat_map(|&(j, at)| rows_of(&m[j].q, h, at * 2 * hd, 2 * hd).iter().copied())
                    .collect(),
                k: keys
                    .iter()
                    .flat_map(|&(j, at)| rows_of(&m[j].k, h, at * hd, hd).iter().copied())
                    .collect(),
                v: keys
                    .iter()
                    .flat_map(|&(j, at)| rows_of(&m[j].v, h, at * hd, hd).iter().copied())
                    .collect(),
                o,
                q_norm: held_whole(m.iter().map(|m| &m.q_norm[..]), |v| v.to_bits())?,
                k_norm: held_whole(m.iter().map(|m| &m.k_norm[..]), |v| v.to_bits())?,
            })
        }
    };
    let x: Vec<&ExpertsWeights> = parts.iter().map(|p| &p.experts).collect();
    Ok(Qwen36Layer {
        norm: held_whole(parts.iter().map(|p| &p.norm[..]), |v| v.to_bits())?,
        mixer,
        experts_norm: held_whole(parts.iter().map(|p| &p.experts_norm[..]), |v| v.to_bits())?,
        experts: ExpertsWeights {
            router: held_whole(x.iter().map(|x| &x.router[..]), |&v| v)?,
            // an expert's gate rows of every part, then its up rows of every part
            gate_up: side_by_side(&x.iter().map(|x| &x.gate_up[..]).collect::<Vec<_>>(), 2 * e),
            down: side_by_side(&x.iter().map(|x| &x.down[..]).collect::<Vec<_>>(), e * h),
            shared_gate: join_rows(x.iter().map(|x| &x.shared_gate)),
            shared_up: join_rows(x.iter().map(|x| &x.shared_up)),
            shared_down: side_by_side(&x.iter().map(|x| &x.shared_down[..]).collect::<Vec<_>>(), h),
            shared_scalar: held_whole(x.iter().map(|x| &x.shared_scalar[..]), |v| v.to_bits())?,
        },
    })
}

/// `join_shares_of_layer` for the draft head: its layer joined; the joining matrix and the norms are whole in every part.
pub fn join_shares_of_draft_head(
    cfg: &Qwen36Config,
    parts: &[&Qwen36MtpWeights],
    me: usize,
    nodes: usize,
    parts_split: bool,
    split: bool,
) -> Result<Qwen36MtpWeights> {
    let layers: Vec<&Qwen36Layer> = parts.iter().map(|p| &p.layer).collect();
    let layer = join_shares_of_layer(
        &draft_config(cfg),
        0,
        &layers,
        me,
        nodes,
        parts_split,
        split,
    )?;
    Ok(Qwen36MtpWeights {
        embedding_norm: held_whole(parts.iter().map(|p| &p.embedding_norm[..]), |v| v.to_bits())?,
        hidden_norm: held_whole(parts.iter().map(|p| &p.hidden_norm[..]), |v| v.to_bits())?,
        join: held_whole(parts.iter().map(|p| &p.join[..]), |&v| v)?,
        layer,
        norm: held_whole(parts.iter().map(|p| &p.norm[..]), |v| v.to_bits())?,
    })
}

/// The parts' arrays one after the other: whole rows of each.
fn join_rows<'a, T: Copy + 'a>(parts: impl Iterator<Item = &'a Vec<T>>) -> Vec<T> {
    parts.flat_map(|p| p.iter().copied()).collect()
}

/// Arrays of `rows` rows each, side by side: row after row, each part's piece of it.
fn side_by_side<T: Copy>(parts: &[&[T]], rows: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for r in 0..rows {
        for part in parts {
            let cols = part.len() / rows;
            out.extend_from_slice(&part[r * cols..(r + 1) * cols]);
        }
    }
    out
}

/// Arrays made of `sections` one after the other (their rows in each part, `width` values a row): the first section of every part, then the second of every part, and so on.
fn join_sections<T: Copy>(parts: &[&[T]], sections: &[usize], width: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    let mut at = 0;
    for &rows in sections {
        for part in parts {
            out.extend_from_slice(&part[at * width..(at + rows) * width]);
        }
        at += rows;
    }
    out
}

/// What every node holds whole, from the first part; the others must hold the same bits.
fn held_whole<'a, T: Copy + 'a, B: PartialEq>(
    mut parts: impl Iterator<Item = &'a [T]>,
    bits: impl Fn(&T) -> B,
) -> Result<Vec<T>> {
    let first = parts.next().ok_or(EngineError::InvalidConfig(
        "a share is made of one part or more",
    ))?;
    if parts.any(|p| p.len() != first.len() || p.iter().zip(first).any(|(a, b)| bits(a) != bits(b)))
    {
        return Err(EngineError::InvalidConfig(
            "the parts are not of the same weights",
        ));
    }
    Ok(first.to_vec())
}

/// The weights of layer `index` against the sizes of `cfg`.
fn check_layer(cfg: &Qwen36Config, index: usize, w: &Qwen36Layer) -> Result<()> {
    let h = cfg.hidden;
    let block = *cfg
        .blocks
        .get(index)
        .ok_or(EngineError::InvalidConfig("more layers than the model has"))?;
    check_len(h, w.norm.len())?;
    check_len(h, w.experts_norm.len())?;
    match (block, &w.mixer) {
        (Block::Linear, MixerWeights::Linear(m)) => {
            let (channels, values, heads) =
                (cfg.conv_channels(), cfg.value_width(), cfg.value_heads);
            check_len(channels * h, m.in_qkv.len())?;
            check_len(values * h, m.in_z.len())?;
            check_len(heads * h, m.in_a.len())?;
            check_len(heads * h, m.in_b.len())?;
            check_len(channels * cfg.conv_kernel, m.conv.len())?;
            check_len(heads, m.a_log.len())?;
            check_len(heads, m.dt_bias.len())?;
            check_len(cfg.value_dim, m.out_norm.len())?;
            check_len(h * values, m.out.len())?;
        }
        (Block::Full, MixerWeights::Full(m)) => {
            let (hd, q, kv) = (
                cfg.head_dim,
                cfg.heads * cfg.head_dim,
                cfg.kv_heads * cfg.head_dim,
            );
            check_len(2 * q * h, m.q.len())?;
            check_len(kv * h, m.k.len())?;
            check_len(kv * h, m.v.len())?;
            check_len(h * q, m.o.len())?;
            check_len(hd, m.q_norm.len())?;
            check_len(hd, m.k_norm.len())?;
        }
        _ => {
            return Err(EngineError::InvalidConfig(
                "a layer's weights are not of its kind",
            ));
        }
    }
    let e = &w.experts;
    check_len(cfg.experts * h, e.router.len())?;
    check_len(cfg.experts * 2 * cfg.width * h, e.gate_up.len())?;
    check_len(cfg.experts * h * cfg.width, e.down.len())?;
    check_len(cfg.shared_width * h, e.shared_gate.len())?;
    check_len(cfg.shared_width * h, e.shared_up.len())?;
    check_len(h * cfg.shared_width, e.shared_down.len())?;
    check_len(h, e.shared_scalar.len())
}

impl Layer {
    /// Layer `index` out of the weights of a share (`share_of_layer`; the whole layer for a ring of one): `cfg` is that share's sizes (`share_config`).
    fn build(cfg: &Qwen36Config, index: usize, w: &Qwen36Layer) -> Result<Layer> {
        check_layer(cfg, index, w)?;
        let h = cfg.hidden;
        let mixer = match &w.mixer {
            MixerWeights::Linear(m) => Mixer::Linear {
                inputs: Matrix::Words(
                    m.in_qkv
                        .iter()
                        .chain(&m.in_z)
                        .copied()
                        .collect::<Vec<_>>()
                        .into(),
                ),
                decays: m
                    .in_a
                    .iter()
                    .chain(&m.in_b)
                    .copied()
                    .collect::<Vec<_>>()
                    .into(),
                conv: m.conv.clone(),
                a_log: m.a_log.clone(),
                dt_bias: m.dt_bias.clone(),
                out_norm: m.out_norm.clone(),
                out: Matrix::Words(m.out.clone().into()),
                history: vec![0.; (cfg.conv_kernel - 1) * cfg.conv_channels()],
                state: Arc::new(vec![0.; cfg.value_heads * cfg.key_dim * cfg.value_dim]),
            },
            MixerWeights::Full(m) => Mixer::Full {
                q: Matrix::Words(m.q.clone().into()),
                k: Matrix::Words(m.k.clone().into()),
                v: Matrix::Words(m.v.clone().into()),
                o: Matrix::Words(m.o.clone().into()),
                q_norm: m.q_norm.clone(),
                k_norm: m.k_norm.clone(),
                // a share's query heads fall into its key/value heads in equal runs
                kv_of: (0..cfg.heads)
                    .map(|head| head / (cfg.heads / cfg.kv_heads))
                    .collect(),
                keys: Kept::F32(Vec::new()),
                values: Kept::F32(Vec::new()),
                split: None,
            },
        };
        let e = &w.experts;
        let (width, shared) = (cfg.width, cfg.shared_width);
        let experts = e
            .gate_up
            .chunks_exact(2 * width * h)
            .zip(e.down.chunks_exact(h * width))
            .map(|(g, d)| {
                (
                    Matrix::Words(g.into()),
                    Down::Rows(turned_columns(d, width, 0, width).into()),
                )
            })
            .collect();
        Ok(Layer {
            norm: w.norm.clone(),
            mixer,
            experts_norm: w.experts_norm.clone(),
            router: Matrix::Words(e.router.clone().into()),
            experts,
            shared: (
                Matrix::Words(
                    e.shared_gate
                        .iter()
                        .chain(&e.shared_up)
                        .copied()
                        .collect::<Vec<_>>()
                        .into(),
                ),
                Down::Rows(turned_columns(&e.shared_down, shared, 0, shared).into()),
            ),
            shared_scalar: e.shared_scalar.clone(),
        })
    }

    /// The bytes of the weights this share holds (the BF16 matrices and the float32 vectors).
    fn weight_bytes(&self) -> usize {
        let matrices = |m: &[&Matrix]| {
            m.iter()
                .map(|m| match m {
                    Matrix::Words(w) => w.len() * 2,
                    Matrix::Int(i) => i.bytes(),
                })
                .sum::<usize>()
        };
        let words = |w: &[&Words]| w.iter().map(|w| w.len() * 2).sum::<usize>();
        let down = |d: &Down| match d {
            Down::Rows(w) => w.len() * 2,
            Down::Int(m) => m.bytes(),
        };
        let floats = |f: &[&Vec<f32>]| f.iter().map(|f| f.len() * 4).sum::<usize>();
        let mixer = match &self.mixer {
            Mixer::Linear {
                inputs,
                decays,
                conv,
                a_log,
                dt_bias,
                out_norm,
                out,
                ..
            } => {
                matrices(&[inputs, out])
                    + words(&[decays])
                    + floats(&[conv, a_log, dt_bias, out_norm])
            }
            Mixer::Full {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                split,
                ..
            } => {
                let others: usize = split
                    .iter()
                    .flat_map(|split| split.others.iter().flatten())
                    .map(|(q, o)| matrices(&[q, o]))
                    .sum();
                matrices(&[q, k, v, o]) + others + floats(&[q_norm, k_norm])
            }
        };
        let experts: usize = self
            .experts
            .iter()
            .map(|(gate_up, d)| matrices(&[gate_up]) + down(d))
            .sum();
        mixer
            + experts
            + matrices(&[&self.shared.0])
            + down(&self.shared.1)
            + matrices(&[&self.router])
            + floats(&[&self.norm, &self.experts_norm, &self.shared_scalar])
    }

    /// Puts on the integer kernel the parts asked for (`IntParts`, as the Nano's: `routed` and `shared` the experts' gate and up at 4 bits, `mamba` the linear attention's matrices and `attention` the full attention's at their
    /// bits); the down rows, the head, the decay's projections and the router stay as they are. An approximation: its quality on this model has not been measured.
    fn convert_to_integers(&mut self, cfg: &Qwen36Config, parts: IntParts) -> Result<()> {
        let h = cfg.hidden;
        let bits = |b: u8| if b == 0 { 4 } else { b };
        match &mut self.mixer {
            Mixer::Linear { inputs, out, .. } if parts.mamba => {
                inputs.convert_to_int(
                    cfg.conv_channels() + cfg.value_width(),
                    h,
                    bits(parts.mamba_bits),
                )?;
                out.convert_to_int(h, cfg.value_width(), bits(parts.mamba_bits))?;
            }
            Mixer::Full {
                q,
                k,
                v,
                o,
                kv_of,
                split,
                ..
            } if parts.attention => {
                let (qw, kvw) = (kv_of.len() * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                // each node's matrices on their own, so that a split holds them to the bit as the node that has them whole
                for (q, o) in split
                    .iter_mut()
                    .flat_map(|split| split.others.iter_mut().flatten())
                {
                    q.convert_to_int(2 * qw, h, bits(parts.attention_bits))?;
                    o.convert_to_int(h, qw, bits(parts.attention_bits))?;
                }
                q.convert_to_int(2 * qw, h, bits(parts.attention_bits))?;
                k.convert_to_int(kvw, h, bits(parts.attention_bits))?;
                v.convert_to_int(kvw, h, bits(parts.attention_bits))?;
                o.convert_to_int(h, qw, bits(parts.attention_bits))?;
            }
            _ => {}
        }
        if parts.routed {
            for (gate_up, _) in &mut self.experts {
                gate_up.convert_to_int(2 * cfg.width, h, 4)?;
            }
        }
        if parts.shared {
            self.shared.0.convert_to_int(2 * cfg.shared_width, h, 4)?;
        }
        Ok(())
    }

    /// Further parts on the integer kernel at 7 bits a code (one byte, half of BF16), each with its own quality question: the router and the experts' down projections. A down matrix whose share has a number of
    /// neurons that is not a multiple of 32 stays as it is.
    fn more_integers(&mut self, cfg: &Qwen36Config, router: bool, down: bool) -> Result<()> {
        let h = cfg.hidden;
        if router {
            self.router.convert_to_int(cfg.experts, h, 7)?;
        }
        if down {
            let to_int = |d: &mut Down, width: usize| -> Result<()> {
                if let Down::Rows(rows) = d
                    && width.is_multiple_of(32)
                {
                    // back from neuron by neuron to `[output][neuron]`
                    let matrix: Vec<u16> = turned_columns(rows, h, 0, h);
                    *d = Down::Int(Arc::new(IntMatrix::from_words_bits(h, width, 7, &matrix)?));
                }
                Ok(())
            };
            for (_, d) in &mut self.experts {
                to_int(d, cfg.width)?;
            }
            to_int(&mut self.shared.1, cfg.shared_width)?;
        }
        Ok(())
    }

    /// Takes a full-attention layer's caches back to what they hold of the first `positions` positions.
    fn shrink(&mut self, cfg: &Qwen36Config, positions: usize) {
        let hd = cfg.head_dim;
        match &mut self.mixer {
            Mixer::Full { split: Some(_), .. } => self.shrink_split(positions, hd),
            Mixer::Full { keys, values, .. } => {
                keys.truncate(positions * cfg.kv_heads * hd);
                values.truncate(positions * cfg.kv_heads * hd);
            }
            Mixer::Linear { .. } => {}
        }
    }

    fn reset(&mut self) {
        match &mut self.mixer {
            Mixer::Linear { history, state, .. } => {
                history.fill(0.);
                match Arc::get_mut(state) {
                    Some(own) => own.fill(0.),
                    None => *state = Arc::new(vec![0.; state.len()]),
                }
            }
            Mixer::Full {
                keys,
                values,
                split,
                ..
            } => {
                keys.truncate(0);
                values.truncate(0);
                if let Some(split) = split {
                    split.keys.truncate(0);
                    split.values.truncate(0);
                    split.tally = AttentionTally::default();
                }
            }
        }
    }

    /// The keys and values of the normed rows `x` (`rows * hidden`, the positions from `first` on) added to a full attention's caches as `mix` adds them, and nothing else: no query, no attention, no output. For a layer
    /// that is the last of its stack, whose rows are read only for what a later row will attend to (the draft head's). `false`, nothing done: not a full attention, or a split one that would read beyond its length.
    fn append_cache(
        &mut self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        first: usize,
        threads: usize,
    ) -> Result<bool> {
        let h = cfg.hidden;
        let Mixer::Full {
            k,
            v,
            k_norm,
            keys,
            values,
            split,
            ..
        } = &mut self.mixer
        else {
            return Ok(false);
        };
        if split
            .as_ref()
            .is_some_and(|split| first + rows > split.from)
        {
            return Ok(false);
        }
        let (nkv, hd) = (cfg.kv_heads, cfg.head_dim);
        let kv_width = nkv * hd;
        let new_keys = k.project_rows(h, kv_width, x, rows, threads)?;
        let new_values = v.project_rows(h, kv_width, x, rows, threads)?;
        let mut turned = vec![0_f32; hd];
        for r in 0..rows {
            for kv in 0..nkv {
                centred_norm(
                    &new_keys[r * kv_width + kv * hd..r * kv_width + (kv + 1) * hd],
                    k_norm,
                    cfg.eps,
                    &mut turned,
                );
                rotate(&mut turned, cfg.rotary_dim, first + r, cfg.rope_theta);
                keys.extend(&turned);
            }
            values.extend(&new_values[r * kv_width..(r + 1) * kv_width]);
        }
        Ok(true)
    }

    /// This share's partial output of the mixer for the normed rows `x` (`rows * hidden`; the next positions, the first of them `first`), which grows the layer's state. The sum of the shares' partials is the mixer's output.
    /// `cfg` is the share's (`share_config`). `attention_threads`: the threads a full attention with one query head shares that head's work among.
    fn mix(
        &mut self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        first: usize,
        threads: usize,
        attention_threads: usize,
    ) -> Result<Vec<f32>> {
        self.mix_keeping(
            cfg,
            x,
            rows,
            first,
            threads,
            attention_threads,
            &mut [],
            &mut Vec::new(),
        )
    }

    /// `mix`, where a linear layer also adds to `keep[r]` (`Mixer::mix_keeping`).
    #[allow(clippy::too_many_arguments)]
    fn mix_keeping(
        &mut self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        first: usize,
        threads: usize,
        attention_threads: usize,
        keep: &mut [Vec<Snap>],
        pool: &mut Vec<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        self.mixer
            .mix_keeping(cfg, x, rows, first, threads, attention_threads, keep, pool)
    }

    /// The layer's mixer, which grows the sequence's state, apart from what the experts only read: for passes computed by lanes (`ring`), where one thread's rows are in a layer's mixer while another's are in its experts.
    fn apart(&mut self) -> LayerApart<'_> {
        let Layer {
            norm,
            mixer,
            experts_norm,
            router,
            experts,
            shared,
            shared_scalar,
        } = self;
        LayerApart {
            norm,
            mixer,
            experts_norm,
            experts: ExpertsOf {
                router,
                experts,
                shared,
                shared_scalar,
            },
        }
    }

    /// Layer `index` of a node of a split attention: `w` holds the queries and output columns of every node of its group (`share_of_layer_split`); `cfg` is the share's.
    pub(crate) fn build_split(
        cfg: &Qwen36Config,
        index: usize,
        w: &Qwen36Layer,
        of: AttentionSplit,
    ) -> Result<Layer> {
        check_layer(
            &Qwen36Config {
                heads: of.of * cfg.heads,
                ..cfg.clone()
            },
            index,
            w,
        )?;
        let MixerWeights::Full(group) = &w.mixer else {
            return Err(EngineError::InvalidConfig("only a full attention is split"));
        };
        let (h, own) = (cfg.hidden, cfg.heads * cfg.head_dim);
        let queries = |node: usize| rows_of(&group.q, h, node * 2 * own, 2 * own).to_vec();
        let outputs = |node: usize| columns_of(&group.o, of.of * own, node * own, own);
        let e = &w.experts;
        let experts = ExpertsWeights {
            router: e.router.clone(),
            gate_up: e.gate_up.clone(),
            down: e.down.clone(),
            shared_gate: e.shared_gate.clone(),
            shared_up: e.shared_up.clone(),
            shared_down: e.shared_down.clone(),
            shared_scalar: e.shared_scalar.clone(),
        };
        let mine = FullWeights {
            q: queries(of.place),
            k: group.k.clone(),
            v: group.v.clone(),
            o: outputs(of.place),
            q_norm: group.q_norm.clone(),
            k_norm: group.k_norm.clone(),
        };
        let mut layer = Layer::build(
            cfg,
            index,
            &Qwen36Layer {
                norm: w.norm.clone(),
                mixer: MixerWeights::Full(mine),
                experts_norm: w.experts_norm.clone(),
                experts,
            },
        )?;
        if let Mixer::Full { split, .. } = &mut layer.mixer {
            let others = (0..of.of)
                .map(|node| {
                    (node != of.place).then(|| {
                        (
                            Matrix::Words(queries(node).into()),
                            Matrix::Words(outputs(node).into()),
                        )
                    })
                })
                .collect();
            *split = Some(Box::new(Split {
                of,
                from: SPLIT_ATTENTION_AFTER,
                others,
                keys: Kept::F32(Vec::new()),
                values: Kept::F32(Vec::new()),
                skip: 0.,
                tally: AttentionTally::default(),
                scratch: attention::Scratch::default(),
            }));
        }
        Ok(layer)
    }

    pub(crate) fn split(&self) -> Option<&Split> {
        match &self.mixer {
            Mixer::Full { split, .. } => split.as_deref(),
            Mixer::Linear { .. } => None,
        }
    }

    pub(crate) fn split_mut(&mut self) -> Option<&mut Split> {
        match &mut self.mixer {
            Mixer::Full { split, .. } => split.as_deref_mut(),
            Mixer::Linear { .. } => None,
        }
    }

    /// Takes a split attention's caches back to what they hold of the first `positions` positions (the layer's own cache was taken back by lengths).
    pub(crate) fn shrink_split(&mut self, positions: usize, hd: usize) {
        if let Mixer::Full {
            keys,
            values,
            split: Some(split),
            ..
        } = &mut self.mixer
        {
            keys.truncate(positions.min(split.from) * hd);
            values.truncate(positions.min(split.from) * hd);
            let own = if positions > split.from {
                split.of.kept_of(positions) * hd
            } else {
                0
            };
            split.keys.truncate(own);
            split.values.truncate(own);
        }
    }

    /// The keys and values of the normed rows `x` (row `i` at position `places[i]`) as a full attention keeps them: per row `kv_heads * head_dim` keys, normed and turned, then as many values (PERF-333).
    pub(crate) fn keys_and_values(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        places: &[usize],
        threads: usize,
    ) -> Result<Vec<f32>> {
        let Mixer::Full { k, v, k_norm, .. } = &self.mixer else {
            return Err(EngineError::InvalidConfig("not a full attention"));
        };
        let (h, nkv, hd, rows) = (cfg.hidden, cfg.kv_heads, cfg.head_dim, places.len());
        let kv_width = nkv * hd;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let keys = k.project_rows(h, kv_width, x, rows, threads)?;
        let values = v.project_rows(h, kv_width, x, rows, threads)?;
        let mut out = vec![0_f32; rows * 2 * kv_width];
        for (r, out) in out.chunks_exact_mut(2 * kv_width).enumerate() {
            for kv in 0..nkv {
                let turned = &mut out[kv * hd..(kv + 1) * hd];
                centred_norm(
                    &keys[r * kv_width + kv * hd..r * kv_width + (kv + 1) * hd],
                    k_norm,
                    cfg.eps,
                    turned,
                );
                rotate(turned, cfg.rotary_dim, places[r], cfg.rope_theta);
            }
            out[kv_width..].copy_from_slice(&values[r * kv_width..(r + 1) * kv_width]);
        }
        Ok(out)
    }

    /// Adds to a split attention's caches what `keys_and_values` gave for the positions `first..first + rows` (PERF-333): `below`, for every position under the split's length, in order, to the cache the group keeps
    /// whole; `own`, for this node's own positions from that length on, in order, to its split cache (filled from the whole one first, as `attend_own` fills it). The caches `mix` and `attend_own` would leave.
    pub(crate) fn keep_of_split(
        &mut self,
        cfg: &Qwen36Config,
        first: usize,
        rows: usize,
        below: &[f32],
        own: &[f32],
    ) -> Result<()> {
        let hd = cfg.head_dim;
        let kv_width = cfg.kv_heads * hd;
        let Mixer::Full {
            keys,
            values,
            split: Some(split),
            ..
        } = &mut self.mixer
        else {
            return Err(EngineError::InvalidConfig("not a split attention"));
        };
        let whole = split.from.saturating_sub(first).min(rows);
        let mine = (whole..rows)
            .filter(|r| (first + r) % split.of.of == split.of.place)
            .count();
        check_len(whole * 2 * kv_width, below.len())?;
        check_len(mine * 2 * kv_width, own.len())?;
        for row in below.chunks_exact(2 * kv_width) {
            keys.extend(&row[..kv_width]);
            values.extend(&row[kv_width..]);
        }
        if rows > whole {
            let Split {
                of,
                from,
                keys: own_keys,
                values: own_values,
                ..
            } = &mut **split;
            take_own_below(*of, *from, hd, (keys, values), (own_keys, own_values))?;
            for row in own.chunks_exact(2 * kv_width) {
                own_keys.extend(&row[..kv_width]);
                own_values.extend(&row[kv_width..]);
            }
        }
        Ok(())
    }

    /// The first half of a split attention over the normed rows `x`. The rows below the split's length are computed whole, as without a split. For the others the keys and values of the rows whose positions are this
    /// node's are projected and kept, and every head of the group reads this node's positions.
    pub(crate) fn attend_own(
        &mut self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        first: usize,
        threads: usize,
        attention_threads: usize,
    ) -> Result<OwnAttention> {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let from = self
            .split()
            .ok_or(EngineError::InvalidConfig("not a split attention"))?
            .from;
        let below = from.saturating_sub(first).min(rows);
        let whole = if below > 0 {
            self.mix(
                cfg,
                &x[..below * h],
                below,
                first,
                threads,
                attention_threads,
            )?
        } else {
            Vec::new()
        };
        let (x, rows, first) = (&x[below * h..], rows - below, first + below);
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            keys,
            values,
            split: Some(split),
            ..
        } = &mut self.mixer
        else {
            return Err(EngineError::InvalidConfig("not a split attention"));
        };
        if rows == 0 {
            return Ok(OwnAttention {
                whole,
                context: Vec::new(),
                table: Vec::new(),
                rows: 0,
            });
        }
        let Split {
            of,
            others,
            keys: own_keys,
            values: own_values,
            skip,
            tally,
            scratch,
            ..
        } = &mut **split;
        let (of, lh, skip) = (*of, cfg.heads, *skip);
        let nh = of.of * lh;
        let scale = 1. / (hd as f32).sqrt();
        // the positions below the split's length that are this node's, taken from the whole cache when the context passes it
        take_own_below(of, from, hd, (keys, values), (own_keys, own_values))?;
        // every head of the group is asked: the queries of each node's heads, from its matrix
        let mut queries = Vec::with_capacity(of.of);
        for other in others.iter() {
            let matrix = other.as_ref().map_or(&*q, |(q, _)| q);
            queries.push(matrix.project_rows(h, 2 * lh * hd, x, rows, threads)?);
        }
        let own: Vec<usize> = (0..rows)
            .filter(|r| (first + r) % of.of == of.place)
            .collect();
        let mine: Vec<f32> = own
            .iter()
            .flat_map(|&r| x[r * h..(r + 1) * h].iter().copied())
            .collect();
        let (new_keys, new_values) = if own.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            (
                k.project_rows(h, hd, &mine, own.len(), threads)?,
                v.project_rows(h, hd, &mine, own.len(), threads)?,
            )
        };
        // the pass's own keys and values first; each row then sees those up to its own position
        let mut turned = vec![0_f32; hd];
        let mut seen = Vec::with_capacity(rows);
        let mut next = 0;
        for r in 0..rows {
            if own.get(next) == Some(&r) {
                centred_norm(
                    &new_keys[next * hd..(next + 1) * hd],
                    k_norm,
                    cfg.eps,
                    &mut turned,
                );
                rotate(&mut turned, cfg.rotary_dim, first + r, cfg.rope_theta);
                own_keys.extend(&turned);
                own_values.extend(&new_values[next * hd..(next + 1) * hd]);
                next += 1;
            }
            seen.push(own_keys.len() / hd);
        }
        let mut context = vec![0_f32; rows * nh * hd];
        let mut table = vec![0_f32; rows * of.of * nh * 2];
        // head `g` of the group is head `g % lh` of node `g / lh`
        let gate_at = |r: usize, head: usize| r * 2 * lh * hd + (head % lh) * 2 * hd;
        // the rows of a group read the positions together, a block at a time
        let together = attention::ROW_GROUP;
        let mut asked = vec![0_f32; together.min(rows) * nh * hd];
        let mut slots = vec![0_f32; together.min(rows) * nh * 2];
        for (group, context) in context.chunks_mut(together * nh * hd).enumerate() {
            let start = group * together;
            let n = context.len() / (nh * hd);
            let (asked, slots) = (&mut asked[..n * nh * hd], &mut slots[..n * nh * 2]);
            for (i, asked) in asked.chunks_exact_mut(nh * hd).enumerate() {
                for (head, asked) in asked.chunks_exact_mut(hd).enumerate() {
                    let at = gate_at(start + i, head);
                    centred_norm(&queries[head / lh][at..at + hd], q_norm, cfg.eps, asked);
                    rotate(asked, cfg.rotary_dim, first + start + i, cfg.rope_theta);
                }
            }
            slots.fill(0.);
            match (&*own_keys, &*own_values) {
                (Kept::F32(k), Kept::F32(v)) => {
                    let each: Vec<_> = asked
                        .chunks_exact(nh * hd)
                        .zip(&seen[start..])
                        .map(|(queries, &seen)| {
                            attention::Upto(
                                attention::WordPositions {
                                    queries,
                                    keys: k,
                                    values: v,
                                    hd,
                                    scale,
                                },
                                seen,
                            )
                        })
                        .collect();
                    attention::attend_rows(
                        &each,
                        hd,
                        nh,
                        skip,
                        scratch,
                        context,
                        slots,
                        attention_threads,
                        tally,
                    );
                }
                (Kept::Bf16(k), Kept::Bf16(v)) => {
                    let each: Vec<_> = asked
                        .chunks_exact(nh * hd)
                        .zip(&seen[start..])
                        .map(|(queries, &seen)| {
                            attention::Upto(
                                attention::WordPositions {
                                    queries,
                                    keys: k,
                                    values: v,
                                    hd,
                                    scale,
                                },
                                seen,
                            )
                        })
                        .collect();
                    attention::attend_rows(
                        &each,
                        hd,
                        nh,
                        skip,
                        scratch,
                        context,
                        slots,
                        attention_threads,
                        tally,
                    );
                }
                (Kept::Int8(k), Kept::Int8(v)) => {
                    let each: Vec<_> = asked
                        .chunks_exact(nh * hd)
                        .zip(&seen[start..])
                        .map(|(queries, &seen)| {
                            attention::Upto(
                                attention::BytePositions::new(queries, k, v, scale, (1, 0)),
                                seen,
                            )
                        })
                        .collect();
                    attention::attend_rows(
                        &each,
                        hd,
                        nh,
                        skip,
                        scratch,
                        context,
                        slots,
                        attention_threads,
                        tally,
                    );
                }
                _ => unreachable!("a layer keeps its keys and values alike"),
            }
            for (i, (read, slot)) in context
                .chunks_exact_mut(nh * hd)
                .zip(slots.chunks_exact(nh * 2))
                .enumerate()
            {
                let r = start + i;
                table[(r * of.of + of.place) * nh * 2..][..nh * 2].copy_from_slice(slot);
                for (head, read) in read.chunks_exact_mut(hd).enumerate() {
                    let at = gate_at(r, head);
                    for (value, &g) in read
                        .iter_mut()
                        .zip(&queries[head / lh][at + hd..at + 2 * hd])
                    {
                        *value *= sigmoid(g);
                    }
                }
            }
        }
        Ok(OwnAttention {
            whole,
            context,
            table,
            rows,
        })
    }

    /// The second half, with `own.table` summed among the group: each head's part is weighed by this node's share of the softmax and goes through the output columns of the node whose head it is. The rows read whole
    /// come first in what is given back.
    pub(crate) fn finish_attention(
        &self,
        cfg: &Qwen36Config,
        mut own: OwnAttention,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let Mixer::Full {
            o,
            split: Some(split),
            ..
        } = &self.mixer
        else {
            return Err(EngineError::InvalidConfig("not a split attention"));
        };
        if own.rows == 0 {
            return Ok(own.whole);
        }
        let (h, hd, lh, of) = (cfg.hidden, cfg.head_dim, cfg.heads, split.of);
        let nh = of.of * lh;
        for r in 0..own.rows {
            let row = &own.table[r * of.of * nh * 2..(r + 1) * of.of * nh * 2];
            for head in 0..nh {
                let at =
                    |node: usize| (row[(node * nh + head) * 2], row[(node * nh + head) * 2 + 1]);
                let top = (0..of.of).fold(NOTHING, |m, node| m.max(at(node).0));
                let sum: f32 = (0..of.of).map(at).map(|(m, z)| z * (m - top).exp()).sum();
                let factor = (at(of.place).0 - top).exp() / sum;
                own.context[(r * nh + head) * hd..(r * nh + head + 1) * hd]
                    .iter_mut()
                    .for_each(|v| *v *= factor);
            }
        }
        let mut out = vec![0_f32; own.rows * h];
        for (node, other) in split.others.iter().enumerate() {
            let matrix = other.as_ref().map_or(o, |(_, o)| o);
            let part: Vec<f32> = own
                .context
                .chunks_exact(nh * hd)
                .flat_map(|row| row[node * lh * hd..(node + 1) * lh * hd].iter().copied())
                .collect();
            for (out, projected) in
                out.iter_mut()
                    .zip(matrix.project_rows(lh * hd, h, &part, own.rows, threads)?)
            {
                *out += projected;
            }
        }
        own.whole.extend(out);
        Ok(own.whole)
    }

    /// This share's partial output of the experts for the normed rows `x`, and the experts each row took with their weights (`ExpertsOf::experts_partial`).
    fn experts_partial(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        threads: usize,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        self.experts_of().experts_partial(cfg, x, rows, threads)
    }

    fn experts_of(&self) -> ExpertsOf<'_> {
        ExpertsOf {
            router: &self.router,
            experts: &self.experts,
            shared: &self.shared,
            shared_scalar: &self.shared_scalar,
        }
    }
}

/// What a layer's mixer and its experts each need, borrowed apart (`Layer::apart`).
struct LayerApart<'a> {
    norm: &'a [f32],
    mixer: &'a mut Mixer,
    experts_norm: &'a [f32],
    experts: ExpertsOf<'a>,
}

/// The weights a layer's experts read: nothing of a sequence.
#[derive(Clone, Copy)]
struct ExpertsOf<'a> {
    router: &'a Matrix,
    /// `(gate_up, down)` of every expert (`Layer::experts`).
    experts: &'a [(Matrix, Down)],
    shared: &'a (Matrix, Down),
    shared_scalar: &'a [f32],
}

impl Mixer {
    /// This share's partial output of the mixer for the normed rows `x` (`rows * hidden`, the next positions from `first`), which grows the state; a linear layer also adds to `keep[r]`, for every row `r` it has one
    /// for, its history and state as that row leaves them: what the sequence goes back to if the rows after `r` are not so.
    #[allow(clippy::too_many_arguments)]
    fn mix_keeping(
        &mut self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        first: usize,
        threads: usize,
        attention_threads: usize,
        keep: &mut [Vec<Snap>],
        pool: &mut Vec<Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let h = cfg.hidden;
        match self {
            Mixer::Linear {
                inputs,
                decays,
                conv,
                a_log,
                dt_bias,
                out_norm,
                out,
                history,
                state,
            } => {
                let (channels, vw, kd, vd) = (
                    cfg.conv_channels(),
                    cfg.value_width(),
                    cfg.key_dim,
                    cfg.value_dim,
                );
                let (taps, ratio) = (cfg.conv_kernel, cfg.value_heads / cfg.key_heads);
                // per row: the channels of the convolution and then the output gate's values (`width` in all); the decay's values and then the rate's
                let width = channels + vw;
                let projected = inputs.project_rows(h, width, x, rows, threads)?;
                let rates = project_words(decays, h, 2 * cfg.value_heads, x, rows, 1);
                let mut context = vec![0_f32; rows * vw];
                let heads = cfg.value_heads;
                // A pass of many rows with no point between them to go back to, on two threads or more (PERF-301): each value head of the node on a thread, one after the other for ALL the rows (the state update is
                // sequential in the rows, not across the heads), instead of a fork and a join of the key heads for every row, which leaves a node of sixteen's one key head on one thread. The bits of the row-by-row way.
                let by_head = keep.is_empty()
                    && rows >= BY_HEAD_ROWS
                    && threads >= 2
                    && cfg.key_heads * ratio >= 2
                    && taps >= 2
                    && STATE_BY_HEAD.load(std::sync::atomic::Ordering::Relaxed);
                if by_head {
                    // the heads write the state in place: one held by a snapshot or a saved point is copied once for the pass
                    if Arc::strong_count(state) > 1 {
                        *state = Arc::new(state.as_ref().clone());
                    }
                    let own: &mut Vec<f32> = Arc::get_mut(state).expect("held by nobody else");
                    let units = cfg.key_heads * ratio;
                    let reads: Vec<Mutex<Vec<f32>>> =
                        (0..units).map(|_| Mutex::new(Vec::new())).collect();
                    let parts: Vec<Mutex<&mut [f32]>> =
                        own.chunks_exact_mut(kd * vd).map(Mutex::new).collect();
                    let before: &[f32] = history;
                    let (projected_rows, rate_rows): (&[f32], &[f32]) = (&projected, &rates);
                    // the `taps - 1` inputs before row `r` of the pass, the oldest first: the pass's own rows, and the history's for the first ones
                    let past_of = |r: usize, past: &mut [f32]| {
                        for i in 0..taps - 1 {
                            let back = taps - 1 - i;
                            let from = if r >= back {
                                &projected_rows[(r - back) * width..(r - back) * width + channels]
                            } else {
                                &before[(i + r) * channels..(i + r + 1) * channels]
                            };
                            past[i * channels..(i + 1) * channels].copy_from_slice(from);
                        }
                    };
                    each(units, threads, &|u| {
                        let mut state = parts[u].lock().expect("a head's state");
                        let (mut read, mut past) =
                            (vec![0_f32; rows * vd], vec![0_f32; (taps - 1) * channels]);
                        for r in 0..rows {
                            past_of(r, &mut past);
                            let (input, z) =
                                projected_rows[r * width..(r + 1) * width].split_at(channels);
                            linear_value_head(
                                cfg,
                                (u / ratio, u % ratio),
                                (input, z, &rate_rows[r * 2 * heads..(r + 1) * 2 * heads]),
                                (conv, &past),
                                (a_log, dt_bias, out_norm),
                                &mut state,
                                &mut read[r * vd..(r + 1) * vd],
                            );
                        }
                        *reads[u].lock().expect("a head's reads") = read;
                    });
                    drop(parts);
                    for (u, read) in reads.into_iter().enumerate() {
                        let read = read.into_inner().expect("a head's reads");
                        for r in 0..rows {
                            context[r * vw + u * vd..r * vw + (u + 1) * vd]
                                .copy_from_slice(&read[r * vd..(r + 1) * vd]);
                        }
                    }
                    // the history after the pass: the last `taps - 1` inputs
                    let mut next = vec![0_f32; (taps - 1) * channels];
                    past_of(rows, &mut next);
                    history.copy_from_slice(&next);
                }
                // one row after the other (each grows the state), and in a row the key heads, each with its value heads, side by side: they share nothing they write
                for r in 0..if by_head { 0 } else { rows } {
                    let (input, z) = projected[r * width..(r + 1) * width].split_at(channels);
                    let rate = &rates[r * 2 * heads..(r + 1) * 2 * heads];
                    linear_row(
                        cfg,
                        (input, z, rate),
                        (conv, a_log, dt_bias, out_norm),
                        history,
                        state,
                        &mut context[r * vw..(r + 1) * vw],
                        threads,
                        pool,
                    );
                    if let Some(keep) = keep.get_mut(r) {
                        keep.push((copied(history, pool), Arc::clone(state)));
                    }
                }
                out.project_rows(vw, h, &context, rows, threads)
            }
            Mixer::Full {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                kv_of,
                keys,
                values,
                split,
            } => {
                if split
                    .as_ref()
                    .is_some_and(|split| first + rows > split.from)
                {
                    return Err(EngineError::InvalidConfig(
                        "a split attention beyond its length is computed with the nodes of its group (attend_own, finish_attention)",
                    ));
                }
                let (nh, nkv, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
                let (q_width, kv_width) = (nh * hd, nkv * hd);
                let scale = 1. / (hd as f32).sqrt();
                let queries = q.project_rows(h, 2 * q_width, x, rows, threads)?;
                let new_keys = k.project_rows(h, kv_width, x, rows, threads)?;
                let new_values = v.project_rows(h, kv_width, x, rows, threads)?;
                let mut context = vec![0_f32; rows * q_width];
                let mut turned = vec![0_f32; hd];
                let (kv_of, q_norm): (&[usize], &[f32]) = (kv_of, q_norm);
                for r in 0..rows {
                    let position = first + r;
                    for kv in 0..nkv {
                        centred_norm(
                            &new_keys[r * kv_width + kv * hd..r * kv_width + (kv + 1) * hd],
                            k_norm,
                            cfg.eps,
                            &mut turned,
                        );
                        rotate(&mut turned, cfg.rotary_dim, position, cfg.rope_theta);
                        keys.extend(&turned);
                    }
                    values.extend(&new_values[r * kv_width..(r + 1) * kv_width]);
                    let seen = keys.len() / kv_width;
                    let (past_keys, past_values): (&Kept, &Kept) = (keys, values);
                    let reads: Vec<Mutex<&mut [f32]>> = context[r * q_width..(r + 1) * q_width]
                        .chunks_exact_mut(hd)
                        .map(Mutex::new)
                        .collect();
                    // the query heads side by side: they read the same keys and write their own part. A share with one query head (a node of a ring of 16) shares that head's own work among the threads instead
                    let inner = if kv_of.len() == 1 {
                        attention_threads
                    } else {
                        1
                    };
                    each(kv_of.len(), threads, &|head| {
                        let kv = kv_of[head];
                        let at = r * 2 * q_width + head * 2 * hd;
                        let (mut turned, mut scores) = (vec![0_f32; hd], vec![0_f32; seen]);
                        centred_norm(&queries[at..at + hd], q_norm, cfg.eps, &mut turned);
                        rotate(&mut turned, cfg.rotary_dim, position, cfg.rope_theta);
                        let mut read = reads[head].lock().expect("a head's part");
                        let at_kv = (kv_width, kv * hd);
                        match (past_keys, past_values) {
                            (Kept::F32(k), Kept::F32(v)) => {
                                attend(&turned, k, v, at_kv, scale, &mut scores, &mut read, inner)
                            }
                            (Kept::Bf16(k), Kept::Bf16(v)) => {
                                attend(&turned, k, v, at_kv, scale, &mut scores, &mut read, inner)
                            }
                            (Kept::Int8(k), Kept::Int8(v)) => {
                                let positions =
                                    attention::BytePositions::new(&turned, k, v, scale, (nkv, kv));
                                let mut slot = [0_f32; 2];
                                attention::attend(
                                    &positions,
                                    hd,
                                    1,
                                    0.,
                                    &mut attention::Scratch::default(),
                                    &mut read,
                                    &mut slot,
                                    inner,
                                    &mut AttentionTally::default(),
                                );
                                read.iter_mut().for_each(|v| *v /= slot[1]);
                            }
                            _ => unreachable!("a layer keeps its keys and values alike"),
                        }
                        for (value, &g) in read.iter_mut().zip(&queries[at + hd..at + 2 * hd]) {
                            *value *= sigmoid(g);
                        }
                    });
                }
                o.project_rows(q_width, h, &context, rows, threads)
            }
        }
    }
}

impl ExpertsOf<'_> {
    /// This share's partial output of the experts for the normed rows `x`, and the experts each row took with their weights (the same on every node: the router is whole on each, its sums the same bits on every CPU).
    fn experts_partial(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        rows: usize,
        threads: usize,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        let h = cfg.hidden;
        let (mut chosen, mut chosen_weights) = (
            Vec::with_capacity(rows * cfg.top_k),
            Vec::with_capacity(rows * cfg.top_k),
        );
        let mut partial = vec![0_f32; rows * h];
        // the router's weights are BF16 as published; the row kernel gives the same bits on every CPU, so every node takes the same experts
        let logits = self.router.project_rows(h, cfg.experts, x, rows, threads)?;
        let no_bias = vec![0_f32; cfg.experts];
        // each row's experts with their weights, the routed ones (the best first) and then the shared one, numbered after them: `top_k + 1` slots a row
        let slots = cfg.top_k + 1;
        let mut picks = Vec::with_capacity(rows * slots);
        for r in 0..rows {
            let x = &x[r * h..(r + 1) * h];
            // the softmax over all experts with the top ones renormalized is the softmax over the top ones' logits
            // the first top_k of what comes back are the best, in order; the rest is the other experts
            let logits = &logits[r * cfg.experts..(r + 1) * cfg.experts];
            let order = top_experts(logits, &no_bias, cfg.top_k);
            let picked = &order[..cfg.top_k];
            let largest = logits[picked[0]];
            let shares: Vec<f32> = picked
                .iter()
                .map(|&i| (logits[i] - largest).exp())
                .collect();
            let total: f32 = shares.iter().sum();
            for (&i, share) in picked.iter().zip(&shares) {
                let weight = share / total;
                picks.push((i, weight));
                chosen.push(i as u32);
                chosen_weights.push(weight);
            }
            picks.push((
                cfg.experts,
                sigmoid(self.shared_scalar.iter().zip(x).map(|(a, b)| a * b).sum()),
            ));
        }
        self.add_experts(cfg, x, &picks, threads, &mut partial)?;
        Ok((partial, chosen, chosen_weights))
    }

    /// Adds into `partial` what the experts in `picks` (`top_k + 1` a row of `x`, each with its weight; the number `experts` is the shared one) give their rows. An expert's weights are met by all the rows that took
    /// it, up to `EXPERT_ROWS` at a time, instead of being loaded again for every row; `threads` such jobs run side by side. Each row's parts are then added in the order of its slots: the same bits for any number of
    /// rows together and of threads.
    fn add_experts(
        &self,
        cfg: &Qwen36Config,
        x: &[f32],
        picks: &[(usize, f32)],
        threads: usize,
        partial: &mut [f32],
    ) -> Result<()> {
        let (h, slots) = (cfg.hidden, cfg.top_k + 1);
        let integer = matches!(self.shared.0, Matrix::Int(_))
            || self
                .experts
                .iter()
                .any(|(g, _)| matches!(g, Matrix::Int(_)));
        let rounded: Vec<IntInput> = if integer {
            x.chunks_exact(h).map(IntInput::of).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let mut taken = vec![Vec::new(); cfg.experts + 1];
        for (at, &(expert, _)) in picks.iter().enumerate() {
            taken[expert].push(at);
        }
        let jobs: Vec<(usize, &[usize])> = taken
            .iter()
            .enumerate()
            .flat_map(|(expert, places)| {
                places
                    .chunks(EXPERT_ROWS)
                    .map(move |places| (expert, places))
            })
            .collect();
        // where each place's part is: the parts lie in the order of the jobs
        let mut part_of = vec![0; picks.len()];
        for (n, &at) in jobs
            .iter()
            .flat_map(|(_, places)| places.iter())
            .enumerate()
        {
            part_of[at] = n;
        }
        let mut parts = EXPERT_PARTS.take();
        if parts.len() < picks.len() * h {
            parts.resize(picks.len() * h, 0.);
        }
        let mut rest = &mut parts[..picks.len() * h];
        let outs: Vec<Mutex<&mut [f32]>> = jobs
            .iter()
            .map(|(_, places)| {
                let (out, later) = std::mem::take(&mut rest).split_at_mut(places.len() * h);
                rest = later;
                Mutex::new(out)
            })
            .collect();
        let failed = Mutex::new(None);
        each(jobs.len(), threads, &|j| {
            let (expert, places) = jobs[j];
            let (gate_up, down) = self.experts.get(expert).unwrap_or(self.shared);
            let mut out = outs[j].lock().expect("a job's parts");
            if let Err(why) = gated_expert_rows(
                gate_up,
                down,
                (x, &rounded),
                h,
                (places, slots),
                picks,
                &mut out,
            ) {
                *failed.lock().expect("a job's failure") = Some(why);
            }
        });
        drop(outs);
        let rows: Vec<Mutex<&mut [f32]>> =
            partial.chunks_mut(SUM_ROWS * h).map(Mutex::new).collect();
        each(rows.len(), threads, &|c| {
            let mut sums = rows[c].lock().expect("rows' sums");
            for (r, sum) in sums.chunks_exact_mut(h).enumerate() {
                for &n in &part_of[(c * SUM_ROWS + r) * slots..(c * SUM_ROWS + r + 1) * slots] {
                    for (o, v) in sum.iter_mut().zip(&parts[n * h..(n + 1) * h]) {
                        *o += v;
                    }
                }
            }
        });
        EXPERT_PARTS.set(parts);
        match failed.into_inner().expect("the jobs' failures") {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }
}

impl Qwen36Model {
    pub fn new(cfg: Qwen36Config, weights: Qwen36Weights) -> Result<Self> {
        cfg.validate()?;
        let h = cfg.hidden;
        check_len(cfg.vocab * h, weights.embed.len())?;
        check_len(cfg.vocab * h, weights.head.len())?;
        check_len(h, weights.norm.len())?;
        check_len(cfg.blocks.len(), weights.layers.len())?;
        let layers = weights
            .layers
            .iter()
            .enumerate()
            .map(|(i, w)| Layer::build(&cfg, i, w))
            .collect::<Result<_>>()?;
        Ok(Self {
            cfg,
            embed: weights.embed,
            layers,
            norm: weights.norm,
            head: Matrix::Words(weights.head.into()),
            positions: 0,
            threads: 1,
            draft: None,
        })
    }

    /// The model with its draft head (`draft_rows`). Put it on before `with_integer_stack`, which then takes it too.
    pub fn with_draft_head(mut self, w: &Qwen36MtpWeights) -> Result<Self> {
        self.draft = Some(Box::new(DraftHead::build(&self.cfg, w)?));
        Ok(self)
    }

    /// The draft head over rows, at its positions from `draft_positions` on: row `i` is the NEXT token after a position and the stream there after the final norm. Gives the head's stream after its norm; what the
    /// model's output head makes of a row of it are the logits of the token after that row's next one. The head keeps a key and a value a row (`draft_back` forgets them).
    pub fn draft_rows(&mut self, next: &[u32], hidden: &[f32]) -> Result<Vec<f32>> {
        let (h, threads, rows) = (self.cfg.hidden, self.threads, next.len());
        if next.is_empty() || next.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(EngineError::InvalidConfig(
                "no token to read, or one beyond the vocabulary",
            ));
        }
        check_len(rows * h, hidden.len())?;
        let mut embedded = Vec::with_capacity(rows * h);
        for &t in next {
            embedded.extend(
                self.embed[t as usize * h..(t as usize + 1) * h]
                    .iter()
                    .map(|&w| widen(w)),
            );
        }
        let cfg = draft_config(&self.cfg);
        let draft = self
            .draft
            .as_deref_mut()
            .ok_or(EngineError::InvalidConfig("this model has no draft head"))?;
        let mut stream = draft.input(&cfg, &embedded, hidden, threads)?;
        let x = norm_rows(&stream, &draft.layer.norm, cfg.eps, h);
        let mixed = draft
            .layer
            .mix(&cfg, &x, rows, draft.held(), threads, threads)?;
        for (s, m) in stream.iter_mut().zip(&mixed) {
            *s += m;
        }
        let x = norm_rows(&stream, &draft.layer.experts_norm, cfg.eps, h);
        let (partial, _, _) = draft.layer.experts_partial(&cfg, &x, rows, threads)?;
        for (s, p) in stream.iter_mut().zip(&partial) {
            *s += p;
        }
        draft.positions += rows;
        Ok(norm_rows(&stream, &draft.norm, cfg.eps, h))
    }

    /// The positions the draft head has read.
    pub fn draft_positions(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.positions)
    }

    /// Forgets what the draft head read from `positions` on.
    pub fn draft_back(&mut self, positions: usize) -> Result<()> {
        let cfg = draft_config(&self.cfg);
        self.draft
            .as_deref_mut()
            .ok_or(EngineError::InvalidConfig("this model has no draft head"))?
            .back(&cfg, positions)
    }

    /// The logits the output head gives for rows of a stream after a final norm (the model's or the draft head's).
    pub fn logits_of(&self, normed: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        if !normed.len().is_multiple_of(h) {
            return Err(EngineError::InvalidConfig("rows of the hidden size"));
        }
        self.head
            .project_rows(h, self.cfg.vocab, normed, normed.len() / h, self.threads)
    }

    pub fn config(&self) -> &Qwen36Config {
        &self.cfg
    }

    /// The tokens read since the last reset.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// The threads the projections use (the same bits at any number).
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// The model with the parts asked for on the integer kernel (`Layer::convert_to_integers`).
    pub fn with_integer_stack(mut self, parts: IntParts) -> Result<Self> {
        let cfg = self.cfg.clone();
        for layer in &mut self.layers {
            layer.convert_to_integers(&cfg, parts)?;
        }
        if let Some(draft) = &mut self.draft {
            draft
                .layer
                .convert_to_integers(&draft_config(&cfg), parts)?;
        }
        Ok(self)
    }

    /// Further parts at 7 bits, each its own quality question: the output head, the router, the experts' down projections.
    pub fn with_more_integers(mut self, head: bool, router: bool, down: bool) -> Result<Self> {
        let cfg = self.cfg.clone();
        for layer in &mut self.layers {
            layer.more_integers(&cfg, router, down)?;
        }
        if let Some(draft) = &mut self.draft {
            draft
                .layer
                .more_integers(&draft_config(&cfg), router, down)?;
        }
        if head {
            self.head.convert_to_int(cfg.vocab, cfg.hidden, 7)?;
        }
        Ok(self)
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) {
        self.positions = 0;
        self.layers.iter_mut().for_each(Layer::reset);
        if let Some(draft) = &mut self.draft {
            draft.reset();
        }
    }

    /// The stream after the final norm for `ids`, the next tokens of the sequence (`ids * hidden` values). `given`: after every layer the stream is replaced by this one (`forward_given`).
    fn run(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Qwen36Trace>,
        given: Option<&[Vec<f32>]>,
    ) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Err(EngineError::InvalidConfig("no token to read"));
        }
        if ids.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(EngineError::InvalidConfig("a token beyond the vocabulary"));
        }
        let (h, rows) = (self.cfg.hidden, ids.len());
        let mut stream = Vec::with_capacity(rows * h);
        for &t in ids {
            stream.extend(
                self.embed[t as usize * h..(t as usize + 1) * h]
                    .iter()
                    .map(|&w| widen(w)),
            );
        }
        if let Some(t) = trace.as_deref_mut() {
            t.embeddings = stream.clone();
        }
        let (cfg, first, threads) = (&self.cfg, self.positions, self.threads);
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let x = norm_rows(&stream, &layer.norm, cfg.eps, h);
            let mixed = layer.mix(cfg, &x, rows, first, threads, threads)?;
            for (s, m) in stream.iter_mut().zip(&mixed) {
                *s += m;
            }
            if let Some(t) = trace.as_deref_mut() {
                t.mixers.push(mixed);
            }

            // the experts
            let x = norm_rows(&stream, &layer.experts_norm, cfg.eps, h);
            let (partial, chosen, chosen_weights) =
                layer.experts_partial(cfg, &x, rows, threads)?;
            for (s, p) in stream.iter_mut().zip(&partial) {
                *s += p;
            }
            if let Some(t) = trace.as_deref_mut() {
                t.routes.push(chosen);
                t.route_weights.push(chosen_weights);
                t.blocks.push(stream.clone());
            }
            if let Some(given) = given {
                stream.copy_from_slice(&given[index]);
            }
        }
        self.positions += rows;
        let out = norm_rows(&stream, &self.norm, cfg.eps, h);
        if let Some(t) = trace {
            t.final_norm = out.clone();
        }
        Ok(out)
    }

    /// The logits of every row of `ids` (`ids * vocab` values).
    pub fn forward(&mut self, ids: &[u32], trace: Option<&mut Qwen36Trace>) -> Result<Vec<f32>> {
        let out = self.run(ids, trace, None)?;
        self.head.project_rows(
            self.cfg.hidden,
            self.cfg.vocab,
            &out,
            ids.len(),
            self.threads,
        )
    }

    /// As `forward`, but every layer is fed the given stream instead of what the layers before it made (`given[l]`: the stream after layer `l`, `ids * hidden` values): each layer is then compared with the reference's
    /// on the same input, apart from what the layers before it had accumulated.
    pub fn forward_given(
        &mut self,
        ids: &[u32],
        given: &[Vec<f32>],
        trace: &mut Qwen36Trace,
    ) -> Result<Vec<f32>> {
        if given.len() != self.layers.len()
            || given.iter().any(|g| g.len() != ids.len() * self.cfg.hidden)
        {
            return Err(EngineError::InvalidConfig(
                "one stream a layer, of the rows read",
            ));
        }
        let out = self.run(ids, Some(trace), Some(given))?;
        self.head.project_rows(
            self.cfg.hidden,
            self.cfg.vocab,
            &out,
            ids.len(),
            self.threads,
        )
    }

    /// The greedy continuation of `prompt` by `tokens` tokens (the sequence starts over from the prompt); the first of equal logits wins.
    pub fn generate_greedy(&mut self, prompt: &[u32], tokens: usize) -> Result<Vec<u32>> {
        self.reset();
        let mut written = Vec::with_capacity(tokens);
        let mut next = prompt.to_vec();
        while written.len() < tokens {
            let out = self.run(&next, None, None)?;
            let h = self.cfg.hidden;
            let logits = self.head.project_rows(
                h,
                self.cfg.vocab,
                &out[(next.len() - 1) * h..],
                1,
                self.threads,
            )?;
            let mut best = 0;
            for (i, x) in logits.iter().enumerate() {
                if *x > logits[best] {
                    best = i;
                }
            }
            written.push(best as u32);
            next = vec![best as u32];
        }
        Ok(written)
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;

    /// The many-query kernels give, query by query, what the one-query bodies give: to the last bit or, where they multiply and add in one rounding, to that rounding. Counts of queries that are and are not whole
    /// blocks of 8 or 2, positions that are and are not whole tiles, both kinds of cache.
    #[test]
    fn the_many_query_kernels_give_what_one_query_at_a_time_gives() {
        let hd = 64;
        let close = |a: &[f32], b: &[f32], size: f32| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 3e-6 * size)
        };
        for (heads, positions) in [(1, 5), (2, 8), (3, 33), (8, 4), (8, 129), (11, 66)] {
            let q = noise(heads * hd, 11);
            let keys = noise(positions * hd, 12);
            let small: Vec<u16> = keys.iter().map(|&x| bf16_round(x)).collect();
            let mut many = vec![0_f32; positions * heads];
            let mut many_small = many.clone();
            score_many(&q, &keys, hd, 0.125, &mut many);
            score_many(&q, &small, hd, 0.125, &mut many_small);
            let weights: Vec<f32> = noise(positions * heads, 13);
            for (first, len) in [(0, hd), (8, 16)] {
                let mut out = vec![0_f32; heads * len];
                add_values_many(&weights, &keys, hd, heads, first, &mut out);
                for (head, got) in out.chunks_exact(len).enumerate() {
                    let own: Vec<f32> = weights.iter().skip(head).step_by(heads).copied().collect();
                    let mut want = vec![0_f32; len];
                    values_body(&own, &keys, (hd, first), &mut want);
                    // a sum of `positions` products of at most one: its rounding grows with their number
                    assert!(
                        close(got, &want, positions as f32),
                        "values {heads} {positions} {head} {first}"
                    );
                }
            }
            for (head, q) in q.chunks_exact(hd).enumerate() {
                let mut want = vec![0_f32; positions];
                scores_body(q, &keys, (hd, 0), 0.125, &mut want);
                let got: Vec<f32> = many.iter().skip(head).step_by(heads).copied().collect();
                assert!(
                    close(&got, &want, hd as f32 * 0.125),
                    "scores {heads} {positions} {head}"
                );
                scores_body(q, &small, (hd, 0), 0.125, &mut want);
                let got: Vec<f32> = many_small
                    .iter()
                    .skip(head)
                    .step_by(heads)
                    .copied()
                    .collect();
                assert!(
                    close(&got, &want, hd as f32 * 0.125),
                    "BF16 scores {heads} {positions} {head}"
                );
            }
        }
    }

    /// The softmax of eight heads at a time gives the bits of one at a time, and both are the exponential to a millionth.
    #[test]
    fn the_softmax_of_many_heads_is_the_same_bits_by_eight_or_one_and_is_the_exponential() {
        for (heads, positions) in [(1, 7), (8, 1), (8, 300), (11, 64), (16, 33)] {
            let scores: Vec<f32> = noise(heads * positions, 21)
                .iter()
                .enumerate()
                .map(|(i, x)| x * if i % 5 == 0 { 400. } else { 8. })
                .collect();
            let (mut many, mut slot) = (scores.clone(), vec![0_f32; 2 * heads]);
            softmax_heads(&mut many, heads, &mut slot);
            for head in 0..heads {
                let top = scores
                    .iter()
                    .skip(head)
                    .step_by(heads)
                    .fold(f32::NEG_INFINITY, |m, &s| m.max(s));
                let mut sum = 0_f32;
                for (got, &s) in many
                    .iter()
                    .skip(head)
                    .step_by(heads)
                    .zip(scores.iter().skip(head).step_by(heads))
                {
                    let one = exp_below(s - top);
                    assert_eq!(got.to_bits(), one.to_bits(), "{heads} {positions} {head}");
                    let right = f64::from(s - top).exp() as f32;
                    assert!((one - right).abs() <= 5e-7 * right + 2e-38, "{one} {right}");
                    sum += one;
                }
                assert_eq!(
                    (slot[2 * head], slot[2 * head + 1].to_bits()),
                    (top, sum.to_bits())
                );
            }
        }
    }

    /// PERF-271's measurement, not a test: the integer products of the split attention's queries and output columns (one row), at 6 and 4 bits, on the same matrix (cached) and on eight in turn (read from memory);
    /// `cargo test -p mesh-engine --release --lib time_integer_products -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn time_integer_products() {
        let words = |n: usize, seed: u64| {
            noise(n, seed)
                .iter()
                .map(|&x| bf16_round(x * 0.02))
                .collect::<Vec<u16>>()
        };
        let x = noise(2048, 3);
        for (rows, cols) in [(512, 2048), (2048, 256)] {
            for bits in [6, 4] {
                for threads in [1, 2] {
                    let matrices: Vec<Matrix> = (0..8)
                        .map(|i| {
                            let mut m = Matrix::Words(words(rows * cols, 10 + i).into());
                            m.convert_to_int(rows, cols, bits)
                                .expect("the integer kernel");
                            m
                        })
                        .collect();
                    let run = |one: bool| {
                        let mut all: Vec<f64> = (0..9)
                            .map(|_| {
                                let began = std::time::Instant::now();
                                for i in 0..16 {
                                    std::hint::black_box(
                                        matrices[if one { 0 } else { i % 8 }]
                                            .project_rows(cols, rows, &x[..cols], 1, threads)
                                            .expect("a product"),
                                    );
                                }
                                began.elapsed().as_secs_f64() / 16.
                            })
                            .collect();
                        all.sort_by(f64::total_cmp);
                        (rows * cols) as f64 / all[4] / 1e9
                    };
                    println!(
                        "{rows}x{cols} at {bits} bits, {threads} threads: {:.1} GMAC/s the same matrix, {:.1} eight in turn",
                        run(true),
                        run(false)
                    );
                }
            }
        }
    }

    /// PERF-270's measurement, not a test: the three parts of one node's split attention over `MESH_ATTENTION_OWN` positions of its own (default 32,768: 262,144 of the context), ten layers' caches, eight heads, one
    /// thread; `cargo test -p mesh-engine --release --lib time_attention_parts -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn time_attention_parts() {
        let positions: usize = std::env::var("MESH_ATTENTION_OWN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32_768);
        let (hd, heads) = (256, 8);
        let q = noise(heads * hd, 1);
        let caches: Vec<(Vec<f32>, Vec<f32>)> = (0..10)
            .map(|i| (noise(positions * hd, 2 + i), noise(positions * hd, 20 + i)))
            .collect();
        let (mut scores, mut slot, mut out) = (
            vec![0_f32; positions * heads],
            vec![0_f32; 2 * heads],
            vec![0_f32; heads * hd],
        );
        let mut took = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..7 {
            let mut parts = [0.; 3];
            for (keys, values) in &caches {
                let began = std::time::Instant::now();
                score_many(&q, keys, hd, 0.0625, &mut scores);
                parts[0] += began.elapsed().as_secs_f64() * 1e3;
                let began = std::time::Instant::now();
                softmax_heads(&mut scores, heads, &mut slot);
                parts[1] += began.elapsed().as_secs_f64() * 1e3;
                let began = std::time::Instant::now();
                add_values_many(&scores, values, hd, heads, 0, &mut out);
                parts[2] += began.elapsed().as_secs_f64() * 1e3;
                std::hint::black_box(&out);
            }
            took.iter_mut().zip(parts).for_each(|(t, p)| t.push(p));
        }
        let [scores, softmax, values] = took.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        println!(
            "{positions} positions, ten layers, f32, one thread, medians: scores {scores:.2} ms, softmax {softmax:.2} ms, values {values:.2} ms"
        );
        {
            use attention::Positions;
            let (mut keys, mut values) = (attention::Bytes::new(hd), attention::Bytes::new(hd));
            keys.extend(&caches[0].0);
            values.extend(&caches[0].1);
            let eight: Vec<(attention::Bytes, attention::Bytes)> = caches
                .iter()
                .map(|(k, v)| {
                    let (mut keys, mut values) =
                        (attention::Bytes::new(hd), attention::Bytes::new(hd));
                    keys.extend(k);
                    values.extend(v);
                    (keys, values)
                })
                .collect();
            let mut took = [Vec::new(), Vec::new(), Vec::new()];
            let mut weights = vec![0_f32; positions * heads];
            for _ in 0..7 {
                let mut parts = [0.; 3];
                for (keys, values) in &eight {
                    let p = attention::BytePositions::new(&q, keys, values, 0.0625, (1, 0));
                    let began = std::time::Instant::now();
                    p.scores(0, &mut weights);
                    parts[0] += began.elapsed().as_secs_f64() * 1e3;
                    let began = std::time::Instant::now();
                    softmax_heads(&mut weights, heads, &mut slot);
                    p.fold(&mut weights, heads, 0);
                    parts[1] += began.elapsed().as_secs_f64() * 1e3;
                    let began = std::time::Instant::now();
                    for first in (0..positions).step_by(1024) {
                        let end = positions.min(first + 1024);
                        p.add(
                            &weights[first * heads..end * heads],
                            first,
                            first,
                            end,
                            &mut out,
                        );
                    }
                    parts[2] += began.elapsed().as_secs_f64() * 1e3;
                    std::hint::black_box(&out);
                }
                took.iter_mut().zip(parts).for_each(|(t, p)| t.push(p));
            }
            let [scores, softmax, values] = took.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            });
            println!(
                "{positions} positions, ten layers, int8, one thread, medians: scores {scores:.2} ms, softmax {softmax:.2} ms, values {values:.2} ms"
            );
        }
        for threads in [1, 2, 4] {
            let mut scratch = attention::Scratch::default();
            let bytes: Vec<(attention::Bytes, attention::Bytes)> = caches
                .iter()
                .map(|(k, v)| {
                    let (mut keys, mut values) =
                        (attention::Bytes::new(hd), attention::Bytes::new(hd));
                    keys.extend(k);
                    values.extend(v);
                    (keys, values)
                })
                .collect();
            for (kind, skip) in [("f32", 0.), ("int8", 0.), ("int8", 0.01)] {
                let mut tally = AttentionTally::default();
                let mut all: Vec<f64> = (0..7)
                    .map(|_| {
                        let began = std::time::Instant::now();
                        for (i, (keys, values)) in caches.iter().enumerate() {
                            out.fill(0.);
                            if kind == "f32" {
                                let p = attention::WordPositions {
                                    queries: &q,
                                    keys,
                                    values,
                                    hd,
                                    scale: 0.0625,
                                };
                                attention::attend(
                                    &p,
                                    hd,
                                    heads,
                                    skip,
                                    &mut scratch,
                                    &mut out,
                                    &mut slot,
                                    threads,
                                    &mut tally,
                                );
                            } else {
                                let p = attention::BytePositions::new(
                                    &q,
                                    &bytes[i].0,
                                    &bytes[i].1,
                                    0.0625,
                                    (1, 0),
                                );
                                attention::attend(
                                    &p,
                                    hd,
                                    heads,
                                    skip,
                                    &mut scratch,
                                    &mut out,
                                    &mut slot,
                                    threads,
                                    &mut tally,
                                );
                            }
                            std::hint::black_box(&out);
                        }
                        began.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                all.sort_by(f64::total_cmp);
                let read = if tally.groups > 0 {
                    format!(
                        ", values of {:.0}% of the groups read",
                        100. * tally.read as f64 / tally.groups as f64
                    )
                } else {
                    String::new()
                };
                println!(
                    "{positions} positions, {kind} cache, leaving out up to {skip} of a head's weight, {threads} threads: {:.2} ms{read}",
                    all[3]
                );
            }
        }
    }

    /// PERF-268's measurement, not a test: ten full-attention layers of the real sizes of one node of 16 (integer attention at 6 bits, as the node runs them), one new row after a long cache of random values, the whole
    /// attention against the split one (this node's eighth of the positions, every head of the group, its projections included). NO exchange is in it. `MESH_ATTENTION_POSITIONS` (default 4096,32768),
    /// `MESH_ATTENTION_THREADS` (default 2), `MESH_ATTENTION_LAYERS` (default 10; fewer for a PC short of memory, the times then scaled to ten), `MESH_ATTENTION_ROWS` (default 1: the new rows of a pass),
    /// `MESH_ATTENTION_KINDS` (default f32,bf16,int8), `MESH_ATTENTION_TRIES` (default 9: the repetitions of which the median is said), `MESH_ATTENTION_SPLIT_ONLY` (set: the whole attention is not timed, and the
    /// fastest repetition is said too); `cargo test -p mesh-engine --release time_split_attention -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn time_split_attention() {
        let asked =
            std::env::var("MESH_ATTENTION_POSITIONS").unwrap_or_else(|_| "4096,32768".into());
        let threads: usize = std::env::var("MESH_ATTENTION_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let count: usize = std::env::var("MESH_ATTENTION_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        // the new rows of a pass (a long prompt is read many at a time); above one, only the split attention is timed
        let rows: usize = std::env::var("MESH_ATTENTION_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let kinds =
            std::env::var("MESH_ATTENTION_KINDS").unwrap_or_else(|_| "f32,bf16,int8".into());
        let (h, hd) = (2048, 256);
        let words = |n: usize, seed: u64| {
            noise(n, seed)
                .iter()
                .map(|&x| bf16_round(x * 0.02))
                .collect::<Vec<u16>>()
        };
        let layer = |split: Option<AttentionSplit>| {
            let heads = split.map_or(1, |s| s.of);
            let cfg = Qwen36Config {
                vocab: 16,
                hidden: h,
                blocks: vec![Block::Full],
                heads: 1,
                kv_heads: 1,
                head_dim: hd,
                rotary_dim: 64,
                rope_theta: 1e7,
                key_heads: 1,
                value_heads: 1,
                key_dim: 1,
                value_dim: 1,
                conv_kernel: 2,
                experts: 1,
                top_k: 1,
                width: 1,
                shared_width: 1,
                eps: 1e-6,
            };
            let full = FullWeights {
                q: words(2 * heads * hd * h, 1),
                k: words(hd * h, 2),
                v: words(hd * h, 3),
                o: words(h * heads * hd, 4),
                q_norm: vec![0.; hd],
                k_norm: vec![0.; hd],
            };
            let experts = ExpertsWeights {
                router: words(h, 5),
                gate_up: words(2 * h, 6),
                down: words(h, 7),
                shared_gate: words(h, 8),
                shared_up: words(h, 9),
                shared_down: words(h, 10),
                shared_scalar: vec![0.; h],
            };
            let weights = Qwen36Layer {
                norm: vec![0.; h],
                mixer: MixerWeights::Full(full),
                experts_norm: vec![0.; h],
                experts,
            };
            let mut layer = match split {
                Some(split) => Layer::build_split(&cfg, 0, &weights, split)
                    .expect("a layer of a split attention"),
                None => Layer::build(&cfg, 0, &weights).expect("a layer"),
            };
            layer
                .convert_to_integers(&cfg, IntParts::BASE)
                .expect("the attention on the integer kernel");
            // split from the first position: the measurement is of the split itself
            if let Some(split) = layer.split_mut() {
                split.from = 0;
            }
            (cfg, layer)
        };
        let x: Vec<f32> = noise(rows * h, 20);
        let median = |mut ms: Vec<f64>| {
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        };
        for positions in asked
            .split(',')
            .map(|v| v.trim().parse::<usize>().expect("a number of positions"))
        {
            for kind in [CacheKind::F32, CacheKind::Bf16, CacheKind::Int8]
                .into_iter()
                .filter(|k| kinds.contains(k.name()))
            {
                let mut took = Vec::new();
                for split in [None, Some(AttentionSplit { place: 0, of: 8 })]
                    .into_iter()
                    .filter(|split| {
                        (rows == 1 && std::env::var_os("MESH_ATTENTION_SPLIT_ONLY").is_none())
                            || split.is_some()
                    })
                {
                    let (cfg, _) = layer(split);
                    let mut layers: Vec<Layer> = (0..count).map(|_| layer(split).1).collect();
                    let kept = split.map_or(positions, |s| s.kept_of(positions)) * hd;
                    for (i, layer) in layers.iter_mut().enumerate() {
                        let Mixer::Full {
                            keys,
                            values,
                            split: held,
                            ..
                        } = &mut layer.mixer
                        else {
                            unreachable!()
                        };
                        let (keys, values) = match held {
                            Some(held) => (&mut held.keys, &mut held.values),
                            None => (keys, values),
                        };
                        let block = noise(1 << 16, 30 + i as u64);
                        let fill: Vec<f32> = block.iter().cycle().take(kept).copied().collect();
                        (*keys, *values) = (Kept::empty(kind, hd), Kept::empty(kind, hd));
                        keys.extend(&fill);
                        values.extend(&fill);
                    }
                    let tries: usize = std::env::var("MESH_ATTENTION_TRIES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(9);
                    let token: Vec<f64> = (0..tries)
                        .map(|_| {
                            let t = std::time::Instant::now();
                            for layer in &mut layers {
                                if split.is_some() {
                                    let own = layer
                                        .attend_own(&cfg, &x, rows, positions, threads, threads)
                                        .expect("the first half");
                                    std::hint::black_box(
                                        layer
                                            .finish_attention(&cfg, own, threads)
                                            .expect("the second half"),
                                    );
                                } else {
                                    std::hint::black_box(
                                        layer
                                            .mix(&cfg, &x, 1, positions, threads, threads)
                                            .expect("the attention"),
                                    );
                                }
                            }
                            let ms = t.elapsed().as_secs_f64() * 1e3 * 10. / count as f64;
                            for layer in &mut layers {
                                let Mixer::Full {
                                    keys,
                                    values,
                                    split: held,
                                    ..
                                } = &mut layer.mixer
                                else {
                                    unreachable!()
                                };
                                let (keys, values) = match held {
                                    Some(held) => (&mut held.keys, &mut held.values),
                                    None => (keys, values),
                                };
                                keys.truncate(kept);
                                values.truncate(kept);
                            }
                            ms
                        })
                        .collect();
                    let fastest = token.iter().copied().fold(f64::INFINITY, f64::min);
                    took.push(median(token));
                    if std::env::var_os("MESH_ATTENTION_SPLIT_ONLY").is_some() {
                        println!(
                            "{positions:>7} positions, {:4} cache, {threads} threads, {rows} rows: split median {:.2} fastest {:.2} ms a row",
                            kind.name(),
                            took[0] / rows as f64,
                            fastest / rows as f64
                        );
                        continue;
                    }
                }
                if std::env::var_os("MESH_ATTENTION_SPLIT_ONLY").is_some() {
                    continue;
                }
                if rows == 1 {
                    println!(
                        "{positions:>7} positions, {:4} cache, {threads} threads: whole {:7.2} ms a token, split among 8 {:7.2} ms ({:.1} times)",
                        kind.name(),
                        took[0],
                        took[1],
                        took[0] / took[1]
                    );
                } else {
                    println!(
                        "{positions:>7} positions, {:4} cache, {threads} threads, {rows} rows a pass: split among 8 {:7.2} ms a row",
                        kind.name(),
                        took[0] / rows as f64
                    );
                }
            }
        }
    }

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed * 2 + 1;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1_u64 << 23) as f32 - 1.
            })
            .collect()
    }

    /// A step written into another buffer (`delta_step_to`) gives the bits of the same step in place (`delta_step`), in the state and in the read, with and without the vector unit, and leaves the old state as it was.
    #[test]
    fn a_delta_step_into_another_buffer_gives_the_in_place_bits() {
        for (kd, vd) in [(8, 8), (16, 24), (128, 128), (5, 7)] {
            let (k, q, v) = (noise(kd, 3), noise(kd, 4), noise(vd, 5));
            let old = noise(kd * vd, 6);
            for rates in [(0.3_f32, 0.9_f32), (0.77, 0.123), (1., 1.)] {
                let (mut in_place, mut memory, mut read_a) =
                    (old.clone(), vec![0_f32; vd], vec![0_f32; vd]);
                delta_step(&mut in_place, (&k, &q, &v), rates, &mut memory, &mut read_a);
                let (mut into, mut read_b) = (vec![f32::NAN; kd * vd], vec![0_f32; vd]);
                delta_step_to(
                    &old,
                    &mut into,
                    (&k, &q, &v),
                    rates,
                    &mut memory,
                    &mut read_b,
                );
                assert!(
                    in_place
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(into.iter().map(|x| x.to_bits())),
                    "state {kd}x{vd}"
                );
                assert!(
                    read_a
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(read_b.iter().map(|x| x.to_bits())),
                    "read {kd}x{vd}"
                );
                let (mut plain_in, mut plain_into) = (old.clone(), vec![0_f32; kd * vd]);
                delta_body(&mut plain_in, (&k, &q, &v), rates, &mut memory, &mut read_a);
                delta_body_to(
                    &old,
                    &mut plain_into,
                    (&k, &q, &v),
                    rates,
                    &mut memory,
                    &mut read_b,
                );
                assert!(
                    plain_in
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(plain_into.iter().map(|x| x.to_bits())),
                    "plain state {kd}x{vd}"
                );
                assert!(
                    old.iter()
                        .map(|x| x.to_bits())
                        .eq(noise(kd * vd, 6).iter().map(|x| x.to_bits())),
                    "the old state was changed"
                );
            }
        }
    }

    fn run<T: Stored>(
        q: &[f32],
        keys: &[T],
        values: &[T],
        at: (usize, usize),
        positions: usize,
        threads: usize,
    ) -> Vec<u32> {
        let (mut scores, mut out) = (vec![0_f32; positions], vec![0_f32; q.len()]);
        attend(q, keys, values, at, 0.0625, &mut scores, &mut out, threads);
        out.iter().map(|v| v.to_bits()).collect()
    }

    /// The vector bodies give the plain bodies' bits, for both kinds of cache: stretches that are and are not whole vectors, positions that are and are not whole fours.
    #[test]
    fn the_vector_bodies_give_the_plain_bits() {
        if !has_avx2() {
            return;
        }
        for (hd, positions) in [(8, 1), (16, 3), (256, 7), (256, 64), (72, 129)] {
            let at = (2 * hd, hd);
            let q = noise(hd, 4);
            let (keys, weights) = (noise(positions * at.0, 5), noise(positions, 6));
            let small: Vec<u16> = keys.iter().map(|&x| bf16_round(x)).collect();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let (mut plain, mut vector) = (vec![0_f32; positions], vec![0_f32; positions]);
            scores_body(&q, &keys, at, 0.125, &mut plain);
            score_positions(&q, &keys, at, 0.125, &mut vector);
            assert_eq!(bits(&plain), bits(&vector), "scores {hd} {positions}");
            scores_body(&q, &small, at, 0.125, &mut plain);
            score_positions(&q, &small, at, 0.125, &mut vector);
            assert_eq!(bits(&plain), bits(&vector), "BF16 scores {hd} {positions}");
            // an output of a length that is not a whole number of vectors too
            for len in [hd, hd - 3] {
                let (mut plain, mut vector) = (noise(len, 7), noise(len, 7));
                values_body(&weights, &keys, at, &mut plain);
                add_values(&weights, &keys, at, &mut vector);
                assert_eq!(bits(&plain), bits(&vector), "values {len} {positions}");
                values_body(&weights, &small, at, &mut plain);
                add_values(&weights, &small, at, &mut vector);
                assert_eq!(bits(&plain), bits(&vector), "BF16 values {len} {positions}");
            }
        }
    }

    /// A head's attention shared among threads is the attention of one thread, bit for bit, for the float32 cache and for the BF16 one: lengths below and above where it starts to be shared, some not multiples of the
    /// parts or of four, the second of two key/value heads.
    #[test]
    fn sharing_a_head_among_threads_changes_no_bit() {
        let hd = 256;
        let q = noise(hd, 1);
        for positions in [
            3,
            SPLIT_ATTENTION_FROM - 1,
            SPLIT_ATTENTION_FROM,
            1001,
            4099,
        ] {
            let at = (2 * hd, hd);
            let (keys, values) = (noise(positions * at.0, 2), noise(positions * at.0, 3));
            let words = |v: &[f32]| v.iter().map(|&x| bf16_round(x)).collect::<Vec<u16>>();
            let (small_keys, small_values) = (words(&keys), words(&values));
            let (one, small_one) = (
                run(&q, &keys, &values, at, positions, 1),
                run(&q, &small_keys, &small_values, at, positions, 1),
            );
            for threads in [2, 3, 4, 8] {
                assert!(
                    run(&q, &keys, &values, at, positions, threads) == one,
                    "{positions} positions, {threads} threads"
                );
                assert!(
                    run(&q, &small_keys, &small_values, at, positions, threads) == small_one,
                    "BF16, {positions} positions, {threads} threads"
                );
            }
            // the BF16 cache is the float32 one rounded: close, not the same
            let gap = one
                .iter()
                .zip(&small_one)
                .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs())
                .fold(0_f32, f32::max);
            let largest = one
                .iter()
                .map(|&a| f32::from_bits(a).abs())
                .fold(0_f32, f32::max);
            assert!(
                gap > 0. && gap < 0.02 * largest,
                "{positions} positions: {gap} of {largest}"
            );
        }
    }
}

#[cfg(test)]
mod expert_tests {
    use super::*;

    /// Rows computed together meet each expert's weights one after the other (`add_experts`): every row gets what it gets alone, to the bit, whatever the rows with it and the threads. Passes that are and are not
    /// whole jobs of an expert and whole runs of sums; integer and BF16 experts.
    #[test]
    fn rows_that_meet_an_expert_together_get_the_bits_of_a_row_alone() {
        let cfg = Qwen36Config {
            vocab: 16,
            hidden: 64,
            blocks: vec![Block::Linear],
            heads: 1,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            rope_theta: 1e7,
            key_heads: 1,
            value_heads: 1,
            key_dim: 16,
            value_dim: 32,
            conv_kernel: 2,
            experts: 6,
            top_k: 3,
            width: 32,
            shared_width: 32,
            eps: 1e-6,
        };
        let (h, e, w, vw, channels) = (
            cfg.hidden,
            cfg.experts,
            cfg.width,
            cfg.value_width(),
            cfg.conv_channels(),
        );
        let noise = |n: usize, seed: usize| {
            (0..n)
                .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001. - 1.)
                .collect::<Vec<f32>>()
        };
        let words = |n: usize, seed: usize| {
            noise(n, seed)
                .iter()
                .map(|&v| bf16_round(v * 0.2))
                .collect::<Vec<u16>>()
        };
        for integer in [false, true] {
            let weights = Qwen36Layer {
                norm: noise(h, 1),
                mixer: MixerWeights::Linear(LinearWeights {
                    in_qkv: words(channels * h, 2),
                    in_z: words(vw * h, 3),
                    in_a: words(cfg.value_heads * h, 4),
                    in_b: words(cfg.value_heads * h, 5),
                    conv: noise(channels * cfg.conv_kernel, 6),
                    a_log: noise(cfg.value_heads, 7),
                    dt_bias: noise(cfg.value_heads, 8),
                    out_norm: noise(cfg.value_dim, 9),
                    out: words(h * vw, 10),
                }),
                experts_norm: noise(h, 11),
                experts: ExpertsWeights {
                    router: words(e * h, 12),
                    gate_up: words(e * 2 * w * h, 13),
                    down: words(e * h * w, 14),
                    shared_gate: words(cfg.shared_width * h, 15),
                    shared_up: words(cfg.shared_width * h, 16),
                    shared_down: words(h * cfg.shared_width, 17),
                    shared_scalar: noise(h, 18),
                },
            };
            let mut layer = Layer::build(&cfg, 0, &weights).unwrap();
            if integer {
                layer.convert_to_integers(&cfg, IntParts::BASE).unwrap();
                layer.more_integers(&cfg, true, true).unwrap();
            }
            let rows = 150;
            let x = noise(rows * h, 19);
            let mut alone = (Vec::new(), Vec::new(), Vec::new());
            for row in x.chunks_exact(h) {
                let (sums, chosen, shares) = layer.experts_partial(&cfg, row, 1, 1).unwrap();
                alone.0.extend(sums.iter().map(|v| v.to_bits()));
                alone.1.extend(chosen);
                alone.2.extend(shares.iter().map(|v| v.to_bits()));
            }
            assert!(
                alone.0.iter().any(|&v| f32::from_bits(v) != 0.),
                "the experts gave nothing"
            );
            for threads in [1, 2, 4] {
                for together in [2, 33, 70, rows, 3] {
                    let (sums, chosen, shares) = layer
                        .experts_partial(&cfg, &x[..together * h], together, threads)
                        .unwrap();
                    assert!(
                        sums.iter()
                            .map(|v| v.to_bits())
                            .eq(alone.0[..together * h].iter().copied()),
                        "integer {integer}, {together} rows, {threads} threads"
                    );
                    assert_eq!(chosen, alone.1[..together * cfg.top_k]);
                    assert!(
                        shares
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(alone.2[..together * cfg.top_k].iter().copied())
                    );
                }
            }
        }
    }
}
