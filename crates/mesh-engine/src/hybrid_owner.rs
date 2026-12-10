//! One owner of a ring serving a SYNTHETIC hybrid Mamba-2 / squared-ReLU MoE model with the geometry of Nemotron 3 Nano, with the data flow of a ring (ADR 0101, PERF-190).
//!
//! The made-up owner of the emulator of PERF-176 (`hybrid_emulator`, a timing tool that runs the owner's work and throws the outputs away) lives here so that a ring can be built on it. `HybridNode` runs the owner's share of
//! one LAYER of a pass at a time and returns its PARTIAL output (the Mamba-2 share's output, the shared expert plus the experts this owner runs, the attention's output projection); the caller sums the partials
//! of all the nodes (`allreduce::butterfly_sum`, over any `Exchange`) and hands the sum back to `PassState::advance`, which mixes it into the residual stream. Nothing here is a model: the weights are made up (their values do
//! not change the bytes read) and the stream is mixed with a tiny gain so that it stays finite; what is real is the work (the engine's kernels at the real widths, the busiest owner's experts of the real router's routes) and the
//! data flow, so that the bits of a ring can be checked against the same nodes run one after the other in one thread.
//!
//! Every node of a ring runs the BUSIEST owner's experts of a pass (the slowest owner sets a layer's time): a ring of identical loads, the worst case of the model, not a share of the experts of 16 distinct owners.
#![allow(dead_code)]
use crate::attend_group::{ROWS_TOGETHER, Scratch, attend_group, attend_group_rows};
use crate::mamba2::{Mamba2Shard, Mamba2ShardConfig, Mamba2ShardWeights};
use crate::read_ahead::{ReadAheadCursor, ReadAheadGate};
use crate::relu2::Relu2Expert;
use crate::rowkernels::{part_zero_range, prefetch_detached, prefetch_pooled, project_pooled};
use crate::{EngineError, Result};
use std::sync::Arc;

pub const PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
pub(crate) const HIDDEN: usize = 2688;
pub(crate) const OWNERS: usize = 16;
pub(crate) const EXPERTS: usize = 128;
pub(crate) const TOP_K: usize = 6;
pub(crate) const WIDTH: usize = 1856;
pub(crate) const SHARED: usize = 3712 / OWNERS;
pub(crate) const LOCAL: usize = EXPERTS / OWNERS;
/// Experts of a layer actually held in memory (the others alias them: the weights are made up, the bytes read are the same).
pub(crate) const HELD: usize = 4;
/// Slices of experts (1/16 of the neurons of an expert) actually held in memory per MoE layer in the sliced variant: more than the distinct experts of a pass of up to 6 rows (23 on average, 36 at most), so no two experts of a pass share memory.
pub(crate) const SLICES_HELD: usize = 40;
/// Slices a node of the SLICED ring holds per MoE layer: its 1/16 of the neurons of EVERY expert of the layer (PERF-200), 1.24 MB each, 3.7 GB for the 23 layers (3 whole copies of the experts would hold 11 GB).
pub(crate) const SLICES_RING: usize = EXPERTS;
pub(crate) const HEAD_ROWS: usize = 131072 / OWNERS;
pub(crate) const QH: usize = 2; // query heads of an owner
pub(crate) const DIM: usize = 128;
/// The keys and the values of the cache of every attention layer of the owner.
pub(crate) type Caches = Vec<(Vec<f32>, Vec<f32>)>;

pub(crate) struct Lcg(pub(crate) u64);
impl Lcg {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 24
    }
    pub(crate) fn unit(&mut self) -> f32 {
        (self.next() & 0xFFFFFF) as f32 / (1u32 << 24) as f32
    }
}

pub(crate) struct Attention {
    pub(crate) wq: Arc<[u16]>,
    pub(crate) wk: Arc<[u16]>,
    pub(crate) wv: Arc<[u16]>,
    pub(crate) wo: Arc<[u16]>,
    /// The four matrices (q, k, v, o) as integer matrices (PERF-206; 4 to 7 bits a code), when converted; the BF16 ones are then empty.
    pub(crate) int: Option<[Arc<crate::intmat::IntMatrix>; 4]>,
}
impl Attention {
    /// This attention with its four projections on the integer kernel at `bits` a code (4 to 7).
    fn into_int(mut self, bits: u8) -> Result<Self> {
        use crate::intmat::IntMatrix;
        self.int = Some([
            Arc::new(IntMatrix::from_words_bits(
                QH * DIM,
                HIDDEN,
                bits,
                &self.wq,
            )?),
            Arc::new(IntMatrix::from_words_bits(DIM, HIDDEN, bits, &self.wk)?),
            Arc::new(IntMatrix::from_words_bits(DIM, HIDDEN, bits, &self.wv)?),
            Arc::new(IntMatrix::from_words_bits(
                HIDDEN,
                QH * DIM,
                bits,
                &self.wo,
            )?),
        ]);
        let empty: Arc<[u16]> = Arc::from(Vec::<u16>::new());
        (self.wq, self.wk, self.wv, self.wo) = (empty.clone(), empty.clone(), empty.clone(), empty);
        Ok(self)
    }
    /// The four matrices as shared words with the words of a row (of a block of 8 rows when integer) and the number of rows (blocks): what the read-ahead needs.
    fn read_geometry(&self) -> Vec<(Arc<[u16]>, usize, usize)> {
        match &self.int {
            Some(int) => int
                .iter()
                .map(|m| (m.words(), m.block_words(), m.blocks()))
                .collect(),
            None => vec![
                (self.wq.clone(), HIDDEN, QH * DIM),
                (self.wk.clone(), HIDDEN, DIM),
                (self.wv.clone(), HIDDEN, DIM),
                (self.wo.clone(), QH * DIM, HIDDEN),
            ],
        }
    }
}
pub(crate) struct Owner {
    pub(crate) mamba: Vec<Mamba2Shard>,
    pub(crate) experts: Vec<Vec<Relu2Expert>>,
    /// per MoE layer, the owner's slices (116 of the 1,856 neurons) of `SLICES_HELD` experts; empty unless the sliced variant is run
    pub(crate) sliced: Vec<Vec<Relu2Expert>>,
    pub(crate) shared: Vec<Relu2Expert>,
    pub(crate) attention: Vec<Attention>,
    pub(crate) head: Arc<[u16]>,
}

pub(crate) fn bf16s(block: &[u16], n: usize, salt: usize) -> Vec<u16> {
    (0..n)
        .map(|i| block[(i.wrapping_mul(7) + salt * 13) & 0xFFFF])
        .collect()
}

pub(crate) fn build(sliced: bool, salt: usize) -> Owner {
    build_with(sliced, salt, SLICES_HELD, true)
}

/// `slices_held` slices of experts per MoE layer when `sliced`; `whole_experts` false keeps only layer 0's experts (the calibration of the input reads one): the node of the sliced ring holds no whole expert.
pub(crate) fn build_with(
    sliced: bool,
    salt: usize,
    slices_held: usize,
    whole_experts: bool,
) -> Owner {
    // `salt` makes another owner of the same shape (another share of the same made-up model); 0 is the owner of the emulator.
    let mut rng = Lcg(0x5eed ^ (salt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let noise: Vec<u16> = (0..1 << 16)
        .map(|_| ((((rng.unit() - 0.5) * 0.1).to_bits()) >> 16) as u16)
        .collect();
    // the up weights carry a negative mean: against an input of positive mean most pre-activations are negative
    let bias = -2.0 * 0.0667 / (HIDDEN as f32).sqrt();
    let up_block: Vec<u16> = (0..1 << 16)
        .map(|_| (((rng.unit() - 0.5) * 0.2 + bias).to_bits() >> 16) as u16)
        .collect();
    let cfg = Mamba2ShardConfig {
        hidden: HIDDEN,
        heads: 4,
        head_dim: 64,
        state: 128,
        kernel: 4,
    };
    let (inner, ch) = (cfg.inner(), cfg.conv_channels());
    let layers = |c: char| PATTERN.chars().filter(|&p| p == c).count();
    let mamba = (0..layers('M'))
        .map(|l| {
            let f = |n: usize, k: f32, shift: f32, rng: &mut Lcg| -> Vec<f32> {
                (0..n).map(|_| rng.unit() * k + shift).collect()
            };
            Mamba2Shard::new(
                cfg,
                Mamba2ShardWeights {
                    in_proj: bf16s(&noise, cfg.in_rows() * HIDDEN, l).into(),
                    out_proj: bf16s(&noise, HIDDEN * inner, l + 50).into(),
                    conv_w: f(ch * cfg.kernel, 0.5, -0.1, &mut rng),
                    conv_b: f(ch, 0.1, -0.05, &mut rng),
                    dt_bias: vec![0.1, 0.2, 0.3, 0.4],
                    a_log: vec![0., 0.5, 1., 1.5],
                    d: vec![1.; 4],
                    norm: f(inner, 0.2, 0.9, &mut rng),
                    pre_norm: f(HIDDEN, 0.2, 0.9, &mut rng),
                },
            )
            .unwrap()
        })
        .collect();
    let experts = (0..layers('E'))
        .map(|l| {
            (0..if whole_experts || l == 0 { HELD } else { 0 })
                .map(|k| {
                    Relu2Expert::new(
                        HIDDEN,
                        WIDTH,
                        bf16s(&up_block, HIDDEN * WIDTH, l * 8 + k),
                        bf16s(&noise, HIDDEN * WIDTH, l * 8 + k + 5),
                    )
                    .unwrap()
                })
                .collect()
        })
        .collect();
    let slice = WIDTH / OWNERS;
    let sliced_experts = (0..if sliced { layers('E') } else { 0 })
        .map(|l| {
            (0..slices_held)
                .map(|k| {
                    Relu2Expert::new(
                        HIDDEN,
                        slice,
                        bf16s(&up_block, HIDDEN * slice, l * 64 + k + 1000),
                        bf16s(&noise, HIDDEN * slice, l * 64 + k + 2000),
                    )
                    .unwrap()
                })
                .collect()
        })
        .collect();
    let shared = (0..layers('E'))
        .map(|l| {
            Relu2Expert::new(
                HIDDEN,
                SHARED,
                bf16s(&up_block, HIDDEN * SHARED, l + 300),
                bf16s(&noise, HIDDEN * SHARED, l + 400),
            )
            .unwrap()
        })
        .collect();
    let attention = (0..layers('*'))
        .map(|l| Attention {
            wq: bf16s(&noise, QH * DIM * HIDDEN, l + 500).into(),
            wk: bf16s(&noise, DIM * HIDDEN, l + 600).into(),
            wv: bf16s(&noise, DIM * HIDDEN, l + 700).into(),
            wo: bf16s(&noise, HIDDEN * QH * DIM, l + 800).into(),
            int: None,
        })
        .collect();
    Owner {
        mamba,
        experts,
        sliced: sliced_experts,
        shared,
        attention,
        head: bf16s(&noise, HEAD_ROWS * HIDDEN, 900).into(),
    }
}

/// The owners that hold expert `k` when every expert has `copies` copies.
pub(crate) fn holders(k: usize, copies: usize) -> Vec<usize> {
    [k % OWNERS, (k + 5) % OWNERS, (k + 11) % OWNERS][..copies.clamp(1, 3)].to_vec()
}
/// The distinct experts of the rows of a pass assigned to owners: with one copy each goes to its only holder; with more, greedily to the least loaded of its holders, then experts are moved off the
/// busiest owner to another holder while that lowers the maximum.
pub(crate) fn assign(chosen: &[Vec<usize>], copies: usize) -> Vec<Vec<usize>> {
    let mut distinct: Vec<usize> = Vec::new();
    for set in chosen {
        for &k in set {
            if !distinct.contains(&k) {
                distinct.push(k);
            }
        }
    }
    let mut per_owner = vec![Vec::<usize>::new(); OWNERS];
    if copies <= 1 {
        for &k in &distinct {
            per_owner[k % OWNERS].push(k);
        }
        return per_owner;
    }
    for &k in &distinct {
        let o = holders(k, copies)
            .into_iter()
            .min_by_key(|&o| (per_owner[o].len(), o))
            .unwrap();
        per_owner[o].push(k);
    }
    loop {
        let (busiest, load) = (0..OWNERS)
            .map(|o| (o, per_owner[o].len()))
            .max_by_key(|&(o, l)| (l, OWNERS - o))
            .unwrap();
        let mut moved = false;
        for idx in 0..per_owner[busiest].len() {
            let k = per_owner[busiest][idx];
            if let Some(other) = holders(k, copies)
                .into_iter()
                .find(|&o| o != busiest && per_owner[o].len() + 1 < load)
            {
                per_owner[busiest].remove(idx);
                per_owner[other].push(k);
                moved = true;
                break;
            }
        }
        if !moved {
            break;
        }
    }
    per_owner
}
pub(crate) fn draw(rng: &mut Lcg, rows: usize) -> Vec<Vec<usize>> {
    let mut chosen = Vec::new();
    for _ in 0..rows {
        let mut set = Vec::new();
        while set.len() < TOP_K {
            let k = (rng.next() as usize) % EXPERTS;
            if !set.contains(&k) {
                set.push(k);
            }
        }
        chosen.push(set);
    }
    chosen
}

/// The real router's choices (census of the real Nemotron 3 Nano, 2026-11-18, 4,096 tokens of this repository's text and code): `docs/benchmarks/nemotron-census-routes.u8`, one byte per expert,
/// layer-major (the 23 MoE layers in order), then token, then the 6 experts of the token.
pub(crate) const ROUTE_LAYERS: usize = 23;
pub(crate) const ROUTE_TOKENS: usize = 4096;
pub(crate) fn real_routes() -> Option<&'static [u8]> {
    static ROUTES: std::sync::OnceLock<Option<Vec<u8>>> = std::sync::OnceLock::new();
    ROUTES
        .get_or_init(|| {
            std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../docs/benchmarks/nemotron-census-routes.u8"
            ))
            .ok()
            .filter(|bytes| bytes.len() == ROUTE_LAYERS * ROUTE_TOKENS * TOP_K)
        })
        .as_deref()
}
/// The experts chosen by `rows` consecutive tokens of the real model's MoE layer `layer`, from the position `start`.
pub(crate) fn draw_real(routes: &[u8], layer: usize, start: usize, rows: usize) -> Vec<Vec<usize>> {
    (0..rows)
        .map(|r| {
            let at = (layer * ROUTE_TOKENS + start + r) * TOP_K;
            routes[at..at + TOP_K].iter().map(|&k| k as usize).collect()
        })
        .collect()
}

/// The mean of the input that leaves about `target` of the neurons at zero (read on one expert).
pub(crate) fn calibrate(owner: &Owner, target_zero: f64) -> f32 {
    let mut rng = Lcg(1);
    let (mut lo, mut hi) = (0.01_f32, 2.5_f32);
    for _ in 0..14 {
        let mid = (lo + hi) / 2.;
        let x: Vec<f32> = (0..HIDDEN).map(|_| rng.unit() - 0.5 + mid).collect();
        let mut o = vec![0_f32; HIDDEN];
        let s = owner.experts[0][0].forward(&x, 1, true, 1, &mut o).unwrap();
        let zero = 1. - s.neurons_read as f64 / s.neurons as f64;
        // a larger mean gives more zeros (the up weights have a negative mean)
        if zero < target_zero {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.
}

/// The threads a node uses by default for its dense projections and for its experts: 2 each on a PC with 4 or more logical CPUs, else 1. Measured best at one row (PERF-191: the owner reads memory, so 4 + 4 adds
/// nothing at one row and loses at six); with one process a node the workers are the parked pool of `pool.rs`.
pub fn default_threads() -> usize {
    match std::thread::available_parallelism() {
        Ok(n) if n.get() >= 4 => 2,
        _ => 1,
    }
}

/// The threads a node uses by default for its experts: ONE when the routed slices run the integer kernel (it is as fast or faster on one thread at 1, 3 and 6 rows, and 3 to 10 percent better at 6: a slice is too short for
/// the pool's wake to pay, PERF-206), else `default_threads()`.
pub fn default_expert_threads(integer_experts: bool) -> usize {
    if integer_experts {
        1
    } else {
        default_threads()
    }
}

/// What one pass of the ring is.
#[derive(Clone, Copy, Debug)]
pub struct RingPass {
    /// Rows of the pass (1 for a decode step, more for a pass with guesses).
    pub rows: usize,
    /// Positions of the cache the attention layers read (at most those the node was built with).
    pub positions: usize,
    /// The mean of the input rows: sets the fraction of zero neurons (`HybridNode::input_mean_for_zero_fraction`).
    pub mean: f32,
    /// Skip the zero neurons of the experts (the same bits as dense).
    pub skip: bool,
    /// Copies of every expert in the ring (1 to 3): the experts of a pass are assigned to the least loaded holder.
    pub copies: usize,
    /// The experts of the rows are the real router's choices for consecutive tokens, not independent draws.
    pub real_routes: bool,
    /// Threads of the dense projections (Mamba-2 and attention), started per call: leave 1 where several nodes share a process.
    pub dense_threads: usize,
    /// Threads of the experts (the parked pool of the process, shared by every node of the process).
    pub expert_threads: usize,
    /// The routed experts as NEURON SLICES (PERF-200): the node computes its 1/16 of the neurons of EVERY distinct expert of the pass instead of the whole experts a busiest owner of the copies design would; the node must have been built
    /// with `HybridNode::new_sliced`.
    pub sliced: bool,
}

/// A node's pass in progress: the residual stream and where the pass is in the layers.
pub struct PassState {
    rng: Lcg,
    cfg: RingPass,
    /// The residual stream, `rows` rows of `ROW_VALUES` values.
    pub x: Vec<f32>,
    m: usize,
    e: usize,
    a: usize,
}

impl PassState {
    /// Mixes the SUM over the ring of the layer's partial outputs into the stream (the same gain as the emulator's: a tiny one, so that the stream stays finite over 52 layers of made-up weights).
    pub fn advance(&mut self, summed: &[f32]) {
        for (x, s) in self.x.iter_mut().zip(summed) {
            *x = *x * 0.999 + s * 1e-6;
        }
    }
}

/// Layers of the model (23 Mamba-2, 23 MoE, 6 attention).
pub const LAYERS: usize = PATTERN.len();
/// Values of a row of the residual stream: what a layer's all-reduce moves a row.
pub const ROW_VALUES: usize = HIDDEN;

/// The parts of a sliced node that run the integer kernel of `intmat` (PERF-206).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntParts {
    /// The up projection of the routed experts' slices.
    pub routed: bool,
    /// The up projection of the shared expert's slice.
    pub shared: bool,
    /// The input and output projections of the Mamba-2 shares.
    pub mamba: bool,
    /// The four projections of the attention layers.
    pub attention: bool,
    /// Bits of a code of the Mamba-2 projections (4 to 7; 0 stands for 4): the sensitive matrices (PERF-206).
    pub mamba_bits: u8,
    /// Bits of a code of the attention's four projections (4 to 7; 0 stands for 4): the real Nemotron's quality falls with the attention at 4 bits (PERF-211), a byte a code from 5 bits up.
    pub attention_bits: u8,
}
impl IntParts {
    /// Only the routed slices.
    pub const ROUTED: Self = Self {
        routed: true,
        shared: false,
        mamba: false,
        attention: false,
        mamba_bits: 4,
        attention_bits: 4,
    };
    /// THE BASE of the sliced ring (decided by the owner on 2026-11-21, ADR 0101 decision 5): the routed slices' and the shared expert's up projections at 4 bits, the Mamba-2 projections and the attention's four projections at
    /// 6 bits (a byte a code), all against inputs rounded to 8 bits. The real Nemotron weights decided the attention's width (PERF-211, PERF-212): the whole stack is inside the quality rule with the attention at 6 bits
    /// (+0.0044 / -0.0004 nats, interval upper ends +0.022 / +0.012) and outside it at 4 bits (the first text +0.0445, upper end +0.073).
    pub const BASE: Self = Self {
        routed: true,
        shared: true,
        mamba: true,
        attention: true,
        mamba_bits: 6,
        attention_bits: 6,
    };
    /// The same parts with the Mamba-2 projections at `bits`.
    pub fn with_mamba_bits(mut self, bits: u8) -> Self {
        self.mamba_bits = bits;
        self
    }
    /// The same parts with the attention's projections at `bits`.
    pub fn with_attention_bits(mut self, bits: u8) -> Self {
        self.attention_bits = bits;
        self
    }
    /// From a bit mask: 1 the routed slices, 2 the Mamba-2 projections, 4 the shared expert, 8 the attention projections.
    pub fn from_mask(mask: usize) -> Self {
        Self {
            routed: mask & 1 != 0,
            mamba: mask & 2 != 0,
            shared: mask & 4 != 0,
            attention: mask & 8 != 0,
            mamba_bits: 4,
            attention_bits: 4,
        }
    }
    /// The bit mask of the parts (the inverse of `from_mask`, without the Mamba-2 bits): 1 the routed slices, 2 the Mamba-2 projections, 4 the shared expert, 8 the attention projections.
    pub fn mask(self) -> usize {
        usize::from(self.routed)
            | (2 * usize::from(self.mamba))
            | (4 * usize::from(self.shared))
            | (8 * usize::from(self.attention))
    }
    /// Whether any part runs the integer kernel.
    pub fn any(self) -> bool {
        self.routed || self.shared || self.mamba || self.attention
    }
}

/// One node of a ring: the owner's share of the made-up model (about 2 GB) and its attention caches.
pub struct HybridNode {
    owner: Owner,
    caches: Caches,
    cache_positions: usize,
    sliced: bool,
}

impl HybridNode {
    /// Builds a node. `salt` gives another share of the made-up model (0 is the emulator's owner): the partials of nodes of different salts differ, so that the sum of a ring is a real sum.
    pub fn new(salt: usize, positions: usize) -> Self {
        Self::from_owner(build(false, salt), positions, false)
    }

    /// A node of the SLICED ring (PERF-200): no whole experts, its slice of every expert of every MoE layer (3.7 GB). Run it with `RingPass { sliced: true, .. }`.
    pub fn new_sliced(salt: usize, positions: usize) -> Self {
        Self::new_sliced_with(salt, positions, SLICES_RING)
    }

    /// A node of the sliced ring whose routed slices compute their up projection from a copy at `bits` (PERF-204): a quarter of the up bytes at 4 bits; the shared expert, the Mamba-2 and attention weights stay BF16.
    #[cfg(feature = "bf16-cpu")]
    pub fn new_sliced_lowbit(salt: usize, positions: usize, bits: u8) -> Result<Self> {
        let mut owner = build_with(true, salt, SLICES_RING, false);
        for layer in &mut owner.sliced {
            for slice in std::mem::take(layer) {
                layer.push(slice.with_lowbit_up(bits)?);
            }
        }
        Ok(Self::from_owner(owner, positions, true))
    }

    /// A node of the sliced ring whose routed slices compute their up projection with the integer kernel of `intmat` (PERF-206): the up matrices as 4-bit codes against an input rounded to 8 bits, a quarter of their bytes
    /// (2.4 GB a node instead of 3.7); the down matrices, the shared expert, the Mamba-2 and attention weights stay BF16. An approximation of the model, not its bits.
    pub fn new_sliced_int(salt: usize, positions: usize) -> Result<Self> {
        Self::new_sliced_int_ring(salt, positions, IntParts::ROUTED)
    }

    /// A node of the BASE of the sliced ring: its slice of every expert of every MoE layer with the integer kernel on `IntParts::BASE`.
    pub fn new_sliced_base(salt: usize, positions: usize) -> Result<Self> {
        Self::new_sliced_int_ring(salt, positions, IntParts::BASE)
    }

    /// A node of the sliced ring (its slice of every expert of every MoE layer) with the integer kernel on the parts `parts` says.
    pub fn new_sliced_int_ring(salt: usize, positions: usize, parts: IntParts) -> Result<Self> {
        Self::new_sliced_int_parts(salt, positions, SLICES_RING, parts)
    }

    /// The same holding `slices_held` slices a MoE layer: for tests.
    pub fn new_sliced_int_with(salt: usize, positions: usize, slices_held: usize) -> Result<Self> {
        Self::new_sliced_int_parts(salt, positions, slices_held, IntParts::ROUTED)
    }

    /// A node of the sliced ring with the integer kernel on the parts `parts` says (PERF-206): the routed slices' up projection, the shared expert's, the Mamba-2 projections.
    pub fn new_sliced_int_parts(
        salt: usize,
        positions: usize,
        slices_held: usize,
        parts: IntParts,
    ) -> Result<Self> {
        let mut owner = build_with(true, salt, slices_held, false);
        if parts.routed {
            for layer in &mut owner.sliced {
                for slice in std::mem::take(layer) {
                    layer.push(slice.with_int_up()?);
                }
            }
        }
        if parts.shared {
            owner.shared = std::mem::take(&mut owner.shared)
                .into_iter()
                .map(|expert| expert.with_int_up())
                .collect::<Result<Vec<_>>>()?;
        }
        if parts.mamba {
            owner.mamba = std::mem::take(&mut owner.mamba)
                .into_iter()
                .map(|shard| {
                    shard.with_int_projections_bits(if parts.mamba_bits == 0 {
                        4
                    } else {
                        parts.mamba_bits
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        }
        if parts.attention {
            owner.attention = std::mem::take(&mut owner.attention)
                .into_iter()
                .map(|attention| {
                    attention.into_int(if parts.attention_bits == 0 {
                        4
                    } else {
                        parts.attention_bits
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        }
        Ok(Self::from_owner(owner, positions, true))
    }

    /// The same holding `slices_held` slices a MoE layer (an expert's slice is `k % slices_held`): for tests, which cannot hold 3.7 GB.
    pub fn new_sliced_with(salt: usize, positions: usize, slices_held: usize) -> Self {
        Self::from_owner(build_with(true, salt, slices_held, false), positions, true)
    }

    fn from_owner(owner: Owner, positions: usize, sliced: bool) -> Self {
        let caches = (0..owner.attention.len())
            .map(|_| {
                (
                    vec![0.1_f32; (positions + 128) * DIM],
                    vec![0.2_f32; (positions + 128) * DIM],
                )
            })
            .collect();
        Self {
            owner,
            caches,
            cache_positions: positions,
            sliced,
        }
    }

    /// The mean of the input that leaves about `target` of the experts' neurons at zero (read on one expert).
    pub fn input_mean_for_zero_fraction(&self, target: f64) -> f32 {
        calibrate(&self.owner, target)
    }

    /// For each layer, the weights it will read that are known before its input is (the Mamba-2 projections, the attention's four matrices, the shared expert; not the routed experts, which depend on the router's choice
    /// on the input): shared handles that another thread can read into the cache while the node waits for the exchange of the layer before (PERF-196).
    pub fn prefetch_plan(&self) -> Vec<Vec<Arc<[u16]>>> {
        let (mut m, mut e, mut a) = (0, 0, 0);
        PATTERN
            .bytes()
            .map(|kind| match kind {
                b'M' => {
                    m += 1;
                    self.owner.mamba[m - 1].weight_arcs().to_vec()
                }
                b'E' => {
                    e += 1;
                    self.owner.shared[e - 1].weight_arcs().to_vec()
                }
                _ => {
                    a += 1;
                    self.owner.attention[a - 1]
                        .read_geometry()
                        .into_iter()
                        .map(|(words, _, _)| words)
                        .collect()
                }
            })
            .collect()
    }

    /// The projection weights of layer `li` that are known before the layer's input is: the Mamba-2 in and out projections, the attention's four matrices, the shared expert's up projection (the routed experts depend on
    /// the router's choice and are left out), each as the handle, its columns, its rows and whether the experts' thread count splits it (else the dense one).
    fn read_ahead_targets(&self, li: usize) -> Vec<(Arc<[u16]>, usize, usize, bool)> {
        let kinds = PATTERN.as_bytes();
        let (mut m, mut e, mut a) = (0, 0, 0);
        for &k in &kinds[..li] {
            match k {
                b'M' => m += 1,
                b'E' => e += 1,
                _ => a += 1,
            }
        }
        match kinds[li] {
            b'M' => self.owner.mamba[m]
                .read_geometry()
                .into_iter()
                .map(|(words, cols, rows)| (words, cols, rows, false))
                .collect(),
            b'E' => {
                let shared = &self.owner.shared[e];
                let (up, cols, rows) = shared.up_read_geometry();
                vec![(up, cols, rows, true)]
            }
            _ => self.owner.attention[a]
                .read_geometry()
                .into_iter()
                .map(|(words, cols, rows)| (words, cols, rows, false))
                .collect(),
        }
    }

    /// Reads the weights of layer `li` that are known ahead (`read_ahead_targets`) into the caches of the cores that will read them, WAITING for the pool threads to finish: each part of a projection is touched by the
    /// pool thread that will compute it (`rowkernels::prefetch_pooled`). A measurement tool (the node waits for the read-ahead); `read_ahead` is the one to call while the node exchanges.
    pub fn prefetch_layer(&self, li: usize, dense_threads: usize, expert_threads: usize) {
        for (weights, cols, rows, experts) in self.read_ahead_targets(li) {
            let threads = if experts {
                expert_threads
            } else {
                dense_threads
            };
            prefetch_pooled(&weights, cols, rows, threads);
        }
    }

    /// Starts reading the weights of layer `li` ahead WITHOUT waiting, for a node that is about to wait for an exchange (PERF-196): the parts the pool workers will compute are handed to them, which read them until
    /// `gate.cancel()` is called (when the exchange is over; each notices within a microsecond, so a read-ahead longer than the wait costs nothing); the part of the calling thread itself is returned as a cursor to step
    /// through while it polls for the exchange. Reads only: no bit of any result changes.
    pub fn read_ahead(
        &self,
        li: usize,
        dense_threads: usize,
        expert_threads: usize,
        gate: &ReadAheadGate,
    ) -> ReadAheadCursor {
        let live = gate.live_token();
        let mut ranges = Vec::new();
        for (weights, cols, rows, experts) in self.read_ahead_targets(li) {
            let threads = if experts {
                expert_threads
            } else {
                dense_threads
            };
            prefetch_detached(&weights, cols, rows, threads, &live);
            let range = part_zero_range(cols, rows, threads);
            ranges.push((weights, range));
        }
        ReadAheadCursor::new(ranges, live)
    }

    /// Back to the start of a sequence: the Mamba-2 states are zeroed.
    pub fn reset(&mut self) {
        for m in &mut self.owner.mamba {
            m.reset();
        }
    }

    /// Starts a pass: `seed` fixes the input rows and the routes, so that nodes given the same seed agree on both, as the nodes of a ring that run the same router do.
    pub fn begin(&self, cfg: RingPass, seed: u64) -> Result<PassState> {
        if cfg.rows == 0
            || cfg.rows > ROUTE_TOKENS
            || cfg.positions > self.cache_positions
            || !(1..=3).contains(&cfg.copies)
        {
            return Err(EngineError::InvalidConfig(
                "a ring pass needs rows, positions within the cache and 1 to 3 copies",
            ));
        }
        if cfg.sliced != self.sliced {
            return Err(EngineError::InvalidConfig(
                "a sliced pass needs a node built with new_sliced, and the other way round",
            ));
        }
        let mut rng = Lcg(seed);
        let x = (0..cfg.rows * HIDDEN)
            .map(|_| rng.unit() - 0.5 + cfg.mean)
            .collect();
        Ok(PassState {
            rng,
            cfg,
            x,
            m: 0,
            e: 0,
            a: 0,
        })
    }

    /// The owner's partial output of layer `li` for the pass's rows, into `out` (`rows * ROW_VALUES`). Layers must be run in order, 0 to `LAYERS - 1`, each followed by `PassState::advance` with the ring's sum.
    pub fn layer(&mut self, li: usize, st: &mut PassState, out: &mut [f32]) -> Result<()> {
        let cfg = st.cfg;
        let rows = cfg.rows;
        if li >= LAYERS || out.len() != rows * HIDDEN {
            return Err(EngineError::InvalidConfig(
                "a layer's output has the wrong shape",
            ));
        }
        match PATTERN.as_bytes()[li] {
            b'M' => {
                self.owner.mamba[st.m].step(&st.x, rows, cfg.dense_threads, out)?;
                st.m += 1;
            }
            b'E' => {
                let e = st.e;
                let chosen = if cfg.real_routes {
                    let start = (st.rng.next() as usize) % (ROUTE_TOKENS - rows + 1);
                    let routes = real_routes().ok_or(EngineError::InvalidConfig(
                        "the real routes file is missing",
                    ))?;
                    draw_real(routes, e, start, rows)
                } else {
                    draw(&mut st.rng, rows)
                };
                // the experts this node runs: with copies, the busiest owner's whole experts (the slowest owner sets a layer's time); sliced, ITS SLICE of every distinct expert of the pass, in the order of their index
                let mine: Vec<(usize, &Relu2Expert)> = if cfg.sliced {
                    let mut distinct: Vec<usize> = chosen.iter().flatten().copied().collect();
                    distinct.sort_unstable();
                    distinct.dedup();
                    let held = &self.owner.sliced[e];
                    distinct
                        .into_iter()
                        .map(|k| (k, &held[k % held.len()]))
                        .collect()
                } else {
                    let per_owner = assign(&chosen, cfg.copies);
                    let busiest = (0..OWNERS)
                        .max_by_key(|&o| (per_owner[o].len(), OWNERS - o))
                        .expect("owners");
                    per_owner[busiest]
                        .iter()
                        .map(|&k| (k, &self.owner.experts[e][(k / OWNERS) % HELD]))
                        .collect()
                };
                // the shared expert first (it writes `out`), then the routed experts' outputs added in that order, each row weighted 1 / 6
                // experts with the integer up projection (the routed slices, the shared expert) take the layer's input rows rounded to 8 bits, once for all of them
                let int_inputs: Vec<crate::intmat::IntInput> = if self.owner.shared[e].has_int_up()
                    || (cfg.sliced && self.owner.sliced[e].first().is_some_and(|s| s.has_int_up()))
                {
                    (0..rows)
                        .map(|r| crate::intmat::IntInput::of(&st.x[r * HIDDEN..(r + 1) * HIDDEN]))
                        .collect::<Result<_>>()?
                } else {
                    Vec::new()
                };
                if self.owner.shared[e].has_int_up() {
                    let inputs: Vec<&crate::intmat::IntInput> = int_inputs.iter().collect();
                    self.owner.shared[e].forward_int(&inputs, cfg.skip, cfg.expert_threads, out)?;
                } else {
                    self.owner.shared[e].forward(&st.x, rows, cfg.skip, cfg.expert_threads, out)?;
                }
                let weight = 1.0 / TOP_K as f32;
                // the rows that chose an expert, their inputs and the expert's output: buffers kept across the experts of the layer (PERF-203: the three allocations of every call cost 2.3 ms of a six-row pass)
                let (mut sel, mut xs, mut o): (Vec<usize>, Vec<f32>, Vec<f32>) =
                    (Vec::new(), Vec::new(), Vec::new());
                for (k, expert) in mine {
                    sel.clear();
                    sel.extend((0..rows).filter(|&r| chosen[r].contains(&k)));
                    o.clear();
                    o.resize(sel.len() * HIDDEN, 0.0);
                    if expert.has_int_up() {
                        let inputs: Vec<&crate::intmat::IntInput> =
                            sel.iter().map(|&r| &int_inputs[r]).collect();
                        expert.forward_int(&inputs, cfg.skip, cfg.expert_threads, &mut o)?;
                    } else {
                        xs.clear();
                        for &r in &sel {
                            xs.extend_from_slice(&st.x[r * HIDDEN..(r + 1) * HIDDEN]);
                        }
                        expert.forward(&xs, sel.len(), cfg.skip, cfg.expert_threads, &mut o)?;
                    }
                    for (i, &r) in sel.iter().enumerate() {
                        for (y, v) in out[r * HIDDEN..(r + 1) * HIDDEN]
                            .iter_mut()
                            .zip(&o[i * HIDDEN..(i + 1) * HIDDEN])
                        {
                            *y += v * weight;
                        }
                    }
                }
                st.e += 1;
            }
            _ => {
                let att = &self.owner.attention[st.a];
                let t = cfg.dense_threads;
                // the integer projections (PERF-206) round the layer's input rows once for q, k and v
                let (q, k, v) = match &att.int {
                    Some([wq, wk, wv, _]) => {
                        let kernel = crate::intmat::IntKernel::best();
                        let inputs = Arc::new(
                            (0..rows)
                                .map(|r| {
                                    crate::intmat::IntInput::of(&st.x[r * HIDDEN..(r + 1) * HIDDEN])
                                })
                                .collect::<Result<Vec<_>>>()?,
                        );
                        (
                            wq.project_pooled(kernel, &inputs, t)?,
                            wk.project_pooled(kernel, &inputs, t)?,
                            wv.project_pooled(kernel, &inputs, t)?,
                        )
                    }
                    None => (
                        project_pooled(&att.wq, HIDDEN, QH * DIM, &st.x, rows, t),
                        project_pooled(&att.wk, HIDDEN, DIM, &st.x, rows, t),
                        project_pooled(&att.wv, HIDDEN, DIM, &st.x, rows, t),
                    ),
                };
                let (keys, values) = &mut self.caches[st.a];
                let n = cfg.positions;
                for r in 0..rows {
                    keys[(n + r) * DIM..(n + r + 1) * DIM]
                        .copy_from_slice(&k[r * DIM..(r + 1) * DIM]);
                    values[(n + r) * DIM..(n + r + 1) * DIM]
                        .copy_from_slice(&v[r * DIM..(r + 1) * DIM]);
                }
                let (keys, values) = (&*keys, &*values);
                let key = |p: usize| &keys[p * DIM..(p + 1) * DIM];
                let value = |p: usize| &values[p * DIM..(p + 1) * DIM];
                let mut ctx = vec![0_f32; rows * QH * DIM];
                let mut scratch = Scratch::new_rows(n + rows, DIM, QH, rows.min(ROWS_TOGETHER))?;
                if rows >= 2 {
                    let mut r0 = 0;
                    while r0 < rows {
                        let rb = ROWS_TOGETHER.min(rows - r0);
                        attend_group_rows::<2>(
                            &q[r0 * QH * DIM..(r0 + rb) * QH * DIM],
                            rb,
                            DIM,
                            n + r0,
                            key,
                            value,
                            &mut scratch,
                            &mut ctx[r0 * QH * DIM..(r0 + rb) * QH * DIM],
                        )?;
                        r0 += rb;
                    }
                } else {
                    attend_group::<2>(&q, DIM, n, key, value, &mut scratch, &mut ctx)?;
                }
                let result = match &att.int {
                    Some([_, _, _, wo]) => wo.project_pooled(
                        crate::intmat::IntKernel::best(),
                        &Arc::new(
                            ctx.as_chunks::<{ QH * DIM }>()
                                .0
                                .iter()
                                .map(|row| crate::intmat::IntInput::of(row))
                                .collect::<Result<Vec<_>>>()?,
                        ),
                        t,
                    )?,
                    None => project_pooled(&att.wo, QH * DIM, HIDDEN, &ctx, rows, t),
                };
                out.copy_from_slice(&result);
                st.a += 1;
            }
        }
        Ok(())
    }

    /// The owner's slice of the output head for the pass's rows (the logits of 8,192 of the 131,072 tokens). Not exchanged here.
    pub fn head(&self, st: &PassState) -> Vec<f32> {
        self.head_of(&st.x, st.cfg.rows, st.cfg.dense_threads)
    }

    /// The same for `rows` rows of a residual stream given as they are (the rows of two half-passes put one after the other are one head call: the head's weights are read once).
    pub fn head_of(&self, x: &[f32], rows: usize, dense_threads: usize) -> Vec<f32> {
        project_pooled(&self.owner.head, HIDDEN, HEAD_ROWS, x, rows, dense_threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(v: &[f32]) -> u64 {
        v.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, x| {
            (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// The design of the sliced ring: an expert's neurons cut into 16 contiguous slices (rows of the up matrix, neuron-major rows of the down matrix), each slice run on its own, add up to the whole expert's
    /// output; the order of the additions differs, so the sum agrees to rounding, not to the bit.
    #[test]
    fn the_sixteen_slices_of_an_expert_add_up_to_the_whole_expert() {
        let mut rng = Lcg(11);
        let up: Vec<u16> = (0..HIDDEN * WIDTH)
            .map(|_| (((rng.unit() - 0.5) * 0.2 - 0.003).to_bits() >> 16) as u16)
            .collect();
        let down: Vec<u16> = (0..HIDDEN * WIDTH)
            .map(|_| (((rng.unit() - 0.5) * 0.1).to_bits() >> 16) as u16)
            .collect();
        let whole = Relu2Expert::new(HIDDEN, WIDTH, up.clone(), down.clone()).unwrap();
        let x: Vec<f32> = (0..HIDDEN).map(|_| rng.unit() - 0.5 + 0.04).collect();
        let mut want = vec![0_f32; HIDDEN];
        whole.forward(&x, 1, true, 1, &mut want).unwrap();
        let sw = WIDTH / OWNERS;
        let mut got = vec![0_f32; HIDDEN];
        for s in 0..OWNERS {
            let part = Relu2Expert::new(
                HIDDEN,
                sw,
                up[s * sw * HIDDEN..(s + 1) * sw * HIDDEN].to_vec(),
                down[s * sw * HIDDEN..(s + 1) * sw * HIDDEN].to_vec(),
            )
            .unwrap();
            let mut o = vec![0_f32; HIDDEN];
            part.forward(&x, 1, true, 1, &mut o).unwrap();
            for (g, v) in got.iter_mut().zip(&o) {
                *g += v;
            }
        }
        let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs())).max(1e-9);
        let worst = want
            .iter()
            .zip(&got)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 1e-4 * scale,
            "slices differ from the whole by {worst} (scale {scale})"
        );
        assert!(
            scale > 0.,
            "the expert's output was all zero: the check proved nothing"
        );
    }

    /// A node of the sliced ring runs a whole pass (52 layers) and gives the same stream, bit for bit, at any number of expert and dense threads and in a second node built the same way; a sliced pass needs a sliced node.
    #[test]
    fn a_sliced_node_runs_a_whole_pass_with_the_same_bits_at_any_thread_count() {
        let run = |dense: usize, expert: usize, rows: usize| -> u64 {
            let mut node = HybridNode::new_sliced_with(3, 64, 8);
            let cfg = RingPass {
                rows,
                positions: 64,
                mean: node.input_mean_for_zero_fraction(0.909),
                skip: true,
                copies: 3,
                real_routes: false,
                dense_threads: dense,
                expert_threads: expert,
                sliced: true,
            };
            let mut st = node.begin(cfg, 42).unwrap();
            let mut out = vec![0_f32; rows * HIDDEN];
            for li in 0..LAYERS {
                node.layer(li, &mut st, &mut out).unwrap();
                st.advance(&out);
            }
            assert!(st.x.iter().all(|v| v.is_finite()));
            hash(&st.x)
        };
        for rows in [1, 4] {
            let reference = run(1, 1, rows);
            assert_eq!(run(2, 3, rows), reference, "rows {rows}: 2 + 3 threads");
            assert_eq!(run(1, 1, rows), reference, "rows {rows}: a second node");
        }
        assert_ne!(
            run(1, 1, 1),
            run(1, 1, 4),
            "one row and four rows are different passes"
        );
        let node = HybridNode::new_sliced_with(3, 64, 8);
        let mut cfg = RingPass {
            rows: 1,
            positions: 64,
            mean: 0.04,
            skip: true,
            copies: 3,
            real_routes: false,
            dense_threads: 1,
            expert_threads: 1,
            sliced: false,
        };
        assert!(
            node.begin(cfg, 1).is_err(),
            "a copies pass on a sliced node"
        );
        cfg.sliced = true;
        assert!(node.begin(cfg, 1).is_ok());
    }

    /// A node whose slices (and, in the second round, Mamba-2 projections, shared expert and attention projections) run the integer kernel (PERF-206) gives the same stream at any number of expert and dense threads and
    /// in a second node, and a stream that differs from the BF16 node's (it is an approximation) while staying close to it.
    #[test]
    fn an_integer_node_runs_a_whole_pass_with_the_same_bits_at_any_thread_count() {
        for parts in [IntParts::ROUTED, IntParts::from_mask(15), IntParts::BASE] {
            integer_node_round(parts);
        }
        assert_eq!(
            IntParts::BASE,
            IntParts::from_mask(15)
                .with_mamba_bits(6)
                .with_attention_bits(6)
        );
        assert_eq!(IntParts::BASE.mask(), 15);
        for mask in 0..16 {
            assert_eq!(IntParts::from_mask(mask).mask(), mask);
        }
        assert_eq!(default_expert_threads(true), 1);
        assert_eq!(default_expert_threads(false), default_threads());
    }

    fn integer_node_round(parts: IntParts) {
        let run = |integer: bool, dense: usize, expert: usize, rows: usize| -> (u64, Vec<f32>) {
            let mut node = if integer {
                HybridNode::new_sliced_int_parts(3, 64, 8, parts).unwrap()
            } else {
                HybridNode::new_sliced_with(3, 64, 8)
            };
            let cfg = RingPass {
                rows,
                positions: 64,
                mean: node.input_mean_for_zero_fraction(0.909),
                skip: true,
                copies: 3,
                real_routes: false,
                dense_threads: dense,
                expert_threads: expert,
                sliced: true,
            };
            let mut st = node.begin(cfg, 42).unwrap();
            let mut out = vec![0_f32; rows * HIDDEN];
            for li in 0..LAYERS {
                node.layer(li, &mut st, &mut out).unwrap();
                st.advance(&out);
            }
            assert!(st.x.iter().all(|v| v.is_finite()));
            (hash(&st.x), st.x.clone())
        };
        for rows in [1, 4] {
            let (reference, stream) = run(true, 1, 1, rows);
            assert_eq!(
                run(true, 2, 3, rows).0,
                reference,
                "rows {rows}: 2 + 3 threads"
            );
            assert_eq!(
                run(true, 1, 1, rows).0,
                reference,
                "rows {rows}: a second node"
            );
            let (exact_hash, exact) = run(false, 1, 1, rows);
            assert_ne!(
                exact_hash, reference,
                "rows {rows}: the integer node is an approximation"
            );
            let norm = exact
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt();
            let gap = exact
                .iter()
                .zip(&stream)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                gap < 0.5 * norm,
                "{parts:?} rows {rows}: the integer stream is far from the BF16 one ({gap} against {norm})"
            );
        }
    }
}
