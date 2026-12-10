//! One owner's share of a Mamba-2 layer (ADR 0100, PERF-175): the heads of the layer an owner serves, with the B and C of the group that serves them, its rows of the input projection and its
//! columns of the output projection. The share's output is a partial sum of the layer's output: the partial outputs of all the owners, added up, are the layer's output, as for the attention
//! shards, so a session peer that asks every owner holds neither the layer's matrices nor its state.
//!
//! The step of a layer for one row: the RMS norm of the input row, the input projection (`z`, `x`, `B`, `C` and `dt` rows), the causal convolution over `x`, `B` and `C` with its
//! `kernel - 1` positions of state and SiLU, `dt = softplus(dt + bias)`, `dA = exp(dt * A)` with `A = -exp(a_log)`, the state update of every head `S = dA * S + (dt * x) outer B` and its
//! read-out `y = S . C + D * x`, the gate `y * silu(z)`, the RMS norm of the share's values and the output projection. The rows of a pass go through the recurrence one after the other (each
//! row's state is the previous row's); the projections are independent of the rows around them, so the result for a row does not depend on how the rows were grouped.
//!
//! Every operation has a fixed order (the dot products are `rowkernels::dot`, the recurrence's reductions are four-lane-then-tree sums), so the plain compilation, the AVX2 one and any split of
//! the projections among threads give the same bits. The state of a share (the `heads * head_dim * state` floats of the recurrence and the convolution's positions) is fixed whatever the
//! length of the context and can be copied (`Mamba2State`) to take back the rows of a pass of guesses that were not accepted.
// The loops index the arrays the way the kernels they stand for do (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]
use crate::intmat::{IntInput, IntKernel, IntMatrix};
use crate::rowkernels::{has_avx2, project_pooled};
use crate::{EngineError, Result, finite};
use std::sync::Arc;
use std::time::Instant;

/// Where the time of a Mamba-2 layer's step goes (PERF-232): the phases `step_inner` times while profiling is on.
pub const MAMBA_PHASES: [&str; 6] = ["norm", "in_proj", "conv", "recurrence", "gate", "out_proj"];
static MAMBA_PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MAMBA_NS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
static MAMBA_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Turns the timing of the phases of a Mamba-2 step on or off (off by default: a step then costs one relaxed load more).
pub fn set_mamba_profile(on: bool) {
    MAMBA_PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The steps timed since the last call and the nanoseconds each phase (`MAMBA_PHASES`) took in them, and starts again from zero.
pub fn take_mamba_profile() -> (u64, [u64; 6]) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MAMBA_STEPS.swap(0, Relaxed),
        std::array::from_fn(|i| MAMBA_NS[i].swap(0, Relaxed)),
    )
}

/// The clock of one step's phases: `None` (nothing timed) unless `set_mamba_profile(true)`.
struct Laps(Option<Instant>);

impl Laps {
    fn start() -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        if MAMBA_PROFILE.load(Relaxed) {
            MAMBA_STEPS.fetch_add(1, Relaxed);
            Self(Some(Instant::now()))
        } else {
            Self(None)
        }
    }

    /// Adds the time since the last lap (or the start) to `phase`.
    fn lap(&mut self, phase: usize) {
        if let Some(t) = self.0.as_mut() {
            MAMBA_NS[phase].fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            *t = Instant::now();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mamba2ShardConfig {
    pub hidden: usize,
    /// The heads of this share.
    pub heads: usize,
    pub head_dim: usize,
    /// The width of B and C and the second side of every head's state (a multiple of 8).
    pub state: usize,
    /// The width of the causal convolution.
    pub kernel: usize,
}
impl Mamba2ShardConfig {
    /// The share's `x` (and `z`) width.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
    /// The channels of the convolution: `x`, `B` and `C`.
    pub fn conv_channels(&self) -> usize {
        self.inner() + 2 * self.state
    }
    /// The rows of the input projection: `z`, `x`, `B`, `C` and one `dt` a head.
    pub fn in_rows(&self) -> usize {
        2 * self.inner() + 2 * self.state + self.heads
    }
}

/// The weights of a share. `in_proj` holds `in_rows` rows of `hidden` BF16 weights (the order of the rows: `z`, `x`, `B`, `C`, `dt`), `out_proj` `hidden` rows of `inner` weights.
pub struct Mamba2ShardWeights {
    /// Shared so that the projections can be split among the parked workers (`rowkernels::project_pooled`) without a thread started per call.
    pub in_proj: Arc<[u16]>,
    pub out_proj: Arc<[u16]>,
    /// `conv_channels` rows of `kernel` taps.
    pub conv_w: Vec<f32>,
    pub conv_b: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    pub d: Vec<f32>,
    /// The scale of the gated RMS norm (`inner` values).
    pub norm: Vec<f32>,
    /// The scale of the RMS norm of the input row (`hidden` values).
    pub pre_norm: Vec<f32>,
}

impl Mamba2ShardWeights {
    /// The weights of the heads `first..first + count` of this share (`cfg` its configuration): their `z`, `x` and `dt` rows of the input projection, the share's `B` and `C` rows (the group's, which every head of the group
    /// uses), the convolution's channels of those heads' `x` and of `B` and `C`, their columns of the output projection and their slice of the gated norm's scale. The configuration is that of the smaller share. The
    /// owners of one group of the model are such shares of the group's share (ADR 0102).
    pub fn heads(
        &self,
        cfg: Mamba2ShardConfig,
        first: usize,
        count: usize,
    ) -> Result<(Mamba2ShardConfig, Self)> {
        if count == 0 || first + count > cfg.heads {
            return Err(EngineError::InvalidConfig(
                "the heads of a share are inside the share",
            ));
        }
        let (h, hd, st, k, inner) = (cfg.hidden, cfg.head_dim, cfg.state, cfg.kernel, cfg.inner());
        let small = Mamba2ShardConfig {
            heads: count,
            ..cfg
        };
        let (first_x, own) = (first * hd, count * hd);
        let rows = |start: usize, n: usize| &self.in_proj[start * h..(start + n) * h];
        let mut in_proj = Vec::with_capacity(small.in_rows() * h);
        in_proj.extend_from_slice(rows(first_x, own)); // z
        in_proj.extend_from_slice(rows(inner + first_x, own)); // x
        in_proj.extend_from_slice(rows(2 * inner, 2 * st)); // B and C of the group
        in_proj.extend_from_slice(rows(2 * inner + 2 * st + first, count)); // dt
        let (mut conv_w, mut conv_b) = (Vec::new(), Vec::new());
        for (start, n) in [(first_x, own), (inner, 2 * st)] {
            conv_w.extend_from_slice(&self.conv_w[start * k..(start + n) * k]);
            conv_b.extend_from_slice(&self.conv_b[start..start + n]);
        }
        let mut out_proj = Vec::with_capacity(h * own);
        for r in 0..h {
            out_proj
                .extend_from_slice(&self.out_proj[r * inner + first_x..r * inner + first_x + own]);
        }
        Ok((
            small,
            Self {
                in_proj: in_proj.into(),
                out_proj: out_proj.into(),
                conv_w,
                conv_b,
                dt_bias: self.dt_bias[first..first + count].to_vec(),
                a_log: self.a_log[first..first + count].to_vec(),
                d: self.d[first..first + count].to_vec(),
                norm: self.norm[first_x..first_x + own].to_vec(),
                pre_norm: self.pre_norm.clone(),
            },
        ))
    }
}

/// The state of a share: what has to be copied to take back rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba2State {
    ssm: Vec<f32>,
    conv: Vec<f32>,
}
impl Mamba2State {
    /// Bytes of the state.
    pub fn bytes(&self) -> usize {
        (self.ssm.len() + self.conv.len()) * 4
    }
    /// This state made equal to `other` (the same shape) without a new allocation: the recurrence's part is 128 KB at the real widths, and an allocation of that size is a system call on musl (the static programs of the cloud)
    /// and a few microseconds elsewhere.
    fn copy_from(&mut self, other: &Mamba2State) {
        self.ssm.copy_from_slice(&other.ssm);
        self.conv.copy_from_slice(&other.conv);
    }
}

/// The rows of a recorded pass whose values a share keeps between passes: a pass of guesses has a few rows, a prompt hundreds (and does not record).
const KEPT_ROWS: usize = 16;

/// What one row of a pass puts in the recurrence, kept so that the state after the row can be made again: `da` of each head, `xv` of each head's channels, the group's `b`, and the convolution's window after the row.
struct RowLog {
    da: Vec<f32>,
    xv: Vec<f32>,
    b: Vec<f32>,
    conv: Vec<f32>,
}

pub struct Mamba2Shard {
    cfg: Mamba2ShardConfig,
    w: Mamba2ShardWeights,
    state: Mamba2State,
    /// The two projections as 4-bit integer matrices (PERF-206), when the share was converted with `with_int_projections`; the BF16 ones are then empty.
    int: Option<IntProjections>,
    /// The heads (first, count) whose columns of the output projection this share holds, when it computes more heads than it projects (`with_owned_heads`); `None`: all of them.
    own: Option<(usize, usize)>,
    /// Keep the state after every row of a pass of more than one row (`set_record`): the rows of guesses that are not accepted are taken back with `rollback`.
    record: bool,
    /// What `rollback` needs, kept only with `set_record` and only for a pass of more than one row: the state BEFORE the pass (one copy: a copy a row moved megabytes a pass and cost 2 ms a row in the cloud, PERF-218), and the
    /// values of each row (`logs`). A row taken back to is made again from them by running the recurrence on those values, which gives the bits of the first time (the recurrence is the same function). The buffers are reused from pass to pass.
    base: Option<Mamba2State>,
    logs: Vec<RowLog>,
    /// The rows of the last recorded pass (0: nothing to take back to).
    recorded_rows: usize,
    /// The way a rollback was made before PERF-219, kept to measure the two in one run (`set_copy_rollback`): the state copied after EVERY row of a recorded pass. Off by default.
    copy_rollback: bool,
    checkpoints: Vec<Mamba2State>,
}

struct IntProjections {
    in_proj: Arc<IntMatrix>,
    out_proj: Arc<IntMatrix>,
}

fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    (1. + x.exp()).ln()
}
fn sum8(l: &[f32; 8]) -> f32 {
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// One row of a head's state: `s = da * s + xv * b` and the eight lane sums of `s * c`, the lanes taken in the order of the state's values. The plain loop is the definition; `recurrence_avx2` does the same operations on eight lanes at a time
/// (a multiply, a multiply and an add, never fused) and gives the same bits.
fn recurrence_plain(s: &mut [f32], b: &[f32], c: &[f32], da: f32, xv: f32) -> [f32; 8] {
    let mut lanes = [0_f32; 8];
    let mut n = 0;
    while n < s.len() {
        for k in 0..8 {
            s[n + k] = da * s[n + k] + xv * b[n + k];
            lanes[k] += s[n + k] * c[n + k];
        }
        n += 8;
    }
    lanes
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn recurrence_avx2(s: &mut [f32], b: &[f32], c: &[f32], da: f32, xv: f32) -> [f32; 8] {
    use std::arch::x86_64::*;
    debug_assert!(s.len().is_multiple_of(8) && b.len() >= s.len() && c.len() >= s.len());
    // SAFETY: the loads and stores stay inside the three slices (`s.len()` a multiple of 8, `b` and `c` at least as long), and the caller checked that the CPU has AVX2.
    unsafe {
        let (dav, xvv) = (_mm256_set1_ps(da), _mm256_set1_ps(xv));
        let mut lanes = _mm256_setzero_ps();
        let mut n = 0;
        while n < s.len() {
            let sv = _mm256_loadu_ps(s.as_ptr().add(n));
            let bv = _mm256_loadu_ps(b.as_ptr().add(n));
            let cv = _mm256_loadu_ps(c.as_ptr().add(n));
            let next = _mm256_add_ps(_mm256_mul_ps(dav, sv), _mm256_mul_ps(xvv, bv));
            _mm256_storeu_ps(s.as_mut_ptr().add(n), next);
            lanes = _mm256_add_ps(lanes, _mm256_mul_ps(next, cv));
            n += 8;
        }
        let mut out = [0_f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), lanes);
        out
    }
}

fn recurrence(s: &mut [f32], b: &[f32], c: &[f32], da: f32, xv: f32, avx2: bool) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` is true only where the CPU was found to have AVX2 (`rowkernels::has_avx2`).
        return unsafe { recurrence_avx2(s, b, c, da, xv) };
    }
    let _ = avx2;
    recurrence_plain(s, b, c, da, xv)
}

impl Mamba2Shard {
    pub fn new(cfg: Mamba2ShardConfig, w: Mamba2ShardWeights) -> Result<Self> {
        let bad = |what: &'static str| Err(EngineError::InvalidConfig(what));
        if cfg.hidden == 0 || !cfg.hidden.is_multiple_of(32) || cfg.heads == 0 || cfg.head_dim == 0
        {
            return bad("mamba hidden size must be a multiple of 32 and the heads not empty");
        }
        if !cfg.inner().is_multiple_of(32)
            || cfg.state == 0
            || !cfg.state.is_multiple_of(8)
            || cfg.kernel < 2
        {
            return bad(
                "mamba inner width must be a multiple of 32, the state of 8 and the kernel at least 2",
            );
        }
        let (h, i, c) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
        if w.in_proj.len() != cfg.in_rows() * h
            || w.out_proj.len() != h * i
            || w.conv_w.len() != c * cfg.kernel
            || w.conv_b.len() != c
            || w.dt_bias.len() != cfg.heads
            || w.a_log.len() != cfg.heads
            || w.d.len() != cfg.heads
            || w.norm.len() != i
            || w.pre_norm.len() != h
        {
            return bad("mamba weights do not match the configuration");
        }
        let state = Mamba2State {
            ssm: vec![0.; cfg.heads * cfg.head_dim * cfg.state],
            conv: vec![0.; (cfg.kernel - 1) * c],
        };
        Ok(Self {
            cfg,
            w,
            state,
            int: None,
            own: None,
            record: false,
            base: None,
            logs: Vec::new(),
            recorded_rows: 0,
            copy_rollback: false,
            checkpoints: Vec::new(),
        })
    }

    /// Keeps (or stops keeping) the state after each row of a pass of more than one row, so that `rollback` can take back the rows of guesses that were not accepted without running the accepted ones again. A state is
    /// the recurrence's `heads * head_dim * state` values and the convolution's window: copied a row of a pass of guesses, and only then.
    pub fn set_record(&mut self, on: bool) {
        self.record = on;
        self.recorded_rows = 0;
        self.checkpoints = Vec::new();
        if !on {
            self.base = None;
            self.logs = Vec::new();
        }
    }

    /// Makes the rollback the way it was before PERF-219 (a copy of the whole state after every row of a recorded pass) instead of one copy and the rows made again: for measuring one against the other, the results are the
    /// same bits. Takes the recorded rows away; call it before `set_record`.
    pub fn set_copy_rollback(&mut self, on: bool) {
        self.copy_rollback = on;
        self.recorded_rows = 0;
        self.checkpoints = Vec::new();
    }

    /// Takes the share back to its state after the first `keep` rows of the last pass (`1 <= keep <= rows`); a pass of one row has nothing to take back. The checkpoints are dropped.
    pub fn rollback(&mut self, keep: usize) -> Result<()> {
        if self.recorded_rows == 0 {
            return if keep == 1 {
                Ok(())
            } else {
                Err(EngineError::InvalidConfig(
                    "nothing recorded to take rows back to",
                ))
            };
        }
        if keep == 0 || keep > self.recorded_rows {
            return Err(EngineError::InvalidConfig(
                "a rollback keeps at least one row and at most the rows of the pass",
            ));
        }
        if self.copy_rollback {
            self.state = self.checkpoints[keep - 1].clone();
            self.checkpoints = Vec::new();
            self.recorded_rows = 0;
            return Ok(());
        }
        if keep < self.recorded_rows {
            // the state before the pass, then the first `keep` rows of the recurrence again (its read-out is not needed: `c` is `b` and the lanes are dropped)
            let (heads, hd, state, avx2) = (
                self.cfg.heads,
                self.cfg.head_dim,
                self.cfg.state,
                has_avx2(),
            );
            let Self {
                state: now,
                base,
                logs,
                ..
            } = self;
            let before = base.as_ref().ok_or(EngineError::InvalidConfig(
                "nothing recorded to take rows back to",
            ))?;
            now.copy_from(before);
            for log in &logs[..keep] {
                for h in 0..heads {
                    for q in 0..hd {
                        let s = &mut now.ssm[(h * hd + q) * state..(h * hd + q + 1) * state];
                        let _ = recurrence(s, &log.b, &log.b, log.da[h], log.xv[h * hd + q], avx2);
                    }
                }
            }
            now.conv.copy_from_slice(&logs[keep - 1].conv);
        }
        self.recorded_rows = 0;
        Ok(())
    }

    /// The columns of the output projection this share holds: the owned heads' (`count * head_dim`), or all of them.
    fn out_cols(&self) -> usize {
        self.own
            .map_or(self.cfg.inner(), |(_, count)| count * self.cfg.head_dim)
    }

    /// (Option 2 of ADR 0102: measured by `examples/mamba-group-bench.rs`, not chosen: the group's norm is put right after the first butterfly step instead, `step_scaled`.) This share computing ALL its heads (the recurrence and the gated norm of the whole group: the norm is over `inner / n_groups` values, which two owners of one group both need) but projecting only the heads
    /// `first..first + count`: the output is those heads' part of the layer's output, so the owners of a group, each with its own heads, add up to the group's output. Called before the integer conversion; the
    /// owned heads' columns must be a multiple of 32.
    pub fn with_owned_heads(mut self, first: usize, count: usize) -> Result<Self> {
        let (hd, h, inner) = (self.cfg.head_dim, self.cfg.hidden, self.cfg.inner());
        if self.int.is_some() || self.own.is_some() {
            return Err(EngineError::InvalidConfig(
                "the owned heads are set once, before the integer conversion",
            ));
        }
        if count == 0 || first + count > self.cfg.heads || !(count * hd).is_multiple_of(32) {
            return Err(EngineError::InvalidConfig(
                "the owned heads are inside the share and their columns a multiple of 32",
            ));
        }
        let mut out_proj = Vec::with_capacity(h * count * hd);
        for r in 0..h {
            out_proj.extend_from_slice(
                &self.w.out_proj[r * inner + first * hd..r * inner + (first + count) * hd],
            );
        }
        self.w.out_proj = out_proj.into();
        self.own = Some((first, count));
        Ok(self)
    }

    /// This share with both projections computed by the integer kernel of `intmat` (PERF-206): 4-bit codes of the plain low-bit fit against the input rounded to 8 bits a group of 32, a quarter of the bytes; the BF16
    /// matrices are dropped. An approximation of the BF16 share, the same bits on every CPU and for any number of threads.
    pub fn with_int_projections(self) -> Result<Self> {
        self.with_int_projections_bits(4)
    }

    /// The same with codes of `bits` (4 to 7): 4-bit codes take a quarter of the BF16 bytes, 5 to 7-bit codes a half (a byte each), at the same multiply-adds; the Mamba-2 projections are the sensitive matrices (PERF-206).
    pub fn with_int_projections_bits(mut self, bits: u8) -> Result<Self> {
        let (h, i, rows) = (self.cfg.hidden, self.out_cols(), self.cfg.in_rows());
        let in_proj = IntMatrix::from_words_bits(rows, h, bits, &self.w.in_proj)?;
        let out_proj = IntMatrix::from_words_bits(h, i, bits, &self.w.out_proj)?;
        self.w.in_proj = Arc::from(Vec::<u16>::new());
        self.w.out_proj = Arc::from(Vec::<u16>::new());
        self.int = Some(IntProjections {
            in_proj: Arc::new(in_proj),
            out_proj: Arc::new(out_proj),
        });
        Ok(self)
    }
    /// Whether the projections run on the integer kernel.
    pub fn has_int_projections(&self) -> bool {
        self.int.is_some()
    }
    pub fn config(&self) -> Mamba2ShardConfig {
        self.cfg
    }
    /// The BF16 weights of the share (the projections are empty once the share went to the integer stack): what a share bundle writes.
    pub fn weights(&self) -> &Mamba2ShardWeights {
        &self.w
    }
    /// Bytes of the weights a step reads (the two matrices, BF16 or integer).
    pub fn weight_bytes(&self) -> usize {
        match &self.int {
            Some(int) => int.in_proj.bytes() + int.out_proj.bytes(),
            None => (self.w.in_proj.len() + self.w.out_proj.len()) * 2,
        }
    }
    /// The two weight matrices a step reads (the input and the output projection) as 16-bit words, for a prefetch: BF16 values, or the bytes of the integer matrices (blocks of 8 rows) when the projections are integer.
    #[doc(hidden)]
    pub fn weight_slices(&self) -> [&[u16]; 2] {
        match &self.int {
            Some(int) => [int.in_proj.as_words(), int.out_proj.as_words()],
            None => [&self.w.in_proj[..], &self.w.out_proj[..]],
        }
    }
    /// The two matrices as shared handles, for a thread that reads them into the cache ahead of the node's compute (`HybridNode::prefetch_plan`).
    pub fn weight_arcs(&self) -> [Arc<[u16]>; 2] {
        match &self.int {
            Some(int) => [int.in_proj.words(), int.out_proj.words()],
            None => [self.w.in_proj.clone(), self.w.out_proj.clone()],
        }
    }
    /// What the read-ahead needs of the two matrices: each as shared words, the words of one row (of one block of 8 rows for the integer matrices) and the number of rows (blocks), which is how the projection splits its work
    /// among threads.
    pub fn read_geometry(&self) -> [(Arc<[u16]>, usize, usize); 2] {
        match &self.int {
            Some(int) => [
                (
                    int.in_proj.words(),
                    int.in_proj.block_words(),
                    int.in_proj.blocks(),
                ),
                (
                    int.out_proj.words(),
                    int.out_proj.block_words(),
                    int.out_proj.blocks(),
                ),
            ],
            None => [
                (self.w.in_proj.clone(), self.cfg.hidden, self.cfg.in_rows()),
                (self.w.out_proj.clone(), self.out_cols(), self.cfg.hidden),
            ],
        }
    }
    pub fn state(&self) -> &Mamba2State {
        &self.state
    }
    /// Takes the share back to a state it had (rows of a pass of guesses that were not accepted).
    pub fn set_state(&mut self, state: Mamba2State) -> Result<()> {
        if state.ssm.len() != self.state.ssm.len() || state.conv.len() != self.state.conv.len() {
            return Err(EngineError::InvalidConfig("mamba state of another shape"));
        }
        self.state = state;
        Ok(())
    }
    pub fn reset(&mut self) {
        self.state.ssm.fill(0.);
        self.state.conv.fill(0.);
    }

    /// `rows` rows of the residual stream (`x`, `hidden` values each) through the share, one after the other; `out` (the same layout) receives the share's partial output. The projections' rows
    /// are split among `threads`. An error leaves the state as it was when the input is not finite or of the wrong shape; a non-finite value found later fails the step after the state moved
    /// (the caller restores a copy).
    pub fn step(&mut self, x: &[f32], rows: usize, threads: usize, out: &mut [f32]) -> Result<()> {
        self.step_inner(x, rows, threads, out, None)
    }

    /// `step` for a share that holds HALF of a norm group (two owners a group, ADR 0102): the share's gated norm is over its own values, and `rho[r]`, the scale of that norm for row `r` (`1 / sqrt(mean square + 1e-5)`),
    /// is returned with the output, so that the pair can put the group's norm right after the exchange of the layer's first butterfly step (`allreduce::butterfly_sum_wire_group_norm`). `rho` has `rows` values.
    pub fn step_scaled(
        &mut self,
        x: &[f32],
        rows: usize,
        threads: usize,
        out: &mut [f32],
        rho: &mut [f32],
    ) -> Result<()> {
        if rho.len() != rows {
            return Err(EngineError::InvalidConfig("one norm scale a row"));
        }
        self.step_inner(x, rows, threads, out, Some(rho))
    }

    fn step_inner(
        &mut self,
        x: &[f32],
        rows: usize,
        threads: usize,
        out: &mut [f32],
        mut rho: Option<&mut [f32]>,
    ) -> Result<()> {
        let cfg = self.cfg;
        let (hidden, inner, state, heads, hd, kernel) = (
            cfg.hidden,
            cfg.inner(),
            cfg.state,
            cfg.heads,
            cfg.head_dim,
            cfg.kernel,
        );
        let ch = cfg.conv_channels();
        let avx2 = has_avx2();
        if rows == 0 || x.len() != rows * hidden || out.len() != rows * hidden {
            return Err(EngineError::InvalidConfig(
                "mamba input or output has the wrong shape",
            ));
        }
        finite(x, "mamba input")?;
        let mut laps = Laps::start();
        self.recorded_rows = 0;
        self.logs.truncate(KEPT_ROWS);
        self.checkpoints.clear();
        let keep_states = self.record && rows > 1;
        let replay = keep_states && !self.copy_rollback;
        if replay {
            let before = self.base.get_or_insert_with(|| self.state.clone());
            before.copy_from(&self.state);
        }
        let mut xn = vec![0_f32; rows * hidden];
        for r in 0..rows {
            let row = &x[r * hidden..(r + 1) * hidden];
            let mean = row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
            let scale = 1. / (mean + 1e-5).sqrt();
            for j in 0..hidden {
                xn[r * hidden + j] = row[j] * scale * self.w.pre_norm[j];
            }
        }
        laps.lap(0);
        let proj = match &self.int {
            Some(int) => int.in_proj.project_pooled(
                IntKernel::best(),
                &Arc::new(
                    xn.chunks_exact(hidden)
                        .map(IntInput::of)
                        .collect::<Result<Vec<_>>>()?,
                ),
                threads,
            )?,
            None => project_pooled(&self.w.in_proj, hidden, cfg.in_rows(), &xn, rows, threads),
        };
        laps.lap(1);
        let mut yn = vec![0_f32; rows * inner];
        let mut xbc = vec![0_f32; ch];
        let mut y = vec![0_f32; inner];
        let mut gated = vec![0_f32; inner];
        for r in 0..rows {
            let p = &proj[r * cfg.in_rows()..(r + 1) * cfg.in_rows()];
            let (z, xbc_in, dt_in) = (&p[0..inner], &p[inner..inner + ch], &p[inner + ch..]);
            for c in 0..ch {
                let mut acc = self.w.conv_b[c];
                for k in 0..kernel - 1 {
                    acc += self.w.conv_w[c * kernel + k] * self.state.conv[k * ch + c];
                }
                acc += self.w.conv_w[c * kernel + kernel - 1] * xbc_in[c];
                xbc[c] = silu(acc);
            }
            for k in 0..kernel - 2 {
                for c in 0..ch {
                    self.state.conv[k * ch + c] = self.state.conv[(k + 1) * ch + c];
                }
            }
            self.state.conv[(kernel - 2) * ch..(kernel - 1) * ch].copy_from_slice(xbc_in);
            let (xs, bc) = xbc.split_at(inner);
            let (b, c) = bc.split_at(state);
            laps.lap(2);
            if replay {
                if self.logs.len() <= r {
                    self.logs.push(RowLog {
                        da: vec![0.; heads],
                        xv: vec![0.; inner],
                        b: vec![0.; state],
                        conv: vec![0.; (kernel - 1) * ch],
                    });
                }
                self.logs[r].b.copy_from_slice(b);
                self.logs[r].conv.copy_from_slice(&self.state.conv);
            }
            for h in 0..heads {
                let dt = softplus(dt_in[h] + self.w.dt_bias[h]);
                let da = (dt * -(self.w.a_log[h].exp())).exp();
                if replay {
                    self.logs[r].da[h] = da;
                }
                for q in 0..hd {
                    let s = &mut self.state.ssm[(h * hd + q) * state..(h * hd + q + 1) * state];
                    let xv = dt * xs[h * hd + q];
                    if replay {
                        self.logs[r].xv[h * hd + q] = xv;
                    }
                    let lanes = recurrence(s, b, c, da, xv, avx2);
                    y[h * hd + q] = sum8(&lanes) + self.w.d[h] * xs[h * hd + q];
                }
            }
            laps.lap(3);
            if keep_states {
                if self.copy_rollback {
                    self.checkpoints.push(self.state.clone());
                }
                self.recorded_rows = r + 1;
            }
            let mut mean = 0_f32;
            for j in 0..inner {
                gated[j] = y[j] * silu(z[j]);
                mean += gated[j] * gated[j];
            }
            let scale = 1. / (mean / inner as f32 + 1e-5).sqrt();
            if let Some(rho) = rho.as_deref_mut() {
                rho[r] = scale;
            }
            for j in 0..inner {
                yn[r * inner + j] = gated[j] * scale * self.w.norm[j];
            }
            laps.lap(4);
        }
        // the columns of the output projection this share holds: the owned heads' part of every row of `yn` (all of it when the share projects all its heads)
        let (own_first, own_cols) = self
            .own
            .map_or((0, inner), |(first, count)| (first * hd, count * hd));
        let owned: Vec<f32>;
        let yn_own: &[f32] = if own_cols == inner {
            &yn
        } else {
            owned = (0..rows)
                .flat_map(|r| {
                    yn[r * inner + own_first..r * inner + own_first + own_cols]
                        .iter()
                        .copied()
                })
                .collect();
            &owned
        };
        let result = match &self.int {
            Some(int) => int.out_proj.project_pooled(
                IntKernel::best(),
                &Arc::new(
                    yn_own
                        .chunks_exact(own_cols)
                        .map(IntInput::of)
                        .collect::<Result<Vec<_>>>()?,
                ),
                threads,
            )?,
            None => project_pooled(&self.w.out_proj, own_cols, hidden, yn_own, rows, threads),
        };
        finite(&result, "mamba output")?;
        out.copy_from_slice(&result);
        laps.lap(5);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The AVX2 recurrence of a head's row gives the bits of the plain loop (state and lane sums), for state widths of 8 to 256 and values of several magnitudes.
    #[test]
    fn the_avx2_recurrence_gives_the_bits_of_the_plain_loop() {
        if !has_avx2() {
            return;
        }
        for width in [8_usize, 16, 128, 256] {
            for seed in 0..20_u64 {
                let scale = [1e-3_f32, 1.0, 40.0][(seed % 3) as usize];
                let state: Vec<f32> = noise(width, seed).iter().map(|v| v * scale).collect();
                let (b, c) = (noise(width, seed + 100), noise(width, seed + 200));
                let (da, xv) = (
                    0.5 + 0.4 * noise(1, seed + 300)[0],
                    3.0 * noise(1, seed + 400)[0],
                );
                let (mut s1, mut s2) = (state.clone(), state);
                let l1 = recurrence_plain(&mut s1, &b, &c, da, xv);
                // SAFETY: AVX2 was checked above.
                let l2 = unsafe { recurrence_avx2(&mut s2, &b, &c, da, xv) };
                assert!(
                    l1.iter().zip(&l2).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "lane sums, width {width} seed {seed}"
                );
                assert!(
                    s1.iter().zip(&s2).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "state, width {width} seed {seed}"
                );
            }
        }
    }

    /// A pass of several rows that keeps its states and is taken back to its first `keep` rows leaves the share exactly as a pass of those `keep` rows would have, for every `keep`; a pass of one row has nothing to take back.
    #[test]
    fn a_pass_taken_back_to_its_first_rows_leaves_the_state_of_those_rows() {
        let cfg = Mamba2ShardConfig {
            hidden: 64,
            heads: 4,
            head_dim: 16,
            state: 16,
            kernel: 4,
        };
        let (h, inner, ch) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
        let w = |salt: u64| Mamba2ShardWeights {
            in_proj: noise(cfg.in_rows() * h, salt)
                .iter()
                .map(|v| ((v * 0.2).to_bits() >> 16) as u16)
                .collect::<Vec<u16>>()
                .into(),
            out_proj: noise(h * inner, salt + 1)
                .iter()
                .map(|v| ((v * 0.2).to_bits() >> 16) as u16)
                .collect::<Vec<u16>>()
                .into(),
            conv_w: noise(ch * cfg.kernel, salt + 2),
            conv_b: noise(ch, salt + 3),
            dt_bias: noise(cfg.heads, salt + 4),
            a_log: noise(cfg.heads, salt + 5).iter().map(|v| v + 1.).collect(),
            d: noise(cfg.heads, salt + 6),
            norm: noise(inner, salt + 7).iter().map(|v| v + 1.).collect(),
            pre_norm: noise(h, salt + 8).iter().map(|v| v + 1.).collect(),
        };
        let x = noise(6 * h, 99);
        for keep in 1..=6 {
            let mut recorded = Mamba2Shard::new(cfg, w(1)).unwrap();
            recorded.set_record(true);
            let mut out = vec![0_f32; 6 * h];
            recorded.step(&x, 6, 1, &mut out).unwrap();
            recorded.rollback(keep).unwrap();
            let mut plain = Mamba2Shard::new(cfg, w(1)).unwrap();
            let mut out_plain = vec![0_f32; keep * h];
            plain.step(&x[..keep * h], keep, 1, &mut out_plain).unwrap();
            assert_eq!(recorded.state(), plain.state(), "keep {keep}");
            // the next row from either gives the same bits
            let (mut a, mut b) = (vec![0_f32; h], vec![0_f32; h]);
            recorded.step(&x[..h], 1, 1, &mut a).unwrap();
            plain.step(&x[..h], 1, 1, &mut b).unwrap();
            assert!(
                a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "keep {keep}"
            );
        }
        let mut one = Mamba2Shard::new(cfg, w(1)).unwrap();
        one.set_record(true);
        let mut out = vec![0_f32; h];
        one.step(&x[..h], 1, 1, &mut out).unwrap();
        assert!(
            one.rollback(1).is_ok(),
            "a pass of one row has nothing to take back"
        );
        assert!(one.rollback(2).is_err());
    }

    /// Pass after pass on one share that keeps its rows (the buffers are reused), with the BF16 projections and with the integer ones: a pass is taken back to some of its rows, kept whole, or has more rows
    /// than the buffers kept between passes; after every pass the share equals one that was given only the rows that stayed, and the outputs of a recorded pass are those of an unrecorded one.
    #[test]
    fn rows_are_taken_back_across_passes_with_the_buffers_reused() {
        let cfg = Mamba2ShardConfig {
            hidden: 64,
            heads: 4,
            head_dim: 16,
            state: 16,
            kernel: 4,
        };
        let (h, inner, ch) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
        let w = |salt: u64| Mamba2ShardWeights {
            in_proj: noise(cfg.in_rows() * h, salt)
                .iter()
                .map(|v| ((v * 0.2).to_bits() >> 16) as u16)
                .collect::<Vec<u16>>()
                .into(),
            out_proj: noise(h * inner, salt + 1)
                .iter()
                .map(|v| ((v * 0.2).to_bits() >> 16) as u16)
                .collect::<Vec<u16>>()
                .into(),
            conv_w: noise(ch * cfg.kernel, salt + 2),
            conv_b: noise(ch, salt + 3),
            dt_bias: noise(cfg.heads, salt + 4),
            a_log: noise(cfg.heads, salt + 5).iter().map(|v| v + 1.).collect(),
            d: noise(cfg.heads, salt + 6),
            norm: noise(inner, salt + 7).iter().map(|v| v + 1.).collect(),
            pre_norm: noise(h, salt + 8).iter().map(|v| v + 1.).collect(),
        };
        for (integer, copy) in [(false, false), (true, false), (false, true), (true, true)] {
            let make = |record: bool| {
                let share = Mamba2Shard::new(cfg, w(3)).unwrap();
                let mut share = if integer {
                    share.with_int_projections_bits(6).unwrap()
                } else {
                    share
                };
                share.set_copy_rollback(copy && record);
                share.set_record(record);
                share
            };
            let (mut recorded, mut plain) = (make(true), make(false));
            // (rows of the pass, rows that stay): a few rows taken back, the whole pass kept, one row kept, a pass longer than the buffers kept between passes taken back to its 18th row and to its first
            for (pass, (rows, keep)) in [
                (5_usize, 2_usize),
                (4, 4),
                (3, 1),
                (20, 18),
                (6, 3),
                (20, 1),
                (2, 2),
                (7, 5),
            ]
            .into_iter()
            .enumerate()
            {
                let x = noise(rows * h, 500 + pass as u64);
                let (mut a, mut b) = (vec![0_f32; rows * h], vec![0_f32; rows * h]);
                recorded.step(&x, rows, 1, &mut a).unwrap();
                recorded.rollback(keep).unwrap();
                // the unrecorded share runs the whole pass first, only to give the outputs to compare; its state is then set to the one it would have after `keep` rows
                let mut shadow = make(false);
                shadow.set_state(plain.state().clone()).unwrap();
                shadow.step(&x, rows, 1, &mut b).unwrap();
                assert!(
                    a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                    "outputs, integer {integer} copy {copy} pass {pass}"
                );
                let mut kept = vec![0_f32; keep * h];
                plain.step(&x[..keep * h], keep, 1, &mut kept).unwrap();
                assert_eq!(
                    recorded.state(),
                    plain.state(),
                    "state, integer {integer} copy {copy} pass {pass} rows {rows} keep {keep}"
                );
            }
        }
    }

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }
    fn bf16s(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    }
    fn f64_of(w: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(w) << 16))
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
    fn config() -> Mamba2ShardConfig {
        Mamba2ShardConfig {
            hidden: 64,
            heads: 2,
            head_dim: 32,
            state: 16,
            kernel: 4,
        }
    }
    fn weights(cfg: Mamba2ShardConfig, seed: u64) -> Mamba2ShardWeights {
        let (h, i, c) = (cfg.hidden, cfg.inner(), cfg.conv_channels());
        let scaled = |n: usize, s: u64, k: f32, shift: f32| -> Vec<f32> {
            noise(n, seed + s).iter().map(|v| v * k + shift).collect()
        };
        Mamba2ShardWeights {
            in_proj: bf16s(&scaled(cfg.in_rows() * h, 1, 0.5, 0.)).into(),
            out_proj: bf16s(&scaled(h * i, 2, 0.5, 0.)).into(),
            conv_w: scaled(c * cfg.kernel, 3, 1., 0.2),
            conv_b: scaled(c, 4, 0.2, 0.),
            dt_bias: scaled(cfg.heads, 5, 0.5, 0.2),
            a_log: scaled(cfg.heads, 6, 1., 0.3),
            d: scaled(cfg.heads, 7, 0.5, 1.),
            norm: scaled(i, 8, 0.2, 1.),
            pre_norm: scaled(h, 9, 0.2, 1.),
        }
    }
    fn shard(seed: u64) -> Mamba2Shard {
        let cfg = config();
        Mamba2Shard::new(cfg, weights(cfg, seed)).unwrap()
    }

    /// The step in f64 straight from the formulas, one row after the other, with its own state.
    fn oracle(
        cfg: Mamba2ShardConfig,
        w: &Mamba2ShardWeights,
        rows: &[Vec<f32>],
        conv: &mut [Vec<f64>],
        ssm: &mut [f64],
    ) -> Vec<Vec<f64>> {
        let (hidden, inner, st, hd, kernel, ch) = (
            cfg.hidden,
            cfg.inner(),
            cfg.state,
            cfg.head_dim,
            cfg.kernel,
            cfg.conv_channels(),
        );
        let silu = |x: f64| x / (1. + (-x).exp());
        let mut outs = Vec::new();
        for x in rows {
            let mean = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / hidden as f64;
            let xn: Vec<f64> = (0..hidden)
                .map(|j| f64::from(x[j]) / (mean + 1e-5).sqrt() * f64::from(w.pre_norm[j]))
                .collect();
            let proj: Vec<f64> = (0..cfg.in_rows())
                .map(|j| {
                    (0..hidden)
                        .map(|h| f64_of(w.in_proj[j * hidden + h]) * xn[h])
                        .sum()
                })
                .collect();
            let (z, xbc_in, dt_in) = (
                &proj[0..inner],
                &proj[inner..inner + ch],
                &proj[inner + ch..],
            );
            let mut xbc = vec![0_f64; ch];
            for c in 0..ch {
                let mut acc = f64::from(w.conv_b[c]);
                for k in 0..kernel - 1 {
                    acc += f64::from(w.conv_w[c * kernel + k]) * conv[k][c];
                }
                acc += f64::from(w.conv_w[c * kernel + kernel - 1]) * xbc_in[c];
                xbc[c] = silu(acc);
            }
            conv.rotate_left(1);
            conv[kernel - 2] = xbc_in.to_vec();
            let mut y = vec![0_f64; inner];
            for h in 0..cfg.heads {
                let dt = (1. + (dt_in[h] + f64::from(w.dt_bias[h])).exp()).ln();
                let da = (dt * -f64::from(w.a_log[h]).exp()).exp();
                for q in 0..hd {
                    let mut read = 0.;
                    for n in 0..st {
                        let s = &mut ssm[(h * hd + q) * st + n];
                        *s = da * *s + dt * xbc[h * hd + q] * xbc[inner + n];
                        read += *s * xbc[inner + st + n];
                    }
                    y[h * hd + q] = read + f64::from(w.d[h]) * xbc[h * hd + q];
                }
            }
            let gated: Vec<f64> = (0..inner).map(|j| y[j] * silu(z[j])).collect();
            let m = gated.iter().map(|v| v * v).sum::<f64>() / inner as f64;
            let yn: Vec<f64> = (0..inner)
                .map(|j| gated[j] / (m + 1e-5).sqrt() * f64::from(w.norm[j]))
                .collect();
            outs.push(
                (0..hidden)
                    .map(|h| {
                        (0..inner)
                            .map(|j| f64_of(w.out_proj[h * inner + j]) * yn[j])
                            .sum()
                    })
                    .collect(),
            );
        }
        outs
    }

    #[test]
    fn the_share_computes_the_mamba2_recurrence() {
        let cfg = config();
        let w = weights(cfg, 3);
        let mut s = Mamba2Shard::new(cfg, weights(cfg, 3)).unwrap();
        let mut conv = vec![vec![0_f64; cfg.conv_channels()]; cfg.kernel - 1];
        let mut ssm = vec![0_f64; cfg.heads * cfg.head_dim * cfg.state];
        // two calls, so that the state is carried from one to the next
        for (call, count) in [3_usize, 2].into_iter().enumerate() {
            let rows: Vec<Vec<f32>> = (0..count)
                .map(|r| noise(cfg.hidden, 100 + (call * 10 + r) as u64))
                .collect();
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            let mut out = vec![0_f32; count * cfg.hidden];
            s.step(&flat, count, 1, &mut out).unwrap();
            let want = oracle(cfg, &w, &rows, &mut conv, &mut ssm);
            for r in 0..count {
                for h in 0..cfg.hidden {
                    let (g, e) = (f64::from(out[r * cfg.hidden + h]), want[r][h]);
                    assert!(
                        (g - e).abs() <= 2e-3 * (1. + e.abs()),
                        "call {call} row {r} output {h}: {g} against {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_rows_of_a_pass_give_the_bits_of_the_rows_one_at_a_time() {
        let cfg = config();
        let rows = 5;
        let x = noise(rows * cfg.hidden, 200);
        let mut together = shard(4);
        let mut all = vec![0_f32; rows * cfg.hidden];
        together.step(&x, rows, 1, &mut all).unwrap();
        let mut single = shard(4);
        for r in 0..rows {
            let mut one = vec![0_f32; cfg.hidden];
            single
                .step(&x[r * cfg.hidden..(r + 1) * cfg.hidden], 1, 1, &mut one)
                .unwrap();
            assert_eq!(
                bits(&one),
                bits(&all[r * cfg.hidden..(r + 1) * cfg.hidden]),
                "row {r}"
            );
        }
        assert_eq!(together.state(), single.state());
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads_or_the_instruction_set() {
        let cfg = config();
        let x = noise(4 * cfg.hidden, 300);
        let mut a = shard(5);
        let mut one = vec![0_f32; 4 * cfg.hidden];
        a.step(&x, 4, 1, &mut one).unwrap();
        for threads in [2, 3, 8] {
            let mut b = shard(5);
            let mut many = vec![0_f32; 4 * cfg.hidden];
            b.step(&x, 4, threads, &mut many).unwrap();
            assert_eq!(bits(&one), bits(&many), "{threads} threads");
            assert_eq!(a.state(), b.state());
        }
        crate::rowkernels::FORCE_PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut c = shard(5);
        let mut plain = vec![0_f32; 4 * cfg.hidden];
        let r = c.step(&x, 4, 1, &mut plain);
        crate::rowkernels::FORCE_PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        r.unwrap();
        assert_eq!(bits(&one), bits(&plain), "plain bodies");
    }

    /// A share with the integer projections (PERF-206) gives an output close to the BF16 share's, the same bits for any number of threads and on the plain instructions, rows of a pass as one at a time, and holds
    /// under a third of the bytes.
    #[test]
    fn the_integer_projections_approximate_the_share_and_are_the_same_for_any_threads() {
        let cfg = config();
        let x = noise(4 * cfg.hidden, 300);
        let mut exact = shard(5);
        let mut want = vec![0_f32; 4 * cfg.hidden];
        exact.step(&x, 4, 1, &mut want).unwrap();
        let mut a = shard(5).with_int_projections().unwrap();
        assert!(a.has_int_projections() && !exact.has_int_projections());
        assert!(a.weight_bytes() * 3 < exact.weight_bytes());
        // the prefetch's view is the integer matrices' bytes, not empty slices
        assert_eq!(
            a.weight_slices().iter().map(|s| s.len() * 2).sum::<usize>(),
            a.weight_bytes()
        );
        let mut one = vec![0_f32; 4 * cfg.hidden];
        a.step(&x, 4, 1, &mut one).unwrap();
        let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let worst = want
            .iter()
            .zip(&one)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            scale > 0. && worst < 0.5 * scale,
            "the integer projections moved the output by {worst} of {scale}"
        );
        for threads in [2, 3, 8] {
            let mut b = shard(5).with_int_projections().unwrap();
            let mut many = vec![0_f32; 4 * cfg.hidden];
            b.step(&x, 4, threads, &mut many).unwrap();
            assert_eq!(bits(&one), bits(&many), "{threads} threads");
            assert_eq!(a.state(), b.state());
        }
        crate::rowkernels::FORCE_PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut c = shard(5).with_int_projections().unwrap();
        let mut plain = vec![0_f32; 4 * cfg.hidden];
        let r = c.step(&x, 4, 1, &mut plain);
        crate::rowkernels::FORCE_PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        r.unwrap();
        assert_eq!(bits(&one), bits(&plain), "plain bodies");
        // the rows of a pass are the rows one at a time
        let mut d = shard(5).with_int_projections().unwrap();
        for r in 0..4 {
            let mut row = vec![0_f32; cfg.hidden];
            d.step(&x[r * cfg.hidden..(r + 1) * cfg.hidden], 1, 2, &mut row)
                .unwrap();
            assert_eq!(
                bits(&row),
                bits(&one[r * cfg.hidden..(r + 1) * cfg.hidden]),
                "row {r}"
            );
        }
        // the read-ahead sees the integer matrices, in blocks of 8 rows
        let [(_, cols, rows), (_, cols_out, rows_out)] = a.read_geometry();
        assert_eq!(rows, cfg.in_rows().div_ceil(8));
        assert_eq!(rows_out, cfg.hidden.div_ceil(8));
        assert!(cols > 0 && cols_out > 0);
    }

    /// Two owners of ONE group (the model's gated norm is over the whole group): each computes all the group's heads, so the norm is the group's, and projects only its own heads; the two outputs add up to the output of
    /// a share that holds the whole group. The recurrences of the owners are the whole share's, bit for bit, and the bits do not depend on the threads.
    #[test]
    fn two_owners_of_a_group_each_project_their_heads_and_add_up_to_the_whole_group() {
        let cfg = Mamba2ShardConfig {
            hidden: 64,
            heads: 4,
            head_dim: 32,
            state: 16,
            kernel: 4,
        };
        let build = |seed| Mamba2Shard::new(cfg, weights(cfg, seed)).unwrap();
        let x = noise(5 * cfg.hidden, 77);
        let mut whole = build(9);
        let mut want = vec![0_f32; 5 * cfg.hidden];
        whole.step(&x, 5, 1, &mut want).unwrap();
        for integer in [false, true] {
            let owner = |first| {
                let o = build(9).with_owned_heads(first, 2).unwrap();
                if integer {
                    o.with_int_projections_bits(6).unwrap()
                } else {
                    o
                }
            };
            let (mut a, mut b) = (owner(0), owner(2));
            let (mut pa, mut pb) = (vec![0_f32; 5 * cfg.hidden], vec![0_f32; 5 * cfg.hidden]);
            a.step(&x, 5, 1, &mut pa).unwrap();
            b.step(&x, 5, 3, &mut pb).unwrap();
            let sum: Vec<f32> = pa.iter().zip(&pb).map(|(p, q)| p + q).collect();
            let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
            let gap = want
                .iter()
                .zip(&sum)
                .fold(0_f32, |m, (w, g)| m.max((w - g).abs()));
            // BF16 weights: the two partial sums are added in another order than the whole share's one chain; the integer weights are an approximation of the BF16 ones
            let limit = if integer { 0.5 * scale } else { 1e-4 * scale };
            assert!(
                scale > 0. && gap <= limit,
                "integer {integer}: {gap} of {scale}"
            );
            // the two owners run the same recurrence (the whole share's, bit for bit, with BF16 weights; with the integer input projection it is an approximation of it, the same in both owners)
            assert_eq!(a.state(), b.state());
            if !integer {
                assert_eq!(a.state(), whole.state());
            }
            // the same bits at any number of threads
            let mut again = owner(0);
            let mut pa2 = vec![0_f32; 5 * cfg.hidden];
            again.step(&x, 5, 2, &mut pa2).unwrap();
            assert_eq!(bits(&pa), bits(&pa2), "integer {integer}");
            // a share that projects half its heads reads half of the output matrix
            assert!(a.weight_bytes() < whole.weight_bytes());
        }
        assert!(build(9).with_owned_heads(3, 2).is_err());
        assert!(build(9).with_owned_heads(0, 0).is_err());
        assert!(
            build(9)
                .with_owned_heads(0, 2)
                .unwrap()
                .with_owned_heads(0, 1)
                .is_err()
        );
    }

    /// A layer whose group of heads is split between two owners: each owner computes its half with the norm over its own values (`step_scaled`), and the butterfly puts the group's norm right after its first step
    /// (`butterfly_sum_wire_group_norm`): the sum over the ring is the sum of the whole groups' outputs, on every node with the same bits, on the FP16 wire too. The plain butterfly of the same halves is not.
    #[test]
    fn a_group_split_between_two_owners_gets_its_norm_right_after_the_first_exchange_step() {
        use crate::allreduce::{Exchange, Wire, butterfly_sum_wire, butterfly_sum_wire_group_norm};
        use std::sync::mpsc::{Receiver, Sender, channel};
        struct Links {
            to: Vec<Option<Sender<Vec<f32>>>>,
            from: Vec<Option<Receiver<Vec<f32>>>>,
        }
        impl Exchange for Links {
            fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
                self.to[partner]
                    .as_ref()
                    .unwrap()
                    .send(send.to_vec())
                    .unwrap();
                recv.copy_from_slice(&self.from[partner].as_ref().unwrap().recv().unwrap());
                Ok(())
            }
        }
        let mesh = |n: usize| -> Vec<Links> {
            let mut nodes: Vec<Links> = (0..n)
                .map(|_| Links {
                    to: (0..n).map(|_| None).collect(),
                    from: (0..n).map(|_| None).collect(),
                })
                .collect();
            for a in 0..n {
                for b in 0..n {
                    if a != b {
                        let (tx, rx) = channel();
                        nodes[a].to[b] = Some(tx);
                        nodes[b].from[a] = Some(rx);
                    }
                }
            }
            nodes
        };
        let group_cfg = Mamba2ShardConfig {
            hidden: 64,
            heads: 4,
            head_dim: 32,
            state: 16,
            kernel: 4,
        };
        let (rows, hidden) = (3_usize, 64_usize);
        let x = noise(rows * hidden, 31);
        for nodes in [2_usize, 4, 8] {
            let mut want = vec![0_f32; rows * hidden];
            let mut halves = Vec::new();
            for g in 0..nodes / 2 {
                let w = weights(group_cfg, 10 + g as u64);
                for half in 0..2 {
                    let (cfg, wh) = w.heads(group_cfg, half * 2, 2).unwrap();
                    let mut share = Mamba2Shard::new(cfg, wh).unwrap();
                    let (mut v, mut rho) = (vec![0_f32; rows * hidden], vec![0_f32; rows]);
                    share.step_scaled(&x, rows, 1, &mut v, &mut rho).unwrap();
                    halves.push((v, rho));
                }
                let mut whole = Mamba2Shard::new(group_cfg, w).unwrap();
                let mut out = vec![0_f32; rows * hidden];
                whole.step(&x, rows, 1, &mut out).unwrap();
                want.iter_mut().zip(&out).for_each(|(a, b)| *a += b);
            }
            let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
            let gap = |got: &[f32]| {
                want.iter()
                    .zip(got)
                    .fold(0_f32, |m, (a, b)| m.max((a - b).abs()))
            };
            for wire in [Wire::F32, Wire::F16] {
                let run = |grouped: bool| -> Vec<Vec<f32>> {
                    let handles: Vec<_> = mesh(nodes)
                        .into_iter()
                        .zip(halves.iter().cloned())
                        .enumerate()
                        .map(|(me, (mut link, (mut v, rho)))| {
                            std::thread::spawn(move || {
                                if grouped {
                                    butterfly_sum_wire_group_norm(
                                        me, nodes, &mut v, &rho, &mut link, wire,
                                    )
                                    .unwrap();
                                } else {
                                    butterfly_sum_wire(me, nodes, &mut v, &mut link, wire).unwrap();
                                }
                                v
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                };
                let (right, plain) = (run(true), run(false));
                assert!(
                    right.iter().all(|o| bits(o) == bits(&right[0])),
                    "{nodes} nodes, {wire:?}: the nodes keep different bits"
                );
                let limit = if wire == Wire::F32 { 1e-4 } else { 1e-2 } * scale;
                let (on, off) = (gap(&right[0]), gap(&plain[0]));
                assert!(on <= limit, "{nodes} nodes, {wire:?}: {on} of {scale}");
                assert!(
                    off > 20. * on,
                    "{nodes} nodes, {wire:?}: the halves normed alone are off by {off}, the group norm by {on}"
                );
            }
        }
    }

    /// The Mamba-2 projections with more bits (PERF-206: the 4-bit ones fail the quality rule on code): the output gets closer to the BF16 share's at 5 and 7 bits, the same bits for any number of threads, a half of the
    /// BF16 bytes at most.
    #[test]
    fn the_integer_projections_at_more_bits_are_closer_and_the_same_for_any_threads() {
        let cfg = config();
        let x = noise(4 * cfg.hidden, 300);
        let mut exact = shard(5);
        let mut want = vec![0_f32; 4 * cfg.hidden];
        exact.step(&x, 4, 1, &mut want).unwrap();
        let mut last = f64::MAX;
        for width in [4_u8, 5, 7] {
            let mut a = shard(5).with_int_projections_bits(width).unwrap();
            assert!(
                a.weight_bytes() * 2 <= exact.weight_bytes() + 4096,
                "{width} bits"
            );
            let mut one = vec![0_f32; 4 * cfg.hidden];
            a.step(&x, 4, 1, &mut one).unwrap();
            let err: f64 = want
                .iter()
                .zip(&one)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            assert!(err < last, "{width} bits: {err} against {last}");
            last = err;
            let mut b = shard(5).with_int_projections_bits(width).unwrap();
            let mut many = vec![0_f32; 4 * cfg.hidden];
            b.step(&x, 4, 3, &mut many).unwrap();
            assert_eq!(bits(&one), bits(&many), "{width} bits, 3 threads");
        }
        assert!(shard(5).with_int_projections_bits(3).is_err());
    }

    #[test]
    fn a_state_can_be_taken_back_and_a_bad_shape_is_refused() {
        let cfg = config();
        let mut s = shard(6);
        let x = noise(3 * cfg.hidden, 400);
        let mut out = vec![0_f32; cfg.hidden];
        s.step(&x[..cfg.hidden], 1, 1, &mut out).unwrap();
        let saved = s.state().clone();
        assert_eq!(
            saved.bytes(),
            (cfg.heads * cfg.head_dim * cfg.state + (cfg.kernel - 1) * cfg.conv_channels()) * 4
        );
        let mut first = vec![0_f32; 2 * cfg.hidden];
        s.step(&x[cfg.hidden..], 2, 1, &mut first).unwrap();
        s.set_state(saved).unwrap();
        let mut again = vec![0_f32; 2 * cfg.hidden];
        s.step(&x[cfg.hidden..], 2, 1, &mut again).unwrap();
        assert_eq!(
            bits(&first),
            bits(&again),
            "the same rows from the same state"
        );
        assert!(s.step(&x[..cfg.hidden - 1], 1, 1, &mut out).is_err());
        let mut bad = x[..cfg.hidden].to_vec();
        bad[2] = f32::INFINITY;
        assert!(s.step(&bad, 1, 1, &mut out).is_err());
        assert!(
            Mamba2Shard::new(Mamba2ShardConfig { hidden: 60, ..cfg }, weights(cfg, 1)).is_err()
        );
        let mut w = weights(cfg, 1);
        w.norm.pop();
        assert!(Mamba2Shard::new(cfg, w).is_err());
    }
}
