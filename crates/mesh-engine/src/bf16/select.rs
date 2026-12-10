//! Laboratory selection of the neurons of an expert (ADR 0081, second part), off by default.
//!
//! A copy of the gate and up matrices at a few bits a weight (groups of 32 weights with one 16-bit scale, uniform levels read back at the
//! middle of each level, codes packed several to a 16-bit lane so that a vector of them is read as 16-bit words without unpacking) is
//! used only to rank the neurons of an expert for the input at hand. The neurons that rank highest are then
//! computed from the original BF16 weights, as in the dense expert, and the down projection reads only their columns, from a copy of the
//! matrix stored neuron by neuron. The result is an approximation: it is not bit-identical to the dense expert unless every neuron is
//! kept, and it applies to one token at a time (several tokens at once run the dense path).
//!
//! The work of one call is four phases, each cut into chunks that any thread may claim: the scores of the neurons from the copy, the
//! exact gate and up rows of the neurons kept, the down projection of blocks of the neurons kept (each block read row after row, into
//! a buffer of its own) and the sum of those buffers over ranges of output tiles. The caller and the parked helpers of
//! the engine all run the same loop over the chunks, so the result does not depend on how many of them take part or in what order, and a
//! helper that arrives late, or never, only means the caller does more of the chunks itself.
use super::split12::{Split12, TILE};
use super::{
    Bf16GatedExpert, Bf16Kernel, Bf16Tensor, MAX_THREADS, ResidentLayout, Task, Weights, dot_row,
    helper, resident_layout, widen,
};
use crate::{EngineError, Result, finite};
use std::{
    cell::Cell,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

/// Weights that share one scale.
const GROUP: usize = 32;
/// Most groups in a row the kernels take (a row of 16,384 weights).
const MAX_GROUPS: usize = 512;
/// Neurons scored per chunk.
const SCORE_CHUNK: usize = 64;
/// Neurons kept whose exact gate and up rows are computed per chunk.
const ROW_CHUNK: usize = 16;
/// Neurons kept per block of the down projection: a block is read row after row (3 KB a row), the way memory serves best, and
/// summed into a buffer of its own; the buffers are added in block order, so the result does not depend on who ran a block.
const DOWN_BLOCK: usize = 64;
/// Tiles of 32 output values per chunk of the sum of the block buffers.
const TILE_CHUNK: usize = 16;

/// Bits a weight of the copy and the share of the neurons that are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Setting {
    bits: u8,
    keep_percent: u8,
}
impl Setting {
    /// `bits` from 2 to 4, `keep_percent` from 10 to 100.
    pub fn new(bits: u8, keep_percent: u8) -> Result<Self> {
        if !(2..=4).contains(&bits) {
            return Err(EngineError::InvalidConfig(
                "the bits of the neuron selection copy are 2 to 4",
            ));
        }
        if !(10..=100).contains(&keep_percent) {
            return Err(EngineError::InvalidConfig(
                "the share of neurons kept is 10 to 100 percent",
            ));
        }
        Ok(Self { bits, keep_percent })
    }
    pub fn bits(self) -> u8 {
        self.bits
    }
    pub fn keep_percent(self) -> u8 {
        self.keep_percent
    }
    /// Neurons kept out of `hidden`.
    fn kept(self, hidden: usize) -> usize {
        (hidden * usize::from(self.keep_percent) + 50)
            .div_euclid(100)
            .clamp(1, hidden)
    }
}

/// 0 = off, otherwise `bits << 8 | keep_percent`.
static PROCESS: AtomicU16 = AtomicU16::new(0);
thread_local! {
    /// A setting for the calling thread only, which wins over the process's (tests and tools use it so as not to disturb other threads).
    static LOCAL: Cell<Option<Option<Setting>>> = const { Cell::new(None) };
}
static EXPERTS: AtomicUsize = AtomicUsize::new(0);
static EXTRA_BYTES: AtomicUsize = AtomicUsize::new(0);

fn encode(setting: Option<Setting>) -> u16 {
    setting.map_or(0, |s| u16::from(s.bits) << 8 | u16::from(s.keep_percent))
}
fn decode(code: u16) -> Option<Setting> {
    (code != 0).then_some(Setting {
        bits: (code >> 8) as u8,
        keep_percent: code as u8,
    })
}
/// Sets the selection of every expert built from now on in this process; `None` leaves them dense. Experts already built keep what
/// they were built with.
pub fn set(setting: Option<Setting>) {
    PROCESS.store(encode(setting), Ordering::Relaxed);
}
/// Like `set`, for the experts built by the calling thread only (and over the process's setting); `clear_for_this_thread` ends it.
pub fn set_for_this_thread(setting: Option<Setting>) {
    LOCAL.with(|l| l.set(Some(setting)));
}
pub fn clear_for_this_thread() {
    LOCAL.with(|l| l.set(None));
}
/// The setting experts built now by the calling thread get.
pub fn current() -> Option<Setting> {
    LOCAL
        .with(Cell::get)
        .unwrap_or_else(|| decode(PROCESS.load(Ordering::Relaxed)))
}
static PROFILING: AtomicBool = AtomicBool::new(false);
static PHASE_NANOS: [AtomicU64; PHASES.len()] = [const { AtomicU64::new(0) }; PHASES.len()];
static PHASE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Where the time of a call goes, as the calling thread sees it: building the work and waking the helpers, the scores from the copy,
/// the choice of the neurons, their exact gate and up rows, the down projection.
pub const PHASES: [&str; 6] = ["setup", "scores", "choose", "rows", "down", "sum"];
/// Starts or stops timing the phases of every call of the process (a few clock reads a call).
pub fn set_profiling(on: bool) {
    PROFILING.store(on, Ordering::Relaxed);
}
/// The calls timed and, for each of `PHASES`, the nanoseconds the calling threads spent in it.
pub fn profile() -> (u64, [u64; PHASES.len()]) {
    (
        PHASE_CALLS.load(Ordering::Relaxed),
        std::array::from_fn(|i| PHASE_NANOS[i].load(Ordering::Relaxed)),
    )
}
/// Experts built with a selection so far in this process, and the bytes their copies and neuron-major down matrices add.
pub fn counts() -> (usize, usize) {
    (
        EXPERTS.load(Ordering::Relaxed),
        EXTRA_BYTES.load(Ordering::Relaxed),
    )
}

/// How the scale of a group of 32 weights and its codes are fitted to the weights (ADR 0097, third test). Both give the same layout, the same
/// bytes and the same kernel; only the numbers stored differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowBitFit {
    /// The plain quantizer: the largest magnitude of the group splits `[-m, m]` into `2^bits` levels.
    Largest,
    /// The scale that minimizes the squared error of the group (a few rounds of: nearest level for the scale, then the least-squares scale
    /// for the levels, from three starting scales, the best kept), so a large weight may fall outside the top level.
    Squares,
}

/// The bits a weight of the gate and up matrices and of the down matrix (2 to 5), and the fit, of a low-bit expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowBitSetting {
    pub gate_up: u8,
    pub down: u8,
    pub fit: LowBitFit,
}
impl LowBitSetting {
    /// The plain quantizer at `bits` for all three matrices.
    pub fn plain(bits: u8) -> Self {
        Self {
            gate_up: bits,
            down: bits,
            fit: LowBitFit::Largest,
        }
    }
    /// `<bits>`, `<gate_up>/<down>` and either followed by `:sq` for the squared-error fit; the bits are 2 to 5. `text()` gives it back.
    pub fn parse(text: &str) -> Result<Self> {
        const BAD: EngineError = EngineError::InvalidConfig(
            "a low-bit setting is <bits>, <gate/up>/<down> and either with :sq, the bits 2 to 5",
        );
        let (bits, fit) = match text.split_once(':') {
            Some((bits, "sq")) => (bits, LowBitFit::Squares),
            Some(_) => return Err(BAD),
            None => (text, LowBitFit::Largest),
        };
        let one = |t: &str| match t {
            "2" | "3" | "4" | "5" => Ok(t.as_bytes()[0] - b'0'),
            _ => Err(BAD),
        };
        let (gate_up, down) = match bits.split_once('/') {
            Some((a, b)) => (one(a)?, one(b)?),
            None => (one(bits)?, one(bits)?),
        };
        Ok(Self { gate_up, down, fit })
    }
    /// The shortest text `parse` reads back to this setting.
    pub fn text(self) -> String {
        let bits = if self.gate_up == self.down {
            self.gate_up.to_string()
        } else {
            format!("{}/{}", self.gate_up, self.down)
        };
        match self.fit {
            LowBitFit::Largest => bits,
            LowBitFit::Squares => bits + ":sq",
        }
    }
    fn valid(self) -> bool {
        (2..=5).contains(&self.gate_up) && (2..=5).contains(&self.down)
    }
    /// 0 = off, otherwise `fit << 16 | down << 8 | gate_up`.
    fn encode(setting: Option<Self>) -> u32 {
        setting.map_or(0, |s| {
            u32::from(s.fit == LowBitFit::Squares) << 16
                | u32::from(s.down) << 8
                | u32::from(s.gate_up)
        })
    }
    fn decode(code: u32) -> Option<Self> {
        (code != 0).then_some(Self {
            gate_up: code as u8,
            down: (code >> 8) as u8,
            fit: if code >> 16 == 0 {
                LowBitFit::Largest
            } else {
                LowBitFit::Squares
            },
        })
    }
}

/// 0 = off, otherwise the setting at which every expert built is computed whole from a copy (ADR 0097, second and third tests).
static LOWBIT: AtomicU32 = AtomicU32::new(0);
thread_local! {
    /// Like `LOCAL`, for the low-bit experts.
    static LOWBIT_LOCAL: Cell<Option<Option<LowBitSetting>>> = const { Cell::new(None) };
}
static LOWBIT_EXPERTS: AtomicUsize = AtomicUsize::new(0);
static LOWBIT_BYTES: AtomicUsize = AtomicUsize::new(0);
static LOWBIT_CALLS: AtomicU64 = AtomicU64::new(0);
/// Sets the bits a weight (2 to 4) at which every expert built from now on in this process is computed whole from a copy of its three
/// matrices, by the plain quantizer; `None` leaves them BF16. An approximation (ADR 0097); experts already built keep what they were built with.
pub fn set_lowbit(bits: Option<u8>) {
    set_lowbit_setting(bits.map(LowBitSetting::plain));
}
/// Like `set_lowbit`, with the bits of the down matrix and the fit as well.
pub fn set_lowbit_setting(setting: Option<LowBitSetting>) {
    LOWBIT.store(LowBitSetting::encode(setting), Ordering::Relaxed);
}
/// Like `set_lowbit`, for the experts built by the calling thread only (tests and tools use it so as not to disturb other threads).
pub fn set_lowbit_for_this_thread(bits: Option<u8>) {
    set_lowbit_setting_for_this_thread(bits.map(LowBitSetting::plain));
}
pub fn set_lowbit_setting_for_this_thread(setting: Option<LowBitSetting>) {
    LOWBIT_LOCAL.with(|l| l.set(Some(setting)));
}
pub fn clear_lowbit_for_this_thread() {
    LOWBIT_LOCAL.with(|l| l.set(None));
}
/// The setting experts built now by the calling thread get, if any.
pub fn lowbit_setting() -> Option<LowBitSetting> {
    LOWBIT_LOCAL
        .with(Cell::get)
        .unwrap_or_else(|| LowBitSetting::decode(LOWBIT.load(Ordering::Relaxed)))
}
/// The bits a weight of the gate and up matrices experts built now by the calling thread get, if any.
pub fn lowbit() -> Option<u8> {
    lowbit_setting().map(|s| s.gate_up)
}
static LOWBIT_ONLY: AtomicBool = AtomicBool::new(true);
thread_local! {
    /// Like `LOWBIT_LOCAL`, for the copy as the only form.
    static LOWBIT_ONLY_LOCAL: Cell<Option<bool>> = const { Cell::new(None) };
}
/// Whether the low-bit copy is the only form of every expert built from now on in this process (ADR 0097, eighth test, PERF-147): once the copy is
/// built the BF16 weights are dropped, the expert keeps their shapes, and the bytes it occupies are those of the copy (0.46 of the exact owner's memory,
/// the same bits and speed). On by default; `false` keeps the BF16 weights next to the copy, for comparisons. Only has an effect together with a low-bit
/// setting; experts already built keep what they were built with.
pub fn set_lowbit_only(on: bool) {
    LOWBIT_ONLY.store(on, Ordering::Relaxed);
}
/// Like `set_lowbit_only`, for the experts built by the calling thread only (tests and tools).
pub fn set_lowbit_only_for_this_thread(on: bool) {
    LOWBIT_ONLY_LOCAL.with(|l| l.set(Some(on)));
}
pub fn clear_lowbit_only_for_this_thread() {
    LOWBIT_ONLY_LOCAL.with(|l| l.set(None));
}
/// Whether experts built now by the calling thread keep only their low-bit copy.
pub fn lowbit_only() -> bool {
    LOWBIT_ONLY_LOCAL
        .with(Cell::get)
        .unwrap_or_else(|| LOWBIT_ONLY.load(Ordering::Relaxed))
}
/// Experts built as low-bit so far in this process, the bytes of their copies, and the calls made to them.
pub fn lowbit_counts() -> (usize, usize, u64) {
    (
        LOWBIT_EXPERTS.load(Ordering::Relaxed),
        LOWBIT_BYTES.load(Ordering::Relaxed),
        LOWBIT_CALLS.load(Ordering::Relaxed),
    )
}

fn bf16_round(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Groups whose codes share one pair of 256-bit vectors: a 16-bit lane holds `16 / bits` codes, one per group, of the same position.
const fn per_lane(bits: u8) -> usize {
    16 / bits as usize
}
/// Sets of groups of a row and the groups its scales and offsets are padded to (a multiple of 8, for whole vectors).
fn geometry(cols: usize, bits: u8) -> (usize, usize) {
    let sets = (cols / GROUP).div_ceil(per_lane(bits));
    (sets, (sets * per_lane(bits)).next_multiple_of(8))
}

/// One matrix of a low-bit expert as a file keeps it, borrowed (`LowBitExpert::to_parts`): the bits a weight, the shape, the codes and the scales.
pub struct LowBitPart<'a> {
    pub bits: u8,
    pub rows: usize,
    pub cols: usize,
    pub codes: &'a [u16],
    pub scales: &'a [u16],
}
/// The same, owned (`LowBitExpert::from_parts`).
pub struct LowBitPartOwned {
    pub bits: u8,
    pub rows: usize,
    pub cols: usize,
    pub codes: Vec<u16>,
    pub scales: Vec<u16>,
}
/// One matrix at `bits` bits a weight. A set of `16 / bits` groups is 64 bytes, two vectors of 16 lanes: lane `j` of the first holds,
/// in field `k` (bits `bits * k` upward), the code of weight `j` of group `k` of the set, and lane `j` of the second the code of
/// weight `16 + j`. A set of three-bit codes holds five groups, so a row of 64 groups takes 13 sets, the last with one empty group.
struct LowBit {
    bits: u8,
    rows: usize,
    cols: usize,
    sets: usize,
    /// Scales per row, padded.
    stride: usize,
    codes: Vec<u16>,
    scales: Vec<u16>,
}
impl LowBit {
    fn eligible(cols: usize) -> bool {
        cols.is_multiple_of(GROUP) && cols / GROUP <= MAX_GROUPS
    }
    /// The copy of the `rows x cols` words: per group of 32, the largest magnitude `m` splits `[-m, m]` into `2^bits` levels, a
    /// weight takes the level it falls in and is read back at the middle of it.
    fn from_words(rows: usize, cols: usize, bits: u8, words: &[u16]) -> Self {
        Self::from_words_fit(rows, cols, bits, LowBitFit::Largest, words)
    }
    /// The same with the fit of the scales chosen. Every row is fitted on its own, so the rows are cut over a few threads and the copy is the same
    /// whatever their number.
    fn from_words_fit(rows: usize, cols: usize, bits: u8, fit: LowBitFit, words: &[u16]) -> Self {
        let (sets, stride) = geometry(cols, bits);
        let mut copy = Self {
            bits,
            rows,
            cols,
            sets,
            stride,
            codes: vec![0; rows * sets * 32],
            scales: vec![0; rows * stride],
        };
        let threads = if rows * cols < 1 << 20 {
            1
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        };
        let per = rows.div_ceil(threads).max(1);
        let work = |first: usize, codes: &mut [u16], scales: &mut [u16]| {
            for (r, (codes, scales)) in codes
                .chunks_mut(sets * 32)
                .zip(scales.chunks_mut(stride))
                .enumerate()
            {
                let n = first + r;
                fit_row(
                    &words[n * cols..(n + 1) * cols],
                    bits,
                    fit,
                    sets,
                    codes,
                    scales,
                );
            }
        };
        std::thread::scope(|scope| {
            for (t, (codes, scales)) in copy
                .codes
                .chunks_mut(per * sets * 32)
                .zip(copy.scales.chunks_mut(per * stride))
                .enumerate()
            {
                let work = &work;
                scope.spawn(move || work(t * per, codes, scales));
            }
        });
        copy
    }
    /// The 16-bit word that holds weight `i` of group `g` of row `n`.
    fn word(&self, n: usize, g: usize, i: usize) -> usize {
        ((n * self.sets + g / per_lane(self.bits)) * 2 + i / 16) * 16 + i % 16
    }
    fn bytes(&self) -> usize {
        2 * (self.codes.len() + self.scales.len())
    }
    fn scale(&self, n: usize, g: usize) -> f32 {
        f32::from_bits(u32::from(self.scales[n * self.stride + g]) << 16)
    }
    /// The code of weight `col` of row `n`.
    fn code(&self, n: usize, col: usize) -> u8 {
        let (g, i) = (col / GROUP, col % GROUP);
        let shift = usize::from(self.bits) * (g % per_lane(self.bits));
        ((self.codes[self.word(n, g, i)] >> shift) & ((1 << self.bits) - 1)) as u8
    }
    /// The weight the copy stands for.
    fn weight(&self, n: usize, col: usize) -> f32 {
        let levels = (1u32 << self.bits) as f32;
        self.scale(n, col / GROUP) * (2. * f32::from(self.code(n, col)) + 1. - levels)
    }
}

/// The codes and scales of one row of `words`, into the row's slices of a copy (`sets * 32` code words and `stride` scales, zeros to start with).
fn fit_row(
    words: &[u16],
    bits: u8,
    fit: LowBitFit,
    sets: usize,
    codes: &mut [u16],
    scales: &mut [u16],
) {
    let per = per_lane(bits);
    debug_assert_eq!(codes.len(), sets * 32);
    let levels = (1usize << bits) as f32;
    for (g, group) in words.as_chunks::<GROUP>().0.iter().enumerate() {
        let max = group.iter().fold(0f32, |m, &w| m.max(widen(w).abs()));
        if max == 0. {
            continue;
        }
        let mut level = [0u8; GROUP];
        match fit {
            LowBitFit::Largest => {
                scales[g] = bf16_round(max / levels);
                let step = 2. * max / levels;
                for (l, &word) in level.iter_mut().zip(group) {
                    *l = ((widen(word) + max) / step).floor().clamp(0., levels - 1.) as u8;
                }
            }
            LowBitFit::Squares => {
                let w: [f32; GROUP] = std::array::from_fn(|i| widen(group[i]));
                let (scale, fitted) = fit_squares(&w, max, levels);
                scales[g] = scale;
                level = fitted;
            }
        }
        for (i, &l) in level.iter().enumerate() {
            codes[((g / per) * 2 + i / 16) * 16 + i % 16] |=
                u16::from(l) << (usize::from(bits) * (g % per));
        }
    }
}

/// The levels of the odd integers `-(L-1)..=L-1` nearest to `w / scale`, as codes `0..L`, and their squared error with the stored (16-bit) scale.
fn nearest_levels(w: &[f32; GROUP], scale: f32, levels: f32) -> ([u8; GROUP], f32) {
    let (inverse, top) = (1. / scale, levels - 1.);
    let mut out = [0u8; GROUP];
    let mut error = 0f32;
    for (l, &x) in out.iter_mut().zip(w) {
        let odd = (2. * (x * inverse * 0.5).floor() + 1.).clamp(-top, top);
        *l = ((odd + top) * 0.5) as u8;
        error += (x - scale * odd) * (x - scale * odd);
    }
    (out, error)
}

/// The scale (16 bits) and codes of a group whose weights are read back as `scale * (2 * code + 1 - L)` that come closest in squared error:
/// from the scale of the plain quantizer and from 0.75 and 0.55 times it, three rounds of the nearest levels for the scale and the
/// least-squares scale for the levels, and the best of those and of the plain scale itself.
fn fit_squares(w: &[f32; GROUP], max: f32, levels: f32) -> (u16, [u8; GROUP]) {
    let top = levels - 1.;
    let plain = bf16_round(max / levels);
    let (mut best_levels, mut best_error) = nearest_levels(w, widen(plain), levels);
    let mut best = plain;
    for start in [1., 0.75, 0.55] {
        let mut scale = max / levels * start;
        for _ in 0..3 {
            let inverse = 1. / scale;
            let (mut along, mut square) = (0f32, 0f32);
            for &x in w {
                let odd = (2. * (x * inverse * 0.5).floor() + 1.).clamp(-top, top);
                along += x * odd;
                square += odd * odd;
            }
            if square == 0. || along <= 0. {
                break;
            }
            scale = along / square;
        }
        let stored = bf16_round(scale);
        let value = widen(stored);
        if !(value > 0. && value.is_finite()) {
            continue;
        }
        let (candidate, error) = nearest_levels(w, value, levels);
        if error < best_error {
            (best, best_levels, best_error) = (stored, candidate, error);
        }
    }
    (best, best_levels)
}

/// An input at 16 bits, for the product with the codes in integers: `x = scale * q`, and for each group the offset that turns the codes
/// `0..levels` into the odd levels `2c + 1 - levels`, `(1 - levels) * sum(q)`. Both are padded with zeros to the geometry of the copy.
struct Quantized {
    q: Vec<i16>,
    offsets: Vec<f32>,
    scale: f32,
}
impl Quantized {
    fn of(x: &[f32], bits: u8) -> Self {
        let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if max > 0. { max / 32767. } else { 1. };
        let inverse = 1. / scale;
        let (_, stride) = geometry(x.len(), bits);
        let mut q: Vec<i16> = x
            .iter()
            .map(|v| (v * inverse).round().clamp(-32767., 32767.) as i16)
            .collect();
        q.resize(stride * GROUP, 0);
        let levels = 1i32 << bits;
        let mut offsets: Vec<f32> = q
            .as_chunks::<GROUP>()
            .0
            .iter()
            .map(|g| ((1 - levels) * g.iter().map(|&v| i32::from(v)).sum::<i32>()) as f32)
            .collect();
        offsets.resize(stride, 0.);
        Self { q, offsets, scale }
    }
}

/// Rows `rows` of the copy times the input, one value per row, from the codes and scales as they are stored.
fn dot_rows_reference(copy: &LowBit, rows: Range<usize>, x: &Quantized, out: &mut [f32]) {
    let groups = copy.cols / GROUP;
    for (slot, n) in out.iter_mut().zip(rows) {
        let mut total = 0f64;
        for g in 0..groups {
            let mut p = 0i64;
            for i in 0..GROUP {
                p += i64::from(copy.code(n, g * GROUP + i)) * i64::from(x.q[g * GROUP + i]);
            }
            let s = f64::from(copy.scale(n, g));
            total += s * (2 * p) as f64 + s * f64::from(x.offsets[g]);
        }
        *slot = (total * f64::from(x.scale)) as f32;
    }
}

fn dot_rows(copy: &LowBit, rows: Range<usize>, x: &Quantized, simd: bool, out: &mut [f32]) {
    dot_rows_with(LowBitKernel::OneRow, copy, rows, x, simd, out);
}

/// The integer kernel of a low-bit expert (ADR 0097). All of them give the same bits for the same copy and input: the products and sums of
/// the codes are integers, and the floating-point sums run in the same order; they differ in how many instructions and how much latency a
/// group of 32 weights takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowBitKernel {
    /// One row at a time, one chain of fused multiply-adds (the kernel of PERF-140 to PERF-142).
    OneRow,
    /// Two rows at a time: two independent chains, and the input loaded once for both.
    Rows2,
    /// Two rows at a time, the two multiply-adds of a group fused in one VNNI instruction (AVX-VNNI, or AVX-512 VNNI on 256-bit vectors).
    Vnni2,
    /// Two rows at a time, a group of 32 weights in one 512-bit vector (AVX-512 BW).
    Avx512,
}
impl LowBitKernel {
    pub const ALL: [Self; 4] = [Self::OneRow, Self::Rows2, Self::Vnni2, Self::Avx512];
    /// Whether this CPU can run the kernel.
    pub fn available(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let base = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            base && match self {
                Self::OneRow | Self::Rows2 => true,
                Self::Vnni2 => x86::vnni_mode().is_some(),
                Self::Avx512 => {
                    std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::OneRow => "one-row",
            Self::Rows2 => "rows2",
            Self::Vnni2 => "vnni2",
            Self::Avx512 => "avx512",
        }
    }
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == text)
    }
    fn code(self) -> u8 {
        self as u8
    }
    fn from_code(code: u8) -> Self {
        Self::ALL[usize::from(code).min(Self::ALL.len() - 1)]
    }
}

/// How a low-bit expert is run: the kernel, and whether the helper threads are woken once for the two phases (gate and up, then down) or
/// once for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowBitPlan {
    pub kernel: LowBitKernel,
    pub one_wake: bool,
    /// With one wake: the threads that wait for another give their core up after a short spin (`WAIT_SPINS`) instead of spinning until it comes.
    pub yielding: bool,
}
impl LowBitPlan {
    /// The default: one row at a time and the helpers woken for each phase. PERF-144 made `rows2+1wake` the default from a bench of one expert; PERF-145, on the ring of sixteen,
    /// found it 5% slower than this for one user and 45% to 50% slower for two to eight users (the helpers that wait for the second phase compete for the cores).
    pub const DEFAULT: Self = Self {
        kernel: LowBitKernel::OneRow,
        one_wake: false,
        yielding: false,
    };
    /// What every expert did until PERF-142.
    pub const FIRST: Self = Self {
        kernel: LowBitKernel::OneRow,
        one_wake: false,
        yielding: false,
    };
    /// `<kernel>+1wake`, `<kernel>+1wake-yield` or `<kernel>+2wakes`, the kernel as `LowBitKernel::name` says (`rows2+1wake`).
    pub fn parse(text: &str) -> Result<Self> {
        const BAD: EngineError = EngineError::InvalidConfig(
            "a low-bit plan is <one-row|rows2|vnni2|avx512>+<1wake|1wake-yield|2wakes>",
        );
        let (kernel, wakes) = text.split_once('+').ok_or(BAD)?;
        let kernel = LowBitKernel::parse(kernel).ok_or(BAD)?;
        let (one_wake, yielding) = match wakes {
            "1wake" => (true, false),
            "1wake-yield" => (true, true),
            "2wakes" => (false, false),
            _ => return Err(BAD),
        };
        Ok(Self {
            kernel,
            one_wake,
            yielding,
        })
    }
    pub fn text(self) -> String {
        format!(
            "{}+{}",
            self.kernel.name(),
            match (self.one_wake, self.yielding) {
                (false, _) => "2wakes",
                (true, false) => "1wake",
                (true, true) => "1wake-yield",
            }
        )
    }
}
static LOWBIT_PLAN: AtomicU32 = AtomicU32::new((LowBitKernel::OneRow as u32) << 2);
/// Sets the plan every low-bit expert runs with from now on (the default is `LowBitPlan::DEFAULT`).
pub fn set_lowbit_plan(plan: LowBitPlan) {
    LOWBIT_PLAN.store(
        u32::from(plan.kernel.code()) << 2
            | u32::from(plan.one_wake && plan.yielding) << 1
            | u32::from(plan.one_wake),
        Ordering::Relaxed,
    );
}
pub fn lowbit_plan() -> LowBitPlan {
    let code = LOWBIT_PLAN.load(Ordering::Relaxed);
    LowBitPlan {
        kernel: LowBitKernel::from_code((code >> 2) as u8),
        one_wake: code & 1 == 1,
        yielding: code & 2 == 2,
    }
}

fn dot_rows_with(
    kernel: LowBitKernel,
    copy: &LowBit,
    rows: Range<usize>,
    x: &Quantized,
    simd: bool,
    out: &mut [f32],
) {
    debug_assert!(rows.end <= copy.rows && rows.len() == out.len());
    #[cfg(target_arch = "x86_64")]
    if simd {
        let kernel = if kernel.available() {
            kernel
        } else {
            LowBitKernel::OneRow
        };
        // SAFETY: the caller checked AVX2/FMA at runtime and `available` the features of the kernel; the rows are inside the copy, the
        // input holds `cols` values and the offsets one per group, and every load stays inside them.
        unsafe {
            match kernel {
                LowBitKernel::OneRow => x86::dot_rows(copy, rows, x, out),
                LowBitKernel::Rows2 => x86::dot_rows_rows2(copy, rows, x, out),
                LowBitKernel::Vnni2 => x86::dot_rows_vnni(copy, rows, x, out),
                LowBitKernel::Avx512 => x86::dot_rows_avx512(copy, rows, x, out),
            }
        };
        return;
    }
    let _ = (simd, kernel);
    dot_rows_reference(copy, rows, x, out);
}

/// Rows `rows` of the copy times each input of `xs`: `out[token * rows.len() + i]` is row `rows.start + i` times input `token`, the bits of `dot_rows_with` of that input alone, for any
/// kernel (ADR 0100). With SIMD the codes of a row are unpacked once for up to four inputs instead of once for each; without it the inputs go one after the other.
fn dot_rows_tokens(
    copy: &LowBit,
    rows: Range<usize>,
    xs: &[&Quantized],
    simd: bool,
    out: &mut [f32],
) {
    let n = rows.len();
    debug_assert!(rows.end <= copy.rows && out.len() == xs.len() * n);
    #[cfg(target_arch = "x86_64")]
    if simd && LowBitKernel::OneRow.available() {
        // SAFETY: AVX2 and FMA were checked (`available`); the rows are inside the copy, every input is padded to its geometry, and `out` holds one value per row and input.
        unsafe { x86::dot_rows_tokens(copy, rows, xs, out) };
        return;
    }
    for (token, x) in xs.iter().enumerate() {
        dot_rows_with(
            LowBitKernel::OneRow,
            copy,
            rows.clone(),
            x,
            simd,
            &mut out[token * n..(token + 1) * n],
        );
    }
}

/// Adds `coeffs[i] * row rows[i]` of the matrix, over the tiles `tiles` of 32 columns, to `out` (`tiles.len() * 32` values), in the
/// order of the list; one fused multiply-add per value, the same in every layout and kernel.
fn axpy(
    weights: &Weights,
    cols: usize,
    rows: &[u32],
    coeffs: &[f32],
    tiles: Range<usize>,
    out: &mut [f32],
    simd: bool,
) {
    debug_assert!(rows.len() == coeffs.len() && out.len() == tiles.len() * TILE);
    let columns = tiles.start * TILE..tiles.end * TILE;
    match weights {
        Weights::Plain(bits) => {
            for (&r, &h) in rows.iter().zip(coeffs) {
                let row = &bits[r as usize * cols..(r as usize + 1) * cols];
                axpy_row(&row[columns.clone()], h, out);
            }
        }
        Weights::Split(split) if simd => split.axpy_rows(rows, coeffs, tiles, out),
        Weights::Split(split) => {
            let mut row = vec![0u16; cols];
            for (&r, &h) in rows.iter().zip(coeffs) {
                split.decode_row(r as usize, &mut row);
                axpy_row(&row[columns.clone()], h, out);
            }
        }
    }
}
/// `out[i]` is row `rows[i]` of the matrix times `x`: the same dot product as a projection of that one row, the rows of the list
/// read one after the other with the first lines of the one after the next on their way.
fn dot_list(weights: &Weights, cols: usize, rows: &[u32], x: &[f32], simd: bool, out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len());
    match weights {
        Weights::Plain(bits) => {
            for (slot, &r) in out.iter_mut().zip(rows) {
                *slot = dot_row(simd, &bits[r as usize * cols..(r as usize + 1) * cols], x);
            }
        }
        Weights::Split(split) if simd => split.project_list(rows, x, out),
        Weights::Split(split) => {
            let mut row = vec![0u16; cols];
            for (slot, &r) in out.iter_mut().zip(rows) {
                split.decode_row(r as usize, &mut row);
                *slot = dot_row(false, &row, x);
            }
        }
    }
}
fn axpy_row(words: &[u16], h: f32, out: &mut [f32]) {
    for (o, &w) in out.iter_mut().zip(words) {
        *o = widen(w).mul_add(h, *o);
    }
}

/// Asks the memory system for the start of row `row` of the matrix, so that its first lines are on their way when the row is wanted.
fn prefetch(weights: &Weights, cols: usize, row: usize) {
    match weights {
        Weights::Plain(bits) => {
            if let Some(start) = bits.get(row * cols..) {
                prefetch_lines(start.as_ptr().cast(), 4);
            }
        }
        Weights::Split(split) => split.prefetch_row(row),
    }
}
#[inline(always)]
fn prefetch_lines(start: *const u8, lines: usize) {
    #[cfg(target_arch = "x86_64")]
    for i in 0..lines {
        // SAFETY: a prefetch never faults, whatever the address.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                start.wrapping_add(64 * i).cast(),
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (start, lines);
}

/// The neurons to keep: the `keep` of largest score, ties going to the lower index, in increasing order.
fn choose(scores: &[f32], keep: usize, chosen: &mut Vec<u32>) {
    chosen.clear();
    if keep >= scores.len() {
        chosen.extend(0..scores.len() as u32);
        return;
    }
    // Scores are magnitudes, so the bits of a score order like the score.
    let mut keys: Vec<u32> = scores.iter().map(|s| s.to_bits()).collect();
    let threshold = *keys.select_nth_unstable_by(keep - 1, |a, b| b.cmp(a)).1;
    let above = scores.iter().filter(|s| s.to_bits() > threshold).count();
    let mut ties = keep - above;
    for (j, s) in scores.iter().enumerate() {
        let key = s.to_bits();
        if key > threshold || (key == threshold && ties > 0) {
            if key == threshold {
                ties -= 1;
            }
            chosen.push(j as u32);
        }
    }
}

/// What an expert holds besides its dense matrices: the copies of gate and up, and the down matrix neuron by neuron.
pub(super) struct Selector {
    setting: Setting,
    gate: LowBit,
    up: LowBit,
    /// `hidden x input`: row `j` holds the weights from neuron `j` to every output.
    down: Weights,
    hidden: usize,
    input: usize,
    kept: usize,
}
impl Selector {
    /// The selection of the expert, or `None` when its shape does not take the kernels (the input a multiple of 32).
    pub(super) fn build(
        setting: Setting,
        gate: &Bf16Tensor,
        up: &Bf16Tensor,
        down: &Bf16Tensor,
    ) -> Option<Self> {
        let (hidden, input) = (gate.rows, gate.cols);
        if !LowBit::eligible(input)
            || up.rows != hidden
            || up.cols != input
            || down.rows != input
            || down.cols != hidden
        {
            return None;
        }
        let words = down.bits();
        let mut t = vec![0u16; hidden * input];
        for (o, row) in words.chunks_exact(hidden).enumerate() {
            for (j, &w) in row.iter().enumerate() {
                t[j * input + o] = w;
            }
        }
        let down = match resident_layout() {
            ResidentLayout::Split12 => match Split12::compile(hidden, input, &t) {
                Some(split) => Weights::Split(Arc::new(split)),
                None => Weights::Plain(Arc::new(t)),
            },
            ResidentLayout::Plain => Weights::Plain(Arc::new(t)),
        };
        let selector = Self {
            setting,
            gate: LowBit::from_words(hidden, input, setting.bits, &gate.bits()),
            up: LowBit::from_words(hidden, input, setting.bits, &up.bits()),
            down,
            hidden,
            input,
            kept: setting.kept(hidden),
        };
        EXPERTS.fetch_add(1, Ordering::Relaxed);
        EXTRA_BYTES.fetch_add(selector.extra_bytes(), Ordering::Relaxed);
        Some(selector)
    }
    pub(super) fn extra_bytes(&self) -> usize {
        self.gate.bytes()
            + self.up.bytes()
            + match &self.down {
                Weights::Plain(bits) => bits.len() * 2,
                Weights::Split(split) => split.bytes(),
            }
    }
    pub(super) fn setting(&self) -> Setting {
        self.setting
    }
    /// The expert on one token: scores from the copy, the kept neurons computed exactly, the down projection over their columns.
    /// `threads` counts the caller; the parked helpers of the engine take chunks if they get there in time.
    pub(super) fn run(
        self: &Arc<Self>,
        gate: &Weights,
        up: &Weights,
        input: &[f32],
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if input.len() != self.input {
            return Err(EngineError::DimensionMismatch {
                expected: self.input,
                actual: input.len(),
            });
        }
        finite(input, "BF16 input")?;
        let profiling = PROFILING.load(Ordering::Relaxed);
        let mut stamps = Vec::with_capacity(PHASES.len() + 1);
        if profiling {
            stamps.push(Instant::now());
        }
        let board = Arc::new(Board::new(
            Arc::clone(self),
            gate.clone(),
            up.clone(),
            input,
            kernel.simd(),
        ));
        for i in 0..threads.clamp(1, MAX_THREADS) - 1 {
            if let Some(sender) = helper(i) {
                let _ = sender.send(Task::Select(Arc::clone(&board)));
            }
        }
        if profiling {
            stamps.push(Instant::now());
            board.run_phases(|| stamps.push(Instant::now()));
            PHASE_CALLS.fetch_add(1, Ordering::Relaxed);
            for (i, pair) in stamps.windows(2).enumerate().take(PHASES.len()) {
                PHASE_NANOS[i].fetch_add((pair[1] - pair[0]).as_nanos() as u64, Ordering::Relaxed);
            }
        } else {
            board.run_phases(|| {});
        }
        board.result()
    }
}

/// A buffer that the chunks of a phase write in disjoint ranges. Held as a raw slice, so that no reference to the whole buffer exists while
/// threads write different ranges of it.
struct Shared(*mut [f32]);
// SAFETY: a range is written by the one thread that claimed its chunk, and read only after the phase that wrote it has been seen to
// finish (acquire on the count of finished chunks, release when a chunk ends).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn zeros(len: usize) -> Self {
        Self(Box::into_raw(vec![0.; len].into_boxed_slice()))
    }
    /// # Safety
    /// No other thread reads or writes `range` meanwhile.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, range: Range<usize>) -> &mut [f32] {
        assert!(range.start <= range.end && range.end <= self.0.len());
        // SAFETY: inside the buffer, which lives as long as `self`; the caller keeps the range exclusive.
        unsafe {
            std::slice::from_raw_parts_mut(self.0.cast::<f32>().add(range.start), range.len())
        }
    }
    /// # Safety
    /// Every writer of the buffer has finished.
    unsafe fn all(&self) -> &[f32] {
        // SAFETY: nothing writes any more.
        unsafe { &*self.0 }
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: made by `Box::into_raw` in `zeros` and freed only here.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

/// The work of one call, shared by the caller and the helpers that join.
pub(super) struct Board {
    selector: Arc<Selector>,
    gate: Weights,
    up: Weights,
    simd: bool,
    x: Vec<f32>,
    quantized: Quantized,
    scores: Shared,
    activation: Shared,
    /// One row of `input` values for each block of the kept neurons.
    blocks: Shared,
    out: Shared,
    chunks: [usize; 4],
    claimed: [AtomicUsize; 4],
    finished: [AtomicUsize; 4],
    failed: AtomicBool,
}
impl Board {
    fn new(selector: Arc<Selector>, gate: Weights, up: Weights, x: &[f32], simd: bool) -> Self {
        let tiles = selector.input / TILE;
        let blocks = selector.kept.div_ceil(DOWN_BLOCK);
        let chunks = [
            selector.hidden.div_ceil(SCORE_CHUNK),
            selector.kept.div_ceil(ROW_CHUNK),
            blocks,
            tiles.div_ceil(TILE_CHUNK),
        ];
        Self {
            quantized: Quantized::of(x, selector.setting.bits),
            scores: Shared::zeros(selector.hidden),
            activation: Shared::zeros(selector.kept),
            blocks: Shared::zeros(blocks * selector.input),
            out: Shared::zeros(selector.input),
            selector,
            gate,
            up,
            simd,
            x: x.to_vec(),
            chunks,
            claimed: [const { AtomicUsize::new(0) }; 4],
            finished: [const { AtomicUsize::new(0) }; 4],
            failed: AtomicBool::new(false),
        }
    }
    /// Runs the phases, taking the chunks nobody has taken, and returns when all four are finished (or a worker failed).
    pub(super) fn help(&self) {
        self.run_phases(|| {});
    }
    /// `help`, calling `mark` after each of the scores, the choice, the rows, the down projection and the sum.
    fn run_phases(&self, mut mark: impl FnMut()) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut chosen = Vec::new();
            self.phase(0, |chunk| self.score(chunk));
            mark();
            if self.failed.load(Ordering::Relaxed) {
                return;
            }
            // SAFETY: the scores phase is finished, nothing writes them any more.
            let scores = unsafe { self.scores.all() };
            choose(scores, self.selector.kept, &mut chosen);
            mark();
            self.phase(1, |chunk| self.rows(chunk, &chosen));
            mark();
            if self.failed.load(Ordering::Relaxed) {
                return;
            }
            self.phase(2, |chunk| self.down(chunk, &chosen));
            mark();
            if self.failed.load(Ordering::Relaxed) {
                return;
            }
            self.phase(3, |chunk| self.sum(chunk));
            mark();
        }));
        if outcome.is_err() {
            self.failed.store(true, Ordering::Release);
        }
    }
    fn phase(&self, phase: usize, work: impl Fn(usize)) {
        let total = self.chunks[phase];
        loop {
            let chunk = self.claimed[phase].fetch_add(1, Ordering::Relaxed);
            if chunk >= total {
                break;
            }
            work(chunk);
            self.finished[phase].fetch_add(1, Ordering::Release);
        }
        // Every chunk is taken; the ones still running belong to threads that are running.
        let mut spins = 0u32;
        while self.finished[phase].load(Ordering::Acquire) < total {
            if self.failed.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins < 20_000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
    /// Scores of the neurons of chunk `chunk`, from the copy.
    fn score(&self, chunk: usize) {
        let s = &*self.selector;
        let rows = chunk * SCORE_CHUNK..((chunk + 1) * SCORE_CHUNK).min(s.hidden);
        let mut gate = [0f32; SCORE_CHUNK];
        let mut up = [0f32; SCORE_CHUNK];
        let n = rows.len();
        dot_rows(
            &s.gate,
            rows.clone(),
            &self.quantized,
            self.simd,
            &mut gate[..n],
        );
        dot_rows(
            &s.up,
            rows.clone(),
            &self.quantized,
            self.simd,
            &mut up[..n],
        );
        // SAFETY: this chunk is the only writer of these neurons' scores.
        let out = unsafe { self.scores.range(rows) };
        for ((o, &g), &u) in out.iter_mut().zip(&gate[..n]).zip(&up[..n]) {
            *o = Bf16GatedExpert::silu_gate(g, u).abs();
        }
    }
    /// Exact activations of the kept neurons `chunk * ROW_CHUNK ..` of the list.
    fn rows(&self, chunk: usize, chosen: &[u32]) {
        let s = &*self.selector;
        let list = chunk * ROW_CHUNK..((chunk + 1) * ROW_CHUNK).min(chosen.len());
        // SAFETY: this chunk is the only writer of these entries.
        let out = unsafe { self.activation.range(list.clone()) };
        let neurons = &chosen[list.clone()];
        let (mut g, mut u) = ([0f32; ROW_CHUNK], [0f32; ROW_CHUNK]);
        let n = neurons.len();
        // The first rows of the chunk, whose first lines the memory system has not seen yet.
        for &neuron in neurons.iter().take(2) {
            prefetch(&self.gate, s.input, neuron as usize);
            prefetch(&self.up, s.input, neuron as usize);
        }
        dot_list(
            &self.gate,
            s.input,
            neurons,
            &self.x,
            self.simd,
            &mut g[..n],
        );
        dot_list(&self.up, s.input, neurons, &self.x, self.simd, &mut u[..n]);
        for ((slot, &g), &u) in out.iter_mut().zip(&g[..n]).zip(&u[..n]) {
            *slot = Bf16GatedExpert::silu_gate(g, u);
        }
    }
    /// The sum over block `block` of the kept neurons, in the order of the list, of their activation times their row of the down matrix.
    fn down(&self, block: usize, chosen: &[u32]) {
        let s = &*self.selector;
        let list = block * DOWN_BLOCK..((block + 1) * DOWN_BLOCK).min(chosen.len());
        // SAFETY: the activations are final (the rows phase is finished) and this block is the only writer of its buffer.
        let (activation, out) = unsafe {
            (
                self.activation.all(),
                self.blocks.range(block * s.input..(block + 1) * s.input),
            )
        };
        axpy(
            &s.down,
            s.input,
            &chosen[list.clone()],
            &activation[list],
            0..s.input / TILE,
            out,
            self.simd,
        );
    }
    /// The output values of the tiles of chunk `chunk`: the buffers of the blocks added in block order.
    fn sum(&self, chunk: usize) {
        let s = &*self.selector;
        let tiles = chunk * TILE_CHUNK..((chunk + 1) * TILE_CHUNK).min(s.input / TILE);
        let columns = tiles.start * TILE..tiles.end * TILE;
        // SAFETY: the blocks are final (the down phase is finished) and this chunk is the only writer of these outputs.
        let (blocks, out) = unsafe { (self.blocks.all(), self.out.range(columns.clone())) };
        for (b, buffer) in blocks.chunks_exact(s.input).enumerate() {
            let part = &buffer[columns.clone()];
            if b == 0 {
                out.copy_from_slice(part);
            } else {
                for (o, p) in out.iter_mut().zip(part) {
                    *o += p;
                }
            }
        }
    }
    fn result(&self) -> Result<Vec<f32>> {
        if self.failed.load(Ordering::Acquire) {
            return Err(EngineError::InvalidConfig("neuron selection worker failed"));
        }
        // SAFETY: the caller returned from `help`, which waits for the last phase, so every chunk has finished.
        let out = unsafe { self.out.all() }.to_vec();
        finite(&out, "BF16 projection")?;
        Ok(out)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{GROUP, LowBit, Quantized, geometry, per_lane};
    use std::arch::x86_64::*;
    use std::ops::Range;

    /// The codes of field `K` of a vector of lanes, as 16-bit words.
    #[inline(always)]
    unsafe fn field<const BITS: usize, const K: usize>(v: __m256i, mask: __m256i) -> __m256i {
        // SAFETY: register operations only; the caller checked AVX2.
        unsafe {
            let shifted = match BITS * K {
                0 => v,
                2 => _mm256_srli_epi16::<2>(v),
                3 => _mm256_srli_epi16::<3>(v),
                4 => _mm256_srli_epi16::<4>(v),
                5 => _mm256_srli_epi16::<5>(v),
                6 => _mm256_srli_epi16::<6>(v),
                8 => _mm256_srli_epi16::<8>(v),
                9 => _mm256_srli_epi16::<9>(v),
                10 => _mm256_srli_epi16::<10>(v),
                12 => _mm256_srli_epi16::<12>(v),
                _ => _mm256_srli_epi16::<14>(v),
            };
            _mm256_and_si256(shifted, mask)
        }
    }

    /// One group's contribution: the codes times the input in 32-bit sums, converted and added to `acc` scaled by the group's scale.
    #[inline(always)]
    unsafe fn group<const BITS: usize, const K: usize>(
        v0: __m256i,
        v1: __m256i,
        mask: __m256i,
        q: *const i16,
        scale: *const f32,
        acc: __m256,
    ) -> __m256 {
        // SAFETY: the caller guarantees 32 readable input values at `q` and a readable scale; the rest are registers.
        unsafe {
            if K >= 16 / BITS {
                return acc;
            }
            let p = _mm256_add_epi32(
                _mm256_madd_epi16(field::<BITS, K>(v0, mask), _mm256_loadu_si256(q.cast())),
                _mm256_madd_epi16(
                    field::<BITS, K>(v1, mask),
                    _mm256_loadu_si256(q.add(16).cast()),
                ),
            );
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_broadcast_ss(&*scale), acc)
        }
    }

    #[inline(always)]
    unsafe fn sum(v: __m256) -> f32 {
        // SAFETY: register operations only.
        unsafe {
            let half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
            _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)))
        }
    }

    /// See `super::dot_rows`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_rows(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see the caller: rows inside the copy, input and offsets padded to the geometry of the copy.
        unsafe {
            match copy.bits {
                2 => dot_rows_bits::<2>(copy, rows, x, out),
                3 => dot_rows_bits::<3>(copy, rows, x, out),
                5 => dot_rows_bits::<5>(copy, rows, x, out),
                _ => dot_rows_bits::<4>(copy, rows, x, out),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_rows_bits<const BITS: usize>(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see `dot_rows`.
        unsafe {
            let per = per_lane(BITS as u8);
            debug_assert_eq!((copy.sets, copy.stride), geometry(copy.cols, BITS as u8));
            let mask = _mm256_set1_epi16(((1u32 << BITS) - 1) as i16);
            let mut scales = vec![0f32; copy.stride];
            for (slot, n) in out.iter_mut().zip(rows) {
                let source = copy.scales.as_ptr().add(n * copy.stride);
                for g8 in 0..copy.stride / 8 {
                    let words = _mm_loadu_si128(source.add(g8 * 8).cast());
                    let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words));
                    _mm256_storeu_ps(scales.as_mut_ptr().add(g8 * 8), _mm256_castsi256_ps(wide));
                }
                let mut acc = _mm256_setzero_ps();
                let row = copy.codes.as_ptr().add(n * copy.sets * 32);
                for s in 0..copy.sets {
                    let v0 = _mm256_loadu_si256(row.add(s * 32).cast());
                    let v1 = _mm256_loadu_si256(row.add(s * 32 + 16).cast());
                    let q = x.q.as_ptr().add(s * per * GROUP);
                    let sc = scales.as_ptr().add(s * per);
                    acc = group::<BITS, 0>(v0, v1, mask, q, sc, acc);
                    acc = group::<BITS, 1>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(GROUP),
                        sc.wrapping_add(1),
                        acc,
                    );
                    acc = group::<BITS, 2>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(2 * GROUP),
                        sc.wrapping_add(2),
                        acc,
                    );
                    acc = group::<BITS, 3>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(3 * GROUP),
                        sc.wrapping_add(3),
                        acc,
                    );
                    acc = group::<BITS, 4>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(4 * GROUP),
                        sc.wrapping_add(4),
                        acc,
                    );
                    acc = group::<BITS, 5>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(5 * GROUP),
                        sc.wrapping_add(5),
                        acc,
                    );
                    acc = group::<BITS, 6>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(6 * GROUP),
                        sc.wrapping_add(6),
                        acc,
                    );
                    acc = group::<BITS, 7>(
                        v0,
                        v1,
                        mask,
                        q.wrapping_add(7 * GROUP),
                        sc.wrapping_add(7),
                        acc,
                    );
                }
                let mut offset = _mm256_setzero_ps();
                for g8 in 0..copy.stride / 8 {
                    offset = _mm256_fmadd_ps(
                        _mm256_loadu_ps(scales.as_ptr().add(g8 * 8)),
                        _mm256_loadu_ps(x.offsets.as_ptr().add(g8 * 8)),
                        offset,
                    );
                }
                *slot = x.scale * sum(_mm256_fmadd_ps(acc, _mm256_set1_ps(2.), offset));
            }
        }
    }

    /// Group `K` of a set for `T` tokens (ADR 0100): the codes of the group are unpacked once and met with the input of each token, the scale loaded once, and each token's sum
    /// keeps its own chain of fused multiply-adds in the order of `group`, so every token gets the bits of the one-row kernel.
    #[inline(always)]
    unsafe fn group_tokens<const BITS: usize, const K: usize, const T: usize>(
        v0: __m256i,
        v1: __m256i,
        mask: __m256i,
        q: &[*const i16; T],
        scale: *const f32,
        acc: &mut [__m256; T],
    ) {
        // SAFETY: the caller guarantees 32 readable input values per group of the set for each token and a readable scale; the rest are registers.
        unsafe {
            if K >= 16 / BITS {
                return;
            }
            let (f0, f1) = (field::<BITS, K>(v0, mask), field::<BITS, K>(v1, mask));
            let s = _mm256_broadcast_ss(&*scale.add(K));
            for t in 0..T {
                let p = _mm256_add_epi32(
                    _mm256_madd_epi16(f0, _mm256_loadu_si256(q[t].add(K * GROUP).cast())),
                    _mm256_madd_epi16(f1, _mm256_loadu_si256(q[t].add(K * GROUP + 16).cast())),
                );
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc[t]);
            }
        }
    }

    /// One row of the copy (`row` points at its codes, `scales` are its widened scales) times `T` inputs.
    #[inline(always)]
    unsafe fn row_tokens<const BITS: usize, const T: usize>(
        copy: &LowBit,
        row: *const u16,
        scales: &[f32],
        xs: &[&Quantized],
        mask: __m256i,
        out: &mut [f32; T],
    ) {
        // SAFETY: see `dot_rows_tokens`; `xs` holds `T` inputs padded to the geometry of the copy.
        unsafe {
            let per = per_lane(BITS as u8);
            let mut acc = [_mm256_setzero_ps(); T];
            for s in 0..copy.sets {
                let v0 = _mm256_loadu_si256(row.add(s * 32).cast());
                let v1 = _mm256_loadu_si256(row.add(s * 32 + 16).cast());
                let q: [*const i16; T] =
                    std::array::from_fn(|t| xs[t].q.as_ptr().add(s * per * GROUP));
                let sc = scales.as_ptr().add(s * per);
                group_tokens::<BITS, 0, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 1, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 2, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 3, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 4, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 5, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 6, T>(v0, v1, mask, &q, sc, &mut acc);
                group_tokens::<BITS, 7, T>(v0, v1, mask, &q, sc, &mut acc);
            }
            for t in 0..T {
                let mut offset = _mm256_setzero_ps();
                for g8 in 0..copy.stride / 8 {
                    offset = _mm256_fmadd_ps(
                        _mm256_loadu_ps(scales.as_ptr().add(g8 * 8)),
                        _mm256_loadu_ps(xs[t].offsets.as_ptr().add(g8 * 8)),
                        offset,
                    );
                }
                out[t] = xs[t].scale * sum(_mm256_fmadd_ps(acc[t], _mm256_set1_ps(2.), offset));
            }
        }
    }

    /// Rows `rows` of the copy times each of the inputs `xs`: for each row its codes are read once (the inputs in blocks of four, the row from the cache for the later blocks), the
    /// result `out[token * rows.len() + i]` the bits of `dot_rows` of that token alone.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_rows_tokens(
        copy: &LowBit,
        rows: Range<usize>,
        xs: &[&Quantized],
        out: &mut [f32],
    ) {
        // SAFETY: see the caller: rows inside the copy, inputs and offsets padded to the geometry of the copy.
        unsafe {
            match copy.bits {
                2 => dot_rows_tokens_bits::<2>(copy, rows, xs, out),
                3 => dot_rows_tokens_bits::<3>(copy, rows, xs, out),
                5 => dot_rows_tokens_bits::<5>(copy, rows, xs, out),
                _ => dot_rows_tokens_bits::<4>(copy, rows, xs, out),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_rows_tokens_bits<const BITS: usize>(
        copy: &LowBit,
        rows: Range<usize>,
        xs: &[&Quantized],
        out: &mut [f32],
    ) {
        // SAFETY: see `dot_rows_tokens`.
        unsafe {
            debug_assert_eq!((copy.sets, copy.stride), geometry(copy.cols, BITS as u8));
            let n = rows.len();
            debug_assert_eq!(out.len(), xs.len() * n);
            let mask = _mm256_set1_epi16(((1u32 << BITS) - 1) as i16);
            let mut scales = vec![0f32; copy.stride];
            for (i, r) in rows.enumerate() {
                let source = copy.scales.as_ptr().add(r * copy.stride);
                for g8 in 0..copy.stride / 8 {
                    let words = _mm_loadu_si128(source.add(g8 * 8).cast());
                    let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words));
                    _mm256_storeu_ps(scales.as_mut_ptr().add(g8 * 8), _mm256_castsi256_ps(wide));
                }
                let row = copy.codes.as_ptr().add(r * copy.sets * 32);
                let mut first = 0;
                while first < xs.len() {
                    let count = (xs.len() - first).min(4);
                    let block = &xs[first..first + count];
                    let mut values = [0f32; 4];
                    match count {
                        1 => {
                            let mut v = [0f32; 1];
                            row_tokens::<BITS, 1>(copy, row, &scales, block, mask, &mut v);
                            values[..1].copy_from_slice(&v);
                        }
                        2 => {
                            let mut v = [0f32; 2];
                            row_tokens::<BITS, 2>(copy, row, &scales, block, mask, &mut v);
                            values[..2].copy_from_slice(&v);
                        }
                        3 => {
                            let mut v = [0f32; 3];
                            row_tokens::<BITS, 3>(copy, row, &scales, block, mask, &mut v);
                            values[..3].copy_from_slice(&v);
                        }
                        _ => row_tokens::<BITS, 4>(copy, row, &scales, block, mask, &mut values),
                    }
                    for (t, value) in values.iter().take(count).enumerate() {
                        out[(first + t) * n + i] = *value;
                    }
                    first += count;
                }
            }
        }
    }

    /// Most scales a row can have padded to whole vectors (512 groups, in sets of 2 to 8, to a multiple of 8).
    const MAX_STRIDE: usize = 528;

    /// 1 when AVX-VNNI is there, 2 when AVX-512 VNNI on 256-bit vectors is, None otherwise.
    pub(super) fn vnni_mode() -> Option<u8> {
        if std::arch::is_x86_feature_detected!("avxvnni") {
            Some(1)
        } else if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            Some(2)
        } else {
            None
        }
    }

    /// The sums of the products of the 16-bit codes `f0` (weights 0 to 15 of a group) and `f1` (16 to 31) with the input `q0`, `q1`, in eight 32-bit
    /// lanes: lane `l` adds the products of weights `2l`, `2l + 1`, `16 + 2l`, `16 + 2l + 1`. Integer sums, so every mode gives the same lanes.
    #[inline(always)]
    unsafe fn pair_dot<const MODE: u8>(
        f0: __m256i,
        f1: __m256i,
        q0: __m256i,
        q1: __m256i,
    ) -> __m256i {
        // SAFETY: register operations only; the entry point checked the features of the mode.
        unsafe {
            match MODE {
                0 => _mm256_add_epi32(_mm256_madd_epi16(f0, q0), _mm256_madd_epi16(f1, q1)),
                1 => _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(f0, q0), f1, q1),
                _ => _mm256_dpwssd_epi32(_mm256_madd_epi16(f0, q0), f1, q1),
            }
        }
    }

    /// Group `K` of a set for `R` rows: the input of the group is loaded once, and each row's sum gets its own chain of fused multiply-adds.
    #[inline(always)]
    unsafe fn group_rows<const BITS: usize, const K: usize, const R: usize, const MODE: u8>(
        v: &[(__m256i, __m256i); R],
        mask: __m256i,
        q: *const i16,
        scale: &[*const f32; R],
        acc: &mut [__m256; R],
    ) {
        // SAFETY: the caller guarantees 32 readable input values per group of the set and a readable scale per row.
        unsafe {
            if K >= 16 / BITS {
                return;
            }
            let q0 = _mm256_loadu_si256(q.add(K * GROUP).cast());
            let q1 = _mm256_loadu_si256(q.add(K * GROUP + 16).cast());
            for r in 0..R {
                let p = pair_dot::<MODE>(
                    field::<BITS, K>(v[r].0, mask),
                    field::<BITS, K>(v[r].1, mask),
                    q0,
                    q1,
                );
                acc[r] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p),
                    _mm256_broadcast_ss(&*scale[r].add(K)),
                    acc[r],
                );
            }
        }
    }

    /// The scales of the rows `rows`, 16 bits to 32, into `scales`.
    #[inline(always)]
    unsafe fn widen_scales<const R: usize>(
        copy: &LowBit,
        rows: &[usize; R],
        scales: &mut [[f32; MAX_STRIDE]; 2],
    ) {
        // SAFETY: the rows are inside the copy, and `stride` (a multiple of 8) scales are readable per row and fit `MAX_STRIDE`.
        unsafe {
            for (r, slot) in scales.iter_mut().enumerate().take(R) {
                let source = copy.scales.as_ptr().add(rows[r] * copy.stride);
                for g8 in 0..copy.stride / 8 {
                    let words = _mm_loadu_si128(source.add(g8 * 8).cast());
                    let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words));
                    _mm256_storeu_ps(slot.as_mut_ptr().add(g8 * 8), _mm256_castsi256_ps(wide));
                }
            }
        }
    }

    /// The offsets of the groups folded into the sum of one row, as in the one-row kernel.
    #[inline(always)]
    unsafe fn finish(copy: &LowBit, x: &Quantized, scales: &[f32; MAX_STRIDE], acc: __m256) -> f32 {
        // SAFETY: `stride` scales and offsets are readable.
        unsafe {
            let mut offset = _mm256_setzero_ps();
            for g8 in 0..copy.stride / 8 {
                offset = _mm256_fmadd_ps(
                    _mm256_loadu_ps(scales.as_ptr().add(g8 * 8)),
                    _mm256_loadu_ps(x.offsets.as_ptr().add(g8 * 8)),
                    offset,
                );
            }
            x.scale * sum(_mm256_fmadd_ps(acc, _mm256_set1_ps(2.), offset))
        }
    }

    /// The `R` rows `rows`, with 256-bit vectors.
    #[inline(always)]
    unsafe fn block<const BITS: usize, const R: usize, const MODE: u8>(
        copy: &LowBit,
        rows: [usize; R],
        x: &Quantized,
        scales: &mut [[f32; MAX_STRIDE]; 2],
        out: &mut [f32; R],
    ) {
        // SAFETY: see `dot_rows`; the rows are inside the copy.
        unsafe {
            let per = per_lane(BITS as u8);
            debug_assert_eq!((copy.sets, copy.stride), geometry(copy.cols, BITS as u8));
            let mask = _mm256_set1_epi16(((1u32 << BITS) - 1) as i16);
            widen_scales::<R>(copy, &rows, scales);
            let at: [*const u16; R] =
                std::array::from_fn(|r| copy.codes.as_ptr().add(rows[r] * copy.sets * 32));
            let mut acc = [_mm256_setzero_ps(); R];
            for s in 0..copy.sets {
                let v: [(__m256i, __m256i); R] = std::array::from_fn(|r| {
                    (
                        _mm256_loadu_si256(at[r].add(s * 32).cast()),
                        _mm256_loadu_si256(at[r].add(s * 32 + 16).cast()),
                    )
                });
                let q = x.q.as_ptr().add(s * per * GROUP);
                let sc: [*const f32; R] = std::array::from_fn(|r| scales[r].as_ptr().add(s * per));
                group_rows::<BITS, 0, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 1, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 2, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 3, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 4, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 5, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 6, R, MODE>(&v, mask, q, &sc, &mut acc);
                group_rows::<BITS, 7, R, MODE>(&v, mask, q, &sc, &mut acc);
            }
            for r in 0..R {
                out[r] = finish(copy, x, &scales[r], acc[r]);
            }
        }
    }

    /// The codes of field `K` of a 512-bit vector of 32 lanes.
    #[inline(always)]
    unsafe fn field512<const BITS: usize, const K: usize>(v: __m512i, mask: __m512i) -> __m512i {
        // SAFETY: register operations only; the caller checked AVX-512 BW.
        unsafe {
            let shifted = match BITS * K {
                0 => v,
                2 => _mm512_srli_epi16::<2>(v),
                3 => _mm512_srli_epi16::<3>(v),
                4 => _mm512_srli_epi16::<4>(v),
                5 => _mm512_srli_epi16::<5>(v),
                6 => _mm512_srli_epi16::<6>(v),
                8 => _mm512_srli_epi16::<8>(v),
                9 => _mm512_srli_epi16::<9>(v),
                10 => _mm512_srli_epi16::<10>(v),
                12 => _mm512_srli_epi16::<12>(v),
                _ => _mm512_srli_epi16::<14>(v),
            };
            _mm512_and_si512(shifted, mask)
        }
    }

    /// Group `K` of a set for `R` rows with 512-bit vectors: the 32 codes and the 32 input values in one multiply, the 16 lanes folded to the
    /// same eight as the 256-bit kernels (an integer sum), so the result is the same.
    #[inline(always)]
    unsafe fn group_rows512<const BITS: usize, const K: usize, const R: usize>(
        v: &[__m512i; R],
        mask: __m512i,
        q: *const i16,
        scale: &[*const f32; R],
        acc: &mut [__m256; R],
    ) {
        // SAFETY: the caller guarantees 32 readable input values per group of the set and a readable scale per row.
        unsafe {
            if K >= 16 / BITS {
                return;
            }
            let qv = _mm512_loadu_si512(q.add(K * GROUP).cast());
            for r in 0..R {
                let wide = _mm512_madd_epi16(field512::<BITS, K>(v[r], mask), qv);
                let p = _mm256_add_epi32(
                    _mm512_castsi512_si256(wide),
                    _mm512_extracti64x4_epi64::<1>(wide),
                );
                acc[r] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(p),
                    _mm256_broadcast_ss(&*scale[r].add(K)),
                    acc[r],
                );
            }
        }
    }

    /// The `R` rows `rows`, with 512-bit vectors for the codes.
    #[inline(always)]
    unsafe fn block512<const BITS: usize, const R: usize>(
        copy: &LowBit,
        rows: [usize; R],
        x: &Quantized,
        scales: &mut [[f32; MAX_STRIDE]; 2],
        out: &mut [f32; R],
    ) {
        // SAFETY: see `dot_rows`; the rows are inside the copy.
        unsafe {
            let per = per_lane(BITS as u8);
            let mask = _mm512_set1_epi16(((1u32 << BITS) - 1) as i16);
            widen_scales::<R>(copy, &rows, scales);
            let at: [*const u16; R] =
                std::array::from_fn(|r| copy.codes.as_ptr().add(rows[r] * copy.sets * 32));
            let mut acc = [_mm256_setzero_ps(); R];
            for s in 0..copy.sets {
                // The two vectors of a set are 64 bytes one after the other: lane `j` of the first 16 is weight `j`, of the next 16 weight `16 + j`.
                let v: [__m512i; R] =
                    std::array::from_fn(|r| _mm512_loadu_si512(at[r].add(s * 32).cast()));
                let q = x.q.as_ptr().add(s * per * GROUP);
                let sc: [*const f32; R] = std::array::from_fn(|r| scales[r].as_ptr().add(s * per));
                group_rows512::<BITS, 0, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 1, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 2, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 3, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 4, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 5, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 6, R>(&v, mask, q, &sc, &mut acc);
                group_rows512::<BITS, 7, R>(&v, mask, q, &sc, &mut acc);
            }
            for r in 0..R {
                out[r] = finish(copy, x, &scales[r], acc[r]);
            }
        }
    }

    /// All the rows, two at a time and the odd one alone. A pair is row `i` and row `i + count / 2`, a whole range of rows apart: each of the two is then a
    /// sequential stream of its own, which the prefetchers follow (two neighbouring rows, a kilobyte apart, read alternately in one 4 KB page, ran 1.5 to
    /// 1.8 times slower from memory on the nodes, PERF-143).
    #[inline(always)]
    unsafe fn blocked<const BITS: usize, const MODE: u8>(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see `dot_rows`.
        unsafe {
            let mut scales = [[0f32; MAX_STRIDE]; 2];
            let (first, count) = (rows.start, rows.len());
            let half = count / 2;
            for i in 0..half {
                let mut pair = [0f32; 2];
                block::<BITS, 2, MODE>(
                    copy,
                    [first + i, first + i + half],
                    x,
                    &mut scales,
                    &mut pair,
                );
                out[i] = pair[0];
                out[i + half] = pair[1];
            }
            if count % 2 == 1 {
                let mut one = [0f32; 1];
                block::<BITS, 1, MODE>(copy, [first + count - 1], x, &mut scales, &mut one);
                out[count - 1] = one[0];
            }
        }
    }

    #[inline(always)]
    unsafe fn blocked512<const BITS: usize>(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see `dot_rows`.
        unsafe {
            let mut scales = [[0f32; MAX_STRIDE]; 2];
            let (first, count) = (rows.start, rows.len());
            let half = count / 2;
            for i in 0..half {
                let mut pair = [0f32; 2];
                block512::<BITS, 2>(
                    copy,
                    [first + i, first + i + half],
                    x,
                    &mut scales,
                    &mut pair,
                );
                out[i] = pair[0];
                out[i + half] = pair[1];
            }
            if count % 2 == 1 {
                let mut one = [0f32; 1];
                block512::<BITS, 1>(copy, [first + count - 1], x, &mut scales, &mut one);
                out[count - 1] = one[0];
            }
        }
    }

    /// See `super::dot_rows`: two rows at a time with 256-bit vectors and the multiply-add of AVX2.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_rows_rows2(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see the caller.
        unsafe {
            match copy.bits {
                2 => blocked::<2, 0>(copy, rows, x, out),
                3 => blocked::<3, 0>(copy, rows, x, out),
                5 => blocked::<5, 0>(copy, rows, x, out),
                _ => blocked::<4, 0>(copy, rows, x, out),
            }
        }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn dot_rows_vex(copy: &LowBit, rows: Range<usize>, x: &Quantized, out: &mut [f32]) {
        // SAFETY: see the caller.
        unsafe {
            match copy.bits {
                2 => blocked::<2, 1>(copy, rows, x, out),
                3 => blocked::<3, 1>(copy, rows, x, out),
                5 => blocked::<5, 1>(copy, rows, x, out),
                _ => blocked::<4, 1>(copy, rows, x, out),
            }
        }
    }

    #[target_feature(enable = "avx2,fma,avx512vnni,avx512vl")]
    unsafe fn dot_rows_evex(copy: &LowBit, rows: Range<usize>, x: &Quantized, out: &mut [f32]) {
        // SAFETY: see the caller.
        unsafe {
            match copy.bits {
                2 => blocked::<2, 2>(copy, rows, x, out),
                3 => blocked::<3, 2>(copy, rows, x, out),
                5 => blocked::<5, 2>(copy, rows, x, out),
                _ => blocked::<4, 2>(copy, rows, x, out),
            }
        }
    }

    /// Two rows at a time with the VNNI multiply-add: AVX-VNNI where the CPU has it, AVX-512 VNNI on 256-bit vectors otherwise.
    pub(super) unsafe fn dot_rows_vnni(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: the caller checked `vnni_mode`, which says which of the two the CPU has.
        unsafe {
            if vnni_mode() == Some(1) {
                dot_rows_vex(copy, rows, x, out)
            } else {
                dot_rows_evex(copy, rows, x, out)
            }
        }
    }

    /// Two rows at a time, the codes of a group in one 512-bit vector.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn dot_rows_avx512(
        copy: &LowBit,
        rows: Range<usize>,
        x: &Quantized,
        out: &mut [f32],
    ) {
        // SAFETY: see the caller.
        unsafe {
            match copy.bits {
                2 => blocked512::<2>(copy, rows, x, out),
                3 => blocked512::<3>(copy, rows, x, out),
                5 => blocked512::<5>(copy, rows, x, out),
                _ => blocked512::<4>(copy, rows, x, out),
            }
        }
    }
}

/// A claim on `chunks` pieces of work that the caller and any parked helper take one after the other; `done` counts the pieces finished, so the
/// caller can leave as soon as all are, whoever ran them and whether or not a helper ever arrived.
pub(super) struct Claims {
    next: AtomicUsize,
    done: AtomicUsize,
    chunks: usize,
    work: Arc<dyn Fn(usize) + Send + Sync>,
}
impl Claims {
    pub(super) fn run(&self) {
        loop {
            let chunk = self.next.fetch_add(1, Ordering::Relaxed);
            if chunk >= self.chunks {
                return;
            }
            (self.work)(chunk);
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

/// The work of one chunk, by its number.
type Work = Arc<dyn Fn(usize) + Send + Sync>;

/// Two phases of chunks for one wake of the helpers: they take the chunks of the first, wait (a few microseconds, while the caller makes what
/// the second needs from the first) and take the chunks of the second. A helper that arrives late takes whatever is left of either; one that
/// arrives after the end does nothing. Every chunk is independent of who runs it, so the result does not depend on who ran what.
pub(super) struct Phases {
    first: Claims,
    second: Claims,
    /// Set by the caller when the second phase can start.
    ready: std::sync::atomic::AtomicBool,
    /// Set by the caller when it has left, so that no helper waits for a phase that will not come.
    over: std::sync::atomic::AtomicBool,
    /// Whether a thread that waits gives its core up after `WAIT_SPINS` looks (the plan's `1wake-yield`).
    yielding: bool,
}
/// How long a thread that waits for another spins before it may give its core up: about 20 microseconds of `pause`.
const WAIT_SPINS: u32 = 1000;
/// Waits until `done()`: only spinning, or, when `yielding`, spinning for `WAIT_SPINS` looks and then letting other threads have the core between looks.
fn wait_for(yielding: bool, mut done: impl FnMut() -> bool) {
    let mut spins = 0u32;
    while !done() {
        if yielding && spins >= WAIT_SPINS {
            std::thread::yield_now();
        } else {
            spins = spins.saturating_add(1);
            std::hint::spin_loop();
        }
    }
}
impl Phases {
    fn new(chunks: (usize, usize), work: (Work, Work), yielding: bool) -> Self {
        let claims = |chunks, work| Claims {
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            chunks,
            work,
        };
        Self {
            first: claims(chunks.0, work.0),
            second: claims(chunks.1, work.1),
            ready: std::sync::atomic::AtomicBool::new(false),
            over: std::sync::atomic::AtomicBool::new(false),
            yielding,
        }
    }
    /// A helper's part: the chunks of the first phase, then those of the second once the caller says they can start.
    pub(super) fn help(&self) {
        self.first.run();
        let mut spins = 0u32;
        while !self.ready.load(Ordering::Acquire) {
            if self.over.load(Ordering::Acquire) {
                return;
            }
            if self.yielding && spins >= WAIT_SPINS {
                std::thread::yield_now();
            } else {
                spins = spins.saturating_add(1);
                std::hint::spin_loop();
            }
        }
        self.second.run();
    }
}

/// Runs the two phases `first` (`chunks.0` chunks) and `second` (`chunks.1`) on the caller and up to `threads - 1` helpers woken once. `between`
/// runs on the caller when every chunk of the first phase is done and before any chunk of the second starts.
fn parallel_phases(
    threads: usize,
    chunks: (usize, usize),
    work: (Work, Work),
    between: impl FnOnce(),
    yielding: bool,
) {
    let phases = Arc::new(Phases::new(chunks, work, yielding));
    // Leaving by any road, a panic included, tells the helpers there is nothing more to wait for.
    struct Over<'a>(&'a Phases);
    impl Drop for Over<'_> {
        fn drop(&mut self) {
            self.0.over.store(true, Ordering::Release);
        }
    }
    let _over = Over(&phases);
    if threads > 1 {
        for index in 0..(threads - 1).min(MAX_THREADS - 1) {
            if let Some(sender) = helper(index) {
                let _ = sender.send(Task::Phases(Arc::clone(&phases)));
            }
        }
    }
    phases.first.run();
    wait_for(yielding, || {
        phases.first.done.load(Ordering::Acquire) >= chunks.0
    });
    between();
    phases.ready.store(true, Ordering::Release);
    phases.second.run();
    wait_for(yielding, || {
        phases.second.done.load(Ordering::Acquire) >= chunks.1
    });
}

/// Runs `work(0..chunks)` on the caller and up to `threads - 1` parked helpers. Every piece is independent, so the result does not depend on who ran it.
fn parallel_chunks(threads: usize, chunks: usize, work: Arc<dyn Fn(usize) + Send + Sync>) {
    let claims = Arc::new(Claims {
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        chunks,
        work,
    });
    let helpers = threads.clamp(1, MAX_THREADS) - 1;
    for i in 0..helpers.min(chunks.saturating_sub(1)) {
        if let Some(sender) = helper(i) {
            let _ = sender.send(Task::Claims(Arc::clone(&claims)));
        }
    }
    claims.run();
    while claims.done.load(Ordering::Acquire) < chunks {
        std::hint::spin_loop();
    }
}

/// Rows per piece of the low-bit expert: 64 rows of a 2,048-wide matrix are 72 KB of codes at 4 bits, a few microseconds.
const LOWBIT_ROWS: usize = 64;

/// One dense matrix of BF16 words as a low-bit copy, and its product with one vector on the kernels of the experts (ADR 0098: the attention matrices of
/// Qwen3, which every token reads whole). A development measurement of what such a copy costs in precision and in time; the engine does not use it.
pub struct LowBitMatrix {
    copy: LowBit,
}
impl std::fmt::Debug for LowBitMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LowBitMatrix")
            .field("rows", &self.copy.rows)
            .field("cols", &self.copy.cols)
            .field("bits", &self.copy.bits)
            .finish()
    }
}
impl LowBitMatrix {
    /// The copy of `rows x cols` words at `bits` (2 to 5) with `fit`; `cols` is a multiple of 32.
    pub fn from_words(
        bits: u8,
        fit: LowBitFit,
        rows: usize,
        cols: usize,
        words: &[u16],
    ) -> Result<Self> {
        if !(2..=5).contains(&bits) {
            return Err(EngineError::InvalidConfig(
                "the bits of a low-bit matrix are 2 to 5",
            ));
        }
        if rows == 0 || !LowBit::eligible(cols) {
            return Err(EngineError::InvalidConfig(
                "a low-bit matrix needs rows and a width that is a multiple of 32",
            ));
        }
        if words.len() != rows * cols {
            return Err(EngineError::DimensionMismatch {
                expected: rows * cols,
                actual: words.len(),
            });
        }
        Ok(Self {
            copy: LowBit::from_words_fit(rows, cols, bits, fit, words),
        })
    }
    pub fn rows(&self) -> usize {
        self.copy.rows
    }
    pub fn cols(&self) -> usize {
        self.copy.cols
    }
    /// The bytes the copy holds (codes and scales).
    pub fn bytes(&self) -> usize {
        self.copy.bytes()
    }
    /// The weights the copy stands for, row by row, as F32.
    pub fn dequantized(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.copy.rows * self.copy.cols);
        for n in 0..self.copy.rows {
            for col in 0..self.copy.cols {
                out.push(self.copy.weight(n, col));
            }
        }
        out
    }
    /// The product with one vector on `threads` threads, with the default kernel of the low-bit experts (the input is quantized to 16 bits as theirs is).
    pub fn project(self: &Arc<Self>, input: &[f32], threads: usize) -> Result<Vec<f32>> {
        if input.len() != self.copy.cols {
            return Err(EngineError::DimensionMismatch {
                expected: self.copy.cols,
                actual: input.len(),
            });
        }
        finite(input, "low-bit matrix input")?;
        let kernel = LowBitPlan::DEFAULT.kernel;
        let simd = Bf16Kernel::Auto.simd();
        let xq = Arc::new(Quantized::of(input, self.copy.bits));
        let out: Arc<Vec<AtomicU32>> =
            Arc::new((0..self.copy.rows).map(|_| AtomicU32::new(0)).collect());
        let work = {
            let (me, xq, out) = (Arc::clone(self), Arc::clone(&xq), Arc::clone(&out));
            move |chunk: usize| {
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.copy.rows);
                let n = rows.len();
                let mut d = [0f32; LOWBIT_ROWS];
                dot_rows_with(kernel, &me.copy, rows.clone(), &xq, simd, &mut d[..n]);
                for i in 0..n {
                    out[rows.start + i].store(d[i].to_bits(), Ordering::Relaxed);
                }
            }
        };
        parallel_chunks(
            threads,
            self.copy.rows.div_ceil(LOWBIT_ROWS),
            Arc::new(work),
        );
        Ok(out
            .iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
            .collect())
    }
    /// The product with `tokens` input rows laid out one after the other, on `threads` threads (ADR 0100): the output is `tokens` rows of `rows()` values, each the same
    /// bits as `project` of that row alone. The threads are woken once for all the rows, and each chunk of rows of the copy is read for every token while it is in the cache, so a
    /// pass that verifies several tokens costs one read of the weights, not one for each token.
    pub fn project_tokens(
        self: &Arc<Self>,
        input: &[f32],
        tokens: usize,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let cols = self.copy.cols;
        if tokens == 0 || input.len() != tokens * cols {
            return Err(EngineError::DimensionMismatch {
                expected: tokens * cols,
                actual: input.len(),
            });
        }
        if tokens == 1 {
            return self.project(input, threads);
        }
        finite(input, "low-bit matrix input")?;
        let simd = Bf16Kernel::Auto.simd();
        let rows_all = self.copy.rows;
        let xq: Arc<Vec<Quantized>> = Arc::new(
            input
                .chunks_exact(cols)
                .map(|row| Quantized::of(row, self.copy.bits))
                .collect(),
        );
        let out: Arc<Vec<AtomicU32>> =
            Arc::new((0..tokens * rows_all).map(|_| AtomicU32::new(0)).collect());
        let work = {
            let (me, xq, out) = (Arc::clone(self), Arc::clone(&xq), Arc::clone(&out));
            move |chunk: usize| {
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.copy.rows);
                let n = rows.len();
                let inputs: Vec<&Quantized> = xq.iter().collect();
                let mut d = vec![0f32; inputs.len() * n];
                dot_rows_tokens(&me.copy, rows.clone(), &inputs, simd, &mut d);
                for token in 0..inputs.len() {
                    for i in 0..n {
                        out[token * me.copy.rows + rows.start + i]
                            .store(d[token * n + i].to_bits(), Ordering::Relaxed);
                    }
                }
            }
        };
        parallel_chunks(threads, rows_all.div_ceil(LOWBIT_ROWS), Arc::new(work));
        Ok(out
            .iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
            .collect())
    }
}

/// A whole expert (gate, up, down) at 2 to 4 bits a weight, in the layout of the selection copy (groups of 32 weights, one 16-bit scale, uniform levels), computed
/// from those codes and an input at 16 bits (laboratory, ADR 0097). What it returns is an approximation of the BF16 expert, not its bits; it is the same for any
/// number of threads, because every output value is one independent dot product.
pub struct LowBitExpert {
    setting: LowBitSetting,
    hidden: usize,
    inner: usize,
    gate: LowBit,
    up: LowBit,
    down: LowBit,
}
impl LowBitExpert {
    /// `gate` and `up` are `inner x hidden` words of BF16, `down` is `hidden x inner`; the plain quantizer at `bits` for all three.
    pub fn from_words(
        bits: u8,
        hidden: usize,
        inner: usize,
        gate: &[u16],
        up: &[u16],
        down: &[u16],
    ) -> Result<Self> {
        if !(2..=4).contains(&bits) {
            return Err(EngineError::InvalidConfig(
                "the bits of a low-bit expert are 2 to 4",
            ));
        }
        Self::from_words_with(LowBitSetting::plain(bits), hidden, inner, gate, up, down)
    }
    /// The same with the bits of the down matrix and the fit chosen (the bits 2 to 5).
    pub fn from_words_with(
        setting: LowBitSetting,
        hidden: usize,
        inner: usize,
        gate: &[u16],
        up: &[u16],
        down: &[u16],
    ) -> Result<Self> {
        if !setting.valid() {
            return Err(EngineError::InvalidConfig(
                "the bits of a low-bit expert are 2 to 5",
            ));
        }
        if !(LowBit::eligible(hidden) && LowBit::eligible(inner)) {
            return Err(EngineError::InvalidConfig(
                "a low-bit expert needs widths that are multiples of 32",
            ));
        }
        if gate.len() != inner * hidden
            || up.len() != inner * hidden
            || down.len() != hidden * inner
        {
            return Err(EngineError::InvalidConfig(
                "a low-bit expert's matrices do not match its widths",
            ));
        }
        let (bits, down_bits, fit) = (setting.gate_up, setting.down, setting.fit);
        Ok(Self {
            setting,
            hidden,
            inner,
            gate: LowBit::from_words_fit(inner, hidden, bits, fit, gate),
            up: LowBit::from_words_fit(inner, hidden, bits, fit, up),
            down: LowBit::from_words_fit(hidden, inner, down_bits, fit, down),
        })
    }
    /// The low-bit copy of an expert's three BF16 matrices (the process counts it).
    pub fn from_tensors(
        setting: LowBitSetting,
        gate: &Bf16Tensor,
        up: &Bf16Tensor,
        down: &Bf16Tensor,
    ) -> Result<Self> {
        let expert = Self::from_words_with(
            setting,
            gate.cols,
            gate.rows,
            &gate.bits(),
            &up.bits(),
            &down.bits(),
        )?;
        LOWBIT_EXPERTS.fetch_add(1, Ordering::Relaxed);
        LOWBIT_BYTES.fetch_add(expert.bytes(), Ordering::Relaxed);
        Ok(expert)
    }
    /// The three matrices as the arrays a file keeps (gate, up, down): the codes and the scales, the bits a weight and the shape of each. The widths
    /// are `hidden()` and `inner()`; the fit is not kept, only its result.
    pub fn to_parts(&self) -> [LowBitPart<'_>; 3] {
        fn part(m: &LowBit) -> LowBitPart<'_> {
            LowBitPart {
                bits: m.bits,
                rows: m.rows,
                cols: m.cols,
                codes: &m.codes,
                scales: &m.scales,
            }
        }
        [part(&self.gate), part(&self.up), part(&self.down)]
    }
    /// The expert a file kept (the inverse of `to_parts`): every length, shape and bit count is checked against the widths and the setting, and no scale
    /// may be a NaN or an infinity. The file's own digest is the caller's to check; this is the structure. The process counts the expert like a built one.
    pub fn from_parts(
        setting: LowBitSetting,
        hidden: usize,
        inner: usize,
        parts: [LowBitPartOwned; 3],
    ) -> Result<Self> {
        let bad = |why: &'static str| Err(EngineError::InvalidConfig(why));
        if !setting.valid() {
            return bad("the bits of a low-bit expert are 2 to 5");
        }
        if !(LowBit::eligible(hidden) && LowBit::eligible(inner)) {
            return bad("a low-bit expert needs widths that are multiples of 32");
        }
        let want = [
            (setting.gate_up, inner, hidden),
            (setting.gate_up, inner, hidden),
            (setting.down, hidden, inner),
        ];
        let mut matrices = Vec::with_capacity(3);
        for (part, (bits, rows, cols)) in parts.into_iter().zip(want) {
            if part.bits != bits || part.rows != rows || part.cols != cols {
                return bad("a stored low-bit matrix does not match its setting and widths");
            }
            let (sets, stride) = geometry(cols, bits);
            if part.codes.len() != rows * sets * 32 || part.scales.len() != rows * stride {
                return bad("a stored low-bit matrix has the wrong number of codes or scales");
            }
            // A scale is a BF16 word: its exponent bits must not all be set (NaN, infinity).
            if part.scales.iter().any(|s| s & 0x7f80 == 0x7f80) {
                return bad("a stored low-bit scale is not finite");
            }
            matrices.push(LowBit {
                bits,
                rows,
                cols,
                sets,
                stride,
                codes: part.codes,
                scales: part.scales,
            });
        }
        let [gate, up, down]: [LowBit; 3] = matrices
            .try_into()
            .map_err(|_| EngineError::InvalidConfig("three matrices"))?;
        let expert = Self {
            setting,
            hidden,
            inner,
            gate,
            up,
            down,
        };
        LOWBIT_EXPERTS.fetch_add(1, Ordering::Relaxed);
        LOWBIT_BYTES.fetch_add(expert.bytes(), Ordering::Relaxed);
        Ok(expert)
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn inner(&self) -> usize {
        self.inner
    }
    /// The bytes a copy of an expert of these widths takes (codes and scales, with their padding), without building it; 0 for widths a copy cannot have.
    pub fn estimated_bytes(setting: LowBitSetting, hidden: usize, inner: usize) -> usize {
        if !(setting.valid() && LowBit::eligible(hidden) && LowBit::eligible(inner)) {
            return 0;
        }
        let matrix = |rows: usize, cols: usize, bits: u8| {
            let (sets, stride) = geometry(cols, bits);
            2 * (rows * sets * 32 + rows * stride)
        };
        2 * matrix(inner, hidden, setting.gate_up) + matrix(hidden, inner, setting.down)
    }
    /// The bits a weight of the gate and up matrices.
    pub fn bits(&self) -> u8 {
        self.setting.gate_up
    }
    pub fn setting(&self) -> LowBitSetting {
        self.setting
    }
    /// Bytes the three matrices take (codes and scales, with their padding).
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
    /// Bytes a weight, with the scales and the padding.
    pub fn bits_per_weight(&self) -> f64 {
        8. * self.bytes() as f64 / (3 * self.hidden * self.inner) as f64
    }
    /// One token through the expert on `threads` threads (the caller and parked helpers), by the SIMD kernel when the CPU has AVX2 and FMA.
    pub fn execute_threads(
        self: &Arc<Self>,
        input: &[f32],
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if input.len() != self.hidden {
            return Err(EngineError::DimensionMismatch {
                expected: self.hidden,
                actual: input.len(),
            });
        }
        finite(input, "low-bit expert input")?;
        Ok(self.run(input, kernel.simd(), threads))
    }
    /// The same computation on one thread by the scalar reference of the dot product (a test of the kernel).
    pub fn execute_reference(self: &Arc<Self>, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != self.hidden {
            return Err(EngineError::DimensionMismatch {
                expected: self.hidden,
                actual: input.len(),
            });
        }
        finite(input, "low-bit expert input")?;
        Ok(self.run(input, false, 1))
    }
    fn run(self: &Arc<Self>, input: &[f32], simd: bool, threads: usize) -> Vec<f32> {
        self.run_with(input, simd, threads, lowbit_plan())
    }
    /// One token through the expert on `threads` threads with the kernel and the wakes of `plan`. Every plan gives the same bits.
    fn run_with(
        self: &Arc<Self>,
        input: &[f32],
        simd: bool,
        threads: usize,
        plan: LowBitPlan,
    ) -> Vec<f32> {
        LOWBIT_CALLS.fetch_add(1, Ordering::Relaxed);
        let kernel = plan.kernel;
        let xq = Arc::new(Quantized::of(input, self.setting.gate_up));
        let activated: Arc<Vec<AtomicU32>> =
            Arc::new((0..self.inner).map(|_| AtomicU32::new(0)).collect());
        let first = {
            let (me, xq, activated) = (Arc::clone(self), Arc::clone(&xq), Arc::clone(&activated));
            move |chunk: usize| {
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.inner);
                let n = rows.len();
                let (mut g, mut u) = ([0f32; LOWBIT_ROWS], [0f32; LOWBIT_ROWS]);
                dot_rows_with(kernel, &me.gate, rows.clone(), &xq, simd, &mut g[..n]);
                dot_rows_with(kernel, &me.up, rows.clone(), &xq, simd, &mut u[..n]);
                for i in 0..n {
                    activated[rows.start + i].store(
                        Bf16GatedExpert::silu_gate(g[i], u[i]).to_bits(),
                        Ordering::Relaxed,
                    );
                }
            }
        };
        // The hidden activation, quantized, which the second phase reads: made by the caller between the phases.
        let hq: Arc<std::sync::OnceLock<Quantized>> = Arc::new(std::sync::OnceLock::new());
        let make_hidden = {
            let (me, activated, hq) = (Arc::clone(self), Arc::clone(&activated), Arc::clone(&hq));
            move || {
                let hidden: Vec<f32> = activated
                    .iter()
                    .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
                    .collect();
                let _ = hq.set(Quantized::of(&hidden, me.setting.down));
            }
        };
        let out: Arc<Vec<AtomicU32>> =
            Arc::new((0..self.hidden).map(|_| AtomicU32::new(0)).collect());
        let second = {
            let (me, out, hq) = (Arc::clone(self), Arc::clone(&out), Arc::clone(&hq));
            move |chunk: usize| {
                let hq = hq
                    .get()
                    .expect("the hidden activation is made before the second phase");
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.hidden);
                let n = rows.len();
                let mut d = [0f32; LOWBIT_ROWS];
                dot_rows_with(kernel, &me.down, rows.clone(), hq, simd, &mut d[..n]);
                for i in 0..n {
                    out[rows.start + i].store(d[i].to_bits(), Ordering::Relaxed);
                }
            }
        };
        let chunks = (
            self.inner.div_ceil(LOWBIT_ROWS),
            self.hidden.div_ceil(LOWBIT_ROWS),
        );
        if plan.one_wake && threads > 1 {
            parallel_phases(
                threads,
                chunks,
                (Arc::new(first), Arc::new(second)),
                make_hidden,
                plan.yielding,
            );
        } else {
            parallel_chunks(threads, chunks.0, Arc::new(first));
            make_hidden();
            parallel_chunks(threads, chunks.1, Arc::new(second));
        }
        out.iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
            .collect()
    }
    /// `tokens` inputs laid out one after the other through the expert, on `threads` threads (ADR 0100): `tokens` rows of `hidden()` values, each the bits of `execute_threads` of
    /// that input alone. The codes of a row of each matrix are unpacked once for up to four tokens, not once for each, and the helpers are woken once for each phase for all the tokens.
    pub fn execute_tokens_threads(
        self: &Arc<Self>,
        inputs: &[f32],
        tokens: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if tokens == 0 || inputs.len() != tokens * self.hidden {
            return Err(EngineError::DimensionMismatch {
                expected: tokens * self.hidden,
                actual: inputs.len(),
            });
        }
        if tokens == 1 {
            return self.execute_threads(inputs, kernel, threads);
        }
        finite(inputs, "low-bit expert input")?;
        Ok(self.run_tokens(inputs, tokens, kernel.simd(), threads))
    }
    fn run_tokens(
        self: &Arc<Self>,
        inputs: &[f32],
        tokens: usize,
        simd: bool,
        threads: usize,
    ) -> Vec<f32> {
        LOWBIT_CALLS.fetch_add(tokens as u64, Ordering::Relaxed);
        let (hidden, inner) = (self.hidden, self.inner);
        let xq: Arc<Vec<Quantized>> = Arc::new(
            inputs
                .chunks_exact(hidden)
                .map(|row| Quantized::of(row, self.setting.gate_up))
                .collect(),
        );
        // The activation of each token, `[token][inner]`.
        let activated: Arc<Vec<AtomicU32>> =
            Arc::new((0..tokens * inner).map(|_| AtomicU32::new(0)).collect());
        let first = {
            let (me, xq, activated) = (Arc::clone(self), Arc::clone(&xq), Arc::clone(&activated));
            move |chunk: usize| {
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.inner);
                let n = rows.len();
                let inputs: Vec<&Quantized> = xq.iter().collect();
                let (mut g, mut u) = (vec![0f32; tokens * n], vec![0f32; tokens * n]);
                dot_rows_tokens(&me.gate, rows.clone(), &inputs, simd, &mut g);
                dot_rows_tokens(&me.up, rows.clone(), &inputs, simd, &mut u);
                for token in 0..tokens {
                    for i in 0..n {
                        activated[token * me.inner + rows.start + i].store(
                            Bf16GatedExpert::silu_gate(g[token * n + i], u[token * n + i])
                                .to_bits(),
                            Ordering::Relaxed,
                        );
                    }
                }
            }
        };
        // The hidden activation of each token, quantized, which the second phase reads: made by the caller between the phases.
        let hq: Arc<std::sync::OnceLock<Vec<Quantized>>> = Arc::new(std::sync::OnceLock::new());
        let make_hidden = {
            let (me, activated, hq) = (Arc::clone(self), Arc::clone(&activated), Arc::clone(&hq));
            move || {
                let all: Vec<f32> = activated
                    .iter()
                    .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
                    .collect();
                let _ = hq.set(
                    all.chunks_exact(me.inner)
                        .map(|row| Quantized::of(row, me.setting.down))
                        .collect(),
                );
            }
        };
        // The result of each token, `[token][hidden]`.
        let out: Arc<Vec<AtomicU32>> =
            Arc::new((0..tokens * hidden).map(|_| AtomicU32::new(0)).collect());
        let second = {
            let (me, out, hq) = (Arc::clone(self), Arc::clone(&out), Arc::clone(&hq));
            move |chunk: usize| {
                let hq = hq
                    .get()
                    .expect("the hidden activation is made before the second phase");
                let rows = chunk * LOWBIT_ROWS..((chunk + 1) * LOWBIT_ROWS).min(me.hidden);
                let n = rows.len();
                let inputs: Vec<&Quantized> = hq.iter().collect();
                let mut d = vec![0f32; tokens * n];
                dot_rows_tokens(&me.down, rows.clone(), &inputs, simd, &mut d);
                for token in 0..tokens {
                    for i in 0..n {
                        out[token * me.hidden + rows.start + i]
                            .store(d[token * n + i].to_bits(), Ordering::Relaxed);
                    }
                }
            }
        };
        let chunks = (inner.div_ceil(LOWBIT_ROWS), hidden.div_ceil(LOWBIT_ROWS));
        let plan = lowbit_plan();
        if plan.one_wake && threads > 1 {
            parallel_phases(
                threads,
                chunks,
                (Arc::new(first), Arc::new(second)),
                make_hidden,
                plan.yielding,
            );
        } else {
            parallel_chunks(threads, chunks.0, Arc::new(first));
            make_hidden();
            parallel_chunks(threads, chunks.1, Arc::new(second));
        }
        out.iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
            .collect()
    }
    /// The same as `execute_threads` with the plan chosen (the bench compares them).
    pub fn execute_with_plan(
        self: &Arc<Self>,
        input: &[f32],
        kernel: Bf16Kernel,
        threads: usize,
        plan: LowBitPlan,
    ) -> Result<Vec<f32>> {
        if input.len() != self.hidden {
            return Err(EngineError::DimensionMismatch {
                expected: self.hidden,
                actual: input.len(),
            });
        }
        finite(input, "low-bit expert input")?;
        Ok(self.run_with(input, kernel.simd(), threads, plan))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
        fn normal(&mut self) -> f32 {
            (-2. * self.unit().ln()).sqrt() * (std::f32::consts::TAU * self.unit()).cos()
        }
    }
    fn to_bf16(value: f32) -> u16 {
        bf16_round(value)
    }
    /// Normal weights with a spread that differs from one row to the next.
    fn words(rows: usize, cols: usize, seed: u64, decay: bool) -> Vec<u16> {
        let mut rng = Rng(seed);
        (0..rows * cols)
            .map(|i| {
                let scale = if decay {
                    0.02 * 0.5f32.powi(((i / cols) % 8) as i32)
                } else {
                    0.02
                };
                to_bf16(scale * rng.normal())
            })
            .collect()
    }
    fn inputs(count: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..count).map(|_| rng.normal()).collect()
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }
    fn simd() -> bool {
        Bf16Kernel::Auto.simd()
    }

    /// The three matrices of an expert (`inner x hidden`, `inner x hidden`, `hidden x inner`) and the f32 output of the dense expert from the same words.
    fn dense_expert(
        hidden: usize,
        inner: usize,
        gate: &[u16],
        up: &[u16],
        down: &[u16],
        x: &[f32],
    ) -> Vec<f32> {
        let h: Vec<f32> = (0..inner)
            .map(|r| {
                let g: f32 = (0..hidden)
                    .map(|c| widen(gate[r * hidden + c]) * x[c])
                    .sum();
                let u: f32 = (0..hidden).map(|c| widen(up[r * hidden + c]) * x[c]).sum();
                Bf16GatedExpert::silu_gate(g, u)
            })
            .collect();
        (0..hidden)
            .map(|r| (0..inner).map(|c| widen(down[r * inner + c]) * h[c]).sum())
            .collect()
    }
    fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
        let num: f64 = got
            .iter()
            .zip(want)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum();
        let den: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
        (num / den).sqrt()
    }

    #[test]
    fn the_copy_as_the_only_form_gives_the_same_bits_in_less_memory_and_refuses_the_selection() {
        let (hidden, inner) = (256usize, 128usize);
        let (g, u, d) = (
            words(inner, hidden, 41, false),
            words(inner, hidden, 42, false),
            words(hidden, inner, 43, false),
        );
        let build = || {
            let t = |rows, cols, w: &Vec<u16>| {
                Bf16Tensor::new(rows, cols, w.clone(), usize::MAX).unwrap()
            };
            Bf16GatedExpert::new(
                t(inner, hidden, &g),
                t(inner, hidden, &u),
                t(hidden, inner, &d),
                usize::MAX,
            )
        };
        set_lowbit_setting_for_this_thread(Some(LowBitSetting::parse("4/5").unwrap()));
        set_lowbit_only_for_this_thread(false);
        let both = build().unwrap();
        set_lowbit_only_for_this_thread(true);
        let only = build().unwrap();
        // The selection of neurons and the copy as the only form exclude each other.
        set_for_this_thread(Some(Setting::new(4, 55).unwrap()));
        let refused = build();
        clear_for_this_thread();
        // The copy as the only form is what a low-bit expert is by default.
        clear_lowbit_only_for_this_thread();
        let by_default = build().unwrap();
        clear_lowbit_for_this_thread();
        assert!(refused.is_err());
        assert!(by_default.copy_only());
        assert!(!both.copy_only() && only.copy_only());
        // Shapes and logical payload stay; what is in memory is the copy, far below the BF16 matrices.
        assert_eq!(only.input_size(), both.input_size());
        assert_eq!(only.payload_bytes().unwrap(), both.payload_bytes().unwrap());
        let (og, ou, od) = only.matrices();
        assert_eq!(
            (
                og.rows(),
                og.cols(),
                ou.rows(),
                ou.cols(),
                od.rows(),
                od.cols()
            ),
            (inner, hidden, inner, hidden, hidden, inner)
        );
        assert_eq!(
            og.resident_bytes() + ou.resident_bytes() + od.resident_bytes(),
            0
        );
        let copy_bytes = only.lowbit.as_ref().unwrap().bytes();
        assert_eq!(only.resident_bytes().unwrap(), copy_bytes);
        assert!(
            copy_bytes * 100 < both.resident_bytes().unwrap() * 60,
            "{copy_bytes} against {}",
            both.resident_bytes().unwrap()
        );
        // The same bits as the copy next to the BF16 weights, for any number of threads and for several tokens.
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let x = inputs(hidden, 44);
        for threads in 1..=4 {
            let a = both
                .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, threads)
                .unwrap();
            let b = only
                .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, threads)
                .unwrap();
            assert_eq!(raw(&a), raw(&b), "{threads} threads");
        }
        let y = inputs(3 * hidden, 45);
        let a = both
            .execute_tokens(&y, 3, usize::MAX, Bf16Kernel::Auto)
            .unwrap();
        let b = only
            .execute_tokens(&y, 3, usize::MAX, Bf16Kernel::Auto)
            .unwrap();
        assert_eq!(raw(&a), raw(&b));
    }

    #[test]
    fn a_copy_kept_in_arrays_and_read_back_is_the_same_expert_and_a_damaged_one_is_refused() {
        let (hidden, inner) = (256usize, 128usize);
        let (g, u, d) = (
            words(inner, hidden, 51, false),
            words(inner, hidden, 52, false),
            words(hidden, inner, 53, false),
        );
        let setting = LowBitSetting::parse("4/5").unwrap();
        let built =
            Arc::new(LowBitExpert::from_words_with(setting, hidden, inner, &g, &u, &d).unwrap());
        let owned = |built: &LowBitExpert| {
            built.to_parts().map(|p| LowBitPartOwned {
                bits: p.bits,
                rows: p.rows,
                cols: p.cols,
                codes: p.codes.to_vec(),
                scales: p.scales.to_vec(),
            })
        };
        let read =
            Arc::new(LowBitExpert::from_parts(setting, hidden, inner, owned(&built)).unwrap());
        assert_eq!(read.bytes(), built.bytes());
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let x = inputs(hidden, 54);
        for threads in 1..=4 {
            let a = built
                .execute_threads(&x, Bf16Kernel::Auto, threads)
                .unwrap();
            let b = read.execute_threads(&x, Bf16Kernel::Auto, threads).unwrap();
            assert_eq!(raw(&a), raw(&b), "{threads} threads");
        }
        // An expert made of the shipped copy alone: shapes and the logical payload of the BF16 one, the bytes of the copy, the same bits.
        let shipped = Bf16GatedExpert::from_copy(Arc::clone(&read), usize::MAX).unwrap();
        assert!(shipped.copy_only());
        assert_eq!(shipped.payload_bytes().unwrap(), 3 * hidden * inner * 2);
        assert_eq!(shipped.resident_bytes().unwrap(), built.bytes());
        assert_eq!(shipped.input_size(), hidden);
        let c = shipped
            .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, 3)
            .unwrap();
        assert_eq!(
            raw(&c),
            raw(&built.execute_threads(&x, Bf16Kernel::Auto, 3).unwrap())
        );
        assert!(Bf16GatedExpert::from_copy(read, 3 * hidden * inner * 2 - 1).is_err());
        // Damage: another setting, a shape, a missing code, a scale that is not finite, a width that is not a multiple of 32.
        let mut parts = owned(&built);
        assert!(
            LowBitExpert::from_parts(
                LowBitSetting::parse("4/4").unwrap(),
                hidden,
                inner,
                owned(&built)
            )
            .is_err()
        );
        parts[0].rows += 1;
        assert!(LowBitExpert::from_parts(setting, hidden, inner, parts).is_err());
        let mut parts = owned(&built);
        parts[1].codes.pop();
        assert!(LowBitExpert::from_parts(setting, hidden, inner, parts).is_err());
        let mut parts = owned(&built);
        parts[2].scales[3] = 0x7f80;
        assert!(LowBitExpert::from_parts(setting, hidden, inner, parts).is_err());
        assert!(LowBitExpert::from_parts(setting, hidden + 1, inner, owned(&built)).is_err());
    }

    #[test]
    fn an_expert_built_with_the_low_bit_setting_is_computed_from_its_copy() {
        let (hidden, inner) = (256usize, 128usize);
        let (g, u, d) = (
            words(inner, hidden, 31, false),
            words(inner, hidden, 32, false),
            words(hidden, inner, 33, false),
        );
        let build = || {
            let t = |rows, cols, w: &Vec<u16>| {
                Bf16Tensor::new(rows, cols, w.clone(), usize::MAX).unwrap()
            };
            Bf16GatedExpert::new(
                t(inner, hidden, &g),
                t(inner, hidden, &u),
                t(hidden, inner, &d),
                usize::MAX,
            )
            .unwrap()
        };
        clear_lowbit_for_this_thread();
        let dense = build();
        assert_eq!(dense.lowbit_bits(), None);
        set_lowbit_for_this_thread(Some(4));
        let (before, _, calls) = (lowbit_counts().0, 0, lowbit_counts().2);
        let low = build();
        clear_lowbit_for_this_thread();
        assert_eq!(low.lowbit_bits(), Some(4));
        assert!(lowbit_counts().0 > before, "the expert is counted");
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let x = inputs(hidden, 34);
        let exact = dense
            .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, 1)
            .unwrap();
        let approx = low
            .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, 1)
            .unwrap();
        let error = relative_rms(&approx, &exact);
        assert!(
            error > 1e-3 && error < 0.3,
            "{error}: an approximation, not the same bits and not far off"
        );
        for threads in 2..=4 {
            let many = low
                .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, threads)
                .unwrap();
            assert_eq!(raw(&approx), raw(&many), "{threads} threads");
        }
        // Several tokens at once are the tokens one by one.
        let y = inputs(hidden, 35);
        let both: Vec<f32> = x.iter().chain(&y).copied().collect();
        let together = low
            .execute_tokens_threads(&both, 2, usize::MAX, Bf16Kernel::Auto, 2)
            .unwrap();
        let second = low
            .execute_threads(&y, usize::MAX, Bf16Kernel::Auto, 1)
            .unwrap();
        assert_eq!(raw(&together[..hidden]), raw(&approx));
        assert_eq!(raw(&together[hidden..]), raw(&second));
        assert!(lowbit_counts().2 > calls, "the calls are counted");
        // An expert built after the setting is cleared is BF16 again.
        assert_eq!(build().lowbit_bits(), None);
    }

    #[test]
    fn a_low_bit_expert_is_the_same_for_any_thread_count_and_the_error_falls_with_the_bits() {
        let (hidden, inner) = (256usize, 160usize);
        let gate = words(inner, hidden, 21, false);
        let up = words(inner, hidden, 22, false);
        let down = words(hidden, inner, 23, false);
        let x = inputs(hidden, 24);
        let dense = dense_expert(hidden, inner, &gate, &up, &down, &x);
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let mut errors = Vec::new();
        for bits in [2u8, 3, 4] {
            let expert =
                Arc::new(LowBitExpert::from_words(bits, hidden, inner, &gate, &up, &down).unwrap());
            // Whole sets of groups and whole vectors of scales make a small matrix take more than its bits; at the width of a real expert it is within a bit.
            assert!(expert.bits_per_weight() > f64::from(bits));
            let one = expert.execute_threads(&x, Bf16Kernel::Auto, 1).unwrap();
            for threads in 2..=4 {
                let many = expert
                    .execute_threads(&x, Bf16Kernel::Auto, threads)
                    .unwrap();
                assert_eq!(raw(&one), raw(&many), "{bits} bits, {threads} threads");
            }
            // The scalar reference and the SIMD kernel add the same products in another order: close, not equal.
            let reference = expert.execute_reference(&x).unwrap();
            assert!(
                relative_rms(&one, &reference) < 1e-3,
                "{bits} bits: kernel against reference"
            );
            errors.push(relative_rms(&one, &dense));
        }
        assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
        assert!(errors[2] < 0.2, "{errors:?}");
        assert!(LowBitExpert::from_words(5, hidden, inner, &gate, &up, &down).is_err());
        assert!(LowBitExpert::from_words(1, hidden, inner, &gate, &up, &down).is_err());
        assert!(LowBitExpert::from_words(3, 100, inner, &gate, &up, &down).is_err());
        assert!(LowBitExpert::from_words(3, hidden, inner, &gate[1..], &up, &down).is_err());
        let expert =
            Arc::new(LowBitExpert::from_words(3, hidden, inner, &gate, &up, &down).unwrap());
        assert!(
            expert
                .execute_threads(&x[1..], Bf16Kernel::Auto, 1)
                .is_err()
        );
    }

    #[test]
    fn a_low_bit_setting_reads_and_writes_the_same_text_and_refuses_the_rest() {
        for (text, gate_up, down, fit) in [
            ("4", 4, 4, LowBitFit::Largest),
            ("5", 5, 5, LowBitFit::Largest),
            ("4:sq", 4, 4, LowBitFit::Squares),
            ("3/4:sq", 3, 4, LowBitFit::Squares),
            ("4/3", 4, 3, LowBitFit::Largest),
        ] {
            let s = LowBitSetting::parse(text).unwrap();
            assert_eq!((s.gate_up, s.down, s.fit), (gate_up, down, fit), "{text}");
            assert_eq!(s.text(), text);
            assert_eq!(
                LowBitSetting::decode(LowBitSetting::encode(Some(s))),
                Some(s)
            );
        }
        // "4/4" says the same as "4" and is written "4".
        assert_eq!(LowBitSetting::parse("4/4:sq").unwrap().text(), "4:sq");
        assert_eq!(LowBitSetting::decode(LowBitSetting::encode(None)), None);
        for bad in [
            "", "1", "6", "10", "4:", "4:mse", "3/", "/4", "3/4/5", "x", "4 ", "-4",
        ] {
            assert!(LowBitSetting::parse(bad).is_err(), "{bad:?}");
        }
        // The thread's setting wins and reads back whole.
        let s = LowBitSetting::parse("3/5:sq").unwrap();
        set_lowbit_setting_for_this_thread(Some(s));
        assert_eq!((lowbit_setting(), lowbit()), (Some(s), Some(3)));
        set_lowbit_for_this_thread(Some(4));
        assert_eq!(lowbit_setting(), Some(LowBitSetting::plain(4)));
        clear_lowbit_for_this_thread();
        assert_eq!(lowbit_setting(), None);
    }

    /// Weights with a heavy tail (a Laplace spread) and a few large ones, of the kind a trained matrix has more of than a Gaussian one.
    fn tailed(rows: usize, cols: usize, seed: u64) -> Vec<u16> {
        let mut rng = Rng(seed);
        (0..rows * cols)
            .map(|_| {
                let magnitude = -rng.unit().ln() * 0.02;
                let sign = if rng.next() & 1 == 0 { 1. } else { -1. };
                let outlier = if rng.next().is_multiple_of(64) {
                    4.
                } else {
                    1.
                };
                to_bf16(sign * magnitude * outlier)
            })
            .collect()
    }

    #[test]
    fn the_squared_error_fit_never_loses_to_the_plain_one_and_reads_back_through_the_same_kernel() {
        for bits in [2u8, 3, 4, 5] {
            for (name, w) in [
                ("normal", words(6, 512, 41 + u64::from(bits), true)),
                ("tailed", tailed(6, 512, 51 + u64::from(bits))),
            ] {
                let (rows, cols) = (6, 512);
                let plain = LowBit::from_words(rows, cols, bits, &w);
                let squares = LowBit::from_words_fit(rows, cols, bits, LowBitFit::Squares, &w);
                // Same layout and bytes.
                assert_eq!(plain.bytes(), squares.bytes());
                let (mut total_plain, mut total_squares) = (0f64, 0f64);
                for n in 0..rows {
                    for g in 0..cols / GROUP {
                        let error = |copy: &LowBit| -> f64 {
                            (0..GROUP)
                                .map(|i| {
                                    let col = g * GROUP + i;
                                    f64::from(copy.weight(n, col) - widen(w[n * cols + col]))
                                        .powi(2)
                                })
                                .sum()
                        };
                        let (p, s) = (error(&plain), error(&squares));
                        assert!(
                            s <= p * 1.0001 + 1e-12,
                            "{bits} bits {name} row {n} group {g}: {s} against {p}"
                        );
                        total_plain += p;
                        total_squares += s;
                    }
                }
                assert!(
                    total_squares < total_plain,
                    "{bits} bits {name}: {total_squares} against {total_plain}"
                );
                if simd() {
                    let x = inputs(cols, 61);
                    let q = Quantized::of(&x, bits);
                    let (mut fast, mut slow) = (vec![0f32; rows], vec![0f32; rows]);
                    dot_rows(&squares, 0..rows, &q, true, &mut fast);
                    dot_rows_reference(&squares, 0..rows, &q, &mut slow);
                    for n in 0..rows {
                        let magnitude: f64 = (0..cols)
                            .map(|c| f64::from(squares.weight(n, c).abs()) * f64::from(x[c].abs()))
                            .sum();
                        assert!(
                            f64::from((fast[n] - slow[n]).abs()) <= 1e-5 * magnitude + 1e-9,
                            "{bits} bits {name} row {n}"
                        );
                    }
                }
            }
        }
        // A group of zeros stays zeros, and one weight alone is read back to within the 16-bit scale.
        let zero = LowBit::from_words_fit(1, 256, 4, LowBitFit::Squares, &[0; 256]);
        assert!((0..256).all(|c| zero.weight(0, c) == 0.));
    }

    #[test]
    fn a_low_bit_expert_with_other_bits_for_the_down_matrix_and_the_squared_fit_is_the_same_for_any_thread_count()
     {
        let (hidden, inner) = (256usize, 160usize);
        let (gate, up, down) = (
            tailed(inner, hidden, 71),
            tailed(inner, hidden, 72),
            tailed(hidden, inner, 73),
        );
        let x = inputs(hidden, 74);
        let dense = dense_expert(hidden, inner, &gate, &up, &down, &x);
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let error = |text: &str| -> (f64, usize) {
            let expert = Arc::new(
                LowBitExpert::from_words_with(
                    LowBitSetting::parse(text).unwrap(),
                    hidden,
                    inner,
                    &gate,
                    &up,
                    &down,
                )
                .unwrap(),
            );
            let one = expert.execute_threads(&x, Bf16Kernel::Auto, 1).unwrap();
            for threads in 2..=4 {
                let many = expert
                    .execute_threads(&x, Bf16Kernel::Auto, threads)
                    .unwrap();
                assert_eq!(raw(&one), raw(&many), "{text}, {threads} threads");
            }
            let reference = expert.execute_reference(&x).unwrap();
            assert!(
                relative_rms(&one, &reference) < 1e-3,
                "{text}: kernel against reference"
            );
            (relative_rms(&one, &dense), expert.bytes())
        };
        let (e4, b4) = error("4");
        let (e4s, b4s) = error("4:sq");
        let (e3s, b3s) = error("3:sq");
        let (e5s, b5s) = error("5:sq");
        let (e34s, b34s) = error("3/4:sq");
        let (e43s, b43s) = error("4/3:sq");
        assert_eq!(b4, b4s, "the same bytes");
        assert!(e4s < e4, "{e4s} against {e4}");
        assert!(e5s < e4s && e4s < e3s, "{e5s} {e4s} {e3s}");
        // Between 3 and 4 bits in the error and, up to the padding of whole sets of groups at this small width (at the width of a real expert
        // 3 bits take 3.9 bits a weight and 4 bits 4.5), in the bytes, whichever matrix gets the fourth bit.
        for (e, b) in [(e34s, b34s), (e43s, b43s)] {
            assert!(e < e3s && e > e4s, "{e} between {e4s} and {e3s}");
            assert!(
                b * 10 <= b4s * 11 && b * 10 >= b3s * 8,
                "{b} against {b3s} and {b4s}"
            );
        }
        assert!(b5s > b4s);
        // The text of the setting is what the expert reports.
        let expert = LowBitExpert::from_words_with(
            LowBitSetting::parse("3/4:sq").unwrap(),
            hidden,
            inner,
            &gate,
            &up,
            &down,
        )
        .unwrap();
        assert_eq!(
            (expert.bits(), expert.setting().text()),
            (3, "3/4:sq".to_string())
        );
    }

    #[test]
    fn every_available_kernel_gives_the_bits_of_the_one_row_kernel() {
        if !simd() {
            return;
        }
        let mut ran = Vec::new();
        for kernel in LowBitKernel::ALL {
            if !kernel.available() {
                continue;
            }
            ran.push(kernel.name());
            for bits in [2u8, 3, 4, 5] {
                for cols in [32usize, 96, 256, 512, 2048] {
                    let rows = 37;
                    let w = tailed(rows, cols, 81 + cols as u64 + u64::from(bits));
                    let copy = LowBit::from_words(rows, cols, bits, &w);
                    let x = inputs(cols, 91 + u64::from(bits));
                    let q = Quantized::of(&x, bits);
                    let (mut one, mut other) = (vec![0f32; rows], vec![0f32; rows]);
                    dot_rows_with(LowBitKernel::OneRow, &copy, 0..rows, &q, true, &mut one);
                    dot_rows_with(kernel, &copy, 0..rows, &q, true, &mut other);
                    assert_eq!(
                        bits_of(&one),
                        bits_of(&other),
                        "{} {bits} bits {cols} cols",
                        kernel.name()
                    );
                    // Any range of rows, even or odd in number, is the same rows.
                    for range in [0..1, 3..4, 5..12, 20..29, 36..37, 0..36] {
                        let mut part = vec![0f32; range.len()];
                        dot_rows_with(kernel, &copy, range.clone(), &q, true, &mut part);
                        assert_eq!(
                            bits_of(&part),
                            bits_of(&one[range.clone()]),
                            "{} {bits} bits {range:?}",
                            kernel.name()
                        );
                    }
                }
            }
        }
        assert!(
            ran.contains(&"one-row") && ran.contains(&"rows2"),
            "{ran:?}"
        );
        assert_eq!(LowBitKernel::parse("vnni2"), Some(LowBitKernel::Vnni2));
        assert_eq!(LowBitKernel::parse("avx2"), None);
        for kernel in LowBitKernel::ALL {
            assert_eq!(LowBitKernel::from_code(kernel.code()), kernel);
        }
    }

    #[test]
    fn a_low_bit_plan_reads_and_writes_the_same_text_and_refuses_the_rest() {
        for kernel in LowBitKernel::ALL {
            for (one_wake, yielding) in [(false, false), (true, false), (true, true)] {
                let plan = LowBitPlan {
                    kernel,
                    one_wake,
                    yielding,
                };
                assert_eq!(LowBitPlan::parse(&plan.text()).unwrap(), plan);
            }
        }
        assert_eq!(LowBitPlan::FIRST.text(), "one-row+2wakes");
        assert_eq!(
            LowBitPlan::parse("rows2+1wake-yield").unwrap(),
            LowBitPlan {
                kernel: LowBitKernel::Rows2,
                one_wake: true,
                yielding: true
            }
        );
        for bad in [
            "",
            "rows2",
            "rows2+",
            "+1wake",
            "rows2+3wakes",
            "rows2+2wakes-yield",
            "rows2+1wake-yield-yield",
            "rows2+1wakeyield",
            "avx2+1wake",
            "rows2+1wake+x",
            "Rows2+1wake",
            " rows2+1wake",
        ] {
            assert!(LowBitPlan::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_low_bit_expert_gives_the_same_bits_for_every_plan_and_thread_count_and_waking_once_never_hangs()
     {
        let (hidden, inner) = (512usize, 256usize);
        let (gate, up, down) = (
            tailed(inner, hidden, 101),
            tailed(inner, hidden, 102),
            tailed(hidden, inner, 103),
        );
        let expert = Arc::new(
            LowBitExpert::from_words_with(
                LowBitSetting::parse("4/5").unwrap(),
                hidden,
                inner,
                &gate,
                &up,
                &down,
            )
            .unwrap(),
        );
        let x = inputs(hidden, 104);
        let first = expert
            .execute_with_plan(&x, Bf16Kernel::Auto, 1, LowBitPlan::FIRST)
            .unwrap();
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for kernel in LowBitKernel::ALL {
            if !kernel.available() {
                continue;
            }
            for (one_wake, yielding) in [(false, false), (true, false), (true, true)] {
                for threads in 1..=4 {
                    let plan = LowBitPlan {
                        kernel,
                        one_wake,
                        yielding,
                    };
                    // Many calls in a row: a helper that is late, or slow to leave the first phase, must neither hang the call nor change a bit.
                    for round in 0..60 {
                        let got = expert
                            .execute_with_plan(&x, Bf16Kernel::Auto, threads, plan)
                            .unwrap();
                        assert_eq!(
                            raw(&got),
                            raw(&first),
                            "{plan:?} {threads} threads round {round}"
                        );
                    }
                }
            }
        }
        // The process-wide plan is what `execute_threads` uses.
        set_lowbit_plan(LowBitPlan {
            kernel: LowBitKernel::Rows2,
            one_wake: true,
            yielding: true,
        });
        assert_eq!(lowbit_plan().text(), "rows2+1wake-yield");
        let by_default = expert.execute_threads(&x, Bf16Kernel::Auto, 3).unwrap();
        set_lowbit_plan(LowBitPlan::DEFAULT);
        assert_eq!(raw(&by_default), raw(&first));
        assert_eq!(lowbit_plan(), LowBitPlan::DEFAULT);
        assert_eq!(LowBitPlan::DEFAULT.text(), "one-row+2wakes");
        assert_eq!(LowBitPlan::DEFAULT, LowBitPlan::FIRST);
    }

    #[test]
    fn a_low_bit_matrix_is_the_product_with_the_weights_its_copy_stands_for_and_the_same_for_any_thread_count()
     {
        // A dense matrix of Qwen3's attention at a smaller size (ADR 0098): 2 x 64 rows, 256 columns.
        let (rows, cols) = (128usize, 256usize);
        let w = words(rows, cols, 81, false);
        for bits in [3u8, 4, 5] {
            let copy = Arc::new(
                LowBitMatrix::from_words(bits, LowBitFit::Largest, rows, cols, &w).unwrap(),
            );
            assert_eq!((copy.rows(), copy.cols()), (rows, cols));
            assert!(
                copy.bytes() < rows * cols * 2 / 2,
                "{bits} bits: {}",
                copy.bytes()
            );
            let back = copy.dequantized();
            assert_eq!(back.len(), rows * cols);
            let x = inputs(cols, 82);
            let reference: Vec<f32> = (0..rows)
                .map(|n| {
                    (0..cols)
                        .map(|c| f64::from(back[n * cols + c]) * f64::from(x[c]))
                        .sum::<f64>() as f32
                })
                .collect();
            let first = copy.project(&x, 1).unwrap();
            // The input is quantized to 16 bits, so the product is the dequantized one up to that.
            let error = relative_rms(&first, &reference);
            assert!(error < 2e-3, "{bits} bits: {error}");
            let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            for threads in 2..=4 {
                assert_eq!(
                    raw(&copy.project(&x, threads).unwrap()),
                    raw(&first),
                    "{bits} bits {threads} threads"
                );
            }
        }
        // Refusals: bits, a width that is not a multiple of 32, a wrong number of words, a wrong input.
        assert!(LowBitMatrix::from_words(1, LowBitFit::Largest, rows, cols, &w).is_err());
        assert!(LowBitMatrix::from_words(6, LowBitFit::Largest, rows, cols, &w).is_err());
        assert!(LowBitMatrix::from_words(4, LowBitFit::Largest, rows, cols + 1, &w).is_err());
        assert!(LowBitMatrix::from_words(4, LowBitFit::Largest, rows + 1, cols, &w).is_err());
        let copy =
            Arc::new(LowBitMatrix::from_words(4, LowBitFit::Largest, rows, cols, &w).unwrap());
        assert!(copy.project(&inputs(cols + 1, 83), 1).is_err());
    }

    #[test]
    fn several_tokens_through_a_low_bit_matrix_are_the_tokens_one_by_one_for_any_thread_count() {
        // The rows of a pass that verifies guessed tokens (ADR 0100): 1, 2, 5 and 16 tokens, a matrix whose rows are not a multiple of the chunk.
        let (rows, cols) = (136usize, 256usize);
        let w = words(rows, cols, 91, false);
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for bits in [3u8, 4, 5] {
            let copy = Arc::new(
                LowBitMatrix::from_words(bits, LowBitFit::Largest, rows, cols, &w).unwrap(),
            );
            for tokens in [1usize, 2, 5, 16] {
                let x: Vec<f32> = (0..tokens)
                    .flat_map(|t| inputs(cols, 92 + t as u64))
                    .collect();
                let alone: Vec<f32> = x
                    .chunks_exact(cols)
                    .flat_map(|row| copy.project(row, 1).unwrap())
                    .collect();
                for threads in 1..=4 {
                    let together = copy.project_tokens(&x, tokens, threads).unwrap();
                    assert_eq!(together.len(), tokens * rows);
                    assert_eq!(
                        raw(&together),
                        raw(&alone),
                        "{bits} bits, {tokens} tokens, {threads} threads"
                    );
                }
            }
            // Refusals: no tokens, a wrong length, a value that is not finite.
            assert!(copy.project_tokens(&[], 0, 1).is_err());
            assert!(copy.project_tokens(&inputs(cols, 1), 2, 1).is_err());
            let mut bad = inputs(cols * 2, 3);
            bad[cols + 5] = f32::NAN;
            assert!(copy.project_tokens(&bad, 2, 2).is_err());
        }
    }

    #[test]
    fn the_tokens_kernel_gives_each_token_the_bits_of_the_one_row_kernel_for_every_width_and_bit_count()
     {
        // The kernel that unpacks a row once for up to four tokens (ADR 0100) against the one-row kernel, for every bit count, widths that fill the sets of codes and
        // widths that leave the last set part empty, and 1 to 9 tokens (blocks of four and a tail).
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for bits in 2u8..=5 {
            for cols in [32usize, 96, 224, 256, 480] {
                let rows = 70usize;
                let w = words(rows, cols, 200 + u64::from(bits), false);
                let copy = LowBit::from_words_fit(rows, cols, bits, LowBitFit::Largest, &w);
                for tokens in 1usize..=9 {
                    let xs: Vec<Quantized> = (0..tokens)
                        .map(|t| Quantized::of(&inputs(cols, 300 + t as u64), bits))
                        .collect();
                    let refs: Vec<&Quantized> = xs.iter().collect();
                    for range in [0..rows, 3..40, 69..70] {
                        let n = range.len();
                        let mut together = vec![0f32; tokens * n];
                        dot_rows_tokens(&copy, range.clone(), &refs, true, &mut together);
                        for (t, x) in xs.iter().enumerate() {
                            let mut alone = vec![0f32; n];
                            dot_rows_with(
                                LowBitKernel::OneRow,
                                &copy,
                                range.clone(),
                                x,
                                true,
                                &mut alone,
                            );
                            assert_eq!(
                                raw(&together[t * n..(t + 1) * n]),
                                raw(&alone),
                                "{bits} bits, {cols} columns, {tokens} tokens, token {t}, rows {range:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A reading, not a test (`cargo test --release -p mesh-engine --lib --features "faer-cpu bf16-cpu" tokens_kernel_reading -- --ignored --nocapture`): the kernel that unpacks a row once
    /// for up to four tokens against the one-row kernel run for each token, on one thread, over the shapes of an owner's share of the heads of Qwen3-30B-A3B (the query rows, 256 x 2048
    /// at 4 bits; the output columns, 2048 x 256 at 5) taken in turn from a bank of 96 copies that no cache holds, the two taking turns so that a drift of the machine reaches both.
    #[test]
    #[ignore]
    fn tokens_kernel_reading() {
        use std::time::Instant;
        let shapes = [(256usize, 2048usize, 4u8), (2048, 256, 5)];
        for (rows, cols, bits) in shapes {
            let w = words(rows, cols, 700, false);
            let bank: Vec<LowBit> = (0..96)
                .map(|_| LowBit::from_words_fit(rows, cols, bits, LowBitFit::Largest, &w))
                .collect();
            println!(
                "\n{rows} x {cols} at {bits} bits, one thread, microseconds a call (median of 150):"
            );
            for tokens in [1usize, 2, 4, 5, 9, 16] {
                let xs: Vec<Quantized> = (0..tokens)
                    .map(|t| Quantized::of(&inputs(cols, 800 + t as u64), bits))
                    .collect();
                let refs: Vec<&Quantized> = xs.iter().collect();
                let (mut together, mut apart) = (Vec::new(), Vec::new());
                let mut out = vec![0f32; tokens * rows];
                let mut one = vec![0f32; rows];
                for round in 0..160 {
                    let copy = &bank[(2 * round) % bank.len()];
                    let clock = Instant::now();
                    dot_rows_tokens(copy, 0..rows, &refs, true, &mut out);
                    std::hint::black_box(&out);
                    let a = clock.elapsed().as_secs_f64() * 1e6;
                    let copy = &bank[(2 * round + 1) % bank.len()];
                    let clock = Instant::now();
                    for x in &xs {
                        dot_rows_with(LowBitKernel::OneRow, copy, 0..rows, x, true, &mut one);
                        std::hint::black_box(&one);
                    }
                    let b = clock.elapsed().as_secs_f64() * 1e6;
                    if round >= 10 {
                        together.push(a);
                        apart.push(b);
                    }
                }
                together.sort_by(f64::total_cmp);
                apart.sort_by(f64::total_cmp);
                let (a, b) = (together[together.len() / 2], apart[apart.len() / 2]);
                println!(
                    "  {tokens:>2} tokens: together {a:>7.1} | one by one {b:>7.1} | together = {:.2}x",
                    a / b
                );
            }
        }
    }

    #[test]
    fn several_tokens_through_a_low_bit_expert_are_the_tokens_one_by_one_for_any_thread_count() {
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (text, hidden, inner) in [
            ("4/5", 256usize, 160usize),
            ("3/4", 224, 96),
            ("2/3", 96, 224),
        ] {
            let setting = LowBitSetting::parse(text).unwrap();
            let (g, u, d) = (
                words(inner, hidden, 401, false),
                words(inner, hidden, 402, false),
                words(hidden, inner, 403, false),
            );
            let expert = Arc::new(
                LowBitExpert::from_words_with(setting, hidden, inner, &g, &u, &d).unwrap(),
            );
            for tokens in 1usize..=9 {
                let x: Vec<f32> = (0..tokens)
                    .flat_map(|t| inputs(hidden, 500 + t as u64))
                    .collect();
                let alone: Vec<f32> = x
                    .chunks_exact(hidden)
                    .flat_map(|row| expert.execute_threads(row, Bf16Kernel::Auto, 1).unwrap())
                    .collect();
                for threads in 1..=4 {
                    let together = expert
                        .execute_tokens_threads(&x, tokens, Bf16Kernel::Auto, threads)
                        .unwrap();
                    assert_eq!(together.len(), tokens * hidden);
                    assert_eq!(
                        raw(&together),
                        raw(&alone),
                        "{text}, {tokens} tokens, {threads} threads"
                    );
                }
            }
            // Refusals: no tokens, a wrong length, a value that is not finite.
            assert!(
                expert
                    .execute_tokens_threads(&[], 0, Bf16Kernel::Auto, 1)
                    .is_err()
            );
            assert!(
                expert
                    .execute_tokens_threads(&inputs(hidden, 1), 2, Bf16Kernel::Auto, 1)
                    .is_err()
            );
            let mut bad = inputs(hidden * 3, 5);
            bad[hidden + 7] = f32::INFINITY;
            assert!(
                expert
                    .execute_tokens_threads(&bad, 3, Bf16Kernel::Auto, 2)
                    .is_err()
            );
        }
    }

    #[test]
    fn a_low_bit_expert_of_qwen3s_widths_is_a_small_approximation_the_same_for_every_plan_and_for_tokens_at_once()
     {
        // Qwen3-30B-A3B (ADR 0098): hidden 2048, expert intermediate 768. Gate and up are 768 x 2048 (64 groups of 32 a row: 16 sets at 4 bits), down is
        // 2048 x 768 (24 groups: 8 sets at 5 bits). OLMoE's experts are 1024 wide and its down matrix has 32 groups (11 sets at 5 bits, the last one part empty).
        let (hidden, inner) = (2048usize, 768usize);
        let (g, u, d) = (
            words(inner, hidden, 61, false),
            words(inner, hidden, 62, false),
            words(hidden, inner, 63, false),
        );
        let setting = LowBitSetting::parse("4/5").unwrap();
        let expert =
            Arc::new(LowBitExpert::from_words_with(setting, hidden, inner, &g, &u, &d).unwrap());
        // The copy of an expert is about a third of the 9.4 MB of its BF16 words (OLMoE's was 0.315).
        let ratio = expert.bytes() as f64 / (3 * hidden * inner * 2) as f64;
        assert!(ratio > 0.28 && ratio < 0.36, "{ratio}");
        // An approximation of the BF16 expert: not its bits, and not far off.
        let t =
            |rows, cols, w: &Vec<u16>| Bf16Tensor::new(rows, cols, w.clone(), usize::MAX).unwrap();
        let dense = Bf16GatedExpert::new(
            t(inner, hidden, &g),
            t(inner, hidden, &u),
            t(hidden, inner, &d),
            usize::MAX,
        )
        .unwrap();
        let x = inputs(hidden, 64);
        let exact = dense
            .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, 1)
            .unwrap();
        let first = expert
            .execute_with_plan(&x, Bf16Kernel::Auto, 1, LowBitPlan::FIRST)
            .unwrap();
        let error = relative_rms(&first, &exact);
        assert!(error > 1e-3 && error < 0.2, "{error}");
        let raw = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        // Every kernel, every wake and every thread count give the same bits.
        for kernel in LowBitKernel::ALL {
            if !kernel.available() {
                continue;
            }
            for (one_wake, yielding) in [(false, false), (true, false), (true, true)] {
                for threads in 1..=4 {
                    let plan = LowBitPlan {
                        kernel,
                        one_wake,
                        yielding,
                    };
                    for round in 0..3 {
                        let got = expert
                            .execute_with_plan(&x, Bf16Kernel::Auto, threads, plan)
                            .unwrap();
                        assert_eq!(
                            raw(&got),
                            raw(&first),
                            "{plan:?} {threads} threads round {round}"
                        );
                    }
                }
            }
        }
        // Several tokens at once (a chunk of the text scored in one step) are the tokens one by one.
        let ys: Vec<Vec<f32>> = (0..5).map(|i| inputs(hidden, 70 + i)).collect();
        let all: Vec<f32> = ys.iter().flatten().copied().collect();
        let shipped = Bf16GatedExpert::from_copy(Arc::clone(&expert), usize::MAX).unwrap();
        let together = shipped
            .execute_tokens_threads(&all, 5, usize::MAX, Bf16Kernel::Auto, 3)
            .unwrap();
        for (i, y) in ys.iter().enumerate() {
            let alone = shipped
                .execute_threads(y, usize::MAX, Bf16Kernel::Auto, 1)
                .unwrap();
            assert_eq!(
                raw(&together[i * hidden..(i + 1) * hidden]),
                raw(&alone),
                "token {i}"
            );
        }
        // The copy a file keeps and reads back is the same expert.
        let owned = expert.to_parts().map(|p| LowBitPartOwned {
            bits: p.bits,
            rows: p.rows,
            cols: p.cols,
            codes: p.codes.to_vec(),
            scales: p.scales.to_vec(),
        });
        let read = Arc::new(LowBitExpert::from_parts(setting, hidden, inner, owned).unwrap());
        assert_eq!(
            raw(&read.execute_threads(&x, Bf16Kernel::Auto, 2).unwrap()),
            raw(&first)
        );
    }

    #[test]
    fn settings_are_bounded_and_kept_counts_round_to_the_nearest_neuron() {
        for bad in [(1, 55), (5, 55), (3, 9), (3, 101)] {
            assert!(Setting::new(bad.0, bad.1).is_err(), "{bad:?}");
        }
        let s = Setting::new(3, 55).unwrap();
        assert_eq!((s.bits(), s.keep_percent()), (3, 55));
        assert_eq!(s.kept(1024), 563);
        assert_eq!(Setting::new(2, 100).unwrap().kept(7), 7);
        assert_eq!(Setting::new(4, 10).unwrap().kept(3), 1);
        for setting in [None, Some(s), Some(Setting::new(4, 100).unwrap())] {
            assert_eq!(decode(encode(setting)), setting);
        }
        // The setting of a thread wins over the process's, and without one the process's is what a thread sees.
        clear_for_this_thread();
        assert_eq!(current(), None, "the tests never change the process's");
        set_for_this_thread(Some(s));
        assert_eq!(current(), Some(s));
        set_for_this_thread(None);
        assert_eq!(current(), None);
        clear_for_this_thread();
    }

    #[test]
    fn the_copy_reads_back_the_middle_of_the_level_each_weight_falls_in() {
        for bits in [2u8, 3, 4, 5] {
            let (rows, cols) = (5, 512);
            let w = words(rows, cols, 7 + u64::from(bits), true);
            let copy = LowBit::from_words(rows, cols, bits, &w);
            let levels = (1usize << bits) as f32;
            for n in 0..rows {
                for g in 0..cols / GROUP {
                    let group = &w[n * cols + g * GROUP..n * cols + (g + 1) * GROUP];
                    let max = group.iter().fold(0f32, |m, &x| m.max(widen(x).abs()));
                    let step = 2. * max / levels;
                    for (i, &word) in group.iter().enumerate() {
                        let col = g * GROUP + i;
                        let level = ((widen(word) + max) / step).floor().clamp(0., levels - 1.);
                        assert_eq!(
                            copy.code(n, col),
                            level as u8,
                            "{bits} bits row {n} col {col}"
                        );
                        // The scale is the level width over two, in 16 bits: read back to within that precision and the half step.
                        let read = copy.weight(n, col);
                        assert!(
                            (read - widen(word)).abs() <= 0.5 * step * 1.01 + max * 0.01,
                            "{bits} bits: {read} for {}",
                            widen(word)
                        );
                    }
                }
            }
            // Bytes: the packed codes (a set of groups is 64 bytes) and one 16-bit scale per group, padded to whole vectors.
            let (sets, stride) = geometry(cols, bits);
            assert_eq!(copy.bytes(), rows * (sets * 64 + stride * 2));
        }
        // A group of zeros reads back as zeros.
        let copy = LowBit::from_words(1, 256, 3, &[0; 256]);
        assert!((0..256).all(|c| copy.weight(0, c) == 0.));
    }

    #[test]
    fn the_scoring_kernel_equals_the_scalar_reference_and_tracks_the_dense_product() {
        if !simd() {
            return;
        }
        for bits in [2u8, 3, 4, 5] {
            for cols in [32usize, 96, 256, 512, 2048] {
                let rows = 37;
                let w = words(rows, cols, 11 + cols as u64, true);
                let copy = LowBit::from_words(rows, cols, bits, &w);
                let x = inputs(cols, 5 + u64::from(bits));
                let q = Quantized::of(&x, bits);
                let (mut fast, mut slow) = (vec![0f32; rows], vec![0f32; rows]);
                dot_rows(&copy, 0..rows, &q, true, &mut fast);
                dot_rows_reference(&copy, 0..rows, &q, &mut slow);
                for (n, (a, b)) in fast.iter().zip(&slow).enumerate() {
                    let magnitude: f64 = (0..cols)
                        .map(|c| f64::from(copy.weight(n, c).abs()) * f64::from(x[c].abs()))
                        .sum();
                    assert!(
                        f64::from((a - b).abs()) <= 1e-5 * magnitude + 1e-9,
                        "{bits} bits {cols} cols row {n}: {a} against {b}"
                    );
                    // Against the dense product of the weights the copy stands for with the input as it is: only the input is
                    // rounded to 16 bits.
                    let dense: f64 = (0..cols)
                        .map(|c| f64::from(copy.weight(n, c)) * f64::from(x[c]))
                        .sum();
                    assert!(
                        (f64::from(*a) - dense).abs() <= 1e-3 * magnitude + 1e-9,
                        "{bits} bits row {n}: {a} against the dense {dense}"
                    );
                }
                // A sub-range of rows is the same rows.
                let mut part = vec![0f32; 9];
                dot_rows(&copy, 20..29, &q, true, &mut part);
                assert_eq!(bits_of(&part), bits_of(&fast[20..29]));
            }
        }
    }
    fn bits_of(values: &[f32]) -> Vec<u32> {
        bits(values)
    }

    #[test]
    fn the_kept_neurons_are_the_largest_with_ties_to_the_lower_index() {
        let mut chosen = Vec::new();
        choose(&[0.5, 3., 1., 3., 0., 2.], 3, &mut chosen);
        assert_eq!(chosen, vec![1, 3, 5]);
        // A tie at the threshold: the lowest index of the tied ones wins the last place.
        choose(&[1., 2., 2., 2., 0.], 2, &mut chosen);
        assert_eq!(chosen, vec![1, 2]);
        choose(&[1., 2., 2., 2., 0.], 4, &mut chosen);
        assert_eq!(chosen, vec![0, 1, 2, 3]);
        choose(&[4., 1.], 2, &mut chosen);
        assert_eq!(chosen, vec![0, 1]);
        choose(&[0.; 6], 4, &mut chosen);
        assert_eq!(chosen, vec![0, 1, 2, 3]);
        let scores = inputs(1024, 3)
            .into_iter()
            .map(f32::abs)
            .collect::<Vec<_>>();
        choose(&scores, 563, &mut chosen);
        assert_eq!(chosen.len(), 563);
        assert!(chosen.windows(2).all(|w| w[0] < w[1]));
        let lowest_kept = chosen
            .iter()
            .map(|&j| scores[j as usize])
            .fold(f32::MAX, f32::min);
        let highest_left = (0..1024u32)
            .filter(|j| !chosen.contains(j))
            .map(|j| scores[j as usize])
            .fold(0f32, f32::max);
        assert!(lowest_kept >= highest_left);
    }

    #[test]
    fn the_down_accumulation_is_the_same_in_every_layout_and_kernel() {
        let (rows, cols) = (48, 512);
        let w = words(rows, cols, 21, false);
        let plain = Weights::Plain(Arc::new(w.clone()));
        let split = match Split12::compile(rows, cols, &w) {
            Some(s) => Weights::Split(Arc::new(s)),
            None => return, // no AVX2 on this machine
        };
        let list: Vec<u32> = vec![0, 3, 4, 17, 18, 19, 40, 47];
        let coeffs: Vec<f32> = inputs(list.len(), 9);
        for tiles in [0..cols / TILE, 3..7, 15..16] {
            let mut expect = vec![0f32; tiles.len() * TILE];
            // One fused multiply-add per value in the order of the list, written out.
            for (&r, &h) in list.iter().zip(&coeffs) {
                for (k, o) in expect.iter_mut().enumerate() {
                    let word = w[r as usize * cols + tiles.start * TILE + k];
                    *o = widen(word).mul_add(h, *o);
                }
            }
            for (weights, simd) in [
                (&plain, false),
                (&plain, true),
                (&split, true),
                (&split, false),
            ] {
                let mut out = vec![0f32; tiles.len() * TILE];
                axpy(weights, cols, &list, &coeffs, tiles.clone(), &mut out, simd);
                assert_eq!(bits(&out), bits(&expect), "{tiles:?} simd {simd}");
            }
        }
    }

    fn tensor(rows: usize, cols: usize, w: Vec<u16>) -> Bf16Tensor {
        Bf16Tensor::new_with_layout(rows, cols, w, usize::MAX, ResidentLayout::Split12).unwrap()
    }
    fn expert(setting: Option<Setting>, hidden: usize, input: usize, seed: u64) -> Bf16GatedExpert {
        set_for_this_thread(setting);
        let e = Bf16GatedExpert::new(
            tensor(hidden, input, words(hidden, input, seed, true)),
            tensor(hidden, input, words(hidden, input, seed + 1, true)),
            tensor(input, hidden, words(input, hidden, seed + 2, false)),
            usize::MAX,
        )
        .unwrap();
        clear_for_this_thread();
        e
    }
    fn distance(a: &[f32], b: &[f32]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(p, q)| f64::from(p - q).powi(2)).sum();
        let n: f64 = b.iter().map(|q| f64::from(*q).powi(2)).sum();
        (d / n).sqrt()
    }

    #[test]
    fn keeping_every_neuron_gives_the_dense_expert_and_flag_off_is_the_dense_path() {
        let (hidden, input) = (256, 512);
        let dense = expert(None, hidden, input, 40);
        assert!(dense.select.is_none() && dense.selection_bytes() == 0);
        let x = inputs(input, 77);
        let budget = dense.workspace_bytes().unwrap();
        let exact = dense
            .execute_threads(&x, budget, Bf16Kernel::Auto, 2)
            .unwrap();
        // The same weights built twice, off: bit-identical.
        let again = expert(None, hidden, input, 40);
        assert_eq!(
            bits(
                &again
                    .execute_threads(&x, budget, Bf16Kernel::Auto, 2)
                    .unwrap()
            ),
            bits(&exact)
        );
        if !simd() {
            return;
        }
        for bits_per_weight in [2u8, 3, 4] {
            let all = expert(
                Some(Setting::new(bits_per_weight, 100).unwrap()),
                hidden,
                input,
                40,
            );
            assert!(all.selection_bytes() > 0);
            let got = all
                .execute_threads(&x, budget, Bf16Kernel::Auto, 2)
                .unwrap();
            // Same neurons, same activations: only the order of the sums over the neurons differs.
            assert!(distance(&got, &exact) < 1e-5, "{bits_per_weight} bits");
        }
    }

    #[test]
    fn leaving_neurons_out_moves_the_result_in_proportion_and_a_better_copy_chooses_better() {
        if !simd() {
            return;
        }
        let (hidden, input) = (512, 512);
        let dense = expert(None, hidden, input, 50);
        let budget = dense.workspace_bytes().unwrap();
        let x = inputs(input, 78);
        let exact = dense
            .execute_threads(&x, budget, Bf16Kernel::Auto, 1)
            .unwrap();
        let error = |bits_per_weight: u8, keep: u8| {
            let e = expert(
                Some(Setting::new(bits_per_weight, keep).unwrap()),
                hidden,
                input,
                50,
            );
            distance(
                &e.execute_threads(&x, budget, Bf16Kernel::Auto, 1).unwrap(),
                &exact,
            )
        };
        let (e25, e55, e75) = (error(4, 25), error(4, 55), error(4, 75));
        assert!(e25 > e55 && e55 > e75, "{e25} {e55} {e75}");
        assert!(e55 < 0.5, "{e55}");
        // At the same share kept a copy with more bits picks at least about as well.
        assert!(error(4, 55) <= error(2, 55) * 1.5, "4 bits against 2 bits");
    }

    #[test]
    fn threads_and_concurrent_callers_never_change_the_result() {
        if !simd() {
            return;
        }
        // Large enough for the engine to use more than one thread (a million weights a matrix).
        let (hidden, input) = (1024, 1024);
        let e = Arc::new(expert(
            Some(Setting::new(3, 55).unwrap()),
            hidden,
            input,
            60,
        ));
        let budget = e.workspace_bytes().unwrap();
        let x = inputs(input, 79);
        let single = bits(&e.execute_threads(&x, budget, Bf16Kernel::Auto, 1).unwrap());
        for threads in 2..=4 {
            let split = bits(
                &e.execute_threads(&x, budget, Bf16Kernel::Auto, threads)
                    .unwrap(),
            );
            assert_eq!(single, split, "{threads} threads");
        }
        // Eight callers at once share the three helpers of the engine, each with its own input; none waits for a helper that
        // another is using, and each gets what it would get alone.
        let other: Vec<Vec<f32>> = (0..8).map(|i| inputs(input, 200 + i)).collect();
        let alone: Vec<Vec<u32>> = other
            .iter()
            .map(|x| bits(&e.execute_threads(x, budget, Bf16Kernel::Auto, 1).unwrap()))
            .collect();
        std::thread::scope(|scope| {
            let jobs: Vec<_> = other
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let e = Arc::clone(&e);
                    scope.spawn(move || {
                        (0..20)
                            .map(|_| {
                                bits(
                                    &e.execute_threads(x, budget, Bf16Kernel::Auto, 2 + i % 3)
                                        .unwrap(),
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for (job, expect) in jobs.into_iter().zip(&alone) {
                for got in job.join().unwrap() {
                    assert_eq!(&got, expect);
                }
            }
        });
    }

    #[test]
    fn several_tokens_and_wrong_shapes_are_refused_or_run_dense() {
        let (hidden, input) = (256, 512);
        let e = expert(Some(Setting::new(3, 55).unwrap()), hidden, input, 70);
        let budget = e.workspace_bytes().unwrap();
        let x = inputs(input, 80);
        assert!(
            e.execute_threads(&x[1..], budget, Bf16Kernel::Auto, 2)
                .is_err()
        );
        let mut bad = x.clone();
        bad[3] = f32::NAN;
        assert!(
            e.execute_threads(&bad, budget, Bf16Kernel::Auto, 2)
                .is_err()
        );
        // Several tokens at once are the dense path, so equal to the dense expert's.
        let dense = expert(None, hidden, input, 70);
        let two: Vec<f32> = x.iter().chain(&x).copied().collect();
        assert_eq!(
            bits(
                &e.execute_tokens_threads(&two, 2, budget * 2, Bf16Kernel::Auto, 2)
                    .unwrap()
            ),
            bits(
                &dense
                    .execute_tokens_threads(&two, 2, budget * 2, Bf16Kernel::Auto, 2)
                    .unwrap()
            )
        );
        // An input that is not a multiple of 32 takes no selection.
        let odd = expert(Some(Setting::new(3, 55).unwrap()), 64, 100, 71);
        assert!(odd.select.is_none());
        let small = expert(Some(Setting::new(3, 55).unwrap()), 64, 96, 71);
        assert!(small.select.is_some());
    }
}
