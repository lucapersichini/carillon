//! Opt-in owned BF16 weights, f32 activations/accumulation, no quantization.
//! Library-only experimental adapter; existing tensor/kernel defaults unchanged.
use crate::{EngineError, Result, add, finite, mul, vector_with};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
    mpsc,
};
pub mod approx;
pub mod census;
pub mod select;
mod split12;
use split12::Split12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bf16Kernel {
    #[default]
    Auto,
    /// Portable fused arithmetic with the same 32-lane reduction as AVX2.
    /// This is deliberately not the older serial f32 reference reduction.
    Portable,
}
impl Bf16Kernel {
    pub fn is_accelerated(self) -> bool {
        self.simd()
    }
    pub fn name(self) -> &'static str {
        if self.simd() {
            "avx2-fma"
        } else {
            "portable-fma32"
        }
    }
    fn simd(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self == Self::Auto
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
}
fn widen(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}
fn admit(required: usize, budget: usize) -> Result<()> {
    if required > budget {
        Err(EngineError::MemoryBudget { required, budget })
    } else {
        Ok(())
    }
}

/// How low-escape BF16 matrices are kept in memory (ADR 0069).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentLayout {
    /// The original 16-bit words.
    Plain,
    /// The fixed 12-bit split layout, derived from the words when the matrix qualifies and reconstructing
    /// every word exactly; results are bit-identical to `Plain`.
    Split12,
}
impl ResidentLayout {
    pub fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Split12 => "split12",
        }
    }
}
/// 0 = the split layout (the default since PERF-103), 1 = the plain words (laboratory attribution).
static RESIDENT_LAYOUT: AtomicU8 = AtomicU8::new(0);
static SPLIT_MATRICES: AtomicUsize = AtomicUsize::new(0);
static PLAIN_MATRICES: AtomicUsize = AtomicUsize::new(0);
static SPLIT_BYTES_SAVED: AtomicUsize = AtomicUsize::new(0);

/// Laboratory attribution only (set by the owned-cloud pilot examples behind their `--cloud-lab`
/// guards): selects the layout of the matrices built from now on. The split layout is the default
/// (ADR 0069, PERF-103); the plain words exist to attribute its gain.
pub fn set_resident_layout(layout: ResidentLayout) {
    RESIDENT_LAYOUT.store(u8::from(layout == ResidentLayout::Plain), Ordering::Relaxed);
}
/// The layout the matrices built from now on use.
pub fn resident_layout() -> ResidentLayout {
    if RESIDENT_LAYOUT.load(Ordering::Relaxed) == 1 {
        ResidentLayout::Plain
    } else {
        ResidentLayout::Split12
    }
}
/// Planning estimate of the bytes that a `rows x cols` BF16 matrix occupies in memory under the current layout:
/// the planes, the row offsets and the table of the split layout plus a margin of 1% for its escapes, never more
/// than the plain words, which it is without the split layout, without AVX2/FMA and for columns the layout
/// cannot tile. An estimate for admission before anything is loaded, not a guarantee (a matrix that does not
/// qualify stays plain): the cache accounts the real size once an expert is built.
pub fn estimated_matrix_resident_bytes(rows: usize, cols: usize) -> usize {
    let logical = rows.saturating_mul(cols).saturating_mul(2);
    if resident_layout() == ResidentLayout::Split12 && split12::available() {
        Split12::estimated_bytes(rows, cols).map_or(logical, |bytes| bytes.min(logical))
    } else {
        logical
    }
}
/// The same for one expert of `input x hidden` BF16 words: gate and up are `hidden x input`, down `input x
/// hidden`.
pub fn estimated_expert_resident_bytes(input: usize, hidden: usize) -> usize {
    2 * estimated_matrix_resident_bytes(hidden, input)
        + estimated_matrix_resident_bytes(input, hidden)
}
/// What the layout did to the tensors built so far in this process: matrices kept in the split form,
/// matrices that stayed plain (when the split form was requested), and the bytes the split form saved.
pub fn resident_layout_counts() -> (usize, usize, usize) {
    (
        SPLIT_MATRICES.load(Ordering::Relaxed),
        PLAIN_MATRICES.load(Ordering::Relaxed),
        SPLIT_BYTES_SAVED.load(Ordering::Relaxed),
    )
}

/// The weights of one matrix: the original words or their exact split form. Shared so that the persistent
/// row workers can hold them without copying.
#[derive(Clone, Debug)]
enum Weights {
    Plain(Arc<Vec<u16>>),
    Split(Arc<Split12>),
}
impl Weights {
    /// Rows `rows` of the matrix times each of the `tokens` inputs laid out one after the other in `inputs`, into
    /// `out` as `[row][token]`: one dot product per element, each bit-identical to `rows_into` of that token alone.
    /// The weights of a row are read (and, in the split layout, decoded) once for several tokens.
    fn rows_tokens_into(
        &self,
        cols: usize,
        rows: std::ops::Range<usize>,
        inputs: &[f32],
        tokens: usize,
        simd: bool,
        out: &mut [f32],
    ) {
        debug_assert_eq!(rows.len() * tokens, out.len());
        debug_assert_eq!(tokens * cols, inputs.len());
        match self {
            Self::Plain(bits) => {
                for (cells, r) in out.chunks_exact_mut(tokens).zip(rows) {
                    let row = &bits[r * cols..(r + 1) * cols];
                    for (cell, x) in cells.iter_mut().zip(inputs.chunks_exact(cols)) {
                        *cell = dot_row(simd, row, x);
                    }
                }
            }
            Self::Split(split) if simd => split.project_rows_tokens(rows, inputs, tokens, out),
            Self::Split(split) => {
                let mut row = vec![0u16; cols];
                for (cells, r) in out.chunks_exact_mut(tokens).zip(rows) {
                    split.decode_row(r, &mut row);
                    for (cell, x) in cells.iter_mut().zip(inputs.chunks_exact(cols)) {
                        *cell = dot_row(false, &row, x);
                    }
                }
            }
        }
    }
    /// Rows `rows` of the matrix times `input` into `out`, one independent dot product per element.
    fn rows_into(
        &self,
        cols: usize,
        rows: std::ops::Range<usize>,
        input: &[f32],
        simd: bool,
        out: &mut [f32],
    ) {
        debug_assert_eq!(rows.len(), out.len());
        match self {
            Self::Plain(bits) => {
                for (v, r) in out.iter_mut().zip(rows) {
                    *v = dot_row(simd, &bits[r * cols..(r + 1) * cols], input);
                }
            }
            Self::Split(split) if simd => split.project_rows(rows, input, out),
            Self::Split(split) => {
                let mut row = vec![0u16; cols];
                for (v, r) in out.iter_mut().zip(rows) {
                    split.decode_row(r, &mut row);
                    *v = dot_row(false, &row, input);
                }
            }
        }
    }
}

/// Immutable row-major [output,input] original BF16 words (or their exact split form). No f32 shadow copy.
#[derive(Debug)]
pub struct Bf16Tensor {
    rows: usize,
    cols: usize,
    weights: Weights,
}
impl Bf16Tensor {
    /// Budget bounds owned logical payload; caller's existing allocation and
    /// allocator metadata are excluded. Takes ownership without rounding.
    pub fn new(rows: usize, cols: usize, bits: Vec<u16>, payload_budget: usize) -> Result<Self> {
        Self::new_with_layout(rows, cols, bits, payload_budget, resident_layout())
    }
    /// `new` with the layout chosen by the caller (tests and benchmarks). `Split12` falls back to the plain
    /// words for a matrix that does not qualify (no AVX2/FMA, columns not a multiple of 32, too few bytes
    /// saved, too many weights outside the table); the budget is checked on the plain size either way.
    pub fn new_with_layout(
        rows: usize,
        cols: usize,
        bits: Vec<u16>,
        payload_budget: usize,
        layout: ResidentLayout,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(EngineError::InvalidConfig(
                "positive BF16 dimensions required",
            ));
        }
        let elements = mul(rows, cols)?;
        admit(mul(elements, 2)?, payload_budget)?;
        if bits.len() != elements {
            return Err(EngineError::DimensionMismatch {
                expected: elements,
                actual: bits.len(),
            });
        }
        if bits.iter().any(|&w| !widen(w).is_finite()) {
            return Err(EngineError::NonFinite("BF16 weights"));
        }
        let weights = match layout {
            ResidentLayout::Split12 => match Split12::compile(rows, cols, &bits) {
                Some(split) => {
                    SPLIT_MATRICES.fetch_add(1, Ordering::Relaxed);
                    SPLIT_BYTES_SAVED.fetch_add(bits.len() * 2 - split.bytes(), Ordering::Relaxed);
                    Weights::Split(Arc::new(split))
                }
                None => {
                    PLAIN_MATRICES.fetch_add(1, Ordering::Relaxed);
                    Weights::Plain(Arc::new(bits))
                }
            },
            ResidentLayout::Plain => Weights::Plain(Arc::new(bits)),
        };
        Ok(Self {
            rows,
            cols,
            weights,
        })
    }
    /// A matrix of the shape that holds no weights: what an expert keeps of a BF16 matrix once its low-bit copy is the only form.
    fn hollow(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            weights: Weights::Plain(Arc::new(Vec::new())),
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// The original words, reconstructed exactly from either layout.
    pub fn bits(&self) -> std::borrow::Cow<'_, [u16]> {
        match &self.weights {
            Weights::Plain(bits) => std::borrow::Cow::Borrowed(bits.as_slice()),
            Weights::Split(split) => {
                let mut words = vec![0u16; self.rows * self.cols];
                for (r, row) in words.chunks_exact_mut(self.cols).enumerate() {
                    split.decode_row(r, row);
                }
                std::borrow::Cow::Owned(words)
            }
        }
    }
    /// Logical payload: 2 bytes per weight in either layout. Cache and admission accounting use it, so they
    /// do not depend on which matrices qualified for the split form.
    pub fn payload_bytes(&self) -> usize {
        self.rows * self.cols * 2
    }
    /// Bytes this tensor occupies in memory: 2 per weight for the plain words, fewer for the split form.
    pub fn resident_bytes(&self) -> usize {
        match &self.weights {
            Weights::Plain(bits) => bits.len() * 2,
            Weights::Split(split) => split.bytes(),
        }
    }
    /// Which layout holds the weights.
    pub fn layout(&self) -> ResidentLayout {
        match self.weights {
            Weights::Plain(_) => ResidentLayout::Plain,
            Weights::Split(_) => ResidentLayout::Split12,
        }
    }
    /// Budget covers returned f32 vector only. No per-call decoded-weight buffer. Large matrices
    /// use the process's expert thread count (`expert_threads`); every output element is one
    /// independent dot product, so the result is bit-identical for any thread count.
    pub fn project(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        self.project_threads(input, workspace_budget, kernel, expert_threads())
    }
    /// `project` with an explicit thread budget (1..=4), for tests, benchmarks and attribution.
    pub fn project_threads(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if input.len() != self.cols {
            return Err(EngineError::DimensionMismatch {
                expected: self.cols,
                actual: input.len(),
            });
        }
        finite(input, "BF16 input")?;
        admit(mul(self.rows, 4)?, workspace_budget)?;
        let simd = kernel.simd();
        let out = if self.threads_for(threads) == 1 {
            let mut out = vector_with(self.rows, || 0.)?;
            self.weights
                .rows_into(self.cols, 0..self.rows, input, simd, &mut out);
            out
        } else {
            project_rows(&[self], input, simd, self.threads_for(threads))?.swap_remove(0)
        };
        finite(&out, "BF16 projection")?;
        Ok(out)
    }
    /// Rows `range` of the projection of one token: the same dot products as `project_threads`,
    /// so every element equals the one at the same row of the full projection, for any thread
    /// count. Lets a peer that holds only some rows, or one that asks others for the rest, share a
    /// projection. Budget covers the returned vector only.
    pub fn project_range(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
        range: std::ops::Range<usize>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if input.len() != self.cols {
            return Err(EngineError::DimensionMismatch {
                expected: self.cols,
                actual: input.len(),
            });
        }
        if range.is_empty() || range.end > self.rows {
            return Err(EngineError::InvalidConfig("row range outside the matrix"));
        }
        finite(input, "BF16 input")?;
        admit(mul(range.len(), 4)?, workspace_budget)?;
        let simd = kernel.simd();
        let threads = if range.len() * self.cols < min_threaded_elements() {
            1
        } else {
            threads.clamp(1, MAX_THREADS)
        };
        let out = project_row_range(&[self], range, input, simd, threads)?.swap_remove(0);
        finite(&out, "BF16 projection")?;
        Ok(out)
    }
    /// `tokens` inputs laid out one after the other in `input` times the matrix: `tokens` rows of `rows()` values,
    /// each bit-identical to `project_threads` of that token alone, for any thread count. The weights are read once
    /// for all the tokens. Budget covers the returned vector only.
    pub fn project_tokens(
        &self,
        input: &[f32],
        tokens: usize,
        workspace_budget: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        admit(mul(mul(tokens, self.rows)?, 4)?, workspace_budget)?;
        let mut out = vector_with(mul(tokens, self.rows)?, || 0.)?;
        self.project_tokens_into(input, tokens, &mut out, kernel, threads)?;
        Ok(out)
    }
    /// `project_range` for `tokens` inputs laid out one after the other: for each token in order the values of rows
    /// `range`, each bit-identical to `project_range` of that token alone, for any thread count. The rows are
    /// read once for all the tokens. Budget covers the returned vector only.
    pub fn project_range_tokens(
        &self,
        input: &[f32],
        tokens: usize,
        workspace_budget: usize,
        kernel: Bf16Kernel,
        range: std::ops::Range<usize>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if tokens == 0 || input.len() != mul(tokens, self.cols)? {
            return Err(EngineError::DimensionMismatch {
                expected: tokens * self.cols,
                actual: input.len(),
            });
        }
        if range.is_empty() || range.end > self.rows {
            return Err(EngineError::InvalidConfig("row range outside the matrix"));
        }
        finite(input, "BF16 input")?;
        admit(mul(mul(tokens, range.len())?, 4)?, workspace_budget)?;
        let threads = if range.len() * self.cols < min_threaded_elements() {
            1
        } else {
            threads.clamp(1, MAX_THREADS)
        };
        let n = range.len();
        let part = project_row_range_tokens(&[self], range, input, tokens, kernel.simd(), threads)?
            .swap_remove(0);
        let mut out = vector_with(mul(tokens, n)?, || 0.)?;
        for (r, cells) in part.chunks_exact(tokens).enumerate() {
            for (t, &value) in cells.iter().enumerate() {
                out[t * n + r] = value;
            }
        }
        finite(&out, "BF16 projection")?;
        Ok(out)
    }
    /// Threads actually used for this matrix: small matrices stay sequential.
    fn threads_for(&self, requested: usize) -> usize {
        if self.rows * self.cols < min_threaded_elements() {
            1
        } else {
            requested.clamp(1, MAX_THREADS)
        }
    }
}

/// Laboratory attribution only (set by the owned-cloud pilot examples behind their `--cloud-lab`
/// guards): pins the worker threads of expert execution for the whole process.
static EXPERT_THREADS_OVERRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Pins the expert worker threads (1..=4) for this process, once. Not a product setting: no CLI
/// option or product environment variable reaches it.
pub fn set_expert_threads_override(threads: usize) -> Result<()> {
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(EngineError::InvalidConfig(
            "expert thread override must be 1..=4",
        ));
    }
    EXPERT_THREADS_OVERRIDE
        .set(threads)
        .map_err(|_| EngineError::InvalidConfig("expert thread override already set"))
}

/// Laboratory attribution only: the most tokens the split kernel decodes a tile for at once, 1 to 4 (2 by default). Every result is bit-identical for any value;
/// the benchmark `split12-bench --expert-tokens` sets it to compare them.
pub fn set_token_group(tokens: usize) {
    split12::set_group_max(tokens);
}

/// Worker threads of expert execution: at most four (ADR 0095), never more than the CPUs this process
/// may use (quota and affinity), unless the laboratory override pins them. A one-CPU allowance runs the
/// sequential kernel unchanged.
pub fn expert_threads() -> usize {
    EXPERT_THREADS_OVERRIDE
        .get()
        .copied()
        .unwrap_or_else(crate::threads::default_expert_threads)
}

/// Most tokens one expert call takes (the sessions of a batch that chose the same expert).
pub const MAX_EXPERT_TOKENS: usize = 64;
/// Below this many weights thread start-up costs more than it saves. The default suits a whole matrix of a model; an owner that serves a share of the attention heads (ADR 0100:
/// 524,288 and 262,144 weights a matrix at Qwen3-30B-A3B's widths over sixteen owners, all under it, so its four CPUs idled while one thread streamed the layer's 3.1 MB) lowers it
/// with `set_min_threaded_elements`. The result is the same bit for bit for any thread count.
static MIN_THREADED_ELEMENTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1 << 20);
/// Sets the number of weights below which a projection runs on one thread (at least 1).
pub fn set_min_threaded_elements(weights: usize) {
    MIN_THREADED_ELEMENTS.store(weights.max(1), std::sync::atomic::Ordering::Relaxed);
}
fn min_threaded_elements() -> usize {
    MIN_THREADED_ELEMENTS.load(std::sync::atomic::Ordering::Relaxed)
}
/// Largest dense thread count; row chunks start on multiples of 16 rows.
const MAX_THREADS: usize = 4;

/// Single-token projection with the output rows split across `threads` scoped threads over
/// disjoint ranges aligned to 16 rows; the caller runs the first chunk and every worker is joined
/// before return. Returns a failure message so each caller keeps its own error mapping.
fn threaded_rows(
    weights: &Weights,
    k: usize,
    simd: bool,
    input: &[f32],
    out: &mut [f32],
    threads: usize,
) -> Option<&'static str> {
    let chunk = out.len().div_ceil(threads).next_multiple_of(16);
    let mut failure = None;
    std::thread::scope(|scope| {
        let mut parts = out.chunks_mut(chunk).enumerate();
        let first = parts.next();
        let mut workers = Vec::new();
        for (i, part) in parts {
            match std::thread::Builder::new()
                .name("mesh-bf16-rows".into())
                .spawn_scoped(scope, move || {
                    let start = i * chunk;
                    weights.rows_into(k, start..start + part.len(), input, simd, part);
                }) {
                Ok(job) => workers.push(job),
                Err(_) => {
                    failure = Some("BF16 row worker could not start");
                    break;
                }
            }
        }
        if failure.is_none()
            && let Some((_, part)) = first
        {
            weights.rows_into(k, 0..part.len(), input, simd, part);
        }
        for job in workers {
            if job.join().is_err() {
                failure.get_or_insert("BF16 row worker panicked");
            }
        }
    });
    failure
}

/// One helper's share of a projection: the same row range of every matrix of the group.
struct RowJob {
    weights: Vec<Weights>,
    cols: usize,
    rows: std::ops::Range<usize>,
    /// `tokens` inputs of `cols` values, one after the other.
    input: Arc<[f32]>,
    tokens: usize,
    simd: bool,
    reply: mpsc::SyncSender<Vec<Vec<f32>>>,
}

/// `rows` of every matrix times each of the `tokens` inputs, one independent dot product per output element;
/// each output is `rows.len()` long for one token and `[row][token]` for several.
fn rows_of(
    weights: &[&Weights],
    cols: usize,
    rows: &std::ops::Range<usize>,
    input: &[f32],
    tokens: usize,
    simd: bool,
) -> Vec<Vec<f32>> {
    weights
        .iter()
        .map(|w| {
            let mut part = vec![0.; rows.len() * tokens];
            if tokens == 1 {
                w.rows_into(cols, rows.clone(), input, simd, &mut part);
            } else {
                w.rows_tokens_into(cols, rows.clone(), input, tokens, simd, &mut part);
            }
            part
        })
        .collect()
}

/// What a parked helper is woken for: its share of a projection, or a place in the laboratory selection of an expert's neurons
/// (ADR 0081), which it joins for whatever chunks are left.
enum Task {
    Rows(RowJob),
    Select(Arc<select::Board>),
    /// A share of the chunks of a laboratory low-bit expert (ADR 0097).
    Claims(Arc<select::Claims>),
    /// A share of the chunks of both phases of a laboratory low-bit expert, for one wake (ADR 0097).
    Phases(Arc<select::Phases>),
}

/// How long a helper spins for its next task before it parks (laboratory, `set_helper_spin`; zero by default: a helper parks at once).
static HELPER_SPIN_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Makes the helper threads of the projections spin for up to `micros` microseconds for their next task before they park (the wake of a parked thread cost 6.4 us on the cloud nodes, PERF-130, against 0.1 us
/// for a thread that is already running). Only the time a helper waits changes, not what it computes. Not a product setting: no CLI option or product environment variable reaches it.
pub fn set_helper_spin(micros: u64) {
    HELPER_SPIN_NANOS.store(micros.saturating_mul(1000), Ordering::Relaxed);
}

/// The helper's next task: polled for the spin time, then waited for parked. `None` when the sender is gone.
fn next_task(jobs: &mpsc::Receiver<Task>) -> Option<Task> {
    let spin = HELPER_SPIN_NANOS.load(Ordering::Relaxed);
    if spin > 0 {
        let until = std::time::Instant::now() + std::time::Duration::from_nanos(spin);
        loop {
            match jobs.try_recv() {
                Ok(task) => return Some(task),
                Err(mpsc::TryRecvError::Disconnected) => return None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if std::time::Instant::now() >= until {
                break;
            }
            std::hint::spin_loop();
        }
    }
    jobs.recv().ok()
}

/// Persistent helper `index`, started on first use and parked between jobs. An expert needs about
/// a millisecond, and starting a thread costs about 0.2ms on the machines measured (PERF-096), so
/// a thread per projection would make experts slower; a parked helper is only woken. Helper `i`
/// serves chunk `i + 1` of every split and the caller runs chunk 0.
fn helper(index: usize) -> Option<&'static mpsc::Sender<Task>> {
    static HELPERS: [OnceLock<Option<mpsc::Sender<Task>>>; MAX_THREADS - 1] =
        [const { OnceLock::new() }; MAX_THREADS - 1];
    HELPERS[index]
        .get_or_init(|| {
            let (sender, jobs) = mpsc::channel::<Task>();
            std::thread::Builder::new()
                .name(format!("mesh-bf16-rows-{index}"))
                .spawn(move || {
                    while let Some(task) = next_task(&jobs) {
                        match task {
                            Task::Rows(job) => {
                                let weights: Vec<&Weights> = job.weights.iter().collect();
                                let part = rows_of(
                                    &weights, job.cols, &job.rows, &job.input, job.tokens, job.simd,
                                );
                                let _ = job.reply.send(part);
                            }
                            Task::Select(board) => board.help(),
                            Task::Claims(claims) => claims.run(),
                            Task::Phases(phases) => phases.help(),
                        }
                    }
                })
                .ok()
                .map(|_| sender)
        })
        .as_ref()
}

/// Single-token projection of one or more matrices with the same shape against the same input,
/// with the output rows split into chunks aligned to 16 rows across `threads` threads (the caller
/// plus parked helpers). A helper that cannot be reached leaves its chunk to the caller. Every
/// element is one independent dot product, so the result does not depend on `threads`.
fn project_rows(
    matrices: &[&Bf16Tensor],
    input: &[f32],
    simd: bool,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    project_row_range(matrices, 0..matrices[0].rows, input, simd, threads)
}

/// `project_rows` over the rows `range` of every matrix: the outputs are `range.len()` long and
/// element `i` is row `range.start + i`, bit-identical to the same rows of the full projection.
fn project_row_range(
    matrices: &[&Bf16Tensor],
    range: std::ops::Range<usize>,
    input: &[f32],
    simd: bool,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    project_row_range_tokens(matrices, range, input, 1, simd, threads)
}

/// `project_row_range` for `tokens` inputs laid out one after the other in `input`: each output holds
/// `range.len()` rows of `tokens` values, `[row][token]`, every value bit-identical to the projection of that
/// token alone for any thread count.
fn project_row_range_tokens(
    matrices: &[&Bf16Tensor],
    range: std::ops::Range<usize>,
    input: &[f32],
    tokens: usize,
    simd: bool,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    let k = matrices[0].cols;
    let chunk = range.len().div_ceil(threads).next_multiple_of(16);
    let shared: Arc<[f32]> = Arc::from(input);
    let mut pending = Vec::new();
    for (i, start) in (range.start + chunk..range.end).step_by(chunk).enumerate() {
        let rows = start..(start + chunk).min(range.end);
        let (reply, receiver) = mpsc::sync_channel(1);
        let job = RowJob {
            weights: matrices.iter().map(|m| m.weights.clone()).collect(),
            cols: k,
            rows: rows.clone(),
            input: Arc::clone(&shared),
            tokens,
            simd,
            reply,
        };
        let sent = helper(i).is_some_and(|h| h.send(Task::Rows(job)).is_ok());
        pending.push((rows, sent.then_some(receiver)));
    }
    let weights: Vec<&Weights> = matrices.iter().map(|m| &m.weights).collect();
    let first = range.start..(range.start + chunk).min(range.end);
    let mut out = rows_of(&weights, k, &first, input, tokens, simd);
    for (rows, receiver) in pending {
        let part = match receiver {
            Some(receiver) => receiver
                .recv()
                .map_err(|_| EngineError::InvalidConfig("BF16 row worker failed"))?,
            None => rows_of(&weights, k, &rows, input, tokens, simd),
        };
        for (all, piece) in out.iter_mut().zip(part) {
            all.extend(piece);
        }
    }
    Ok(out)
}

fn dot_row(simd: bool, row: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller checked AVX2/FMA at runtime; both slices are immutable and
        // the kernel bounds every load by the input length. No external pointer.
        return unsafe { dot_avx2(row, x) };
    }
    let _ = simd;
    dot_portable(row, x)
}

/// Laboratory attribution only (set by the owned-cloud pilot example behind its `--cloud-lab`
/// guards): single-token dense projections start a scoped thread per call, as before ADR 0065.
static DENSE_SCOPED_THREADS: AtomicBool = AtomicBool::new(false);

/// Selects the scoped-thread hand-off for dense projections for this process. Not a product
/// setting: no CLI option or product environment variable reaches it.
pub fn set_dense_scoped_threads() {
    DENSE_SCOPED_THREADS.store(true, Ordering::Relaxed);
}

/// How single-token dense projections hand their second chunk over: `persistent` (default) or
/// `scoped` (laboratory attribution).
pub fn dense_handoff() -> &'static str {
    if DENSE_SCOPED_THREADS.load(Ordering::Relaxed) {
        "scoped"
    } else {
        "persistent"
    }
}

impl Bf16Tensor {
    /// One token with the output rows split across `threads`: the persistent helper takes the
    /// second chunk; `scoped` starts a scoped thread per call instead (laboratory attribution).
    fn single_token_rows(
        &self,
        input: &[f32],
        out: &mut [f32],
        simd: bool,
        threads: usize,
        scoped: bool,
    ) -> Option<&'static str> {
        if scoped {
            return threaded_rows(&self.weights, self.cols, simd, input, out, threads);
        }
        match project_rows(&[self], input, simd, threads) {
            Ok(mut parts) => {
                out.copy_from_slice(&parts.swap_remove(0));
                None
            }
            Err(EngineError::InvalidConfig(message)) => Some(message),
            Err(_) => Some("BF16 row worker failed"),
        }
    }
    /// `input` is [tokens, cols] and `out` [tokens, rows], both row-major. Every output element
    /// is one independent dot product, so any row split and any thread count give identical
    /// bits; the weights stream once for all tokens. Large matrices use up to `threads` scoped
    /// threads over disjoint row ranges, joined before return. No decoded-weight buffer.
    pub(crate) fn project_tokens_into(
        &self,
        input: &[f32],
        tokens: usize,
        out: &mut [f32],
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<()> {
        let (n, k) = (self.rows, self.cols);
        if tokens == 0 || input.len() != mul(tokens, k)? || out.len() != mul(tokens, n)? {
            return Err(EngineError::InvalidConfig("BF16 projection shape mismatch"));
        }
        finite(input, "BF16 input")?;
        let simd = kernel.simd();
        let threads = if n * k < min_threaded_elements() {
            1
        } else {
            threads.clamp(1, MAX_THREADS)
        };
        let weights = &self.weights;
        let mut failure = None;
        if tokens > 1 {
            // The rows are split across the caller and the persistent helpers, and a row is read (and, in the
            // split layout, decoded) once for several tokens; the result comes back as `[row][token]`.
            let part = project_row_range_tokens(&[self], 0..n, input, tokens, simd, threads)?
                .swap_remove(0);
            for (r, cells) in part.chunks_exact(tokens).enumerate() {
                for (t, &value) in cells.iter().enumerate() {
                    out[t * n + r] = value;
                }
            }
        } else if threads == 1 {
            for r in 0..n {
                weights.rows_into(k, r..r + 1, input, simd, &mut out[r..r + 1]);
            }
        } else {
            failure = self.single_token_rows(
                input,
                out,
                simd,
                threads,
                DENSE_SCOPED_THREADS.load(Ordering::Relaxed),
            );
        }
        if let Some(message) = failure {
            return Err(EngineError::InvalidConfig(message));
        }
        finite(out, "BF16 projection")
    }
}

fn dot_portable(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [[0f32; 8]; 4];
    let end = x.len() / 32 * 32;
    for base in (0..end).step_by(32) {
        for (k, a) in acc.iter_mut().enumerate() {
            for (lane, v) in a.iter_mut().enumerate() {
                let j = base + k * 8 + lane;
                *v = widen(w[j]).mul_add(x[j], *v);
            }
        }
    }
    let lanes: [f32; 8] =
        std::array::from_fn(|i| (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]));
    let mut sum = lanes.into_iter().sum::<f32>();
    for j in end..x.len() {
        sum = widen(w[j]).mul_add(x[j], sum);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: caller checks ISA and equal slice lengths; full32-element blocks
    // access only8-word/8-f32 ranges within slices. Tail uses checked indexing.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        let end = x.len() / 32 * 32;
        for base in (0..end).step_by(32) {
            for (k, a) in acc.iter_mut().enumerate() {
                let j = base + k * 8;
                let words = _mm_loadu_si128(w.as_ptr().add(j).cast());
                let f = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(words)));
                *a = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.as_ptr().add(j)), *a);
            }
        }
        let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
        let mut out = lanes.into_iter().sum::<f32>();
        for j in end..x.len() {
            out = widen(w[j]).mul_add(x[j], out);
        }
        out
    }
}

/// Bias-free SwiGLU. Storage and execution policy remain separate.
pub struct Bf16GatedExpert {
    gate: Bf16Tensor,
    up: Bf16Tensor,
    down: Bf16Tensor,
    /// The laboratory selection of the neurons (ADR 0081, second part), when the process asked for it as this expert was built.
    select: Option<Arc<select::Selector>>,
    /// The laboratory low-bit copy of the whole expert (ADR 0097, second test), when the process asked for it as this expert was built: the
    /// expert is then computed from it, not from the BF16 weights.
    lowbit: Option<Arc<select::LowBitExpert>>,
    /// The copy is the only form (`select::lowbit_only`): `gate`, `up` and `down` keep their shapes and hold no weights.
    copy_only: bool,
}
impl Bf16GatedExpert {
    pub fn new(
        gate: Bf16Tensor,
        up: Bf16Tensor,
        down: Bf16Tensor,
        payload_budget: usize,
    ) -> Result<Self> {
        if gate.rows != up.rows
            || gate.cols != up.cols
            || down.rows != gate.cols
            || down.cols != gate.rows
        {
            return Err(EngineError::InvalidConfig(
                "BF16 SwiGLU dimensions disagree",
            ));
        }
        admit(
            add(
                add(gate.payload_bytes(), up.payload_bytes())?,
                down.payload_bytes(),
            )?,
            payload_budget,
        )?;
        let select = select::current()
            .and_then(|setting| select::Selector::build(setting, &gate, &up, &down))
            .map(Arc::new);
        let lowbit = match select::lowbit_setting() {
            Some(setting) => Some(Arc::new(select::LowBitExpert::from_tensors(
                setting, &gate, &up, &down,
            )?)),
            None => None,
        };
        let copy_only = lowbit.is_some() && select::lowbit_only();
        if copy_only && select.is_some() {
            return Err(EngineError::InvalidConfig(
                "the low-bit copy as the only form excludes the neuron selection",
            ));
        }
        // The copy is built: the BF16 weights are let go here, and only their shapes stay.
        let (gate, up, down) = if copy_only {
            (
                Bf16Tensor::hollow(gate.rows, gate.cols),
                Bf16Tensor::hollow(up.rows, up.cols),
                Bf16Tensor::hollow(down.rows, down.cols),
            )
        } else {
            (gate, up, down)
        };
        Ok(Self {
            gate,
            up,
            down,
            select,
            lowbit,
            copy_only,
        })
    }
    /// Whether the low-bit copy is the only form of this expert (its BF16 matrices hold no weights).
    pub fn copy_only(&self) -> bool {
        self.copy_only
    }
    /// An expert that only ever had its low-bit copy (ADR 0097, ninth test): the copy was shipped, not built from BF16 weights here. Its BF16
    /// matrices hold no weights and keep the shapes; the logical payload is the BF16 size, checked against `payload_budget` like a built expert's.
    pub fn from_copy(copy: Arc<select::LowBitExpert>, payload_budget: usize) -> Result<Self> {
        let (hidden, inner) = (copy.hidden(), copy.inner());
        admit(mul(mul(mul(3, hidden)?, inner)?, 2)?, payload_budget)?;
        Ok(Self {
            gate: Bf16Tensor::hollow(inner, hidden),
            up: Bf16Tensor::hollow(inner, hidden),
            down: Bf16Tensor::hollow(hidden, inner),
            select: None,
            lowbit: Some(copy),
            copy_only: true,
        })
    }
    /// The bits a weight this expert is computed at when the laboratory low-bit copy is on.
    pub fn lowbit_bits(&self) -> Option<u8> {
        self.lowbit.as_ref().map(|l| l.bits())
    }
    /// The laboratory selection this expert runs with, if any: it computes only the neurons its copy of gate and up ranks highest,
    /// one token at a time.
    pub fn selection(&self) -> Option<select::Setting> {
        self.select.as_ref().map(|s| s.setting())
    }
    /// Bytes the selection adds in memory (the copies of gate and up and the down matrix neuron by neuron); 0 without one.
    pub fn selection_bytes(&self) -> usize {
        self.select.as_ref().map_or(0, |s| s.extra_bytes())
    }
    pub fn input_size(&self) -> usize {
        self.gate.cols
    }
    pub fn matrices(&self) -> (&Bf16Tensor, &Bf16Tensor, &Bf16Tensor) {
        (&self.gate, &self.up, &self.down)
    }
    pub fn payload_bytes(&self) -> Result<usize> {
        add(
            add(self.gate.payload_bytes(), self.up.payload_bytes())?,
            self.down.payload_bytes(),
        )
    }
    /// Bytes the three matrices occupy in memory (fewer than `payload_bytes` for the split layout); with the low-bit copy as the only form,
    /// the bytes of the copy.
    pub fn resident_bytes(&self) -> Result<usize> {
        let matrices = add(
            add(self.gate.resident_bytes(), self.up.resident_bytes())?,
            self.down.resident_bytes(),
        )?;
        match (&self.lowbit, self.copy_only) {
            (Some(low), true) => add(matrices, low.bytes()),
            _ => Ok(matrices),
        }
    }
    /// Conservative simultaneously-live vector payload; excludes input/weights,
    /// allocator bookkeeping and fixed-size kernel locals. Stack use is not measured.
    pub fn workspace_bytes(&self) -> Result<usize> {
        mul(add(mul(2, self.gate.rows)?, self.down.rows)?, 4)
    }
    /// Runs on the process's expert thread count (`expert_threads`), bit-identical to one thread.
    pub fn execute(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        self.execute_threads(input, workspace_budget, kernel, expert_threads())
    }
    /// `execute` with an explicit thread budget (1..=4), for tests, benchmarks and attribution.
    pub fn execute_threads(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        admit(self.workspace_bytes()?, workspace_budget)?;
        let threads = self.gate.threads_for(threads);
        if let Some(low) = &self.lowbit {
            return low.execute_threads(input, kernel, threads);
        }
        if let Some(select) = &self.select {
            return select.run(&self.gate.weights, &self.up.weights, input, kernel, threads);
        }
        if threads == 1 {
            return self.execute_sequential(input, workspace_budget, kernel);
        }
        // Gate and up share their row split (one hand-off), then the down projection (a second).
        if input.len() != self.gate.cols {
            return Err(EngineError::DimensionMismatch {
                expected: self.gate.cols,
                actual: input.len(),
            });
        }
        finite(input, "BF16 input")?;
        // The laboratory approximation of ADR 0079, off unless a switch sets it.
        let mut trimmed = Vec::new();
        let input = approx::input_of(input, &mut trimmed);
        let simd = kernel.simd();
        let [mut hidden, up] =
            <[Vec<f32>; 2]>::try_from(project_rows(&[&self.gate, &self.up], input, simd, threads)?)
                .map_err(|_| EngineError::InvalidConfig("BF16 expert group size"))?;
        finite(&hidden, "BF16 projection")?;
        finite(&up, "BF16 projection")?;
        self.activate(&mut hidden, &up);
        approx::trim_activation(&mut hidden);
        finite(&hidden, "BF16 SwiGLU activation")?;
        let out = project_rows(&[&self.down], &hidden, simd, threads)?.swap_remove(0);
        finite(&out, "BF16 projection")?;
        if census::enabled() {
            let _ = self.record_census(input, &hidden, &out, kernel, threads);
        }
        Ok(out)
    }
    /// Laboratory census (ADR 0077), after the result is final: how much of the activation, and of the input, could be left out for
    /// a given share of its energy, and how far the output of the expert would move. Nothing here reaches the result.
    fn record_census(
        &self,
        input: &[f32],
        activation: &[f32],
        exact: &[f32],
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<()> {
        let norm = census::norm(exact);
        let (Some(neurons), Some(inputs)) = (census::cuts(activation), census::cuts(input)) else {
            return Ok(());
        };
        if norm == 0. {
            return Ok(());
        }
        let budget = mul(self.down.rows.max(self.gate.rows), 4)?;
        let (mut neuron_errors, mut input_errors) = (
            [0f64; census::EPSILONS.len()],
            [0f64; census::EPSILONS.len()],
        );
        for e in 0..census::EPSILONS.len() {
            // The down projection without the columns of the smallest neurons.
            if neurons.left_out[e] > 0 {
                let mut kept = activation.to_vec();
                for &neuron in &neurons.order[..neurons.left_out[e]] {
                    kept[neuron] = 0.;
                }
                let reduced = self.down.project_threads(&kept, budget, kernel, threads)?;
                neuron_errors[e] = census::distance(exact, &reduced) / norm;
            }
            // The whole expert without the columns of the smallest entries of its input.
            if inputs.left_out[e] > 0 {
                let mut kept = input.to_vec();
                for &entry in &inputs.order[..inputs.left_out[e]] {
                    kept[entry] = 0.;
                }
                let reduced = self.forward_uncounted(&kept, budget, kernel, threads)?;
                input_errors[e] = census::distance(exact, &reduced) / norm;
            }
        }
        census::record(&neurons, &neuron_errors, &inputs, &input_errors);
        Ok(())
    }
    /// The expert from its parts, one projection at a time: bit-identical to `execute`, and never counted by the census.
    fn forward_uncounted(
        &self,
        input: &[f32],
        budget: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let mut hidden = self.gate.project_threads(input, budget, kernel, threads)?;
        let up = self.up.project_threads(input, budget, kernel, threads)?;
        self.activate(&mut hidden, &up);
        self.down.project_threads(&hidden, budget, kernel, threads)
    }
    /// Several tokens through the expert at once: `inputs` holds `tokens` rows of `input_size` values and the
    /// result `tokens` rows of the same width. The weights are read (and, in the split layout, decoded) once for
    /// all tokens instead of once per token, and every row of the result is bit-identical to `execute` of that
    /// token alone, for any number of tokens and any thread count. Runs on the process's expert thread count.
    pub fn execute_tokens(
        &self,
        inputs: &[f32],
        tokens: usize,
        workspace_budget: usize,
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        self.execute_tokens_threads(inputs, tokens, workspace_budget, kernel, expert_threads())
    }
    /// `execute_tokens` with an explicit thread budget (1..=4), for tests, benchmarks and attribution.
    pub fn execute_tokens_threads(
        &self,
        inputs: &[f32],
        tokens: usize,
        workspace_budget: usize,
        kernel: Bf16Kernel,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if tokens == 0 || tokens > MAX_EXPERT_TOKENS {
            return Err(EngineError::InvalidConfig("BF16 expert token count"));
        }
        admit(mul(self.workspace_bytes()?, tokens)?, workspace_budget)?;
        if tokens == 1 {
            return self.execute_threads(inputs, workspace_budget, kernel, threads);
        }
        if inputs.len() != mul(tokens, self.gate.cols)? {
            return Err(EngineError::DimensionMismatch {
                expected: tokens * self.gate.cols,
                actual: inputs.len(),
            });
        }
        finite(inputs, "BF16 input")?;
        let threads = self.gate.threads_for(threads);
        if let Some(low) = &self.lowbit {
            // The codes of a row are unpacked once for up to four tokens (ADR 0100), each token the bits of the copy run on it alone.
            return low.execute_tokens_threads(inputs, tokens, kernel, threads);
        }
        let simd = kernel.simd();
        let (h, n) = (self.gate.rows, self.down.rows);
        // Gate and up, as `[row][token]`.
        let [gate, up] = <[Vec<f32>; 2]>::try_from(project_row_range_tokens(
            &[&self.gate, &self.up],
            0..h,
            inputs,
            tokens,
            simd,
            threads,
        )?)
        .map_err(|_| EngineError::InvalidConfig("BF16 expert group size"))?;
        finite(&gate, "BF16 projection")?;
        finite(&up, "BF16 projection")?;
        // The activation of each token as a row, the input of the down projection.
        let mut hidden = vec![0f32; tokens * h];
        for (i, (g, u)) in gate
            .chunks_exact(tokens)
            .zip(up.chunks_exact(tokens))
            .enumerate()
        {
            for t in 0..tokens {
                hidden[t * h + i] = Self::silu_gate(g[t], u[t]);
            }
        }
        finite(&hidden, "BF16 SwiGLU activation")?;
        let down = project_row_range_tokens(&[&self.down], 0..n, &hidden, tokens, simd, threads)?
            .swap_remove(0);
        finite(&down, "BF16 projection")?;
        let mut out = vec![0f32; tokens * n];
        for (i, cells) in down.chunks_exact(tokens).enumerate() {
            for (t, &value) in cells.iter().enumerate() {
                out[t * n + i] = value;
            }
        }
        Ok(out)
    }
    fn execute_sequential(
        &self,
        input: &[f32],
        workspace_budget: usize,
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        let mut trimmed = Vec::new();
        let input = approx::input_of(input, &mut trimmed);
        let mut hidden = self
            .gate
            .project_threads(input, workspace_budget, kernel, 1)?;
        let up = self
            .up
            .project_threads(input, workspace_budget, kernel, 1)?;
        self.activate(&mut hidden, &up);
        approx::trim_activation(&mut hidden);
        finite(&hidden, "BF16 SwiGLU activation")?;
        let out = self
            .down
            .project_threads(&hidden, workspace_budget, kernel, 1)?;
        if census::enabled() {
            let _ = self.record_census(input, &hidden, &out, kernel, 1);
        }
        Ok(out)
    }
    /// SwiGLU of one element: `silu(gate) * up`.
    fn silu_gate(v: f32, u: f32) -> f32 {
        let sigmoid = if v >= 0. {
            1. / (1. + (-v).exp())
        } else {
            let e = v.exp();
            e / (1. + e)
        };
        (v * sigmoid) * u
    }
    /// SwiGLU: `silu(gate) * up`, elementwise.
    fn activate(&self, hidden: &mut [f32], up: &[f32]) {
        for (v, u) in hidden.iter_mut().zip(up) {
            *v = Self::silu_gate(*v, *u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dispatch_and_portable_have_identical_reductions_with_tails() {
        for n in [1, 7, 16, 31, 32, 33, 63, 64, 65, 255] {
            let bits: Vec<_> = (0..n * 3)
                .map(|i| [0x3c80, 0xbd00, 0x3d00, 0x8000, 1][i % 5])
                .collect();
            let t = Bf16Tensor::new(3, n, bits, n * 6).unwrap();
            let x: Vec<_> = (0..n).map(|i| ((i * 13 % 31) as f32 - 15.) / 31.).collect();
            let a = t.project(&x, 12, Bf16Kernel::Auto).unwrap();
            let b = t.project(&x, 12, Bf16Kernel::Portable).unwrap();
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn every_finite_bf16_bit_pattern_survives_admission() {
        let bits: Vec<_> = (0..=u16::MAX).filter(|&b| widen(b).is_finite()).collect();
        let t = Bf16Tensor::new(256, 255, bits.clone(), bits.len() * 2).unwrap();
        assert_eq!(t.bits(), bits);
    }
    #[test]
    fn malformed_weights_and_budget_are_rejected() {
        assert!(matches!(
            Bf16Tensor::new(usize::MAX, 2, vec![], usize::MAX),
            Err(EngineError::SizeOverflow)
        ));
        assert!(Bf16Tensor::new(0, 1, vec![], 0).is_err());
        assert!(Bf16Tensor::new(1, 2, vec![0], 4).is_err());
        assert!(matches!(
            Bf16Tensor::new(1, 2, vec![0; 2], 3),
            Err(EngineError::MemoryBudget { .. })
        ));
        for b in [0x7f80, 0x7fc0, 0xff80] {
            assert!(Bf16Tensor::new(1, 1, vec![b], 2).is_err());
        }
    }
    #[test]
    fn nonfinite_input_overflow_and_workspace_fail_without_panics() {
        let t = Bf16Tensor::new(1, 1, vec![0x7f7f], 2).unwrap();
        for k in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
            assert!(t.project(&[], 4, k).is_err());
            assert!(t.project(&[f32::NAN], 4, k).is_err());
            assert!(matches!(
                t.project(&[0.], 3, k),
                Err(EngineError::MemoryBudget { .. })
            ));
            assert!(matches!(
                t.project(&[2.], 4, k),
                Err(EngineError::NonFinite(_))
            ));
        }
    }
    #[test]
    fn expert_shape_budget_and_reference_agree_on_authored_input() {
        let tensor = |r, c| Bf16Tensor::new(r, c, vec![0x3c80; r * c], r * c * 2).unwrap();
        assert!(Bf16GatedExpert::new(tensor(3, 7), tensor(4, 7), tensor(7, 3), 1000).is_err());
        assert!(Bf16GatedExpert::new(tensor(3, 7), tensor(3, 7), tensor(7, 3), 125).is_err());
        let e = Bf16GatedExpert::new(tensor(3, 7), tensor(3, 7), tensor(7, 3), 126).unwrap();
        let x = [0.25; 7];
        let b = e.workspace_bytes().unwrap();
        assert!(e.execute(&x, b - 1, Bf16Kernel::Auto).is_err());
        let raw = |r, c| crate::Tensor::new(r, c, vec![widen(0x3c80); r * c]).unwrap();
        let gold = crate::gated::GatedExpert::new(raw(3, 7), raw(3, 7), raw(7, 3))
            .unwrap()
            .execute(&x, b)
            .unwrap();
        for v in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
            for (a, b) in e.execute(&x, b, v).unwrap().iter().zip(&gold) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * b.abs());
            }
        }
    }
    /// Finite words in [2^-7, 2^-6) of either sign, from a fixed linear congruential sequence.
    fn words(count: usize, seed: u32) -> Vec<u16> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) as u16 & 0x807f) | 0x3c00
            })
            .collect()
    }
    fn input(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 53.)
            .collect()
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }
    #[test]
    fn thread_count_never_changes_projection_bits() {
        // 1031 rows is not a multiple of any chunk, so the last chunk is short and the chunk
        // starts stay aligned to 16 rows; 1031 x 1024 is above the threading threshold.
        let t = Bf16Tensor::new(1031, 1024, words(1031 * 1024, 7), 1031 * 1024 * 2).unwrap();
        let x = input(1024);
        for kernel in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
            let single = bits(&t.project_threads(&x, 1 << 20, kernel, 1).unwrap());
            for threads in 2..=4 {
                let split = bits(&t.project_threads(&x, 1 << 20, kernel, threads).unwrap());
                assert_eq!(single, split, "{kernel:?} with {threads} threads");
            }
            assert_eq!(single, bits(&t.project(&x, 1 << 20, kernel).unwrap()));
        }
    }
    /// Helpers that spin for their next task before they park change when a share starts, not what it computes: the bits are those of parked helpers, for every thread count and after a pause longer than the spin.
    #[test]
    fn spinning_helpers_give_the_bits_of_parked_ones() {
        let t = Bf16Tensor::new(1031, 1024, words(1031 * 1024, 9), 1031 * 1024 * 2).unwrap();
        let x = input(1024);
        let single = bits(&t.project_threads(&x, 1 << 20, Bf16Kernel::Auto, 1).unwrap());
        set_helper_spin(100);
        for threads in 2..=4 {
            let split = bits(
                &t.project_threads(&x, 1 << 20, Bf16Kernel::Auto, threads)
                    .unwrap(),
            );
            assert_eq!(single, split, "{threads} threads, spinning");
            // The helpers that found no task in 100 us park; the next one wakes them as before.
            std::thread::sleep(std::time::Duration::from_millis(5));
            let again = bits(
                &t.project_threads(&x, 1 << 20, Bf16Kernel::Auto, threads)
                    .unwrap(),
            );
            assert_eq!(single, again, "{threads} threads, after a pause");
        }
        set_helper_spin(0);
        assert_eq!(
            single,
            bits(&t.project_threads(&x, 1 << 20, Bf16Kernel::Auto, 4).unwrap())
        );
    }
    #[test]
    fn thread_count_never_changes_expert_bits() {
        let tensor = |r, c, seed| Bf16Tensor::new(r, c, words(r * c, seed), r * c * 2).unwrap();
        let (hidden, size) = (1031, 1024);
        let expert = Bf16GatedExpert::new(
            tensor(hidden, size, 1),
            tensor(hidden, size, 2),
            tensor(size, hidden, 3),
            3 * hidden * size * 2,
        )
        .unwrap();
        let x = input(size);
        let budget = expert.workspace_bytes().unwrap();
        for kernel in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
            let single = bits(&expert.execute_threads(&x, budget, kernel, 1).unwrap());
            for threads in 2..=4 {
                let split = bits(&expert.execute_threads(&x, budget, kernel, threads).unwrap());
                assert_eq!(single, split, "{kernel:?} with {threads} threads");
            }
            assert_eq!(single, bits(&expert.execute(&x, budget, kernel).unwrap()));
        }
    }
    #[test]
    fn scoped_and_persistent_single_token_rows_give_the_same_bits() {
        let t = Bf16Tensor::new(1031, 1024, words(1031 * 1024, 11), 1031 * 1024 * 2).unwrap();
        let x = input(1024);
        let simd = Bf16Kernel::Auto.simd();
        let mut single = vec![0.; 1031];
        assert!(
            t.single_token_rows(&x, &mut single, simd, 1, false)
                .is_none()
        );
        for threads in 2..=4 {
            for scoped in [false, true] {
                let mut split = vec![0.; 1031];
                assert!(
                    t.single_token_rows(&x, &mut split, simd, threads, scoped)
                        .is_none()
                );
                assert_eq!(
                    bits(&single),
                    bits(&split),
                    "{threads} threads, scoped {scoped}"
                );
            }
        }
        assert_eq!(dense_handoff(), "persistent");
    }
    #[test]
    fn a_row_range_equals_the_same_rows_of_the_full_projection_for_any_thread_count() {
        let t = Bf16Tensor::new(1031, 1024, words(1031 * 1024, 13), 1031 * 1024 * 2).unwrap();
        let x = input(1024);
        let full = t.project_threads(&x, 1 << 20, Bf16Kernel::Auto, 1).unwrap();
        // Unaligned starts and a short final range, so chunks do not line up with 16 rows.
        for range in [0..1031, 0..257, 100..901, 515..1031, 1030..1031, 700..716] {
            for threads in 1..=4 {
                let part = t
                    .project_range(&x, 1 << 20, Bf16Kernel::Auto, range.clone(), threads)
                    .unwrap();
                assert_eq!(
                    bits(&part),
                    bits(&full[range.clone()]),
                    "{range:?} with {threads} threads"
                );
            }
        }
        // Four quarters concatenate to the whole.
        let quarter = 1031_usize.div_ceil(4);
        let mut joined = Vec::new();
        for start in (0..1031).step_by(quarter) {
            let range = start..(start + quarter).min(1031);
            joined.extend(
                t.project_range(&x, 1 << 20, Bf16Kernel::Auto, range, 2)
                    .unwrap(),
            );
        }
        assert_eq!(bits(&joined), bits(&full));
        // Empty ranges and ranges past the last row (1030) are refused.
        for bad in [0..0, 5..5, 0..1032, 1031..1032, 2000..3000] {
            let result = t.project_range(&x, 1 << 20, Bf16Kernel::Auto, bad.clone(), 2);
            assert!(result.is_err(), "{bad:?}");
        }
        assert!(
            t.project_range(&x[..5], 1 << 20, Bf16Kernel::Auto, 0..4, 2)
                .is_err()
        );
        assert!(
            t.project_range(&x, 4, Bf16Kernel::Auto, 0..2, 2).is_err(),
            "budget covers the returned rows"
        );
    }
    /// Exponent clusters like trained weights (about 6 exponents of either sign) plus `rare` of every hundred
    /// thousand words anywhere in the finite range.
    fn trained_like(count: usize, seed: u32, rare: u32) -> Vec<u16> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let a = state >> 8;
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let b = state >> 8;
                let exponent = if a % 100_000 < rare {
                    b % 255
                } else {
                    120 + b % 6
                } as u16;
                ((a >> 12) as u16 & 0x8000) | exponent << 7 | (b >> 12) as u16 & 0x7f
            })
            .collect()
    }
    fn pair(rows: usize, cols: usize, seed: u32, rare: u32) -> (Bf16Tensor, Bf16Tensor) {
        let words = trained_like(rows * cols, seed, rare);
        let budget = rows * cols * 2;
        (
            Bf16Tensor::new_with_layout(rows, cols, words.clone(), budget, ResidentLayout::Plain)
                .unwrap(),
            Bf16Tensor::new_with_layout(rows, cols, words, budget, ResidentLayout::Split12)
                .unwrap(),
        )
    }
    #[test]
    fn the_split_layout_is_bit_identical_for_any_threads_range_kernel_and_token_count() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        // 600 x 2048 is above the threaded size; 0.02% of the words are outside the 15-entry table.
        let (plain, split) = pair(600, 2048, 11, 0);
        let (plain_tail, split_tail) = pair(600, 2048, 12, 20);
        for (plain, split) in [(&plain, &split), (&plain_tail, &split_tail)] {
            assert_eq!(plain.layout(), ResidentLayout::Plain);
            assert_eq!(split.layout(), ResidentLayout::Split12);
            assert_eq!(split.bits(), plain.bits());
            let saved = 1. - split.resident_bytes() as f64 / plain.resident_bytes() as f64;
            assert!((0.2..0.26).contains(&saved), "{saved}");
            let x = input(2048);
            for kernel in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
                for threads in 1..=4 {
                    let want = plain
                        .project_threads(&x, usize::MAX, kernel, threads)
                        .unwrap();
                    let got = split
                        .project_threads(&x, usize::MAX, kernel, threads)
                        .unwrap();
                    assert_eq!(bits(&want), bits(&got), "{kernel:?} {threads}");
                    for range in [0..600, 5..77, 301..600, 599..600] {
                        let want = plain
                            .project_range(&x, usize::MAX, kernel, range.clone(), threads)
                            .unwrap();
                        let got = split
                            .project_range(&x, usize::MAX, kernel, range.clone(), threads)
                            .unwrap();
                        assert_eq!(bits(&want), bits(&got), "{kernel:?} {threads} {range:?}");
                    }
                }
            }
            for tokens in [1, 2, 5] {
                let xs: Vec<f32> = (0..tokens)
                    .flat_map(|t| input(2048).into_iter().map(move |v| v + t as f32 / 7.))
                    .collect();
                for threads in [1, 3] {
                    let (mut want, mut got) = (vec![0f32; tokens * 600], vec![0f32; tokens * 600]);
                    plain
                        .project_tokens_into(&xs, tokens, &mut want, Bf16Kernel::Auto, threads)
                        .unwrap();
                    split
                        .project_tokens_into(&xs, tokens, &mut got, Bf16Kernel::Auto, threads)
                        .unwrap();
                    assert_eq!(bits(&want), bits(&got), "tokens {tokens} threads {threads}");
                }
            }
        }
    }
    #[test]
    fn an_expert_of_split_matrices_matches_the_plain_expert_and_is_smaller() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let (n, h) = (1024, 640);
        let make = |layout| {
            let t = |rows, cols, seed| {
                Bf16Tensor::new_with_layout(
                    rows,
                    cols,
                    trained_like(rows * cols, seed, 0),
                    usize::MAX,
                    layout,
                )
                .unwrap()
            };
            Bf16GatedExpert::new(t(h, n, 1), t(h, n, 2), t(n, h, 3), usize::MAX).unwrap()
        };
        let (plain, split) = (make(ResidentLayout::Plain), make(ResidentLayout::Split12));
        assert_eq!(
            split.payload_bytes().unwrap(),
            plain.payload_bytes().unwrap()
        );
        assert!(split.resident_bytes().unwrap() * 100 < plain.resident_bytes().unwrap() * 80);
        let x = input(n);
        for threads in 1..=4 {
            let want = plain
                .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, threads)
                .unwrap();
            let got = split
                .execute_threads(&x, usize::MAX, Bf16Kernel::Auto, threads)
                .unwrap();
            assert_eq!(bits(&want), bits(&got), "threads {threads}");
        }
    }
    #[test]
    fn the_tile_decoded_for_more_tokens_at_once_gives_the_same_bits() {
        // The kernel decodes a tile for a group of tokens (2 by default; the laboratory raises it to 4): the group changes the time, not one bit, against
        // the tokens one by one and against the group of two, for every count of tokens, with and without escaped weights.
        let (n, h) = (1024, 640);
        let words = |rows, cols, seed, rare: bool| {
            let mut w = trained_like(rows * cols, seed, 0);
            if rare {
                for (i, v) in w.iter_mut().enumerate().step_by(2999) {
                    *v = (*v & 0x8000) | ((100 + (i / 2999) as u16 % 22) << 7) | (*v & 0x7f);
                }
            }
            Bf16Tensor::new_with_layout(rows, cols, w, usize::MAX, ResidentLayout::Split12).unwrap()
        };
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        for rare in [false, true] {
            let expert = Bf16GatedExpert::new(
                words(h, n, 1, rare),
                words(h, n, 2, rare),
                words(n, h, 3, rare),
                usize::MAX,
            )
            .unwrap();
            for tokens in [1usize, 2, 3, 4, 5, 6, 7, 8, 11, 13] {
                let inputs: Vec<f32> = (0..tokens)
                    .flat_map(|t| {
                        input(n)
                            .into_iter()
                            .map(move |v| v * (1. + t as f32 / 3.) - t as f32 / 17.)
                    })
                    .collect();
                let alone: Vec<Vec<f32>> = (0..tokens)
                    .map(|t| {
                        expert
                            .execute_threads(
                                &inputs[t * n..(t + 1) * n],
                                usize::MAX,
                                Bf16Kernel::Auto,
                                1,
                            )
                            .unwrap()
                    })
                    .collect();
                for group in [2usize, 3, 4, 1] {
                    set_token_group(group);
                    for threads in [1usize, 2, 4] {
                        let got = expert
                            .execute_tokens_threads(
                                &inputs,
                                tokens,
                                usize::MAX,
                                Bf16Kernel::Auto,
                                threads,
                            )
                            .unwrap();
                        for (t, want) in alone.iter().enumerate() {
                            assert_eq!(
                                bits(want),
                                bits(&got[t * n..(t + 1) * n]),
                                "rare {rare} tokens {tokens} group {group} threads {threads} token {t}"
                            );
                        }
                    }
                }
            }
        }
        set_token_group(2);
    }
    #[test]
    fn several_tokens_through_an_expert_equal_the_tokens_one_by_one_for_any_layout_threads_and_kernel()
     {
        for layout in [ResidentLayout::Plain, ResidentLayout::Split12] {
            let (n, h) = (1024, 640);
            let make = |seed: u32, rare: u32| {
                let t = |rows, cols, seed| {
                    Bf16Tensor::new_with_layout(
                        rows,
                        cols,
                        {
                            let mut words = trained_like(rows * cols, seed, 0);
                            // Words of other, moderate exponents: outside the table, not overflowing.
                            for (i, w) in words.iter_mut().enumerate().step_by(if rare == 0 {
                                usize::MAX
                            } else {
                                2999
                            }) {
                                *w = (*w & 0x8000)
                                    | ((100 + (i / 2999) as u16 % 22) << 7)
                                    | (*w & 0x7f);
                            }
                            words
                        },
                        usize::MAX,
                        layout,
                    )
                    .unwrap()
                };
                Bf16GatedExpert::new(
                    t(h, n, seed),
                    t(h, n, seed + 1),
                    t(n, h, seed + 2),
                    usize::MAX,
                )
                .unwrap()
            };
            for (expert, label) in [(make(1, 0), "clean"), (make(4, 20), "escapes")] {
                if layout == ResidentLayout::Split12
                    && (!std::arch::is_x86_feature_detected!("avx2")
                        || !std::arch::is_x86_feature_detected!("fma"))
                {
                    continue;
                }
                for kernel in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
                    // The portable kernel is slow in a debug build: one count is enough there.
                    let counts: &[usize] = if kernel == Bf16Kernel::Auto {
                        &[1, 2, 3, 4, 5, 8, 13]
                    } else {
                        &[3]
                    };
                    for &tokens in counts {
                        let inputs: Vec<f32> = (0..tokens)
                            .flat_map(|t| {
                                input(n)
                                    .into_iter()
                                    .map(move |v| v * (1. + t as f32 / 3.) - t as f32 / 17.)
                            })
                            .collect();
                        for threads in [1usize, 2, 4] {
                            let got = expert
                                .execute_tokens_threads(
                                    &inputs,
                                    tokens,
                                    usize::MAX,
                                    kernel,
                                    threads,
                                )
                                .unwrap();
                            assert_eq!(got.len(), tokens * n);
                            for t in 0..tokens {
                                let want = expert
                                    .execute_threads(
                                        &inputs[t * n..(t + 1) * n],
                                        usize::MAX,
                                        kernel,
                                        1,
                                    )
                                    .unwrap();
                                assert_eq!(
                                    bits(&got[t * n..(t + 1) * n]),
                                    bits(&want),
                                    "{layout:?} {label} {kernel:?} tokens {tokens} threads {threads} token {t}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn expert_token_counts_and_budgets_are_bounded() {
        let (n, h) = (128, 64);
        let t = |rows, cols, seed| {
            Bf16Tensor::new_with_layout(
                rows,
                cols,
                trained_like(rows * cols, seed, 0),
                usize::MAX,
                ResidentLayout::Plain,
            )
            .unwrap()
        };
        let expert = Bf16GatedExpert::new(t(h, n, 1), t(h, n, 2), t(n, h, 3), usize::MAX).unwrap();
        let x = vec![0.25f32; 3 * n];
        assert!(
            expert
                .execute_tokens_threads(&x, 0, usize::MAX, Bf16Kernel::Auto, 1)
                .is_err()
        );
        assert!(
            expert
                .execute_tokens_threads(&x, MAX_EXPERT_TOKENS + 1, usize::MAX, Bf16Kernel::Auto, 1)
                .is_err()
        );
        // The input must hold exactly that many rows, finite; the workspace grows with the tokens.
        assert!(
            expert
                .execute_tokens_threads(&x[..2 * n], 3, usize::MAX, Bf16Kernel::Auto, 1)
                .is_err()
        );
        let mut bad = x.clone();
        bad[n + 3] = f32::NAN;
        assert!(
            expert
                .execute_tokens_threads(&bad, 3, usize::MAX, Bf16Kernel::Auto, 1)
                .is_err()
        );
        let one = expert.workspace_bytes().unwrap();
        assert!(
            expert
                .execute_tokens_threads(&x, 3, 3 * one - 1, Bf16Kernel::Auto, 1)
                .is_err()
        );
        assert!(
            expert
                .execute_tokens_threads(&x, 3, 3 * one, Bf16Kernel::Auto, 1)
                .is_ok()
        );
    }
    #[test]
    fn the_planning_estimate_covers_what_a_qualifying_matrix_occupies_and_stays_close() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        for (rows, cols) in [(64, 128), (4, 32), (300, 96), (1024, 512), (512, 2048)] {
            let t = Bf16Tensor::new_with_layout(
                rows,
                cols,
                trained_like(rows * cols, 3, 20),
                usize::MAX,
                ResidentLayout::Split12,
            )
            .unwrap();
            if t.layout() != ResidentLayout::Split12 {
                continue;
            }
            let estimate = estimated_matrix_resident_bytes(rows, cols);
            assert!(t.resident_bytes() <= estimate, "{rows}x{cols}");
            assert!(estimate * 100 <= t.resident_bytes() * 103, "{rows}x{cols}");
        }
        // Without a shape the layout can tile the estimate is the plain size; an expert adds its three matrices.
        assert_eq!(estimated_matrix_resident_bytes(10, 33), 10 * 33 * 2);
        assert_eq!(
            estimated_expert_resident_bytes(128, 64),
            2 * estimated_matrix_resident_bytes(64, 128) + estimated_matrix_resident_bytes(128, 64)
        );
    }
    /// The shard of an owner of Qwen3-30B-A3B in a ring of sixteen with every expert on two owners: 768 experts of 3 x 768 x 2048 BF16 words. The second campaign
    /// gave the owners OLMoE's 2400 MiB and stopped at their start (`entire resident shard does not fit the decoded payload budget`, ADR 0098).
    #[test]
    fn the_shard_of_a_qwen3_owner_needs_more_than_2400_mib_and_fits_6144() {
        if !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let (input, hidden, experts) = (2048_usize, 768_usize, 768_usize);
        let plain_expert = 3 * input * hidden * 2;
        let planned = estimated_expert_resident_bytes(input, hidden) * (experts - 1) + plain_expert;
        assert!(planned > 2400 << 20, "{planned}");
        assert!(planned <= 6144 << 20, "{planned}");
        // The job checks that the split layout takes at most 80 per cent of the BF16 words.
        assert!(planned * 100 <= experts * plain_expert * 80, "{planned}");
    }
    #[test]
    fn matrices_that_do_not_qualify_stay_plain_even_when_the_split_layout_is_requested() {
        let split = ResidentLayout::Split12;
        // Columns not a multiple of 32, a heavy tail of exponents, and tiny matrices that save nothing.
        for (rows, cols, rare) in [(4, 48, 0), (64, 1024, 2000), (1, 32, 0)] {
            let t = Bf16Tensor::new_with_layout(
                rows,
                cols,
                trained_like(rows * cols, 5, rare),
                usize::MAX,
                split,
            )
            .unwrap();
            assert_eq!(
                t.layout(),
                ResidentLayout::Plain,
                "{rows}x{cols} rare {rare}"
            );
        }
        assert_eq!(
            resident_layout(),
            ResidentLayout::Split12,
            "the split layout is the default"
        );
        assert_eq!(ResidentLayout::Split12.name(), "split12");
    }
    #[test]
    fn small_matrices_and_out_of_range_budgets_run_the_sequential_kernel() {
        let t = Bf16Tensor::new(5, 7, words(35, 9), 70).unwrap();
        let x = input(7);
        let single = bits(&t.project_threads(&x, 20, Bf16Kernel::Auto, 1).unwrap());
        for threads in [0, 2, 4, 9] {
            let got = bits(
                &t.project_threads(&x, 20, Bf16Kernel::Auto, threads)
                    .unwrap(),
            );
            assert_eq!(single, got);
        }
        // Errors keep their order and kind with threads requested.
        assert!(matches!(
            t.project_threads(&x[..6], 20, Bf16Kernel::Auto, 2),
            Err(EngineError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            t.project_threads(&x, 19, Bf16Kernel::Auto, 2),
            Err(EngineError::MemoryBudget { .. })
        ));
    }
    #[test]
    fn expert_threads_default_to_the_available_cpus_and_the_override_is_bounded() {
        let n = expert_threads();
        assert!((1..=crate::threads::DEFAULT_EXPERT_THREADS).contains(&n));
        assert_eq!(n, crate::threads::default_expert_threads());
        // The experts may use more CPUs than the dense projections, never more than they are given and never more than the override accepts.
        assert!(crate::threads::default_threads() <= n);
        const { assert!(crate::threads::DEFAULT_EXPERT_THREADS <= MAX_THREADS) };
        // Invalid values are rejected without pinning anything for the rest of the process.
        for bad in [0, 5, usize::MAX] {
            assert!(set_expert_threads_override(bad).is_err());
        }
        assert_eq!(expert_threads(), n);
    }
}
