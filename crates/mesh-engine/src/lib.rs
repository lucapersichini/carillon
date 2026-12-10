//! Deterministic synthetic MoE. Budget estimates payload and one reference/blocked inference workspace,
//! excluding allocator bookkeeping, stacks, caller allocations and custom backends.
// Fixed-size chunk iterators are kept as written: the kernels' arithmetic order is what was measured and checked.
#![allow(clippy::chunks_exact_to_as_chunks)]
use std::{error::Error, fmt, mem::size_of};
pub type Result<T> = std::result::Result<T, EngineError>;
#[cfg(feature = "bf16-cpu")]
pub mod bf16;
pub mod choice;
pub mod cores;
#[cfg(feature = "faer-cpu")]
mod faer_cpu;
#[cfg(feature = "faer-cpu")]
pub use faer_cpu::singular_values;
#[cfg(feature = "faer-cpu")]
mod lowrank;
#[cfg(feature = "faer-cpu")]
pub use lowrank::{
    InputBasis, Moment, MomentEntry, RankReport, SITE_ATTENTION, SITE_EXPERT_INPUT, SPLIT_FIT,
    SPLIT_TEST, Sample, gram_accumulate, low_rank_factors, moment_index, read_moment, read_samples,
    weighted_ranks, write_moments, write_samples,
};
mod linear;
#[cfg(any(feature = "faer-cpu", feature = "bf16-cpu"))]
mod threads;
pub use linear::{DenseWeights, ProjectionKernel, dense_profile, set_dense_profile};
#[cfg(feature = "parallel-cpu")]
mod local_pool;
#[cfg(feature = "parallel-cpu")]
pub use local_pool::LocalExpertPool;
mod attend_group;
// Attention over streams of positions (ADR 0100, PERF-173): checked by its tests and timed, not yet called by the owners' protocol.
#[allow(dead_code)]
mod attend_split;
// The pieces of a hybrid Mamba-2 / squared-ReLU MoE model (ADR 0100, PERF-174 to PERF-176): BF16 row kernels, one owner's share of a Mamba-2 layer and a squared-ReLU expert with the zero
// neurons skipped; checked by their tests and timed, not yet called by the owners' protocol.
pub mod allreduce;
pub mod exact;
pub mod fine;
pub mod fp16;
#[cfg(test)]
mod hybrid_emulator;
pub mod hybrid_owner;
pub mod intmat;
pub mod mamba2;
pub mod nemotron;
pub mod nemotron_ring;
mod output;
pub mod overlapped;
mod pool;
pub mod q8;
pub mod wire_choice;
pub use pool::set_spin as set_pool_spin;
mod prefill;
pub mod profile;
pub mod qwen36;
pub mod read_ahead;
pub mod relu2;
mod rowkernels;
pub use output::OutputHead;
pub use prefill::{
    AttentionConfig, AttentionSession, CausalAttention, HeadRange, OutRows, PendingKv, QkvRows,
    QkvTokens, RmsNorm, add_residual, gather_embeddings,
};
#[cfg(feature = "bf16-cpu")]
pub use prefill::{dense_lowbit, set_dense_lowbit};
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    InvalidConfig(&'static str),
    DimensionMismatch {
        expected: usize,
        actual: usize,
    },
    NonFinite(&'static str),
    SizeOverflow,
    MemoryBudget {
        required: usize,
        budget: usize,
    },
    AllocationFailed,
    UnknownExpert(usize),
    /// A caller-supplied source of projection rows failed (for example a peer that holds some rows).
    Provider(String),
}
impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid configuration: {s}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected {expected} elements, got {actual}")
            }
            Self::NonFinite(s) => write!(f, "nonfinite value in {s}"),
            Self::SizeOverflow => write!(f, "size overflow"),
            Self::MemoryBudget { required, budget } => write!(
                f,
                "estimated peak requires {required} bytes, budget is {budget}"
            ),
            Self::AllocationFailed => write!(f, "allocation failed"),
            Self::UnknownExpert(id) => write!(f, "unknown expert {id}"),
            Self::Provider(s) => write!(f, "projection rows provider failed: {s}"),
        }
    }
}
impl Error for EngineError {}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(EngineError::SizeOverflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(EngineError::SizeOverflow)
}
fn finite(v: &[f32], stage: &'static str) -> Result<()> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(EngineError::NonFinite(stage))
    }
}
fn vector_with(len: usize, mut make: impl FnMut() -> f32) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| EngineError::AllocationFailed)?;
    for _ in 0..len {
        v.push(make());
    }
    Ok(v)
}
/// Owned row-major checked finite f32 matrix.
#[derive(Clone, Debug)]
pub struct Tensor {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}
impl Tensor {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(EngineError::InvalidConfig(
                "positive tensor dimensions required",
            ));
        }
        let expected = mul(rows, cols)?;
        if data.len() != expected {
            return Err(EngineError::DimensionMismatch {
                expected,
                actual: data.len(),
            });
        }
        finite(&data, "tensor")?;
        Ok(Self { rows, cols, data })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}
/// W2 * ReLU(W1 * x + b1) + b2.
#[derive(Clone, Debug)]
pub struct ExpertWeights {
    w1: Tensor,
    b1: Vec<f32>,
    w2: Tensor,
    b2: Vec<f32>,
}
impl ExpertWeights {
    pub fn new(w1: Tensor, b1: Vec<f32>, w2: Tensor, b2: Vec<f32>) -> Result<Self> {
        if w2.rows != w1.cols || w2.cols != w1.rows {
            return Err(EngineError::InvalidConfig("FFN matrix dimensions disagree"));
        }
        for (expected, actual) in [(w1.rows, b1.len()), (w2.rows, b2.len())] {
            if expected != actual {
                return Err(EngineError::DimensionMismatch { expected, actual });
            }
        }
        finite(&b1, "hidden bias")?;
        finite(&b2, "output bias")?;
        Ok(Self { w1, b1, w2, b2 })
    }
    pub fn input_size(&self) -> usize {
        self.w1.cols
    }
    pub fn hidden_size(&self) -> usize {
        self.w1.rows
    }
    pub fn w1(&self) -> &Tensor {
        &self.w1
    }
    pub fn w2(&self) -> &Tensor {
        &self.w2
    }
    pub fn b1(&self) -> &[f32] {
        &self.b1
    }
    pub fn b2(&self) -> &[f32] {
        &self.b2
    }
}
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &str;
    fn execute_expert(&self, expert: &ExpertWeights, input: &[f32]) -> Result<Vec<f32>>;
}
#[derive(Debug, Default)]
pub struct ReferenceBackend;
#[derive(Debug, Default)]
pub struct BlockedBackend;
fn dot_reference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |s, (a, b)| s + a * b)
}
// Four independent accumulators; experimental portable kernel, not a claim of SIMD.
fn dot_blocked(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.; 4];
    let end = a.len() / 4 * 4;
    for i in (0..end).step_by(4) {
        sums[0] += a[i] * b[i];
        sums[1] += a[i + 1] * b[i + 1];
        sums[2] += a[i + 2] * b[i + 2];
        sums[3] += a[i + 3] * b[i + 3];
    }
    let mut s = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for i in end..a.len() {
        s += a[i] * b[i];
    }
    s
}
fn execute(
    expert: &ExpertWeights,
    input: &[f32],
    dot: fn(&[f32], &[f32]) -> f32,
) -> Result<Vec<f32>> {
    if input.len() != expert.input_size() {
        return Err(EngineError::DimensionMismatch {
            expected: expert.input_size(),
            actual: input.len(),
        });
    }
    finite(input, "input")?;
    let mut hidden = vector_with(expert.hidden_size(), || 0.)?;
    for (i, row) in expert.w1.data.chunks_exact(expert.input_size()).enumerate() {
        let v = dot(row, input) + expert.b1[i];
        if !v.is_finite() {
            return Err(EngineError::NonFinite("hidden activation"));
        }
        hidden[i] = v.max(0.);
    }
    let mut output = vector_with(expert.input_size(), || 0.)?;
    for (i, row) in expert
        .w2
        .data
        .chunks_exact(expert.hidden_size())
        .enumerate()
    {
        output[i] = dot(row, &hidden) + expert.b2[i];
    }
    finite(&output, "expert output")?;
    Ok(output)
}
impl ComputeBackend for ReferenceBackend {
    fn name(&self) -> &str {
        "rust-reference-f32"
    }
    fn execute_expert(&self, e: &ExpertWeights, x: &[f32]) -> Result<Vec<f32>> {
        execute(e, x, dot_reference)
    }
}
impl ComputeBackend for BlockedBackend {
    fn name(&self) -> &str {
        "rust-blocked-f32"
    }
    fn execute_expert(&self, e: &ExpertWeights, x: &[f32]) -> Result<Vec<f32>> {
        execute(e, x, dot_blocked)
    }
}
/// Borrowed acquisition keeps the immutable weights resident during execution.
pub trait ExpertStorage {
    fn acquire(&self, id: usize) -> Result<&ExpertWeights>;
    fn resident_bytes(&self) -> usize;
}
#[derive(Debug)]
pub struct RamStorage {
    experts: Vec<ExpertWeights>,
    bytes: usize,
}
impl ExpertStorage for RamStorage {
    fn acquire(&self, id: usize) -> Result<&ExpertWeights> {
        self.experts.get(id).ok_or(EngineError::UnknownExpert(id))
    }
    fn resident_bytes(&self) -> usize {
        self.bytes
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    pub expert: usize,
    pub weight: f32,
}
pub trait ExpertScheduler {
    fn order<'a>(&self, routes: &'a [Route]) -> &'a [Route];
}
#[derive(Debug, Default)]
pub struct LocalScheduler;
impl ExpertScheduler for LocalScheduler {
    fn order<'a>(&self, routes: &'a [Route]) -> &'a [Route] {
        routes
    }
}
#[derive(Clone, Debug)]
pub struct Config {
    pub experts: usize,
    pub top_k: usize,
    pub input_size: usize,
    pub hidden_size: usize,
    pub seed: u64,
    pub memory_budget_bytes: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            experts: 32,
            top_k: 2,
            input_size: 64,
            hidden_size: 256,
            seed: 42,
            memory_budget_bytes: 512 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
pub struct Model {
    config: Config,
    router: Tensor,
    storage: RamStorage,
    peak_bytes: usize,
}
impl Model {
    pub fn new(config: Config) -> Result<Self> {
        let (resident, peak) = memory_sizes(&config)?;
        if peak > config.memory_budget_bytes {
            return Err(EngineError::MemoryBudget {
                required: peak,
                budget: config.memory_budget_bytes,
            });
        }
        let router = synthetic::make_router(&config)?;
        let mut experts = Vec::new();
        experts
            .try_reserve_exact(config.experts)
            .map_err(|_| EngineError::AllocationFailed)?;
        for id in 0..config.experts {
            experts.push(generate_expert(&config, id)?);
        }
        let router_bytes = mul(mul(config.experts, config.input_size)?, size_of::<f32>())?;
        Ok(Self {
            config,
            router,
            storage: RamStorage {
                experts,
                bytes: resident - router_bytes,
            },
            peak_bytes: peak,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Hash actual f32 weights, router and execution semantics in canonical order.
    /// This is content identification, not proof of a remote peer's computation.
    pub fn fingerprint(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(b"mesh-moe/synthetic-ffn-relu-f32/v1\0");
        for dimension in [
            self.config.experts,
            self.config.top_k,
            self.config.input_size,
            self.config.hidden_size,
        ] {
            hash.update((dimension as u64).to_be_bytes());
        }
        for value in &self.router.data {
            hash.update(value.to_bits().to_be_bytes());
        }
        for expert in &self.storage.experts {
            for values in [expert.w1.data(), expert.b1(), expert.w2.data(), expert.b2()] {
                for value in values {
                    hash.update(value.to_bits().to_be_bytes());
                }
            }
        }
        hash.finalize().into()
    }
    /// Expert weights, biases and router payload; not process RSS.
    pub fn resident_bytes(&self) -> usize {
        self.storage.resident_bytes() + self.router.data.len() * size_of::<f32>()
    }
    /// One sequential reference/blocked inference; matrix packing and concurrent calls are extra.
    pub fn estimated_peak_bytes(&self) -> usize {
        self.peak_bytes
    }
    pub fn storage(&self) -> &dyn ExpertStorage {
        &self.storage
    }
    pub fn input(&self) -> Vec<f32> {
        synthetic::input(&self.config)
    }
    pub fn routes(&self, input: &[f32]) -> Result<Vec<Route>> {
        synthetic::routes(&self.config, &self.router, input)
    }
    pub fn infer(&self, input: &[f32], backend: &dyn ComputeBackend) -> Result<Vec<f32>> {
        let routes = self.routes(input)?;
        let mut output = vector_with(self.config.input_size, || 0.)?;
        for route in LocalScheduler.order(&routes) {
            let expert_output =
                backend.execute_expert(self.storage.acquire(route.expert)?, input)?;
            aggregate(&mut output, &expert_output, route.weight)?;
        }
        finite(&output, "aggregated output")?;
        Ok(output)
    }
}
fn memory_sizes(c: &Config) -> Result<(usize, usize)> {
    if c.experts == 0 || c.input_size == 0 || c.hidden_size == 0 {
        return Err(EngineError::InvalidConfig(
            "positive expert count and dimensions required",
        ));
    }
    if c.top_k == 0 || c.top_k > c.experts {
        return Err(EngineError::InvalidConfig("top-k must be in 1..=experts"));
    }
    let per_expert = add(
        mul(2, mul(c.input_size, c.hidden_size)?)?,
        add(c.input_size, c.hidden_size)?,
    )?;
    let resident = mul(
        add(mul(c.experts, per_expert)?, mul(c.experts, c.input_size)?)?,
        size_of::<f32>(),
    )?;
    let metadata = add(
        size_of::<Model>(),
        mul(c.experts, size_of::<ExpertWeights>())?,
    )?;
    // Route capacity survives truncation; unstable sort needs no heap scratch.
    let workspace = add(
        mul(c.experts, size_of::<Route>())?,
        mul(add(mul(2, c.input_size)?, c.hidden_size)?, size_of::<f32>())?,
    )?;
    Ok((resident, add(add(resident, metadata)?, workspace)?))
}
fn select_routes(mut logits: Vec<Route>, top_k: usize) -> Vec<Route> {
    select_routes_in_place(&mut logits, top_k);
    logits
}
fn select_routes_in_place(logits: &mut Vec<Route>, top_k: usize) {
    logits.sort_unstable_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then_with(|| a.expert.cmp(&b.expert))
    });
    logits.truncate(top_k);
    let max = logits[0].weight;
    let mut sum = 0.;
    for r in logits.iter_mut() {
        r.weight = (r.weight - max).exp();
        sum += r.weight;
    }
    for r in logits.iter_mut() {
        r.weight /= sum;
    }
}
fn aggregate(output: &mut [f32], expert_output: &[f32], weight: f32) -> Result<()> {
    if output.len() != expert_output.len() {
        return Err(EngineError::DimensionMismatch {
            expected: output.len(),
            actual: expert_output.len(),
        });
    }
    finite(expert_output, "backend output")?;
    for (out, value) in output.iter_mut().zip(expert_output) {
        *out += weight * value;
    }
    Ok(())
}
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn weight(&mut self, scale: f32) -> f32 {
        let u = (self.next() >> 40) as f32 / 16_777_216.;
        (u * 2. - 1.) * scale
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn small() -> Config {
        Config {
            experts: 16,
            top_k: 2,
            input_size: 7,
            hidden_size: 13,
            seed: 42,
            memory_budget_bytes: 1_000_000,
        }
    }
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 1e-6 + 1e-5 * a.abs(), "{a} != {b}");
        }
    }
    #[test]
    fn analytic_ffn() {
        let e = ExpertWeights::new(
            Tensor::new(3, 2, vec![1., 0., 0., 1., -1., -1.]).unwrap(),
            vec![0., 1., 0.],
            Tensor::new(2, 3, vec![1., 2., 3., -1., 0., 1.]).unwrap(),
            vec![0.5, -0.5],
        )
        .unwrap();
        for b in [&ReferenceBackend as &dyn ComputeBackend, &BlockedBackend] {
            assert_eq!(b.execute_expert(&e, &[2., -3.]).unwrap(), vec![5.5, -1.5]);
        }
    }
    #[test]
    fn router_top_k_ties_and_softmax() {
        let r = select_routes(
            vec![
                Route {
                    expert: 3,
                    weight: 4.,
                },
                Route {
                    expert: 2,
                    weight: 5.,
                },
                Route {
                    expert: 1,
                    weight: 5.,
                },
            ],
            2,
        );
        assert_eq!(
            r,
            vec![
                Route {
                    expert: 1,
                    weight: 0.5
                },
                Route {
                    expert: 2,
                    weight: 0.5
                }
            ]
        );
        let r = select_routes(
            vec![
                Route {
                    expert: 0,
                    weight: 1000.,
                },
                Route {
                    expert: 1,
                    weight: 999.,
                },
            ],
            2,
        );
        close(&[r[0].weight, r[1].weight], &[0.7310586, 0.26894143]);
        assert!((r.iter().map(|r| r.weight).sum::<f32>() - 1.).abs() < 1e-6);
    }
    #[test]
    fn weighted_aggregation() {
        let mut o = [0., 0.];
        aggregate(&mut o, &[2., -4.], 0.25).unwrap();
        aggregate(&mut o, &[6., 8.], 0.75).unwrap();
        assert_eq!(o, [5., 5.]);
        assert!(aggregate(&mut o, &[1.], 1.).is_err());
    }
    #[test]
    fn seed_reproduces_weights_routes_outputs() {
        let a = Model::new(small()).unwrap();
        let b = Model::new(small()).unwrap();
        assert_eq!(a.input(), b.input());
        assert_eq!(a.router.data, b.router.data);
        for id in 0..a.config.experts {
            assert_eq!(
                a.storage.acquire(id).unwrap().w1.data,
                b.storage.acquire(id).unwrap().w1.data
            );
        }
        assert_eq!(a.routes(&a.input()).unwrap(), b.routes(&b.input()).unwrap());
        assert_eq!(
            a.infer(&a.input(), &ReferenceBackend).unwrap(),
            b.infer(&b.input(), &ReferenceBackend).unwrap()
        );
        let mut c = small();
        c.seed += 1;
        assert_ne!(
            a.infer(&a.input(), &ReferenceBackend).unwrap(),
            Model::new(c)
                .unwrap()
                .infer(&a.input(), &ReferenceBackend)
                .unwrap()
        );
    }
    #[test]
    fn backends_match_multiple_shapes() {
        for (input_size, hidden_size) in [(1, 1), (4, 8), (7, 13), (64, 128), (128, 256)] {
            let m = Model::new(Config {
                input_size,
                hidden_size,
                memory_budget_bytes: 100_000_000,
                ..small()
            })
            .unwrap();
            let x = m.input();
            close(
                &m.infer(&x, &ReferenceBackend).unwrap(),
                &m.infer(&x, &BlockedBackend).unwrap(),
            );
        }
    }
    #[test]
    fn zero_input_and_k_boundaries() {
        let mut c = small();
        c.top_k = 1;
        let a = Model::new(c.clone()).unwrap();
        assert_eq!(
            a.routes(&vec![0.; c.input_size]).unwrap(),
            vec![Route {
                expert: 0,
                weight: 1.
            }]
        );
        c.top_k = c.experts;
        let a = Model::new(c.clone()).unwrap();
        let r = a.routes(&vec![0.; c.input_size]).unwrap();
        assert_eq!(r.len(), c.experts);
        for (id, r) in r.iter().enumerate() {
            assert_eq!(r.expert, id);
            assert_eq!(r.weight, 1. / c.experts as f32);
        }
    }
    #[test]
    fn budget_checked_before_allocation() {
        let m = Model::new(small()).unwrap();
        let payload = 16 * (2 * 7 * 13 + 13 + 7 + 7) * 4;
        assert_eq!(m.resident_bytes(), payload);
        assert!(m.estimated_peak_bytes() > payload);
        let mut c = small();
        c.memory_budget_bytes = m.estimated_peak_bytes() - 1;
        assert!(matches!(
            Model::new(c),
            Err(EngineError::MemoryBudget { .. })
        ));
        let mut c = small();
        c.memory_budget_bytes = m.estimated_peak_bytes();
        assert!(Model::new(c).is_ok());
        let mut c = small();
        c.input_size = usize::MAX;
        assert!(matches!(Model::new(c), Err(EngineError::SizeOverflow)));
    }
    #[test]
    fn invalid_config_inputs_tensors() {
        for (experts, top_k, input_size, hidden_size) in [
            (0, 1, 2, 2),
            (2, 0, 2, 2),
            (2, 3, 2, 2),
            (2, 1, 0, 2),
            (2, 1, 2, 0),
        ] {
            assert!(
                Model::new(Config {
                    experts,
                    top_k,
                    input_size,
                    hidden_size,
                    ..small()
                })
                .is_err()
            );
        }
        assert!(Tensor::new(2, 2, vec![0.; 3]).is_err());
        assert!(Tensor::new(1, 1, vec![f32::NAN]).is_err());
        assert!(Tensor::new(usize::MAX, 2, vec![]).is_err());
        let m = Model::new(small()).unwrap();
        assert!(m.infer(&[0.], &ReferenceBackend).is_err());
        assert!(m.routes(&[f32::INFINITY; 7]).is_err());
        assert!(m.storage.acquire(16).is_err());
    }
    #[test]
    fn splitmix_reference_vectors() {
        let mut r = SplitMix64(0);
        assert_eq!(r.next(), 0xe220a8397b1dcdaf);
        assert_eq!(r.next(), 0x6e789e6aa1b965f4);
        assert_eq!(r.next(), 0x06c45d188009454f);
    }
    #[test]
    fn backend_output_validated() {
        struct Bad;
        impl ComputeBackend for Bad {
            fn name(&self) -> &str {
                "bad"
            }
            fn execute_expert(&self, _: &ExpertWeights, _: &[f32]) -> Result<Vec<f32>> {
                Ok(vec![f32::NAN; 7])
            }
        }
        let m = Model::new(small()).unwrap();
        assert!(m.infer(&m.input(), &Bad).is_err());
    }
}

mod matrix;
pub use matrix::MatrixBackend;

#[cfg(test)]
mod fingerprint_tests {
    use super::*;
    fn config() -> Config {
        Config {
            experts: 4,
            top_k: 2,
            input_size: 3,
            hidden_size: 5,
            ..Config::default()
        }
    }
    #[test]
    fn fingerprint_is_stable_and_excludes_memory_budget() {
        let a = Model::new(config()).unwrap();
        let b = Model::new(Config {
            memory_budget_bytes: 1024 * 1024,
            ..config()
        })
        .unwrap();
        assert_eq!(a.fingerprint(), b.fingerprint());
        assert_ne!(
            a.fingerprint(),
            Model::new(Config {
                seed: 43,
                ..config()
            })
            .unwrap()
            .fingerprint()
        );
        assert_ne!(
            a.fingerprint(),
            Model::new(Config {
                top_k: 1,
                ..config()
            })
            .unwrap()
            .fingerprint()
        );
    }
    #[test]
    fn fingerprint_includes_router_and_all_expert_tensors() {
        let mut model = Model::new(config()).unwrap();
        let baseline = model.fingerprint();
        model.router.data[0] += 1.;
        assert_ne!(baseline, model.fingerprint());
        for tensor in 0..4 {
            let mut model = Model::new(config()).unwrap();
            let expert = &mut model.storage.experts[3];
            let value = match tensor {
                0 => &mut expert.w1.data[0],
                1 => &mut expert.b1[0],
                2 => &mut expert.w2.data[0],
                _ => &mut expert.b2[0],
            };
            *value += 1.;
            assert_ne!(baseline, model.fingerprint());
        }
    }
}

pub mod gated;
mod synthetic;
mod workspace;
pub use synthetic::{SyntheticRouter, expert_payload_bytes, generate_expert, trace_input};
pub use workspace::{InferenceWorkspace, WorkspaceBackend, WorkspaceMode};
