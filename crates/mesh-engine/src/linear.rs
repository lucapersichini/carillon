//! Explicit dense projection policy; default arithmetic remains ordered reference.
use crate::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Laboratory profile of the dense projections: nanoseconds and calls spent in the BF16 projections of the attention
/// (`bf16`) and in the F32 ones (`f32`, the router and any F32 dense weights). Off by default; the owned-cloud examples
/// switch it on to say where the time of a token outside the experts goes. One relaxed load per call when off.
static PROFILE_ON: AtomicBool = AtomicBool::new(false);
static PROFILE: [[AtomicU64; 2]; 2] = [
    [AtomicU64::new(0), AtomicU64::new(0)],
    [AtomicU64::new(0), AtomicU64::new(0)],
];

pub fn set_dense_profile(on: bool) {
    PROFILE_ON.store(on, Ordering::Relaxed);
}

/// `[(nanoseconds, calls); 2]` for the BF16 and the F32 dense projections since the process started.
pub fn dense_profile() -> [(u64, u64); 2] {
    let read = |kind: usize| {
        (
            PROFILE[kind][0].load(Ordering::Relaxed),
            PROFILE[kind][1].load(Ordering::Relaxed),
        )
    };
    [read(0), read(1)]
}

fn profiled<T>(kind: usize, work: impl FnOnce() -> T) -> T {
    if !PROFILE_ON.load(Ordering::Relaxed) {
        return work();
    }
    let started = std::time::Instant::now();
    let value = work();
    let nanoseconds = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    PROFILE[kind][0].fetch_add(nanoseconds, Ordering::Relaxed);
    PROFILE[kind][1].fetch_add(1, Ordering::Relaxed);
    value
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProjectionKernel {
    #[default]
    Reference,
    /// Runtime-dispatched matrixmultiply f32 GEMM; internal packing is not budgeted.
    MatrixMultiply,
    /// Safe borrowed faer views; runtime-dispatched GEMV/GEMM. Large single-token projections
    /// use up to two scoped threads, never more than the CPUs this process may use, so a
    /// one-CPU allowance runs the sequential kernel. There is nothing to select: the result is
    /// bit-identical to the sequential kernel (ADR 0062).
    #[cfg(feature = "faer-cpu")]
    Faer,
    /// Explicit thread count (1..=4) for tests, benchmarks and attribution; `1` forces the
    /// sequential kernel. Same row split and bit-identical results; not a CPU quota.
    #[cfg(feature = "faer-cpu")]
    FaerThreads(u8),
}
impl ProjectionKernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::MatrixMultiply => "matrix",
            #[cfg(feature = "faer-cpu")]
            Self::Faer => "faer",
            #[cfg(feature = "faer-cpu")]
            Self::FaerThreads(_) => "faer-threads",
        }
    }
    /// Explicit thread count `1..=4` (`1` forces the sequential kernel); see `FaerThreads`.
    #[cfg(feature = "faer-cpu")]
    pub fn faer_threads(threads: usize) -> Result<Self> {
        match threads {
            1..=crate::faer_cpu::MAX_DENSE_THREADS => Ok(Self::FaerThreads(threads as u8)),
            _ => Err(EngineError::InvalidConfig(
                "faer dense thread budget must be 1..=4",
            )),
        }
    }
    /// Threads a large single-token projection actually uses with this kernel.
    pub fn dense_threads(self) -> usize {
        match self {
            #[cfg(feature = "faer-cpu")]
            Self::Faer => crate::faer_cpu::default_threads(),
            #[cfg(feature = "faer-cpu")]
            Self::FaerThreads(n) => usize::from(n),
            _ => 1,
        }
    }
}

/// Dense projection weights: widened F32, or (feature `bf16-cpu`) the original BF16 words with
/// no f32 shadow copy. BF16 weights halve the bytes streamed per token; their arithmetic is the
/// BF16 kernel (AVX2/FMA when available, ADR 0058) and the projection kernel only contributes the
/// thread budget, so results are identical for every thread count.
#[derive(Debug)]
pub enum DenseWeights {
    F32(Tensor),
    #[cfg(feature = "bf16-cpu")]
    Bf16(crate::bf16::Bf16Tensor),
    /// A low-bit copy of the matrix (ADR 0098, development): a third of the bytes of the BF16 words, the product on the kernels of the low-bit experts. An approximation:
    /// not the bits of the BF16 product.
    #[cfg(feature = "bf16-cpu")]
    LowBit(std::sync::Arc<crate::bf16::select::LowBitMatrix>),
}
impl From<Tensor> for DenseWeights {
    fn from(tensor: Tensor) -> Self {
        Self::F32(tensor)
    }
}
impl DenseWeights {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32(t) => t.rows(),
            #[cfg(feature = "bf16-cpu")]
            Self::Bf16(t) => t.rows(),
            #[cfg(feature = "bf16-cpu")]
            Self::LowBit(t) => t.rows(),
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Self::F32(t) => t.cols(),
            #[cfg(feature = "bf16-cpu")]
            Self::Bf16(t) => t.cols(),
            #[cfg(feature = "bf16-cpu")]
            Self::LowBit(t) => t.cols(),
        }
    }
    /// Logical weight bytes held by this projection.
    pub fn payload_bytes(&self) -> Result<usize> {
        match self {
            Self::F32(t) => mul(t.data().len(), size_of::<f32>()),
            #[cfg(feature = "bf16-cpu")]
            Self::Bf16(t) => Ok(t.payload_bytes()),
            #[cfg(feature = "bf16-cpu")]
            Self::LowBit(t) => Ok(t.bytes()),
        }
    }
    pub fn is_bf16(&self) -> bool {
        match self {
            Self::F32(_) => false,
            #[cfg(feature = "bf16-cpu")]
            Self::Bf16(_) => true,
            #[cfg(feature = "bf16-cpu")]
            Self::LowBit(_) => false,
        }
    }
}

/// input[tokens, hidden] times dense weights[outputs, hidden] transposed.
pub(crate) fn project_dense(
    weights: &DenseWeights,
    input: &Tensor,
    kernel: ProjectionKernel,
) -> Result<Tensor> {
    match weights {
        DenseWeights::F32(w) => profiled(1, || project(w, input, kernel)),
        #[cfg(feature = "bf16-cpu")]
        DenseWeights::Bf16(w) => {
            if input.cols() != w.cols() {
                return Err(EngineError::DimensionMismatch {
                    expected: w.cols(),
                    actual: input.cols(),
                });
            }
            let (m, n) = (input.rows(), w.rows());
            let mut data = vector_with(mul(m, n)?, || 0.)?;
            profiled(0, || {
                w.project_tokens_into(
                    input.data(),
                    m,
                    &mut data,
                    crate::bf16::Bf16Kernel::Auto,
                    kernel.dense_threads(),
                )
            })?;
            Tensor::new(m, n, data)
        }
        #[cfg(feature = "bf16-cpu")]
        DenseWeights::LowBit(w) => {
            if input.cols() != w.cols() {
                return Err(EngineError::DimensionMismatch {
                    expected: w.cols(),
                    actual: input.cols(),
                });
            }
            let (m, k, n) = (input.rows(), w.cols(), w.rows());
            let mut data = vector_with(mul(m, n)?, || 0.)?;
            // All the tokens in one go (the threads are woken once, the copy is read once for them): a row of the output is the same for any number of tokens, as the
            // BF16 projection's is.
            profiled(0, || -> Result<()> {
                let rows = w.project_tokens(input.data(), m, kernel.dense_threads())?;
                debug_assert_eq!(rows.len(), m * n);
                debug_assert_eq!(k, w.cols());
                data.copy_from_slice(&rows);
                Ok(())
            })?;
            Tensor::new(m, n, data)
        }
    }
}

/// input[tokens, hidden] times weights[outputs, hidden] transposed.
pub(crate) fn project(
    weights: &Tensor,
    input: &Tensor,
    kernel: ProjectionKernel,
) -> Result<Tensor> {
    if input.cols() != weights.cols() {
        return Err(EngineError::DimensionMismatch {
            expected: weights.cols(),
            actual: input.cols(),
        });
    }
    let (m, k, n) = (input.rows(), input.cols(), weights.rows());
    let mut data = vector_with(mul(m, n)?, || 0.)?;
    match kernel {
        #[cfg(feature = "faer-cpu")]
        ProjectionKernel::Faer => crate::faer_cpu::project_threads_into(
            weights,
            input.data(),
            m,
            &mut data,
            crate::faer_cpu::default_threads(),
        )?,
        #[cfg(feature = "faer-cpu")]
        ProjectionKernel::FaerThreads(threads) => crate::faer_cpu::project_threads_into(
            weights,
            input.data(),
            m,
            &mut data,
            usize::from(threads),
        )?,
        ProjectionKernel::Reference => {
            for (source, output) in input.data().chunks_exact(k).zip(data.chunks_exact_mut(n)) {
                for (value, row) in output.iter_mut().zip(weights.data().chunks_exact(k)) {
                    *value = dot_reference(row, source);
                }
            }
        }
        ProjectionKernel::MatrixMultiply => {
            let max = isize::MAX as usize / size_of::<f32>();
            if input.data().len() > max || weights.data().len() > max || data.len() > max {
                return Err(EngineError::SizeOverflow);
            }
            let a_stride = isize::try_from(k).map_err(|_| EngineError::SizeOverflow)?;
            let c_stride = isize::try_from(n).map_err(|_| EngineError::SizeOverflow)?;
            // SAFETY: Tensor checks positive row-major dimensions and storage.
            // A is m*k with strides(k,1). B views weights[n,k] transposed as
            // k*n with strides(1,k), so every read remains in its original slice.
            // C is exclusive initialized m*n storage with strides(n,1), no alias
            // with A/B. Checked element/stride bounds fit pointer offsets/isize.
            // All buffers remain live for this synchronous library call.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.,
                    input.data().as_ptr(),
                    a_stride,
                    1,
                    weights.data().as_ptr(),
                    1,
                    a_stride,
                    0.,
                    data.as_mut_ptr(),
                    c_stride,
                    1,
                );
            }
        }
    }
    Tensor::new(m, n, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transposed_weight_orientation_and_multirow_output_are_analytic() {
        let x = Tensor::new(2, 3, vec![1., 2., -1., 0., 3., 2.]).unwrap();
        let w = Tensor::new(2, 3, vec![1., 0., 1., 2., 1., 0.]).unwrap();
        for kernel in [
            ProjectionKernel::Reference,
            ProjectionKernel::MatrixMultiply,
            #[cfg(feature = "faer-cpu")]
            ProjectionKernel::Faer,
        ] {
            assert_eq!(project(&w, &x, kernel).unwrap().data(), &[0., 4., 2., 3.]);
        }
    }
    #[test]
    fn odd_dimensions_and_shape_errors_match() {
        for (m, k, n) in [(1, 7, 13), (5, 13, 31), (7, 65, 19)] {
            let x = Tensor::new(
                m,
                k,
                (0..m * k)
                    .map(|i| ((i * 7 % 19) as f32 - 9.) / 17.)
                    .collect(),
            )
            .unwrap();
            let w = Tensor::new(
                n,
                k,
                (0..n * k)
                    .map(|i| ((i * 11 % 23) as f32 - 11.) / 13.)
                    .collect(),
            )
            .unwrap();
            let a = project(&w, &x, ProjectionKernel::Reference).unwrap();
            let b = project(&w, &x, ProjectionKernel::MatrixMultiply).unwrap();
            for (a, b) in a.data().iter().zip(b.data()) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
            }
        }
        assert!(
            project(
                &Tensor::new(3, 2, vec![1.; 6]).unwrap(),
                &Tensor::new(1, 3, vec![1.; 3]).unwrap(),
                ProjectionKernel::MatrixMultiply
            )
            .is_err()
        );
    }
}

#[cfg(all(test, feature = "bf16-cpu"))]
mod dense_bf16_tests {
    use super::*;
    use crate::bf16::Bf16Tensor;
    use crate::{AttentionConfig, CausalAttention, OutputHead, RmsNorm};
    fn bits(rows: usize, cols: usize, salt: usize) -> Vec<u16> {
        (0..rows * cols)
            .map(|i| {
                let v = (((i * 7 + salt) % 23) as f32 - 11.) / 17.;
                (v.to_bits() >> 16) as u16
            })
            .collect()
    }
    fn widened(rows: usize, cols: usize, b: &[u16]) -> Tensor {
        Tensor::new(
            rows,
            cols,
            b.iter()
                .map(|w| f32::from_bits(u32::from(*w) << 16))
                .collect(),
        )
        .unwrap()
    }
    fn input(tokens: usize, cols: usize, salt: usize) -> Tensor {
        Tensor::new(
            tokens,
            cols,
            (0..tokens * cols)
                .map(|i| (((i * 13 + salt) % 31) as f32 - 15.) / 13.)
                .collect(),
        )
        .unwrap()
    }
    fn raw(t: &Tensor) -> Vec<u32> {
        t.data().iter().map(|v| v.to_bits()).collect()
    }
    #[test]
    fn every_thread_count_and_token_split_gives_the_same_bits() {
        // 1100x1000 is above the threading threshold and has a short final chunk.
        let (rows, cols) = (1100, 1000);
        let w =
            DenseWeights::Bf16(Bf16Tensor::new(rows, cols, bits(rows, cols, 3), 1 << 30).unwrap());
        for tokens in [1usize, 3] {
            let x = input(tokens, cols, 5);
            let expected = project_dense(&w, &x, ProjectionKernel::Reference).unwrap();
            for threads in 2..=4u8 {
                #[cfg(feature = "faer-cpu")]
                {
                    let got =
                        project_dense(&w, &x, ProjectionKernel::FaerThreads(threads)).unwrap();
                    assert_eq!(
                        raw(&got),
                        raw(&expected),
                        "tokens={tokens} threads={threads}"
                    );
                }
                let _ = threads;
            }
            // Several tokens equal the same tokens projected one at a time.
            for t in 0..tokens {
                let one =
                    Tensor::new(1, cols, x.data()[t * cols..(t + 1) * cols].to_vec()).unwrap();
                let single = project_dense(&w, &one, ProjectionKernel::Reference).unwrap();
                assert_eq!(
                    raw(&single),
                    raw(&expected)[t * rows..(t + 1) * rows],
                    "token {t}"
                );
            }
        }
    }
    #[test]
    fn bf16_projection_matches_the_f32_path_on_the_same_values_and_rejects_bad_shapes() {
        let (rows, cols) = (37, 70);
        let b = bits(rows, cols, 1);
        let bf = DenseWeights::Bf16(Bf16Tensor::new(rows, cols, b.clone(), 1 << 20).unwrap());
        let f32w = DenseWeights::F32(widened(rows, cols, &b));
        let x = input(2, cols, 9);
        let a = project_dense(&bf, &x, ProjectionKernel::Reference).unwrap();
        let c = project_dense(&f32w, &x, ProjectionKernel::Reference).unwrap();
        for (p, q) in a.data().iter().zip(c.data()) {
            assert!((p - q).abs() <= 1e-4 + 2e-4 * q.abs(), "{p} {q}");
        }
        assert!(project_dense(&bf, &input(1, cols + 1, 0), ProjectionKernel::Reference).is_err());
        assert_eq!((bf.rows(), bf.cols(), bf.is_bf16()), (rows, cols, true));
        assert_eq!(
            bf.payload_bytes().unwrap() * 2,
            f32w.payload_bytes().unwrap()
        );
    }
    #[test]
    fn the_laboratory_profile_counts_projections_only_while_it_is_on_and_changes_no_result() {
        let (rows, cols) = (37, 70);
        let b = bits(rows, cols, 5);
        let bf = DenseWeights::Bf16(Bf16Tensor::new(rows, cols, b.clone(), 1 << 20).unwrap());
        let f32w = DenseWeights::F32(widened(rows, cols, &b));
        let x = input(2, cols, 3);
        // Other tests may run projections too, so only differences while the profile is switched on are claimed.
        set_dense_profile(false);
        let plain = project_dense(&bf, &x, ProjectionKernel::Reference).unwrap();
        set_dense_profile(true);
        let [before_bf16, before_f32] = dense_profile();
        let counted = project_dense(&bf, &x, ProjectionKernel::Reference).unwrap();
        project_dense(&f32w, &x, ProjectionKernel::Reference).unwrap();
        let [after_bf16, after_f32] = dense_profile();
        set_dense_profile(false);
        assert_eq!(plain.data(), counted.data());
        assert!(after_bf16.1 > before_bf16.1 && after_bf16.0 > before_bf16.0);
        assert!(after_f32.1 > before_f32.1);
    }
    #[test]
    fn attention_and_head_with_bf16_weights_agree_with_f32_and_halve_the_weight_bytes() {
        let hidden = 8;
        let config = AttentionConfig {
            query_heads: 2,
            kv_heads: 2,
            rope_theta: 10000.,
            max_positions: 16,
        };
        let planes: Vec<Vec<u16>> = (0..4).map(|s| bits(hidden, hidden, s)).collect();
        let f32_weights: [Tensor; 4] = std::array::from_fn(|i| widened(hidden, hidden, &planes[i]));
        let bf16_weights: [Bf16Tensor; 4] = std::array::from_fn(|i| {
            Bf16Tensor::new(hidden, hidden, planes[i].clone(), 1 << 20).unwrap()
        });
        let a32 = CausalAttention::new(config, f32_weights, None, None).unwrap();
        let a16 = CausalAttention::new_bf16(config, bf16_weights, None, None).unwrap();
        assert_eq!(
            a16.payload_bytes().unwrap() * 2,
            a32.payload_bytes().unwrap()
        );
        let x = input(3, hidden, 2);
        let (o32, o16) = (
            a32.forward(&x, 0, 1 << 20).unwrap(),
            a16.forward(&x, 0, 1 << 20).unwrap(),
        );
        for (p, q) in o16.data().iter().zip(o32.data()) {
            assert!((p - q).abs() <= 1e-4 + 2e-4 * q.abs(), "{p} {q}");
        }
        let head_bits = bits(11, hidden, 6);
        let norm = || RmsNorm::new(vec![1.; hidden], 1e-5).unwrap();
        let h32 = OutputHead::new(norm(), widened(11, hidden, &head_bits)).unwrap();
        let h16 = OutputHead::new_bf16(
            norm(),
            Bf16Tensor::new(11, hidden, head_bits, 1 << 20).unwrap(),
        )
        .unwrap();
        let (l32, l16) = (
            h32.forward(&x, 1 << 20).unwrap(),
            h16.forward(&x, 1 << 20).unwrap(),
        );
        for (p, q) in l16.data().iter().zip(l32.data()) {
            assert!((p - q).abs() <= 1e-4 + 2e-4 * q.abs(), "{p} {q}");
        }
        assert_eq!(h16.vocabulary_size(), 11);
    }
}
