//! Pre-norm vocabulary projection, raw logits without sampling or softmax.
use super::*;

pub struct OutputHead {
    norm: RmsNorm,
    weights: DenseWeights,
    projection_kernel: ProjectionKernel,
}
impl OutputHead {
    /// Row-major [vocabulary, hidden] weights; no bias or tied-weight policy.
    pub fn new(norm: RmsNorm, weights: Tensor) -> Result<Self> {
        Self::with_weights(norm, DenseWeights::F32(weights))
    }
    /// Original BF16 vocabulary projection; see `DenseWeights`.
    #[cfg(feature = "bf16-cpu")]
    pub fn new_bf16(norm: RmsNorm, weights: crate::bf16::Bf16Tensor) -> Result<Self> {
        Self::with_weights(norm, DenseWeights::Bf16(weights))
    }
    fn with_weights(norm: RmsNorm, weights: DenseWeights) -> Result<Self> {
        if norm.width() != weights.cols() {
            return Err(EngineError::InvalidConfig(
                "head normalization width mismatch",
            ));
        }
        Ok(Self {
            norm,
            weights,
            projection_kernel: ProjectionKernel::Reference,
        })
    }
    /// Opt-in vocabulary projection policy; norm/precision/budget stay unchanged.
    pub fn set_projection_kernel(&mut self, kernel: ProjectionKernel) {
        self.projection_kernel = kernel;
    }
    pub fn vocabulary_size(&self) -> usize {
        self.weights.rows()
    }
    pub fn hidden_size(&self) -> usize {
        self.weights.cols()
    }
    /// Normalized hidden plus returned logits; input/weights/allocator excluded.
    pub fn workspace_bytes(&self, rows: usize) -> Result<usize> {
        if !(1..=128).contains(&rows) {
            return Err(EngineError::InvalidConfig("head requires 1..128 rows"));
        }
        mul(
            mul(rows, add(self.hidden_size(), self.vocabulary_size())?)?,
            size_of::<f32>(),
        )
    }
    pub fn forward(&self, input: &Tensor, budget: usize) -> Result<Tensor> {
        let normalized = self.normalize(input, budget)?;
        crate::linear::project_dense(&self.weights, &normalized, self.projection_kernel)
    }
    /// The final normalization alone: the vector every row of the vocabulary projection multiplies,
    /// so that row ranges can be computed by different peers and joined (`forward_rows`).
    pub fn normalize(&self, input: &Tensor, budget: usize) -> Result<Tensor> {
        if input.cols() != self.hidden_size() {
            return Err(EngineError::InvalidConfig("head input width mismatch"));
        }
        let required = self.workspace_bytes(input.rows())?;
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        self.norm.apply(input, budget)
    }
    /// Logits of the vocabulary rows `rows` for each normalized hidden row (one per token, usually of different
    /// sessions): for each row in order the values of those vocabulary rows, bit-identical to the same
    /// positions of `forward`. The head rows are read once for all the tokens. Needs BF16 head weights.
    #[cfg(feature = "bf16-cpu")]
    pub fn forward_rows(
        &self,
        normalized: &Tensor,
        rows: std::ops::Range<usize>,
        budget: usize,
    ) -> Result<Vec<f32>> {
        if normalized.rows() == 0 || normalized.cols() != self.hidden_size() {
            return Err(EngineError::InvalidConfig(
                "row shards take normalized rows",
            ));
        }
        match &self.weights {
            DenseWeights::Bf16(w) if normalized.rows() == 1 => w.project_range(
                normalized.data(),
                budget,
                crate::bf16::Bf16Kernel::Auto,
                rows,
                self.projection_kernel.dense_threads(),
            ),
            DenseWeights::Bf16(w) => w.project_range_tokens(
                normalized.data(),
                normalized.rows(),
                budget,
                crate::bf16::Bf16Kernel::Auto,
                rows,
                self.projection_kernel.dense_threads(),
            ),
            DenseWeights::F32(_) | DenseWeights::LowBit(_) => Err(EngineError::InvalidConfig(
                "row shards need BF16 head weights",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn head() -> OutputHead {
        OutputHead::new(
            RmsNorm::new(vec![2., 1.], 1.).unwrap(),
            Tensor::new(3, 2, vec![1., 0., 0., 1., -1., 2.]).unwrap(),
        )
        .unwrap()
    }
    #[cfg(feature = "bf16-cpu")]
    #[test]
    fn row_ranges_of_a_bf16_head_join_to_the_full_logits_and_f32_heads_refuse() {
        let norm = || RmsNorm::new(vec![1.; 2048], 1e-5).unwrap();
        let rows = 1031;
        let words: Vec<u16> = (0..rows * 2048)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect();
        let bf16 = crate::bf16::Bf16Tensor::new(rows, 2048, words, rows * 2048 * 2).unwrap();
        let head = OutputHead::new_bf16(norm(), bf16).unwrap();
        let hidden = Tensor::new(
            1,
            2048,
            (0..2048)
                .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
                .collect(),
        )
        .unwrap();
        let budget = 1 << 22;
        let full = head.forward(&hidden, budget).unwrap();
        let normalized = head.normalize(&hidden, budget).unwrap();
        let mut joined = Vec::new();
        for (a, b) in [(0, 300), (300, 777), (777, rows)] {
            joined.extend(head.forward_rows(&normalized, a..b, budget).unwrap());
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&joined), bits(full.data()));
        assert!(head.forward_rows(&normalized, 0..0, budget).is_err());
        assert!(head.forward_rows(&normalized, 0..rows + 1, budget).is_err());
        // Several tokens: for each, the values of the rows asked for, those of `forward` for that token.
        let three = Tensor::new(
            3,
            2048,
            (0..3 * 2048)
                .map(|i| ((i * 11 % 29) as f32 - 14.) / 6.)
                .collect(),
        )
        .unwrap();
        let all = head.forward(&three, budget).unwrap();
        let normalized = head.normalize(&three, budget).unwrap();
        for range in [0..rows, 300..777, 1000..rows] {
            let got = head
                .forward_rows(&normalized, range.clone(), budget)
                .unwrap();
            assert_eq!(got.len(), 3 * range.len());
            for t in 0..3 {
                assert_eq!(
                    bits(&got[t * range.len()..(t + 1) * range.len()]),
                    bits(&all.data()[t * rows + range.start..t * rows + range.end]),
                    "token {t} rows {range:?}"
                );
            }
        }
        let empty = Tensor::new(0, 2048, Vec::new());
        assert!(empty.is_err() || head.forward_rows(&empty.unwrap(), 0..4, budget).is_err());
        let f32_head =
            OutputHead::new(norm(), Tensor::new(3, 2048, vec![0.25; 3 * 2048]).unwrap()).unwrap();
        assert!(f32_head.forward_rows(&normalized, 0..2, budget).is_err());
    }
    #[test]
    fn independent_multirow_norm_and_projection_orientation() {
        let input = Tensor::new(2, 2, vec![1., 3., -2., 0.]).unwrap();
        let output = head().forward(&input, 40).unwrap();
        let expected = [
            2. / 6_f32.sqrt(),
            3. / 6_f32.sqrt(),
            4. / 6_f32.sqrt(),
            -4. / 3_f32.sqrt(),
            0.,
            4. / 3_f32.sqrt(),
        ];
        for (a, b) in output.data().iter().zip(expected) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!((output.rows(), output.cols()), (2, 3));
    }
    #[test]
    fn admission_and_shapes_fail_before_large_output() {
        let h = head();
        let x = Tensor::new(1, 2, vec![0.; 2]).unwrap();
        assert_eq!(h.workspace_bytes(1).unwrap(), 20);
        assert!(matches!(
            h.forward(&x, 19),
            Err(EngineError::MemoryBudget {
                required: 20,
                budget: 19
            })
        ));
        assert!(
            h.forward(&Tensor::new(1, 3, vec![0.; 3]).unwrap(), 100)
                .is_err()
        );
        for rows in [0, 129, usize::MAX] {
            assert!(h.workspace_bytes(rows).is_err());
        }
        assert!(
            OutputHead::new(
                RmsNorm::new(vec![1.], 1.).unwrap(),
                Tensor::new(1, 2, vec![1.; 2]).unwrap()
            )
            .is_err()
        );
    }
    #[test]
    fn projection_overflow_returns_error_without_mutating_input() {
        let h = OutputHead::new(
            RmsNorm::new(vec![f32::MAX; 2], 1.).unwrap(),
            Tensor::new(1, 2, vec![2.; 2]).unwrap(),
        )
        .unwrap();
        let x = Tensor::new(1, 2, vec![1.; 2]).unwrap();
        assert!(matches!(h.forward(&x, 100), Err(EngineError::NonFinite(_))));
        assert_eq!(x.data(), &[1., 1.]);
    }
}

#[cfg(test)]
mod dense_policy_tests {
    use super::*;
    #[test]
    fn matrix_head_matches_reference_and_keeps_budget_admission() {
        let mut head = OutputHead::new(
            RmsNorm::new(vec![0.7; 7], 1e-5).unwrap(),
            Tensor::new(
                13,
                7,
                (0..91).map(|i| ((i * 7 % 19) as f32 - 9.) / 13.).collect(),
            )
            .unwrap(),
        )
        .unwrap();
        let x = Tensor::new(3, 7, (0..21).map(|i| i as f32 / 17. - 0.3).collect()).unwrap();
        let budget = head.workspace_bytes(3).unwrap();
        let expected = head.forward(&x, budget).unwrap();
        head.set_projection_kernel(ProjectionKernel::MatrixMultiply);
        assert!(matches!(
            head.forward(&x, budget - 1),
            Err(EngineError::MemoryBudget { .. })
        ));
        let actual = head.forward(&x, budget).unwrap();
        for (a, b) in expected.data().iter().zip(actual.data()) {
            assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
        }
    }
}
