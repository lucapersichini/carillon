//! CPU reference primitives for externally supplied, bias-free SwiGLU weights.
//! No checkpoint loader, model-specific shared expert, or network wire format.
use super::*;

/// Explicit f32 CPU projection policy. Existing execution stays reference by default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GatedKernel {
    #[default]
    Reference,
    /// Existing matrixmultiply adapter, with runtime CPU dispatch and internal packing.
    MatrixMultiply,
    /// Safe borrowed faer views; sequential runtime-dispatched GEMV/GEMM.
    #[cfg(feature = "faer-cpu")]
    Faer,
}
impl GatedKernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::MatrixMultiply => "matrix",
            #[cfg(feature = "faer-cpu")]
            Self::Faer => "faer",
        }
    }
}

/// All matrices are row-major [output, input]. No layout reinterpretation.
pub struct GatedExpert {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

fn project(weights: &Tensor, input: &[f32]) -> Result<Vec<f32>> {
    project_with(weights, input, GatedKernel::Reference)
}
fn project_with(weights: &Tensor, input: &[f32], kernel: GatedKernel) -> Result<Vec<f32>> {
    if weights.cols() != input.len() {
        return Err(EngineError::DimensionMismatch {
            expected: weights.cols(),
            actual: input.len(),
        });
    }
    finite(input, "gated input")?;
    let mut output = vector_with(weights.rows(), || 0.)?;
    #[cfg(feature = "faer-cpu")]
    if kernel == GatedKernel::Faer {
        crate::faer_cpu::project_into(weights, input, 1, &mut output)?;
        return Ok(output);
    }
    if kernel == GatedKernel::MatrixMultiply {
        crate::matrix::gemv_into(weights, input, &mut output)?;
        return Ok(output);
    }
    if crate::exact::reference() {
        for (value, row) in output
            .iter_mut()
            .zip(weights.data().chunks_exact(weights.cols()))
        {
            *value = dot_reference(row, input);
        }
    } else {
        // Eight rows at a time, each keeping the order of its own additions (ADR 0088): the same bits.
        crate::exact::dot_rows(weights.data(), input, &mut output);
    }
    finite(&output, "gated projection")?;
    Ok(output)
}

fn budget(required: usize, budget: usize) -> Result<()> {
    if required > budget {
        Err(EngineError::MemoryBudget { required, budget })
    } else {
        Ok(())
    }
}

impl GatedExpert {
    pub fn new(gate: Tensor, up: Tensor, down: Tensor) -> Result<Self> {
        if gate.rows() != up.rows()
            || gate.cols() != up.cols()
            || down.rows() != gate.cols()
            || down.cols() != gate.rows()
        {
            return Err(EngineError::InvalidConfig("SwiGLU dimensions disagree"));
        }
        Ok(Self { gate, up, down })
    }

    /// SwiGLU preserves this input/output width.
    pub fn input_size(&self) -> usize {
        self.gate.cols()
    }

    /// Immutable row-major gate/up/down views for explicitly selected CPU plans.
    /// Ownership and numerical defaults remain with this expert.
    pub fn matrices(&self) -> (&Tensor, &Tensor, &Tensor) {
        (&self.gate, &self.up, &self.down)
    }

    /// Decoded f32 weights only, excluding allocator metadata and workspace.
    pub fn payload_bytes(&self) -> Result<usize> {
        mul(
            add(
                add(self.gate.data().len(), self.up.data().len())?,
                self.down.data().len(),
            )?,
            size_of::<f32>(),
        )
    }

    /// Upper bound on simultaneously live f32 vector payloads in execute().
    /// Caller input, existing weights and allocator overhead are excluded.
    pub fn workspace_bytes(&self) -> Result<usize> {
        mul(
            add(mul(2, self.gate.rows())?, self.down.rows())?,
            size_of::<f32>(),
        )
    }

    pub fn execute(&self, input: &[f32], workspace_budget_bytes: usize) -> Result<Vec<f32>> {
        self.execute_with_kernel(input, workspace_budget_bytes, GatedKernel::Reference)
    }

    /// Explicit numerical alternative; vector budget excludes library packing,
    /// allocator metadata, caller input and weights, just as the reference API.
    pub fn execute_with_kernel(
        &self,
        input: &[f32],
        workspace_budget_bytes: usize,
        kernel: GatedKernel,
    ) -> Result<Vec<f32>> {
        budget(self.workspace_bytes()?, workspace_budget_bytes)?;
        let mut hidden = project_with(&self.gate, input, kernel)?;
        let up = project_with(&self.up, input, kernel)?;
        for (value, up) in hidden.iter_mut().zip(up) {
            // Stable sigmoid, including large negative finite projections.
            let sigmoid = if *value >= 0. {
                1. / (1. + (-*value).exp())
            } else {
                let exp = value.exp();
                exp / (1. + exp)
            };
            *value = (*value * sigmoid) * up;
        }
        finite(&hidden, "SwiGLU activation")?;
        project_with(&self.down, &hidden, kernel)
    }
}

/// Whether selected probabilities retain full-bank mass or sum to one.
/// This is architectural policy, not a numerical optimization.
#[derive(Clone, Copy)]
pub enum RoutingNormalization {
    FullSoftmax,
    SelectedSoftmax,
}

/// Routes with caller-supplied [experts, input] gate weights. Ties prefer lower
/// expert IDs; upstream frameworks need not have the same tie policy.
/// Budget covers logits/routes payload only, excluding weights and input.
pub fn route(
    weights: &Tensor,
    input: &[f32],
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_budget_bytes: usize,
) -> Result<Vec<Route>> {
    route_with(
        weights,
        None,
        input,
        top_k,
        normalization,
        workspace_budget_bytes,
    )
}

/// `project` from the transpose of the matrix (`exact::transpose`) when the side-by-side paths are on (ADR 0088); the same logits.
fn project_transposed(weights: &Tensor, transposed: &[f32], input: &[f32]) -> Result<Vec<f32>> {
    if weights.cols() != input.len() {
        return Err(EngineError::DimensionMismatch {
            expected: weights.cols(),
            actual: input.len(),
        });
    }
    if transposed.len() != weights.data().len() {
        return Err(EngineError::InvalidConfig(
            "transposed router does not match its matrix",
        ));
    }
    finite(input, "gated input")?;
    let mut output = vector_with(weights.rows(), || 0.)?;
    crate::exact::project_transposed(transposed, input, &mut output);
    finite(&output, "gated projection")?;
    Ok(output)
}

/// `route`, with the transpose of `weights` given for the side-by-side projection (ADR 0088): the same routes bit for bit.
pub fn route_with(
    weights: &Tensor,
    transposed: Option<&[f32]>,
    input: &[f32],
    top_k: usize,
    normalization: RoutingNormalization,
    workspace_budget_bytes: usize,
) -> Result<Vec<Route>> {
    if top_k == 0 || top_k > weights.rows() {
        return Err(EngineError::InvalidConfig("invalid gated top-k"));
    }
    budget(
        mul(weights.rows(), add(size_of::<f32>(), size_of::<Route>())?)?,
        workspace_budget_bytes,
    )?;
    let logits = match transposed.filter(|_| !crate::exact::reference()) {
        Some(transposed) => project_transposed(weights, transposed, input)?,
        None => project(weights, input)?,
    };
    let mut routes = Vec::new();
    routes
        .try_reserve_exact(logits.len())
        .map_err(|_| EngineError::AllocationFailed)?;
    for (expert, &weight) in logits.iter().enumerate() {
        routes.push(Route { expert, weight });
    }
    routes.sort_unstable_by(|a, b| b.weight.total_cmp(&a.weight).then(a.expert.cmp(&b.expert)));
    let max = routes[0].weight;
    let count = match normalization {
        RoutingNormalization::FullSoftmax => routes.len(),
        RoutingNormalization::SelectedSoftmax => top_k,
    };
    // f64 denominator avoids overflow in extreme finite logit differences.
    let sum: f64 = routes[..count]
        .iter()
        .map(|r| ((r.weight as f64) - (max as f64)).exp())
        .sum();
    routes.truncate(top_k);
    for r in &mut routes {
        r.weight = (((r.weight as f64) - (max as f64)).exp() / sum) as f32;
    }
    Ok(routes)
}

#[cfg(test)]
mod kernel_tests {
    use super::*;
    #[test]
    fn odd_shapes_inputs_and_resource_guards_match_reference() {
        for (input, hidden) in [(1, 1), (7, 13), (65, 31), (128, 256)] {
            let tensor = |rows, cols, shift| {
                Tensor::new(
                    rows,
                    cols,
                    (0..rows * cols)
                        .map(|i| ((i * 17 + shift) % 101) as f32 / 101. - 0.5)
                        .collect(),
                )
                .unwrap()
            };
            let expert = GatedExpert::new(
                tensor(hidden, input, 3),
                tensor(hidden, input, 7),
                tensor(input, hidden, 11),
            )
            .unwrap();
            let x: Vec<_> = (0..input).map(|i| (i % 7) as f32 / 7. - 0.5).collect();
            let budget = expert.workspace_bytes().unwrap();
            let expected = expert.execute(&x, budget).unwrap();
            let actual = expert
                .execute_with_kernel(&x, budget, GatedKernel::MatrixMultiply)
                .unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * b.abs(), "{a} != {b}");
            }
            assert!(matches!(
                expert.execute_with_kernel(&x, budget - 1, GatedKernel::MatrixMultiply),
                Err(EngineError::MemoryBudget { .. })
            ));
            assert!(
                expert
                    .execute_with_kernel(&[], budget, GatedKernel::MatrixMultiply)
                    .is_err()
            );
            let mut invalid = x;
            invalid[0] = f32::NAN;
            assert!(
                expert
                    .execute_with_kernel(&invalid, budget, GatedKernel::MatrixMultiply)
                    .is_err()
            );
        }
    }
    #[test]
    fn route_with_the_transposed_router_equals_route_bit_for_bit() {
        let noise = |count: usize, seed: u64| -> Vec<f32> {
            let mut state = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (0..count)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as u32) as f32 / 8388608. - 1.
                })
                .collect()
        };
        for (rows, cols, top_k) in [(64, 2048, 8), (64, 37, 8), (13, 5, 3), (8, 1, 1)] {
            let router = Tensor::new(rows, cols, noise(rows * cols, 1)).unwrap();
            let transposed = crate::exact::transpose(router.data(), rows, cols);
            for seed in 0..6 {
                let input = noise(cols, 10 + seed);
                for normalization in [
                    RoutingNormalization::FullSoftmax,
                    RoutingNormalization::SelectedSoftmax,
                ] {
                    let want = route(&router, &input, top_k, normalization, 1 << 20).unwrap();
                    let got = route_with(
                        &router,
                        Some(&transposed),
                        &input,
                        top_k,
                        normalization,
                        1 << 20,
                    )
                    .unwrap();
                    assert_eq!(
                        got.iter()
                            .map(|r| (r.expert, r.weight.to_bits()))
                            .collect::<Vec<_>>(),
                        want.iter()
                            .map(|r| (r.expert, r.weight.to_bits()))
                            .collect::<Vec<_>>(),
                        "{rows} x {cols}"
                    );
                }
            }
        }
        // A non-finite input and a transpose of another size fail.
        let router = Tensor::new(8, 4, noise(32, 3)).unwrap();
        let transposed = crate::exact::transpose(router.data(), 8, 4);
        let mut bad = noise(4, 4);
        bad[1] = f32::NAN;
        assert!(
            route_with(
                &router,
                Some(&transposed),
                &bad,
                2,
                RoutingNormalization::FullSoftmax,
                4096
            )
            .is_err()
        );
        assert!(
            route_with(
                &router,
                Some(&transposed[1..]),
                &noise(4, 5),
                2,
                RoutingNormalization::FullSoftmax,
                4096
            )
            .is_err()
        );
    }
    #[test]
    fn matrix_kernel_rejects_nonfinite_arithmetic() {
        let expert = GatedExpert::new(
            Tensor::new(1, 1, vec![f32::MAX]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            expert.execute_with_kernel(&[2.], 12, GatedKernel::MatrixMultiply),
            Err(EngineError::NonFinite(_))
        ));
    }
}
