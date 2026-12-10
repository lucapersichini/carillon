//! Synthetic weights and router without materializing the complete expert bank.
use super::*;
pub fn expert_payload_bytes(config: &Config) -> Result<usize> {
    if config.experts == 0
        || config.top_k == 0
        || config.top_k > config.experts
        || config.input_size == 0
        || config.hidden_size == 0
    {
        return Err(EngineError::InvalidConfig("invalid synthetic shape"));
    }
    mul(
        add(
            mul(2, mul(config.input_size, config.hidden_size)?)?,
            add(config.input_size, config.hidden_size)?,
        )?,
        size_of::<f32>(),
    )
}
pub fn generate_expert(config: &Config, id: usize) -> Result<ExpertWeights> {
    let required = expert_payload_bytes(config)?;
    if id >= config.experts {
        return Err(EngineError::UnknownExpert(id));
    }
    if required > config.memory_budget_bytes {
        return Err(EngineError::MemoryBudget {
            required,
            budget: config.memory_budget_bytes,
        });
    }
    let scale = 1. / (config.input_size as f32).sqrt();
    let mut rng =
        SplitMix64(config.seed ^ 0x657870657274 ^ (id as u64).wrapping_mul(0x9e3779b97f4a7c15));
    let w1 = Tensor::new(
        config.hidden_size,
        config.input_size,
        vector_with(mul(config.hidden_size, config.input_size)?, || {
            rng.weight(scale)
        })?,
    )?;
    let b1 = vector_with(config.hidden_size, || rng.weight(0.05))?;
    let scale2 = 1. / (config.hidden_size as f32).sqrt();
    let w2 = Tensor::new(
        config.input_size,
        config.hidden_size,
        vector_with(mul(config.input_size, config.hidden_size)?, || {
            rng.weight(scale2)
        })?,
    )?;
    let b2 = vector_with(config.input_size, || rng.weight(0.05))?;
    ExpertWeights::new(w1, b1, w2, b2)
}
pub(super) fn make_router(config: &Config) -> Result<Tensor> {
    expert_payload_bytes(config)?;
    let mut rng = SplitMix64(config.seed ^ 0x726f75746572);
    let scale = 1. / (config.input_size as f32).sqrt();
    Tensor::new(
        config.experts,
        config.input_size,
        vector_with(mul(config.experts, config.input_size)?, || {
            rng.weight(scale)
        })?,
    )
}
pub(super) fn input(config: &Config) -> Vec<f32> {
    let mut rng = SplitMix64(config.seed ^ 0x696e707574);
    (0..config.input_size).map(|_| rng.weight(1.)).collect()
}
/// Bounded, version-one synthetic input trace. Index zero preserves input().
/// This generates activations only, never expert weights or inference outputs.
pub fn trace_input(config: &Config, index: usize) -> Result<Vec<f32>> {
    expert_payload_bytes(config)?;
    if index >= 4096 || config.input_size > 65_536 {
        return Err(EngineError::InvalidConfig(
            "trace index/dimension exceeds bounds",
        ));
    }
    let required = mul(config.input_size, size_of::<f32>())?;
    if required > config.memory_budget_bytes {
        return Err(EngineError::MemoryBudget {
            required,
            budget: config.memory_budget_bytes,
        });
    }
    let mut rng =
        SplitMix64(config.seed ^ 0x696e707574 ^ (index as u64).wrapping_mul(0x9e3779b97f4a7c15));
    vector_with(config.input_size, || rng.weight(1.))
}
pub(super) fn routes(config: &Config, router: &Tensor, input: &[f32]) -> Result<Vec<Route>> {
    if input.len() != config.input_size {
        return Err(EngineError::DimensionMismatch {
            expected: config.input_size,
            actual: input.len(),
        });
    }
    finite(input, "input")?;
    let mut logits = Vec::new();
    logits
        .try_reserve_exact(config.experts)
        .map_err(|_| EngineError::AllocationFailed)?;
    for (expert, row) in router.data.chunks_exact(config.input_size).enumerate() {
        let weight = dot_reference(row, input);
        if !weight.is_finite() {
            return Err(EngineError::NonFinite("router logits"));
        }
        logits.push(Route { expert, weight });
    }
    Ok(select_routes(logits, config.top_k))
}
pub struct SyntheticRouter {
    config: Config,
    weights: Tensor,
}
impl SyntheticRouter {
    pub fn new(config: Config) -> Result<Self> {
        expert_payload_bytes(&config)?;
        let required = add(
            mul(mul(config.experts, config.input_size)?, size_of::<f32>())?,
            mul(config.experts, size_of::<Route>())?,
        )?;
        if required > config.memory_budget_bytes {
            return Err(EngineError::MemoryBudget {
                required,
                budget: config.memory_budget_bytes,
            });
        }
        let weights = make_router(&config)?;
        Ok(Self { config, weights })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn weights(&self) -> &Tensor {
        &self.weights
    }
    pub fn input(&self) -> Vec<f32> {
        input(&self.config)
    }
    pub fn routes(&self, input: &[f32]) -> Result<Vec<Route>> {
        routes(&self.config, &self.weights, input)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_trace_is_reproducible_and_routes_across_the_bank() {
        let config = Config {
            experts: 16,
            input_size: 256,
            hidden_size: 1024,
            ..Config::default()
        };
        let router = SyntheticRouter::new(config.clone()).unwrap();
        assert_eq!(trace_input(&config, 0).unwrap(), router.input());
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..128 {
            let input = trace_input(&config, index).unwrap();
            assert_eq!(input, trace_input(&config, index).unwrap());
            if index > 0 {
                assert_ne!(input, router.input());
            }
            for route in router.routes(&input).unwrap() {
                seen.insert(route.expert);
            }
        }
        assert_eq!(seen.len(), 16);
        assert!(trace_input(&config, 4096).is_err());
        assert!(
            trace_input(
                &Config {
                    memory_budget_bytes: 1,
                    ..config
                },
                0
            )
            .is_err()
        );
    }
    #[test]
    fn single_expert_and_router_match_full_model_with_lower_budget() {
        let config = Config {
            experts: 32,
            top_k: 2,
            input_size: 8,
            hidden_size: 16,
            ..Config::default()
        };
        let full = Model::new(config.clone()).unwrap();
        let config = Config {
            memory_budget_bytes: 16 * 1024,
            ..config
        };
        assert!(Model::new(config.clone()).is_err());
        let router = SyntheticRouter::new(config.clone()).unwrap();
        assert_eq!(
            full.routes(&full.input()).unwrap(),
            router.routes(&router.input()).unwrap()
        );
        for id in [0, 7, 31] {
            let partial = generate_expert(&config, id).unwrap();
            let expected = full.storage().acquire(id).unwrap();
            assert_eq!(
                ReferenceBackend
                    .execute_expert(&partial, &full.input())
                    .unwrap(),
                ReferenceBackend
                    .execute_expert(expected, &full.input())
                    .unwrap()
            );
        }
    }
}
