//! Synchronous, single-caller, bounded parallel execution of resident experts.
use crate::{EngineError, Result, add, finite, gated::*, mul};
use rayon::prelude::*;

pub struct LocalExpertPool {
    pool: rayon::ThreadPool,
}
impl LocalExpertPool {
    /// A private reusable pool, never the Rayon global pool. Thread stacks are
    /// 2MiB each (outside payload budgets). No background contribution is enabled.
    pub fn new(workers: usize) -> Result<Self> {
        if !(1..=4).contains(&workers) {
            return Err(EngineError::InvalidConfig("local CPU workers must be 1..4"));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .stack_size(2 * 1024 * 1024)
            .build()
            .map_err(|_| EngineError::InvalidConfig("local CPU pool creation failed"))?;
        Ok(Self { pool })
    }
    pub fn workers(&self) -> usize {
        self.pool.current_num_threads()
    }
    /// Conservative sum of ALL expert scratch and retained outputs, not RSS.
    /// Shared input/weights, reference list, allocator and library packing excluded.
    pub fn workspace_bytes(experts: &[&GatedExpert]) -> Result<usize> {
        if experts.is_empty() || experts.len() > 32 {
            return Err(EngineError::InvalidConfig(
                "local expert group must be 1..32",
            ));
        }
        experts.iter().try_fold(0, |sum, expert| {
            add(
                sum,
                add(expert.workspace_bytes()?, mul(expert.input_size(), 4)?)?,
            )
        })
    }
    /// No external submission queue: exclusive borrow serializes calls. All
    /// input/budget checks precede execution. Join all selected work, retain
    /// caller order, return the lowest-index error; never retry or detach jobs.
    /// Running numerical kernels cannot be preempted/cancelled by this API.
    pub fn execute(
        &mut self,
        experts: &[&GatedExpert],
        input: &[f32],
        workspace_budget: usize,
        kernel: GatedKernel,
    ) -> Result<Vec<Vec<f32>>> {
        let required = Self::workspace_bytes(experts)?;
        if required > workspace_budget {
            return Err(EngineError::MemoryBudget {
                required,
                budget: workspace_budget,
            });
        }
        finite(input, "local CPU group input")?;
        for expert in experts {
            if input.len() != expert.input_size() {
                return Err(EngineError::DimensionMismatch {
                    expected: expert.input_size(),
                    actual: input.len(),
                });
            }
        }
        let results: Vec<Result<Vec<f32>>> = self.pool.install(|| {
            experts
                .par_iter()
                .map(|expert| expert.execute_with_kernel(input, expert.workspace_bytes()?, kernel))
                .collect()
        });
        results.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tensor;
    fn expert(h: usize, shift: usize) -> GatedExpert {
        let tensor = |r, c| {
            Tensor::new(
                r,
                c,
                (0..r * c)
                    .map(|i| ((i * 7 + shift) % 23) as f32 / 23. - 0.5)
                    .collect(),
            )
            .unwrap()
        };
        GatedExpert::new(tensor(13, h), tensor(13, h), tensor(h, 13)).unwrap()
    }
    #[test]
    fn workers_preserve_arithmetic_and_requested_order() {
        let bank: Vec<_> = (0..4).map(|i| expert(7, i)).collect();
        let group = [&bank[3], &bank[0], &bank[2], &bank[1]];
        let x = [0.3; 7];
        for kernel in [GatedKernel::Reference, GatedKernel::MatrixMultiply] {
            let expected: Vec<_> = group
                .iter()
                .map(|e| {
                    e.execute_with_kernel(&x, e.workspace_bytes().unwrap(), kernel)
                        .unwrap()
                })
                .collect();
            for workers in [1, 2, 4] {
                let mut pool = LocalExpertPool::new(workers).unwrap();
                assert_eq!(pool.workers(), workers);
                for _ in 0..3 {
                    assert_eq!(
                        pool.execute(
                            &group,
                            &x,
                            LocalExpertPool::workspace_bytes(&group).unwrap(),
                            kernel
                        )
                        .unwrap(),
                        expected
                    );
                }
            }
        }
    }
    #[test]
    fn invalid_groups_budgets_and_inputs_reject_then_pool_remains_usable() {
        assert!(LocalExpertPool::new(0).is_err());
        assert!(LocalExpertPool::new(5).is_err());
        let a = expert(7, 0);
        let b = expert(8, 0);
        let group = [&a];
        let needed = LocalExpertPool::workspace_bytes(&group).unwrap();
        let mut pool = LocalExpertPool::new(2).unwrap();
        for (group, x, budget) in [
            (&group[..], vec![0.3; 7], needed - 1),
            (&group[..], vec![f32::NAN; 7], needed),
            (&group[..], vec![0.3; 8], needed),
            (&[&a, &b][..], vec![0.3; 7], needed * 3),
        ] {
            assert!(
                pool.execute(group, &x, budget, GatedKernel::Reference)
                    .is_err()
            );
        }
        assert!(LocalExpertPool::workspace_bytes(&[]).is_err());
        assert!(LocalExpertPool::workspace_bytes(&vec![&a; 33]).is_err());
        assert!(
            pool.execute(&group, &[0.3; 7], needed, GatedKernel::Reference)
                .is_ok()
        );
    }
    #[test]
    fn arithmetic_failure_is_propagated_after_join_and_next_call_works() {
        let a = expert(7, 1);
        let huge = GatedExpert::new(
            Tensor::new(1, 7, vec![f32::MAX; 7]).unwrap(),
            Tensor::new(1, 7, vec![1.; 7]).unwrap(),
            Tensor::new(7, 1, vec![1.; 7]).unwrap(),
        )
        .unwrap();
        let mut pool = LocalExpertPool::new(2).unwrap();
        let group = [&a, &huge];
        assert!(matches!(
            pool.execute(
                &group,
                &[2.; 7],
                LocalExpertPool::workspace_bytes(&group).unwrap(),
                GatedKernel::Reference
            ),
            Err(EngineError::NonFinite(_))
        ));
        assert!(
            pool.execute(
                &[&a],
                &[0.3; 7],
                LocalExpertPool::workspace_bytes(&[&a]).unwrap(),
                GatedKernel::Reference
            )
            .is_ok()
        );
    }
}
