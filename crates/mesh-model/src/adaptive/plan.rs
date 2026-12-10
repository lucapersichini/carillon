//! Private operation indices into an authenticated immutable expert snapshot.
//! Plans own no weight tensors or activation results. Only the catalog may bind
//! them to reloaded weights, after verification of the exact ExpertCacheKey.
use super::AdaptiveConfig;
use crate::Result;
use mesh_engine::{Tensor, gated::GatedExpert};
use std::{collections::HashMap, mem::size_of};
const WIDTH: usize = 32;
#[derive(Clone, Copy)]
struct Source {
    matrix: u8,
    start: u32,
    len: u8,
}
#[derive(Clone, Copy)]
struct Op {
    source: Source,
    input: u32,
}
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Key {
    bits: [u32; WIDTH],
    len: u8,
    input: u32,
}
struct Scope {
    ops: Box<[Op]>,
    aliases: Box<[u32]>,
    starts: Box<[u32]>,
}
fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| "plan size overflow".into())
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| "plan size overflow".into())
}
fn zeros(len: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)?;
    v.resize(len, 0.);
    Ok(v)
}
fn matrix(expert: &GatedExpert, id: u8) -> &Tensor {
    let (gate, up, down) = expert.matrices();
    match id {
        0 => gate,
        1 => up,
        _ => down,
    }
}
impl Scope {
    fn compile(matrices: &[(&Tensor, u8)]) -> Result<Self> {
        let logical: usize = matrices
            .iter()
            .map(|(m, _)| m.rows() * m.cols().div_ceil(WIDTH))
            .sum();
        let rows: usize = matrices.iter().map(|(m, _)| m.rows()).sum();
        let mut aliases = Vec::new();
        aliases.try_reserve_exact(logical)?;
        let mut starts = Vec::new();
        starts.try_reserve_exact(rows + 1)?;
        starts.push(0);
        let mut ops = Vec::new();
        let mut ids = HashMap::<Key, u32>::new();
        for &(m, id) in matrices {
            for (row, weights) in m.data().chunks_exact(m.cols()).enumerate() {
                for (position, block) in weights.chunks(WIDTH).enumerate() {
                    let input = position * WIDTH;
                    let mut key = Key {
                        bits: [0; WIDTH],
                        len: u8::try_from(block.len())?,
                        input: u32::try_from(input)?,
                    };
                    for (out, value) in key.bits.iter_mut().zip(block) {
                        *out = value.to_bits();
                    }
                    let op = if let Some(&op) = ids.get(&key) {
                        op
                    } else {
                        let op = u32::try_from(ops.len())?;
                        ids.try_reserve(1)?;
                        ops.try_reserve(1)?;
                        ops.push(Op {
                            source: Source {
                                matrix: id,
                                start: u32::try_from(row * m.cols() + input)?,
                                len: key.len,
                            },
                            input: key.input,
                        });
                        ids.insert(key, op);
                        op
                    };
                    aliases.push(op);
                }
                starts.push(u32::try_from(aliases.len())?);
            }
        }
        Ok(Self {
            ops: ops.into_boxed_slice(),
            aliases: aliases.into_boxed_slice(),
            starts: starts.into_boxed_slice(),
        })
    }
    fn bytes(&self) -> usize {
        self.ops.len() * size_of::<Op>() + (self.aliases.len() + self.starts.len()) * 4
    }
    fn execute(&self, expert: &GatedExpert, x: &[f32]) -> Result<Vec<f32>> {
        let mut memo = zeros(self.ops.len())?;
        for (out, op) in memo.iter_mut().zip(&self.ops) {
            let m = matrix(expert, op.source.matrix);
            let start = op.source.start as usize;
            let len = op.source.len as usize;
            let input = op.input as usize;
            let weights = m
                .data()
                .get(start..start + len)
                .ok_or("invalid bound source")?;
            let values = x
                .get(input..input + len)
                .ok_or("invalid bound activation")?;
            *out = weights
                .iter()
                .zip(values)
                .fold(0., |sum, (a, b)| sum + a * b);
        }
        let mut output = zeros(self.starts.len() - 1)?;
        for (out, row) in output.iter_mut().zip(self.starts.windows(2)) {
            for &id in &self.aliases[row[0] as usize..row[1] as usize] {
                *out += memo[id as usize];
            }
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite block projection".into());
        }
        Ok(output)
    }
}
pub(super) struct Plan {
    pair: Scope,
    down: Scope,
    input: usize,
    hidden: usize,
}
impl Plan {
    pub(super) fn compile(expert: &GatedExpert, cfg: &AdaptiveConfig) -> Result<Self> {
        let (gate, up, down) = expert.matrices();
        if expert.payload_bytes()? > cfg.max_candidate_bytes {
            return Err("candidate byte limit".into());
        }
        let pair_rows = checked_mul(2, gate.rows())?;
        let requested = checked_add(
            checked_mul(pair_rows, gate.cols().div_ceil(WIDTH))?,
            checked_mul(down.rows(), down.cols().div_ceil(WIDTH))?,
        )?;
        if expert.payload_bytes()? > cfg.max_candidate_bytes || requested > cfg.max_plan_records {
            return Err("candidate plan limits".into());
        }
        let rows = checked_add(pair_rows, down.rows())?;
        let minimum = checked_add(
            checked_mul(checked_add(requested, checked_add(rows, 2)?)?, 4)?,
            2 * size_of::<Op>(),
        )?;
        if minimum > cfg.plan_payload_budget {
            return Err("minimum plan payload limit".into());
        }
        // Conservative logical construction envelope: fixed-size hash keys,
        // bounded operation/alias records and map/vector growth. Allocator/RSS
        // are not represented. No decoded-weight copy or per-record heap keys.
        let build = checked_add(
            checked_mul(requested, 512)?,
            checked_mul(checked_add(checked_add(pair_rows, down.rows())?, 2)?, 16)?,
        )?;
        if build > cfg.build_payload_budget {
            return Err("plan construction envelope".into());
        }
        let plan = Self {
            pair: Scope::compile(&[(gate, 0), (up, 1)])?,
            down: Scope::compile(&[(down, 2)])?,
            input: gate.cols(),
            hidden: gate.rows(),
        };
        if plan.bytes() > cfg.plan_payload_budget || plan.workspace_bytes() > cfg.workspace_budget {
            return Err("plan payload/workspace limit".into());
        }
        Ok(plan)
    }
    pub(super) fn bytes(&self) -> usize {
        self.pair.bytes() + self.down.bytes()
    }
    pub(super) fn requested(&self) -> usize {
        self.pair.aliases.len() + self.down.aliases.len()
    }
    pub(super) fn executed(&self) -> usize {
        self.pair.ops.len() + self.down.ops.len()
    }
    pub(super) fn workspace_bytes(&self) -> usize {
        ((self.pair.ops.len() + 2 * self.hidden)
            .max(2 * self.hidden + self.down.ops.len() + self.input))
            * 4
    }
    pub(super) fn execute(
        &self,
        expert: &GatedExpert,
        x: &[f32],
        budget: usize,
    ) -> Result<Vec<f32>> {
        let (gate, _, _) = expert.matrices();
        if gate.cols() != self.input
            || gate.rows() != self.hidden
            || x.len() != self.input
            || x.iter().any(|v| !v.is_finite())
        {
            return Err("invalid plan binding/input".into());
        }
        if self.workspace_bytes() > budget {
            return Err("plan execution workspace limit".into());
        }
        let mut pair = self.pair.execute(expert, x)?;
        let (hidden, up) = pair.split_at_mut(self.hidden);
        for (v, up) in hidden.iter_mut().zip(up) {
            let sigmoid = if *v >= 0. {
                1. / (1. + (-*v).exp())
            } else {
                let e = v.exp();
                e / (1. + e)
            };
            *v = (*v * sigmoid) * *up;
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite block activation".into());
        }
        self.down.execute(expert, hidden)
    }
}

pub(super) fn sample(expert: &GatedExpert) -> (usize, usize) {
    let (gate, up, down) = expert.matrices();
    let mut seen = std::collections::HashSet::new();
    let (mut total, mut hits) = (0, 0);
    for (id, m) in [gate, up, down].iter().enumerate() {
        let columns = m.cols().div_ceil(WIDTH).min(4);
        let rows = m.rows().min(16);
        for col in 0..columns {
            let index = if columns == 1 {
                0
            } else {
                col * (m.cols().div_ceil(WIDTH) - 1) / (columns - 1)
            };
            let start = index * WIDTH;
            let end = (start + WIDTH).min(m.cols());
            for row in 0..rows {
                let row = if rows == 1 {
                    0
                } else {
                    row * (m.rows() - 1) / (rows - 1)
                };
                let mut bits = [0u32; WIDTH];
                for (out, v) in bits
                    .iter_mut()
                    .zip(&m.data()[row * m.cols() + start..row * m.cols() + end])
                {
                    *out = v.to_bits();
                }
                total += 1;
                if !seen.insert((id == 2, start, end - start, bits)) {
                    hits += 1;
                }
            }
        }
    }
    (total, hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn expert() -> GatedExpert {
        GatedExpert::new(
            Tensor::new(2, 2, vec![0.5; 4]).unwrap(),
            Tensor::new(2, 2, vec![0.5; 4]).unwrap(),
            Tensor::new(2, 2, vec![0.5; 4]).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn plan_contains_only_indices_and_can_bind_verified_reloaded_snapshot() {
        let original = expert();
        let plan = Plan::compile(&original, &AdaptiveConfig::default()).unwrap();
        let before = plan.execute(&original, &[0.2, 0.3], 1024).unwrap();
        drop(original);
        let reloaded = expert();
        assert_eq!(plan.execute(&reloaded, &[0.2, 0.3], 1024).unwrap(), before);
        assert_ne!(plan.execute(&reloaded, &[0.4, 0.2], 1024).unwrap(), before);
        assert_eq!((plan.requested(), plan.executed()), (6, 2));
    }
    #[test]
    fn plan_limits_and_workspace_fail_before_execution() {
        let e = expert();
        for cfg in [
            AdaptiveConfig {
                max_candidate_bytes: 1,
                ..Default::default()
            },
            AdaptiveConfig {
                max_plan_records: 1,
                ..Default::default()
            },
            AdaptiveConfig {
                build_payload_budget: 1,
                ..Default::default()
            },
            AdaptiveConfig {
                plan_payload_budget: 1,
                ..Default::default()
            },
        ] {
            assert!(Plan::compile(&e, &cfg).is_err());
        }
        let plan = Plan::compile(&e, &AdaptiveConfig::default()).unwrap();
        assert!(
            plan.execute(&e, &[0., 0.], plan.workspace_bytes() - 1)
                .is_err()
        );
        assert!(plan.execute(&e, &[0.], 1024).is_err());
        assert!(plan.execute(&e, &[f32::NAN, 0.], 1024).is_err());
    }
}
