//! Benchmark-only common-subexpression elimination of identical block dot products.
use super::reuse::{Matrix, Weights, swiglu};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Operation {
    block: u32,
    offset: u32,
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Counts {
    pub requested: usize,
    pub executed: usize,
    pub multiplications: usize,
}
impl Counts {
    fn add(self, rhs: Self) -> Self {
        Self {
            requested: self.requested + rhs.requested,
            executed: self.executed + rhs.executed,
            multiplications: self.multiplications + rhs.multiplications,
        }
    }
}
pub struct Scope {
    cols: usize,
    blocks: Vec<Vec<f32>>,
    operations: Vec<Operation>,
    rows: Vec<Vec<u32>>,
}
impl Scope {
    pub fn compile(matrices: &[&Matrix], width: usize, share_projections: bool) -> Self {
        assert!(!matrices.is_empty() && (1..=128).contains(&width));
        let cols = matrices[0].cols;
        assert!(matrices.iter().all(|m| m.cols == cols));
        let mut out = Self {
            cols,
            blocks: Vec::new(),
            operations: Vec::new(),
            rows: Vec::new(),
        };
        let mut weights = HashMap::<Vec<u32>, u32>::new();
        let mut operations = HashMap::<(usize, u32, usize), u32>::new();
        for (matrix_index, m) in matrices.iter().enumerate() {
            for row in m.data.chunks_exact(cols) {
                let mut ids = Vec::new();
                for (position, block) in row.chunks(width).enumerate() {
                    let next = out.blocks.len() as u32;
                    // Full bits/length are compared on hash collisions. Fixed f32,
                    // contiguous row-major dot operator; no cross-kernel reuse.
                    let id = *weights
                        .entry(block.iter().map(|v| v.to_bits()).collect())
                        .or_insert_with(|| {
                            out.blocks.push(block.to_vec());
                            next
                        });
                    let offset = position * width;
                    let namespace = if share_projections { 0 } else { matrix_index };
                    let next = out.operations.len() as u32;
                    let op = *operations
                        .entry((namespace, id, offset))
                        .or_insert_with(|| {
                            out.operations.push(Operation {
                                block: id,
                                offset: offset as u32,
                            });
                            next
                        });
                    ids.push(op);
                }
                out.rows.push(ids);
            }
        }
        out
    }
    fn dot(&self, id: u32, x: &[f32], counts: &mut Counts) -> f32 {
        let op = self.operations[id as usize];
        let w = &self.blocks[op.block as usize];
        let start = op.offset as usize;
        counts.executed += 1;
        counts.multiplications += w.len();
        w.iter()
            .zip(&x[start..start + w.len()])
            .fold(0., |s, (a, b)| s + a * b)
    }
    pub fn execute(&self, x: &[f32], reuse: bool) -> (Vec<f32>, Counts) {
        assert_eq!(x.len(), self.cols);
        assert!(x.iter().all(|v| v.is_finite()));
        // A fresh value array for this immutable activation slice only. This
        // scope cannot leak results across tokens/requests or into down(hidden).
        let mut counts = Counts::default();
        let memo: Vec<_> = if reuse {
            (0..self.operations.len())
                .map(|id| self.dot(id as u32, x, &mut counts))
                .collect()
        } else {
            Vec::new()
        };
        let output: Vec<f32> = self
            .rows
            .iter()
            .map(|row| {
                let mut sum = 0.;
                for &id in row {
                    counts.requested += 1;
                    sum += if reuse {
                        memo[id as usize]
                    } else {
                        self.dot(id, x, &mut counts)
                    };
                }
                sum
            })
            .collect();
        assert!(output.iter().all(|v| v.is_finite()));
        (output, counts)
    }
    pub fn weight_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.len() * 4).sum()
    }
    pub fn plan_bytes(&self) -> usize {
        self.operations.len() * size_of::<Operation>()
            + self.rows.iter().map(|r| r.len() * 4).sum::<usize>()
    }
    pub fn memo_bytes(&self) -> usize {
        self.operations.len() * 4
    }
    fn structural_counts(&self) -> Counts {
        Counts {
            requested: self.rows.iter().map(Vec::len).sum(),
            executed: self.operations.len(),
            multiplications: self
                .operations
                .iter()
                .map(|op| self.blocks[op.block as usize].len())
                .sum(),
        }
    }
}
pub struct Expert {
    pair: Scope,
    down: Scope,
    hidden: usize,
}
impl Expert {
    pub fn operation_counts(&self) -> Counts {
        self.pair
            .structural_counts()
            .add(self.down.structural_counts())
    }
    pub fn compile(w: &Weights, width: usize, share_projections: bool) -> Self {
        assert_eq!((w.gate.rows, w.gate.cols), (w.up.rows, w.up.cols));
        assert_eq!((w.down.rows, w.down.cols), (w.gate.cols, w.gate.rows));
        Self {
            pair: Scope::compile(&[&w.gate, &w.up], width, share_projections),
            down: Scope::compile(&[&w.down], width, true),
            hidden: w.gate.rows,
        }
    }
    pub fn execute(&self, x: &[f32], reuse: bool) -> (Vec<f32>, Counts) {
        let (mut gate, first) = self.pair.execute(x, reuse);
        let up = gate.split_off(self.hidden);
        let mut second = Counts::default();
        let out = swiglu(gate, up, |hidden| {
            let (out, counts) = self.down.execute(hidden, reuse);
            second = counts;
            out
        });
        (out, first.add(second))
    }
    pub fn weight_bytes(&self) -> usize {
        self.pair.weight_bytes() + self.down.weight_bytes()
    }
    pub fn plan_bytes(&self) -> usize {
        self.pair.plan_bytes() + self.down.plan_bytes()
    }
    /// Memo scalar payload only, excluding vectors, activations, allocations.
    pub fn memo_bytes(&self) -> usize {
        self.pair.memo_bytes() + self.down.memo_bytes()
    }
}

/// Same authored weights for every tested compiler block size. Repeated pieces
/// are originally present, not obtained by rounding or training modifications.
pub fn repeated_fixture(input: usize, hidden: usize) -> Weights {
    let pool = |cols: usize, mut seed: u64| -> Vec<Vec<f32>> {
        (0..8)
            .map(|_| {
                (0..32)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5) / (cols as f32).sqrt()
                    })
                    .collect()
            })
            .collect()
    };
    let shared = pool(input, 42);
    let down = pool(hidden, 123);
    let matrix = |rows: usize, cols: usize, pool: &[Vec<f32>], mut seed: u64| {
        let mut data = Vec::new();
        for _ in 0..rows {
            for _ in 0..cols / 32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                data.extend_from_slice(&pool[((seed >> 32) % 8) as usize]);
            }
        }
        Matrix::new(rows, cols, data)
    };
    Weights {
        gate: matrix(hidden, input, &shared, 17),
        up: matrix(hidden, input, &shared, 93),
        down: matrix(input, hidden, &down, 57),
    }
}
pub fn share_alternate_gate_up_blocks(w: &mut Weights) {
    for (gate, up) in w
        .gate
        .data
        .chunks_exact(w.gate.cols)
        .zip(w.up.data.chunks_exact_mut(w.up.cols))
    {
        for (i, (g, u)) in gate.chunks(32).zip(up.chunks_mut(32)).enumerate() {
            if i.is_multiple_of(2) {
                u.copy_from_slice(g);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_weights_different_input_offsets_are_different_operations() {
        let m = Matrix::new(1, 4, vec![1., 2., 1., 2.]);
        let s = Scope::compile(&[&m], 2, true);
        let (out, c) = s.execute(&[1., 2., 4., 8.], true);
        assert_eq!(out, [25.]);
        assert_eq!((c.requested, c.executed), (2, 2));
        assert_eq!(s.blocks.len(), 1);
    }
    #[test]
    fn equal_operations_across_distinct_projections_are_computed_once() {
        let a = Matrix::new(2, 4, vec![1., 2., 3., 4., 5., 6., 7., 8.]);
        let b = Matrix::new(2, 4, vec![1., 2., 9., 10., 11., 12., 7., 8.]);
        let shared = Scope::compile(&[&a, &b], 2, true);
        let separate = Scope::compile(&[&a, &b], 2, false);
        let x = [0.25, -0.5, 0.75, 1.];
        let (gold, n) = shared.execute(&x, false);
        let (actual, c) = shared.execute(&x, true);
        let (other, d) = separate.execute(&x, true);
        assert_eq!(gold, actual);
        assert_eq!(actual, other);
        assert_eq!((n.executed, c.executed, d.executed), (8, 6, 8));
        assert_eq!(n.multiplications, 16);
        assert_eq!(c.multiplications, 12);
    }
    #[test]
    fn values_never_survive_into_another_activation_scope() {
        let m = Matrix::new(2, 2, vec![1., 2., 1., 2.]);
        let s = Scope::compile(&[&m], 2, true);
        assert_eq!(s.execute(&[1., 2.], true).0, [5., 5.]);
        assert_eq!(s.execute(&[3., 4.], true).0, [11., 11.]);
    }
    #[test]
    fn ragged_block_shape_and_signed_zero_bits_are_preserved() {
        let m = Matrix::new(2, 5, vec![0., 1., 2., 3., 4., -0., 1., 2., 3., 4.]);
        let s = Scope::compile(&[&m], 2, true);
        assert_eq!(s.blocks.len(), 4);
        for (row, ids) in s.rows.iter().enumerate() {
            let bits: Vec<_> = ids
                .iter()
                .flat_map(|&id| {
                    s.blocks[s.operations[id as usize].block as usize]
                        .iter()
                        .map(|v| v.to_bits())
                })
                .collect();
            assert_eq!(
                bits,
                m.data[row * 5..row * 5 + 5]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn down_uses_nonlinear_hidden_scope_not_original_input() {
        let m = Matrix::new(2, 2, vec![1., 2., 3., 4.]);
        let w = Weights {
            gate: m.clone(),
            up: m.clone(),
            down: m,
        };
        let e = Expert::compile(&w, 2, true);
        let x = [0.25, 0.75];
        let gold = w.native().execute(&x, 128).unwrap();
        let (actual, c) = e.execute(&x, true);
        assert_eq!(gold, actual);
        assert_eq!(c.executed, 4);
        assert_eq!(c.requested, 6);
    }
    #[test]
    fn common_subexpressions_preserve_blocked_bits_but_blocking_can_reassociate() {
        let m = Matrix::new(1, 4, vec![1.; 4]);
        let s = Scope::compile(&[&m], 2, true);
        let x = [1e20, 1., -1e20, 1.];
        assert_eq!(m.project(&x), [1.]);
        assert_eq!(s.execute(&x, false).0, [0.]);
        assert_eq!(s.execute(&x, true).0, [0.]);
    }
}
