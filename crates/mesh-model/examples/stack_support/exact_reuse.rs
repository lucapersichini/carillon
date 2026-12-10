//! Benchmark-only exact storage reuse and distributive regrouping. No quantizer.
use mesh_engine::{Tensor, gated::GatedExpert};
use std::collections::HashMap;

#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}
impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert!((1..=2048).contains(&rows) && (1..=2048).contains(&cols));
        assert_eq!(data.len(), rows * cols);
        assert!(data.iter().all(|x| x.is_finite()));
        Self { rows, cols, data }
    }
    #[cfg(test)]
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.data
            .chunks_exact(self.cols)
            .map(|r| dot(r, x))
            .collect()
    }
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}
fn dot(a: &[f32], x: &[f32]) -> f32 {
    a.iter().zip(x).fold(0., |sum, (w, x)| sum + w * x)
}

pub struct Rows {
    cols: usize,
    values: Vec<f32>,
    aliases: Vec<u32>,
}
impl Rows {
    pub fn compile(m: &Matrix) -> Self {
        let mut keys = HashMap::<Vec<u32>, u32>::new();
        let mut values = Vec::new();
        let mut aliases = Vec::new();
        for row in m.data.chunks_exact(m.cols) {
            let key: Vec<_> = row.iter().map(|x| x.to_bits()).collect();
            let next = keys.len() as u32;
            let id = *keys.entry(key).or_insert_with(|| {
                values.extend_from_slice(row);
                next
            });
            aliases.push(id);
        }
        Self {
            cols: m.cols,
            values,
            aliases,
        }
    }
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let unique: Vec<_> = self
            .values
            .chunks_exact(self.cols)
            .map(|r| dot(r, x))
            .collect();
        self.aliases.iter().map(|&i| unique[i as usize]).collect()
    }
    pub fn bytes(&self) -> usize {
        4 * (self.values.len() + self.aliases.len())
    }
    pub fn unique_rows(&self) -> usize {
        self.values.len() / self.cols
    }
}

pub struct Groups {
    cols: usize,
    // Each row owns groups in first-occurrence order. Index order within each
    // group follows the original columns. HashMap iteration never sets arithmetic order.
    row_offsets: Vec<u32>,
    group_offsets: Vec<u32>,
    values: Vec<f32>,
    columns: Vec<u16>,
}
impl Groups {
    pub fn compile(m: &Matrix) -> Self {
        let mut out = Self {
            cols: m.cols,
            row_offsets: vec![0],
            group_offsets: vec![0],
            values: Vec::new(),
            columns: Vec::new(),
        };
        for row in m.data.chunks_exact(m.cols) {
            let mut ids = HashMap::new();
            let mut groups: Vec<(f32, Vec<u16>)> = Vec::new();
            for (col, &w) in row.iter().enumerate() {
                let next = groups.len();
                let id = *ids.entry(w.to_bits()).or_insert_with(|| {
                    groups.push((w, Vec::new()));
                    next
                });
                groups[id].1.push(col as u16);
            }
            for (w, columns) in groups {
                out.values.push(w);
                out.columns.extend(columns);
                out.group_offsets.push(out.columns.len() as u32);
            }
            out.row_offsets.push(out.values.len() as u32);
        }
        out
    }
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.row_offsets
            .windows(2)
            .map(|row| {
                let mut output = 0.;
                for g in row[0] as usize..row[1] as usize {
                    let columns = &self.columns
                        [self.group_offsets[g] as usize..self.group_offsets[g + 1] as usize];
                    let sum = columns.iter().fold(0., |s, &i| s + x[i as usize]);
                    output += self.values[g] * sum;
                }
                output
            })
            .collect()
    }
    pub fn bytes(&self) -> usize {
        4 * (self.row_offsets.len() + self.group_offsets.len() + self.values.len())
            + 2 * self.columns.len()
    }
    pub fn groups(&self) -> usize {
        self.values.len()
    }
}

#[derive(Clone)]
pub struct Weights {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}
impl Weights {
    pub fn native(&self) -> GatedExpert {
        let tensor = |m: &Matrix| Tensor::new(m.rows, m.cols, m.data.clone()).unwrap();
        GatedExpert::new(tensor(&self.gate), tensor(&self.up), tensor(&self.down)).unwrap()
    }
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
    pub fn bits(&self) -> Vec<u32> {
        // Benchmark bank uses one fixed shape; include shape anyway to prevent
        // accidentally interning differently shaped matrices with identical bytes.
        let mut key = vec![self.gate.rows as u32, self.gate.cols as u32];
        key.extend(
            self.gate
                .data
                .iter()
                .chain(&self.up.data)
                .chain(&self.down.data)
                .map(|x| x.to_bits()),
        );
        key
    }
}
pub fn swiglu(mut gate: Vec<f32>, up: Vec<f32>, down: impl FnOnce(&[f32]) -> Vec<f32>) -> Vec<f32> {
    for (v, up) in gate.iter_mut().zip(up) {
        let sigmoid = if *v >= 0. {
            1. / (1. + (-*v).exp())
        } else {
            let e = v.exp();
            e / (1. + e)
        };
        *v = (*v * sigmoid) * up;
    }
    down(&gate)
}
pub struct RowExpert {
    pub gate: Rows,
    pub up: Rows,
    pub down: Rows,
}
impl RowExpert {
    pub fn compile(w: &Weights) -> Self {
        Self {
            gate: Rows::compile(&w.gate),
            up: Rows::compile(&w.up),
            down: Rows::compile(&w.down),
        }
    }
    pub fn execute(&self, x: &[f32]) -> Vec<f32> {
        swiglu(self.gate.project(x), self.up.project(x), |h| {
            self.down.project(h)
        })
    }
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}
pub struct GroupExpert {
    pub gate: Groups,
    pub up: Groups,
    pub down: Groups,
}
impl GroupExpert {
    pub fn compile(w: &Weights) -> Self {
        Self {
            gate: Groups::compile(&w.gate),
            up: Groups::compile(&w.up),
            down: Groups::compile(&w.down),
        }
    }
    pub fn execute(&self, x: &[f32]) -> Vec<f32> {
        swiglu(self.gate.project(x), self.up.project(x), |h| {
            self.down.project(h)
        })
    }
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// Identical *complete* experts can reuse outputs for the same input. Different
/// experts cannot merge their matrices through SwiGLU. Logical aggregation order stays intact.
pub fn intern(weights: &[Weights]) -> (Vec<usize>, Vec<GatedExpert>, usize) {
    let mut keys = HashMap::new();
    let mut aliases = Vec::new();
    let mut unique = Vec::new();
    let mut bytes = 0;
    for w in weights {
        let next = unique.len();
        let id = *keys.entry(w.bits()).or_insert_with(|| {
            unique.push(w.native());
            bytes += w.bytes();
            next
        });
        aliases.push(id);
    }
    bytes += aliases.len() * size_of::<usize>();
    (aliases, unique, bytes)
}

pub fn fixture(input: usize, hidden: usize, kind: &str, mut seed: u64) -> Weights {
    let mut matrix = |rows: usize, cols: usize| {
        let mut data = Vec::new();
        for row in 0..rows {
            if kind == "repeated-rows" && row % 8 != 0 {
                let start = (row / 8 * 8) * cols;
                data.extend_from_within(start..start + cols);
                continue;
            }
            for _ in 0..cols {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let value = if kind == "repeated-values" {
                    ((seed >> 32) % 8) as f32 - 3.5
                } else {
                    (seed >> 40) as f32 / (1u32 << 24) as f32 - 0.5
                };
                data.push(value / (cols as f32).sqrt());
            }
        }
        Matrix::new(rows, cols, data)
    };
    Weights {
        gate: matrix(hidden, input),
        up: matrix(hidden, input),
        down: matrix(input, hidden),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_storage_reconstructs_every_original_weight_bit() {
        let w = fixture(16, 32, "repeated-values", 42);
        for m in [&w.gate, &w.up, &w.down] {
            let g = Groups::compile(m);
            let mut bits = vec![0u32; m.data.len()];
            for (row, range) in g.row_offsets.windows(2).enumerate() {
                for group in range[0] as usize..range[1] as usize {
                    for &col in &g.columns
                        [g.group_offsets[group] as usize..g.group_offsets[group + 1] as usize]
                    {
                        bits[row * m.cols + col as usize] = g.values[group].to_bits();
                    }
                }
            }
            assert_eq!(bits, m.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
    }
    #[test]
    fn unequal_experts_cannot_merge_weights_through_nonlinearity() {
        let make = |gate| Weights {
            gate: Matrix::new(1, 1, vec![gate]),
            up: Matrix::new(1, 1, vec![1.]),
            down: Matrix::new(1, 1, vec![1.]),
        };
        let a = make(1.).native().execute(&[1.], 64).unwrap()[0];
        let b = make(2.).native().execute(&[1.], 64).unwrap()[0];
        let merged = make(1.5).native().execute(&[1.], 64).unwrap()[0];
        assert!(((a + b) * 0.5 - merged).abs() > 0.01);
    }
    #[test]
    fn exact_rows_and_complete_experts_reuse_without_changing_bits() {
        let w = fixture(16, 32, "repeated-rows", 42);
        let x = vec![0.125; 16];
        let expected = w.native().execute(&x, 4096).unwrap();
        let rows = RowExpert::compile(&w);
        assert_eq!(
            rows.execute(&x)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(rows.gate.unique_rows(), 4);
        let (aliases, experts, _) = intern(&[w.clone(), w]);
        assert_eq!(aliases, [0, 0]);
        assert_eq!(experts.len(), 1);
    }
    #[test]
    fn grouped_exact_coefficients_match_f64_dot_on_well_conditioned_input() {
        let m = Matrix::new(2, 4, vec![2., 3., 2., 3., -1., -1., 4., 4.]);
        let x = [0.25, 0.5, -0.125, 0.75];
        let grouped = Groups::compile(&m);
        assert_eq!(grouped.groups(), 4);
        for (row, y) in m.data.chunks_exact(4).zip(grouped.project(&x)) {
            let gold: f64 = row
                .iter()
                .zip(x)
                .map(|(&a, b)| f64::from(a) * f64::from(b))
                .sum();
            assert!((f64::from(y) - gold).abs() < 1e-6);
        }
    }
    #[test]
    fn regrouping_is_not_bitwise_equivalent_under_cancellation() {
        let m = Matrix::new(1, 3, vec![1., 2., 1.]);
        let x = [1e20, 1., -1e20];
        assert_eq!(m.project(&x), [0.]);
        assert_eq!(Groups::compile(&m).project(&x), [2.]);
    }
    #[test]
    fn exact_keys_distinguish_signed_zero_and_adjacent_float_values() {
        let m = Matrix::new(2, 2, vec![0., 1., -0., f32::from_bits(1f32.to_bits() + 1)]);
        assert_eq!(Rows::compile(&m).unique_rows(), 2);
        assert_eq!(Groups::compile(&m).groups(), 4);
    }
    #[test]
    fn unique_control_does_not_claim_free_compression() {
        let w = fixture(16, 32, "unique", 42);
        let r = RowExpert::compile(&w);
        let g = GroupExpert::compile(&w);
        assert!(r.bytes() > w.bytes());
        assert!(g.bytes() > w.bytes());
        let (_, experts, _) = intern(&[w, fixture(16, 32, "unique", 43)]);
        assert_eq!(experts.len(), 2);
    }
}
