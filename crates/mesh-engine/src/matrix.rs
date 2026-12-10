//! Experimental batch-one GEMM adapter. Internal packing allocations are not
//! covered by the model payload budget. Benchmark before selecting this backend.
use crate::{ComputeBackend, EngineError, ExpertWeights, Result, Tensor};
#[derive(Debug, Default)]
pub struct MatrixBackend;
impl ComputeBackend for MatrixBackend {
    fn name(&self) -> &str {
        "matrixmultiply-f32"
    }
    fn execute_expert(&self, e: &ExpertWeights, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != e.input_size() {
            return Err(EngineError::DimensionMismatch {
                expected: e.input_size(),
                actual: input.len(),
            });
        }
        crate::finite(input, "input")?;
        let mut hidden = gemv(e.w1(), input)?;
        for (v, b) in hidden.iter_mut().zip(e.b1()) {
            *v += b;
            if !v.is_finite() {
                return Err(EngineError::NonFinite("hidden activation"));
            }
            *v = v.max(0.);
        }
        let mut out = gemv(e.w2(), &hidden)?;
        for (v, b) in out.iter_mut().zip(e.b2()) {
            *v += b;
        }
        crate::finite(&out, "expert output")?;
        Ok(out)
    }
}
fn gemv(matrix: &Tensor, input: &[f32]) -> Result<Vec<f32>> {
    let mut out = crate::vector_with(matrix.rows(), || 0.)?;
    gemv_into(matrix, input, &mut out)?;
    Ok(out)
}
pub(crate) fn gemv_into(matrix: &Tensor, input: &[f32], out: &mut [f32]) -> Result<()> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    if input.len() != cols || out.len() != rows {
        return Err(EngineError::DimensionMismatch {
            expected: cols,
            actual: input.len(),
        });
    }
    let max = isize::MAX as usize / std::mem::size_of::<f32>();
    let elements = rows.checked_mul(cols).ok_or(EngineError::SizeOverflow)?;
    if elements > max || rows > max || cols > max {
        return Err(EngineError::SizeOverflow);
    }
    let stride = isize::try_from(cols).map_err(|_| EngineError::SizeOverflow)?;
    // SAFETY: Tensor validates rows*cols, positive dimensions and row-major data.
    // A: rows x cols, strides(cols,1); B: cols x 1, strides(1,1).
    // C: rows x 1 initialized exclusive output slice, strides(1,1), unique addresses.
    // C does not alias A/B, slices remain alive synchronously. Checked sizes
    // and strides keep all offsets within their owning allocations.
    unsafe {
        matrixmultiply::sgemm(
            rows,
            cols,
            1,
            1.,
            matrix.data().as_ptr(),
            stride,
            1,
            input.as_ptr(),
            1,
            1,
            0.,
            out.as_mut_ptr(),
            1,
            1,
        );
    }
    crate::finite(out, "matrix product")
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Model, ReferenceBackend};
    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!(a.is_finite() && b.is_finite());
            assert!(
                (a - b).abs() <= 1e-6 + 1e-4 * a.abs().max(b.abs()),
                "{a} != {b}"
            );
        }
    }
    #[test]
    fn matches_every_expert_and_model() {
        for (input_size, hidden_size) in [(1, 1), (7, 13), (64, 128), (256, 512)] {
            let m = Model::new(Config {
                experts: 16,
                top_k: 2,
                input_size,
                hidden_size,
                seed: 42,
                memory_budget_bytes: 64 * 1024 * 1024,
            })
            .unwrap();
            let x = m.input();
            for id in 0..m.config().experts {
                let e = m.storage().acquire(id).unwrap();
                close(
                    &ReferenceBackend.execute_expert(e, &x).unwrap(),
                    &MatrixBackend.execute_expert(e, &x).unwrap(),
                );
            }
            close(
                &m.infer(&x, &ReferenceBackend).unwrap(),
                &m.infer(&x, &MatrixBackend).unwrap(),
            );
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
        assert_eq!(
            MatrixBackend.execute_expert(&e, &[2., -3.]).unwrap(),
            vec![5.5, -1.5]
        );
    }
    #[test]
    fn invalid_input_and_arithmetic() {
        let m = Model::new(Config {
            experts: 2,
            top_k: 1,
            input_size: 7,
            hidden_size: 13,
            ..Config::default()
        })
        .unwrap();
        let e = m.storage().acquire(0).unwrap();
        assert!(MatrixBackend.execute_expert(e, &[0.]).is_err());
        assert!(MatrixBackend.execute_expert(e, &[f32::NAN; 7]).is_err());
        let e = ExpertWeights::new(
            Tensor::new(1, 1, vec![f32::MAX]).unwrap(),
            vec![0.],
            Tensor::new(1, 1, vec![1.]).unwrap(),
            vec![0.],
        )
        .unwrap();
        assert!(MatrixBackend.execute_expert(&e, &[2.]).is_err());
    }
}
