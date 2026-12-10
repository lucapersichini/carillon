//! Safe slice views over existing row-major f32 buffers, sequential faer dispatch.
use crate::{EngineError, Result, Tensor, finite, mul};

pub(crate) fn project_into(
    weights: &Tensor,
    input: &[f32],
    tokens: usize,
    output: &mut [f32],
) -> Result<()> {
    if tokens == 0
        || input.len() != mul(tokens, weights.cols())?
        || output.len() != mul(tokens, weights.rows())?
    {
        return Err(EngineError::InvalidConfig("faer projection shape mismatch"));
    }
    finite(input, "faer input")?;
    matmul_seq(
        weights.data(),
        weights.rows(),
        weights.cols(),
        input,
        tokens,
        output,
    );
    finite(output, "faer projection")
}

/// Largest explicit dense thread budget.
pub(crate) const MAX_DENSE_THREADS: usize = 4;
/// Dense threads of the default kernel (at most two, bounded by the CPUs available).
pub(crate) use crate::threads::default_threads;
/// Below this many weights (4 MiB of f32) thread start-up costs more than it saves.
const MIN_SPLIT_ELEMENTS: usize = 1 << 20;
/// Chunk boundaries stay on multiples of this many output rows.
const ROW_ALIGN: usize = 16;

fn matmul_seq(w: &[f32], rows: usize, cols: usize, x: &[f32], tokens: usize, y: &mut [f32]) {
    // Safe views check slice dimensions; transpose is a view, not weight copying.
    // Library defaults/parallel pools cannot override explicit sequential policy.
    let x = faer::MatRef::from_row_major_slice(x, tokens, cols);
    let w = faer::MatRef::from_row_major_slice(w, rows, cols);
    let y = faer::MatMut::from_row_major_slice_mut(y, tokens, rows);
    faer::linalg::matmul::matmul(
        y,
        faer::Accum::Replace,
        x,
        w.transpose(),
        1.,
        faer::Par::Seq,
    );
}

/// Single-token projection with the output rows split across `threads` scoped
/// threads (the caller runs the first chunk; one thread is the sequential kernel). Each chunk is the same sequential
/// faer kernel on a disjoint row range, so results equal `project_into`. Batched
/// inputs and small matrices run unsplit. All workers are joined before return.
pub(crate) fn project_threads_into(
    weights: &Tensor,
    input: &[f32],
    tokens: usize,
    output: &mut [f32],
    threads: usize,
) -> Result<()> {
    if !(1..=MAX_DENSE_THREADS).contains(&threads) {
        return Err(EngineError::InvalidConfig(
            "faer dense thread budget must be 1..=4",
        ));
    }
    if threads == 1 || tokens != 1 || weights.data().len() < MIN_SPLIT_ELEMENTS {
        return project_into(weights, input, tokens, output);
    }
    let (rows, cols) = (weights.rows(), weights.cols());
    if input.len() != cols || output.len() != rows {
        return Err(EngineError::InvalidConfig("faer projection shape mismatch"));
    }
    finite(input, "faer input")?;
    let chunk = rows.div_ceil(threads).next_multiple_of(ROW_ALIGN);
    let data = weights.data();
    let mut failure = None;
    std::thread::scope(|scope| {
        let mut parts = output.chunks_mut(chunk).enumerate();
        let first = parts.next();
        let mut workers = Vec::new();
        for (i, out) in parts {
            let w = &data[i * chunk * cols..(i * chunk + out.len()) * cols];
            match std::thread::Builder::new()
                .name("mesh-dense-rows".into())
                .spawn_scoped(scope, move || {
                    matmul_seq(w, out.len(), cols, input, 1, out);
                }) {
                Ok(job) => workers.push(job),
                Err(_) => {
                    failure = Some("faer dense worker could not start");
                    break;
                }
            }
        }
        if failure.is_none()
            && let Some((_, out)) = first
        {
            matmul_seq(&data[..out.len() * cols], out.len(), cols, input, 1, out);
        }
        // Join every helper before inspecting any panic.
        for job in workers {
            if job.join().is_err() {
                failure.get_or_insert("faer dense worker panicked");
            }
        }
    });
    if let Some(message) = failure {
        return Err(EngineError::InvalidConfig(message));
    }
    finite(output, "faer projection")
}

/// Singular values, largest first, of a row-major `rows x cols` matrix (laboratory measurement:
/// no singular vectors are computed and the input is only read). Sequential, like the kernels above.
pub fn singular_values(rows: usize, cols: usize, row_major: &[f32]) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return Err(EngineError::InvalidConfig(
            "faer singular values of an empty matrix",
        ));
    }
    let expected = mul(rows, cols)?;
    if row_major.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected,
            actual: row_major.len(),
        });
    }
    finite(row_major, "faer singular value input")?;
    let matrix = faer::MatRef::from_row_major_slice(row_major, rows, cols);
    let mut values = matrix.singular_values().map_err(|_| {
        EngineError::InvalidConfig("faer singular value decomposition did not converge")
    })?;
    // faer documents nonincreasing order; the contract here does not depend on it.
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    finite(&values, "faer singular values")?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ProjectionKernel,
        gated::{GatedExpert, GatedKernel},
    };
    #[test]
    fn row_major_gemv_and_batched_projection_match_reference_for_odd_shapes() {
        for (m, k, n) in [(1, 1, 1), (1, 7, 13), (3, 13, 31), (1, 65, 19), (7, 65, 19)] {
            let w = Tensor::new(
                n,
                k,
                (0..n * k)
                    .map(|i| ((i * 7 % 23) as f32 - 11.) / 17.)
                    .collect(),
            )
            .unwrap();
            let x = Tensor::new(
                m,
                k,
                (0..m * k)
                    .map(|i| ((i * 13 % 31) as f32 - 15.) / 13.)
                    .collect(),
            )
            .unwrap();
            let a = crate::linear::project(&w, &x, ProjectionKernel::Reference).unwrap();
            let b = crate::linear::project(&w, &x, ProjectionKernel::Faer).unwrap();
            for (a, b) in a.data().iter().zip(b.data()) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
            }
        }
    }
    #[test]
    fn gated_expert_keeps_shape_budget_finite_and_overflow_guards() {
        let tensor = |r, c, shift| {
            Tensor::new(
                r,
                c,
                (0..r * c)
                    .map(|i| ((i * 11 + shift) % 23) as f32 / 23. - 0.5)
                    .collect(),
            )
            .unwrap()
        };
        let e = GatedExpert::new(tensor(13, 7, 1), tensor(13, 7, 7), tensor(7, 13, 11)).unwrap();
        let budget = e.workspace_bytes().unwrap();
        let x = [0.3; 7];
        let a = e.execute(&x, budget).unwrap();
        let b = e
            .execute_with_kernel(&x, budget, GatedKernel::Faer)
            .unwrap();
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 1e-5 + 2e-4 * a.abs());
        }
        for (x, budget) in [
            (vec![0.3; 7], budget - 1),
            (vec![f32::NAN; 7], budget),
            (vec![0.3; 8], budget),
        ] {
            assert!(
                e.execute_with_kernel(&x, budget, GatedKernel::Faer)
                    .is_err()
            );
        }
        let e = GatedExpert::new(
            Tensor::new(1, 1, vec![f32::MAX]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            e.execute_with_kernel(&[2.], 12, GatedKernel::Faer),
            Err(EngineError::NonFinite(_))
        ));
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;
    use crate::ProjectionKernel;
    fn tensor(rows: usize, cols: usize, salt: usize) -> Tensor {
        Tensor::new(
            rows,
            cols,
            (0..rows * cols)
                .map(|i| (((i * 7 + salt) % 23) as f32 - 11.) / 17.)
                .collect(),
        )
        .unwrap()
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
    #[test]
    fn split_projection_is_bit_identical_for_odd_and_aligned_shapes() {
        // 1024x1024 is exactly the split threshold; 4099x257 has an unaligned
        // row count and odd depth; 1100x1000 leaves a short final chunk.
        for (rows, cols) in [(1024, 1024), (4099, 257), (1100, 1000), (2049, 513)] {
            let w = tensor(rows, cols, 3);
            let x = tensor(1, cols, 5);
            let mut expected = vec![0.; rows];
            project_into(&w, x.data(), 1, &mut expected).unwrap();
            for threads in 2..=MAX_DENSE_THREADS {
                let mut got = vec![f32::NAN; rows];
                project_threads_into(&w, x.data(), 1, &mut got, threads).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&expected),
                    "{rows}x{cols} threads={threads}"
                );
            }
        }
    }
    #[test]
    fn small_and_batched_projections_run_unsplit_with_identical_bits() {
        let small = tensor(64, 2048, 1);
        let big = tensor(1100, 1000, 2);
        for (w, tokens) in [(&small, 1), (&big, 3)] {
            let x = tensor(tokens, w.cols(), 9);
            let mut expected = vec![0.; tokens * w.rows()];
            project_into(w, x.data(), tokens, &mut expected).unwrap();
            let mut got = vec![0.; tokens * w.rows()];
            project_threads_into(w, x.data(), tokens, &mut got, 4).unwrap();
            assert_eq!(bits(&got), bits(&expected));
        }
    }
    #[test]
    fn rejects_unbounded_budgets_bad_shapes_and_nonfinite_input() {
        let w = tensor(1100, 1000, 2);
        let x = tensor(1, 1000, 1);
        let mut out = vec![0.; 1100];
        for threads in [0, 5, 255] {
            assert!(project_threads_into(&w, x.data(), 1, &mut out, threads).is_err());
        }
        assert!(project_threads_into(&w, x.data(), 1, &mut out[..10], 2).is_err());
        let mut bad = x.data().to_vec();
        bad[3] = f32::NAN;
        assert!(project_threads_into(&w, &bad, 1, &mut out, 2).is_err());
        for n in 1..=MAX_DENSE_THREADS {
            assert_eq!(
                ProjectionKernel::faer_threads(n).unwrap(),
                ProjectionKernel::FaerThreads(n as u8)
            );
            assert_eq!(ProjectionKernel::FaerThreads(n as u8).dense_threads(), n);
        }
        assert!(ProjectionKernel::faer_threads(0).is_err());
        assert!(ProjectionKernel::faer_threads(5).is_err());
    }
    #[test]
    fn kernel_enum_dispatches_the_split_path_end_to_end() {
        let w = tensor(1100, 1000, 4);
        let x = tensor(1, 1000, 6);
        let a = crate::linear::project(&w, &x, ProjectionKernel::Faer).unwrap();
        let b = crate::linear::project(&w, &x, ProjectionKernel::FaerThreads(4)).unwrap();
        assert_eq!(bits(a.data()), bits(b.data()));
        assert!(crate::linear::project(&w, &x, ProjectionKernel::FaerThreads(0)).is_err());
    }
    #[test]
    fn the_default_kernel_is_automatic_bounded_and_bit_identical_to_sequential() {
        let n = ProjectionKernel::Faer.dense_threads();
        assert!((1..=crate::threads::DEFAULT_THREADS).contains(&n));
        assert_eq!(n, default_threads());
        let w = tensor(1100, 1000, 8);
        let x = tensor(1, 1000, 2);
        let auto = crate::linear::project(&w, &x, ProjectionKernel::Faer).unwrap();
        let sequential = crate::linear::project(&w, &x, ProjectionKernel::FaerThreads(1)).unwrap();
        assert_eq!(bits(auto.data()), bits(sequential.data()));
        assert_eq!(ProjectionKernel::Reference.dense_threads(), 1);
    }
}

#[cfg(test)]
mod spectrum_tests {
    use super::*;
    fn close(a: f32, b: f32) {
        assert!((a - b).abs() <= 1e-5 * b.abs().max(1.), "{a} != {b}");
    }
    #[test]
    fn diagonal_matrices_give_their_sorted_absolute_entries() {
        let mut square = vec![0.; 16];
        for (i, d) in [3., -1., 4., 2.].into_iter().enumerate() {
            square[i * 4 + i] = d;
        }
        let s = singular_values(4, 4, &square).unwrap();
        assert_eq!(s.len(), 4);
        for (a, b) in s.iter().zip([4., 3., 2., 1.]) {
            close(*a, b);
        }
        // Rectangular in both orientations: min(rows, cols) values, extra rows and columns are zero.
        let (mut wide, mut tall) = (vec![0.; 15], vec![0.; 15]);
        for (i, d) in [5., 0.5, 2.].into_iter().enumerate() {
            wide[i * 5 + i] = d;
            tall[i * 3 + i] = d;
        }
        for s in [
            singular_values(3, 5, &wide).unwrap(),
            singular_values(5, 3, &tall).unwrap(),
        ] {
            assert_eq!(s.len(), 3);
            for (a, b) in s.iter().zip([5., 2., 0.5]) {
                close(*a, b);
            }
        }
    }
    #[test]
    fn a_rank_one_outer_product_has_one_value_equal_to_the_product_of_norms() {
        let (rows, cols) = (6, 4);
        let u: Vec<f32> = (0..rows).map(|i| (i as f32) - 2.).collect();
        let v: Vec<f32> = (0..cols).map(|j| 1. + (j as f32) * 0.5).collect();
        let w: Vec<f32> = u
            .iter()
            .flat_map(|a| v.iter().map(move |b| a * b))
            .collect();
        let norm = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>().sqrt();
        let s = singular_values(rows, cols, &w).unwrap();
        assert_eq!(s.len(), cols);
        close(s[0], norm(&u) * norm(&v));
        for rest in &s[1..] {
            assert!(*rest <= 1e-5 * s[0], "{rest}");
        }
    }
    #[test]
    fn the_identity_has_all_singular_values_one_and_order_and_energy_hold_for_dense_input() {
        let identity: Vec<f32> = (0..25).map(|i| f32::from(i % 6 == 0)).collect();
        for s in singular_values(5, 5, &identity).unwrap() {
            close(s, 1.);
        }
        let w: Vec<f32> = (0..7 * 11)
            .map(|i| (((i * 13 + 5) % 17) as f32 - 8.) / 5.)
            .collect();
        let s = singular_values(7, 11, &w).unwrap();
        assert_eq!(s.len(), 7);
        assert!(s.windows(2).all(|p| p[0] >= p[1]) && s[6] >= 0.);
        // The squared values add up to the squared Frobenius norm.
        let energy: f64 = s.iter().map(|x| f64::from(*x).powi(2)).sum();
        let frobenius: f64 = w.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!(
            (energy - frobenius).abs() <= 1e-4 * frobenius,
            "{energy} {frobenius}"
        );
    }
    #[test]
    fn bad_shapes_and_nonfinite_input_are_rejected() {
        let ok = vec![1.; 6];
        assert!(singular_values(2, 3, &ok).is_ok());
        for (rows, cols, len) in [(0, 3, 0), (2, 0, 0), (2, 3, 5), (3, 3, 6), (2, 4, 6)] {
            assert!(
                singular_values(rows, cols, &ok[..len]).is_err(),
                "{rows}x{cols}"
            );
        }
        assert!(matches!(
            singular_values(2, 3, &ok[..5]),
            Err(EngineError::DimensionMismatch {
                expected: 6,
                actual: 5
            })
        ));
        assert!(singular_values(usize::MAX, 2, &ok).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut w = ok.clone();
            w[4] = bad;
            assert!(matches!(
                singular_values(2, 3, &w),
                Err(EngineError::NonFinite(_))
            ));
        }
    }
}
