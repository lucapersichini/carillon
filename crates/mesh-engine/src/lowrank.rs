//! Laboratory measurement (ADR 0081): how well a rank-k product reproduces a projection `W x` for the inputs `x` the model really
//! produces, which is what matters, and not for `W` alone (ADR 0080). With the second moment `S = E[x x^T]` of the inputs, the expected
//! squared error of a replacement `W'` is `||(W - W') S^(1/2)||_F^2`, so the best rank-k replacement for it comes from the SVD of
//! `W S^(1/2)` (activation-weighted SVD). The factorization is fitted on one half of the inputs and its error is measured on the
//! other half, so that a second moment estimated from few samples cannot make a matrix look more compressible than it is.
//! Nothing here touches an inference path: it only reads the numbers it is given.
use crate::{EngineError, Result, finite, mul};
use faer::{Accum, Mat, MatMut, MatRef, Par, Side, linalg::matmul::matmul};

/// `x > 0`, false for NaN as well.
fn positive(x: f64) -> bool {
    x > 0.
}

fn product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1., Par::Seq);
    out
}

/// `sum_ij a_ij b_ij`.
fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut total = 0.;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            total += a[(i, j)] * b[(i, j)];
        }
    }
    total
}

/// Adds `X^T X` to the `dim x dim` row-major `accumulator`, where `rows` holds the `n x dim` row-major inputs `X`; accumulates in f64.
pub fn gram_accumulate(dim: usize, rows: &[f32], accumulator: &mut [f64]) -> Result<()> {
    if dim == 0
        || rows.is_empty()
        || !rows.len().is_multiple_of(dim)
        || accumulator.len() != mul(dim, dim)?
    {
        return Err(EngineError::InvalidConfig(
            "gram accumulation shape mismatch",
        ));
    }
    finite(rows, "gram input")?;
    let n = rows.len() / dim;
    let x = Mat::<f64>::from_fn(n, dim, |i, j| f64::from(rows[i * dim + j]));
    matmul(
        MatMut::from_row_major_slice_mut(accumulator, dim, dim),
        Accum::Add,
        x.transpose(),
        x.as_ref(),
        1.,
        Par::Seq,
    );
    Ok(())
}

/// The square root of a second moment and its inverse, from its eigendecomposition (with a small ridge, a share of the mean
/// eigenvalue, so that directions the inputs never use stay invertible).
pub struct InputBasis {
    dim: usize,
    /// `U L^(1/2)`: `W` times this has the singular values of `W S^(1/2)`.
    scale: Mat<f64>,
    /// `L^(-1/2) U^T`, the inverse of `scale`.
    unscale: Mat<f64>,
    eigenvalues: Vec<f64>,
}

impl InputBasis {
    /// `second_moment` is the `dim x dim` row-major sum of `x x^T` over `count` inputs.
    pub fn new(second_moment: &[f64], dim: usize, count: u64, ridge_share: f64) -> Result<Self> {
        if dim == 0
            || count == 0
            || second_moment.len() != mul(dim, dim)?
            || !(0. ..1.).contains(&ridge_share)
            || second_moment.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidConfig("input basis shape mismatch"));
        }
        let count = count as f64;
        let moment = Mat::<f64>::from_fn(dim, dim, |i, j| second_moment[i * dim + j] / count);
        let eigen = moment
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| EngineError::InvalidConfig("faer eigendecomposition did not converge"))?;
        let (u, s) = (eigen.U(), eigen.S().column_vector());
        // Nondecreasing from faer; tiny negative values are rounding.
        let values: Vec<f64> = (0..dim).map(|i| s[i].max(0.)).collect();
        let mean = values.iter().sum::<f64>() / dim as f64;
        if !positive(mean) {
            return Err(EngineError::InvalidConfig("the inputs are all zero"));
        }
        let ridge = ridge_share * mean;
        let root: Vec<f64> = values.iter().map(|v| (v + ridge).sqrt()).collect();
        let scale = Mat::<f64>::from_fn(dim, dim, |i, j| u[(i, j)] * root[j]);
        let unscale = Mat::<f64>::from_fn(dim, dim, |j, i| u[(i, j)] / root[j]);
        let mut eigenvalues = values;
        eigenvalues.reverse();
        Ok(Self {
            dim,
            scale,
            unscale,
            eigenvalues,
        })
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Eigenvalues of the second moment, largest first.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }
}

/// What a rank-`rank` replacement of a matrix does to its output.
#[derive(Debug, Clone, PartialEq)]
pub struct RankReport {
    pub rank: usize,
    /// Share of the expected output energy on the fitting inputs that the best rank-`rank` product keeps (`sum s_i^2` of `W S^(1/2)`).
    pub weighted_energy: f64,
    /// Expected squared error of the activation-weighted rank-`rank` product on the held-out inputs, over their output energy.
    pub test_error: f64,
    /// The same for the plain SVD of `W`, which ignores the inputs.
    pub test_error_plain: f64,
}

fn error_of(w: &Mat<f64>, approx: &Mat<f64>, test: &Mat<f64>, total: f64) -> f64 {
    let delta = Mat::<f64>::from_fn(w.nrows(), w.ncols(), |i, j| w[(i, j)] - approx[(i, j)]);
    let through = product(delta.as_ref(), test.as_ref());
    dot(&through, &delta) / total
}

/// For the `rows x cols` row-major matrix `weights`: the activation-weighted low-rank products fitted on the inputs of `fit`, and the
/// plain ones, measured on the inputs whose second moment (a sum over `test_count` inputs) is `test_moment`, at each of `ranks`.
pub fn weighted_ranks(
    rows: usize,
    cols: usize,
    weights: &[f32],
    fit: &InputBasis,
    test_moment: &[f64],
    test_count: u64,
    ranks: &[usize],
) -> Result<Vec<RankReport>> {
    let smaller = rows.min(cols);
    if rows == 0
        || cols != fit.dim
        || weights.len() != mul(rows, cols)?
        || test_moment.len() != mul(cols, cols)?
        || test_count == 0
        || ranks.is_empty()
        || ranks.iter().any(|k| !(1..=smaller).contains(k))
    {
        return Err(EngineError::InvalidConfig(
            "weighted rank report shape mismatch",
        ));
    }
    finite(weights, "weighted rank weights")?;
    let w = Mat::<f64>::from_fn(rows, cols, |i, j| f64::from(weights[i * cols + j]));
    let test = Mat::<f64>::from_fn(cols, cols, |i, j| {
        test_moment[i * cols + j] / test_count as f64
    });
    let total = dot(&product(w.as_ref(), test.as_ref()), &w);
    if !positive(total) {
        return Err(EngineError::InvalidConfig(
            "the matrix has no output energy",
        ));
    }
    let weighted = product(w.as_ref(), fit.scale.as_ref());
    let svd_error = |_| EngineError::InvalidConfig("faer svd did not converge");
    let svd_weighted = weighted.thin_svd().map_err(svd_error)?;
    let svd_plain = w.thin_svd().map_err(svd_error)?;
    let (uw, sw, vw) = (
        svd_weighted.U(),
        svd_weighted.S().column_vector(),
        svd_weighted.V(),
    );
    let (up, sp, vp) = (svd_plain.U(), svd_plain.S().column_vector(), svd_plain.V());
    let energy: f64 = (0..smaller).map(|i| sw[i] * sw[i]).sum();
    if !positive(energy) {
        return Err(EngineError::InvalidConfig(
            "the matrix has no weighted energy",
        ));
    }
    let mut report = Vec::with_capacity(ranks.len());
    for &k in ranks {
        let weighted_energy = (0..k).map(|i| sw[i] * sw[i]).sum::<f64>() / energy;
        // W' = U_k S_k (V_k^T L^(-1/2) U^T): the product that is best for the fitting inputs.
        let us = Mat::<f64>::from_fn(rows, k, |i, j| uw[(i, j)] * sw[j]);
        let vt = Mat::<f64>::from_fn(k, cols, |j, i| vw[(i, j)]);
        let approx = product(
            us.as_ref(),
            product(vt.as_ref(), fit.unscale.as_ref()).as_ref(),
        );
        let plain_us = Mat::<f64>::from_fn(rows, k, |i, j| up[(i, j)] * sp[j]);
        let plain_vt = Mat::<f64>::from_fn(k, cols, |j, i| vp[(i, j)]);
        let plain = product(plain_us.as_ref(), plain_vt.as_ref());
        report.push(RankReport {
            rank: k,
            weighted_energy,
            test_error: error_of(&w, &approx, &test, total),
            test_error_plain: error_of(&w, &plain, &test, total),
        });
    }
    Ok(report)
}

/// Where in a layer the inputs were seen: the normalized hidden state that the query, key and value projections read, and the one
/// that the gate and up projections of every expert read.
pub const SITE_ATTENTION: u8 = 0;
pub const SITE_EXPERT_INPUT: u8 = 1;
/// Fitting half and held-out half of the inputs.
pub const SPLIT_FIT: u8 = 0;
pub const SPLIT_TEST: u8 = 1;

/// A sum of `x x^T` over `count` inputs of one place of one layer and one half.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    pub layer: u32,
    pub site: u8,
    pub split: u8,
    pub count: u64,
    pub sum: Vec<f64>,
}

/// The layer, site, half and count of an entry of a second moment file.
pub type MomentEntry = (u32, u8, u8, u64);

const MAGIC: &[u8; 8] = b"MESHMOM1";
const FILE_HEADER: u64 = 16;
const ENTRY_HEADER: u64 = 14;

fn io_error(_: std::io::Error) -> EngineError {
    EngineError::InvalidConfig("second moment file i/o")
}

/// Writes the second moments of `dim`-dimensional inputs as one file (little endian: the magic, `dim`, the number of entries, then for
/// each entry its layer, site, half and count and the `dim x dim` row-major f64 sum). It never overwrites a file.
pub fn write_moments(path: &std::path::Path, dim: usize, moments: &[Moment]) -> Result<()> {
    use std::io::Write;
    let square = mul(dim, dim)?;
    if dim == 0 || dim > u32::MAX as usize || moments.iter().any(|m| m.sum.len() != square) {
        return Err(EngineError::InvalidConfig("second moment file shape"));
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path).map_err(io_error)?);
    out.write_all(MAGIC).map_err(io_error)?;
    out.write_all(&(dim as u32).to_le_bytes())
        .map_err(io_error)?;
    out.write_all(&(moments.len() as u32).to_le_bytes())
        .map_err(io_error)?;
    for m in moments {
        out.write_all(&m.layer.to_le_bytes()).map_err(io_error)?;
        out.write_all(&[m.site, m.split]).map_err(io_error)?;
        out.write_all(&m.count.to_le_bytes()).map_err(io_error)?;
        for v in &m.sum {
            out.write_all(&v.to_le_bytes()).map_err(io_error)?;
        }
    }
    out.flush().map_err(io_error)
}

/// What a second moment file holds, without reading the sums: the dimension and each entry's layer, site, half and count.
pub fn moment_index(path: &std::path::Path) -> Result<(usize, Vec<MomentEntry>)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let mut head = [0_u8; FILE_HEADER as usize];
    file.read_exact(&mut head).map_err(io_error)?;
    if &head[..8] != MAGIC {
        return Err(EngineError::InvalidConfig("second moment file magic"));
    }
    let dim = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
    let entries = u64::from(u32::from_le_bytes([head[12], head[13], head[14], head[15]]));
    let size = ENTRY_HEADER + 8 * mul(dim, dim)? as u64;
    let total = file.metadata().map_err(io_error)?.len();
    if dim == 0 || FILE_HEADER + entries * size != total {
        return Err(EngineError::InvalidConfig("second moment file length"));
    }
    let mut index = Vec::new();
    for i in 0..entries {
        file.seek(SeekFrom::Start(FILE_HEADER + i * size))
            .map_err(io_error)?;
        let mut entry = [0_u8; ENTRY_HEADER as usize];
        file.read_exact(&mut entry).map_err(io_error)?;
        let layer = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let count = u64::from_le_bytes([
            entry[6], entry[7], entry[8], entry[9], entry[10], entry[11], entry[12], entry[13],
        ]);
        index.push((layer, entry[4], entry[5], count));
    }
    Ok((dim, index))
}

/// One entry of a second moment file by its place, or `None` if the file has none there.
pub fn read_moment(
    path: &std::path::Path,
    layer: u32,
    site: u8,
    split: u8,
) -> Result<Option<Moment>> {
    use std::io::{Read, Seek, SeekFrom};
    let (dim, index) = moment_index(path)?;
    let Some(at) = index
        .iter()
        .position(|e| (e.0, e.1, e.2) == (layer, site, split))
    else {
        return Ok(None);
    };
    let size = ENTRY_HEADER + 8 * mul(dim, dim)? as u64;
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    file.seek(SeekFrom::Start(
        FILE_HEADER + at as u64 * size + ENTRY_HEADER,
    ))
    .map_err(io_error)?;
    let mut bytes = vec![0_u8; 8 * mul(dim, dim)?];
    file.read_exact(&mut bytes).map_err(io_error)?;
    let sum: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    if sum.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidConfig("second moment file values"));
    }
    Ok(Some(Moment {
        layer,
        site,
        split,
        count: index[at].3,
        sum,
    }))
}

/// The factors `a` (`rows x rank`) and `b` (`rank x cols`), row-major f32, of the best rank-`rank` product of `weights` (`rows x cols`
/// row-major) for the inputs `fit` describes, or of its plain SVD when `fit` is `None`: `a (b x)` replaces `W x`. The factors of a lower
/// rank are the first columns of `a` and the first rows of `b`.
pub fn low_rank_factors(
    rows: usize,
    cols: usize,
    weights: &[f32],
    fit: Option<&InputBasis>,
    rank: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if rows == 0
        || weights.len() != mul(rows, cols)?
        || !(1..=rows.min(cols)).contains(&rank)
        || fit.is_some_and(|b| b.dim != cols)
    {
        return Err(EngineError::InvalidConfig(
            "low rank factors shape mismatch",
        ));
    }
    finite(weights, "low rank factors weights")?;
    let w = Mat::<f64>::from_fn(rows, cols, |i, j| f64::from(weights[i * cols + j]));
    let svd_error = |_| EngineError::InvalidConfig("faer svd did not converge");
    let source = match fit {
        Some(basis) => product(w.as_ref(), basis.scale.as_ref()),
        None => w,
    };
    let svd = source.thin_svd().map_err(svd_error)?;
    let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
    let a = Mat::<f64>::from_fn(rows, rank, |i, j| u[(i, j)] * s[j]);
    let vt = Mat::<f64>::from_fn(rank, cols, |j, i| v[(i, j)]);
    let b = match fit {
        Some(basis) => product(vt.as_ref(), basis.unscale.as_ref()),
        None => vt,
    };
    let a: Vec<f32> = (0..rows * rank)
        .map(|k| a[(k / rank, k % rank)] as f32)
        .collect();
    let b: Vec<f32> = (0..rank * cols)
        .map(|k| b[(k / cols, k % cols)] as f32)
        .collect();
    finite(&a, "low rank factors")?;
    finite(&b, "low rank factors")?;
    Ok((a, b))
}

/// One expert call as the session peer saw it: the layer, the half of the text it belongs to (`SPLIT_FIT` or `SPLIT_TEST`), the experts
/// the router chose for the token and the token's input.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub layer: u32,
    pub split: u8,
    pub experts: Vec<u8>,
    pub input: Vec<f32>,
}

const SAMPLE_MAGIC: &[u8; 8] = b"MESHSMP2";
/// The most experts a router chooses that a sample can hold.
const SAMPLE_EXPERTS: usize = 16;

/// Writes expert calls (little endian: the magic, the width of an input, the number of samples, then for each its layer, its half, how many
/// experts it chose, the ids padded to 16 and the input as f32). It never overwrites a file.
pub fn write_samples(path: &std::path::Path, dim: usize, samples: &[Sample]) -> Result<()> {
    use std::io::Write;
    if dim == 0
        || dim > u32::MAX as usize
        || samples.len() > u32::MAX as usize
        || samples.iter().any(|s| {
            s.input.len() != dim
                || s.experts.is_empty()
                || s.experts.len() > SAMPLE_EXPERTS
                || s.split > SPLIT_TEST
        })
    {
        return Err(EngineError::InvalidConfig("sample file shape"));
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path).map_err(io_error)?);
    out.write_all(SAMPLE_MAGIC).map_err(io_error)?;
    out.write_all(&(dim as u32).to_le_bytes())
        .map_err(io_error)?;
    out.write_all(&(samples.len() as u32).to_le_bytes())
        .map_err(io_error)?;
    for s in samples {
        out.write_all(&s.layer.to_le_bytes()).map_err(io_error)?;
        out.write_all(&[s.split]).map_err(io_error)?;
        let mut ids = [0_u8; SAMPLE_EXPERTS + 1];
        ids[0] = s.experts.len() as u8;
        ids[1..=s.experts.len()].copy_from_slice(&s.experts);
        out.write_all(&ids).map_err(io_error)?;
        for v in &s.input {
            out.write_all(&v.to_le_bytes()).map_err(io_error)?;
        }
    }
    out.flush().map_err(io_error)
}

/// The expert calls of a sample file and the width of their inputs.
pub fn read_samples(path: &std::path::Path) -> Result<(usize, Vec<Sample>)> {
    use std::io::Read;
    let bytes = std::fs::read(path).map_err(io_error)?;
    if bytes.len() < 16 || &bytes[..8] != SAMPLE_MAGIC {
        return Err(EngineError::InvalidConfig("sample file magic"));
    }
    let dim = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let record = 4 + 1 + SAMPLE_EXPERTS + 1 + 4 * dim;
    if dim == 0
        || bytes.len()
            != 16
                + count
                    .checked_mul(record)
                    .ok_or(EngineError::InvalidConfig("sample file size"))?
    {
        return Err(EngineError::InvalidConfig("sample file length"));
    }
    let mut samples = Vec::with_capacity(count);
    for chunk in bytes[16..].chunks_exact(record) {
        let mut cursor = chunk;
        let mut word = [0_u8; 4];
        cursor.read_exact(&mut word).map_err(io_error)?;
        let layer = u32::from_le_bytes(word);
        let split = cursor[0];
        let n = usize::from(cursor[1]);
        if n == 0 || n > SAMPLE_EXPERTS || split > SPLIT_TEST {
            return Err(EngineError::InvalidConfig("sample file experts"));
        }
        let experts = cursor[2..2 + n].to_vec();
        let input: Vec<f32> = cursor[2 + SAMPLE_EXPERTS..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if input.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidConfig("sample file values"));
        }
        samples.push(Sample {
            layer,
            split,
            experts,
            input,
        });
    }
    Ok((dim, samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
    }

    /// `n` inputs of dimension `dim` that live in the first `live` coordinates (the others are zero), row-major f32.
    fn inputs(n: usize, dim: usize, live: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n * dim)
            .map(|i| {
                if i % dim < live {
                    lcg(&mut state) as f32 * 2.
                } else {
                    0.
                }
            })
            .collect()
    }

    fn moment(dim: usize, rows: &[f32]) -> Vec<f64> {
        let mut m = vec![0.; dim * dim];
        gram_accumulate(dim, rows, &mut m).unwrap();
        m
    }

    #[test]
    fn the_gram_accumulation_is_the_sum_of_outer_products_in_any_batching() {
        let dim = 5;
        let rows = inputs(7, dim, dim, 3);
        let mut naive = vec![0.; dim * dim];
        for r in rows.chunks(dim) {
            for i in 0..dim {
                for j in 0..dim {
                    naive[i * dim + j] += f64::from(r[i]) * f64::from(r[j]);
                }
            }
        }
        let whole = moment(dim, &rows);
        let mut parts = vec![0.; dim * dim];
        for batch in rows.chunks(3 * dim) {
            gram_accumulate(dim, batch, &mut parts).unwrap();
        }
        for k in 0..dim * dim {
            assert!((whole[k] - naive[k]).abs() < 1e-9 && (parts[k] - naive[k]).abs() < 1e-9);
        }
        for bad in [
            gram_accumulate(0, &rows, &mut parts),
            gram_accumulate(dim, &rows[..dim - 1], &mut parts),
            gram_accumulate(dim, &[], &mut parts),
            gram_accumulate(dim, &rows, &mut parts[1..]),
            gram_accumulate(dim, &[f32::NAN; 5], &mut parts),
        ] {
            assert!(bad.is_err());
        }
    }

    #[test]
    fn inputs_in_a_small_subspace_make_a_matrix_of_full_rank_exactly_reproducible_at_that_rank() {
        let (rows, cols, live) = (24, 32, 6);
        let mut state = 11;
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) as f32).collect();
        let fit = inputs(200, cols, live, 5);
        let held_out = inputs(200, cols, live, 9);
        let basis = InputBasis::new(&moment(cols, &fit), cols, 200, 1e-9).unwrap();
        let reports = weighted_ranks(
            rows,
            cols,
            &w,
            &basis,
            &moment(cols, &held_out),
            200,
            &[2, live, 12, rows],
        )
        .unwrap();
        // The inputs span `live` directions: from that rank on the weighted product is exact on new inputs, the plain one is not
        // (a random matrix has a flat spectrum, so it keeps nothing of the right directions at low rank).
        assert!(reports[0].test_error > 1e-3 && reports[0].weighted_energy < 0.99);
        assert!(reports[1].test_error < 1e-9, "{reports:?}");
        assert!((reports[1].weighted_energy - 1.).abs() < 1e-9);
        assert!(reports[1].test_error_plain > 0.2, "{reports:?}");
        assert!(reports[3].test_error_plain < 1e-9);
        // Dimensions the inputs never use cost the weighted product nothing and the eigenvalues say how many there are.
        let live_values = basis.eigenvalues().iter().filter(|v| **v > 1e-6).count();
        assert_eq!(live_values, live);
    }

    #[test]
    fn with_inputs_of_equal_spread_in_every_direction_the_weighted_and_the_plain_products_agree() {
        let (rows, cols) = (10, 12);
        let mut state = 21;
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) as f32).collect();
        // The identity as the second moment of the inputs.
        let mut identity = vec![0.; cols * cols];
        for i in 0..cols {
            identity[i * cols + i] = 1.;
        }
        let basis = InputBasis::new(&identity, cols, 1, 1e-12).unwrap();
        let reports = weighted_ranks(rows, cols, &w, &basis, &identity, 1, &[1, 4, 7, 10]).unwrap();
        for r in &reports {
            assert!((r.test_error - r.test_error_plain).abs() < 1e-9, "{r:?}");
        }
        // More rank, less error and more energy; the full rank is exact.
        for pair in reports.windows(2) {
            assert!(pair[1].test_error <= pair[0].test_error + 1e-12);
            assert!(pair[1].weighted_energy >= pair[0].weighted_energy);
        }
        assert!(reports[3].test_error < 1e-9 && (reports[3].weighted_energy - 1.).abs() < 1e-9);
    }

    #[test]
    fn a_second_moment_file_gives_back_what_was_written_and_refuses_anything_else() {
        let dim = 3;
        let places = [
            (0_u32, SITE_ATTENTION, SPLIT_FIT),
            (0, SITE_EXPERT_INPUT, SPLIT_TEST),
            (9, SITE_ATTENTION, SPLIT_TEST),
        ];
        let moments: Vec<Moment> = places
            .iter()
            .enumerate()
            .map(|(i, (layer, site, split))| Moment {
                layer: *layer,
                site: *site,
                split: *split,
                count: 100 + i as u64,
                sum: (0..9).map(|k| (i * 10 + k) as f64 / 7.).collect(),
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("mesh-moments-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");
        let _ = std::fs::remove_file(&path);
        write_moments(&path, dim, &moments).unwrap();
        assert!(
            write_moments(&path, dim, &moments).is_err(),
            "never overwrites"
        );
        let (read_dim, index) = moment_index(&path).unwrap();
        assert_eq!(read_dim, dim);
        assert_eq!(index, vec![(0, 0, 0, 100), (0, 1, 1, 101), (9, 0, 1, 102)]);
        for m in &moments {
            assert_eq!(
                read_moment(&path, m.layer, m.site, m.split)
                    .unwrap()
                    .as_ref(),
                Some(m)
            );
        }
        assert_eq!(read_moment(&path, 1, 0, 0).unwrap(), None);
        // A file of another length, another magic or with a value that is not a number is refused.
        let bytes = std::fs::read(&path).unwrap();
        for (name, data) in [
            ("short.bin", bytes[..bytes.len() - 1].to_vec()),
            ("magic.bin", [b"NOTMOMNT".as_slice(), &bytes[8..]].concat()),
            ("empty.bin", Vec::new()),
        ] {
            let bad = dir.join(name);
            let _ = std::fs::remove_file(&bad);
            std::fs::write(&bad, data).unwrap();
            assert!(moment_index(&bad).is_err(), "{name}");
        }
        let mut nan = bytes.clone();
        let at = 16 + 14;
        nan[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        let bad = dir.join("nan.bin");
        let _ = std::fs::remove_file(&bad);
        std::fs::write(&bad, nan).unwrap();
        assert!(read_moment(&bad, 0, SITE_ATTENTION, SPLIT_FIT).is_err());
        let shape = Moment {
            sum: vec![0.; 4],
            ..moments[0].clone()
        };
        let other = dir.join("shape.bin");
        let _ = std::fs::remove_file(&other);
        assert!(write_moments(&other, dim, &[shape]).is_err());
        assert!(write_moments(&other, 0, &[]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_factors_reproduce_the_weighted_and_the_plain_products_and_a_lower_rank_is_their_first_part()
     {
        let (rows, cols, live) = (14, 20, 4);
        let mut state = 31;
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) as f32).collect();
        let fit = inputs(300, cols, live, 2);
        let basis = InputBasis::new(&moment(cols, &fit), cols, 300, 1e-9).unwrap();
        let apply = |a: &[f32], b: &[f32], rank: usize, x: &[f32]| -> Vec<f64> {
            let inner: Vec<f64> = (0..rank)
                .map(|r| {
                    (0..cols)
                        .map(|j| f64::from(b[r * cols + j]) * f64::from(x[j]))
                        .sum()
                })
                .collect();
            (0..rows)
                .map(|i| {
                    (0..rank)
                        .map(|r| f64::from(a[i * rank + r]) * inner[r])
                        .sum()
                })
                .collect()
        };
        let exact = |x: &[f32]| -> Vec<f64> {
            (0..rows)
                .map(|i| {
                    (0..cols)
                        .map(|j| f64::from(w[i * cols + j]) * f64::from(x[j]))
                        .sum()
                })
                .collect()
        };
        let x = &inputs(1, cols, live, 77)[..cols];
        // For inputs in the live subspace the weighted product of rank `live` is exact, the plain one of that rank is not.
        let (a, b) = low_rank_factors(rows, cols, &w, Some(&basis), live).unwrap();
        let (want, got) = (exact(x), apply(&a, &b, live, x));
        for (p, q) in want.iter().zip(&got) {
            assert!((p - q).abs() < 1e-3, "{p} {q}");
        }
        let (pa, pb) = low_rank_factors(rows, cols, &w, None, live).unwrap();
        let plain = apply(&pa, &pb, live, x);
        let gap: f64 = want.iter().zip(&plain).map(|(p, q)| (p - q).powi(2)).sum();
        assert!(gap > 1e-2, "{gap}");
        // The full rank reproduces the matrix for any input; a lower rank is the first columns and rows of a higher one.
        let (fa, fb) = low_rank_factors(rows, cols, &w, Some(&basis), rows).unwrap();
        let any = vec![0.7_f32; cols];
        for (p, q) in exact(&any).iter().zip(apply(&fa, &fb, rows, &any)) {
            assert!((p - q).abs() < 1e-2 * p.abs().max(1.), "{p} {q}");
        }
        let (a2, b2) = low_rank_factors(rows, cols, &w, Some(&basis), 2).unwrap();
        for i in 0..rows {
            for r in 0..2 {
                assert!((fa[i * rows + r] - a2[i * 2 + r]).abs() < 1e-4);
            }
        }
        for r in 0..2 {
            for j in 0..cols {
                assert!(
                    (fb[r * cols + j] - b2[r * cols + j]).abs()
                        < 1e-4 * fb[r * cols + j].abs().max(1.)
                );
            }
        }
        assert!(low_rank_factors(rows, cols, &w, Some(&basis), 0).is_err());
        assert!(low_rank_factors(rows, cols, &w, Some(&basis), rows + 1).is_err());
        assert!(low_rank_factors(rows, cols + 1, &w, Some(&basis), 2).is_err());
        assert!(low_rank_factors(rows, cols, &w[1..], None, 2).is_err());
    }

    #[test]
    fn a_sample_file_gives_back_what_was_written_and_refuses_anything_else() {
        let dim = 5;
        let samples: Vec<Sample> = (0..3)
            .map(|i| Sample {
                layer: 3 * i as u32,
                split: (i % 2) as u8,
                experts: (0..8).map(|k| (k * 7 + i) as u8).collect(),
                input: (0..dim).map(|k| (i * 10 + k) as f32 / 3.).collect(),
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("mesh-samples-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");
        let _ = std::fs::remove_file(&path);
        write_samples(&path, dim, &samples).unwrap();
        assert!(
            write_samples(&path, dim, &samples).is_err(),
            "never overwrites"
        );
        assert_eq!(read_samples(&path).unwrap(), (dim, samples.clone()));
        let bytes = std::fs::read(&path).unwrap();
        for (name, data) in [
            ("short.bin", bytes[..bytes.len() - 1].to_vec()),
            ("magic.bin", [b"NOTSAMPL".as_slice(), &bytes[8..]].concat()),
            ("empty.bin", Vec::new()),
        ] {
            let bad = dir.join(name);
            let _ = std::fs::remove_file(&bad);
            std::fs::write(&bad, data).unwrap();
            assert!(read_samples(&bad).is_err(), "{name}");
        }
        let other = dir.join("shape.bin");
        let _ = std::fs::remove_file(&other);
        let wrong = Sample {
            input: vec![0.; dim + 1],
            ..samples[0].clone()
        };
        let none = Sample {
            experts: Vec::new(),
            ..samples[0].clone()
        };
        let many = Sample {
            experts: vec![1; 17],
            ..samples[0].clone()
        };
        let third_half = Sample {
            split: 2,
            ..samples[0].clone()
        };
        for bad in [wrong, none, many, third_half] {
            assert!(write_samples(&other, dim, &[bad]).is_err());
        }
        assert!(write_samples(&other, 0, &[]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Timing of the operations at the sizes of OLMoE (synthetic numbers): `cargo test --release -p mesh-engine --features faer-cpu --lib -- --ignored --nocapture timing`.
    #[test]
    #[ignore]
    fn timing_at_the_sizes_of_olmoe() {
        let dim = 2048;
        let started = std::time::Instant::now();
        let mut state = 5;
        let rows_in: Vec<f32> = (0..300 * dim).map(|_| lcg(&mut state) as f32).collect();
        let m = moment(dim, &rows_in);
        println!("moment of 300 inputs {:?}", started.elapsed());
        let t = std::time::Instant::now();
        let basis = InputBasis::new(&m, dim, 300, 1e-3).unwrap();
        println!("input basis {:?}", t.elapsed());
        for (rows, cols) in [(1024, 2048), (2048, 2048)] {
            let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut state) as f32).collect();
            let t = std::time::Instant::now();
            weighted_ranks(rows, cols, &w, &basis, &m, 300, &[64, 128, 256, 512]).unwrap();
            println!("weighted ranks {rows}x{cols} {:?}", t.elapsed());
            let t = std::time::Instant::now();
            low_rank_factors(rows, cols, &w, Some(&basis), 128).unwrap();
            println!("factors {rows}x{cols} {:?}", t.elapsed());
        }
    }

    #[test]
    fn a_wrong_shape_or_a_degenerate_input_is_refused() {
        let dim = 4;
        let ok = moment(dim, &inputs(10, dim, dim, 1));
        assert!(InputBasis::new(&ok, dim, 0, 0.).is_err());
        assert!(InputBasis::new(&ok[1..], dim, 10, 0.).is_err());
        assert!(InputBasis::new(&ok, dim, 10, 1.).is_err());
        assert!(InputBasis::new(&vec![0.; dim * dim], dim, 10, 0.).is_err());
        let mut broken = ok.clone();
        broken[3] = f64::NAN;
        assert!(InputBasis::new(&broken, dim, 10, 0.).is_err());
        let basis = InputBasis::new(&ok, dim, 10, 1e-9).unwrap();
        assert_eq!(basis.dim(), dim);
        let w = vec![1.; 3 * dim];
        for bad in [
            weighted_ranks(3, dim, &w[1..], &basis, &ok, 10, &[1]),
            weighted_ranks(3, dim, &w, &basis, &ok[1..], 10, &[1]),
            weighted_ranks(3, dim, &w, &basis, &ok, 0, &[1]),
            weighted_ranks(3, dim, &w, &basis, &ok, 10, &[]),
            weighted_ranks(3, dim, &w, &basis, &ok, 10, &[4]),
            weighted_ranks(3, dim, &w, &basis, &ok, 10, &[0]),
            weighted_ranks(3, dim + 1, &w, &basis, &ok, 10, &[1]),
            weighted_ranks(3, dim, &[0.; 12], &basis, &ok, 10, &[1]),
            weighted_ranks(3, dim, &[f32::NAN; 12], &basis, &ok, 10, &[1]),
        ] {
            assert!(bad.is_err());
        }
    }
}
