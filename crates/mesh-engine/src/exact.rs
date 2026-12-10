//! Paths of the session peer that compute independent results side by side while each result keeps the order of its own operations
//! (ADR 0088). A dot product written as `s = s + a * b` over a row is a chain of dependent additions: the CPU waits for each one before it
//! starts the next (three to four cycles). Eight rows (or eight positions) computed together with eight accumulators keep the chain of every
//! one of them exactly as it was, a multiplication and then an addition of the same two numbers in the same sequence and nothing fused, so
//! every result is the same bit for bit, and the eight chains overlap. The reference arithmetic stays in the code as the oracle of the tests and
//! as a laboratory switch.
use crate::dot_reference;
use std::sync::atomic::{AtomicBool, Ordering};

static REFERENCE: AtomicBool = AtomicBool::new(false);

/// Puts the reference arithmetic back in the paths that have a side-by-side version (the laboratory switch of a campaign that compares both).
pub fn set_reference(on: bool) {
    REFERENCE.store(on, Ordering::Relaxed);
}
/// Whether the reference arithmetic is used instead of the side-by-side paths.
pub fn reference() -> bool {
    REFERENCE.load(Ordering::Relaxed)
}

/// `output[r] = dot_reference(row r, input)` for the `output.len()` rows of the row-major `data` (`input.len()` values each), eight rows at a time.
pub fn dot_rows(data: &[f32], input: &[f32], output: &mut [f32]) {
    let cols = input.len();
    assert_eq!(data.len(), output.len() * cols, "dot_rows shape");
    if cols == 0 {
        output.fill(0.);
        return;
    }
    let mut done = 0;
    for (block, out) in data
        .chunks_exact(8 * cols)
        .zip(output.as_chunks_mut::<8>().0.iter_mut())
    {
        let (r0, rest) = block.split_at(cols);
        let (r1, rest) = rest.split_at(cols);
        let (r2, rest) = rest.split_at(cols);
        let (r3, rest) = rest.split_at(cols);
        let (r4, rest) = rest.split_at(cols);
        let (r5, rest) = rest.split_at(cols);
        let (r6, r7) = rest.split_at(cols);
        let mut s = [0_f32; 8];
        for (k, &x) in input.iter().enumerate() {
            s[0] += r0[k] * x;
            s[1] += r1[k] * x;
            s[2] += r2[k] * x;
            s[3] += r3[k] * x;
            s[4] += r4[k] * x;
            s[5] += r5[k] * x;
            s[6] += r6[k] * x;
            s[7] += r7[k] * x;
        }
        *out = s;
        done += 8;
    }
    for r in done..output.len() {
        output[r] = dot_reference(&data[r * cols..(r + 1) * cols], input);
    }
}

/// The transpose of the row-major `rows x cols` matrix `data`: `cols` rows of `rows` values, in the form `project_transposed` takes.
pub fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(data.len(), rows * cols, "transpose shape");
    let mut transposed = vec![0_f32; data.len()];
    for r in 0..rows {
        for k in 0..cols {
            transposed[k * rows + r] = data[r * cols + k];
        }
    }
    transposed
}

/// `output[r] = dot_reference(row r, input)` for the `output.len()` rows of a matrix given by its transpose (`input.len()` rows of
/// `output.len()` values, see `transpose`). For each position of the input the weights of 32 rows (then 8, then one) are contiguous, so
/// the 32 results advance together; every one keeps `s = s + w * x` in the order of the input, a multiplication and then an addition,
/// nothing fused: the same bits as the dot product of its row.
pub fn project_transposed(transposed: &[f32], input: &[f32], output: &mut [f32]) {
    let rows = output.len();
    assert_eq!(
        transposed.len(),
        rows * input.len(),
        "project_transposed shape"
    );
    let mut done = 0;
    while rows - done >= 32 {
        done = transposed_block::<32>(transposed, rows, input, done, output);
    }
    while rows - done >= 8 {
        done = transposed_block::<8>(transposed, rows, input, done, output);
    }
    while done < rows {
        done = transposed_block::<1>(transposed, rows, input, done, output);
    }
}
/// The block of `N` rows; the body is compiled twice, for the baseline instruction set and for AVX2 (the same operations in the same order: `acc[j] += column[j] * x`, a multiplication and then an
/// addition, never fused, so the bits are those of the baseline body).
#[inline(always)]
fn transposed_block_body<const N: usize>(
    transposed: &[f32],
    rows: usize,
    input: &[f32],
    first: usize,
    output: &mut [f32],
) -> usize {
    let mut acc = [0_f32; N];
    for (k, &x) in input.iter().enumerate() {
        let column = &transposed[k * rows + first..k * rows + first + N];
        for j in 0..N {
            acc[j] += column[j] * x;
        }
    }
    output[first..first + N].copy_from_slice(&acc);
    first + N
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transposed_block_avx2<const N: usize>(
    transposed: &[f32],
    rows: usize,
    input: &[f32],
    first: usize,
    output: &mut [f32],
) -> usize {
    transposed_block_body::<N>(transposed, rows, input, first, output)
}
fn transposed_block<const N: usize>(
    transposed: &[f32],
    rows: usize,
    input: &[f32],
    first: usize,
    output: &mut [f32],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was just detected on this processor.
        return unsafe { transposed_block_avx2::<N>(transposed, rows, input, first, output) };
    }
    transposed_block_body::<N>(transposed, rows, input, first, output)
}

/// `dot_reference(query, key)` for eight keys at once, each key as long as the query.
pub fn dot_eight(query: &[f32], keys: [&[f32]; 8]) -> [f32; 8] {
    let n = query.len();
    let keys = keys.map(|key| &key[..n]);
    let mut s = [0_f32; 8];
    for (i, &q) in query.iter().enumerate() {
        for j in 0..8 {
            s[j] += q * keys[j][i];
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A reproducible mix of values: ordinary ones of both signs, tiny and huge exponents, subnormals, zeros of both signs.
    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let word = (state >> 33) as u32;
                match word % 29 {
                    0 => 0.,
                    1 => -0.,
                    2 => f32::MIN_POSITIVE / 3.,
                    3 => 1e30 * ((word >> 8) as f32 / 16777216. - 0.5),
                    4 => 1e-30 * ((word >> 8) as f32 / 16777216. - 0.5),
                    _ => (word >> 8) as f32 / 16777216. * 4. - 2.,
                }
            })
            .collect()
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }
    /// The AVX2 body of the router's block is bit for bit the baseline body (nothing fused), on values of every kind.
    #[test]
    fn the_router_block_gives_the_same_bits_on_every_instruction_set() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            for (rows, columns, seed) in [(128usize, 2048usize, 11u64), (128, 96, 12), (40, 64, 13)]
            {
                let transposed = values(rows * columns, seed);
                let input = values(columns, seed + 100);
                for first in [0usize, 32] {
                    if first + 32 > rows {
                        continue;
                    }
                    let mut plain = vec![0_f32; rows];
                    let mut wide = vec![0_f32; rows];
                    transposed_block_body::<32>(&transposed, rows, &input, first, &mut plain);
                    // SAFETY: AVX2 was detected above.
                    unsafe {
                        transposed_block_avx2::<32>(&transposed, rows, &input, first, &mut wide)
                    };
                    let a: Vec<u32> = plain.iter().map(|v| v.to_bits()).collect();
                    let b: Vec<u32> = wide.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(a, b, "{rows}x{columns} from {first}");
                }
                let mut plain = vec![0_f32; rows];
                let mut wide = vec![0_f32; rows];
                transposed_block_body::<1>(&transposed, rows, &input, 3, &mut plain);
                // SAFETY: AVX2 was detected above.
                unsafe { transposed_block_avx2::<1>(&transposed, rows, &input, 3, &mut wide) };
                assert_eq!(plain[3].to_bits(), wide[3].to_bits());
            }
        }
    }
    #[test]
    fn rows_side_by_side_equal_the_reference_dot_products_bit_for_bit() {
        for (rows, cols, seed) in [
            (64, 2048, 1),
            (64, 2047, 2),
            (13, 37, 3),
            (8, 1, 4),
            (7, 5, 5),
            (1, 3, 6),
            (9, 64, 7),
            (17, 129, 8),
            (16, 8, 9),
            (0, 4, 10),
            (3, 0, 11),
        ] {
            let data = values(rows * cols, seed);
            let input = values(cols, seed + 100);
            let mut got = vec![9_f32; rows];
            dot_rows(&data, &input, &mut got);
            let want: Vec<f32> = (0..rows)
                .map(|r| dot_reference(&data[r * cols..(r + 1) * cols], &input))
                .collect();
            assert_eq!(bits(&got), bits(&want), "{rows} x {cols}");
        }
    }
    #[test]
    fn a_transposed_matrix_gives_the_reference_dot_products_bit_for_bit() {
        for (rows, cols, seed) in [
            (64, 2048, 21),
            (64, 37, 22),
            (32, 5, 23),
            (100, 129, 24),
            (8, 3, 25),
            (5, 7, 26),
            (1, 1, 27),
            (33, 64, 28),
        ] {
            let data = values(rows * cols, seed);
            let input = values(cols, seed + 100);
            let transposed = transpose(&data, rows, cols);
            assert_eq!(
                transposed[(cols - 1) * rows + rows - 1],
                data[rows * cols - 1]
            );
            let mut got = vec![9_f32; rows];
            project_transposed(&transposed, &input, &mut got);
            let want: Vec<f32> = (0..rows)
                .map(|r| dot_reference(&data[r * cols..(r + 1) * cols], &input))
                .collect();
            assert_eq!(bits(&got), bits(&want), "{rows} x {cols}");
        }
    }
    #[test]
    fn eight_keys_side_by_side_equal_the_reference_dot_products_bit_for_bit() {
        for (n, seed) in [(1, 1), (3, 2), (8, 3), (128, 4), (129, 5)] {
            let query = values(n, seed);
            let keys: Vec<Vec<f32>> = (0..8).map(|j| values(n + 4, seed * 10 + j)).collect();
            let got = dot_eight(&query, std::array::from_fn(|j| &keys[j][..]));
            let want: Vec<f32> = keys
                .iter()
                .map(|key| dot_reference(&query, &key[..n]))
                .collect();
            assert_eq!(bits(&got), bits(&want), "n = {n}");
        }
    }
}
