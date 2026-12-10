//! A squared-ReLU expert, `y = W_down * relu(W_up * x)^2`, with the zero neurons skipped (ADR 0100, PERF-174).
//!
//! `relu(a)^2` is exactly zero for every neuron whose pre-activation is not positive, and the row of `W_down` of such a neuron adds `0 * w` to every output, which leaves it as it was:
//! skipping the row gives the same bits as the dense loop (the neurons are added in the order of their index either way). The up projection is read in full to know which neurons are zero;
//! the down matrix is held neuron-major (the `hidden` weights of a neuron one after the other) so that a skipped neuron is a skipped contiguous block; in the usual layout the same neurons are
//! scattered through every cache line and nothing is saved. A pass of several rows reads the rows of the union of the rows' active neurons once and adds each row's own activation only to
//! the rows where it is not zero.
// The loops index the arrays the way the kernels they stand for do (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]
use crate::rowkernels::{axpy_multi, has_avx2, project, project_pooled};
use crate::{EngineError, Result, finite};
use std::sync::Arc;

/// What one call read: the neurons of the expert and the neurons whose down row it read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertStats {
    pub neurons: usize,
    pub neurons_read: usize,
}

/// Cheap to clone: the matrices are shared handles.
#[derive(Clone)]
pub struct Relu2Expert {
    hidden: usize,
    width: usize,
    up: Arc<[u16]>,
    down: Arc<[u16]>,
    /// The up projection as a low-bit copy (PERF-204): the matrix whose every row is read for every call. The down matrix stays BF16 (the neuron-major rows of the active neurons only are read, and it is the matrix the low-bit tests found sensitive).
    #[cfg(feature = "bf16-cpu")]
    lowup: Option<Arc<crate::bf16::select::LowBitMatrix>>,
    /// The up projection as a 4-bit integer matrix against an 8-bit input (PERF-206, `intmat`): the kernel built for the small slices of a layer.
    intup: Option<Arc<crate::intmat::IntMatrix>>,
}

impl Relu2Expert {
    /// `up` holds `width` rows of `hidden` BF16 weights (the weights of a neuron against the input), `down` `width` rows of `hidden` BF16 weights (what a neuron adds to every output).
    /// `hidden` must be a multiple of 32.
    pub fn new(hidden: usize, width: usize, up: Vec<u16>, down: Vec<u16>) -> Result<Self> {
        if hidden == 0 || !hidden.is_multiple_of(32) || width == 0 {
            return Err(EngineError::InvalidConfig(
                "expert hidden size must be a multiple of 32",
            ));
        }
        let expected = crate::mul(hidden, width)?;
        if up.len() != expected || down.len() != expected {
            return Err(EngineError::DimensionMismatch {
                expected,
                actual: up.len().min(down.len()),
            });
        }
        Ok(Self {
            hidden,
            width,
            up: up.into(),
            down: down.into(),
            #[cfg(feature = "bf16-cpu")]
            lowup: None,
            intup: None,
        })
    }

    /// This expert with its up projection computed by the integer kernel of `intmat` (PERF-206): 4-bit codes of the plain low-bit fit against the input rounded to 8 bits a group of 32. The BF16 up matrix is not kept
    /// (the down matrix is shared). An approximation of the BF16 expert, the same bits on every CPU and for any number of threads.
    pub fn with_int_up(&self) -> Result<Self> {
        let matrix = crate::intmat::IntMatrix::from_words(self.width, self.hidden, &self.up)?;
        Ok(Self {
            hidden: self.hidden,
            width: self.width,
            up: Arc::from(Vec::<u16>::new()),
            down: self.down.clone(),
            #[cfg(feature = "bf16-cpu")]
            lowup: None,
            intup: Some(Arc::new(matrix)),
        })
    }
    /// Whether the up projection runs on the integer kernel.
    pub fn has_int_up(&self) -> bool {
        self.intup.is_some()
    }
    /// Bytes of the up matrix as the expert holds it (BF16, or the integer matrix with its scales).
    pub fn up_bytes(&self) -> usize {
        self.intup
            .as_ref()
            .map_or(self.up.len() * 2, |matrix| matrix.bytes())
    }
    /// The up projection alone, `rows * width` pre-activations (a development measurement of what the projection costs).
    #[doc(hidden)]
    pub fn up_projection(&self, x: &[f32], rows: usize, threads: usize) -> Result<Vec<f32>> {
        if rows == 0 || x.len() != rows * self.hidden {
            return Err(EngineError::InvalidConfig(
                "expert input has the wrong shape",
            ));
        }
        finite(x, "expert input")?;
        self.up_activations(
            x,
            rows,
            threads.clamp(1, (self.hidden / 32).min(crate::pool::max_parts())),
        )
    }
    fn up_activations(&self, x: &[f32], rows: usize, threads: usize) -> Result<Vec<f32>> {
        let (hidden, width) = (self.hidden, self.width);
        if let Some(matrix) = &self.intup {
            let inputs = x
                .chunks_exact(hidden)
                .map(crate::intmat::IntInput::of)
                .collect::<Result<Vec<_>>>()?;
            let refs: Vec<&crate::intmat::IntInput> = inputs.iter().collect();
            let mut act = vec![0_f32; rows * width];
            matrix.project(crate::intmat::IntKernel::best(), &refs, &mut act)?;
            return Ok(act);
        }
        #[cfg(feature = "bf16-cpu")]
        if let Some(low) = &self.lowup {
            return low.project_tokens(x, rows, threads);
        }
        Ok(if threads == 1 {
            project(&self.up, hidden, width, x, rows, 1)
        } else {
            project_pooled(&self.up, hidden, width, x, rows, threads)
        })
    }

    /// This expert with its up projection computed from a copy at `bits` (2 to 5, groups of 32 and the plain fit of the engine's low-bit experts, the input rounded to 16 bits as theirs is); the BF16 up matrix is dropped. The result is an
    /// approximation of the BF16 expert, the same bits for any number of threads. The down projection, the zero-neuron skipping and everything else are as before.
    #[cfg(feature = "bf16-cpu")]
    pub fn with_lowbit_up(mut self, bits: u8) -> Result<Self> {
        let copy = crate::bf16::select::LowBitMatrix::from_words(
            bits,
            crate::bf16::select::LowBitFit::Largest,
            self.width,
            self.hidden,
            &self.up,
        )?;
        self.lowup = Some(Arc::new(copy));
        self.up = Arc::from(Vec::<u16>::new());
        Ok(self)
    }
    pub fn hidden(&self) -> usize {
        self.hidden
    }
    pub fn width(&self) -> usize {
        self.width
    }
    /// The two weight matrices (up and down) as 16-bit words, for a prefetch: the up one as BF16 values, or as the bytes of the integer matrix (blocks of 8 rows) when it is the integer one.
    #[doc(hidden)]
    pub fn weight_slices(&self) -> [&[u16]; 2] {
        match &self.intup {
            Some(matrix) => [matrix.as_words(), &self.down[..]],
            None => [&self.up[..], &self.down[..]],
        }
    }
    /// The two matrices as shared handles, for a thread that reads them into the cache ahead of the node's compute (`HybridNode::prefetch_plan`).
    pub fn weight_arcs(&self) -> [Arc<[u16]>; 2] {
        match &self.intup {
            Some(matrix) => [matrix.words(), self.down.clone()],
            None => [self.up.clone(), self.down.clone()],
        }
    }
    /// What the read-ahead needs of the up matrix: the shared words, the words of one row (of one block of 8 rows when the matrix is the integer one) and the number of rows (blocks), which is how the projection splits its
    /// work among threads.
    pub fn up_read_geometry(&self) -> (Arc<[u16]>, usize, usize) {
        match &self.intup {
            Some(matrix) => (matrix.words(), matrix.block_words(), matrix.blocks()),
            None => (self.up.clone(), self.hidden, self.width),
        }
    }
    /// Bytes of the two matrices (the up one BF16 or integer, the down one BF16).
    pub fn weight_bytes(&self) -> usize {
        self.up_bytes() + self.down.len() * 2
    }

    /// The outputs of `rows` input rows (`x`, `hidden` values each) into `out` (the same layout). With `skip_zero` the down rows of the neurons that are zero in every row are not read and a
    /// row's zero activation is not added; the result is the same bits as with it off. The down projection's columns are split among `threads`.
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        skip_zero: bool,
        threads: usize,
        out: &mut [f32],
    ) -> Result<ExpertStats> {
        let hidden = self.hidden;
        if rows == 0 || x.len() != rows * hidden || out.len() != rows * hidden {
            return Err(EngineError::InvalidConfig(
                "expert input or output has the wrong shape",
            ));
        }
        finite(x, "expert input")?;
        // More than one thread: the caller and parked workers (`threads::run_parts`), not threads started for the call: starting one costs a tenth of an expert.
        let threads = threads.clamp(1, (hidden / 32).min(crate::pool::max_parts()));
        let act = self.up_activations(x, rows, threads)?;
        self.activate_and_down(act, rows, skip_zero, threads, out)
    }

    /// The same for an expert whose up projection is the integer kernel (`with_int_up`), from inputs already rounded to 8 bits (`intmat::IntInput`): a node rounds a layer's input rows once for all the experts it runs,
    /// instead of every expert rounding them again. `out` is `xq.len()` rows of `hidden` values.
    pub fn forward_int(
        &self,
        xq: &[&crate::intmat::IntInput],
        skip_zero: bool,
        threads: usize,
        out: &mut [f32],
    ) -> Result<ExpertStats> {
        let (hidden, width, rows) = (self.hidden, self.width, xq.len());
        let Some(matrix) = &self.intup else {
            return Err(EngineError::InvalidConfig(
                "forward_int needs an expert built with with_int_up",
            ));
        };
        if rows == 0 || out.len() != rows * hidden {
            return Err(EngineError::InvalidConfig(
                "expert input or output has the wrong shape",
            ));
        }
        let threads = threads.clamp(1, (hidden / 32).min(crate::pool::max_parts()));
        let mut act = vec![0_f32; rows * width];
        matrix.project(crate::intmat::IntKernel::best(), xq, &mut act)?;
        self.activate_and_down(act, rows, skip_zero, threads, out)
    }

    /// The squared ReLU of the up projection's `rows * width` pre-activations and the down projection of the neurons that are not zero.
    fn activate_and_down(
        &self,
        mut act: Vec<f32>,
        rows: usize,
        skip_zero: bool,
        threads: usize,
        out: &mut [f32],
    ) -> Result<ExpertStats> {
        let (hidden, width) = (self.hidden, self.width);
        for a in act.iter_mut() {
            let r = a.max(0.);
            *a = r * r;
        }
        finite(&act, "expert activations")?;
        let all: Vec<usize>;
        let neurons: &[usize] = if skip_zero {
            all = (0..width)
                .filter(|&j| (0..rows).any(|r| act[r * width + j] != 0.))
                .collect();
            &all
        } else {
            all = (0..width).collect();
            &all
        };
        let avx2 = has_avx2();
        if threads == 1 {
            // No thread, no copy: the output is accumulated in place.
            out.fill(0.);
            accumulate(
                &self.down,
                &act,
                neurons,
                (hidden, width, rows),
                skip_zero,
                avx2,
                (0, hidden),
                out,
            );
        } else {
            // each thread's own part of the output columns, cut into chunks that a faster thread may take over (`pool::run_stealing`); every column is summed in the order of the neurons whoever sums it
            let per = hidden.div_ceil(threads).next_multiple_of(8);
            let chunks = crate::rowkernels::STEAL_CHUNKS;
            let size = per.div_ceil(chunks).next_multiple_of(8);
            let (down, act): (Arc<[u16]>, Arc<[f32]>) = (self.down.clone(), Arc::from(act));
            let neurons_owned: Arc<[usize]> = Arc::from(neurons);
            let parts = crate::pool::run_stealing(
                threads,
                chunks,
                Arc::new(move |c: usize| {
                    let (t, k) = (c / chunks, c % chunks);
                    let h0 = (t * per + k * size).min(hidden);
                    let h1 = (t * per + (k + 1) * size)
                        .min((t + 1) * per)
                        .min(hidden)
                        .max(h0);
                    let mut local = vec![0_f32; rows * (h1 - h0)];
                    if h1 > h0 {
                        accumulate(
                            &down,
                            &act,
                            &neurons_owned,
                            (hidden, width, rows),
                            skip_zero,
                            avx2,
                            (h0, h1),
                            &mut local,
                        );
                    }
                    (h0, h1, local)
                }),
            );
            for (h0, h1, local) in parts {
                for r in 0..rows {
                    out[r * hidden + h0..r * hidden + h1]
                        .copy_from_slice(&local[r * (h1 - h0)..(r + 1) * (h1 - h0)]);
                }
            }
        }
        finite(out, "expert output")?;
        Ok(ExpertStats {
            neurons: width,
            neurons_read: neurons.len(),
        })
    }
}

/// Adds the contributions of `neurons` to `local` (the output columns `h0..h1` of every row, row after row): for every output value in the order of the neurons' index, four down rows at a time (`axpy_multi`:
/// the bits of one `axpy` after the other, one pass over the output instead of four).
#[allow(clippy::too_many_arguments)]
fn accumulate(
    down: &[u16],
    act: &[f32],
    neurons: &[usize],
    (hidden, width, rows): (usize, usize, usize),
    skip_zero: bool,
    avx2: bool,
    (h0, h1): (usize, usize),
    local: &mut [f32],
) {
    let cols = h1 - h0;
    for block in neurons.chunks(4) {
        for r in 0..rows {
            let mut used: [&[u16]; 4] = [&[]; 4];
            let mut weights = [0_f32; 4];
            let mut m = 0;
            for &j in block {
                let a = act[r * width + j];
                if skip_zero && a == 0. {
                    continue;
                }
                used[m] = &down[j * hidden + h0..j * hidden + h1];
                weights[m] = a;
                m += 1;
            }
            axpy_multi(
                &mut local[r * cols..(r + 1) * cols],
                &used[..m],
                &weights[..m],
                avx2,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }
    fn bf16s(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    }
    fn f32_of(w: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(w) << 16))
    }
    /// An expert whose pre-activations have a mean `z` standard deviations below zero (z = 1 leaves about 84 percent of the neurons at zero): the up weights carry a negative mean against an
    /// input with a positive one.
    fn expert(hidden: usize, width: usize, seed: u64, z: f32) -> Relu2Expert {
        let bias = -z * 0.0667 / (hidden as f32).sqrt();
        let up: Vec<f32> = noise(hidden * width, seed)
            .iter()
            .map(|v| v * 0.2 + bias)
            .collect();
        let down = noise(hidden * width, seed + 1);
        Relu2Expert::new(hidden, width, bf16s(&up), bf16s(&down)).unwrap()
    }
    fn input(rows: usize, hidden: usize, seed: u64) -> Vec<f32> {
        noise(rows * hidden, seed).iter().map(|v| v + 0.5).collect()
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn skipping_the_zero_neurons_gives_the_same_bits() {
        for (hidden, width, rows, z) in [
            (64, 40, 1, 1.0),
            (96, 77, 4, 1.0),
            (2688, 256, 1, 1.0),
            (2688, 256, 6, 1.0),
            (64, 40, 3, -1.0),
        ] {
            let e = expert(hidden, width, (hidden + width + rows) as u64, z);
            let x = input(rows, hidden, 9);
            let mut dense = vec![0_f32; rows * hidden];
            let mut skip = vec![0_f32; rows * hidden];
            let a = e.forward(&x, rows, false, 1, &mut dense).unwrap();
            let b = e.forward(&x, rows, true, 1, &mut skip).unwrap();
            assert_eq!(bits(&dense), bits(&skip), "{hidden} x {width}, {rows} rows");
            assert_eq!(a.neurons_read, width);
            assert!(b.neurons_read <= width);
            if z > 0. && rows == 1 {
                assert!(
                    b.neurons_read < width / 2,
                    "a mostly negative expert leaves few neurons: read {} of {}",
                    b.neurons_read,
                    width
                );
            }
        }
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads_or_the_instruction_set() {
        let (hidden, width, rows) = (2688, 256, 3);
        let e = expert(hidden, width, 11, 1.0);
        let x = input(rows, hidden, 12);
        let mut one = vec![0_f32; rows * hidden];
        e.forward(&x, rows, true, 1, &mut one).unwrap();
        for threads in [2, 4, 7] {
            let mut many = vec![0_f32; rows * hidden];
            e.forward(&x, rows, true, threads, &mut many).unwrap();
            assert_eq!(bits(&one), bits(&many), "{threads} threads");
        }
        crate::rowkernels::FORCE_PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut plain = vec![0_f32; rows * hidden];
        let r = e.forward(&x, rows, true, 1, &mut plain);
        crate::rowkernels::FORCE_PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        r.unwrap();
        assert_eq!(bits(&one), bits(&plain), "plain bodies");
    }

    /// The loop of before PERF-187, kept as the reference: every neuron in the order of its index, one `axpy` of its down row for every row of the pass.
    fn reference(e: &Relu2Expert, x: &[f32], rows: usize, skip_zero: bool) -> Vec<f32> {
        let (hidden, width) = (e.hidden, e.width);
        let mut act = crate::rowkernels::project(&e.up, hidden, width, x, rows, 1);
        for a in act.iter_mut() {
            let r = a.max(0.);
            *a = r * r;
        }
        let avx2 = crate::rowkernels::has_avx2();
        let mut out = vec![0_f32; rows * hidden];
        for j in (0..width).filter(|&j| !skip_zero || (0..rows).any(|r| act[r * width + j] != 0.)) {
            let row = &e.down[j * hidden..(j + 1) * hidden];
            for r in 0..rows {
                let a = act[r * width + j];
                if skip_zero && a == 0. {
                    continue;
                }
                crate::rowkernels::axpy(&mut out[r * hidden..(r + 1) * hidden], row, a, avx2);
            }
        }
        out
    }

    #[test]
    fn the_four_rows_at_a_time_loop_gives_the_bits_of_the_loop_it_replaced() {
        // Neuron counts that are and are not multiples of four, one to six rows, zeros skipped or not, few and many zero neurons, one thread and several, the plain bodies and AVX2.
        for (hidden, width, rows, z) in [
            (64, 40, 1, 1.0),
            (96, 77, 4, 1.0),
            (128, 5, 2, 0.0),
            (160, 33, 6, -1.0),
            (2688, 130, 1, 1.0),
            (2688, 130, 5, 0.5),
        ] {
            let e = expert(hidden, width, (hidden * 3 + width + rows) as u64, z);
            let x = input(rows, hidden, 77);
            for skip in [false, true] {
                let want = bits(&reference(&e, &x, rows, skip));
                for threads in [1, 3] {
                    let mut got = vec![f32::NAN; rows * hidden];
                    e.forward(&x, rows, skip, threads, &mut got).unwrap();
                    assert_eq!(
                        bits(&got),
                        want,
                        "{hidden} x {width}, {rows} rows, skip {skip}, {threads} threads"
                    );
                }
            }
        }
        crate::rowkernels::FORCE_PLAIN.store(true, std::sync::atomic::Ordering::Relaxed);
        let e = expert(96, 77, 5, 1.0);
        let x = input(4, 96, 6);
        let want = bits(&reference(&e, &x, 4, true));
        let mut got = vec![0_f32; 4 * 96];
        let r = e.forward(&x, 4, true, 1, &mut got);
        crate::rowkernels::FORCE_PLAIN.store(false, std::sync::atomic::Ordering::Relaxed);
        r.unwrap();
        assert_eq!(bits(&got), want, "plain bodies");
    }

    #[test]
    fn the_expert_computes_the_squared_relu_product() {
        let (hidden, width, rows) = (64, 40, 2);
        let e = expert(hidden, width, 21, 0.5);
        let x = input(rows, hidden, 22);
        let mut got = vec![0_f32; rows * hidden];
        e.forward(&x, rows, true, 1, &mut got).unwrap();
        for r in 0..rows {
            let mut want = vec![0_f64; hidden];
            for j in 0..width {
                let u: f64 = (0..hidden)
                    .map(|h| f32_of(e.up[j * hidden + h]) * f64::from(x[r * hidden + h]))
                    .sum();
                let a = u.max(0.) * u.max(0.);
                for h in 0..hidden {
                    want[h] += a * f32_of(e.down[j * hidden + h]);
                }
            }
            for h in 0..hidden {
                let (g, w) = (f64::from(got[r * hidden + h]), want[h]);
                assert!(
                    (g - w).abs() <= 1e-4 * (1. + w.abs()),
                    "row {r} output {h}: {g} against {w}"
                );
            }
        }
    }

    #[test]
    fn a_bad_shape_or_a_non_finite_input_is_refused() {
        let e = expert(64, 16, 31, 0.0);
        let mut out = vec![0_f32; 64];
        assert!(e.forward(&[0.; 63], 1, true, 1, &mut out).is_err());
        let mut x = vec![0.5_f32; 64];
        x[3] = f32::NAN;
        assert!(e.forward(&x, 1, true, 1, &mut out).is_err());
        assert!(Relu2Expert::new(60, 4, vec![0; 240], vec![0; 240]).is_err());
        assert!(Relu2Expert::new(64, 4, vec![0; 255], vec![0; 256]).is_err());
    }
    /// An expert whose up projection is computed from a 4-bit copy approximates the BF16 expert (the neurons near zero may flip, the output moves by a few percent), gives the same bits at any number of threads, and several rows
    /// give the bits of each row alone.
    #[cfg(feature = "bf16-cpu")]
    #[test]
    fn the_low_bit_up_projection_approximates_the_expert_and_is_the_same_for_any_threads() {
        let (hidden, width) = (256, 96);
        let up = bf16s(
            &noise(hidden * width, 21)
                .iter()
                .map(|v| v * 0.2 - 0.004)
                .collect::<Vec<_>>(),
        );
        let down = bf16s(&noise(hidden * width, 22));
        let whole = Relu2Expert::new(hidden, width, up.clone(), down.clone()).unwrap();
        let low = Relu2Expert::new(hidden, width, up, down)
            .unwrap()
            .with_lowbit_up(4)
            .unwrap();
        let x: Vec<f32> = noise(hidden * 3, 23).iter().map(|v| v + 0.1).collect();
        let (mut want, mut got) = (vec![0_f32; 3 * hidden], vec![0_f32; 3 * hidden]);
        whole.forward(&x, 3, true, 1, &mut want).unwrap();
        low.forward(&x, 3, true, 1, &mut got).unwrap();
        let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let worst = want
            .iter()
            .zip(&got)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            scale > 0. && worst < 0.5 * scale,
            "4-bit up projection moved the output by {worst} of {scale}"
        );
        for threads in [2, 3, 4] {
            let mut again = vec![0_f32; 3 * hidden];
            low.forward(&x, 3, true, threads, &mut again).unwrap();
            assert!(
                got.iter()
                    .zip(&again)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads"
            );
        }
        for r in 0..3 {
            let mut one = vec![0_f32; hidden];
            low.forward(&x[r * hidden..(r + 1) * hidden], 1, true, 2, &mut one)
                .unwrap();
            assert!(
                one.iter()
                    .zip(&got[r * hidden..(r + 1) * hidden])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {r} alone"
            );
        }
    }

    /// The integer up projection (PERF-206): the output approximates the BF16 expert, is the same bits for any number of threads, for each row alone and through `forward_int` with the inputs rounded beforehand, and
    /// the matrix holds under a third of the BF16 up bytes.
    #[test]
    fn the_integer_up_projection_approximates_the_expert_and_is_the_same_for_any_threads() {
        let (hidden, width) = (256, 96);
        let up = bf16s(
            &noise(hidden * width, 21)
                .iter()
                .map(|v| v * 0.2 - 0.004)
                .collect::<Vec<_>>(),
        );
        let down = bf16s(&noise(hidden * width, 22));
        let whole = Relu2Expert::new(hidden, width, up, down).unwrap();
        let int = whole.with_int_up().unwrap();
        assert!(int.has_int_up() && !whole.has_int_up());
        assert!(int.up_bytes() * 3 < whole.up_bytes());
        // the prefetch's view of the up matrix is the integer matrix's bytes, not an empty slice
        assert_eq!(int.weight_slices()[0].len() * 2, int.up_bytes());
        assert_eq!(whole.weight_slices()[0].len() * 2, whole.up_bytes());
        let x: Vec<f32> = noise(hidden * 3, 23).iter().map(|v| v + 0.1).collect();
        let (mut want, mut got) = (vec![0_f32; 3 * hidden], vec![0_f32; 3 * hidden]);
        whole.forward(&x, 3, true, 1, &mut want).unwrap();
        int.forward(&x, 3, true, 1, &mut got).unwrap();
        let scale = want.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let worst = want
            .iter()
            .zip(&got)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            scale > 0. && worst < 0.5 * scale,
            "the integer up projection moved the output by {worst} of {scale}"
        );
        for threads in [2, 3, 4] {
            let mut again = vec![0_f32; 3 * hidden];
            int.forward(&x, 3, true, threads, &mut again).unwrap();
            assert!(
                got.iter()
                    .zip(&again)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads} threads"
            );
        }
        let inputs: Vec<crate::intmat::IntInput> = x
            .chunks_exact(hidden)
            .map(|row| crate::intmat::IntInput::of(row).unwrap())
            .collect();
        for r in 0..3 {
            let mut one = vec![0_f32; hidden];
            int.forward_int(&[&inputs[r]], true, 2, &mut one).unwrap();
            assert!(
                one.iter()
                    .zip(&got[r * hidden..(r + 1) * hidden])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {r} alone through forward_int"
            );
        }
        assert!(
            whole
                .forward_int(&[&inputs[0]], true, 1, &mut vec![0_f32; hidden])
                .is_err()
        );
    }
}
