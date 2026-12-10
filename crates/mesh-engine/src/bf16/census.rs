//! Opt-in laboratory census of the SwiGLU activation of an expert (ADR 0077). After `silu(gate) * up` an expert holds one value per
//! neuron; the down projection reads one column of its matrix for each. A column whose value is small adds little to the output, so
//! a runtime could leave it out and read fewer bytes. The same holds one step earlier: the gate and the up projections read one
//! column for each entry of their input, and a column whose entry is small adds little. This module only counts how much could be
//! left out in each of the two places and what it would cost: it never changes a result. For each call, for several shares of the
//! energy (the sum of squares) of the activation and of the input, it finds the entries of smallest magnitude that together hold at
//! most that share, computes the expert's output again without them with the real projections, and records how many entries that
//! was and how far the output moved.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The shares of the activation's energy that may be left out.
pub const EPSILONS: [f64; 5] = [0.001, 0.01, 0.05, 0.1, 0.2];
/// Layers counted separately (an expert's layer is set by the caller); everything else is counted in one more slot.
const LAYERS: usize = 32;
const BINS: usize = 10;
/// Index in `EPSILONS` whose per-call share of neurons left out is kept as a histogram.
pub const HISTOGRAM_EPSILON: usize = 2;

static ENABLED: AtomicBool = AtomicBool::new(false);
thread_local! {
    static LAYER: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct Slot {
    calls: AtomicU64,
    neurons: AtomicU64,
    left_out: [AtomicU64; EPSILONS.len()],
    error_micro: [AtomicU64; EPSILONS.len()],
    error_max_micro: [AtomicU64; EPSILONS.len()],
    bins: [AtomicU64; BINS],
    inputs: AtomicU64,
    input_left_out: [AtomicU64; EPSILONS.len()],
    input_error_micro: [AtomicU64; EPSILONS.len()],
    input_error_max_micro: [AtomicU64; EPSILONS.len()],
}
impl Slot {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            neurons: AtomicU64::new(0),
            left_out: [const { AtomicU64::new(0) }; EPSILONS.len()],
            error_micro: [const { AtomicU64::new(0) }; EPSILONS.len()],
            error_max_micro: [const { AtomicU64::new(0) }; EPSILONS.len()],
            bins: [const { AtomicU64::new(0) }; BINS],
            inputs: AtomicU64::new(0),
            input_left_out: [const { AtomicU64::new(0) }; EPSILONS.len()],
            input_error_micro: [const { AtomicU64::new(0) }; EPSILONS.len()],
            input_error_max_micro: [const { AtomicU64::new(0) }; EPSILONS.len()],
        }
    }
}
static SLOTS: [Slot; LAYERS + 1] = [const { Slot::new() }; LAYERS + 1];

/// Turns the census on or off for the whole process.
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}
/// The layer that the experts this thread executes next belong to.
pub fn set_layer(layer: usize) {
    LAYER.with(|l| l.set(layer));
}
/// Clears every counter.
pub fn reset() {
    for slot in &SLOTS {
        slot.calls.store(0, Ordering::Relaxed);
        slot.neurons.store(0, Ordering::Relaxed);
        slot.inputs.store(0, Ordering::Relaxed);
        for e in 0..EPSILONS.len() {
            slot.left_out[e].store(0, Ordering::Relaxed);
            slot.error_micro[e].store(0, Ordering::Relaxed);
            slot.error_max_micro[e].store(0, Ordering::Relaxed);
            slot.input_left_out[e].store(0, Ordering::Relaxed);
            slot.input_error_micro[e].store(0, Ordering::Relaxed);
            slot.input_error_max_micro[e].store(0, Ordering::Relaxed);
        }
        for b in &slot.bins {
            b.store(0, Ordering::Relaxed);
        }
    }
}

/// Which neurons each share of the energy would leave out.
pub(super) struct Cuts {
    /// The neurons by increasing magnitude of their activation.
    pub order: Vec<usize>,
    /// For each share, how many of the first `order` neurons hold at most that share of the energy.
    pub left_out: [usize; EPSILONS.len()],
}
/// `None` when the activation holds no energy (a warm-up with zeros) or is not finite.
pub(super) fn cuts(activation: &[f32]) -> Option<Cuts> {
    let energy = |v: f32| f64::from(v) * f64::from(v);
    let total: f64 = activation.iter().map(|v| energy(*v)).sum();
    if activation.is_empty() || !total.is_finite() || total <= 0. {
        return None;
    }
    let mut order: Vec<usize> = (0..activation.len()).collect();
    order.sort_unstable_by(|&a, &b| activation[a].abs().total_cmp(&activation[b].abs()));
    let mut left_out = [0usize; EPSILONS.len()];
    let mut held = 0.;
    for (rank, &neuron) in order.iter().enumerate() {
        held += energy(activation[neuron]);
        for (e, epsilon) in EPSILONS.iter().enumerate() {
            if held <= epsilon * total {
                left_out[e] = rank + 1;
            }
        }
    }
    Some(Cuts { order, left_out })
}
/// Euclidean norm.
pub(super) fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt()
}
/// Euclidean distance.
pub(super) fn distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        .sqrt()
}
/// Adds one call: `errors[e]` is the output's distance to the exact one, relative to its norm, when share `e` of the energy of the
/// activation (`cuts`) is left out; `input_errors[e]` the same when share `e` of the input's (`input_cuts`) is.
pub(super) fn record(
    cuts: &Cuts,
    errors: &[f64; EPSILONS.len()],
    input_cuts: &Cuts,
    input_errors: &[f64; EPSILONS.len()],
) {
    let layer = LAYER.with(Cell::get);
    let slot = &SLOTS[layer.min(LAYERS)];
    let neurons = cuts.order.len() as u64;
    slot.calls.fetch_add(1, Ordering::Relaxed);
    slot.neurons.fetch_add(neurons, Ordering::Relaxed);
    slot.inputs
        .fetch_add(input_cuts.order.len() as u64, Ordering::Relaxed);
    for e in 0..EPSILONS.len() {
        slot.left_out[e].fetch_add(cuts.left_out[e] as u64, Ordering::Relaxed);
        let micro = (errors[e] * 1e6).round() as u64;
        slot.error_micro[e].fetch_add(micro, Ordering::Relaxed);
        slot.error_max_micro[e].fetch_max(micro, Ordering::Relaxed);
        slot.input_left_out[e].fetch_add(input_cuts.left_out[e] as u64, Ordering::Relaxed);
        let micro = (input_errors[e] * 1e6).round() as u64;
        slot.input_error_micro[e].fetch_add(micro, Ordering::Relaxed);
        slot.input_error_max_micro[e].fetch_max(micro, Ordering::Relaxed);
    }
    let share = cuts.left_out[HISTOGRAM_EPSILON] as f64 / cuts.order.len() as f64;
    slot.bins[((share * BINS as f64) as usize).min(BINS - 1)].fetch_add(1, Ordering::Relaxed);
}

/// What was counted for one layer (or for the calls made without a layer set).
#[derive(Clone, Debug, PartialEq)]
pub struct LayerCensus {
    /// `None` for calls made without a layer.
    pub layer: Option<usize>,
    pub calls: u64,
    pub neurons_per_call: f64,
    /// Mean share of the neurons left out, for each share of the energy.
    pub left_out_share: [f64; EPSILONS.len()],
    /// Mean and largest relative distance of the output to the exact one.
    pub output_error_mean: [f64; EPSILONS.len()],
    pub output_error_max: [f64; EPSILONS.len()],
    /// Calls by the share of neurons left out at `EPSILONS[HISTOGRAM_EPSILON]`, in ten equal bins from 0 to 1.
    pub left_out_histogram: [u64; BINS],
    /// The same for the entries of the input of the gate and the up projections (the columns they would not read).
    pub inputs_per_call: f64,
    pub input_left_out_share: [f64; EPSILONS.len()],
    pub input_output_error_mean: [f64; EPSILONS.len()],
    pub input_output_error_max: [f64; EPSILONS.len()],
}
/// The layers (and the unlabelled calls) that saw at least one call.
pub fn report() -> Vec<LayerCensus> {
    let mut rows = Vec::new();
    for (index, slot) in SLOTS.iter().enumerate() {
        let calls = slot.calls.load(Ordering::Relaxed);
        if calls == 0 {
            continue;
        }
        let neurons = slot.neurons.load(Ordering::Relaxed) as f64;
        let mut row = LayerCensus {
            layer: (index < LAYERS).then_some(index),
            calls,
            neurons_per_call: neurons / calls as f64,
            left_out_share: [0.; EPSILONS.len()],
            output_error_mean: [0.; EPSILONS.len()],
            output_error_max: [0.; EPSILONS.len()],
            left_out_histogram: [0; BINS],
            inputs_per_call: slot.inputs.load(Ordering::Relaxed) as f64 / calls as f64,
            input_left_out_share: [0.; EPSILONS.len()],
            input_output_error_mean: [0.; EPSILONS.len()],
            input_output_error_max: [0.; EPSILONS.len()],
        };
        let inputs = slot.inputs.load(Ordering::Relaxed) as f64;
        for e in 0..EPSILONS.len() {
            row.input_left_out_share[e] =
                slot.input_left_out[e].load(Ordering::Relaxed) as f64 / inputs;
            row.input_output_error_mean[e] =
                slot.input_error_micro[e].load(Ordering::Relaxed) as f64 / 1e6 / calls as f64;
            row.input_output_error_max[e] =
                slot.input_error_max_micro[e].load(Ordering::Relaxed) as f64 / 1e6;
            row.left_out_share[e] = slot.left_out[e].load(Ordering::Relaxed) as f64 / neurons;
            row.output_error_mean[e] =
                slot.error_micro[e].load(Ordering::Relaxed) as f64 / 1e6 / calls as f64;
            row.output_error_max[e] = slot.error_max_micro[e].load(Ordering::Relaxed) as f64 / 1e6;
        }
        for (b, bin) in slot.bins.iter().enumerate() {
            row.left_out_histogram[b] = bin.load(Ordering::Relaxed);
        }
        rows.push(row);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::super::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
    use super::*;
    use std::sync::Mutex;
    // The census is process-wide: the tests that switch it on do not overlap.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn the_smallest_neurons_that_hold_a_share_of_the_energy_are_the_ones_left_out() {
        // Energies 1, 0.25, 0.01, 0.01 and four of 0.0001: 1.2704 in all.
        let h = [1.0, -0.5, 0.1, 0.1, 0.01, -0.01, 0.01, 0.01];
        let cuts = cuts(&h).unwrap();
        assert_eq!(cuts.left_out, [4, 5, 6, 6, 6]);
        // The four smallest by magnitude come first, whatever their sign or position.
        let mut first: Vec<_> = cuts.order[..4].to_vec();
        first.sort_unstable();
        assert_eq!(first, [4, 5, 6, 7]);
        assert!(super::cuts(&[0.; 8]).is_none());
        assert!(super::cuts(&[]).is_none());
        assert!(super::cuts(&[1., f32::INFINITY]).is_none());
    }

    fn weights(rows: usize, cols: usize, salt: u32, decay: bool) -> Bf16Tensor {
        let words = (0..rows * cols)
            .map(|i| {
                let noise = ((i as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(salt * 7919)
                    >> 16) as u16;
                // Each row of the gate and the up is a power of two smaller than the one before (a spread of magnitudes).
                let scale = if decay {
                    ((i / cols) % 8) as u16 * 0x80
                } else {
                    0
                };
                ((noise & 0x807f) | 0x3c00) - scale
            })
            .collect();
        Bf16Tensor::new(rows, cols, words, rows * cols * 2).unwrap()
    }

    #[test]
    fn counting_never_changes_a_result_and_counts_what_it_says() {
        let _turn = SERIAL.lock().unwrap();
        let (input, hidden) = (64, 128);
        let expert = Bf16GatedExpert::new(
            weights(hidden, input, 1, true),
            weights(hidden, input, 2, true),
            weights(input, hidden, 3, false),
            1 << 20,
        )
        .unwrap();
        let x: Vec<f32> = (0..input)
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
            .collect();
        // The expert re-run by the census with the input as it is gives the output as it is.
        let budget = 4 * hidden.max(input);
        assert_eq!(
            expert
                .forward_uncounted(&x, budget, Bf16Kernel::Auto, 2)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 2)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        for threads in [1, 2] {
            let plain = expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, threads)
                .unwrap();
            reset();
            enable(true);
            set_layer(31);
            let counted = expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, threads)
                .unwrap();
            enable(false);
            set_layer(usize::MAX);
            assert_eq!(
                plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                counted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{threads} threads"
            );
            let rows = report();
            let row = rows.iter().find(|r| r.layer == Some(31)).unwrap();
            assert_eq!((row.calls, row.neurons_per_call), (1, hidden as f64));
            // More energy allowed to go means at least as many neurons left out. The output does not have to move further
            // for it (the columns left out can cancel), so the errors are only compared at the two ends.
            for e in 1..EPSILONS.len() {
                assert!(row.left_out_share[e] >= row.left_out_share[e - 1]);
            }
            eprintln!("{:?} {:?}", row.left_out_share, row.output_error_mean);
            // The magnitudes spread over several powers of two, so a good share can be left out for a small error.
            assert!(row.left_out_share[3] > 0.2, "{:?}", row.left_out_share);
            assert!(row.output_error_mean[0] < row.output_error_mean[4]);
            assert!(
                row.output_error_max
                    .iter()
                    .all(|e| e.is_finite() && *e < 1.5)
            );
            assert_eq!(row.left_out_histogram.iter().sum::<u64>(), 1);
            assert_eq!(row.inputs_per_call, input as f64);
            for e in 1..EPSILONS.len() {
                assert!(row.input_left_out_share[e] >= row.input_left_out_share[e - 1]);
            }
            assert!(row.input_output_error_max.iter().all(|e| e.is_finite()));
        }
        // Switched off, nothing is counted.
        reset();
        set_layer(30);
        expert.execute(&x, 1 << 20, Bf16Kernel::Auto).unwrap();
        set_layer(usize::MAX);
        assert!(report().iter().all(|r| r.layer != Some(30)));
    }
}
