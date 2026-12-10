//! Laboratory approximation of the experts (ADR 0079), switched off by default: leave out the entries of smallest magnitude that
//! together hold a given share of the energy (sum of squares) of the activation of an expert (the columns of the down projection it
//! would not read) and/or of its input (the columns of the gate and up projections). The entries are zeroed, so nothing is read
//! faster; the point is to measure what the result costs end to end (PERF-115 measured it for one expert). It never applies unless
//! a laboratory switch sets it, and it is the only place where the engine gives up the bit-identical result on purpose.
use super::census::{EPSILONS, cuts};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

/// 0 = off, `1 + i` = the share `EPSILONS[i]`.
static ACTIVATION: AtomicU8 = AtomicU8::new(0);
static INPUT: AtomicU8 = AtomicU8::new(0);
thread_local! {
    /// A setting for the calling thread only, which wins over the process's (tests and tools use it so as not to disturb other threads).
    static LOCAL: Cell<Option<(u8, u8)>> = const { Cell::new(None) };
}
fn code(share: Option<usize>) -> u8 {
    share.map_or(0, |i| 1 + i.min(EPSILONS.len() - 1) as u8)
}
fn codes() -> (u8, u8) {
    LOCAL.with(Cell::get).unwrap_or_else(|| {
        (
            ACTIVATION.load(Ordering::Relaxed),
            INPUT.load(Ordering::Relaxed),
        )
    })
}

/// Sets the share (an index into `EPSILONS`) left out of the activation and of the input of every expert of the process; `None`
/// leaves it exact.
pub fn set(activation: Option<usize>, input: Option<usize>) {
    ACTIVATION.store(code(activation), Ordering::Relaxed);
    INPUT.store(code(input), Ordering::Relaxed);
}
/// Like `set`, for the experts executed by the calling thread only (and over the process's setting); `clear_for_this_thread` ends it.
pub fn set_for_this_thread(activation: Option<usize>, input: Option<usize>) {
    LOCAL.with(|l| l.set(Some((code(activation), code(input)))));
}
pub fn clear_for_this_thread() {
    LOCAL.with(|l| l.set(None));
}
/// The shares now set for the calling thread, as indices into `EPSILONS`.
pub fn current() -> (Option<usize>, Option<usize>) {
    let index = |code: u8| code.checked_sub(1).map(usize::from);
    let (activation, input) = codes();
    (index(activation), index(input))
}
/// Whether any approximation is set for the calling thread.
pub fn active() -> bool {
    codes() != (0, 0)
}
fn trim(values: &mut [f32], index: usize) {
    if let Some(cut) = cuts(values) {
        for &entry in &cut.order[..cut.left_out[index]] {
            values[entry] = 0.;
        }
    }
}
/// The input of an expert with the entries left out that are set to be.
pub(super) fn input_of<'a>(input: &'a [f32], scratch: &'a mut Vec<f32>) -> &'a [f32] {
    match current().1 {
        Some(index) => {
            scratch.clear();
            scratch.extend_from_slice(input);
            trim(scratch, index);
            scratch
        }
        None => input,
    }
}
/// The activation of an expert with the entries left out that are set to be.
pub(super) fn trim_activation(activation: &mut [f32]) {
    if let Some(index) = current().0 {
        trim(activation, index);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
    use super::*;

    fn weights(rows: usize, cols: usize, salt: u32, decay: bool) -> Bf16Tensor {
        let words = (0..rows * cols)
            .map(|i| {
                let noise = ((i as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add(salt * 7919)
                    >> 16) as u16;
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
    fn leaving_nothing_out_changes_nothing_and_leaving_more_out_moves_the_result_further() {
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
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        clear_for_this_thread();
        assert!(!active());
        let exact = expert
            .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 2)
            .unwrap();
        // Both paths of the expert apply the same setting and agree with each other.
        for (activation, input_side) in [(Some(0), None), (None, Some(0)), (Some(1), Some(1))] {
            set_for_this_thread(activation, input_side);
            assert!(active());
            assert_eq!(current(), (activation, input_side));
            let threaded = expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 2)
                .unwrap();
            let sequential = expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 1)
                .unwrap();
            assert_eq!(
                bits(&threaded),
                bits(&sequential),
                "{activation:?} {input_side:?}"
            );
            assert_ne!(bits(&threaded), bits(&exact), "something was left out");
        }
        // The share left out grows with the setting, and so does the distance to the exact result (on this expert).
        let distance = |a: Option<usize>, i: Option<usize>| {
            set_for_this_thread(a, i);
            let out = expert
                .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 2)
                .unwrap();
            out.iter()
                .zip(&exact)
                .map(|(p, q)| f64::from(p - q).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!(distance(Some(0), None) < distance(Some(4), None));
        assert!(distance(None, Some(0)) < distance(None, Some(4)));
        clear_for_this_thread();
        assert_eq!(
            bits(
                &expert
                    .execute_threads(&x, 1 << 20, Bf16Kernel::Auto, 2)
                    .unwrap()
            ),
            bits(&exact),
            "switched off again"
        );
        // An all-zero vector has nothing to leave out and the larger index is clamped.
        let mut zeros = [0f32; 8];
        trim(&mut zeros, 0);
        assert_eq!(zeros, [0.; 8]);
        set_for_this_thread(Some(99), None);
        assert_eq!(current(), (Some(EPSILONS.len() - 1), None));
        clear_for_this_thread();
        // A setting of the thread wins over the process's, and without one the process's is what a thread sees.
        set_for_this_thread(None, None);
        assert_eq!(current(), (None, None));
        clear_for_this_thread();
        assert_eq!(
            current(),
            (None, None),
            "the process's setting, which the tests never change"
        );
    }
}
