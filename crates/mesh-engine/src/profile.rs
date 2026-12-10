//! Laboratory profile of where the time of a token goes on the session peer (ADR 0087): the nanoseconds and the calls of each phase of a
//! step, counted apart for the prompt (the first step of a generation) and for the decode steps that follow. Off by default; a span
//! costs one relaxed load when off. The phases do not overlap, so what the spans do not add up to is the time between them.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// The phases of a step that are timed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum Phase {
    /// The embedding rows of the tokens fed to a step.
    Embed,
    /// The layer-normalized input of a layer.
    InputNorm,
    /// The query, key and value rows asked from the owners (or computed here).
    Qkv,
    /// The query and key norms and the rotary embedding.
    QkNormRope,
    /// The scores against the cache and the weighted values.
    Attend,
    /// The output projection of the attention.
    OutProjection,
    /// The residual and the norm before the experts.
    ResidualPostNorm,
    /// The router: its projection, the softmax and the choice of the experts.
    Route,
    /// The experts: from the choice to the answers of the owners.
    Experts,
    /// The weighted sum of the experts and the residual after them.
    Combine,
    /// The head: the final norm and the logits (asked from the owners).
    Head,
    /// The choice of the next token among the logits.
    Argmax,
    /// The observer of a step: the record, the hash of the logits.
    Observe,
}
/// The names of the phases, in the order of `Phase`.
pub const NAMES: [&str; 13] = [
    "embed",
    "input_norm",
    "qkv",
    "qk_norm_rope",
    "attend",
    "out_projection",
    "residual_post_norm",
    "route",
    "experts",
    "combine",
    "head",
    "argmax",
    "observe",
];
const PHASES: usize = NAMES.len();
static ON: AtomicBool = AtomicBool::new(false);
static DECODE: AtomicBool = AtomicBool::new(false);
static NANOS: [AtomicU64; 2 * PHASES] = [const { AtomicU64::new(0) }; 2 * PHASES];
static CALLS: [AtomicU64; 2 * PHASES] = [const { AtomicU64::new(0) }; 2 * PHASES];

/// Switches the profile on or off for the process.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}
/// Whether the spans are being counted.
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}
/// Says whether the spans that start from now on belong to a decode step (true) or to the prompt step of a generation (false).
pub fn set_mode(decode: bool) {
    DECODE.store(decode, Ordering::Relaxed);
}

/// A phase being timed: it counts when it is dropped.
pub struct Span {
    phase: Phase,
    started: Option<(Instant, bool)>,
}
/// Starts timing `phase`; nothing when the profile is off.
pub fn span(phase: Phase) -> Span {
    Span {
        phase,
        started: ON
            .load(Ordering::Relaxed)
            .then(|| (Instant::now(), DECODE.load(Ordering::Relaxed))),
    }
}
impl Drop for Span {
    fn drop(&mut self) {
        if let Some((started, decode)) = self.started {
            let nanoseconds = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let slot = usize::from(decode) * PHASES + self.phase as usize;
            NANOS[slot].fetch_add(nanoseconds, Ordering::Relaxed);
            CALLS[slot].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `(decode step, phase name, nanoseconds, calls)` for every phase in both modes since the process started.
pub fn snapshot() -> Vec<(bool, &'static str, u64, u64)> {
    (0..2 * PHASES)
        .map(|slot| {
            (
                slot >= PHASES,
                NAMES[slot % PHASES],
                NANOS[slot].load(Ordering::Relaxed),
                CALLS[slot].load(Ordering::Relaxed),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The counters are process-wide: the phases this test uses (`Argmax`, `Observe`) are used by nothing else in this crate.
    #[test]
    fn spans_add_up_by_phase_and_mode_and_count_nothing_when_off() {
        set(false);
        set_mode(false);
        drop(span(Phase::Argmax));
        let of = |decode: bool, name: &str| {
            snapshot()
                .into_iter()
                .find(|row| row.0 == decode && row.1 == name)
                .map(|row| (row.2, row.3))
                .unwrap()
        };
        assert_eq!(of(false, "argmax"), (0, 0));
        set(true);
        {
            let _span = span(Phase::Argmax);
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        set_mode(true);
        drop(span(Phase::Observe));
        drop(span(Phase::Observe));
        // A span keeps the mode it started in.
        let early = span(Phase::Argmax);
        set_mode(false);
        drop(early);
        set(false);
        let (nanoseconds, calls) = of(false, "argmax");
        assert_eq!(calls, 1);
        assert!(nanoseconds >= 3_000_000);
        assert_eq!(of(true, "argmax").1, 1);
        assert_eq!(of(true, "observe").1, 2);
        assert_eq!(of(false, "observe"), (0, 0));
        assert_eq!(NAMES[Phase::Observe as usize], "observe");
        assert_eq!(NAMES.len(), 13);
    }
}
