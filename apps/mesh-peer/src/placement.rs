//! Placing the experts of a model on the peers that state how much they admit (ADR 0071).
//!
//! Peers advertise the decoded-payload budget they admit for experts (`Advertisement::memory_budget_bytes`); a
//! coordinator turns those claims into a plan with `mesh_scheduler::placement` and starts every peer with the
//! experts the plan gives it. A peer that over-states its budget fails its own residency admission, which is the
//! enforcement; the plan only decides who is asked to hold what.
use mesh_protocol::Advertisement;
use mesh_scheduler::placement::{self, ExpertSize, PeerBudget, Placement, PlacementError};
use std::io;

/// Planning size of an expert of three `input x hidden` matrices stored as F32: the cache reserves and
/// occupies the same 12 bytes per weight.
pub fn expert_size_f32(input: usize, hidden: usize) -> io::Result<ExpertSize> {
    let reserve = bytes(input, hidden, 12)?;
    Ok(ExpertSize {
        reserve,
        expected: reserve,
    })
}

/// Planning size of an expert of original BF16 words: the cache reserves 6 bytes per weight and expects the
/// expert to occupy what `mesh_engine::bf16::estimated_expert_resident_bytes` says under the current layout.
#[cfg(feature = "real-model")]
pub fn expert_size_bf16(input: usize, hidden: usize) -> io::Result<ExpertSize> {
    let reserve = bytes(input, hidden, 6)?;
    let expected = mesh_engine::bf16::estimated_expert_resident_bytes(input, hidden) as u64;
    Ok(ExpertSize { reserve, expected })
}

fn bytes(input: usize, hidden: usize, per_weight: u64) -> io::Result<u64> {
    (input as u64)
        .checked_mul(hidden as u64)
        .and_then(|n| n.checked_mul(per_weight))
        .filter(|&n| n > 0)
        .ok_or_else(|| super::invalid("invalid expert dimensions"))
}

/// The plan for the model the peers advertise, in the order of `advertisements`: peer `i` of the plan is
/// `advertisements[i]`. Every peer must serve the same model and state its budget. A peer's `weight`, when
/// given, steers the split (for example its measured speed); the default is in proportion to what it holds.
pub fn plan_from_advertisements(
    advertisements: &[Advertisement],
    weights: Option<&[u64]>,
    size: ExpertSize,
) -> io::Result<Placement> {
    let first = advertisements
        .first()
        .ok_or_else(|| super::invalid("no peers to place experts on"))?;
    if weights.is_some_and(|w| w.len() != advertisements.len()) {
        return Err(super::invalid("one weight per peer required"));
    }
    let mut peers = Vec::with_capacity(advertisements.len());
    for (i, a) in advertisements.iter().enumerate() {
        if a.model_id != first.model_id
            || a.total_experts != first.total_experts
            || a.input_size != first.input_size
            || a.hidden_size != first.hidden_size
        {
            return Err(super::invalid("peers advertise different models"));
        }
        let budget = a
            .memory_budget_bytes
            .ok_or_else(|| super::invalid("a peer did not state its memory budget"))?;
        peers.push(PeerBudget {
            budget,
            weight: weights.map_or(0, |w| w[i]),
        });
    }
    placement::plan(first.total_experts as usize, size, &peers).map_err(|error| match error {
        PlacementError::InvalidInput => super::invalid("invalid placement request"),
        PlacementError::InsufficientCapacity { .. } => {
            io::Error::new(io::ErrorKind::OutOfMemory, error.to_string())
        }
    })
}
