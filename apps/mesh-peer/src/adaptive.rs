//! Opt-in online scheduling. Observations are local wall times, not credits.
use crate::scheduled::{ExecutionObservation, ScheduledInference};
use crate::*;
use mesh_scheduler::online::{
    CostKey, DecisionReason, Estimate, Lane, Observations, StablePlanner, SwitchMargin,
};
use mesh_scheduler::{ExpertCost, Queues};
use sha2::{Digest, Sha256};
mod refresh;
pub use refresh::{REFRESH_INTERVAL, RefreshRequest, RefreshResult};
#[derive(Clone, Copy)]
pub struct AdaptiveConfig {
    pub ttl: Duration,
    pub margin: SwitchMargin,
}
impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(10),
            margin: SwitchMargin::default(),
        }
    }
}
pub struct AdaptiveInference {
    pub result: ScheduledInference,
    pub reason: DecisionReason,
    pub required_gain: Duration,
    pub selection_us: f64,
    pub accepted: usize,
    pub rejected: usize,
}
pub struct AdaptiveState {
    context: [u8; 32],
    observations: Observations,
    planner: StablePlanner,
    last_refresh: Option<Instant>,
}
/// Includes model weights/layout, exact target leaf, endpoint and backend. State
/// is process-local; hardware/process changes require a fresh instance.
pub fn profile(
    peer: &Peer,
    transport: &dyn Transport,
    ad: &Advertisement,
    address: SocketAddr,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"mesh-moe/cost-profile/reference-f32/v1\0");
    hash.update(peer.model().fingerprint());
    hash.update(ad.peer_id);
    hash.update(address.to_string().as_bytes());
    hash.update(b"\0transport\0");
    hash.update(transport.cost_domain().as_bytes());
    hash.finalize().into()
}
impl AdaptiveState {
    pub fn new(
        context: [u8; 32],
        seeds: &[ExecutionObservation],
        config: AdaptiveConfig,
    ) -> io::Result<Self> {
        if seeds.is_empty() || seeds.len() > 2 * mesh_scheduler::MAX_TASKS {
            return Err(invalid("invalid initial cost observations"));
        }
        let mut state = Self {
            context,
            observations: Observations::new(config.ttl).map_err(io::Error::other)?,
            planner: StablePlanner::new(config.margin).map_err(io::Error::other)?,
            last_refresh: None,
        };
        let now = Instant::now();
        for sample in seeds {
            state
                .observations
                .observe(
                    state.key(sample.expert, sample.remote),
                    sample.elapsed,
                    sample.completed_at,
                    now,
                )
                .map_err(io::Error::other)?;
        }
        Ok(state)
    }
    fn key(&self, expert: u32, remote: bool) -> CostKey {
        CostKey {
            context: self.context,
            expert,
            lane: if remote { Lane::Remote } else { Lane::Local },
        }
    }
    pub fn estimate(&self, expert: u32, remote: bool, now: Instant) -> Option<Estimate> {
        self.observations.estimate(self.key(expert, remote), now)
    }
    pub fn retained_entries(&self) -> usize {
        self.observations.len()
    }
    /// The verifier decides acceptance before any observations/history commit.
    /// Failures are propagated, never replayed. Baseline/other-strategy samples
    /// are not imported. Expired unchosen lanes require explicit refresh or
    /// recalibration; inference itself never probes them.
    #[allow(clippy::too_many_arguments)]
    pub fn infer(
        &mut self,
        peer: &Peer,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        ad: &Advertisement,
        verify: impl FnOnce(&[f32]) -> io::Result<()>,
    ) -> io::Result<AdaptiveInference> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        peer.validate_selected(transport, ad)?;
        if self.context != profile(peer, transport, ad, address) {
            return Err(invalid("cost profile does not match model/peer/endpoint"));
        }
        let started = Instant::now();
        let routes = peer.model().routes(input)?;
        let now = Instant::now();
        let costs: Vec<_> = routes
            .iter()
            .map(|route| {
                let expert = route.expert as u32;
                ExpertCost {
                    expert,
                    local: self
                        .estimate(expert, false, now)
                        .map(|estimate| estimate.cost),
                    remote: self
                        .estimate(expert, true, now)
                        .filter(|_| ad.experts.binary_search(&expert).is_ok())
                        .map(|estimate| estimate.cost),
                }
            })
            .collect();
        let previous = self.planner.clone();
        let decision = self
            .planner
            .choose(self.context, &costs, Queues::default())
            .map_err(io::Error::other)?;
        let selection_us = started.elapsed().as_secs_f64() * 1e6;
        let result = (|| {
            let result = peer.infer_planned_advertised_with(
                transport,
                address,
                input,
                timeout,
                ad,
                &costs,
                Queues::default(),
                decision.plan.remote(),
            )?;
            verify(&result.output)?;
            Ok::<_, io::Error>(result)
        })();
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                self.planner = previous;
                return Err(error);
            }
        };
        let now = Instant::now();
        let mut accepted = 0;
        let mut rejected = 0;
        for sample in &result.observations {
            match self.observations.observe(
                self.key(sample.expert, sample.remote),
                sample.elapsed,
                sample.completed_at,
                now,
            ) {
                Ok(()) => accepted += 1,
                Err(_) => rejected += 1,
            }
        }
        Ok(AdaptiveInference {
            result,
            reason: decision.reason,
            required_gain: decision.required_gain,
            selection_us,
            accepted,
            rejected,
        })
    }
}
#[cfg(test)]
mod tests;
