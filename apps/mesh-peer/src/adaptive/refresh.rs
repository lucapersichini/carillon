//! Explicit measurement, separate from inference and its latency accounting.
use super::*;

/// Shared per-state admission interval, including failed execution/verification.
pub const REFRESH_INTERVAL: Duration = Duration::from_secs(1);

pub struct RefreshRequest {
    pub expert: u32,
    pub remote: bool,
    pub timeout: Duration,
}

pub struct RefreshResult {
    pub observation: ExecutionObservation,
    /// Includes validation, execution, caller verification and estimator update.
    pub wall_time: Duration,
}

impl AdaptiveState {
    /// Explicit policy tick: choose one due routed lane under a caller-owned
    /// budget. None means no admission (interval, age or budget). All admitted
    /// failures are charged; there is no retry and no background execution.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_next(
        &mut self,
        policy: &mut mesh_scheduler::refresh::Policy,
        peer: &Peer,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        ad: &Advertisement,
        timeout: Duration,
        verify: impl FnOnce(u32, bool, &[f32]) -> io::Result<()>,
    ) -> io::Result<Option<RefreshResult>> {
        use mesh_scheduler::refresh::{Admission, Candidate};
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("refresh timeout must be 1ns..60s"));
        }
        peer.validate_selected(transport, ad)?;
        if self.context != profile(peer, transport, ad, address) || policy.context() != self.context
        {
            return Err(invalid("refresh policy profile mismatch"));
        }
        let routes = peer.model().routes(input)?;
        if routes.len() > mesh_scheduler::MAX_TASKS {
            return Err(invalid("policy refresh top-k must be <=16"));
        }
        if self
            .last_refresh
            .is_some_and(|last| last.elapsed() < REFRESH_INTERVAL)
        {
            return Ok(None);
        }
        let now = Instant::now();
        let candidates: Vec<_> = routes
            .iter()
            .flat_map(|route| {
                [false, true].into_iter().filter_map(move |remote| {
                    let expert = route.expert as u32;
                    if remote && ad.experts.binary_search(&expert).is_err() {
                        return None;
                    }
                    Some((expert, remote))
                })
            })
            .map(|(expert, remote)| Candidate {
                expert,
                remote,
                age: self
                    .estimate(expert, remote, now)
                    .map(|estimate| estimate.age),
            })
            .collect();
        let Admission::Ready(grant) = policy
            .admit(self.context, &candidates, now)
            .map_err(io::Error::other)?
        else {
            return Ok(None);
        };
        let result = self.refresh(
            peer,
            transport,
            address,
            input,
            ad,
            RefreshRequest {
                expert: grant.candidate.expert,
                remote: grant.candidate.remote,
                timeout: timeout.min(grant.timeout),
            },
            |output| verify(grant.candidate.expert, grant.candidate.remote, output),
        );
        policy.finish(Instant::now()).map_err(io::Error::other)?;
        result.map(Some)
    }

    /// Measure exactly one routed expert on one explicitly requested lane.
    /// Never triggered by `infer`, never retried, and never changes plan history.
    /// The caller must opt in to this extra computation and verify its output.
    /// A failed admitted attempt consumes the interval but imports no estimate.
    /// CPU kernels/synchronous storage cannot be preempted by this deadline.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh(
        &mut self,
        peer: &Peer,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        ad: &Advertisement,
        request: RefreshRequest,
        verify: impl FnOnce(&[f32]) -> io::Result<()>,
    ) -> io::Result<RefreshResult> {
        let started = Instant::now();
        if request.timeout.is_zero() || request.timeout > Duration::from_secs(60) {
            return Err(invalid("refresh timeout must be 1ns..60s"));
        }
        peer.validate_selected(transport, ad)?;
        if self.context != profile(peer, transport, ad, address) {
            return Err(invalid("refresh cost profile mismatch"));
        }
        let routes = peer.model().routes(input)?;
        if !routes
            .iter()
            .any(|route| route.expert as u32 == request.expert)
            || (request.remote && ad.experts.binary_search(&request.expert).is_err())
        {
            return Err(invalid("refresh expert is not routed or advertised"));
        }
        if self
            .last_refresh
            .is_some_and(|last| last.elapsed() < REFRESH_INTERVAL)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "refresh interval",
            ));
        }
        let deadline = started + request.timeout;
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|duration| !duration.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "refresh deadline"))?;
        self.last_refresh = Some(Instant::now());
        let executing = Instant::now();
        let output = if request.remote {
            peer.execute_advertised_expert_with(
                transport,
                address,
                input,
                remaining,
                ad,
                request.expert,
            )?
        } else {
            peer.model()
                .execute_expert(request.expert as usize, input, &ReferenceBackend)?
        };
        let observation = ExecutionObservation {
            expert: request.expert,
            remote: request.remote,
            elapsed: executing.elapsed(),
            completed_at: Instant::now(),
        };
        verify(&output)?;
        let now = Instant::now();
        if now >= deadline {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "refresh deadline"));
        }
        self.observations
            .observe(
                self.key(request.expert, request.remote),
                observation.elapsed,
                observation.completed_at,
                now,
            )
            .map_err(io::Error::other)?;
        Ok(RefreshResult {
            observation,
            wall_time: started.elapsed(),
        })
    }
}
