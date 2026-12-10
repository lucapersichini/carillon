//! Opt-in two-lane execution. No retry, no global queue or automatic admission.
use crate::*;
use mesh_scheduler::{ExpertCost, Plan, Queues, evaluate, plan};
pub struct ExecutionObservation {
    pub expert: u32,
    pub remote: bool,
    pub elapsed: Duration,
    pub completed_at: Instant,
}
pub struct ScheduledInference {
    pub output: Vec<f32>,
    pub plan: Plan,
    pub planning_us: f64,
    pub execution_us: f64,
    pub observations: Vec<ExecutionObservation>,
}

fn run_lanes<T: Send>(
    local: impl FnOnce() -> io::Result<T>,
    remote: impl FnOnce() -> io::Result<T> + Send,
) -> io::Result<(T, T)> {
    std::thread::scope(|scope| {
        let remote = std::thread::Builder::new()
            .name("mesh-remote-experts".into())
            .spawn_scoped(scope, remote)?;
        let local = local();
        let remote = remote
            .join()
            .map_err(|_| io::Error::other("remote execution worker panicked"))?;
        match (local, remote) {
            (Ok(a), Ok(b)) => Ok((a, b)),
            (Err(a), Err(b)) => Err(if a.kind() == io::ErrorKind::Interrupted {
                b
            } else {
                a
            }),
            (Err(error), _) | (_, Err(error)) => Err(error),
        }
    })
}

impl Peer {
    /// Estimates are tied to route order. None excludes a lane. Remote experts
    /// must also be advertised by the authenticated target. Existing storage
    /// budgets still apply; caller eligibility is not an RSS reservation.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_scheduled_advertised_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        costs: &[ExpertCost],
        queues: Queues,
    ) -> io::Result<ScheduledInference> {
        self.infer_scheduled_impl(
            transport,
            address,
            input,
            timeout,
            advertisement,
            costs,
            queues,
            None,
        )
    }
    /// Execute an explicit assignment repriced against the current costs. Used
    /// for hysteresis; cannot bypass eligibility, identity or route validation.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_planned_advertised_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        costs: &[ExpertCost],
        queues: Queues,
        remote: &[bool],
    ) -> io::Result<ScheduledInference> {
        self.infer_scheduled_impl(
            transport,
            address,
            input,
            timeout,
            advertisement,
            costs,
            queues,
            Some(remote),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn infer_scheduled_impl(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        costs: &[ExpertCost],
        queues: Queues,
        assignment: Option<&[bool]>,
    ) -> io::Result<ScheduledInference> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let started = Instant::now();
        let routes = self.model.routes(input)?;
        if costs.len() != routes.len()
            || costs
                .iter()
                .zip(&routes)
                .any(|(cost, route)| cost.expert as usize != route.expert)
        {
            return Err(invalid("costs must match routed experts in order"));
        }
        let eligible: Vec<_> = costs
            .iter()
            .map(|cost| ExpertCost {
                remote: cost
                    .remote
                    .filter(|_| advertisement.experts.binary_search(&cost.expert).is_ok()),
                ..*cost
            })
            .collect();
        let plan = match assignment {
            Some(remote) => evaluate(&eligible, queues, remote),
            None => plan(&eligible, queues),
        }
        .map_err(io::Error::other)?;
        let planning_us = started.elapsed().as_secs_f64() * 1e6;
        let started = Instant::now();
        let deadline = started + timeout;
        let cancelled = AtomicBool::new(false);
        let execute_lane =
            |remote: bool| -> io::Result<Vec<(usize, Vec<f32>, ExecutionObservation)>> {
                let result = (|| {
                    let mut values = Vec::new();
                    for (index, route) in routes.iter().enumerate() {
                        if plan.remote()[index] != remote {
                            continue;
                        }
                        if cancelled.load(Ordering::Acquire) {
                            return Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "other execution lane failed",
                            ));
                        }
                        let remaining = deadline
                            .checked_duration_since(Instant::now())
                            .filter(|d| !d.is_zero())
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "scheduled execution deadline",
                                )
                            })?;
                        let expert_started = Instant::now();
                        let output = if remote {
                            self.execute_advertised_expert_with(
                                transport,
                                address,
                                input,
                                remaining,
                                advertisement,
                                route.expert as u32,
                            )?
                        } else {
                            self.model
                                .execute_expert(route.expert, input, &ReferenceBackend)?
                        };
                        if Instant::now() >= deadline {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "scheduled execution deadline",
                            ));
                        }
                        let completed_at = Instant::now();
                        values.push((
                            index,
                            output,
                            ExecutionObservation {
                                expert: route.expert as u32,
                                remote,
                                elapsed: completed_at.duration_since(expert_started),
                                completed_at,
                            },
                        ));
                    }
                    Ok(values)
                })();
                if result.is_err() {
                    cancelled.store(true, Ordering::Release);
                }
                result
            };
        let values = if plan.remote_count() == 0 {
            execute_lane(false)?
        } else if plan.remote_count() == routes.len() {
            execute_lane(true)?
        } else {
            let (mut a, b) = run_lanes(|| execute_lane(false), || execute_lane(true))?;
            a.extend(b);
            a
        };
        let mut values = values;
        values.sort_unstable_by_key(|(index, _, _)| *index);
        let mut output = vec![0.0; input.len()];
        let mut observations = Vec::new();
        for ((index, values, observation), route) in values.into_iter().zip(&routes) {
            if routes[index].expert != route.expert
                || values.len() != input.len()
                || values.iter().any(|value| !value.is_finite())
            {
                return Err(invalid("invalid scheduled tensor/order"));
            }
            for (sum, value) in output.iter_mut().zip(values) {
                *sum += route.weight * value;
            }
            observations.push(observation);
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(invalid("nonfinite scheduled aggregate"));
        }
        Ok(ScheduledInference {
            output,
            plan,
            planning_us,
            execution_us: started.elapsed().as_secs_f64() * 1e6,
            observations,
        })
    }
}

#[cfg(test)]
mod tests;
