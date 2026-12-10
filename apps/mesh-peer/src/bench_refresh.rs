//! Explicit extra-work experiment, not a four-strategy performance comparison.
use super::*;
use mesh_peer::{
    adaptive::{AdaptiveConfig, AdaptiveState, RefreshRequest, profile},
    scheduled::ExecutionObservation,
};

pub fn run(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
    use_policy: bool,
) -> io::Result<String> {
    let started = Instant::now();
    let input = peer.model().input();
    let routes = peer.model().routes(&input)?;
    if routes.len() > mesh_scheduler::MAX_TASKS {
        return Err(io::Error::other("refresh benchmark top-k must be <=16"));
    }
    let ad = peer.describe_with(transport, address, timeout)?;
    let offered = routes
        .iter()
        .filter(|route| ad.experts.binary_search(&(route.expert as u32)).is_ok());
    let expert = if use_policy {
        offered.min_by_key(|route| route.expert)
    } else {
        offered.into_iter().next()
    }
    .ok_or_else(|| io::Error::other("no advertised routed expert to refresh"))?
    .expert;
    let mut seeds = Vec::new();
    let mut expert_expected = Vec::new();
    for route in &routes {
        let executing = Instant::now();
        let output = peer
            .model()
            .execute_expert(route.expert, &input, &ReferenceBackend)?;
        seeds.push(ExecutionObservation {
            expert: route.expert as u32,
            remote: false,
            elapsed: executing.elapsed(),
            completed_at: Instant::now(),
        });
        if route.expert == expert {
            expert_expected = output;
        }
    }
    let expected = peer.model().infer(&input, &ReferenceBackend)?;
    let mut state = AdaptiveState::new(
        profile(peer, transport, &ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )?;
    let preparation_us = started.elapsed().as_secs_f64() * 1e6;
    assert!(
        state
            .estimate(expert as u32, true, Instant::now())
            .is_none()
    );
    let mut max_error = 0.0_f32;
    let mut policy = mesh_scheduler::refresh::Policy::new(
        profile(peer, transport, &ad, address),
        mesh_scheduler::refresh::Config::default(),
        Instant::now(),
    )
    .map_err(io::Error::other)?;
    let refresh_started = Instant::now();
    let refreshed = if use_policy {
        state
            .refresh_next(
                &mut policy,
                peer,
                transport,
                address,
                &input,
                &ad,
                timeout,
                |selected, remote, output| {
                    if selected != expert as u32 || !remote {
                        return Err(io::Error::other("unexpected refresh policy target"));
                    }
                    max_error = benchmark::validate_outputs(&expert_expected, output)?;
                    Ok(())
                },
            )?
            .ok_or_else(|| io::Error::other("expected due alternative"))?
    } else {
        state.refresh(
            peer,
            transport,
            address,
            &input,
            &ad,
            RefreshRequest {
                expert: expert as u32,
                remote: true,
                timeout,
            },
            |output| {
                max_error = benchmark::validate_outputs(&expert_expected, output)?;
                Ok(())
            },
        )?
    };
    let refresh_call_us = refresh_started.elapsed().as_secs_f64() * 1e6;
    let usage = policy.usage();
    let remote_samples = state
        .estimate(expert as u32, true, Instant::now())
        .ok_or_else(|| io::Error::other("fresh estimate absent"))?
        .samples;
    let inference_started = Instant::now();
    let result = state.infer(peer, transport, address, &input, timeout, &ad, |output| {
        max_error = max_error.max(benchmark::validate_outputs(&expected, output)?);
        Ok(())
    })?;
    let inference_us = inference_started.elapsed().as_secs_f64() * 1e6;
    let c = peer.model().config();
    let fields = format!(
        "{{\"command\":\"bench-refresh\",\"matched\":true,\"max_abs_error\":{max_error},\"model_id\":\"{}\",\"input_size\":{},\"hidden_size\":{},\"experts\":{},\"top_k\":{},\"seed\":{},\"expert\":{expert},\"initial_remote_samples\":0,\"refreshed_remote_samples\":{remote_samples},\"preparation_us\":{preparation_us},\"refresh_wall_us\":{},\"refresh_execution_us\":{},\"inference_us\":{inference_us},\"inference_execution_us\":{},\"inference_remote_experts\":{},\"observations_accepted\":{},\"observations_rejected\":{},\"command_wall_us\":{}}}",
        hex(&peer.model().fingerprint()),
        c.input_size,
        c.hidden_size,
        c.experts,
        c.top_k,
        c.seed,
        refreshed.wall_time.as_secs_f64() * 1e6,
        refreshed.observation.elapsed.as_secs_f64() * 1e6,
        result.result.execution_us,
        result.result.plan.remote_count(),
        result.accepted,
        result.rejected,
        started.elapsed().as_secs_f64() * 1e6
    );
    Ok(format!(
        "{{\"policy\":{use_policy},\"policy_attempts\":{},\"policy_charged_us\":{},\"refresh_call_us\":{refresh_call_us},{}",
        usage.attempts,
        usage.wall_time.as_secs_f64() * 1e6,
        &fields[1..]
    ))
}
