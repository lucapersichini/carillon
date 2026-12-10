use super::*;
use mesh_protocol::Advertisement;
use mesh_scheduler::{ExpertCost, Queues};
pub struct Calibration {
    pub(crate) advertisement: Advertisement,
    pub(crate) costs: Vec<ExpertCost>,
    pub(crate) expected: Vec<f32>,
    pub(crate) seeds: Vec<mesh_peer::scheduled::ExecutionObservation>,
    pub json: String,
}
fn micros(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}
fn median_index(samples: &[Duration]) -> usize {
    let mut indices: Vec<_> = (1..samples.len()).collect();
    indices.sort_unstable_by_key(|&index| (samples[index], index));
    indices[indices.len() / 2]
}
pub fn calibrate(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
) -> io::Result<Calibration> {
    let started = Instant::now();
    let input = peer.model().input();
    let routes = peer.model().routes(&input)?;
    if routes.len() > mesh_scheduler::MAX_TASKS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "scheduled top-k must be <=16",
        ));
    }
    let metadata = Instant::now();
    let advertisement = peer.describe_with(transport, address, timeout)?;
    let metadata_us = micros(metadata.elapsed());
    let mut costs = Vec::new();
    let mut records = Vec::new();
    let mut seeds = Vec::new();
    for route in &routes {
        let offered = advertisement
            .experts
            .binary_search(&(route.expert as u32))
            .is_ok();
        let mut local_samples = Vec::new();
        let mut remote_samples = Vec::new();
        let mut local_at = Vec::new();
        let mut remote_at = Vec::new();
        for _ in 0..4 {
            let start = Instant::now();
            let local = peer
                .model()
                .execute_expert(route.expert, &input, &ReferenceBackend)?;
            local_samples.push(start.elapsed());
            local_at.push(Instant::now());
            if offered {
                let start = Instant::now();
                let remote = peer.execute_advertised_expert_with(
                    transport,
                    address,
                    &input,
                    timeout,
                    &advertisement,
                    route.expert as u32,
                )?;
                remote_samples.push(start.elapsed());
                remote_at.push(Instant::now());
                crate::benchmark::validate_outputs(&local, &remote)?;
            }
        }
        let local_index = median_index(&local_samples);
        let local = local_samples[local_index];
        seeds.push(mesh_peer::scheduled::ExecutionObservation {
            expert: route.expert as u32,
            remote: false,
            elapsed: local,
            completed_at: local_at[local_index],
        });
        let remote = offered.then(|| {
            let index = median_index(&remote_samples);
            let elapsed = remote_samples[index];
            seeds.push(mesh_peer::scheduled::ExecutionObservation {
                expert: route.expert as u32,
                remote: true,
                elapsed,
                completed_at: remote_at[index],
            });
            elapsed
        });
        records.push(format!("{{\"expert\":{},\"local_samples_us\":{:?},\"remote_samples_us\":{:?},\"local_estimate_us\":{},\"remote_estimate_us\":{}}}",route.expert,local_samples.into_iter().map(micros).collect::<Vec<_>>(),remote_samples.into_iter().map(micros).collect::<Vec<_>>(),micros(local),remote.map(micros).map(|value|value.to_string()).unwrap_or_else(||"null".into())));
        costs.push(ExpertCost {
            expert: route.expert as u32,
            local: Some(local),
            remote,
        });
    }
    let expected = peer.model().infer(&input, &ReferenceBackend)?;
    let c = peer.model().config();
    let json = format!(
        "\"model_id\":\"{}\",\"experts\":{},\"top_k\":{},\"input_size\":{},\"hidden_size\":{},\"seed\":{},\"backend\":\"reference-rust-f32\",\"quantization\":\"none\",\"metadata_us\":{metadata_us},\"calibration_us\":{},\"queue_assumption\":\"both zero; no shared queue telemetry\",\"estimate_method\":\"median of 3 after first per-expert observation; fixed input; full RPC cost remotely\",\"tasks\":[{}]",
        hex(&peer.model().fingerprint()),
        c.experts,
        c.top_k,
        c.input_size,
        c.hidden_size,
        c.seed,
        micros(started.elapsed()),
        records.join(",")
    );
    Ok(Calibration {
        advertisement,
        costs,
        expected,
        seeds,
        json,
    })
}
pub fn measure(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
    calibration: &Calibration,
    iteration: usize,
) -> io::Result<String> {
    let input = peer.model().input();
    let mut local_us = 0.0;
    let mut static_us = 0.0;
    let mut scheduled_us = 0.0;
    let mut scheduled = None;
    let mut static_remote = 0;
    for offset in 0..3 {
        let started = Instant::now();
        match (iteration + offset) % 3 {
            0 => {
                let output = peer.model().infer(&input, &ReferenceBackend)?;
                local_us = micros(started.elapsed());
                crate::benchmark::validate_outputs(&calibration.expected, &output)?;
            }
            1 => {
                let result = peer.infer_advertised_with(
                    transport,
                    address,
                    &input,
                    timeout,
                    &calibration.advertisement,
                )?;
                static_us = micros(started.elapsed());
                static_remote = result.remote_experts;
                crate::benchmark::validate_outputs(&calibration.expected, &result.output)?;
            }
            _ => {
                let result = peer.infer_scheduled_advertised_with(
                    transport,
                    address,
                    &input,
                    timeout,
                    &calibration.advertisement,
                    &calibration.costs,
                    Queues::default(),
                )?;
                scheduled_us = micros(started.elapsed());
                crate::benchmark::validate_outputs(&calibration.expected, &result.output)?;
                scheduled = Some(result);
            }
        }
    }
    let result = scheduled.ok_or_else(|| io::Error::other("scheduled sample missing"))?;
    Ok(format!(
        "\"matched\":true,\"order_start\":{},\"local_us\":{local_us},\"static_remote_us\":{static_us},\"static_remote_experts\":{static_remote},\"scheduled_us\":{scheduled_us},\"planning_us\":{},\"scheduled_execution_us\":{},\"predicted_critical_us\":{},\"predicted_local_finish_us\":{},\"predicted_remote_finish_us\":{},\"scheduled_remote_experts\":{},\"route_remote\":{:?}",
        iteration % 3,
        result.planning_us,
        result.execution_us,
        micros(result.plan.critical_path),
        micros(result.plan.local_finish),
        micros(result.plan.remote_finish),
        result.plan.remote_count(),
        result.plan.remote()
    ))
}
