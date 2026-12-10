use super::*;
use mesh_peer::adaptive::AdaptiveState;
use mesh_scheduler::Queues;
#[allow(clippy::too_many_arguments)]
pub fn measure(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
    calibration: &bench_scheduled::Calibration,
    online: &mut AdaptiveState,
    iteration: usize,
) -> io::Result<String> {
    let input = peer.model().input();
    let mut local_us = 0.0;
    let mut static_us = 0.0;
    let mut frozen_us = 0.0;
    let mut adaptive_us = 0.0;
    let mut frozen_remote = 0;
    let mut frozen_predicted_us = 0.0;
    let mut frozen_execution_us = 0.0;
    let mut static_remote = 0;
    let mut adaptive = None;
    let mut max_error = 0.0_f32;
    for offset in 0..4 {
        let started = Instant::now();
        match (iteration + offset) % 4 {
            0 => {
                let output = peer.model().infer(&input, &ReferenceBackend)?;
                max_error =
                    max_error.max(benchmark::validate_outputs(&calibration.expected, &output)?);
                local_us = started.elapsed().as_secs_f64() * 1e6;
            }
            1 => {
                let result = peer.infer_advertised_with(
                    transport,
                    address,
                    &input,
                    timeout,
                    &calibration.advertisement,
                )?;
                max_error = max_error.max(benchmark::validate_outputs(
                    &calibration.expected,
                    &result.output,
                )?);
                static_remote = result.remote_experts;
                static_us = started.elapsed().as_secs_f64() * 1e6;
            }
            2 => {
                let result = peer.infer_scheduled_advertised_with(
                    transport,
                    address,
                    &input,
                    timeout,
                    &calibration.advertisement,
                    &calibration.costs,
                    Queues::default(),
                )?;
                max_error = max_error.max(benchmark::validate_outputs(
                    &calibration.expected,
                    &result.output,
                )?);
                frozen_us = started.elapsed().as_secs_f64() * 1e6;
                frozen_remote = result.plan.remote_count();
                frozen_predicted_us = result.plan.critical_path.as_secs_f64() * 1e6;
                frozen_execution_us = result.execution_us;
            }
            _ => {
                let result = online.infer(
                    peer,
                    transport,
                    address,
                    &input,
                    timeout,
                    &calibration.advertisement,
                    |output| {
                        max_error = max_error
                            .max(benchmark::validate_outputs(&calibration.expected, output)?);
                        Ok(())
                    },
                )?;
                adaptive_us = started.elapsed().as_secs_f64() * 1e6;
                adaptive = Some(result);
            }
        }
    }
    let result = adaptive.ok_or_else(|| io::Error::other("online sample missing"))?;
    let observations = result
        .result
        .observations
        .iter()
        .map(|sample| {
            format!(
                "{{\"expert\":{},\"remote\":{},\"elapsed_us\":{}}}",
                sample.expert,
                sample.remote,
                sample.elapsed.as_secs_f64() * 1e6
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let now = Instant::now();
    let estimates=calibration.costs.iter().flat_map(|task|[false,true].map(move |remote|(task.expert,remote))).map(|(expert,remote)| {
        let value=online.estimate(expert,remote,now).map(|estimate|format!("{{\"mean_us\":{},\"deviation_us\":{},\"cost_us\":{},\"samples\":{},\"age_ms\":{}}}",estimate.mean.as_secs_f64()*1e6,estimate.deviation.as_secs_f64()*1e6,estimate.cost.as_secs_f64()*1e6,estimate.samples,estimate.age.as_secs_f64()*1000.0)).unwrap_or_else(||"null".into());
        format!("{{\"expert\":{expert},\"remote\":{remote},\"estimate\":{value}}}")
    }).collect::<Vec<_>>().join(",");
    Ok(format!(
        "\"matched\":true,\"max_abs_error\":{max_error},\"order_start\":{},\"local_us\":{local_us},\"static_remote_us\":{static_us},\"static_remote_experts\":{static_remote},\"frozen_us\":{frozen_us},\"frozen_predicted_critical_us\":{frozen_predicted_us},\"frozen_execution_us\":{frozen_execution_us},\"adaptive_us\":{adaptive_us},\"frozen_remote_experts\":{frozen_remote},\"adaptive_remote_experts\":{},\"decision\":\"{:?}\",\"required_gain_us\":{},\"selection_us\":{},\"predicted_critical_us\":{},\"adaptive_execution_us\":{},\"observations_accepted\":{},\"observations_rejected\":{},\"retained_entries\":{},\"observations\":[{observations}],\"estimates\":[{estimates}]",
        iteration % 4,
        result.result.plan.remote_count(),
        result.reason,
        result.required_gain.as_secs_f64() * 1e6,
        result.selection_us,
        result.result.plan.critical_path.as_secs_f64() * 1e6,
        result.result.execution_us,
        result.accepted,
        result.rejected,
        online.retained_entries()
    ))
}
