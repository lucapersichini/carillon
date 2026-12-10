use mesh_engine::ReferenceBackend;
use mesh_peer::{
    Peer, Transport,
    batching::{MAX_METADATA_AGE, MetadataLease},
};
use std::{
    io,
    net::SocketAddr,
    time::{Duration, Instant},
};
pub fn measure(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
    iteration: usize,
    lease: &mut Option<MetadataLease>,
) -> io::Result<String> {
    let started = Instant::now();
    peer.ping_with(transport, address, timeout)?;
    let ping_us = started.elapsed().as_secs_f64() * 1e6;
    let mut prepare_us = 0.;
    if lease.as_ref().is_none_or(|l| l.remaining().is_err()) {
        let started = Instant::now();
        *lease = Some(peer.prepare_metadata_with(transport, address, timeout, MAX_METADATA_AGE)?);
        prepare_us = started.elapsed().as_secs_f64() * 1e6;
    }
    let input = peer.model().input();
    let started = Instant::now();
    let local = peer.model().infer(&input, &ReferenceBackend)?;
    let local_us = started.elapsed().as_secs_f64() * 1e6;
    let mut times = [0.; 3];
    let mut remote = 0;
    let mut baseline_discovery = 0.;
    let mut baseline_execution = 0.;
    let mut max_error = 0.0_f32;
    for offset in 0..3 {
        let mode = (iteration + offset) % 3;
        let started = Instant::now();
        let result = match mode {
            0 => peer.infer_remote_report_with(transport, address, &input, timeout)?,
            1 => {
                peer.infer_leased_with(transport, lease.as_ref().unwrap(), &input, timeout, false)?
            }
            _ => {
                peer.infer_leased_with(transport, lease.as_ref().unwrap(), &input, timeout, true)?
            }
        };
        times[mode] = started.elapsed().as_secs_f64() * 1e6;
        max_error = max_error.max(crate::benchmark::validate_outputs(&local, &result.output)?);
        if result.remote_experts != peer.model().config().top_k {
            return Err(io::Error::other(
                "comparison needs every routed expert on provider",
            ));
        }
        remote = result.remote_experts;
        if mode == 0 {
            baseline_discovery = result.discovery_us;
            baseline_execution = result.execution_us;
        }
    }
    Ok(format!(
        "\"matched\":true,\"max_abs_error\":{max_error},\"remote_experts\":{remote},\"order_rotation\":{},\"ping_us\":{ping_us},\"metadata_prepare_us\":{prepare_us},\"local_us\":{local_us},\"baseline_us\":{},\"cached_us\":{},\"batched_us\":{},\"baseline_discovery_us\":{baseline_discovery},\"baseline_execution_us\":{baseline_execution}",
        iteration % 3,
        times[0],
        times[1],
        times[2]
    ))
}
