//! Authenticated command measurements; no network topology or speedup inference.
use mesh_engine::ReferenceBackend;
use mesh_peer::{Peer, RemoteInference, Transport};
use std::{
    io,
    net::SocketAddr,
    time::{Duration, Instant},
};

pub struct Sample {
    ping_us: f64,
    local_us: f64,
    distributed_us: f64,
    remote: RemoteInference,
    local_first: bool,
    max_abs_error: f32,
}
impl Sample {
    pub fn json_fields(&self) -> String {
        format!(
            "\"matched\":true,\"local_first\":{},\"ping_us\":{},\"local_us\":{},\"distributed_us\":{},\"discovery_us\":{},\"execution_us\":{},\"remote_experts\":{},\"max_abs_error\":{}",
            self.local_first,
            self.ping_us,
            self.local_us,
            self.distributed_us,
            self.remote.discovery_us,
            self.remote.execution_us,
            self.remote.remote_experts,
            self.max_abs_error,
        )
    }
}

pub fn measure(
    peer: &Peer,
    transport: &dyn Transport,
    address: SocketAddr,
    timeout: Duration,
    iteration: usize,
) -> io::Result<Sample> {
    let input = peer.model().input();
    let started = Instant::now();
    peer.ping_with(transport, address, timeout)?;
    let ping_us = started.elapsed().as_secs_f64() * 1e6;
    let local = || {
        let started = Instant::now();
        let output = peer.model().infer(&input, &ReferenceBackend)?;
        Ok::<_, io::Error>((output, started.elapsed().as_secs_f64() * 1e6))
    };
    let remote = || {
        let started = Instant::now();
        let output = peer.infer_remote_report_with(transport, address, &input, timeout)?;
        Ok::<_, io::Error>((output, started.elapsed().as_secs_f64() * 1e6))
    };
    let local_first = iteration.is_multiple_of(2);
    let ((local_output, local_us), (remote, distributed_us)) = if local_first {
        (local()?, remote()?)
    } else {
        let remote = remote()?;
        (local()?, remote)
    };
    let max_abs_error = validate_outputs(&local_output, &remote.output)?;
    Ok(Sample {
        ping_us,
        local_us,
        distributed_us,
        remote,
        local_first,
        max_abs_error,
    })
}

pub(crate) fn validate_outputs(local: &[f32], remote: &[f32]) -> io::Result<f32> {
    if local.len() != remote.len() || local.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark output length mismatch",
        ));
    }
    let mut max_error = 0.0_f32;
    for (&a, &b) in local.iter().zip(remote) {
        if !a.is_finite() || !b.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "nonfinite benchmark output",
            ));
        }
        max_error = max_error.max((a - b).abs());
    }
    if max_error > 1e-6 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "distributed output mismatch",
        ));
    }
    Ok(max_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_validation_rejects_truncation_nonfinite_and_wrong_values() {
        for (a, b) in [
            (vec![1.0, 2.0], vec![1.0]),
            (vec![1.0], vec![f32::NAN]),
            (vec![f32::INFINITY], vec![1.0]),
            (vec![1.0], vec![1.1]),
            (vec![], vec![]),
        ] {
            assert_eq!(
                validate_outputs(&a, &b).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
        assert_eq!(validate_outputs(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), 0.0);
    }
}
