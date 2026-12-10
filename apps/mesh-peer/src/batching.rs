//! Explicit direct-peer metadata reuse and bounded expert grouping. No retries.
use crate::{Peer, RemoteInference, Transport, invalid};
use mesh_engine::ReferenceBackend;
use mesh_protocol::{Advertisement, Identity, Message, validate_batch};
use std::{
    io,
    net::SocketAddr,
    time::{Duration, Instant},
};

pub const MAX_METADATA_AGE: Duration = Duration::from_secs(30);
/// Process-local direct Describe observation, not a signed DHT lease/capability.
/// Endpoint, owner, transport domain, peer/model identity and expiry are bound.
pub struct MetadataLease {
    address: SocketAddr,
    advertisement: Advertisement,
    owner: Identity,
    domain: &'static str,
    expires: Instant,
}
impl MetadataLease {
    pub fn remaining(&self) -> io::Result<Duration> {
        budget(self.expires)
    }
}
fn budget(deadline: Instant) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "metadata/request expired"))
}
impl Peer {
    /// Explicitly admit up to16 expert computations per grouped request.
    /// Session limits still count frames, not expert computations.
    pub fn with_expert_batches(mut self) -> Self {
        self.batch_enabled = true;
        self
    }
    pub fn prepare_metadata_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        timeout: Duration,
        age: Duration,
    ) -> io::Result<MetadataLease> {
        if age.is_zero()
            || age > MAX_METADATA_AGE
            || timeout.is_zero()
            || timeout > Duration::from_secs(60)
        {
            return Err(invalid("invalid metadata age/timeout"));
        }
        let expires = Instant::now() + age;
        let advertisement = self.describe_with(transport, address, timeout.min(age))?;
        self.validate_selected(transport, &advertisement)?;
        budget(expires)?;
        Ok(MetadataLease {
            address,
            advertisement,
            owner: self.advertisement.peer_id,
            domain: transport.cost_domain(),
            expires,
        })
    }
    fn validate_lease(&self, transport: &dyn Transport, lease: &MetadataLease) -> io::Result<()> {
        budget(lease.expires)?;
        if lease.owner != self.advertisement.peer_id || lease.domain != transport.cost_domain() {
            return Err(invalid("metadata owner/transport mismatch"));
        }
        self.validate_selected(transport, &lease.advertisement)
    }
    /// Explicitly chosen cached metadata; no refresh/fallback after dispatch.
    /// One absolute deadline covers all local/remote work and aggregation.
    pub fn infer_leased_with(
        &self,
        transport: &dyn Transport,
        lease: &MetadataLease,
        input: &[f32],
        timeout: Duration,
        batched: bool,
    ) -> io::Result<RemoteInference> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("invalid timeout"));
        }
        self.validate_lease(transport, lease)?;
        let start = Instant::now();
        let deadline = (start + timeout).min(lease.expires);
        let routes = self.model.routes(input)?;
        let remote: Vec<u32> = routes
            .iter()
            .filter(|r| {
                lease
                    .advertisement
                    .experts
                    .binary_search(&(r.expert as u32))
                    .is_ok()
            })
            .map(|r| r.expert as u32)
            .collect();
        let grouped = if batched && remote.len() >= 2 {
            validate_batch(&remote, input.len())?;
            self.validate_lease(transport, lease)?;
            let reply = transport.invoke(
                lease.address,
                &Message::ExecuteBatch {
                    request_id: self.next_id()?,
                    peer_id: lease.advertisement.peer_id,
                    model_id: lease.advertisement.model_id,
                    experts: remote.clone(),
                    input: input.to_vec(),
                },
                budget(deadline)?,
            )?;
            match reply {
                Message::BatchOutput { output, .. }
                    if output.len() == remote.len() * input.len()
                        && output.iter().all(|v| v.is_finite()) =>
                {
                    Some(output)
                }
                Message::Failure { code, .. } => {
                    return Err(io::Error::other(format!("remote batch error {code}")));
                }
                _ => return Err(invalid("invalid batch reply")),
            }
        } else {
            None
        };
        let mut output = vec![0.; input.len()];
        for route in routes {
            budget(deadline)?;
            self.validate_lease(transport, lease)?;
            let owned;
            let values =
                if let Some(position) = remote.iter().position(|id| *id == route.expert as u32) {
                    if let Some(flat) = &grouped {
                        &flat[position * input.len()..(position + 1) * input.len()]
                    } else {
                        owned = self.execute_advertised_expert_with(
                            transport,
                            lease.address,
                            input,
                            budget(deadline)?,
                            &lease.advertisement,
                            route.expert as u32,
                        )?;
                        &owned
                    }
                } else {
                    owned = self
                        .model
                        .execute_expert(route.expert, input, &ReferenceBackend)?;
                    &owned
                };
            for (sum, value) in output.iter_mut().zip(values) {
                *sum += route.weight * value;
            }
        }
        budget(deadline)?;
        self.validate_lease(transport, lease)?;
        if output.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite batch aggregate"));
        }
        Ok(RemoteInference {
            output,
            remote_experts: remote.len(),
            discovery_us: 0.,
            execution_us: start.elapsed().as_secs_f64() * 1e6,
        })
    }
    pub(crate) fn handle_batch(
        &self,
        request_id: u64,
        peer_id: Identity,
        model_id: Identity,
        experts: &[u32],
        input: &[f32],
        trace: Option<&crate::telemetry::RequestTrace>,
    ) -> Message {
        if !self.batch_enabled {
            return Message::Failure {
                request_id,
                code: 7,
            };
        }
        let code = if peer_id != self.advertisement.peer_id {
            Some(5)
        } else if model_id != self.advertisement.model_id {
            Some(3)
        } else if validate_batch(experts, input.len()).is_err()
            || input.len() != self.model.config().input_size
            || input.iter().any(|v| !v.is_finite())
        {
            Some(2)
        } else if experts
            .iter()
            .any(|id| self.advertisement.experts.binary_search(id).is_err())
        {
            Some(4)
        } else {
            None
        };
        if let Some(code) = code {
            return Message::Failure { request_id, code };
        }
        let mut output = Vec::with_capacity(experts.len() * input.len());
        // Validate the whole envelope before touching weights; execute sequentially
        // so a one-expert cache is sufficient. Failures discard the partial reply.
        for (ordinal, id) in experts.iter().enumerate() {
            let phase = trace.and_then(|t| t.expert(ordinal as u32));
            let result = self
                .model
                .execute_expert(*id as usize, input, &ReferenceBackend);
            if let Some(phase) = phase {
                phase.finish(result.is_ok());
            }
            match result {
                Ok(values) => output.extend(values),
                Err(error) => {
                    return Message::Failure {
                        request_id,
                        code: if error.kind() == io::ErrorKind::WouldBlock {
                            6
                        } else {
                            1
                        },
                    };
                }
            }
        }
        Message::BatchOutput { request_id, output }
    }
}

#[cfg(test)]
mod tests;
