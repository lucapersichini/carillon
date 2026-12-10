//! Bounded metadata-only replica selection under an explicit TLS allowlist.
//! Candidates must originate from verified discovery bindings. Their assertion
//! never enrolls a certificate. No fallback occurs after expert execution starts.
#[cfg(test)]
mod prepared_tests;
use crate::{
    Peer, RemoteInference,
    tls::{TlsPeerSet, TlsTransport},
};
use mesh_discovery::{identity::Binding, unix_now};
use mesh_protocol::{Advertisement, Identity};
use std::{
    io,
    net::SocketAddr,
    time::{Duration, Instant},
};

const MAX_CANDIDATES: usize = 4;
const MAX_HEALTH_ENTRIES: usize = 64;
const FAILURE_COOLDOWN: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HealthKey {
    tls_id: Identity,
    address: SocketAddr,
    model_id: Identity,
    first_expert: u32,
}

struct FailureEntry {
    key: HealthKey,
    failed_at: Instant,
}

/// Local, bounded negative cache of Describe transport failures. It does not
/// establish trust, verify contributions, or score numerical execution. Entries
/// expire after ten monotonic seconds and are removed lazily. No persistence.
#[derive(Default)]
pub struct ReplicaHealth {
    failures: Vec<FailureEntry>,
}

impl ReplicaHealth {
    /// Retained records, including expired records not yet visited/pruned.
    pub fn len(&self) -> usize {
        self.failures.len()
    }
    pub fn is_empty(&self) -> bool {
        self.failures.is_empty()
    }

    fn cooling(&mut self, key: &HealthKey, now: Instant) -> bool {
        let Some(index) = self.failures.iter().position(|entry| &entry.key == key) else {
            return false;
        };
        if now.saturating_duration_since(self.failures[index].failed_at) < FAILURE_COOLDOWN {
            return true;
        }
        self.failures.remove(index);
        false
    }

    fn failed(&mut self, key: HealthKey, now: Instant) {
        self.failures
            .retain(|entry| now.saturating_duration_since(entry.failed_at) < FAILURE_COOLDOWN);
        if let Some(entry) = self.failures.iter_mut().find(|entry| entry.key == key) {
            entry.failed_at = now;
            return;
        }
        if self.failures.len() == MAX_HEALTH_ENTRIES {
            // Oldest failure first; insertion order breaks ties deterministically.
            let index = self
                .failures
                .iter()
                .enumerate()
                .min_by_key(|(index, entry)| (entry.failed_at, *index))
                .unwrap()
                .0;
            self.failures.remove(index);
        }
        self.failures.push(FailureEntry {
            key,
            failed_at: now,
        });
    }

    fn succeeded(&mut self, key: &HealthKey) {
        self.failures.retain(|entry| &entry.key != key);
    }
}

fn describe_transport_failure(error: &io::Error) -> bool {
    // Invalid metadata, authentication/pinning failures and model incompatibility
    // are not evidence of temporary transport unavailability.
    matches!(
        error.kind(),
        io::ErrorKind::TimedOut
            | io::ErrorKind::WouldBlock
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::NotConnected
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::AddrNotAvailable
            | io::ErrorKind::NetworkUnreachable
            | io::ErrorKind::HostUnreachable
            | io::ErrorKind::NetworkDown
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SelectionStats {
    pub candidates: u64,
    pub untrusted: u64,
    pub expired: u64,
    pub invalid_endpoints: u64,
    pub duplicate_endpoints: u64,
    pub probe_attempts: u64,
    pub probe_failures: u64,
    pub incompatible: u64,
    pub cooldown_skips: u64,
    pub probe_us: f64,
    pub selection_us: f64,
}

pub struct ReplicaInference {
    pub provider: Binding,
    pub result: RemoteInference,
    pub selection: SelectionStats,
}

/// Metadata-only selection. Construction is private: no activations are sent
/// until the caller consumes this value through `execute`.
pub struct PreparedReplica {
    provider: Binding,
    advertisement: Advertisement,
}
impl PreparedReplica {
    pub fn provider(&self) -> &Binding {
        &self.provider
    }

    pub fn execute(
        self,
        peer: &Peer,
        peers: &TlsPeerSet,
        input: &[f32],
        timeout: Duration,
    ) -> io::Result<RemoteInference> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("replica execution timeout must be 1ns..60s"));
        }
        let transport = peers.get(&self.provider.tls_id).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "prepared provider is no longer trusted",
            )
        })?;
        if self.provider.expires_at <= unix_now()? || !endpoint_allowed(self.provider.address) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "prepared provider lease/endpoint is invalid",
            ));
        }
        // Commit point: no alternate selection or replay after this call.
        peer.infer_advertised_with(
            transport,
            self.provider.address,
            input,
            timeout,
            &self.advertisement,
        )
    }
}

struct Candidate<'a> {
    binding: &'a Binding,
    transport: &'a TlsTransport,
    trust_order: usize,
    original_order: usize,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn endpoint_allowed(address: SocketAddr) -> bool {
    address.ip().is_loopback()
        && address.port() != 0
        && match address {
            SocketAddr::V6(v6) => v6.scope_id() == 0 && v6.flowinfo() == 0,
            SocketAddr::V4(_) => true,
        }
}

fn prepare_candidates<'a>(
    candidates: &'a [Binding],
    peers: &'a TlsPeerSet,
    now: u64,
    stats: &mut SelectionStats,
) -> Vec<Candidate<'a>> {
    let mut accepted: Vec<Candidate<'a>> = Vec::new();
    for (original_order, binding) in candidates.iter().enumerate() {
        let Some((trust_order, transport)) = peers
            .iter()
            .enumerate()
            .find(|(_, transport)| transport.trusted_id() == binding.tls_id)
        else {
            stats.untrusted += 1;
            continue;
        };
        if binding.expires_at <= now {
            stats.expired += 1;
            continue;
        }
        if !endpoint_allowed(binding.address) {
            stats.invalid_endpoints += 1;
            continue;
        }
        if let Some(existing) = accepted.iter_mut().find(|candidate| {
            candidate.binding.address == binding.address
                && candidate.binding.tls_id == binding.tls_id
        }) {
            stats.duplicate_endpoints += 1;
            // Keep the endpoint's original priority, but retain its longest
            // valid lease. An earlier slow probe must not make a fresh duplicate
            // unusable just because the first descriptor expires meanwhile.
            if binding.expires_at > existing.binding.expires_at {
                existing.binding = binding;
            }
            continue;
        }
        accepted.push(Candidate {
            binding,
            transport,
            trust_order,
            original_order,
        });
    }
    accepted.sort_unstable_by_key(|candidate| (candidate.trust_order, candidate.original_order));
    accepted
}

fn metadata_budget(deadline: Instant, requested: Duration) -> io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .map(|remaining| remaining.min(requested))
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "replica metadata deadline"))
}

fn compatible(peer: &Peer, advertisement: &Advertisement, first_expert: u32) -> bool {
    let local = peer.advertisement();
    advertisement.model_id == local.model_id
        && advertisement.input_size == local.input_size
        && advertisement.hidden_size == local.hidden_size
        && advertisement.total_experts == local.total_experts
        && advertisement.top_k == local.top_k
        && advertisement.experts.binary_search(&first_expert).is_ok()
}

/// Probe only Describe, in explicit trust-list order and then original binding
/// order. `deadline` is shared across metadata probes; numerical execution has
/// its own validated operation timeout. An execution error is returned directly,
/// without selecting another replica or replaying any expert invocation.
pub fn infer_replicated(
    peer: &Peer,
    peers: &TlsPeerSet,
    candidates: &[Binding],
    input: &[f32],
    probe_timeout: Duration,
    execution_timeout: Duration,
    deadline: Instant,
) -> io::Result<ReplicaInference> {
    infer_replicated_with_health(
        peer,
        peers,
        candidates,
        input,
        probe_timeout,
        execution_timeout,
        deadline,
        &mut ReplicaHealth::default(),
    )
}

/// Stateful version of `infer_replicated`. A caller may reuse health across a
/// batch; trust/lease/endpoint checks always run before consulting that state.
// Preserve the seven-argument compatibility API while adding caller-owned state.
#[allow(clippy::too_many_arguments)]
pub fn infer_replicated_with_health(
    peer: &Peer,
    peers: &TlsPeerSet,
    candidates: &[Binding],
    input: &[f32],
    probe_timeout: Duration,
    execution_timeout: Duration,
    deadline: Instant,
    health: &mut ReplicaHealth,
) -> io::Result<ReplicaInference> {
    if execution_timeout.is_zero() || execution_timeout > Duration::from_secs(60) {
        return Err(invalid("replica execution timeout must be 1ns..60s"));
    }
    let mut selection = SelectionStats::default();
    let prepared = prepare_replicated(
        peer,
        peers,
        candidates,
        input,
        probe_timeout,
        deadline,
        health,
        &mut selection,
    )?;
    let provider = prepared.provider().clone();
    let result = prepared.execute(peer, peers, input, execution_timeout)?;
    Ok(ReplicaInference {
        provider,
        result,
        selection,
    })
}

/// Describe only. The caller receives attempt statistics even on failure, so
/// streaming discovery can accumulate costs without replaying earlier probes.
#[allow(clippy::too_many_arguments)]
pub fn prepare_replicated(
    peer: &Peer,
    peers: &TlsPeerSet,
    candidates: &[Binding],
    input: &[f32],
    probe_timeout: Duration,
    deadline: Instant,
    health: &mut ReplicaHealth,
    selection: &mut SelectionStats,
) -> io::Result<PreparedReplica> {
    let started = Instant::now();
    *selection = SelectionStats::default();
    if candidates.len() > MAX_CANDIDATES {
        return Err(invalid("at most four replica candidates are allowed"));
    }
    if probe_timeout.is_zero() || probe_timeout > Duration::from_secs(2) {
        return Err(invalid("replica probe timeout must be 1ns..2s"));
    }
    // Routing validates shape, finiteness and numerical router output before I/O.
    let routes = peer.model().routes(input)?;
    let first_expert = u32::try_from(routes.first().ok_or_else(|| invalid("empty route"))?.expert)
        .map_err(|_| invalid("expert identifier overflow"))?;
    metadata_budget(deadline, probe_timeout)?;
    *selection = SelectionStats {
        candidates: candidates.len() as u64,
        ..SelectionStats::default()
    };
    let ordered = prepare_candidates(candidates, peers, unix_now()?, selection);
    for candidate in ordered {
        let timeout = metadata_budget(deadline, probe_timeout)?;
        if candidate.binding.expires_at <= unix_now()? {
            selection.expired += 1;
            continue;
        }
        let key = HealthKey {
            tls_id: candidate.binding.tls_id,
            address: candidate.binding.address,
            model_id: peer.advertisement().model_id,
            first_expert,
        };
        if health.cooling(&key, Instant::now()) {
            selection.cooldown_skips += 1;
            tracing::debug!(peer = %candidate.binding.node_id, address = %candidate.binding.address,
                expert = first_expert, "replica Describe skipped during cooldown");
            continue;
        }
        selection.probe_attempts += 1;
        let probe_started = Instant::now();
        let described = peer.describe_with(candidate.transport, candidate.binding.address, timeout);
        let probe_us = probe_started.elapsed().as_secs_f64() * 1e6;
        selection.probe_us += probe_us;
        let advertisement = match described {
            Ok(advertisement) => advertisement,
            Err(error) => {
                selection.probe_failures += 1;
                let cooldown_cached = describe_transport_failure(&error);
                tracing::warn!(peer = %candidate.binding.node_id, address = %candidate.binding.address,
                    %error, probe_us, cooldown_cached, "replica Describe failed");
                if cooldown_cached {
                    health.failed(key, Instant::now());
                }
                continue;
            }
        };
        health.succeeded(&key);
        metadata_budget(deadline, probe_timeout)?;
        if !compatible(peer, &advertisement, first_expert) {
            selection.incompatible += 1;
            continue;
        }
        if candidate.binding.expires_at <= unix_now()? {
            selection.expired += 1;
            continue;
        }
        selection.selection_us = started.elapsed().as_secs_f64() * 1e6;
        return Ok(PreparedReplica {
            provider: candidate.binding.clone(),
            advertisement,
        });
    }
    selection.selection_us = started.elapsed().as_secs_f64() * 1e6;
    metadata_budget(deadline, probe_timeout)?;
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "no live provider matches explicit TLS trust and compatible expert metadata",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_discovery::identity::NodeIdentity;
    use mesh_engine::Config;

    fn certificate() -> (Vec<u8>, Vec<u8>) {
        let key = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        (
            params.self_signed(&key).unwrap().der().to_vec(),
            key.serialize_der(),
        )
    }

    fn pool() -> TlsPeerSet {
        let (local, key) = certificate();
        let (a, _) = certificate();
        let (b, _) = certificate();
        TlsPeerSet::from_der(local, key, vec![a, b]).unwrap()
    }

    fn binding(tls_id: [u8; 32], port: u16, expires_at: u64) -> Binding {
        Binding {
            node_id: NodeIdentity::generate().peer_id(),
            tls_id,
            address: SocketAddr::from(([127, 0, 0, 1], port)),
            issued_at: expires_at.saturating_sub(100),
            expires_at,
        }
    }

    fn peer() -> Peer {
        Peer::new(Config {
            experts: 2,
            top_k: 2,
            input_size: 4,
            hidden_size: 4,
            ..Config::default()
        })
        .unwrap()
    }

    fn health_key() -> HealthKey {
        HealthKey {
            tls_id: [1; 32],
            address: "127.0.0.1:1000".parse().unwrap(),
            model_id: [2; 32],
            first_expert: 3,
        }
    }

    #[test]
    fn prepared_execution_rechecks_lease_and_trust_before_network_io() {
        let peer = peer();
        let trust = pool();
        let id = trust.iter().next().unwrap().trusted_id();
        let now = unix_now().unwrap();
        for (tls_id, expiry) in [(id, now), ([99; 32], now + 100)] {
            let prepared = PreparedReplica {
                provider: binding(tls_id, 9, expiry),
                advertisement: peer.advertisement().clone(),
            };
            assert!(
                matches!(prepared.execute(&peer, &trust, &peer.model().input(), Duration::from_secs(1)),
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
            );
        }
    }

    #[test]
    fn health_cooldown_expires_at_exact_boundary_without_sleep() {
        let mut health = ReplicaHealth::default();
        let now = Instant::now();
        let key = health_key();
        assert!(!health.cooling(&key, now));
        health.failed(key, now);
        assert!(health.cooling(&key, now + FAILURE_COOLDOWN - Duration::from_nanos(1)));
        assert_eq!(health.len(), 1);
        assert!(!health.cooling(&key, now + FAILURE_COOLDOWN));
        assert!(health.is_empty());
        // A new failed probe after readmission starts a fresh finite cooldown.
        health.failed(key, now + FAILURE_COOLDOWN);
        assert!(health.cooling(&key, now + FAILURE_COOLDOWN + Duration::from_secs(1)));
        assert!(!health.cooling(&key, now + FAILURE_COOLDOWN * 2));
    }

    #[test]
    fn health_isolates_certificate_endpoint_model_and_first_expert() {
        let now = Instant::now();
        let key = health_key();
        let mut health = ReplicaHealth::default();
        health.failed(key, now);
        let mut variants = [key; 4];
        variants[0].tls_id[0] ^= 1;
        variants[1].address.set_port(1001);
        variants[2].model_id[0] ^= 1;
        variants[3].first_expert += 1;
        for variant in variants {
            assert!(!health.cooling(&variant, now));
        }
        assert!(health.cooling(&key, now));
        assert_eq!(health.len(), 1);
    }

    #[test]
    fn health_success_removes_only_its_record_and_failure_refreshes_it() {
        let now = Instant::now();
        let key = health_key();
        let mut other = key;
        other.first_expert += 1;
        let mut health = ReplicaHealth::default();
        health.failed(key, now);
        health.failed(other, now);
        health.failed(key, now + Duration::from_secs(5));
        health.failed(other, now + Duration::from_secs(7));
        assert_eq!(health.len(), 2);
        assert!(health.cooling(&key, now + Duration::from_secs(10)));
        health.succeeded(&key);
        assert!(!health.cooling(&key, now + Duration::from_secs(10)));
        assert!(health.cooling(&other, now + Duration::from_secs(10)));
        assert_eq!(health.len(), 1);
    }

    #[test]
    fn health_capacity_evicts_oldest_failure_with_deterministic_ties() {
        let now = Instant::now();
        let mut health = ReplicaHealth::default();
        let key = health_key();
        for id in 0..MAX_HEALTH_ENTRIES {
            health.failed(
                HealthKey {
                    first_expert: id as u32,
                    ..key
                },
                now,
            );
        }
        assert_eq!(health.len(), 64);
        let refreshed = HealthKey {
            first_expert: 0,
            ..key
        };
        health.failed(refreshed, now + Duration::from_secs(1));
        health.failed(
            HealthKey {
                first_expert: 64,
                ..key
            },
            now + Duration::from_secs(1),
        );
        assert_eq!(health.len(), 64);
        assert!(health.cooling(&refreshed, now + Duration::from_secs(1)));
        // Equal timestamps use insertion order, so expert1 is the oldest now.
        assert!(!health.cooling(
            &HealthKey {
                first_expert: 1,
                ..key
            },
            now + Duration::from_secs(1)
        ));
        assert!(health.cooling(
            &HealthKey {
                first_expert: 2,
                ..key
            },
            now + Duration::from_secs(1)
        ));
        health.failed(
            HealthKey {
                first_expert: 65,
                ..key
            },
            now + Duration::from_secs(11),
        );
        assert_eq!(
            health.len(),
            1,
            "new failures prune expired records before eviction"
        );
    }

    #[test]
    fn health_ignores_protocol_authentication_and_metadata_errors() {
        for kind in [
            io::ErrorKind::InvalidData,
            io::ErrorKind::InvalidInput,
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::NotFound,
            io::ErrorKind::Other,
        ] {
            assert!(
                !describe_transport_failure(&io::Error::from(kind)),
                "{kind:?}"
            );
        }
        for kind in [
            io::ErrorKind::ConnectionRefused,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::TimedOut,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::UnexpectedEof,
        ] {
            assert!(
                describe_transport_failure(&io::Error::from(kind)),
                "{kind:?}"
            );
        }
    }

    #[test]
    fn trust_expiry_and_endpoint_filters_precede_even_expired_health_records() {
        let peer = peer();
        let pool = pool();
        let now = unix_now().unwrap();
        let id = pool.iter().next().unwrap().trusted_id();
        let mut bad_endpoint = binding(id, 1000, now + 100);
        bad_endpoint.address = "192.0.2.1:1000".parse().unwrap();
        let input = peer.model().input();
        let first_expert = peer.model().routes(&input).unwrap()[0].expert as u32;
        for candidate in [
            binding([99; 32], 1000, now + 100),
            binding(id, 1000, now),
            bad_endpoint,
        ] {
            let mut health = ReplicaHealth::default();
            health.failed(
                HealthKey {
                    tls_id: candidate.tls_id,
                    address: candidate.address,
                    model_id: peer.advertisement().model_id,
                    first_expert,
                },
                Instant::now() - Duration::from_secs(20),
            );
            let result = infer_replicated_with_health(
                &peer,
                &pool,
                std::slice::from_ref(&candidate),
                &input,
                Duration::from_secs(1),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(2),
                &mut health,
            );
            assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::NotFound));
            // Consulting health would lazily remove this expired record. All
            // security filters must reject the binding before that consultation.
            assert_eq!(health.len(), 1);
        }
    }

    #[test]
    fn selection_order_follows_trust_flags_then_original_bindings() {
        let pool = pool();
        let ids: Vec<_> = pool.iter().map(TlsTransport::trusted_id).collect();
        let candidates = [
            binding(ids[1], 101, 200),
            binding(ids[0], 102, 200),
            binding(ids[1], 103, 200),
            binding(ids[0], 104, 200),
        ];
        let mut stats = SelectionStats::default();
        let ordered = prepare_candidates(&candidates, &pool, 100, &mut stats);
        assert_eq!(
            ordered
                .iter()
                .map(|c| c.binding.address.port())
                .collect::<Vec<_>>(),
            vec![102, 104, 101, 103]
        );
        assert_eq!(stats, SelectionStats::default());
    }

    #[test]
    fn untrusted_expired_and_invalid_endpoints_are_filtered_without_probing() {
        let pool = pool();
        let id = pool.iter().next().unwrap().trusted_id();
        let mut invalid_endpoint = binding(id, 100, 200);
        invalid_endpoint.address = "192.0.2.1:100".parse().unwrap();
        let candidates = [
            binding([99; 32], 100, 200),
            binding(id, 101, 100),
            invalid_endpoint,
            binding(id, 102, 200),
        ];
        let mut stats = SelectionStats::default();
        assert_eq!(
            prepare_candidates(&candidates, &pool, 100, &mut stats).len(),
            1
        );
        assert_eq!(
            (
                stats.untrusted,
                stats.expired,
                stats.invalid_endpoints,
                stats.probe_attempts
            ),
            (1, 1, 1, 0)
        );
    }

    #[test]
    fn deduplication_uses_both_endpoint_and_certificate() {
        let pool = pool();
        let ids: Vec<_> = pool.iter().map(TlsTransport::trusted_id).collect();
        let candidates = [
            binding(ids[0], 100, 200),
            binding(ids[0], 100, 200),
            binding(ids[1], 100, 200),
            binding(ids[0], 101, 200),
        ];
        let mut stats = SelectionStats::default();
        assert_eq!(
            prepare_candidates(&candidates, &pool, 100, &mut stats).len(),
            3
        );
        assert_eq!(stats.duplicate_endpoints, 1);
    }

    #[test]
    fn duplicate_keeps_freshest_lease_without_changing_endpoint_priority() {
        let pool = pool();
        let ids: Vec<_> = pool.iter().map(TlsTransport::trusted_id).collect();
        let candidates = [
            binding(ids[0], 100, 300),
            binding(ids[1], 101, 101),
            binding(ids[1], 102, 300),
            binding(ids[1], 101, 250),
        ];
        let mut stats = SelectionStats::default();
        let ordered = prepare_candidates(&candidates, &pool, 100, &mut stats);
        assert_eq!(
            ordered
                .iter()
                .map(|c| c.binding.address.port())
                .collect::<Vec<_>>(),
            vec![100, 101, 102]
        );
        assert_eq!(stats.duplicate_endpoints, 1);
        assert_eq!(ordered[1].original_order, 1);
        assert_eq!(ordered[1].binding, &candidates[3]);
        // Simulate time spent probing the first endpoint, without sleeping.
        assert!(candidates[1].expires_at <= 102);
        assert!(ordered[1].binding.expires_at > 102);
        let mut reversed_freshness = candidates.clone();
        reversed_freshness.swap(1, 3);
        let reversed = prepare_candidates(
            &reversed_freshness,
            &pool,
            100,
            &mut SelectionStats::default(),
        );
        assert_eq!(reversed[1].binding.expires_at, 250);
        assert_eq!(reversed[1].original_order, 1);
    }

    #[test]
    fn candidate_cap_invalid_input_timeout_and_elapsed_deadline_fail_before_io() {
        let peer = peer();
        let pool = pool();
        let id = pool.iter().next().unwrap().trusted_id();
        let candidate = binding(id, 9, unix_now().unwrap() + 100);
        let input = peer.model().input();
        let infer = |candidates: &[Binding], input: &[f32], probe, execution, deadline| {
            infer_replicated(&peer, &pool, candidates, input, probe, execution, deadline)
        };
        assert!(
            infer(
                &vec![candidate.clone(); 5],
                &input,
                Duration::from_secs(1),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(1)
            )
            .is_err()
        );
        assert!(
            infer(
                std::slice::from_ref(&candidate),
                &[f32::NAN; 4],
                Duration::from_secs(1),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(1)
            )
            .is_err()
        );
        assert!(
            infer(
                std::slice::from_ref(&candidate),
                &[0.],
                Duration::from_secs(1),
                Duration::from_secs(1),
                Instant::now() + Duration::from_secs(1)
            )
            .is_err()
        );
        for (probe, execution) in [
            (Duration::ZERO, Duration::from_secs(1)),
            (Duration::from_secs(3), Duration::from_secs(1)),
            (Duration::from_secs(1), Duration::ZERO),
            (Duration::from_secs(1), Duration::from_secs(61)),
        ] {
            assert!(
                infer(
                    std::slice::from_ref(&candidate),
                    &input,
                    probe,
                    execution,
                    Instant::now() + Duration::from_secs(1)
                )
                .is_err()
            );
        }
        assert!(
            matches!(infer(std::slice::from_ref(&candidate), &input, Duration::from_secs(1), Duration::from_secs(1), Instant::now()), Err(error) if error.kind() == io::ErrorKind::TimedOut)
        );
    }

    #[test]
    fn compatibility_requires_all_model_metadata_and_first_route() {
        let peer = peer();
        let first = peer.model().routes(&peer.model().input()).unwrap()[0].expert as u32;
        let baseline = peer.advertisement().clone();
        assert!(compatible(&peer, &baseline, first));
        for field in 0..6 {
            let mut altered = baseline.clone();
            match field {
                0 => altered.model_id[0] ^= 1,
                1 => altered.input_size += 1,
                2 => altered.hidden_size += 1,
                3 => altered.total_experts += 1,
                4 => altered.top_k = 1,
                _ => altered.experts.retain(|id| *id != first),
            }
            assert!(!compatible(&peer, &altered, first));
        }
    }
}
