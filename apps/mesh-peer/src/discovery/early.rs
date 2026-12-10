//! Experimental bounded discovery/Describe overlap. No Execute runs here.
#[cfg(test)]
mod interleaving;
use super::{BindingTiming, LookupPhases};
use mesh_discovery::{ExpertKey, identity::Binding, node::DiscoveryNode};
use mesh_peer::{
    Peer,
    replica::{PreparedReplica, ReplicaHealth, SelectionStats, prepare_replicated},
    tls::TlsPeerSet,
};
use std::{
    io,
    sync::Arc,
    time::{Duration, Instant},
};

pub(super) struct EarlyLookup {
    pub claims: Vec<Binding>,
    pub prepared: PreparedReplica,
    pub selection: SelectionStats,
    pub phases: LookupPhases,
    pub binding_failures: u64,
    pub truncated: bool,
}

type MetadataResult = (io::Result<PreparedReplica>, ReplicaHealth, SelectionStats);

async fn wait_metadata(
    node: &mut DiscoveryNode,
    worker: tokio::task::JoinHandle<MetadataResult>,
    deadline: Instant,
) -> io::Result<(MetadataResult, u32)> {
    let mut drive_error = None;
    let initial_seen = node.last_provider_lookup().providers_seen;
    let mut seen = initial_seen;
    while !worker.is_finished() && Instant::now() < deadline {
        if let Err(error) = node
            .drive_for(
                Duration::from_millis(10).min(deadline.saturating_duration_since(Instant::now())),
            )
            .await
        {
            drive_error = Some(error);
            break;
        }
        let current = node.last_provider_lookup().providers_seen;
        if current > seen {
            tracing::debug!(
                providers_seen = current,
                new_providers = current - seen,
                "metadata discovery progressed"
            );
            seen = current;
        }
    }
    // Always drain the single bounded metadata worker, even after deadline.
    let result = worker.await.map_err(io::Error::other)?;
    if let Some(error) = drive_error {
        return Err(error);
    }
    Ok((result, seen.saturating_sub(initial_seen)))
}

fn merge(total: &mut SelectionStats, part: SelectionStats) {
    total.candidates += part.candidates;
    total.untrusted += part.untrusted;
    total.expired += part.expired;
    total.invalid_endpoints += part.invalid_endpoints;
    total.duplicate_endpoints += part.duplicate_endpoints;
    total.probe_attempts += part.probe_attempts;
    total.probe_failures += part.probe_failures;
    total.incompatible += part.incompatible;
    total.cooldown_skips += part.cooldown_skips;
    total.probe_us += part.probe_us;
    total.selection_us += part.selection_us;
}

pub(super) async fn select(
    node: &mut DiscoveryNode,
    key: ExpertKey,
    peer: Arc<Peer>,
    trust: Arc<TlsPeerSet>,
    deadline: Instant,
    health: &mut ReplicaHealth,
    setup_us: f64,
) -> io::Result<EarlyLookup> {
    node.start_provider_lookup(key)?;
    let mut phases = LookupPhases {
        setup_us,
        overlapped: true,
        ..LookupPhases::default()
    };
    let mut claims = Vec::new();
    let mut binding_failures = 0;
    let mut selection = SelectionStats::default();
    let mut discovery_error = None;
    let result = async {
        loop {
            if Instant::now() >= deadline {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "early discovery deadline"));
            }
            let (candidates, finished) = match node.take_provider_candidates() {
                Ok(batch) => (batch.providers, batch.finished),
                Err(error) => { discovery_error = Some(error); (vec![], true) }
            };
            let mut fresh = Vec::new();
            for candidate in candidates {
                if Instant::now() >= deadline { break; }
                let started = Instant::now();
                let binding = node.binding(candidate, deadline.min(started + Duration::from_secs(2))).await;
                let elapsed_us = started.elapsed().as_secs_f64() * 1e6;
                phases.bindings_us += elapsed_us;
                phases.bindings.push(BindingTiming { elapsed_us, success: binding.is_ok() });
                match binding {
                    Ok(binding) => { claims.push(binding.clone()); fresh.push(binding); }
                    Err(error) => { binding_failures += 1;
                        tracing::warn!(%candidate, %error, elapsed_us, "early provider descriptor unavailable"); }
                }
            }
            if !fresh.is_empty() {
                let worker_peer = peer.clone();
                let worker_trust = trust.clone();
                let input = peer.model().input();
                let mut worker_health = std::mem::take(health);
                let metadata_started = Instant::now();
                let worker = tokio::task::spawn_blocking(move || {
                    let mut stats = SelectionStats::default();
                    let prepared = prepare_replicated(&worker_peer, &worker_trust, &fresh,
                        &input, Duration::from_secs(2), deadline, &mut worker_health, &mut stats);
                    (prepared, worker_health, stats)
                });
                let waited = wait_metadata(node, worker, deadline).await;
                phases.metadata_us += metadata_started.elapsed().as_secs_f64() * 1e6;
                let ((prepared, returned_health, stats), arrivals) = waited?;
                phases.providers_during_metadata += arrivals;
                *health = returned_health;
                merge(&mut selection, stats);
                phases.metadata_rounds += 1;
                if Instant::now() >= deadline {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "early selection deadline"));
                }
                match prepared {
                    Ok(prepared) => return Ok(prepared),
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {},
                    Err(error) => return Err(error),
                }
                // Even if the previous snapshot was finished, queued arrivals
                // may have accumulated while binding/Describe drove the swarm.
                continue;
            }
            if finished {
                return Err(discovery_error.take().unwrap_or_else(|| io::Error::new(
                    io::ErrorKind::NotFound, "no live provider matches explicit TLS trust and compatible expert metadata")));
            }
            node.drive_for(Duration::from_millis(10)
                .min(deadline.saturating_duration_since(Instant::now()))).await?;
        }
    }.await;
    node.finish_provider_lookup();
    phases.provider = node.last_provider_lookup();
    phases.providers_us = phases.provider.elapsed.as_secs_f64() * 1e6;
    let truncated = phases.bindings.len() < phases.provider.providers_seen as usize;
    match result {
        Ok(prepared) => Ok(EarlyLookup {
            claims,
            prepared,
            selection,
            phases,
            binding_failures,
            truncated,
        }),
        Err(error) => {
            tracing::warn!(%error, phases = %phases.json(), probes = selection.probe_attempts,
                failures = selection.probe_failures, "early discovery/selection failed");
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_discovery::{identity::NodeIdentity, unix_now};
    use mesh_engine::Config;
    use std::{
        io::Read,
        net::TcpListener,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
    };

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

    #[tokio::test(flavor = "current_thread")]
    async fn expired_pipeline_deadline_still_drains_stalled_describe_worker() {
        let (local, key) = certificate();
        let (remote, _) = certificate();
        let trust = Arc::new(TlsPeerSet::from_der(local, key, vec![remote]).unwrap());
        let peer = Arc::new(
            Peer::new(Config {
                experts: 2,
                top_k: 2,
                input_size: 4,
                hidden_size: 4,
                ..Config::default()
            })
            .unwrap()
            .authenticated(trust.server_transport()),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let server = std::thread::spawn(move || {
            let until = Instant::now() + Duration::from_secs(2);
            let mut socket = loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < until);
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(error) => panic!("accept: {error}"),
                }
            };
            socket.set_nonblocking(false).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            socket.read_exact(&mut [0]).unwrap(); // TLS client hello, then stall.
            started_tx.send(()).unwrap();
            let _ = release_rx.recv_timeout(Duration::from_secs(2));
        });
        let now = unix_now().unwrap();
        let binding = Binding {
            node_id: NodeIdentity::generate().peer_id(),
            tls_id: trust.iter().next().unwrap().trusted_id(),
            address,
            issued_at: now,
            expires_at: now + 100,
        };
        let done = Arc::new(AtomicBool::new(false));
        let worker_done = done.clone();
        let worker = tokio::task::spawn_blocking(move || {
            let mut health = ReplicaHealth::default();
            let mut stats = SelectionStats::default();
            let prepared = prepare_replicated(
                &peer,
                &trust,
                &[binding],
                &peer.model().input(),
                Duration::from_millis(200),
                Instant::now() + Duration::from_millis(200),
                &mut health,
                &mut stats,
            );
            worker_done.store(true, Ordering::Release);
            (prepared, health, stats)
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let key = ExpertKey([1; 32]);
        let mut node = DiscoveryNode::new(
            &NodeIdentity::generate(),
            vec![key],
            Duration::from_secs(10),
        )
        .unwrap();
        node.start_provider_lookup(key).unwrap();
        let ((prepared, _, stats), arrivals) = wait_metadata(&mut node, worker, Instant::now())
            .await
            .unwrap();
        assert!(
            done.load(Ordering::Acquire),
            "worker must be drained, never detached"
        );
        assert!(matches!(prepared, Err(error) if error.kind() == io::ErrorKind::TimedOut));
        assert_eq!(stats.probe_attempts, 1);
        assert_eq!(arrivals, 0);
        node.finish_provider_lookup();
        assert!(node.last_provider_lookup().cancelled);
        release_tx.send(()).unwrap();
        server.join().unwrap();
    }
}
