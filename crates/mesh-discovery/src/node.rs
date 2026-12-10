use crate::{
    ExpertKey, binding_key,
    identity::{Binding, NodeIdentity},
    policy,
    store::BoundedStore,
    unix_now,
};
use futures::StreamExt;
use libp2p::{
    Multiaddr, PeerId, StreamProtocol, Swarm, Transport, connection_limits,
    core::{muxing::StreamMuxerBox, upgrade},
    identify,
    kad::{self, store::RecordStore},
    swarm::{NetworkBehaviour, SwarmEvent},
};
use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    io,
    num::NonZeroUsize,
    time::{Duration, Instant},
};
const MAX_KNOWN_PEERS: usize = 32;
const MAX_PEER_ADDRESSES: usize = 2;
#[derive(NetworkBehaviour)]
struct Behaviour {
    kad: kad::Behaviour<BoundedStore>,
    identify: identify::Behaviour,
    limits: connection_limits::Behaviour,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub queries: u64,
    pub query_errors: u64,
    pub publications: u64,
    pub rejected_records: u64,
    pub connections: u64,
}
/// Bounded diagnostic snapshot of the most recent provider lookup. Request
/// counts come from Kademlia, not socket bytes or peer contribution receipts.
#[derive(Clone, Copy, Default, Debug)]
pub struct ProviderLookupStats {
    pub elapsed: Duration,
    pub first_provider: Option<Duration>,
    pub requests: u32,
    pub successes: u32,
    pub failures: u32,
    pub pending: u32,
    pub terminal_event: bool,
    pub provider_cap: bool,
    pub failed: bool,
    pub cancelled: bool,
    pub providers_seen: u32,
}
#[derive(Debug)]
pub struct ProviderBatch {
    pub providers: Vec<PeerId>,
    pub finished: bool,
}
struct ProviderQuery {
    id: kad::QueryId,
    started: Instant,
    seen: BTreeSet<PeerId>,
    queued: VecDeque<PeerId>,
    finished: bool,
    error: Option<(io::ErrorKind, String)>,
}
impl ProviderLookupStats {
    fn snapshot(&mut self, stats: &kad::QueryStats) {
        self.requests = stats.num_requests();
        self.successes = stats.num_successes();
        self.failures = stats.num_failures();
        self.pending = stats.num_pending();
    }
}
pub struct DiscoveryNode {
    swarm: Swarm<Behaviour>,
    catalog: HashSet<ExpertKey>,
    known: HashMap<PeerId, Vec<Multiaddr>>,
    pending: HashSet<kad::QueryId>,
    listen: Option<Multiaddr>,
    stats: Stats,
    provider_lookup: ProviderLookupStats,
    active_provider: Option<ProviderQuery>,
}
impl DiscoveryNode {
    pub fn new(
        identity: &NodeIdentity,
        catalog: Vec<ExpertKey>,
        ttl: Duration,
    ) -> io::Result<Self> {
        if tokio::runtime::Handle::try_current().is_err() {
            return Err(crate::invalid("discovery requires an active Tokio runtime"));
        }
        let peer = identity.peer_id();
        let key = identity.keypair();
        let store = BoundedStore::new(peer, &catalog, ttl)?;
        let mut yamux = libp2p::yamux::Config::default();
        // Up to 64 queries with parallelism 2, plus Identify and inbound work.
        // This is a transport ceiling, not concurrent inference admission.
        yamux.set_max_num_streams(256);
        let transport =
            libp2p::tcp::tokio::Transport::new(libp2p::tcp::Config::default().nodelay(true))
                .upgrade(upgrade::Version::V1Lazy)
                .authenticate(libp2p::noise::Config::new(&key).map_err(io::Error::other)?)
                .multiplex(yamux)
                .timeout(Duration::from_secs(3))
                .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));
        let transport = policy::Loopback(transport).boxed();
        let mut config = kad::Config::new(StreamProtocol::new("/mesh-moe/kad/1"));
        config
            .set_query_timeout(Duration::from_secs(3))
            .set_substreams_timeout(Duration::from_secs(3))
            .set_replication_factor(NonZeroUsize::new(4).unwrap())
            .set_parallelism(NonZeroUsize::new(2).unwrap())
            .set_record_filtering(kad::StoreInserts::FilterBoth)
            .set_provider_record_ttl(Some(ttl))
            .set_provider_publication_interval(None)
            .set_record_ttl(Some(ttl))
            .set_publication_interval(None)
            .set_replication_interval(None)
            .set_max_packet_size(8192)
            .set_periodic_bootstrap_interval(None)
            .set_kbucket_inserts(kad::BucketInserts::Manual)
            .set_kbucket_size(NonZeroUsize::new(8).unwrap());
        let mut kad = kad::Behaviour::with_config(peer, store, config);
        kad.set_mode(Some(kad::Mode::Server));
        let limits = connection_limits::ConnectionLimits::default()
            .with_max_pending_incoming(Some(8))
            .with_max_pending_outgoing(Some(8))
            .with_max_established(Some(32))
            .with_max_established_per_peer(Some(2));
        let behaviour = Behaviour {
            kad,
            identify: identify::Behaviour::new(
                identify::Config::new("/mesh-moe/discovery/1".into(), key.public())
                    .with_cache_size(32),
            ),
            limits: connection_limits::Behaviour::new(limits),
        };
        let swarm = Swarm::new(
            transport,
            behaviour,
            peer,
            libp2p::swarm::Config::with_tokio_executor()
                .with_idle_connection_timeout(Duration::from_secs(30))
                .with_max_negotiating_inbound_streams(8)
                .with_per_connection_event_buffer_size(8),
        );
        let mut node = Self {
            swarm,
            catalog: catalog.into_iter().collect(),
            known: HashMap::new(),
            pending: HashSet::new(),
            listen: None,
            stats: Stats::default(),
            provider_lookup: ProviderLookupStats::default(),
            active_provider: None,
        };
        node.swarm
            .listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap())
            .map_err(io::Error::other)?;
        Ok(node)
    }
    pub fn peer_id(&self) -> PeerId {
        *self.swarm.local_peer_id()
    }
    pub fn last_provider_lookup(&self) -> ProviderLookupStats {
        let mut report = self.provider_lookup;
        if let Some(active) = &self.active_provider
            && !active.finished
        {
            report.elapsed = active.started.elapsed();
        }
        report
    }
    pub fn stats(&mut self) -> Stats {
        self.stats.rejected_records = self.swarm.behaviour_mut().kad.store_mut().rejected;
        self.stats
    }
    pub async fn ready(&mut self) -> io::Result<Multiaddr> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while self.listen.is_none() {
            self.next(deadline).await?;
        }
        Ok(self
            .listen
            .clone()
            .unwrap()
            .with(libp2p::multiaddr::Protocol::P2p(self.peer_id())))
    }
    pub fn add_bootstrap(&mut self, address: Multiaddr) -> io::Result<()> {
        let (peer, base) = policy::bootstrap(&address)?;
        self.remember(peer, base)?;
        self.swarm.dial(address).map_err(io::Error::other)
    }
    fn remember(&mut self, peer: PeerId, address: Multiaddr) -> io::Result<()> {
        if !policy::allowed(&address, false)
            || (self.known.len() >= MAX_KNOWN_PEERS && !self.known.contains_key(&peer))
        {
            return Err(crate::invalid("discovery address/peer budget"));
        }
        // Kademlia stores fully qualified addresses. Treat base and /p2p forms
        // as one endpoint, and reject a suffix belonging to another identity.
        let address = address
            .with_p2p(peer)
            .map_err(|_| crate::invalid("discovery address identity mismatch"))?;
        let addresses = self.known.entry(peer).or_default();
        if !addresses.contains(&address) {
            if addresses.len() >= MAX_PEER_ADDRESSES {
                return Err(crate::invalid("discovery per-peer address budget"));
            }
            addresses.push(address.clone());
            self.swarm.behaviour_mut().kad.add_address(&peer, address);
        }
        Ok(())
    }
    /// Manual bucket insertion does not prevent Kademlia from appending a new
    /// dial address to an existing peer after a successful query connection.
    /// Reconcile every RoutingUpdated snapshot with our cumulative policy.
    /// Query-local addresses are transient and separately limited by packet,
    /// query-count and timeout settings; this is not a global RSS bound.
    fn prune_routing(&mut self, peer: PeerId, addresses: impl IntoIterator<Item = Multiaddr>) {
        for address in addresses {
            if self.remember(peer, address.clone()).is_err() {
                self.swarm
                    .behaviour_mut()
                    .kad
                    .remove_address(&peer, &address);
            }
        }
    }
    pub fn publish(&mut self, binding: Vec<u8>, keys: &[ExpertKey]) -> io::Result<()> {
        let claim = Binding::verify(&binding, self.peer_id(), unix_now()?)?;
        if !claim.address.ip().is_loopback()
            || keys.is_empty()
            || keys.len() > 32
            || keys.iter().any(|k| !self.catalog.contains(k))
        {
            return Err(crate::invalid("invalid provider publication"));
        }
        if self.swarm.behaviour().kad.iter_queries().count() + keys.len() + 1 > 64 {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "discovery query budget",
            ));
        }
        let mut record = kad::Record::new(binding_key(self.peer_id()), binding);
        record.publisher = Some(self.peer_id());
        let query = self
            .swarm
            .behaviour_mut()
            .kad
            .put_record(record, kad::Quorum::One)
            .map_err(io::Error::other)?;
        self.pending.insert(query);
        self.stats.queries += 1;
        for key in keys {
            let id = self
                .swarm
                .behaviour_mut()
                .kad
                .start_providing(key.record_key())
                .map_err(io::Error::other)?;
            self.pending.insert(id);
            self.stats.queries += 1;
        }
        Ok(())
    }
    pub async fn drive_for(&mut self, duration: Duration) -> io::Result<()> {
        let end = Instant::now() + duration;
        loop {
            match self.next(end).await {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::TimedOut => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }
    /// Only one incremental provider lookup may be active, including a completed
    /// lookup whose result has not yet been explicitly finished by the caller.
    pub fn start_provider_lookup(&mut self, key: ExpertKey) -> io::Result<()> {
        if self.active_provider.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "provider lookup already active",
            ));
        }
        self.provider_lookup = ProviderLookupStats::default();
        if !self.catalog.contains(&key) {
            return Err(crate::invalid("expert key not in catalog"));
        }
        self.admit_query()?;
        let id = self
            .swarm
            .behaviour_mut()
            .kad
            .get_providers(key.record_key());
        self.stats.queries += 1;
        self.pending.insert(id);
        self.active_provider = Some(ProviderQuery {
            id,
            started: Instant::now(),
            seen: BTreeSet::new(),
            queued: VecDeque::new(),
            finished: false,
            error: None,
        });
        Ok(())
    }
    /// Drain already observed candidates without polling the network. Arrivals
    /// captured while binding()/drive_for() poll the swarm remain queued here.
    /// Buffered hints are delivered before a retained terminal error, allowing
    /// an early candidate to finish validation even if discovery subsequently
    /// fails. Such a batch has finished=true; the following take returns the
    /// error repeatedly until explicit finish. A terminal batch therefore does
    /// not imply query success; last_provider_lookup().failed distinguishes it.
    pub fn take_provider_candidates(&mut self) -> io::Result<ProviderBatch> {
        let active = self
            .active_provider
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no active provider lookup"))?;
        if active.queued.is_empty()
            && let Some((kind, message)) = &active.error
        {
            return Err(io::Error::new(*kind, message.clone()));
        }
        Ok(ProviderBatch {
            providers: active.queued.drain(..).collect(),
            finished: active.finished,
        })
    }
    /// Idempotently release the lookup slot and cancel any remaining query. The
    /// final diagnostic snapshot survives, including early cancellation status.
    pub fn finish_provider_lookup(&mut self) {
        let Some(active) = self.active_provider.take() else {
            return;
        };
        if !active.finished {
            if let Some(query) = self.swarm.behaviour().kad.query(&active.id) {
                self.provider_lookup.snapshot(query.stats());
            }
            self.provider_lookup.elapsed = active.started.elapsed();
            self.provider_lookup.cancelled = true;
        }
        self.finish(active.id);
    }
    pub async fn find_providers(
        &mut self,
        key: ExpertKey,
        deadline: Instant,
    ) -> io::Result<Vec<PeerId>> {
        self.start_provider_lookup(key)?;
        let mut providers = BTreeSet::new();
        let result = async {
            loop {
                let batch = self.take_provider_candidates()?;
                providers.extend(batch.providers);
                if batch.finished {
                    // Incremental callers may use buffered hints despite a
                    // terminal error; the full-search compatibility API must
                    // still propagate that error after collecting the hints.
                    self.take_provider_candidates()?;
                    return Ok(providers.into_iter().collect());
                }
                self.next(deadline).await?;
            }
        }
        .await;
        if result.is_err() && !self.provider_lookup.failed {
            self.provider_lookup.failed = true;
            self.stats.query_errors += 1;
        }
        self.finish_provider_lookup();
        result
    }
    fn capture_provider_progress(
        &mut self,
        id: kad::QueryId,
        result: &kad::QueryResult,
        last: bool,
        stats: &kad::QueryStats,
    ) {
        let Some(active) = self.active_provider.as_mut() else {
            return;
        };
        if active.id != id || active.finished {
            return;
        }
        self.provider_lookup.snapshot(stats);
        self.provider_lookup.terminal_event = last;
        match result {
            kad::QueryResult::GetProviders(Ok(kad::GetProvidersOk::FoundProviders {
                providers,
                ..
            })) => {
                // Stable ordering inside each event; retain at most four distinct
                // identities in total, even if the caller drains between events.
                let ordered: BTreeSet<_> = providers.iter().copied().collect();
                for provider in ordered {
                    if active.seen.len() == 4 {
                        break;
                    }
                    if active.seen.insert(provider) {
                        active.queued.push_back(provider);
                    }
                }
                if !active.seen.is_empty() && self.provider_lookup.first_provider.is_none() {
                    self.provider_lookup.first_provider = Some(active.started.elapsed());
                }
                self.provider_lookup.providers_seen = active.seen.len() as u32;
                self.provider_lookup.provider_cap = active.seen.len() == 4;
            }
            kad::QueryResult::GetProviders(Err(error)) => {
                active.error = Some((io::ErrorKind::TimedOut, error.to_string()));
                self.provider_lookup.failed = true;
                self.stats.query_errors += 1;
            }
            _ => {}
        }
        if last || self.provider_lookup.provider_cap || active.error.is_some() {
            active.finished = true;
            self.provider_lookup.elapsed = active.started.elapsed();
            self.finish(id);
        }
    }
    pub async fn binding(&mut self, peer: PeerId, deadline: Instant) -> io::Result<Binding> {
        self.admit_query()?;
        let key = binding_key(peer);
        let id = self.swarm.behaviour_mut().kad.get_record(key.clone());
        self.pending.insert(id);
        self.stats.queries += 1;
        let result = async {
            loop {
                let event = self.next(deadline).await?;
                if let SwarmEvent::Behaviour(BehaviourEvent::Kad(
                    kad::Event::OutboundQueryProgressed {
                        id: current,
                        result,
                        step,
                        ..
                    },
                )) = event
                    && current == id
                {
                    match result {
                        kad::QueryResult::GetRecord(Ok(kad::GetRecordOk::FoundRecord(record))) => {
                            if record.record.key == key {
                                let claim =
                                    Binding::verify(&record.record.value, peer, unix_now()?)?;
                                if claim.address.ip().is_loopback() {
                                    return Ok(claim);
                                }
                                return Err(crate::invalid("non-loopback inference claim"));
                            }
                        }
                        kad::QueryResult::GetRecord(Err(kad::GetRecordError::Timeout {
                            ..
                        })) => {
                            return Err(io::Error::new(
                                io::ErrorKind::TimedOut,
                                "binding lookup timed out",
                            ));
                        }
                        _ => {}
                    }
                    if step.last {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            "provider binding unavailable",
                        ));
                    }
                }
            }
        }
        .await;
        self.finish(id);
        if result.is_err() {
            self.stats.query_errors += 1;
        }
        result
    }
    fn admit_query(&self) -> io::Result<()> {
        if self.swarm.behaviour().kad.iter_queries().count() >= 64 {
            Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "discovery query budget",
            ))
        } else {
            Ok(())
        }
    }
    fn finish(&mut self, id: kad::QueryId) {
        if let Some(mut query) = self.swarm.behaviour_mut().kad.query_mut(&id) {
            query.finish();
        }
        self.pending.remove(&id);
    }
    async fn next(&mut self, deadline: Instant) -> io::Result<SwarmEvent<BehaviourEvent>> {
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "discovery deadline",
            ));
        }
        let event = tokio::time::timeout_at(deadline.into(), self.swarm.select_next_some())
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "discovery deadline"))?;
        self.process_event(&event);
        Ok(event)
    }
    fn process_event(&mut self, event: &SwarmEvent<BehaviourEvent>) {
        match event {
            SwarmEvent::NewListenAddr { address, .. } => {
                if policy::allowed(address, false) {
                    self.listen = Some(address.clone());
                    self.swarm.add_external_address(address.clone());
                }
            }
            SwarmEvent::ConnectionEstablished { .. } => self.stats.connections += 1,
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::RoutingUpdated {
                peer,
                addresses,
                ..
            })) => self.prune_routing(*peer, addresses.iter().cloned()),
            SwarmEvent::Behaviour(BehaviourEvent::Identify(identify::Event::Received {
                peer_id,
                info,
                ..
            })) => {
                for address in info.listen_addrs.iter().take(2) {
                    let _ = self.remember(*peer_id, address.clone());
                }
            }
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::InboundRequest {
                request,
                ..
            })) => match request {
                kad::InboundRequest::AddProvider {
                    record: Some(record),
                } => {
                    let _ = self
                        .swarm
                        .behaviour_mut()
                        .kad
                        .store_mut()
                        .add_provider(record.clone());
                }
                kad::InboundRequest::PutRecord {
                    record: Some(record),
                    ..
                } => {
                    let _ = self
                        .swarm
                        .behaviour_mut()
                        .kad
                        .store_mut()
                        .put(record.clone());
                }
                _ => {}
            },
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::OutboundQueryProgressed {
                id,
                result,
                step,
                stats: query_stats,
            })) => {
                self.capture_provider_progress(*id, result, step.last, query_stats);
                if step.last {
                    self.pending.remove(id);
                }
                match result {
                    kad::QueryResult::StartProviding(Ok(_))
                    | kad::QueryResult::PutRecord(Ok(_)) => self.stats.publications += 1,
                    kad::QueryResult::StartProviding(Err(_))
                    | kad::QueryResult::PutRecord(Err(_)) => self.stats.query_errors += 1,
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote(seed: u8) -> PeerId {
        libp2p::identity::Keypair::ed25519_from_bytes([seed; 32])
            .unwrap()
            .public()
            .to_peer_id()
    }

    fn address(port: u16) -> Multiaddr {
        format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap()
    }

    fn node() -> DiscoveryNode {
        DiscoveryNode::new(
            &NodeIdentity::generate(),
            vec![ExpertKey([1; 32])],
            Duration::from_secs(10),
        )
        .unwrap()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn provider_deadline_records_failure_and_reclaims_query_without_stale_snapshot() {
        let mut node = node();
        node.provider_lookup.requests = 99;
        node.provider_lookup.first_provider = Some(Duration::from_secs(1));
        let error = node
            .find_providers(ExpertKey([1; 32]), Instant::now())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        let report = node.last_provider_lookup();
        assert!(report.failed);
        assert_eq!(report.first_provider, None);
        assert_eq!(report.requests, 0);
        assert!(!report.terminal_event);
        assert!(!report.provider_cap);
        assert!(report.cancelled);
        assert!(node.pending.is_empty());
        // An invalid admission must also reset the previous query's diagnostic.
        assert!(
            node.find_providers(ExpertKey([2; 32]), Instant::now())
                .await
                .is_err()
        );
        assert!(!node.last_provider_lookup().failed);
        assert_eq!(node.last_provider_lookup().elapsed, Duration::ZERO);
    }

    fn provider_event(
        id: kad::QueryId,
        providers: &[PeerId],
        last: bool,
    ) -> SwarmEvent<BehaviourEvent> {
        SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::OutboundQueryProgressed {
            id,
            result: kad::QueryResult::GetProviders(Ok(kad::GetProvidersOk::FoundProviders {
                key: ExpertKey([1; 32]).record_key(),
                providers: providers.iter().copied().collect(),
            })),
            stats: kad::QueryStats::empty(),
            step: kad::ProgressStep {
                count: NonZeroUsize::new(1).unwrap(),
                last,
            },
        }))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn incremental_candidates_survive_other_query_events_and_deduplicate_across_takes() {
        let mut node = node();
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        let active_id = node.active_provider.as_ref().unwrap().id;
        let before = node.stats.queries;
        assert_eq!(
            node.start_provider_lookup(ExpertKey([1; 32]))
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(node.stats.queries, before);
        let other_id = node
            .swarm
            .behaviour_mut()
            .kad
            .get_record(binding_key(remote(8)));
        node.pending.insert(other_id);
        // These are the same event handler invocations next() performs while
        // binding()/drive_for() own the swarm poll, before the caller takes again.
        node.process_event(&provider_event(active_id, &[remote(1)], false));
        node.process_event(&provider_event(other_id, &[remote(9)], true));
        node.process_event(&provider_event(active_id, &[remote(2), remote(1)], false));
        let mut expected = vec![remote(1), remote(2)];
        expected.sort();
        let first = node.take_provider_candidates().unwrap();
        let mut got = first.providers;
        got.sort();
        assert_eq!(got, expected);
        assert!(!first.finished);
        assert_eq!(node.last_provider_lookup().providers_seen, 2);
        assert!(node.last_provider_lookup().first_provider.is_some());
        node.process_event(&provider_event(active_id, &[remote(1), remote(2)], false));
        assert!(
            node.take_provider_candidates()
                .unwrap()
                .providers
                .is_empty()
        );
        node.process_event(&provider_event(active_id, &[remote(3)], true));
        let final_batch = node.take_provider_candidates().unwrap();
        assert_eq!(final_batch.providers, vec![remote(3)]);
        assert!(final_batch.finished);
        let frozen = node.last_provider_lookup().elapsed;
        assert!(
            node.take_provider_candidates()
                .unwrap()
                .providers
                .is_empty()
        );
        assert!(node.take_provider_candidates().unwrap().finished);
        node.process_event(&provider_event(active_id, &[remote(4)], true));
        assert_eq!(node.last_provider_lookup().elapsed, frozen);
        assert_eq!(node.last_provider_lookup().providers_seen, 3);
        node.finish_provider_lookup();
        assert!(!node.last_provider_lookup().cancelled);
        assert!(node.pending.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn provider_cap_bounds_total_seen_and_queue_even_between_drains() {
        let mut node = node();
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        let id = node.active_provider.as_ref().unwrap().id;
        node.process_event(&provider_event(id, &[remote(1)], false));
        assert_eq!(
            node.take_provider_candidates().unwrap().providers,
            vec![remote(1)]
        );
        node.process_event(&provider_event(
            id,
            &[
                remote(1),
                remote(2),
                remote(3),
                remote(4),
                remote(5),
                remote(6),
            ],
            false,
        ));
        let batch = node.take_provider_candidates().unwrap();
        assert_eq!(batch.providers.len(), 3);
        assert!(batch.finished);
        let active = node.active_provider.as_ref().unwrap();
        assert_eq!(active.seen.len(), 4);
        assert!(active.queued.len() <= 4);
        assert!(node.pending.is_empty());
        let frozen = node.last_provider_lookup().elapsed;
        node.finish_provider_lookup();
        let report = node.last_provider_lookup();
        assert_eq!(report.elapsed, frozen);
        assert!(report.provider_cap);
        assert_eq!(report.providers_seen, 4);
        assert!(!report.cancelled);
        assert!(!report.terminal_event);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn incremental_terminal_error_is_retained_and_finish_resets_admission() {
        let mut node = node();
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        let id = node.active_provider.as_ref().unwrap().id;
        let event =
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::OutboundQueryProgressed {
                id,
                result: kad::QueryResult::GetProviders(Err(kad::GetProvidersError::Timeout {
                    key: ExpertKey([1; 32]).record_key(),
                    closest_peers: vec![],
                })),
                stats: kad::QueryStats::empty(),
                step: kad::ProgressStep {
                    count: NonZeroUsize::new(1).unwrap(),
                    last: true,
                },
            }));
        node.process_event(&event);
        let frozen = node.last_provider_lookup().elapsed;
        for _ in 0..2 {
            assert_eq!(
                node.take_provider_candidates().unwrap_err().kind(),
                io::ErrorKind::TimedOut
            );
        }
        assert_eq!(node.stats.query_errors, 1);
        node.process_event(&event);
        assert_eq!(node.stats.query_errors, 1);
        assert!(node.last_provider_lookup().failed);
        assert!(node.last_provider_lookup().terminal_event);
        node.finish_provider_lookup();
        assert_eq!(node.last_provider_lookup().elapsed, frozen);
        assert!(!node.last_provider_lookup().cancelled);
        assert!(node.pending.is_empty());
        assert_eq!(
            node.take_provider_candidates().unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        assert!(!node.last_provider_lookup().failed);
        assert_eq!(node.last_provider_lookup().providers_seen, 0);
        node.finish_provider_lookup();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn explicit_cancel_preserves_snapshot_and_invalid_start_resets_it() {
        let mut node = node();
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        let id = node.active_provider.as_ref().unwrap().id;
        node.process_event(&provider_event(id, &[remote(1)], false));
        node.finish_provider_lookup();
        let report = node.last_provider_lookup();
        assert!(report.cancelled);
        assert_eq!(report.providers_seen, 1);
        assert!(!report.failed);
        assert!(node.pending.is_empty());
        node.finish_provider_lookup();
        assert_eq!(node.last_provider_lookup().elapsed, report.elapsed);
        assert!(node.start_provider_lookup(ExpertKey([2; 32])).is_err());
        assert!(!node.last_provider_lookup().cancelled);
        assert_eq!(node.last_provider_lookup().elapsed, Duration::ZERO);
        assert!(node.active_provider.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn buffered_hint_precedes_retained_query_error() {
        let mut node = node();
        node.start_provider_lookup(ExpertKey([1; 32])).unwrap();
        let id = node.active_provider.as_ref().unwrap().id;
        node.process_event(&provider_event(id, &[remote(1)], false));
        let event =
            SwarmEvent::Behaviour(BehaviourEvent::Kad(kad::Event::OutboundQueryProgressed {
                id,
                result: kad::QueryResult::GetProviders(Err(kad::GetProvidersError::Timeout {
                    key: ExpertKey([1; 32]).record_key(),
                    closest_peers: vec![],
                })),
                stats: kad::QueryStats::empty(),
                step: kad::ProgressStep {
                    count: NonZeroUsize::new(2).unwrap(),
                    last: true,
                },
            }));
        node.process_event(&event);
        let buffered = node.take_provider_candidates().unwrap();
        assert_eq!(buffered.providers, vec![remote(1)]);
        assert!(buffered.finished);
        assert!(node.last_provider_lookup().failed);
        assert_eq!(node.last_provider_lookup().providers_seen, 1);
        assert_eq!(
            node.take_provider_candidates().unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        node.finish_provider_lookup();
        assert!(node.pending.is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn provider_admission_failure_resets_stale_diagnostics() {
        let mut node = node();
        for _ in 0..64 {
            node.swarm
                .behaviour_mut()
                .kad
                .get_record(binding_key(remote(1)));
        }
        node.provider_lookup.failed = true;
        node.provider_lookup.providers_seen = 4;
        assert_eq!(
            node.start_provider_lookup(ExpertKey([1; 32]))
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        assert!(!node.last_provider_lookup().failed);
        assert_eq!(node.last_provider_lookup().providers_seen, 0);
        assert_eq!(node.last_provider_lookup().elapsed, Duration::ZERO);
        assert!(node.active_provider.is_none());
    }

    fn routing_addresses(node: &mut DiscoveryNode, peer: PeerId) -> Vec<Multiaddr> {
        let bucket = node.swarm.behaviour_mut().kad.kbucket(peer).unwrap();
        bucket
            .iter()
            .find(|entry| entry.node.key.preimage() == &peer)
            .map(|entry| entry.node.value.iter().cloned().collect())
            .unwrap_or_default()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cumulative_peer_and_address_limits_use_canonical_identities() {
        let mut node = node();
        let peer = remote(1);
        node.remember(peer, address(4000)).unwrap();
        node.remember(peer, address(4000).with_p2p(peer).unwrap())
            .unwrap();
        assert_eq!(node.known[&peer].len(), 1);
        node.remember(peer, address(4001)).unwrap();
        for port in 4002..4050 {
            assert!(node.remember(peer, address(port)).is_err());
        }
        assert_eq!(node.known[&peer].len(), MAX_PEER_ADDRESSES);
        assert!(
            node.remember(remote(2), address(5000).with_p2p(peer).unwrap())
                .is_err()
        );
        assert!(!node.known.contains_key(&remote(2)));
        assert!(
            node.remember(peer, "/ip4/192.0.2.1/tcp/1234".parse().unwrap())
                .is_err()
        );
        for seed in 2..=MAX_KNOWN_PEERS as u8 {
            node.remember(remote(seed), address(5000 + u16::from(seed)))
                .unwrap();
        }
        assert_eq!(node.known.len(), MAX_KNOWN_PEERS);
        assert!(node.remember(remote(33), address(6000)).is_err());
        // An already accepted endpoint remains usable when the peer table is full.
        node.remember(peer, address(4000)).unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn routing_update_prunes_internally_accumulated_addresses() {
        let mut node = node();
        let peer = remote(1);
        node.remember(peer, address(4000)).unwrap();
        node.remember(peer, address(4001)).unwrap();
        // Simulate Kademlia's connection_updated append path, bypassing remember.
        for port in 4002..4010 {
            node.swarm
                .behaviour_mut()
                .kad
                .add_address(&peer, address(port));
        }
        let before = routing_addresses(&mut node, peer);
        assert_eq!(before.len(), 10);
        node.prune_routing(peer, before);
        let after = routing_addresses(&mut node, peer);
        assert_eq!(after.len(), MAX_PEER_ADDRESSES);
        assert_eq!(after, node.known[&peer]);
        // Replaying an older RoutingUpdated snapshot cannot restore excess entries.
        node.prune_routing(peer, (4000..4010).map(address));
        assert_eq!(routing_addresses(&mut node, peer), after);
    }
}
