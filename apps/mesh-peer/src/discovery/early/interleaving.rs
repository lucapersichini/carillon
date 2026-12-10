//! Real loopback DHT/TLS interleaving, with controlled laboratory DHT servers.
//! A serves only B's provider hint/binding and knows C's DHT address. C serves
//! only its own hint/binding and stops polling after setup until B's Describe.
//! B has an unavailable, reserved DHT endpoint, independent from its live TLS
//! endpoint. This exercises overlap, not physical-LAN performance or discovery
//! interoperability with unrestricted/public peers.
use super::*;
use futures::{StreamExt, channel::oneshot};
use libp2p::{
    Multiaddr, StreamProtocol, Swarm, Transport,
    core::{muxing::StreamMuxerBox, upgrade},
    kad::{
        self,
        store::{MemoryStore, RecordStore},
    },
    swarm::SwarmEvent,
};
use mesh_discovery::{binding_key, identity::NodeIdentity, unix_now};
use mesh_engine::{Config, ReferenceBackend};
use mesh_peer::{
    service::{ManagedTlsServer, ServerStats},
    tls::{TlsTransport, certificate_id},
};
use mesh_protocol::{Message, read_message, write_message};
use rustls::{
    RootCertStore, ServerConfig, ServerConnection, StreamOwned,
    pki_types::{CertificateDer, PrivateKeyDer},
    server::WebPkiClientVerifier,
};
use std::{
    fmt,
    io::Write,
    net::{SocketAddr, TcpListener},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};
use tracing::{
    Subscriber,
    field::{Field, Visit},
    instrument::WithSubscriber,
    span::{Attributes, Id, Record},
};

const IO_TIMEOUT: Duration = Duration::from_secs(2);
type Dht = Swarm<kad::Behaviour<MemoryStore>>;

struct Material {
    cert: Vec<u8>,
    key: Vec<u8>,
}
fn material() -> Material {
    let key = rcgen::KeyPair::generate().unwrap();
    let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
    params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
    ];
    Material {
        cert: params.self_signed(&key).unwrap().der().to_vec(),
        key: key.serialize_der(),
    }
}
fn config() -> Config {
    Config {
        experts: 4,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        seed: 42,
        memory_budget_bytes: 1024 * 1024,
    }
}

struct Events {
    started: Instant,
    entries: Mutex<Vec<(&'static str, u128)>>,
    max_seen: AtomicU32,
    hinted: AtomicBool,
    new_during_metadata: AtomicU32,
    failure_phases: Mutex<Option<String>>,
    failure_probes: AtomicU64,
}
impl Events {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            entries: Mutex::new(Vec::new()),
            max_seen: AtomicU32::new(0),
            hinted: AtomicBool::new(false),
            new_during_metadata: AtomicU32::new(0),
            failure_phases: Mutex::new(None),
            failure_probes: AtomicU64::new(0),
        }
    }
    fn mark(&self, name: &'static str) {
        self.entries
            .lock()
            .unwrap()
            .push((name, self.started.elapsed().as_micros()));
    }
    fn json(&self) -> String {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .map(|(name, us)| format!("{{\"event\":\"{name}\",\"elapsed_us\":{us}}}"))
            .collect::<Vec<_>>()
            .join(",")
    }
}
struct ProgressSubscriber {
    events: Arc<Events>,
    release: Option<mpsc::SyncSender<()>>,
}
#[derive(Default)]
struct ProgressFields {
    message: bool,
    seen: u32,
    new_providers: u32,
    failure: bool,
    phases: Option<String>,
    probes: u64,
}
impl Visit for ProgressFields {
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "providers_seen" {
            self.seen = value as u32;
        } else if field.name() == "new_providers" {
            self.new_providers = value as u32;
        } else if field.name() == "probes" {
            self.probes = value;
        }
    }
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            let message = format!("{value:?}");
            self.message = message.contains("metadata discovery progressed");
            self.failure = message.contains("early discovery/selection failed");
        } else if field.name() == "phases" {
            self.phases = Some(format!("{value:?}"));
        }
    }
}
impl Subscriber for ProgressSubscriber {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
    fn max_level_hint(&self) -> Option<tracing::metadata::LevelFilter> {
        Some(tracing::metadata::LevelFilter::DEBUG)
    }
    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = ProgressFields::default();
        event.record(&mut fields);
        if fields.message {
            self.events
                .new_during_metadata
                .fetch_add(fields.new_providers, Ordering::AcqRel);
            self.events
                .max_seen
                .fetch_max(fields.seen, Ordering::AcqRel);
            if fields.seen >= 2 && !self.events.hinted.swap(true, Ordering::AcqRel) {
                self.events.mark("new_hint_seen_while_B_pending");
                if let Some(release) = &self.release {
                    let _ = release.try_send(());
                }
            }
        }
        if fields.failure {
            *self.events.failure_phases.lock().unwrap() = fields.phases;
            self.events
                .failure_probes
                .store(fields.probes, Ordering::Release);
        }
    }
}

fn swarm(identity: &NodeIdentity) -> Dht {
    let key = identity.keypair();
    let transport =
        libp2p::tcp::tokio::Transport::new(libp2p::tcp::Config::default().nodelay(true))
            .upgrade(upgrade::Version::V1Lazy)
            .authenticate(libp2p::noise::Config::new(&key).unwrap())
            .multiplex(libp2p::yamux::Config::default())
            .timeout(IO_TIMEOUT)
            .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)))
            .boxed();
    let mut options = kad::Config::new(StreamProtocol::new("/mesh-moe/kad/1"));
    options
        .set_query_timeout(Duration::from_secs(3))
        .set_periodic_bootstrap_interval(None)
        .set_publication_interval(None)
        .set_replication_interval(None)
        .set_provider_publication_interval(None)
        .set_kbucket_inserts(kad::BucketInserts::Manual)
        .set_caching(kad::Caching::Disabled);
    let id = identity.peer_id();
    let mut behaviour = kad::Behaviour::with_config(id, MemoryStore::new(id), options);
    behaviour.set_mode(Some(kad::Mode::Server));
    Swarm::new(
        transport,
        behaviour,
        id,
        libp2p::swarm::Config::with_tokio_executor()
            .with_idle_connection_timeout(Duration::from_secs(30)),
    )
}
async fn listen(swarm: &mut Dht) -> Multiaddr {
    swarm
        .listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap())
        .unwrap();
    tokio::time::timeout(IO_TIMEOUT, async {
        loop {
            if let SwarmEvent::NewListenAddr { address, .. } = swarm.select_next_some().await {
                swarm.add_external_address(address.clone());
                return address;
            }
        }
    })
    .await
    .expect("DHT listen deadline")
}
fn records(
    swarm: &mut Dht,
    key: ExpertKey,
    identity: &NodeIdentity,
    addresses: Vec<Multiaddr>,
    binding: Vec<u8>,
) {
    let id = identity.peer_id();
    let store = swarm.behaviour_mut().store_mut();
    store
        .add_provider(kad::ProviderRecord {
            key: key.record_key(),
            provider: id,
            expires: None,
            addresses,
        })
        .unwrap();
    let mut record = kad::Record::new(binding_key(id), binding);
    record.publisher = Some(id);
    store.put(record).unwrap();
}
struct DhtTask {
    stop: Option<oneshot::Sender<()>>,
    worker: Option<tokio::task::JoinHandle<()>>,
}
impl DhtTask {
    async fn finish(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        tokio::time::timeout(IO_TIMEOUT, self.worker.as_mut().unwrap())
            .await
            .expect("DHT cleanup deadline")
            .unwrap();
        self.worker.take();
    }
}
impl Drop for DhtTask {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker {
            worker.abort();
        }
    }
}
struct DhtFixtureConfig<'a> {
    key: ExpertKey,
    b: &'a NodeIdentity,
    c: &'a NodeIdentity,
    b_address: Multiaddr,
    b_binding: Vec<u8>,
    c_binding: Vec<u8>,
    resume: oneshot::Receiver<()>,
    events: Arc<Events>,
}
async fn dht_fixture(config: DhtFixtureConfig<'_>) -> (Multiaddr, DhtTask) {
    let DhtFixtureConfig {
        key,
        b,
        c,
        b_address,
        b_binding,
        c_binding,
        mut resume,
        events,
    } = config;
    let mut a = swarm(&NodeIdentity::generate());
    let mut c_swarm = swarm(c);
    let a_address = listen(&mut a).await;
    let c_address = listen(&mut c_swarm).await;
    let aid = *a.local_peer_id();
    let cid = c.peer_id();
    records(&mut a, key, b, vec![b_address], b_binding);
    records(&mut c_swarm, key, c, vec![c_address.clone()], c_binding);
    a.behaviour_mut().add_address(&cid, c_address.clone());
    c_swarm.behaviour_mut().add_address(&aid, a_address.clone());
    a.dial(c_address.with_p2p(cid).unwrap()).unwrap();
    tokio::time::timeout(IO_TIMEOUT, async {
        let (mut a_connected, mut c_connected) = (false, false);
        while !a_connected || !c_connected {
            tokio::select! {
                event = a.select_next_some() => if matches!(event, SwarmEvent::ConnectionEstablished { peer_id, .. } if peer_id == cid) { a_connected = true; },
                event = c_swarm.select_next_some() => if matches!(event, SwarmEvent::ConnectionEstablished { peer_id, .. } if peer_id == aid) { c_connected = true; },
            }
        }
    }).await.expect("DHT setup connection deadline");
    let bootstrap = a_address.with_p2p(aid).unwrap();
    let (stop, mut stop_rx) = oneshot::channel();
    let worker = tokio::spawn(async move {
        let mut resumed = false;
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                result = &mut resume, if !resumed => {
                    if result.is_err() { break; }
                    resumed = true; events.mark("C_resume");
                },
                _ = a.select_next_some() => {},
                _ = c_swarm.select_next_some(), if resumed => {},
            }
        }
    });
    (
        bootstrap,
        DhtTask {
            stop: Some(stop),
            worker: Some(worker),
        },
    )
}

struct BServer {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<io::Result<()>>>,
    describe: Arc<AtomicU64>,
    execute: Arc<AtomicU64>,
}
impl BServer {
    fn finish(&mut self) {
        let deadline = Instant::now() + IO_TIMEOUT;
        while !self.worker.as_ref().unwrap().is_finished() {
            assert!(Instant::now() < deadline, "B join watchdog");
            thread::park_timeout(Duration::from_millis(1));
        }
        self.worker.take().unwrap().join().unwrap().unwrap();
    }
}
impl Drop for BServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
#[derive(Clone, Copy)]
enum BMode {
    Failure,
    Stall,
}
fn failing_b(
    b: &Material,
    e: &Material,
    resume: oneshot::Sender<()>,
    release: mpsc::Receiver<()>,
    events: Arc<Events>,
    mode: BMode,
) -> (SocketAddr, BServer) {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from(e.cert.clone())).unwrap();
    let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
        .build()
        .unwrap();
    let mut config = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_single_cert(
            vec![CertificateDer::from(b.cert.clone())],
            PrivateKeyDer::try_from(b.key.clone()).unwrap(),
        )
        .unwrap();
    config.alpn_protocols = vec![b"mesh-moe/2".to_vec()];
    config.max_early_data_size = 0;
    config.send_tls13_tickets = 0;
    let expected_e = certificate_id(&e.cert);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = stop.clone();
    let describe = Arc::new(AtomicU64::new(0));
    let observed_describe = describe.clone();
    let execute = Arc::new(AtomicU64::new(0));
    let observed_execute = execute.clone();
    let worker = thread::spawn(move || -> io::Result<()> {
        let until = Instant::now() + Duration::from_secs(8);
        let socket = loop {
            if worker_stop.load(Ordering::Acquire) || Instant::now() >= until {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "B accept watchdog"));
            }
            match listener.accept() {
                Ok((socket, _)) => break socket,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::park_timeout(Duration::from_millis(1))
                }
                Err(error) => return Err(error),
            }
        };
        socket.set_nonblocking(false)?;
        socket.set_read_timeout(Some(IO_TIMEOUT))?;
        socket.set_write_timeout(Some(IO_TIMEOUT))?;
        let mut stream = StreamOwned::new(
            ServerConnection::new(Arc::new(config)).map_err(io::Error::other)?,
            socket,
        );
        while stream.conn.is_handshaking() {
            stream.conn.complete_io(&mut stream.sock)?;
        }
        if stream.conn.alpn_protocol() != Some(b"mesh-moe/2".as_slice())
            || stream
                .conn
                .peer_certificates()
                .and_then(|certs| certs.first())
                .map(|cert| certificate_id(cert.as_ref()))
                != Some(expected_e)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "B client pin/ALPN mismatch",
            ));
        }
        let request = read_message(&mut stream)?;
        let request_id = request.request_id();
        match request {
            Message::Describe { .. } => {
                observed_describe.fetch_add(1, Ordering::AcqRel);
            }
            Message::Execute { .. } => {
                observed_execute.fetch_add(1, Ordering::AcqRel);
                return Err(io::Error::other("Execute reached B before preparation"));
            }
            _ => return Err(io::Error::other("unexpected B request")),
        }
        events.mark("B_Describe");
        resume
            .send(())
            .map_err(|_| io::Error::other("C resume receiver gone"))?;
        // The deadline variant's release is cleanup, after the production 2s
        // deadline has expired. Give that control signal a separate bounded
        // 3s watchdog so it never races the inference deadline itself.
        let control_timeout = if matches!(mode, BMode::Stall) {
            Duration::from_secs(3)
        } else {
            IO_TIMEOUT
        };
        release
            .recv_timeout(control_timeout)
            .map_err(io::Error::other)?;
        if matches!(mode, BMode::Stall) {
            events.mark("B_cleanup_after_deadline");
            return Ok(()); // No response, and never an Execute.
        }
        events.mark("B_Failure");
        write_message(
            &mut stream,
            &Message::Failure {
                request_id,
                code: 1,
            },
        )?;
        stream.flush()?;
        Ok(())
    });
    (
        address,
        BServer {
            stop,
            worker: Some(worker),
            describe,
            execute,
        },
    )
}

async fn run_case(deadline_case: bool) {
    let events = Arc::new(Events::new());
    let (e, b, c) = (material(), material(), material());
    let trust = Arc::new(
        TlsPeerSet::from_der(
            e.cert.clone(),
            e.key.clone(),
            vec![b.cert.clone(), c.cert.clone()],
        )
        .unwrap(),
    );
    let peer = Arc::new(
        Peer::new(config())
            .unwrap()
            .authenticated(trust.server_transport()),
    );
    let expected = peer
        .model()
        .infer(&peer.model().input(), &ReferenceBackend)
        .unwrap();
    let c_tls = TlsTransport::from_der(c.cert, c.key, e.cert.clone()).unwrap();
    let mut c_server = ManagedTlsServer::start(
        Arc::new(Peer::new(config()).unwrap().authenticated(&c_tls)),
        c_tls.clone(),
        TcpListener::bind("127.0.0.1:0").unwrap(),
        3,
        IO_TIMEOUT,
    )
    .unwrap();
    let (resume_tx, resume_rx) = oneshot::channel();
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let mode = if deadline_case {
        BMode::Stall
    } else {
        BMode::Failure
    };
    let (b_address, mut b_server) = failing_b(&b, &e, resume_tx, release_rx, events.clone(), mode);
    let (b_node, c_node, e_node) = (
        NodeIdentity::generate(),
        NodeIdentity::generate(),
        NodeIdentity::generate(),
    );
    let key = ExpertKey([7; 32]);
    let now = unix_now().unwrap();
    let b_binding = Binding::sign(&b_node, certificate_id(&b.cert), b_address, now, 60).unwrap();
    let c_binding =
        Binding::sign(&c_node, c_tls.local_id(), c_server.local_addr(), now, 60).unwrap();
    // Keep this port reserved but unpolled: B's DHT endpoint is unavailable,
    // whereas its separately paired TLS service above remains reachable.
    let b_dht = TcpListener::bind("127.0.0.1:0").unwrap();
    let b_dht_address = format!("/ip4/127.0.0.1/tcp/{}", b_dht.local_addr().unwrap().port())
        .parse()
        .unwrap();
    let (bootstrap, fixture) = dht_fixture(DhtFixtureConfig {
        key,
        b: &b_node,
        c: &c_node,
        b_address: b_dht_address,
        b_binding,
        c_binding,
        resume: resume_rx,
        events: events.clone(),
    })
    .await;
    let mut node = DiscoveryNode::new(&e_node, vec![key], Duration::from_secs(60)).unwrap();
    node.ready().await.unwrap();
    node.add_bootstrap(bootstrap).unwrap();
    let mut health = ReplicaHealth::default();
    let subscriber = ProgressSubscriber {
        events: events.clone(),
        release: if deadline_case {
            None
        } else {
            Some(release_tx.clone())
        },
    };
    let selected = tokio::time::timeout(
        Duration::from_secs(10),
        select(
            &mut node,
            key,
            peer.clone(),
            trust.clone(),
            Instant::now()
                + if deadline_case {
                    IO_TIMEOUT
                } else {
                    Duration::from_secs(8)
                },
            &mut health,
            0.0,
        )
        .with_subscriber(subscriber),
    )
    .await
    .expect("early pipeline watchdog");
    if deadline_case {
        let error = match selected {
            Ok(_) => panic!("pipeline selected a provider after its deadline"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        events.mark("deadline_rejected");
        release_tx
            .send(())
            .expect("B deadline cleanup receiver gone");
        b_server.finish();
        assert_eq!(events.max_seen.load(Ordering::Acquire), 2);
        assert!(events.new_during_metadata.load(Ordering::Acquire) >= 1);
        assert_eq!(b_server.describe.load(Ordering::Acquire), 1);
        assert_eq!(b_server.execute.load(Ordering::Acquire), 0);
        assert_eq!(c_server.stop().unwrap(), ServerStats::default());
        let report = node.last_provider_lookup();
        assert_eq!(report.providers_seen, 2);
        assert_eq!(events.failure_probes.load(Ordering::Acquire), 1);
        node.start_provider_lookup(key).unwrap();
        node.finish_provider_lookup();
        fixture.finish().await;
        let names: Vec<_> = events
            .entries
            .lock()
            .unwrap()
            .iter()
            .map(|(name, _)| *name)
            .collect();
        assert_eq!(
            names,
            [
                "B_Describe",
                "C_resume",
                "new_hint_seen_while_B_pending",
                "deadline_rejected",
                "B_cleanup_after_deadline"
            ]
        );
        let phases = events
            .failure_phases
            .lock()
            .unwrap()
            .clone()
            .expect("missing deadline diagnostic phases");
        println!(
            "INTERLEAVING_REPORT {{\"case\":\"real_dht_tls_deadline_while_describe_stalled\",\"result\":\"pass\",\"events\":[{}],\"phases\":{phases},\"probes\":1,\"providers_seen\":2,\"providers_during_metadata\":{},\"b_describe\":1,\"b_execute\":0,\"c_accepted\":0,\"c_completed\":0,\"c_failed\":0,\"c_execute\":0,\"query_readmission\":true}}",
            events.json(),
            events.new_during_metadata.load(Ordering::Acquire)
        );
        return;
    }
    let lookup = selected.unwrap();
    events.mark("selected_C");
    assert_eq!(lookup.prepared.provider().node_id, c_node.peer_id());
    assert_eq!(lookup.phases.metadata_rounds, 2);
    assert_eq!(lookup.selection.probe_attempts, 2);
    assert_eq!(lookup.phases.provider.providers_seen, 2);
    assert!(lookup.phases.providers_during_metadata >= 1);
    assert_eq!(events.max_seen.load(Ordering::Acquire), 2);
    assert_eq!(b_server.describe.load(Ordering::Acquire), 1);
    assert_eq!(b_server.execute.load(Ordering::Acquire), 0);
    let result = lookup
        .prepared
        .execute(&peer, &trust, &peer.model().input(), IO_TIMEOUT)
        .unwrap();
    events.mark("Execute_C_finished");
    assert_eq!(result.output, expected);
    assert_eq!(result.remote_experts, 2);
    b_server.finish();
    tokio::time::timeout(IO_TIMEOUT, async {
        while !c_server.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("C completion watchdog");
    assert_eq!(
        c_server.stop().unwrap(),
        ServerStats {
            accepted: 3,
            completed: 3,
            failed: 0
        }
    );
    node.start_provider_lookup(key).unwrap();
    node.finish_provider_lookup();
    fixture.finish().await;
    let names: Vec<_> = events
        .entries
        .lock()
        .unwrap()
        .iter()
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(
        names,
        [
            "B_Describe",
            "C_resume",
            "new_hint_seen_while_B_pending",
            "B_Failure",
            "selected_C",
            "Execute_C_finished"
        ]
    );
    println!(
        "INTERLEAVING_REPORT {{\"case\":\"real_dht_tls_controlled_overlap\",\"result\":\"pass\",\"events\":[{}],\"metadata_rounds\":2,\"probes\":2,\"providers_seen\":2,\"providers_during_metadata\":{},\"b_describe\":1,\"b_execute\":0,\"c_accepted\":3,\"c_completed\":3,\"c_failed\":0,\"c_execute\":2,\"query_readmission\":true}}",
        events.json(),
        lookup.phases.providers_during_metadata
    );
}

#[tokio::test(flavor = "current_thread")]
async fn real_dht_hint_arriving_during_describe_survives_and_executes_alternate() {
    run_case(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn real_dht_hint_during_stalled_describe_cannot_execute_after_deadline() {
    run_case(true).await;
}
