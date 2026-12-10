use super::*;
use crate::service::{ManagedTlsServer, ServerStats};
use mesh_discovery::identity::NodeIdentity;
use mesh_engine::Config;
use mesh_protocol::{Message, read_message, write_message};
use std::{
    io::Write,
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

const TIMEOUT: Duration = Duration::from_secs(2);

struct Material {
    cert: Vec<u8>,
    key: Vec<u8>,
}
fn material() -> Material {
    let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
    params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let key = rcgen::KeyPair::generate().unwrap();
    Material {
        cert: params.self_signed(&key).unwrap().der().to_vec(),
        key: key.serialize_der(),
    }
}
fn transport(local: &Material, trusted: &Material) -> TlsTransport {
    TlsTransport::from_der(local.cert.clone(), local.key.clone(), trusted.cert.clone()).unwrap()
}
fn peer(tls: &TlsTransport) -> Peer {
    Peer::new(Config {
        experts: 4,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        seed: 42,
        memory_budget_bytes: 1024 * 1024,
    })
    .unwrap()
    .authenticated(tls)
}
fn binding(tls: &TlsTransport, address: SocketAddr) -> Binding {
    let now = unix_now().unwrap();
    Binding {
        node_id: NodeIdentity::generate().peer_id(),
        tls_id: tls.local_id(),
        address,
        issued_at: now,
        expires_at: now + 60,
    }
}
fn managed(tls: TlsTransport) -> ManagedTlsServer {
    ManagedTlsServer::start(
        Arc::new(peer(&tls)),
        tls,
        TcpListener::bind("127.0.0.1:0").unwrap(),
        1,
        TIMEOUT,
    )
    .unwrap()
}
fn completed(server: &mut ManagedTlsServer) -> ServerStats {
    let deadline = Instant::now() + TIMEOUT;
    while !server.is_finished() {
        assert!(Instant::now() < deadline, "metadata server did not finish");
        thread::sleep(Duration::from_millis(5));
    }
    server.stop().unwrap()
}

#[test]
fn prepared_selection_only_describes_and_never_sends_activations() {
    let a = material();
    let b = material();
    let pool = TlsPeerSet::from_der(a.cert.clone(), a.key.clone(), vec![b.cert.clone()]).unwrap();
    let local = peer(pool.server_transport());
    let remote_tls = transport(&b, &a);
    let mut server = managed(remote_tls.clone());
    let candidate = binding(&remote_tls, server.local_addr());
    let mut health = ReplicaHealth::default();
    let mut selection = SelectionStats::default();
    let prepared = prepare_replicated(
        &local,
        &pool,
        std::slice::from_ref(&candidate),
        &local.model().input(),
        TIMEOUT,
        Instant::now() + TIMEOUT,
        &mut health,
        &mut selection,
    )
    .unwrap();
    assert_eq!(prepared.provider().tls_id, candidate.tls_id);
    assert_eq!(selection.probe_attempts, 1);
    assert_eq!(selection.probe_failures, 0);
    assert!(health.is_empty());
    assert_eq!(
        completed(&mut server),
        ServerStats {
            accepted: 1,
            completed: 1,
            failed: 0
        }
    );
    // The prepared value is deliberately dropped without executing it. A second
    // connection/Execute during preparation would exceed the server's limit.
    drop(prepared);
}

#[test]
fn lease_expiring_after_prepare_is_rejected_before_execute() {
    let a = material();
    let b = material();
    let pool = TlsPeerSet::from_der(a.cert.clone(), a.key.clone(), vec![b.cert.clone()]).unwrap();
    let local = peer(pool.server_transport());
    let remote_tls = transport(&b, &a);
    let mut server = managed(remote_tls.clone());
    let candidate = binding(&remote_tls, server.local_addr());
    let mut health = ReplicaHealth::default();
    let mut selection = SelectionStats::default();
    let mut prepared = prepare_replicated(
        &local,
        &pool,
        &[candidate],
        &local.model().input(),
        TIMEOUT,
        Instant::now() + TIMEOUT,
        &mut health,
        &mut selection,
    )
    .unwrap();
    // Deterministically simulate the lease boundary after the real TLS Describe.
    // This tests the commit-time guard, not DHT signature verification or a clock.
    prepared.provider.expires_at = unix_now().unwrap();
    let error = prepared
        .execute(&local, &pool, &local.model().input(), TIMEOUT)
        .err()
        .expect("expired lease executed");
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(selection.probe_attempts, 1);
    assert_eq!(
        completed(&mut server),
        ServerStats {
            accepted: 1,
            completed: 1,
            failed: 0
        }
    );
}

struct ManualServer {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<io::Result<(u64, u64)>>>,
}
impl ManualServer {
    fn finish(mut self) -> (u64, u64) {
        let deadline = Instant::now() + Duration::from_secs(6);
        while !self.join.as_ref().unwrap().is_finished() {
            assert!(
                Instant::now() < deadline,
                "manual TLS server exceeded test deadline"
            );
            thread::sleep(Duration::from_millis(5));
        }
        self.join.take().unwrap().join().unwrap().unwrap()
    }
}
impl Drop for ManualServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}
fn reject_execution(tls: TlsTransport) -> (ManualServer, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let join = thread::spawn(move || -> io::Result<(u64, u64)> {
        let remote = peer(&tls);
        let expected_input = remote.model().input();
        let first = remote.model().routes(&expected_input)?[0].expert as u32;
        let (mut described, mut executed) = (0, 0);
        for stage in 0..2 {
            let deadline = Instant::now() + TIMEOUT;
            let socket = loop {
                if worker_stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "manual accept cancelled/deadline",
                    ));
                }
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(error) => return Err(error),
                }
            };
            socket.set_nonblocking(false)?;
            let mut stream = tls.accept_for_test(socket, TIMEOUT)?;
            let request = read_message(&mut stream)?;
            let response = match (stage, request) {
                (0, request @ Message::Describe { .. }) => {
                    described += 1;
                    remote.handle(request)
                }
                (
                    1,
                    Message::Execute {
                        request_id,
                        peer_id,
                        model_id,
                        expert,
                        input,
                    },
                ) if peer_id == remote.advertisement().peer_id
                    && model_id == remote.advertisement().model_id
                    && expert == first
                    && input == expected_input =>
                {
                    executed += 1;
                    Message::Failure {
                        request_id,
                        code: 1,
                    }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unexpected prepared TLS request",
                    ));
                }
            };
            write_message(&mut stream, &response)?;
            stream.flush()?;
            stream.conn.send_close_notify();
            // The complete reply was flushed above; the client may already
            // have closed after receiving the deliberate execution error.
            let _ = stream.flush();
        }
        Ok((described, executed))
    });
    (
        ManualServer {
            stop,
            join: Some(join),
        },
        address,
    )
}

#[test]
fn prepared_execution_failure_never_probes_or_replays_on_healthy_alternate() {
    let a = material();
    let b = material();
    let c = material();
    let pool = TlsPeerSet::from_der(
        a.cert.clone(),
        a.key.clone(),
        vec![b.cert.clone(), c.cert.clone()],
    )
    .unwrap();
    let local = peer(pool.server_transport());
    let b_tls = transport(&b, &a);
    let c_tls = transport(&c, &a);
    let (rejecting, b_address) = reject_execution(b_tls.clone());
    let mut healthy = managed(c_tls.clone());
    let candidates = [
        binding(&b_tls, b_address),
        binding(&c_tls, healthy.local_addr()),
    ];
    let input = local.model().input();
    let mut health = ReplicaHealth::default();
    let mut selection = SelectionStats::default();
    let prepared = prepare_replicated(
        &local,
        &pool,
        &candidates,
        &input,
        TIMEOUT,
        Instant::now() + TIMEOUT,
        &mut health,
        &mut selection,
    )
    .unwrap();
    assert_eq!(prepared.provider().tls_id, b_tls.local_id());
    assert_eq!(selection.probe_attempts, 1);
    let error = match prepared.execute(&local, &pool, &input, TIMEOUT) {
        Ok(_) => panic!("prepared execution unexpectedly succeeded"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), "remote expert error 1");
    assert_eq!(rejecting.finish(), (1, 1));
    assert!(
        health.is_empty(),
        "execution errors must not penalize Describe health"
    );
    assert_eq!(healthy.stop().unwrap(), ServerStats::default());
}
