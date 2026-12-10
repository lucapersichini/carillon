use super::*;
use crate::{Transport, tls::TlsPeerSet};
fn identity() -> (Vec<u8>, Vec<u8>) {
    let key = rcgen::KeyPair::generate().unwrap();
    let mut p = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
    p.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
    p.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
    ];
    (
        p.self_signed(&key).unwrap().der().to_vec(),
        key.serialize_der(),
    )
}
fn limits() -> Limits {
    Limits {
        connections: 4,
        queue: 2,
        accepted: 64,
        io_timeout: Duration::from_secs(1),
        reply_timeout: Duration::from_secs(2),
        idle_lease: Duration::from_secs(1),
        lifetime: Duration::from_secs(10),
    }
}
#[derive(Default)]
struct Fake {
    positions: HashMap<Identity, u32>,
    delay: Duration,
    entered: Option<Arc<AtomicBool>>,
    cancelled: Option<Arc<AtomicBool>>,
}
impl Backend for Fake {
    fn handle(&mut self, owner: Identity, c: Command) -> Outcome {
        match c {
            Command::Open => {
                if self.positions.contains_key(&owner) || self.positions.len() == 2 {
                    return Outcome::new(Code::Denied);
                }
                self.positions.insert(owner, 0);
                Outcome::new(Code::Opened)
            }
            Command::Cancel => {
                self.cancel(owner);
                Outcome::new(Code::Cancelled)
            }
            Command::Next(p) => {
                let Some(position) = self.positions.get_mut(&owner) else {
                    return Outcome::new(Code::NotOpen);
                };
                if *position != p {
                    return Outcome {
                        code: Code::WrongPosition,
                        position: *position,
                        token: None,
                    };
                }
                if let Some(entered) = &self.entered {
                    entered.store(true, Ordering::Release);
                }
                thread::sleep(self.delay);
                *position += 1;
                Outcome {
                    code: Code::Token,
                    position: *position,
                    token: Some(100 + *position),
                }
            }
            Command::Status => match self.positions.get(&owner) {
                Some(p) => Outcome {
                    code: Code::State,
                    position: *p,
                    token: None,
                },
                None => Outcome::new(Code::NotOpen),
            },
        }
    }
    fn cancel(&mut self, owner: Identity) {
        self.positions.remove(&owner);
        if let Some(cancelled) = &self.cancelled {
            cancelled.store(true, Ordering::Release);
        }
    }
}
type Lab = (
    SocketAddr,
    Vec<TlsTransport>,
    Arc<AtomicBool>,
    thread::JoinHandle<(Stats, Fake)>,
);
fn lab(fake: Fake, limits: Limits) -> Lab {
    let server = identity();
    let clients: Vec<_> = (0..3).map(|_| identity()).collect();
    let trusted = TlsPeerSet::from_der(
        server.0.clone(),
        server.1,
        clients.iter().map(|c| c.0.clone()).collect(),
    )
    .unwrap();
    let tls = trusted.server_transport().clone();
    let mut clients: Vec<TlsTransport> = clients
        .into_iter()
        .map(|c| TlsTransport::from_der(c.0, c.1, server.0.clone()).unwrap())
        .collect();
    let unknown = identity();
    clients.push(TlsTransport::from_der(unknown.0, unknown.1, server.0.clone()).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let end = stop.clone();
    let worker = thread::spawn(move || {
        let mut fake = fake;
        let stats = serve(listener, tls, limits, &mut fake, end).unwrap();
        (stats, fake)
    });
    (address, clients, stop, worker)
}
fn call(t: &TlsTransport, a: SocketAddr, n: u64, c: Command) -> Outcome {
    invoke(t, a, n, c, Duration::from_secs(3)).unwrap()
}
#[test]
fn codec_rejects_bad_version_sequence_opcode_truncation_and_reply_id() {
    for command in [
        Command::Open,
        Command::Next(2),
        Command::Cancel,
        Command::Status,
    ] {
        let mut bytes = Vec::new();
        write_request(&mut bytes, 8, command).unwrap();
        assert_eq!(bytes.len(), 17);
        assert_eq!(read_request(&mut bytes.as_slice()).unwrap(), (8, command));
        for end in 0..17 {
            assert!(read_request(&mut &bytes[..end]).is_err());
        }
        let mut bad = bytes.clone();
        bad[3] = 2;
        assert!(read_request(&mut bad.as_slice()).is_err());
        let mut bad = bytes.clone();
        bad[12] = 255;
        assert!(read_request(&mut bad.as_slice()).is_err());
        let mut bad = bytes;
        bad[4..12].fill(0);
        assert!(read_request(&mut bad.as_slice()).is_err());
    }
    let mut bytes = Vec::new();
    let result = Outcome {
        code: Code::Token,
        position: 2,
        token: Some(2181),
    };
    write_reply(&mut bytes, 4, result).unwrap();
    assert_eq!(bytes.len(), 21);
    assert_eq!(read_reply(&mut bytes.as_slice(), 4).unwrap(), result);
    assert!(read_reply(&mut bytes.as_slice(), 5).is_err());
}
#[test]
fn queued_wait_preserves_remaining_lease_but_late_arrival_cannot_revive_it() {
    let start = Instant::now();
    let mut owner = Owner {
        ordinal: 1,
        sequence: 2,
        last_seen: start,
        active: true,
        abandoned: Arc::new(AtomicBool::new(false)),
    };
    let lease = Duration::from_secs(5);
    assert!(!account_queue_wait(
        &mut owner,
        start + Duration::from_secs(1),
        start + Duration::from_secs(11),
        lease
    ));
    assert_eq!(owner.last_seen, start + Duration::from_secs(10));
    assert_eq!(owner.sequence, 2); // A rejected replay does not reset the sequence/idle allowance.
    assert!(!account_queue_wait(
        &mut owner,
        start + Duration::from_secs(12),
        start + Duration::from_secs(12),
        lease
    ));
    assert!(account_queue_wait(
        &mut owner,
        start + Duration::from_secs(15),
        start + Duration::from_secs(20),
        lease
    ));
    assert_eq!(owner.last_seen, start + Duration::from_secs(10));
}
#[test]
fn authenticated_owners_are_isolated_and_replay_wrong_position_and_capacity_do_not_advance() {
    let (a, clients, stop, worker) = lab(Fake::default(), limits());
    let one = &clients[0];
    let two = &clients[1];
    let third = &clients[2];
    assert_eq!(call(one, a, 1, Command::Open).code, Code::Opened);
    assert_eq!(call(two, a, 1, Command::Open).code, Code::Opened);
    assert_eq!(call(third, a, 1, Command::Open).code, Code::Denied);
    assert_eq!(call(one, a, 2, Command::Next(0)).position, 1);
    assert_eq!(call(one, a, 2, Command::Next(1)).code, Code::Replay);
    assert_eq!(call(one, a, 3, Command::Next(0)).code, Code::WrongPosition);
    assert_eq!(call(two, a, 2, Command::Status).position, 0);
    assert_eq!(call(one, a, 4, Command::Status).position, 1);
    assert_eq!(call(one, a, 5, Command::Cancel).code, Code::Cancelled);
    assert_eq!(call(two, a, 3, Command::Status).code, Code::State);
    assert_eq!(call(third, a, 2, Command::Open).code, Code::Opened);
    stop.store(true, Ordering::Release);
    let (stats, fake) = worker.join().unwrap();
    assert_eq!(stats.replayed, 1);
    assert_eq!(stats.dispatch.len() as u64, stats.processed);
    assert!(stats.dispatch.len() <= limits().accepted);
    assert_eq!(
        stats.dispatch.iter().map(|s| s.owner_ordinal).max(),
        Some(3)
    );
    assert_eq!(
        stats
            .dispatch
            .iter()
            .filter(|s| s.code == Code::Token)
            .count(),
        1
    );
    assert!(
        stats
            .dispatch
            .iter()
            .all(|s| s.queue_ms.is_finite() && s.backend_ms.is_finite())
    );
    assert!(
        stats
            .dispatch
            .iter()
            .filter(|s| s.owner_ordinal == 1)
            .map(|s| s.sequence)
            .collect::<Vec<_>>()
            .windows(2)
            .all(|w| w[0] < w[1])
    );
    assert!(fake.positions.is_empty());
}
#[test]
fn untrusted_cert_and_expert_alpn_cannot_reach_backend_and_idle_context_expires() {
    let mut l = limits();
    l.idle_lease = Duration::from_millis(100);
    let (a, clients, stop, worker) = lab(Fake::default(), l);
    assert!(
        clients[0]
            .invoke(
                a,
                &mesh_protocol::Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .is_err()
    );
    let bad = &clients[3];
    assert!(invoke(bad, a, 1, Command::Open, Duration::from_secs(1)).is_err());
    assert_eq!(call(&clients[0], a, 1, Command::Open).code, Code::Opened);
    thread::sleep(Duration::from_millis(160));
    assert_eq!(call(&clients[0], a, 2, Command::Status).code, Code::NotOpen);
    stop.store(true, Ordering::Release);
    let (stats, fake) = worker.join().unwrap();
    assert!(stats.tls_failures >= 2);
    assert_eq!(stats.expired, 1);
    assert!(fake.positions.is_empty());
}
#[test]
fn duplicate_inflight_owner_is_busy() {
    let entered = Arc::new(AtomicBool::new(false));
    let mut l = limits();
    l.reply_timeout = Duration::from_secs(2);
    let fake = Fake {
        delay: Duration::from_millis(350),
        entered: Some(entered.clone()),
        ..Fake::default()
    };
    let (a, clients, stop, worker) = lab(fake, l);
    let client = clients[0].clone();
    assert_eq!(call(&client, a, 1, Command::Open).code, Code::Opened);
    let running =
        thread::spawn(move || invoke(&client, a, 2, Command::Next(0), Duration::from_secs(2)));
    let start = Instant::now();
    while !entered.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(2));
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(call(&clients[0], a, 3, Command::Status).code, Code::Busy);
    assert_eq!(running.join().unwrap().unwrap().code, Code::Token);
    assert_eq!(call(&clients[0], a, 4, Command::Status).position, 1);
    stop.store(true, Ordering::Release);
    let (stats, fake) = worker.join().unwrap();
    assert!(stats.busy >= 1);
    assert!(fake.positions.is_empty());
}
#[test]
fn timed_out_work_is_cleaned_after_nonpreemptible_callback() {
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut l = limits();
    l.reply_timeout = Duration::from_millis(50);
    let fake = Fake {
        delay: Duration::from_millis(250),
        cancelled: Some(cancelled.clone()),
        ..Fake::default()
    };
    let (a, clients, stop, worker) = lab(fake, l);
    assert_eq!(call(&clients[0], a, 1, Command::Open).code, Code::Opened);
    assert!(invoke(&clients[0], a, 2, Command::Next(0), Duration::from_secs(2)).is_err());
    let start = Instant::now();
    while !cancelled.load(Ordering::Acquire) {
        assert!(start.elapsed() < Duration::from_secs(3));
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(call(&clients[0], a, 3, Command::Status).code, Code::NotOpen);
    stop.store(true, Ordering::Release);
    let (stats, fake) = worker.join().unwrap();
    assert!(stats.abandoned >= 1);
    assert!(fake.positions.is_empty());
}
#[test]
fn limits_and_full_command_queue_reject_without_backend_work() {
    let mut l = limits();
    l.queue = 0;
    assert!(l.validate().is_err());
    l = limits();
    l.connections = 9;
    assert!(l.validate().is_err());
    let server = identity();
    let client = identity();
    let tls = TlsTransport::from_der(server.0.clone(), server.1, client.0.clone()).unwrap();
    let client = TlsTransport::from_der(client.0, client.1, server.0).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, _rx) = mpsc::sync_channel(1);
    let (reply, _response) = mpsc::sync_channel(1);
    tx.try_send(Task {
        owner: [0; 32],
        sequence: 1,
        command: Command::Open,
        reply,
        abandoned: Arc::new(AtomicBool::new(false)),
        queued: Instant::now(),
    })
    .unwrap();
    let worker = thread::spawn(move || {
        let counters = Counters::default();
        connection(
            &tls,
            listener.accept().unwrap().0,
            limits(),
            &tx,
            Arc::new(Mutex::new(HashSet::new())),
            &counters,
        )
        .unwrap();
        counters.busy.load(Ordering::Relaxed)
    });
    assert_eq!(call(&client, address, 1, Command::Open).code, Code::Busy);
    assert_eq!(worker.join().unwrap(), 1);
}
