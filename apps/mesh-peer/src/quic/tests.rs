use super::*;
use mesh_engine::{Config, ReferenceBackend};

#[cfg(feature = "real-model")]
#[test]
fn disjoint_gated_catalogs_match_scalar_oracle_over_reused_quic_session() {
    exercise_real_quic(false);
}
#[cfg(feature = "real-model")]
#[test]
fn resident_optimized_shards_stay_in_ram_after_files_are_removed_over_quic() {
    exercise_real_quic(true);
}
#[cfg(feature = "real-model")]
fn exercise_real_quic(resident: bool) {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf, sync::atomic::AtomicU64};

    // Hand-authored Safetensors, not downloaded model weights. Each peer has
    // exactly one expert; both are selected with equal router weights.
    fn tensor_file(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for value in values {
                data.extend(value.to_le_bytes());
            }
            header.insert(
                (*name).into(),
                json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]}),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        [(header.len() as u64).to_le_bytes().to_vec(), header, data].concat()
    }
    struct Files(PathBuf);
    impl Drop for Files {
        fn drop(&mut self) {
            for id in 0..2 {
                let root = self.0.join(id.to_string());
                for name in [
                    "router.safetensors".into(),
                    "catalog.json".into(),
                    format!("expert-{id}.safetensors"),
                ] {
                    let _ = fs::remove_file(root.join(name));
                }
                let _ = fs::remove_dir(root);
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "mesh-gated-quic-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir(&root).unwrap();
    let files = Files(root);
    let router = tensor_file(&[("router", vec![2, 1], vec![0., 0.])]);
    let experts: Vec<_> = (0..2)
        .map(|id| {
            tensor_file(&[
                ("gate", vec![1, 1], vec![1.]),
                ("up", vec![1, 1], vec![1.]),
                ("down", vec![1, 1], vec![id as f32 + 1.]),
            ])
        })
        .collect();
    let digest = |data: &[u8]| format!("{:x}", Sha256::digest(data));
    let catalog = json!({"format":"mesh-gated-catalog-v1","model":"hand-authored-quic-test","revision":"1","normalization":"full-softmax","input_size":1,"hidden_size":1,"total_experts":2,"top_k":2,"router":{"sha256":digest(&router),"names":["router"]},"experts":{"0":{"sha256":digest(&experts[0]),"names":["gate","up","down"]},"1":{"sha256":digest(&experts[1]),"names":["gate","up","down"]}}});
    for (id, expert) in experts.iter().enumerate() {
        let root = files.0.join(id.to_string());
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("catalog.json"),
            serde_json::to_vec(&catalog).unwrap(),
        )
        .unwrap();
        fs::write(root.join("router.safetensors"), &router).unwrap();
        fs::write(root.join(format!("expert-{id}.safetensors")), expert).unwrap();
    }
    let (a, b) = pair();
    let make = |id, tls: &TlsTransport| {
        let mut catalog =
            mesh_model::RealCatalog::open(&files.0.join(format!("{id}")), 4096, 24).unwrap();
        catalog.set_profiling(true);
        if resident {
            Peer::with_resident_real_experts(
                catalog,
                vec![id],
                tls,
                mesh_model::ExpertPolicy::F32(mesh_engine::gated::GatedKernel::MatrixMultiply),
            )
            .unwrap()
        } else {
            Peer::with_real_experts(catalog, vec![id], tls).unwrap()
        }
    };
    let local = make(0, &a);
    let remote = Arc::new(make(1, &b));
    if resident {
        for id in 0..2 {
            fs::remove_file(
                files
                    .0
                    .join(id.to_string())
                    .join(format!("expert-{id}.safetensors")),
            )
            .unwrap();
        }
    }
    let server = Arc::new(endpoint(&b));
    let address = server.local_addr().unwrap();
    struct Worker {
        server: Arc<QuicTransport>,
        join: Option<std::thread::JoinHandle<io::Result<()>>>,
    }
    impl Drop for Worker {
        fn drop(&mut self) {
            self.server
                .endpoint
                .close(VarInt::from_u32(0), b"test finished");
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }
    let serving = Arc::clone(&server);
    let serving_peer = Arc::clone(&remote);
    let mut worker = Worker {
        server,
        join: Some(std::thread::spawn(move || {
            serving.serve(&serving_peer, 1, Duration::from_secs(3))
        })),
    };
    let transport = endpoint(&a);
    let advertisement = local
        .describe_with(&transport, address, Duration::from_secs(2))
        .unwrap();
    for x in [1_f32, -1., 0.] {
        let result = local
            .infer_advertised_with(
                &transport,
                address,
                &[x],
                Duration::from_secs(2),
                &advertisement,
            )
            .unwrap();
        let expected = 1.5 * f64::from(x).powi(2) / (1. + (-f64::from(x)).exp());
        assert_eq!(result.remote_experts, 1);
        assert_eq!(result.output.len(), 1);
        assert!((f64::from(result.output[0]) - expected).abs() < 1e-6);
    }
    let stats = transport.stats().unwrap();
    assert_eq!(stats.connections, 1);
    assert_eq!(stats.reused_requests, stats.requests - 1);
    transport.disconnect().unwrap();
    worker.join.take().unwrap().join().unwrap().unwrap();
    if resident {
        for peer in [&local, remote.as_ref()] {
            let stats = peer.model().real_stats().unwrap().unwrap();
            assert_eq!(
                stats.backend,
                mesh_model::SelectedExpertBackend::F32(
                    mesh_engine::gated::GatedKernel::MatrixMultiply
                )
            );
            assert_eq!(stats.cache.misses, 1);
            assert_eq!(stats.cache.evictions, 0);
            assert_eq!(stats.profile.unwrap().load.source_read.calls, 1);
            assert_eq!(stats.resident.unwrap().expert_ids.len(), 1);
        }
    }
}

fn certificate() -> (Vec<u8>, Vec<u8>) {
    let key = rcgen::KeyPair::generate().unwrap();
    let cert = rcgen::CertificateParams::new(vec!["mesh-peer".into()])
        .unwrap()
        .self_signed(&key)
        .unwrap();
    (cert.der().to_vec(), key.serialize_der())
}
fn pair() -> (TlsTransport, TlsTransport) {
    let (a, ak) = certificate();
    let (b, bk) = certificate();
    (
        TlsTransport::from_der(a.clone(), ak, b.clone()).unwrap(),
        TlsTransport::from_der(b, bk, a).unwrap(),
    )
}
fn peer(tls: &TlsTransport) -> Peer {
    Peer::new(Config {
        experts: 4,
        input_size: 8,
        hidden_size: 16,
        ..Config::default()
    })
    .unwrap()
    .authenticated(tls)
}
fn endpoint(tls: &TlsTransport) -> QuicTransport {
    QuicTransport::bind("127.0.0.1:0".parse().unwrap(), tls).unwrap()
}
async fn accept(transport: &QuicTransport) -> Connection {
    tokio::time::timeout(Duration::from_secs(3), async {
        transport.endpoint.accept().await.unwrap().await.unwrap()
    })
    .await
    .unwrap()
}
#[test]
fn explicit_trust_pool_accepts_two_quic_clients_and_rejects_unlisted_client() {
    // Closing the endpoint wakes the otherwise unbounded incoming accept if an
    // assertion fails before all three connections have reached the server.
    struct Worker {
        endpoint: Endpoint,
        join: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for Worker {
        fn drop(&mut self) {
            self.endpoint.close(VarInt::from_u32(0), b"test finished");
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }
    let (a, ak) = certificate();
    let (b, bk) = certificate();
    let (c, ck) = certificate();
    let (d, dk) = certificate();
    let pool = crate::tls::TlsPeerSet::from_der(a.clone(), ak, vec![b.clone(), c.clone()]).unwrap();
    let server = endpoint(pool.server_transport());
    let address = server.local_addr().unwrap();
    let remote = peer(pool.server_transport());
    let client_b = endpoint(&TlsTransport::from_der(b, bk, a.clone()).unwrap());
    let client_c = endpoint(&TlsTransport::from_der(c, ck, a.clone()).unwrap());
    let unlisted = endpoint(&TlsTransport::from_der(d, dk, a).unwrap());
    let stop = server.endpoint.clone();
    let (finished_tx, finished_rx) = std::sync::mpsc::sync_channel(1);
    let _worker = Worker {
        endpoint: stop,
        join: Some(std::thread::spawn(move || {
            let result = server.serve(&remote, 3, Duration::from_secs(2));
            let _ = finished_tx.send(result);
        })),
    };
    for (index, client) in [&client_b, &client_c].into_iter().enumerate() {
        let request_id = index as u64 + 1;
        assert_eq!(
            client
                .invoke(
                    address,
                    &Message::Ping { request_id },
                    Duration::from_secs(2)
                )
                .unwrap(),
            Message::Pong { request_id }
        );
        // Explicit disconnect lets the sequential server admit the next client.
        client.disconnect().unwrap();
    }
    assert!(
        unlisted
            .invoke(
                address,
                &Message::Ping { request_id: 3 },
                Duration::from_secs(2)
            )
            .is_err()
    );
    unlisted.disconnect().unwrap();
    finished_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("QUIC pool server did not finish within its test deadline")
        .unwrap();
}
#[test]
fn trusted_quic_matches_and_reuses_connection() {
    let (a, b) = pair();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let local = peer(&a);
    let remote = peer(&b);
    let worker =
        std::thread::spawn(move || server.serve(&remote, 1, Duration::from_secs(2)).unwrap());
    let input = local.model().input();
    let mut first_setup = None;
    for _ in 0..2 {
        let report = local
            .infer_remote_report_with(&client, address, &input, Duration::from_secs(2))
            .unwrap();
        assert_eq!(report.remote_experts, 2);
        let setup = client.stats().unwrap().setup_us;
        assert!(setup > 0.0);
        assert_eq!(*first_setup.get_or_insert(setup), setup);
        assert_eq!(
            report.output,
            local.model().infer(&input, &ReferenceBackend).unwrap()
        );
    }
    let stats = client.stats().unwrap();
    assert!(stats.tcp_connect_us.is_none());
    assert_eq!(
        (stats.connections, stats.requests, stats.reused_requests),
        (1, 6, 5)
    );
    client.disconnect().unwrap();
    worker.join().unwrap();
}
#[test]
fn malformed_and_truncated_responses_discard_connection_without_retry() {
    let (a, b) = pair();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let worker = std::thread::spawn(move || {
        server.runtime().block_on(async {
            for bad in [u32::MAX.to_be_bytes().to_vec(), vec![0, 0, 0, 15, 2], {
                let mut bytes = mesh_protocol::encode(&Message::Pong { request_id: 3 }).unwrap();
                bytes.push(0);
                bytes
            }] {
                let connection = accept(&server).await;
                server.verify(&connection).unwrap();
                let (mut send, mut recv) = connection.accept_bi().await.unwrap();
                read_frame(&mut recv).await.unwrap();
                send.write_all(&bad).await.unwrap();
                send.finish().unwrap();
                let _ = tokio::time::timeout(Duration::from_secs(2), connection.closed()).await;
            }
            let connection = accept(&server).await;
            let (mut send, mut recv) = connection.accept_bi().await.unwrap();
            let request = read_frame(&mut recv).await.unwrap();
            send.write_all(
                &mesh_protocol::encode(&Message::Pong {
                    request_id: request.request_id(),
                })
                .unwrap(),
            )
            .await
            .unwrap();
            send.finish().unwrap();
            let _ = tokio::time::timeout(Duration::from_secs(2), connection.closed()).await;
        })
    });
    for id in 1..=3 {
        assert!(
            client
                .invoke(
                    address,
                    &Message::Ping { request_id: id },
                    Duration::from_secs(2)
                )
                .is_err()
        );
        assert!(client.state.lock().unwrap().live.is_none());
    }
    assert_eq!(
        (
            client.stats().unwrap().requests,
            client.stats().unwrap().failures
        ),
        (3, 3)
    );
    assert_eq!(
        client
            .invoke(
                address,
                &Message::Ping { request_id: 4 },
                Duration::from_secs(2)
            )
            .unwrap(),
        Message::Pong { request_id: 4 }
    );
    client.disconnect().unwrap();
    worker.join().unwrap();
}
#[test]
fn near_expiry_reconnects_and_preserves_the_new_request_budget() {
    let (a, b) = pair();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let worker = std::thread::spawn(move || {
        server.runtime().block_on(async {
            let first = accept(&server).await;
            let (mut send, mut recv) = first.accept_bi().await.unwrap();
            assert_eq!(read_frame(&mut recv).await.unwrap().request_id(), 1);
            send.write_all(&mesh_protocol::encode(&Message::Pong { request_id: 1 }).unwrap())
                .await
                .unwrap();
            send.finish().unwrap();
            tokio::time::timeout(Duration::from_secs(3), first.closed())
                .await
                .unwrap();
            let second = accept(&server).await;
            let (mut send, mut recv) = second.accept_bi().await.unwrap();
            assert_eq!(read_frame(&mut recv).await.unwrap().request_id(), 2);
            tokio::time::sleep(Duration::from_millis(120)).await;
            send.write_all(&mesh_protocol::encode(&Message::Pong { request_id: 2 }).unwrap())
                .await
                .unwrap();
            send.finish().unwrap();
            let _ = tokio::time::timeout(Duration::from_secs(3), second.closed()).await;
        });
    });
    client
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(2),
        )
        .unwrap();
    {
        let mut state = client.state.lock().unwrap();
        let live = state.live.as_mut().unwrap();
        live.created = Instant::now() - MAX_SESSION_AGE + Duration::from_millis(80);
        live.reuse_until = Instant::now() + Duration::from_secs(2);
    }
    let response = client.invoke(
        address,
        &Message::Ping { request_id: 2 },
        Duration::from_secs(2),
    );
    client.disconnect().unwrap();
    worker.join().unwrap();
    assert_eq!(response.unwrap(), Message::Pong { request_id: 2 });
    let stats = client.stats().unwrap();
    assert_eq!(
        (
            stats.connections,
            stats.requests,
            stats.reused_requests,
            stats.failures
        ),
        (2, 2, 0, 0)
    );
}
#[test]
fn reused_correlation_mismatch_drops_session() {
    let (a, b) = pair();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let worker = std::thread::spawn(move || {
        server.runtime().block_on(async {
            let connection = accept(&server).await;
            let (mut send, mut recv) = connection.accept_bi().await.unwrap();
            read_frame(&mut recv).await.unwrap();
            send.write_all(&mesh_protocol::encode(&Message::Pong { request_id: 999 }).unwrap())
                .await
                .unwrap();
            send.finish().unwrap();
            let _ = tokio::time::timeout(Duration::from_secs(2), connection.closed()).await;
        })
    });
    assert!(
        client
            .invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_secs(2)
            )
            .unwrap_err()
            .to_string()
            .contains("request ID mismatch")
    );
    assert!(client.state.lock().unwrap().live.is_none());
    assert_eq!(client.stats().unwrap().requests, 1);
    worker.join().unwrap();
}
#[test]
fn wrong_alpn_and_untrusted_client_are_rejected() {
    for wrong_alpn in [true, false] {
        let (ac, ak) = certificate();
        let (bc, bk) = certificate();
        let a = TlsTransport::from_der(ac.clone(), ak, bc.clone()).unwrap();
        let b = TlsTransport::from_der(bc.clone(), bk, ac).unwrap();
        let server = endpoint(&b);
        let address = server.local_addr().unwrap();
        let remote = peer(&b);
        let mut bad = if wrong_alpn {
            a.clone()
        } else {
            let (c, ck) = certificate();
            TlsTransport::from_der(c, ck, bc).unwrap()
        };
        if wrong_alpn {
            let mut config = (*bad.client).clone();
            config.alpn_protocols = vec![b"wrong".to_vec()];
            bad.client = Arc::new(config);
        }
        let client = endpoint(&bad);
        let worker =
            std::thread::spawn(move || server.serve(&remote, 1, Duration::from_secs(2)).unwrap());
        assert!(
            client
                .invoke(
                    address,
                    &Message::Ping { request_id: 1 },
                    Duration::from_secs(2)
                )
                .is_err()
        );
        worker.join().unwrap();
    }
}
#[test]
fn runtime_drop_inside_async_context_is_safe_and_busy_admission_is_bounded() {
    let (a, _) = pair();
    let transport = endpoint(&a);
    let guard = transport.state.lock().unwrap();
    assert_eq!(
        transport
            .invoke(
                "127.0.0.1:1".parse().unwrap(),
                &Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    drop(guard);
    let outer = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    outer.block_on(async {
        assert_eq!(
            transport
                .invoke(
                    "127.0.0.1:1".parse().unwrap(),
                    &Message::Ping { request_id: 1 },
                    Duration::from_secs(1)
                )
                .unwrap_err()
                .kind(),
            io::ErrorKind::Unsupported
        );
        drop(transport);
    });
}
#[test]
fn malformed_or_stalled_requests_release_server_for_next_connection() {
    let (a, b) = pair();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let remote = peer(&b);
    let worker = std::thread::spawn(move || {
        server
            .serve(&remote, 4, Duration::from_millis(200))
            .unwrap()
    });
    for bytes in [
        u32::MAX.to_be_bytes().to_vec(),
        vec![0, 0, 0, 15, 2],
        vec![0, 0],
    ] {
        client.runtime().block_on(async {
            tokio::time::timeout(Duration::from_secs(2), async {
                let connection = client
                    .endpoint
                    .connect(address, "mesh-peer")
                    .unwrap()
                    .await
                    .unwrap();
                client.verify(&connection).unwrap();
                let (mut send, _recv) = connection.open_bi().await.unwrap();
                send.write_all(&bytes).await.unwrap();
                if bytes.len() != 2 {
                    send.finish().unwrap();
                }
                connection.closed().await;
            })
            .await
            .unwrap();
        });
    }
    assert_eq!(
        client
            .invoke(
                address,
                &Message::Ping { request_id: 7 },
                Duration::from_secs(2)
            )
            .unwrap(),
        Message::Pong { request_id: 7 }
    );
    client.disconnect().unwrap();
    worker.join().unwrap();
}
#[test]
fn trusted_key_with_different_leaf_still_requires_exact_pin() {
    let (ac, ak) = certificate();
    let key = rcgen::KeyPair::generate().unwrap();
    let old = rcgen::CertificateParams::new(vec!["mesh-peer".into()])
        .unwrap()
        .self_signed(&key)
        .unwrap()
        .der()
        .to_vec();
    let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
    params.serial_number = Some(42.into());
    let renewed = params.self_signed(&key).unwrap().der().to_vec();
    assert_ne!(old, renewed);
    let a = TlsTransport::from_der(ac.clone(), ak, old).unwrap();
    let b = TlsTransport::from_der(renewed, key.serialize_der(), ac).unwrap();
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let remote = peer(&b);
    let worker =
        std::thread::spawn(move || server.serve(&remote, 1, Duration::from_secs(2)).unwrap());
    let error = client
        .invoke(
            address,
            &Message::Ping { request_id: 1 },
            Duration::from_secs(2),
        )
        .unwrap_err();
    assert!(error.to_string().contains("pin mismatch"), "{error}");
    worker.join().unwrap();
}
#[test]
fn quic_requires_client_certificate() {
    let (ac, ak) = certificate();
    let (bc, bk) = certificate();
    let mut a = TlsTransport::from_der(ac.clone(), ak, bc.clone()).unwrap();
    let b = TlsTransport::from_der(bc.clone(), bk, ac).unwrap();
    let mut roots = rustls::RootCertStore::empty();
    roots.add(CertificateDer::from(bc)).unwrap();
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    config.alpn_protocols = vec![b"mesh-moe/2".to_vec()];
    a.client = Arc::new(config);
    let client = endpoint(&a);
    let server = endpoint(&b);
    let address = server.local_addr().unwrap();
    let remote = peer(&b);
    let worker =
        std::thread::spawn(move || server.serve(&remote, 1, Duration::from_secs(2)).unwrap());
    assert!(
        client
            .invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_secs(2)
            )
            .is_err()
    );
    worker.join().unwrap();
}

#[test]
fn typed_quinn_timeouts_survive_wrappers_without_classifying_message_text() {
    let timeout = quinn::ConnectionError::TimedOut;
    assert_eq!(
        quic_io_error(timeout.clone()).kind(),
        io::ErrorKind::TimedOut
    );
    assert_eq!(
        quic_io_error(quinn::WriteError::ConnectionLost(timeout.clone())).kind(),
        io::ErrorKind::TimedOut
    );
    assert_eq!(
        quic_io_error(quinn::ReadError::ConnectionLost(timeout.clone())).kind(),
        io::ErrorKind::TimedOut
    );
    assert_eq!(
        quic_io_error(quinn::ReadExactError::ReadError(
            quinn::ReadError::ConnectionLost(timeout)
        ))
        .kind(),
        io::ErrorKind::TimedOut
    );
    assert_eq!(
        quic_io_error(quinn::ConnectionError::Reset).kind(),
        io::ErrorKind::Other
    );
    assert_eq!(
        quic_io_error(io::Error::other("TimedOut deadline timeout")).kind(),
        io::ErrorKind::Other
    );
}

#[test]
fn silent_udp_timeouts_discard_failed_setup_and_allow_explicit_recovery() {
    // Exercise Quinn's own idle deadline before the larger request deadline,
    // then the shorter application deadline. No real model or LAN benchmark.
    for (budget, context) in [
        (Duration::from_secs(8), "QUIC connection deadline"),
        (Duration::from_millis(30), "QUIC request deadline"),
    ] {
        let (a, b) = pair();
        let client = endpoint(&a);
        let silent = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let address = silent.local_addr().unwrap();
        let started = Instant::now();
        let error = client
            .invoke(address, &Message::Ping { request_id: 1 }, budget)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(error.to_string().contains(context), "{error}");
        assert!(started.elapsed() < budget + Duration::from_secs(1));
        let stats = client.stats().unwrap();
        assert_eq!(
            (
                stats.requests,
                stats.failures,
                stats.connections,
                stats.reused_requests
            ),
            (1, 1, 0, 0)
        );
        assert!(client.state.lock().unwrap().live.is_none());
        drop(silent);
        // Restart a real authenticated peer on exactly the previously silent port.
        let server = QuicTransport::bind(address, &b).unwrap();
        let remote = peer(&b);
        let stop = server.endpoint.clone();
        let (ready, started) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            ready.send(()).unwrap();
            // A pre-restart Initial can still be in flight. The serving limit
            // counts attempted handshakes, including failed ones, not requests.
            server.serve(&remote, 2, Duration::from_secs(2))
        });
        let readiness = started.recv_timeout(Duration::from_secs(3));
        if readiness.is_err() {
            stop.close(VarInt::from_u32(0), b"test startup failed");
            let _ = worker.join();
            panic!("recovery server did not start: {readiness:?}");
        }
        let response = client.invoke(
            address,
            &Message::Ping { request_id: 2 },
            Duration::from_secs(3),
        );
        client.disconnect().unwrap();
        stop.close(VarInt::from_u32(0), b"test complete");
        let served = worker.join().unwrap();
        assert!(
            matches!(response.as_ref(), Ok(Message::Pong { request_id: 2 })),
            "recovery after {context}: response={response:?}, server={served:?}"
        );
        if let Err(error) = served {
            // With no orphan handshake, stopping the helper wakes its second
            // bounded accept. Other server errors must still fail the test.
            assert_eq!(error.to_string(), "QUIC endpoint closed");
        }
        let stats = client.stats().unwrap();
        assert_eq!(
            (
                stats.requests,
                stats.failures,
                stats.connections,
                stats.reused_requests
            ),
            (2, 1, 1, 0)
        );
    }
}
