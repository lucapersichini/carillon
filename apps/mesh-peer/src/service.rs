//! Lifecycle-managed, sequential TLS server. Each accepted TCP connection counts
//! toward the limit, including rejected handshakes. No plaintext fallback,
//! persistent sessions or QUIC. Shutdown interrupts socket I/O, but cannot
//! preempt CPU execution or an expert's synchronous storage load: stop and Drop
//! wait for those operations to finish.
use crate::{Peer, invalid, tls::TlsTransport};
use std::{
    io,
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServerStats {
    pub accepted: u64,
    pub completed: u64,
    pub failed: u64,
}

struct Control {
    stopped: Arc<AtomicBool>,
    active: Mutex<Option<TcpStream>>,
}

pub struct ManagedTlsServer {
    address: SocketAddr,
    control: Arc<Control>,
    worker: Option<JoinHandle<io::Result<ServerStats>>>,
    result: Option<io::Result<ServerStats>>,
}

impl ManagedTlsServer {
    /// Returns only after a bounded worker-readiness handshake. The caller must
    /// bind the peer advertisement to `transport` before starting the service.
    pub fn start(
        peer: Arc<Peer>,
        transport: TlsTransport,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
    ) -> io::Result<Self> {
        if max_connections == 0 {
            return Err(invalid("invalid connection limit"));
        }
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        if peer.advertisement().peer_id != transport.local_id() {
            return Err(invalid("peer is not bound to its TLS identity"));
        }
        let address = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let control = Arc::new(Control {
            stopped: Arc::new(AtomicBool::new(false)),
            active: Mutex::new(None),
        });
        let worker_control = Arc::clone(&control);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("mesh-tls-server".into())
            .spawn(move || {
                ready_tx.send(()).map_err(io::Error::other)?;
                serve(
                    peer,
                    transport,
                    listener,
                    max_connections,
                    timeout,
                    worker_control,
                )
            })?;
        let mut server = Self {
            address,
            control,
            worker: Some(worker),
            result: None,
        };
        if let Err(error) = ready_rx.recv_timeout(Duration::from_secs(2)) {
            let _ = server.stop();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("TLS server readiness: {error}"),
            ));
        }
        Ok(server)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.address
    }

    pub fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Idempotent: joins once and returns the same final counters/error on later
    /// calls. An accepted connection interrupted by shutdown counts as failed.
    pub fn stop(&mut self) -> io::Result<ServerStats> {
        self.control.stopped.store(true, Ordering::Release);
        {
            let active = self
                .control
                .active
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(socket) = active.as_ref() {
                let _ = socket.shutdown(Shutdown::Both);
            }
        }
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            self.result = Some(
                worker
                    .join()
                    .unwrap_or_else(|_| Err(io::Error::other("TLS server worker panicked"))),
            );
        }
        match self
            .result
            .as_ref()
            .expect("worker joined before returning")
        {
            Ok(stats) => Ok(*stats),
            Err(error) => Err(io::Error::new(error.kind(), error.to_string())),
        }
    }
}

impl Drop for ManagedTlsServer {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn serve(
    peer: Arc<Peer>,
    transport: TlsTransport,
    listener: TcpListener,
    max_connections: usize,
    timeout: Duration,
    control: Arc<Control>,
) -> io::Result<ServerStats> {
    let mut stats = ServerStats::default();
    while stats.accepted < max_connections as u64 && !control.stopped.load(Ordering::Acquire) {
        let socket = match listener.accept() {
            Ok((socket, _)) => socket,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::park_timeout(Duration::from_millis(10));
                continue;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        stats.accepted += 1;
        // Windows accepted sockets may inherit the listener's nonblocking mode.
        socket.set_nonblocking(false)?;
        let cancel = socket.try_clone()?;
        {
            let mut active = control.active.lock().unwrap_or_else(|e| e.into_inner());
            // Synchronize installation with stop's shutdown to close the race
            // between accept and registration of the socket being served.
            if control.stopped.load(Ordering::Acquire) {
                let _ = socket.shutdown(Shutdown::Both);
                stats.failed += 1;
                break;
            }
            *active = Some(cancel);
        }
        let result = peer.serve_tls_connection(
            socket,
            timeout,
            &transport,
            false,
            Some(Arc::clone(&control.stopped)),
        );
        control
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        match result {
            Ok(()) => stats.completed += 1,
            Err(error) => {
                stats.failed += 1;
                tracing::warn!(%error, "managed authenticated peer request failed");
            }
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Transport;
    use mesh_engine::Config;
    use mesh_protocol::Message;
    use std::{io::Write, time::Instant};

    fn identity() -> (Vec<u8>, Vec<u8>) {
        let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()]).unwrap();
        params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let key = rcgen::KeyPair::generate().unwrap();
        (
            params.self_signed(&key).unwrap().der().to_vec(),
            key.serialize_der(),
        )
    }
    fn pair() -> (TlsTransport, TlsTransport) {
        let (ac, ak) = identity();
        let (bc, bk) = identity();
        (
            TlsTransport::from_der(ac.clone(), ak, bc.clone()).unwrap(),
            TlsTransport::from_der(bc, bk, ac).unwrap(),
        )
    }
    fn peer(tls: &TlsTransport) -> Arc<Peer> {
        Arc::new(
            Peer::new(Config {
                experts: 4,
                top_k: 2,
                input_size: 8,
                hidden_size: 16,
                ..Config::default()
            })
            .unwrap()
            .authenticated(tls),
        )
    }
    fn listener() -> TcpListener {
        TcpListener::bind("127.0.0.1:0").unwrap()
    }
    fn wait_until(mut predicate: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !predicate() {
            assert!(Instant::now() < deadline, "worker deadline exceeded");
            thread::sleep(Duration::from_millis(5));
        }
    }
    #[test]
    fn idle_shutdown_is_prompt_and_idempotent() {
        let (tls, _) = pair();
        let mut server =
            ManagedTlsServer::start(peer(&tls), tls, listener(), 2, Duration::from_secs(30))
                .unwrap();
        let started = Instant::now();
        assert_eq!(server.stop().unwrap(), ServerStats::default());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(server.is_finished());
        assert_eq!(server.stop().unwrap(), ServerStats::default());
        assert!(
            TcpStream::connect_timeout(&server.local_addr(), Duration::from_millis(200)).is_err()
        );
    }
    #[test]
    fn stop_and_drop_interrupt_stalled_handshakes() {
        for explicitly_stop in [true, false] {
            let (tls, _) = pair();
            let mut server =
                ManagedTlsServer::start(peer(&tls), tls, listener(), 2, Duration::from_secs(30))
                    .unwrap();
            let mut socket =
                TcpStream::connect_timeout(&server.local_addr(), Duration::from_secs(1)).unwrap();
            wait_until(|| server.control.active.lock().unwrap().is_some());
            let started = Instant::now();
            if explicitly_stop {
                assert_eq!(
                    server.stop().unwrap(),
                    ServerStats {
                        accepted: 1,
                        completed: 0,
                        failed: 1
                    }
                );
            }
            drop(server);
            assert!(started.elapsed() < Duration::from_secs(1));
            socket
                .set_read_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            let result = std::io::Read::read(&mut socket, &mut [0]);
            match result {
                Ok(0) => {}
                Err(error) => assert!(
                    matches!(
                        error.kind(),
                        io::ErrorKind::ConnectionReset
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::NotConnected
                    ),
                    "expected closed socket, got {error}"
                ),
                Ok(count) => panic!("unexpected handshake bytes after stop: {count}"),
            }
        }
    }
    #[test]
    fn limits_and_identity_are_checked_before_starting() {
        let (tls, _) = pair();
        let unbound = Arc::new(Peer::new(Config::default()).unwrap());
        assert!(
            ManagedTlsServer::start(unbound, tls.clone(), listener(), 1, Duration::from_secs(1))
                .is_err()
        );
        for (limit, timeout) in [
            (0, Duration::from_secs(1)),
            (1, Duration::ZERO),
            (1, Duration::from_secs(61)),
        ] {
            assert!(
                ManagedTlsServer::start(peer(&tls), tls.clone(), listener(), limit, timeout)
                    .is_err()
            );
        }
    }
    #[test]
    fn failed_tls_counts_toward_limit_and_valid_session_still_works() {
        let (tls, client) = pair();
        let mut server =
            ManagedTlsServer::start(peer(&tls), tls, listener(), 2, Duration::from_secs(2))
                .unwrap();
        let mut plaintext =
            TcpStream::connect_timeout(&server.local_addr(), Duration::from_secs(1)).unwrap();
        plaintext.write_all(b"not TLS").unwrap();
        let _ = plaintext.shutdown(Shutdown::Both);
        assert_eq!(
            client
                .invoke(
                    server.local_addr(),
                    &Message::Ping { request_id: 42 },
                    Duration::from_secs(2)
                )
                .unwrap(),
            Message::Pong { request_id: 42 }
        );
        wait_until(|| server.is_finished());
        assert_eq!(
            server.stop().unwrap(),
            ServerStats {
                accepted: 2,
                completed: 1,
                failed: 1
            }
        );
    }
    #[test]
    fn polling_preserves_absolute_read_deadline() {
        let listener = listener();
        let _client =
            TcpStream::connect_timeout(&listener.local_addr().unwrap(), Duration::from_secs(1))
                .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let mut stream = crate::DeadlineStream::new(socket, Duration::from_millis(70))
            .unwrap()
            .with_cancellation(Some(Arc::new(AtomicBool::new(false))));
        let started = Instant::now();
        let error = std::io::Read::read(&mut stream, &mut [0]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() >= Duration::from_millis(60));
        assert!(started.elapsed() < Duration::from_secs(1));
    }
    #[test]
    fn shutdown_interrupts_authenticated_client_stalling_before_request() {
        let (tls, client) = pair();
        let mut server =
            ManagedTlsServer::start(peer(&tls), tls, listener(), 2, Duration::from_secs(30))
                .unwrap();
        let _session = client
            .connect(server.local_addr(), Duration::from_secs(2))
            .unwrap();
        let started = Instant::now();
        assert_eq!(
            server.stop().unwrap(),
            ServerStats {
                accepted: 1,
                completed: 0,
                failed: 1
            }
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
