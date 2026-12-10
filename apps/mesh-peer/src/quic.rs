//! Experimental synchronous adapter over one long-lived Tokio/Quinn endpoint.
//! Sequential admission, mandatory mTLS, bounded frames and no automatic replay.
use crate::{
    Peer, Transport, invalid,
    session::{MAX_SESSION_AGE, MAX_SESSION_REQUESTS, SessionStats, admits_budget},
    tls::TlsTransport,
};
use mesh_protocol::{Advertisement, MAX_FRAME, Message};
use quinn::{
    Connection, Endpoint, RecvStream, VarInt,
    crypto::rustls::{QuicClientConfig, QuicServerConfig},
};
use rustls::pki_types::CertificateDer;
use std::{
    io,
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::runtime::Runtime;
const FRAME_BYTES: usize = MAX_FRAME + 4;
fn outside_runtime() -> io::Result<()> {
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "blocking QUIC adapter requires a non-async caller",
        ));
    }
    Ok(())
}
fn timeout_valid(timeout: Duration) -> io::Result<()> {
    if timeout.is_zero() || timeout > MAX_SESSION_AGE {
        return Err(invalid("timeout must be 1ns..60s"));
    }
    Ok(())
}
// Inspect typed Quinn causes, including read/write wrappers. Error text must not
// decide whether an operation timed out; busy/admission errors stay separate.
fn quic_io_error(error: impl std::error::Error + Send + Sync + 'static) -> io::Error {
    let mut cause: &(dyn std::error::Error + 'static) = &error;
    loop {
        if matches!(
            cause.downcast_ref::<quinn::ConnectionError>(),
            Some(quinn::ConnectionError::TimedOut)
        ) {
            return io::Error::new(
                io::ErrorKind::TimedOut,
                format!("QUIC connection deadline: {error}"),
            );
        }
        match cause.source() {
            Some(source) => cause = source,
            None => return io::Error::other(error),
        }
    }
}
fn transport_config() -> quinn::TransportConfig {
    let mut config = quinn::TransportConfig::default();
    // Bounded transport credit while FIN acknowledgements retire streams.
    // Application dispatch remains sequential, without spawned request tasks.
    config.max_concurrent_bidi_streams(VarInt::from_u32(4));
    config.max_concurrent_uni_streams(VarInt::from_u32(0));
    config.stream_receive_window(VarInt::from_u32(FRAME_BYTES as u32));
    config.receive_window(VarInt::from_u32((FRAME_BYTES * 2) as u32));
    config.send_window((FRAME_BYTES * 2) as u64);
    config.max_idle_timeout(Some(VarInt::from_u32(2000).into()));
    config.datagram_receive_buffer_size(None);
    config.datagram_send_buffer_size(0);
    config
}
struct Live {
    connection: Connection,
    address: SocketAddr,
    created: Instant,
    reuse_until: Instant,
    requests: usize,
}
#[derive(Default)]
struct State {
    live: Option<Live>,
    stats: SessionStats,
}
pub struct QuicTransport {
    endpoint: Endpoint,
    tls: TlsTransport,
    state: Mutex<State>,
    serving: Mutex<()>,
    runtime: Option<Runtime>,
}
impl QuicTransport {
    pub fn bind(address: SocketAddr, tls: &TlsTransport) -> io::Result<Self> {
        outside_runtime()?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let mut server = quinn::ServerConfig::with_crypto(Arc::new(
            QuicServerConfig::try_from((*tls.server).clone()).map_err(io::Error::other)?,
        ));
        server.transport = Arc::new(transport_config());
        server.migration(false);
        server.max_incoming(16);
        server.incoming_buffer_size(64 * 1024);
        server.incoming_buffer_size_total(1024 * 1024);
        let mut client = quinn::ClientConfig::new(Arc::new(
            QuicClientConfig::try_from((*tls.client).clone()).map_err(io::Error::other)?,
        ));
        client.transport_config(Arc::new(transport_config()));
        let endpoint = {
            let _guard = runtime.enter();
            let mut endpoint = Endpoint::server(server, address)?;
            endpoint.set_default_client_config(client);
            endpoint
        };
        Ok(Self {
            endpoint,
            tls: tls.clone(),
            state: Mutex::new(State::default()),
            serving: Mutex::new(()),
            runtime: Some(runtime),
        })
    }
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.endpoint.local_addr()
    }
    fn runtime(&self) -> &Runtime {
        self.runtime
            .as_ref()
            .expect("runtime is present until Drop")
    }
    pub fn stats(&self) -> io::Result<SessionStats> {
        Ok(self
            .state
            .lock()
            .map_err(|_| io::Error::other("QUIC state poisoned"))?
            .stats)
    }
    pub fn disconnect(&self) -> io::Result<()> {
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "QUIC busy"))?;
        if let Some(live) = state.live.take() {
            live.connection
                .close(VarInt::from_u32(0), b"explicit close");
        }
        Ok(())
    }
    fn verify(&self, connection: &Connection) -> io::Result<()> {
        self.verify_mode(connection, false)
    }
    fn verify_mode(&self, connection: &Connection, incoming: bool) -> io::Result<()> {
        let identity = connection
            .peer_identity()
            .ok_or_else(|| invalid("missing QUIC certificate"))?
            .downcast::<Vec<CertificateDer<'static>>>()
            .map_err(|_| invalid("invalid QUIC identity type"))?;
        let handshake = connection
            .handshake_data()
            .ok_or_else(|| invalid("missing QUIC handshake"))?
            .downcast::<quinn::crypto::rustls::HandshakeData>()
            .map_err(|_| invalid("invalid QUIC handshake type"))?;
        if incoming {
            self.tls
                .verify_client_peer(Some(&identity), handshake.protocol.as_deref())
        } else {
            self.tls
                .verify_peer(Some(&identity), handshake.protocol.as_deref())
        }
    }
    pub fn serve(&self, peer: &Peer, max_connections: usize, timeout: Duration) -> io::Result<()> {
        outside_runtime()?;
        timeout_valid(timeout)?;
        if max_connections == 0 || max_connections > 1_000_000 {
            return Err(invalid("invalid QUIC connection limit"));
        }
        if peer.advertisement().peer_id != self.tls.local_id() {
            return Err(invalid("peer not bound to QUIC identity"));
        }
        let _gate = self
            .serving
            .try_lock()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "QUIC server busy"))?;
        self.runtime().block_on(async {
            for _ in 0..max_connections {
                let incoming = self
                    .endpoint
                    .accept()
                    .await
                    .ok_or_else(|| io::Error::other("QUIC endpoint closed"))?;
                let handshake = tokio::time::timeout(timeout, incoming).await;
                let connection = match handshake {
                    Ok(Ok(c)) => c,
                    other => {
                        tracing::warn!(?other, "QUIC handshake failed");
                        continue;
                    }
                };
                if let Err(error) = self.verify_mode(&connection, true) {
                    connection.close(VarInt::from_u32(1), b"unauthorized");
                    tracing::warn!(%error,"QUIC identity rejected");
                    continue;
                }
                let expires = Instant::now() + MAX_SESSION_AGE;
                let result = self
                    .serve_connection(peer, &connection, timeout, expires)
                    .await;
                if let Err(error) = result {
                    tracing::warn!(%error,"QUIC session failed");
                }
                connection.close(VarInt::from_u32(0), b"session complete");
            }
            // Flush final close packets before the synchronous endpoint is destroyed.
            let _ =
                tokio::time::timeout(Duration::from_millis(100), self.endpoint.wait_idle()).await;
            Ok(())
        })
    }
    async fn serve_connection(
        &self,
        peer: &Peer,
        connection: &Connection,
        timeout: Duration,
        expires: Instant,
    ) -> io::Result<()> {
        for index in 0..MAX_SESSION_REQUESTS {
            let deadline = (Instant::now() + timeout).min(expires);
            let operation = async {
                let (mut send, mut recv) = match connection.accept_bi().await {
                    Ok(streams) => streams,
                    Err(_) if connection.close_reason().is_some() => return Ok(false),
                    Err(e) => return Err(quic_io_error(e)),
                };
                let request = read_frame(&mut recv).await?;
                let response = mesh_protocol::encode(&peer.handle(request))?;
                send.write_all(&response).await.map_err(quic_io_error)?;
                send.finish().map_err(quic_io_error)?;
                // Only at the cap: let the final response be acknowledged before closing.
                if index + 1 == MAX_SESSION_REQUESTS {
                    send.stopped().await.map_err(quic_io_error)?;
                }
                Ok(true)
            };
            match tokio::time::timeout_at(deadline.into(), operation).await {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => return Ok(()),
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "QUIC request deadline",
                    ));
                }
            }
        }
        Ok(())
    }
}
impl Drop for QuicTransport {
    fn drop(&mut self) {
        self.endpoint.close(VarInt::from_u32(0), b"endpoint closed");
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}
async fn read_frame(recv: &mut RecvStream) -> io::Result<Message> {
    let mut header = [0; 4];
    recv.read_exact(&mut header).await.map_err(quic_io_error)?;
    let length = u32::from_be_bytes(header) as usize;
    if !(15..=MAX_FRAME).contains(&length) {
        return Err(invalid("invalid QUIC frame length"));
    }
    let mut body = vec![0; length];
    recv.read_exact(&mut body).await.map_err(quic_io_error)?;
    let mut extra = [0; 1];
    if recv
        .read(&mut extra)
        .await
        .map_err(quic_io_error)?
        .is_some()
    {
        return Err(invalid("trailing QUIC frame bytes"));
    }
    mesh_protocol::decode(&body)
}
impl Transport for QuicTransport {
    fn invoke(
        &self,
        address: SocketAddr,
        message: &Message,
        timeout: Duration,
    ) -> io::Result<Message> {
        outside_runtime()?;
        timeout_valid(timeout)?;
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "QUIC busy"))?;
        state.stats.requests = state.stats.requests.saturating_add(1);
        let started = Instant::now();
        let previous = state.live.take();
        let reusable = previous.as_ref().is_some_and(|live| {
            live.address == address
                && live.requests < MAX_SESSION_REQUESTS
                && admits_budget(live.created, timeout)
                && Instant::now() < live.reuse_until
                && live.connection.close_reason().is_none()
        });
        // A server handles one connection at a time. An uncapped retired
        // connection must release that slot before another handshake starts.
        // Keep capped connections alive until their final response ACK as before.
        if !reusable
            && let Some(old) = &previous
            && old.requests < MAX_SESSION_REQUESTS
        {
            old.connection
                .close(VarInt::from_u32(0), b"retired before request");
        }
        let deadline = if reusable {
            (started + timeout).min(previous.as_ref().unwrap().created + MAX_SESSION_AGE)
        } else {
            started + timeout
        };
        let result = self.runtime().block_on(async {
            let operation = async {
                let mut live = match previous {
                    Some(live) if reusable => {
                        state.stats.reused_requests = state.stats.reused_requests.saturating_add(1);
                        live
                    }
                    retired => {
                        let setup_started = Instant::now();
                        // Retain a capped connection while its final response ACK is delivered.
                        let connection = self
                            .endpoint
                            .connect(address, "mesh-peer")
                            .map_err(quic_io_error)?
                            .await
                            .map_err(quic_io_error)?;
                        if let Err(error) = self.verify(&connection) {
                            connection.close(VarInt::from_u32(1), b"unauthorized");
                            return Err(error);
                        }
                        state.stats.setup_us += setup_started.elapsed().as_secs_f64() * 1e6;
                        if let Some(old) = retired {
                            old.connection.close(VarInt::from_u32(0), b"replaced");
                        }
                        state.stats.connections = state.stats.connections.saturating_add(1);
                        Live {
                            connection,
                            address,
                            created: started,
                            reuse_until: deadline,
                            requests: 0,
                        }
                    }
                };
                let response = async {
                    let (mut send, mut recv) =
                        live.connection.open_bi().await.map_err(quic_io_error)?;
                    send.write_all(&mesh_protocol::encode(message)?)
                        .await
                        .map_err(quic_io_error)?;
                    send.finish().map_err(quic_io_error)?;
                    let reply = read_frame(&mut recv).await?;
                    if reply.request_id() != message.request_id() {
                        return Err(invalid("QUIC request ID mismatch"));
                    }
                    Ok(reply)
                }
                .await;
                match response {
                    Ok(reply) => {
                        live.requests += 1;
                        live.reuse_until = deadline.min(live.created + MAX_SESSION_AGE);
                        state.live = Some(live);
                        Ok(reply)
                    }
                    Err(error) => {
                        live.connection
                            .close(VarInt::from_u32(1), b"request failed");
                        Err(error)
                    }
                }
            };
            tokio::time::timeout_at(deadline.into(), operation)
                .await
                .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "QUIC request deadline"))?
        });
        if result.is_err() {
            state.stats.failures = state.stats.failures.saturating_add(1);
        }
        result
    }
    fn validate_advertisement(&self, advertisement: &Advertisement) -> io::Result<()> {
        let result = self.tls.validate_advertisement(advertisement);
        if result.is_err() {
            let _ = self.disconnect();
        }
        result
    }
}
#[cfg(test)]
mod tests;
