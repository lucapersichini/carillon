//! One bounded sequential connection per transport instance. No automatic replay.
use crate::{DeadlineStream, Transport, invalid, loopback, tls::TlsTransport};
use mesh_protocol::{Advertisement, Message, read_next_message_buffered, write_message_buffered};
#[cfg(test)]
use mesh_protocol::{read_message, write_message};
use rustls::{ClientConnection, StreamOwned};
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpStream},
    sync::Mutex,
    time::{Duration, Instant},
};
pub const MAX_SESSION_REQUESTS: usize = 256;
pub const MAX_SESSION_AGE: Duration = Duration::from_secs(60);
/// Retire before sending if the remaining connection lease cannot admit the
/// entire requested operation budget. Reconnection is not application replay.
pub(crate) fn admits_budget(created: Instant, timeout: Duration) -> bool {
    created
        .elapsed()
        .checked_add(timeout)
        .is_some_and(|age| age < MAX_SESSION_AGE)
}
#[derive(Clone, Copy, Default, Debug)]
pub struct SessionStats {
    pub connections: u64,
    pub requests: u64,
    pub reused_requests: u64,
    pub failures: u64,
    /// Cumulative successful connection establishment, including authentication.
    /// Nested inside invocation timing; failures and transport construction excluded.
    pub setup_us: f64,
    /// TCP connect portion of setup; None for QUIC (integrated handshake).
    pub tcp_connect_us: Option<f64>,
}
enum Stream {
    Plain(DeadlineStream),
    Tls(Box<StreamOwned<ClientConnection, DeadlineStream>>),
}
impl Stream {
    fn deadline(&mut self, deadline: Instant) {
        match self {
            Self::Plain(s) => s.deadline = deadline,
            Self::Tls(s) => s.sock.deadline = deadline,
        }
    }
}
impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}
impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}
struct Connection {
    stream: Stream,
    transmit: Vec<u8>,
    receive: Vec<u8>,
    address: SocketAddr,
    created: Instant,
    requests: usize,
    reuse_until: Instant,
}
#[derive(Default)]
struct State {
    connection: Option<Connection>,
    stats: SessionStats,
}
pub struct SessionTransport<'a> {
    tls: Option<&'a TlsTransport>,
    state: Mutex<State>,
}
impl<'a> SessionTransport<'a> {
    pub fn new(tls: Option<&'a TlsTransport>) -> Self {
        Self {
            tls,
            state: Mutex::new(State::default()),
        }
    }
    pub fn stats(&self) -> io::Result<SessionStats> {
        Ok(self
            .state
            .lock()
            .map_err(|_| io::Error::other("session poisoned"))?
            .stats)
    }
    pub fn disconnect(&self) -> io::Result<()> {
        let connection = self
            .state
            .try_lock()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "session busy"))?
            .connection
            .take();
        if let Some(Connection {
            stream: Stream::Tls(mut stream),
            ..
        }) = connection
        {
            stream.sock.deadline = Instant::now() + Duration::from_millis(50);
            stream.conn.send_close_notify();
            let _ = stream.flush(); // Best-effort close only; no application request is replayed.
        }
        Ok(())
    }
    fn connect(&self, address: SocketAddr, timeout: Duration) -> io::Result<(Stream, Duration)> {
        if let Some(tls) = self.tls {
            let (stream, tcp_elapsed) = tls.connect_measured(address, timeout)?;
            return Ok((Stream::Tls(Box::new(stream)), tcp_elapsed));
        }
        loopback(address)?;
        let start = Instant::now();
        let socket = TcpStream::connect_timeout(&address, timeout)?;
        let tcp_elapsed = start.elapsed();
        let remaining = timeout
            .checked_sub(start.elapsed())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "connect deadline"))?;
        Ok((
            Stream::Plain(DeadlineStream::new(socket, remaining)?),
            tcp_elapsed,
        ))
    }
}
/// Requests kept in flight on the connection: the next one travels while the peer computes the
/// previous one. Two keep the bytes buffered in either direction at a few KiB, far below the socket
/// buffers, so neither side can block on writing while the other is not reading.
const PIPELINE_WINDOW: usize = 2;
impl SessionTransport<'_> {
    /// One or more requests on one connection with at most `PIPELINE_WINDOW` in flight; replies
    /// come back in request order. Any failure discards the connection and fails the whole
    /// operation: nothing is replayed.
    fn exchange(
        &self,
        address: SocketAddr,
        messages: &[Message],
        timeout: Duration,
    ) -> io::Result<Vec<Message>> {
        if timeout.is_zero() || timeout > MAX_SESSION_AGE {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        let count = messages.len();
        if count == 0 || count > MAX_SESSION_REQUESTS {
            return Err(invalid("1..=256 requests per operation"));
        }
        let mut state = self
            .state
            .try_lock()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "session busy"))?;
        state.stats.requests = state.stats.requests.saturating_add(count as u64);
        let started = Instant::now();
        let previous = state.connection.take().filter(|c| {
            c.address == address
                && c.requests + count <= MAX_SESSION_REQUESTS
                && admits_budget(c.created, timeout)
                && Instant::now() < c.reuse_until
        });
        let reused = previous.is_some();
        if reused {
            state.stats.reused_requests = state.stats.reused_requests.saturating_add(count as u64);
        }
        let result = (|| {
            let mut connection = match previous {
                Some(c) => c,
                None => {
                    let setup_started = Instant::now();
                    let (stream, tcp_elapsed) = self.connect(address, timeout)?;
                    state.stats.setup_us += setup_started.elapsed().as_secs_f64() * 1e6;
                    *state.stats.tcp_connect_us.get_or_insert(0.0) +=
                        tcp_elapsed.as_secs_f64() * 1e6;
                    state.stats.connections = state.stats.connections.saturating_add(1);
                    // The first request opened the connection; the others reuse it.
                    state.stats.reused_requests =
                        state.stats.reused_requests.saturating_add(count as u64 - 1);
                    Connection {
                        stream,
                        transmit: Vec::new(),
                        receive: Vec::new(),
                        address,
                        created: started,
                        requests: 0,
                        reuse_until: started,
                    }
                }
            };
            connection
                .stream
                .deadline((started + timeout).min(connection.created + MAX_SESSION_AGE));
            let mut replies = Vec::with_capacity(count);
            let mut sent = 0;
            while replies.len() < count {
                while sent < count && sent - replies.len() < PIPELINE_WINDOW {
                    write_message_buffered(
                        &mut connection.stream,
                        &messages[sent],
                        &mut connection.transmit,
                    )?;
                    connection.stream.flush()?;
                    sent += 1;
                }
                let reply =
                    read_next_message_buffered(&mut connection.stream, &mut connection.receive)?
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::UnexpectedEof, "missing reply")
                        })?;
                if reply.request_id() != messages[replies.len()].request_id() {
                    return Err(invalid("request ID mismatch"));
                }
                replies.push(reply);
            }
            connection.requests += count;
            // Conservatively expire idle reuse at the preceding operation's deadline.
            // A later explicit request may safely connect afresh before sending bytes.
            connection.reuse_until = (started + timeout).min(connection.created + MAX_SESSION_AGE);
            if connection.requests < MAX_SESSION_REQUESTS {
                state.connection = Some(connection);
            }
            Ok(replies)
        })();
        if result.is_err() {
            state.stats.failures = state.stats.failures.saturating_add(1);
        }
        result
    }
}
impl Transport for SessionTransport<'_> {
    fn cost_domain(&self) -> &'static str {
        if self.tls.is_some() {
            "tcp-session/tls13"
        } else {
            "tcp-session/plain"
        }
    }
    fn invoke(
        &self,
        address: SocketAddr,
        message: &Message,
        timeout: Duration,
    ) -> io::Result<Message> {
        self.exchange(address, std::slice::from_ref(message), timeout)?
            .pop()
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "missing reply"))
    }
    fn invoke_many(
        &self,
        address: SocketAddr,
        messages: &[Message],
        timeout: Duration,
    ) -> io::Result<Vec<Message>> {
        self.exchange(address, messages, timeout)
    }
    fn validate_advertisement(&self, advertisement: &Advertisement) -> io::Result<()> {
        let result = match self.tls {
            Some(tls) => tls.validate_advertisement(advertisement),
            None => Ok(()),
        };
        if result.is_err() {
            let _ = self.disconnect();
        }
        result
    }
}
#[cfg(test)]
mod tests;
