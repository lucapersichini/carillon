//! Separate, pinned TLS1.3 ALPN for the experimental session-control endpoint.
use super::*;
const CONTROL_ALPN: &[u8] = b"mesh-moe/session/1";
pub(crate) struct Accepted {
    pub stream: StreamOwned<ServerConnection, DeadlineStream>,
    pub owner: Identity,
}
pub(crate) fn accept(
    tls: &TlsTransport,
    socket: TcpStream,
    timeout: Duration,
) -> io::Result<Accepted> {
    check_timeout(timeout)?;
    socket.set_nonblocking(false)?;
    let mut config = (*tls.server).clone();
    config.alpn_protocols = vec![CONTROL_ALPN.to_vec()];
    let mut stream = StreamOwned::new(
        ServerConnection::new(Arc::new(config)).map_err(io::Error::other)?,
        DeadlineStream::new(socket, timeout)?,
    );
    stream.conn.set_buffer_limit(Some(4096));
    while stream.conn.is_handshaking() {
        stream.conn.complete_io(&mut stream.sock)?;
    }
    let cert = stream
        .conn
        .peer_certificates()
        .and_then(|c| c.first())
        .ok_or_else(|| invalid("missing client leaf"))?;
    let owner = certificate_id(cert.as_ref());
    if !tls.allowed_client_ids.contains(&owner) || stream.conn.alpn_protocol() != Some(CONTROL_ALPN)
    {
        return Err(invalid("session client pin/ALPN mismatch"));
    }
    Ok(Accepted { stream, owner })
}
pub(crate) fn connect(
    tls: &TlsTransport,
    address: SocketAddr,
    timeout: Duration,
) -> io::Result<StreamOwned<ClientConnection, DeadlineStream>> {
    check_timeout(timeout)?;
    let start = Instant::now();
    let socket = TcpStream::connect_timeout(&address, timeout)?;
    let remaining = timeout
        .checked_sub(start.elapsed())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| invalid("session connect deadline"))?;
    let mut config = (*tls.client).clone();
    config.alpn_protocols = vec![CONTROL_ALPN.to_vec()];
    let connection = ClientConnection::new(
        Arc::new(config),
        ServerName::try_from("mesh-peer").map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    let mut stream = StreamOwned::new(connection, DeadlineStream::new(socket, remaining)?);
    stream.conn.set_buffer_limit(Some(4096));
    while stream.conn.is_handshaking() {
        stream.conn.complete_io(&mut stream.sock)?;
    }
    let cert = stream
        .conn
        .peer_certificates()
        .and_then(|c| c.first())
        .ok_or_else(|| invalid("missing server leaf"))?;
    if certificate_id(cert.as_ref()) != tls.trusted_id
        || stream.conn.alpn_protocol() != Some(CONTROL_ALPN)
    {
        return Err(invalid("session server pin/ALPN mismatch"));
    }
    Ok(stream)
}
