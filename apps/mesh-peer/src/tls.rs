//! TLS 1.3 with mandatory mutual certificate validation and exact leaf pinning.
//! No insecure verifier, implicit trust, plaintext fallback, 0-RTT or resumption.
use crate::{DeadlineStream, Peer, Transport, invalid};
use mesh_protocol::{Advertisement, Identity, MAX_FRAME, Message, read_message, write_message};
use rustls::{
    ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
    pki_types::{CertificateDer, PrivateKeyDer, ServerName},
    server::WebPkiClientVerifier,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};
const ALPN: &[u8] = b"mesh-moe/2";
#[cfg(feature = "real-model")]
pub(crate) mod control;
const MAX_IDENTITY_FILE: u64 = 16 * 1024;
#[derive(Clone)]
pub struct TlsTransport {
    pub(crate) client: Arc<ClientConfig>,
    pub(crate) server: Arc<ServerConfig>,
    local_id: Identity,
    trusted_id: Identity,
    allowed_client_ids: Arc<[Identity]>,
}
/// Most certificates a trust pool may pin: sixteen, the owners of the largest ring of the laboratory (ADR 0084; it was eight, the ring of
/// ADR 0083, and an owner of sixteen refused to start on it).
const MAX_TRUSTED: usize = 16;
/// Explicit, bounded trust pool. Each outbound transport trusts exactly one
/// selected leaf; the shared server accepts only the listed client leaves.
#[derive(Clone)]
pub struct TlsPeerSet {
    transports: Vec<TlsTransport>,
}
impl TlsPeerSet {
    pub fn load(cert: &Path, key: &Path, trusted: &[PathBuf]) -> io::Result<Self> {
        if trusted.is_empty() || trusted.len() > MAX_TRUSTED {
            return Err(invalid(
                "TLS trust pool requires 1..16 distinct certificates",
            ));
        }
        Self::from_der(
            read_bounded(cert)?,
            read_bounded(key)?,
            trusted
                .iter()
                .map(|path| read_bounded(path))
                .collect::<io::Result<Vec<_>>>()?,
        )
    }
    pub fn from_der(cert: Vec<u8>, key: Vec<u8>, trusted: Vec<Vec<u8>>) -> io::Result<Self> {
        if trusted.is_empty() || trusted.len() > MAX_TRUSTED {
            return Err(invalid(
                "TLS trust pool requires 1..16 distinct certificates",
            ));
        }
        if [&cert, &key]
            .into_iter()
            .chain(trusted.iter())
            .any(|v| v.is_empty() || v.len() as u64 > MAX_IDENTITY_FILE)
        {
            return Err(invalid("invalid identity size"));
        }
        let ids: Vec<_> = trusted.iter().map(|v| certificate_id(v)).collect();
        for (index, id) in ids.iter().enumerate() {
            if ids[..index].contains(id) {
                return Err(invalid("duplicate trusted certificate pin"));
            }
        }
        let allowed_client_ids: Arc<[Identity]> = ids.into();
        let local_id = certificate_id(&cert);
        let cert = CertificateDer::from(cert);
        let key = PrivateKeyDer::try_from(key).map_err(invalid)?;
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut server_roots = RootCertStore::empty();
        for trusted in &trusted {
            server_roots
                .add(CertificateDer::from(trusted.clone()))
                .map_err(io::Error::other)?;
        }
        let verifier =
            WebPkiClientVerifier::builder_with_provider(Arc::new(server_roots), provider.clone())
                .build()
                .map_err(io::Error::other)?;
        let mut server = ServerConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(io::Error::other)?
            .with_client_cert_verifier(verifier)
            .with_single_cert(vec![cert.clone()], key.clone_key())
            .map_err(io::Error::other)?;
        server.alpn_protocols = vec![ALPN.to_vec()];
        server.max_early_data_size = 0;
        server.send_tls13_tickets = 0;
        let server = Arc::new(server);
        let mut transports = Vec::with_capacity(trusted.len());
        for trusted in trusted {
            let trusted_id = certificate_id(&trusted);
            let mut roots = RootCertStore::empty();
            roots
                .add(CertificateDer::from(trusted))
                .map_err(io::Error::other)?;
            let mut client = ClientConfig::builder_with_provider(provider.clone())
                .with_protocol_versions(&[&rustls::version::TLS13])
                .map_err(io::Error::other)?
                .with_root_certificates(roots)
                .with_client_auth_cert(vec![cert.clone()], key.clone_key())
                .map_err(io::Error::other)?;
            client.alpn_protocols = vec![ALPN.to_vec()];
            client.enable_early_data = false;
            client.resumption = rustls::client::Resumption::disabled();
            transports.push(TlsTransport {
                client: Arc::new(client),
                server: Arc::clone(&server),
                local_id,
                trusted_id,
                allowed_client_ids: Arc::clone(&allowed_client_ids),
            });
        }
        Ok(Self { transports })
    }
    pub fn get(&self, identity: &Identity) -> Option<&TlsTransport> {
        self.transports
            .iter()
            .find(|transport| &transport.trusted_id == identity)
    }
    /// Server identity and admission policy are identical for every entry.
    pub fn server_transport(&self) -> &TlsTransport {
        &self.transports[0]
    }
    pub fn len(&self) -> usize {
        self.transports.len()
    }
    pub fn is_empty(&self) -> bool {
        self.transports.is_empty()
    }
    /// Retains the caller's explicit priority order; never substitutes a target.
    pub fn iter(&self) -> impl Iterator<Item = &TlsTransport> {
        self.transports.iter()
    }
}
pub fn certificate_id(certificate: &[u8]) -> Identity {
    Sha256::digest(certificate).into()
}
fn read_bounded(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_IDENTITY_FILE + 1)
        .read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_IDENTITY_FILE {
        return Err(invalid("identity file is empty or exceeds 16 KiB"));
    }
    Ok(bytes)
}
impl TlsTransport {
    /// DER files: local certificate, local PKCS#8 key and explicitly trusted leaf.
    pub fn load(cert: &Path, key: &Path, trusted: &Path) -> io::Result<Self> {
        Self::from_der(
            read_bounded(cert)?,
            read_bounded(key)?,
            read_bounded(trusted)?,
        )
    }
    pub fn from_der(cert: Vec<u8>, key: Vec<u8>, trusted: Vec<u8>) -> io::Result<Self> {
        TlsPeerSet::from_der(cert, key, vec![trusted])?
            .transports
            .pop()
            .ok_or_else(|| invalid("missing trusted transport"))
    }
    pub fn local_id(&self) -> Identity {
        self.local_id
    }
    pub fn trusted_id(&self) -> Identity {
        self.trusted_id
    }
    pub(crate) fn verify_peer(
        &self,
        certs: Option<&[CertificateDer<'_>]>,
        alpn: Option<&[u8]>,
    ) -> io::Result<()> {
        let cert = certs
            .and_then(|c| c.first())
            .ok_or_else(|| invalid("missing peer certificate"))?;
        if certificate_id(cert.as_ref()) != self.trusted_id {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "certificate pin mismatch",
            ));
        }
        if alpn != Some(ALPN) {
            return Err(invalid("TLS application protocol mismatch"));
        }
        Ok(())
    }
    pub(crate) fn verify_client_peer(
        &self,
        certs: Option<&[CertificateDer<'_>]>,
        alpn: Option<&[u8]>,
    ) -> io::Result<()> {
        let cert = certs
            .and_then(|c| c.first())
            .ok_or_else(|| invalid("missing peer certificate"))?;
        if !self
            .allowed_client_ids
            .contains(&certificate_id(cert.as_ref()))
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "client certificate pin mismatch",
            ));
        }
        if alpn != Some(ALPN) {
            return Err(invalid("TLS application protocol mismatch"));
        }
        Ok(())
    }
    pub(crate) fn connect(
        &self,
        address: SocketAddr,
        timeout: Duration,
    ) -> io::Result<StreamOwned<ClientConnection, DeadlineStream>> {
        self.connect_measured(address, timeout)
            .map(|(stream, _)| stream)
    }
    pub(crate) fn connect_measured(
        &self,
        address: SocketAddr,
        timeout: Duration,
    ) -> io::Result<(StreamOwned<ClientConnection, DeadlineStream>, Duration)> {
        check_timeout(timeout)?;
        let start = Instant::now();
        let socket = TcpStream::connect_timeout(&address, timeout)?;
        let tcp_elapsed = start.elapsed();
        let remaining = timeout
            .checked_sub(start.elapsed())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "TLS connect deadline"))?;
        let mut socket = DeadlineStream::new(socket, remaining)?;
        let mut connection = ClientConnection::new(
            self.client.clone(),
            ServerName::try_from("mesh-peer").map_err(io::Error::other)?,
        )
        .map_err(io::Error::other)?;
        connection.set_buffer_limit(Some(MAX_FRAME + 16 * 1024));
        while connection.is_handshaking() {
            connection.complete_io(&mut socket)?;
        }
        self.verify_peer(connection.peer_certificates(), connection.alpn_protocol())?;
        Ok((StreamOwned::new(connection, socket), tcp_elapsed))
    }
    #[cfg(test)]
    pub(crate) fn accept_for_test(
        &self,
        socket: TcpStream,
        timeout: Duration,
    ) -> io::Result<StreamOwned<ServerConnection, DeadlineStream>> {
        self.accept(socket, timeout)
    }
    fn accept(
        &self,
        socket: TcpStream,
        timeout: Duration,
    ) -> io::Result<StreamOwned<ServerConnection, DeadlineStream>> {
        self.accept_with_cancellation(socket, timeout, None)
    }
    fn accept_with_cancellation(
        &self,
        socket: TcpStream,
        timeout: Duration,
        cancelled: Option<Arc<AtomicBool>>,
    ) -> io::Result<StreamOwned<ServerConnection, DeadlineStream>> {
        let mut socket = DeadlineStream::new(socket, timeout)?.with_cancellation(cancelled);
        let mut connection =
            ServerConnection::new(self.server.clone()).map_err(io::Error::other)?;
        connection.set_buffer_limit(Some(MAX_FRAME + 16 * 1024));
        while connection.is_handshaking() {
            connection.complete_io(&mut socket)?;
        }
        self.verify_client_peer(connection.peer_certificates(), connection.alpn_protocol())?;
        Ok(StreamOwned::new(connection, socket))
    }
}
fn check_timeout(timeout: Duration) -> io::Result<()> {
    if timeout.is_zero() || timeout > Duration::from_secs(60) {
        Err(invalid("timeout must be 1ns..60s"))
    } else {
        Ok(())
    }
}
impl Transport for TlsTransport {
    fn invoke(
        &self,
        address: SocketAddr,
        message: &Message,
        timeout: Duration,
    ) -> io::Result<Message> {
        let mut stream = self.connect(address, timeout)?;
        // Certificate and pin are verified before any application data is sent.
        write_message(&mut stream, message)?;
        stream.flush()?;
        let reply = read_message(&mut stream)?;
        if reply.request_id() != message.request_id() {
            return Err(invalid("request ID mismatch"));
        }
        Ok(reply)
    }
    fn validate_advertisement(&self, advertisement: &Advertisement) -> io::Result<()> {
        if advertisement.peer_id != self.trusted_id {
            return Err(invalid("advertised identity differs from TLS certificate"));
        }
        Ok(())
    }
}
impl Peer {
    /// Explicit authenticated mode; no plaintext fallback or implicit enrollment.
    pub fn serve_tls(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
        transport: &TlsTransport,
    ) -> io::Result<()> {
        self.serve_tls_mode(listener, max_connections, timeout, transport, false)
    }
    pub fn serve_tls_persistent(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
        transport: &TlsTransport,
    ) -> io::Result<()> {
        self.serve_tls_mode(listener, max_connections, timeout, transport, true)
    }
    fn serve_tls_mode(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
        transport: &TlsTransport,
        persistent: bool,
    ) -> io::Result<()> {
        check_timeout(timeout)?;
        if max_connections == 0 {
            return Err(invalid("invalid connection limit"));
        }
        if self.advertisement().peer_id != transport.local_id {
            return Err(invalid("peer is not bound to its TLS identity"));
        }
        for _ in 0..max_connections {
            let (socket, _) = listener.accept()?;
            let result = self.serve_tls_connection(socket, timeout, transport, persistent, None);
            if let Err(error) = result {
                tracing::warn!(%error,"authenticated peer request failed");
            }
        }
        Ok(())
    }
    pub(crate) fn serve_tls_connection(
        &self,
        socket: TcpStream,
        timeout: Duration,
        transport: &TlsTransport,
        persistent: bool,
        cancelled: Option<Arc<AtomicBool>>,
    ) -> io::Result<()> {
        let stream = if cancelled.is_some() {
            transport.accept_with_cancellation(socket, timeout, cancelled)
        } else {
            transport.accept(socket, timeout)
        };
        stream.and_then(|mut stream| {
            // Mutual authentication and exact pinning complete before parsing.
            self.handle_session(&mut stream, timeout, persistent, |s, deadline| {
                s.sock.deadline = deadline
            })?;
            stream.conn.send_close_notify();
            stream.flush()
        })
    }
}
fn create_private_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    let builder = {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder
    };
    #[cfg(not(unix))]
    let builder = fs::DirBuilder::new();
    builder.create(path)?;
    #[cfg(windows)]
    {
        if let Err(error) = restrict_windows_directory(path) {
            let _ = fs::remove_dir(path);
            return Err(error);
        }
    }
    Ok(())
}
#[cfg(windows)]
fn restrict_windows_directory(path: &Path) -> io::Result<()> {
    use std::{os::windows::process::CommandExt, process::Command};
    const CREATE_NO_WINDOW: u32 = 0x08000000;
    let system = std::path::PathBuf::from(
        std::env::var_os("SystemRoot")
            .ok_or_else(|| io::Error::other("SystemRoot is unavailable"))?,
    )
    .join("System32");
    let account = Command::new(system.join("whoami.exe"))
        .args(["/user", "/fo", "csv", "/nh"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()?;
    if !account.status.success() {
        return Err(io::Error::other("cannot determine identity ACL owner"));
    }
    let text = String::from_utf8_lossy(&account.stdout);
    let sid = text
        .trim()
        .rsplit(',')
        .next()
        .unwrap_or("")
        .trim_matches('"');
    if !sid.starts_with("S-1-")
        || !sid
            .bytes()
            .all(|b| b == b'S' || b == b'-' || b.is_ascii_digit())
    {
        return Err(invalid("invalid Windows SID"));
    }
    let acl = Command::new(system.join("icacls.exe"))
        .arg(path)
        .args(["/inheritance:r", "/grant:r"])
        .arg(format!("*{sid}:(OI)(CI)F"))
        .creation_flags(CREATE_NO_WINDOW)
        .output()?;
    if !acl.status.success() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "cannot secure identity directory ACL",
        ));
    }
    Ok(())
}
pub(crate) fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}
/// Create a fresh owner-protected directory. Never print or overwrite keys.
/// Only the public cert.der should be exchanged through a trusted channel.
pub fn init_identity(path: &Path) -> io::Result<Identity> {
    let mut params =
        rcgen::CertificateParams::new(vec!["mesh-peer".to_owned()]).map_err(io::Error::other)?;
    params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![
        rcgen::ExtendedKeyUsagePurpose::ServerAuth,
        rcgen::ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let now = time::OffsetDateTime::now_utc();
    params.not_before = now - time::Duration::minutes(5);
    params.not_after = now + time::Duration::days(365);
    let key = rcgen::KeyPair::generate().map_err(io::Error::other)?;
    let cert = params.self_signed(&key).map_err(io::Error::other)?;
    create_private_directory(path)?;
    write_new(&path.join("key.der"), &key.serialize_der())?;
    write_new(&path.join("cert.der"), cert.der().as_ref())?;
    Ok(certificate_id(cert.der().as_ref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::{Config, ReferenceBackend};
    fn config() -> Config {
        Config {
            experts: 4,
            top_k: 2,
            input_size: 8,
            hidden_size: 16,
            ..Config::default()
        }
    }
    struct Material {
        cert: Vec<u8>,
        key: Vec<u8>,
    }
    fn material(params: rcgen::CertificateParams, key: rcgen::KeyPair) -> Material {
        let cert = params.self_signed(&key).unwrap();
        Material {
            cert: cert.der().to_vec(),
            key: key.serialize_der(),
        }
    }
    fn params(name: &str) -> rcgen::CertificateParams {
        let mut params = rcgen::CertificateParams::new(vec![name.to_owned()]).unwrap();
        params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![
            rcgen::ExtendedKeyUsagePurpose::ServerAuth,
            rcgen::ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params
    }
    fn identity() -> Material {
        material(params("mesh-peer"), rcgen::KeyPair::generate().unwrap())
    }
    fn transport(local: &Material, remote: &Material) -> TlsTransport {
        TlsTransport::from_der(local.cert.clone(), local.key.clone(), remote.cert.clone()).unwrap()
    }
    fn spawn(server: TlsTransport, count: usize) -> (SocketAddr, std::thread::JoinHandle<()>) {
        let peer = Peer::new(config()).unwrap().authenticated(&server);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            peer.serve_tls(listener, count, Duration::from_secs(2), &server)
                .unwrap()
        });
        (address, worker)
    }
    fn managed(server: TlsTransport, count: usize) -> crate::service::ManagedTlsServer {
        let peer = Arc::new(Peer::new(config()).unwrap().authenticated(&server));
        crate::service::ManagedTlsServer::start(
            peer,
            server,
            TcpListener::bind("127.0.0.1:0").unwrap(),
            count,
            Duration::from_secs(2),
        )
        .unwrap()
    }
    fn ping(client: &TlsTransport, address: SocketAddr) -> io::Result<Message> {
        client.invoke(
            address,
            &Message::Ping { request_id: 42 },
            Duration::from_secs(2),
        )
    }
    fn finished_stats(
        server: &mut crate::service::ManagedTlsServer,
    ) -> crate::service::ServerStats {
        let deadline = Instant::now() + Duration::from_secs(3);
        while !server.is_finished() {
            assert!(Instant::now() < deadline, "TLS test server did not finish");
            std::thread::sleep(Duration::from_millis(5));
        }
        server.stop().unwrap()
    }
    #[test]
    fn trust_pool_accepts_two_clients_rejects_unknown_and_preserves_priority() {
        let a = identity();
        let b = identity();
        let c = identity();
        let unknown = identity();
        let pool = TlsPeerSet::from_der(
            b.cert.clone(),
            b.key.clone(),
            vec![a.cert.clone(), c.cert.clone()],
        )
        .unwrap();
        assert_eq!(pool.len(), 2);
        assert!(!pool.is_empty());
        assert_eq!(
            pool.iter()
                .map(TlsTransport::trusted_id)
                .collect::<Vec<_>>(),
            vec![certificate_id(&a.cert), certificate_id(&c.cert)]
        );
        let ac = pool.get(&certificate_id(&a.cert)).unwrap();
        let cc = pool.get(&certificate_id(&c.cert)).unwrap();
        assert!(Arc::ptr_eq(&ac.server, &cc.server));
        assert!(pool.get(&[0; 32]).is_none());
        let mut server = managed(pool.server_transport().clone(), 3);
        assert_eq!(
            ping(&transport(&a, &b), server.local_addr()).unwrap(),
            Message::Pong { request_id: 42 }
        );
        assert_eq!(
            ping(&transport(&c, &b), server.local_addr()).unwrap(),
            Message::Pong { request_id: 42 }
        );
        assert!(ping(&transport(&unknown, &b), server.local_addr()).is_err());
        let stats = finished_stats(&mut server);
        assert_eq!(stats.accepted, 3);
        assert_eq!(stats.completed, 2);
        assert_eq!(stats.failed, 1);
    }
    #[test]
    fn trust_pool_rejects_different_client_leaf_signed_by_allowed_key() {
        let key = rcgen::KeyPair::generate().unwrap();
        let old = material(
            params("mesh-peer"),
            rcgen::KeyPair::from_der_and_sign_algo(
                &key.serialize_der().as_slice().try_into().unwrap(),
                &rcgen::PKCS_ECDSA_P256_SHA256,
            )
            .unwrap(),
        );
        let mut changed = params("mesh-peer");
        changed.serial_number = Some(12345.into());
        let new = material(changed, key);
        let b = identity();
        let c = identity();
        let pool =
            TlsPeerSet::from_der(b.cert.clone(), b.key.clone(), vec![old.cert, c.cert]).unwrap();
        let error = pool
            .server_transport()
            .verify_client_peer(Some(&[CertificateDer::from(new.cert.clone())]), Some(ALPN))
            .unwrap_err();
        assert!(error.to_string().contains("pin mismatch"));
        let mut server = managed(pool.server_transport().clone(), 1);
        assert!(ping(&transport(&new, &b), server.local_addr()).is_err());
        assert_eq!(finished_stats(&mut server).failed, 1);
    }
    #[test]
    fn trust_pool_outbound_target_is_strict_even_when_other_leaf_is_in_pool() {
        let a = identity();
        let b = identity();
        let c = identity();
        let pool = TlsPeerSet::from_der(
            a.cert.clone(),
            a.key.clone(),
            vec![b.cert.clone(), c.cert.clone()],
        )
        .unwrap();
        let for_b = pool.get(&certificate_id(&b.cert)).unwrap();
        assert!(
            for_b
                .verify_peer(Some(&[CertificateDer::from(c.cert.clone())]), Some(ALPN))
                .is_err()
        );
        // The same pool permits C only when C is explicitly selected.
        assert!(
            for_b
                .verify_client_peer(Some(&[CertificateDer::from(c.cert.clone())]), Some(ALPN))
                .is_ok()
        );
        let mut server = managed(transport(&c, &a), 2);
        assert!(ping(for_b, server.local_addr()).is_err());
        assert_eq!(
            ping(
                pool.get(&certificate_id(&c.cert)).unwrap(),
                server.local_addr()
            )
            .unwrap(),
            Message::Pong { request_id: 42 }
        );
        let stats = finished_stats(&mut server);
        assert_eq!(stats.accepted, 2);
        assert_eq!(stats.completed, 1);
        assert_eq!(stats.failed, 1);
    }
    #[test]
    fn trust_pool_caps_and_malformed_der_are_rejected() {
        let local = identity();
        let remote = identity();
        let make = |trusted| TlsPeerSet::from_der(local.cert.clone(), local.key.clone(), trusted);
        assert!(make(vec![]).is_err());
        assert!(make(vec![remote.cert.clone(); MAX_TRUSTED + 1]).is_err());
        assert!(make(vec![remote.cert.clone(), remote.cert.clone()]).is_err());
        assert!(make(vec![vec![]]).is_err());
        assert!(make(vec![vec![0; 16385]]).is_err());
        assert!(make(vec![vec![0; 5]]).is_err());
        // Sixteen distinct pins are the most (the ring of sixteen owners): the seventeenth is refused even when all are distinct.
        let most: Vec<_> = (0..MAX_TRUSTED).map(|_| identity().cert).collect();
        assert_eq!(make(most.clone()).unwrap().len(), MAX_TRUSTED);
        let mut over = most;
        over.push(identity().cert);
        assert!(make(over).is_err());
        assert!(
            TlsPeerSet::from_der(vec![], local.key.clone(), vec![remote.cert.clone()]).is_err()
        );
        assert!(TlsPeerSet::from_der(local.cert, vec![0; 16385], vec![remote.cert]).is_err());
    }
    #[test]
    fn trust_pool_load_bounds_files_and_rejects_same_contents_under_different_paths() {
        struct Files(PathBuf);
        impl Drop for Files {
            fn drop(&mut self) {
                for name in ["cert", "key", "trusted-a", "trusted-b", "large", "empty"] {
                    let _ = fs::remove_file(self.0.join(name));
                }
                let _ = fs::remove_dir(&self.0);
            }
        }
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let files = Files(
            std::env::temp_dir().join(format!("mesh-tls-pool-{:016x}", u64::from_be_bytes(nonce))),
        );
        fs::create_dir(&files.0).unwrap();
        let local = identity();
        let remote = identity();
        for (name, bytes) in [
            ("cert", local.cert),
            ("key", local.key),
            ("trusted-a", remote.cert.clone()),
            ("trusted-b", remote.cert),
            ("large", vec![0; 16385]),
            ("empty", vec![]),
        ] {
            fs::write(files.0.join(name), bytes).unwrap();
        }
        let cert = files.0.join("cert");
        let key = files.0.join("key");
        assert_eq!(
            TlsPeerSet::load(&cert, &key, &[files.0.join("trusted-a")])
                .unwrap()
                .len(),
            1
        );
        assert!(
            TlsPeerSet::load(
                &cert,
                &key,
                &[files.0.join("trusted-a"), files.0.join("trusted-b")]
            )
            .is_err()
        );
        for name in ["large", "empty", "missing"] {
            assert!(TlsPeerSet::load(&cert, &key, &[files.0.join(name)]).is_err());
        }
        assert!(TlsPeerSet::load(&cert, &key, &[]).is_err());
        assert!(TlsPeerSet::load(&cert, &key, &vec![files.0.join("trusted-a"); 9]).is_err());
    }
    #[test]
    fn mutual_tls_executes_identical_outputs_and_binds_advertisement() {
        let a = identity();
        let b = identity();
        let client = transport(&a, &b);
        let (address, worker) = spawn(transport(&b, &a), 4);
        let peer = Peer::new(config()).unwrap().authenticated(&client);
        peer.ping_with(&client, address, Duration::from_secs(2))
            .unwrap();
        let x = peer.model().input();
        let result = peer
            .infer_remote_report_with(&client, address, &x, Duration::from_secs(2))
            .unwrap();
        assert_eq!(result.remote_experts, 2);
        assert_eq!(
            result.output,
            peer.model().infer(&x, &ReferenceBackend).unwrap()
        );
        worker.join().unwrap();
        assert_eq!(peer.advertisement().peer_id, certificate_id(&a.cert));
        let wrong = Peer::new(config()).unwrap().advertisement().clone();
        assert!(client.validate_advertisement(&wrong).is_err());
    }
    #[test]
    fn untrusted_client_is_rejected_and_service_recovers() {
        let a = identity();
        let b = identity();
        let c = identity();
        let (address, worker) = spawn(transport(&b, &a), 2);
        assert!(
            transport(&c, &b)
                .invoke(
                    address,
                    &Message::Ping { request_id: 1 },
                    Duration::from_secs(2)
                )
                .is_err()
        );
        assert_eq!(
            transport(&a, &b)
                .invoke(
                    address,
                    &Message::Ping { request_id: 2 },
                    Duration::from_secs(2)
                )
                .unwrap(),
            Message::Pong { request_id: 2 }
        );
        worker.join().unwrap();
    }
    #[test]
    fn untrusted_server_is_rejected() {
        let a = identity();
        let b = identity();
        let c = identity();
        let (address, worker) = spawn(transport(&b, &a), 1);
        assert!(
            transport(&a, &c)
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
    fn client_certificate_is_mandatory() {
        let a = identity();
        let b = identity();
        let (address, worker) = spawn(transport(&b, &a), 1);
        let mut client = transport(&a, &b);
        let mut roots = RootCertStore::empty();
        roots.add(CertificateDer::from(b.cert)).unwrap();
        let mut config =
            ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(&[&rustls::version::TLS13])
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth();
        config.alpn_protocols = vec![ALPN.to_vec()];
        client.client = Arc::new(config);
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
    fn different_leaf_signed_with_trusted_key_is_rejected_by_exact_pin() {
        let a = identity();
        let key = rcgen::KeyPair::generate().unwrap();
        let old = material(
            params("mesh-peer"),
            rcgen::KeyPair::from_der_and_sign_algo(
                &key.serialize_der().as_slice().try_into().unwrap(),
                &rcgen::PKCS_ECDSA_P256_SHA256,
            )
            .unwrap(),
        );
        let mut renewed = params("mesh-peer");
        renewed.serial_number = Some(42.into());
        let new = material(renewed, key);
        assert_ne!(old.cert, new.cert);
        let (address, worker) = spawn(transport(&new, &a), 1);
        let error = transport(&a, &old)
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
    fn wrong_san_and_expired_server_are_rejected() {
        let a = identity();
        for bad in [params("other-peer"), {
            let mut p = params("mesh-peer");
            p.not_before = rcgen::date_time_ymd(2000, 1, 1);
            p.not_after = rcgen::date_time_ymd(2001, 1, 1);
            p
        }] {
            let b = material(bad, rcgen::KeyPair::generate().unwrap());
            let (address, worker) = spawn(transport(&b, &a), 1);
            assert!(
                transport(&a, &b)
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
    fn plaintext_does_not_fall_back_and_failed_handshake_is_bounded() {
        let a = identity();
        let b = identity();
        let (address, worker) = spawn(transport(&b, &a), 1);
        assert!(
            crate::invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .is_err()
        );
        worker.join().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let worker = std::thread::spawn(move || {
            let start = Instant::now();
            loop {
                match listener.accept() {
                    Ok((_stream, _)) => {
                        std::thread::sleep(Duration::from_millis(200));
                        break;
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        assert!(start.elapsed() < Duration::from_secs(2));
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });
        let start = Instant::now();
        let error = transport(&a, &b)
            .invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_millis(30),
            )
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(error.to_string().contains("deadline"));
        assert!(start.elapsed() < Duration::from_secs(1));
        worker.join().unwrap();
    }
    #[test]
    fn authenticated_server_cannot_advertise_a_different_identity() {
        let a = identity();
        let b = identity();
        let client = transport(&a, &b);
        let server = transport(&b, &a);
        let peer = Peer::new(config()).unwrap();
        let mut advertisement = peer.advertisement().clone();
        advertisement.peer_id = [7; 32];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut stream = server.accept(socket, Duration::from_secs(2)).unwrap();
            let request = read_message(&mut stream).unwrap();
            assert!(matches!(request, Message::Describe { .. }));
            write_message(
                &mut stream,
                &Message::Advertise {
                    request_id: request.request_id(),
                    advertisement,
                },
            )
            .unwrap();
            stream.flush().unwrap();
        });
        let error = peer
            .describe_with(&client, address, Duration::from_secs(2))
            .unwrap_err();
        assert!(error.to_string().contains("advertised identity"));
        worker.join().unwrap();
    }
    #[test]
    fn trickling_handshake_does_not_reset_server_deadline() {
        let a = identity();
        let b = identity();
        let server = transport(&b, &a);
        let peer = Peer::new(config()).unwrap().authenticated(&server);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            peer.serve_tls(listener, 1, Duration::from_millis(80), &server)
                .unwrap();
            let _ = tx.send(());
        });
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(1)).unwrap();
        stream
            .set_write_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let writer = std::thread::spawn(move || {
            for byte in [0x16, 0x03, 0x03, 0x00, 0x20].into_iter().chain([0; 32]) {
                if stream.write_all(&[byte]).is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });
        rx.recv_timeout(Duration::from_millis(500))
            .expect("handshake exceeded overall deadline");
        worker.join().unwrap();
        writer.join().unwrap();
    }
    #[test]
    fn tls_server_requires_identity_binding_and_matching_keys() {
        let a = identity();
        let b = identity();
        let tls = transport(&a, &b);
        let peer = Peer::new(config()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(
            peer.serve_tls(listener, 1, Duration::from_secs(1), &tls)
                .is_err()
        );
        assert!(TlsTransport::from_der(a.cert, b.key, b.cert).is_err());
        assert!(TlsTransport::from_der(vec![0; 16385], vec![0], vec![0]).is_err());
    }
}

#[cfg(test)]
mod identity_file_tests {
    use super::*;
    struct Directory(std::path::PathBuf);
    impl Directory {
        fn new() -> Self {
            let mut nonce = [0; 8];
            getrandom::fill(&mut nonce).unwrap();
            Self(std::env::temp_dir().join(format!(
                "mesh-moe-identity-{:016x}",
                u64::from_be_bytes(nonce)
            )))
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            for name in ["cert.der", "key.der", "oversized.der"] {
                let _ = fs::remove_file(self.0.join(name));
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
    #[test]
    fn identity_is_persistent_owner_protected_and_never_overwritten() {
        let directory = Directory::new();
        let id = init_identity(&directory.0).unwrap();
        let cert = read_bounded(&directory.0.join("cert.der")).unwrap();
        let key = read_bounded(&directory.0.join("key.der")).unwrap();
        assert_eq!(id, certificate_id(&cert));
        assert!(
            TlsTransport::load(
                &directory.0.join("cert.der"),
                &directory.0.join("key.der"),
                &directory.0.join("cert.der")
            )
            .is_ok()
        );
        assert!(init_identity(&directory.0).is_err());
        assert!(key == read_bounded(&directory.0.join("key.der")).unwrap());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&directory.0).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(directory.0.join("key.der"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
    }
    #[test]
    fn oversized_and_empty_identity_files_are_rejected() {
        let directory = Directory::new();
        init_identity(&directory.0).unwrap();
        let path = directory.0.join("oversized.der");
        write_new(&path, &vec![0; 16385]).unwrap();
        assert!(read_bounded(&path).is_err());
        fs::remove_file(&path).unwrap();
        write_new(&path, &[]).unwrap();
        assert!(read_bounded(&path).is_err());
    }
}
