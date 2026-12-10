//! Versioned node-signed assertions linking a libp2p identity to a TLS leaf ID.
//!
//! A binding does not prove possession of the TLS key, authorize inference, or
//! replace explicit certificate pairing. Discovery applies its own endpoint
//! policy after verification; this module allows valid LAN and Internet IPs.
use libp2p::{PeerId, identity};
use std::{
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
};

pub const MAX_BINDING_BYTES: usize = 1024;
pub const MAX_KEY_BYTES: usize = 256;
const MAX_TTL: u64 = 300;
const CLOCK_SKEW: u64 = 30;
const DOMAIN: &[u8] = b"mesh-moe/discovery-binding/v1\0";
const MAGIC: &[u8; 4] = b"MMBD";
const VERSION: u16 = 1;
const SIGNATURE_BYTES: usize = 64;

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// An Ed25519 node key; intentionally implements neither Debug nor Display.
pub struct NodeIdentity {
    key: identity::Keypair,
}

impl NodeIdentity {
    pub fn generate() -> Self {
        Self {
            key: identity::Keypair::generate_ed25519(),
        }
    }

    /// Only canonical libp2p protobuf Ed25519 private keys are accepted.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.is_empty() || bytes.len() > MAX_KEY_BYTES {
            return Err(invalid("invalid node key length"));
        }
        let key = identity::Keypair::from_protobuf_encoding(bytes)
            .map_err(|_| invalid("invalid node key encoding"))?;
        key.clone()
            .try_into_ed25519()
            .map_err(|_| invalid("node key must be Ed25519"))?;
        let canonical = key
            .to_protobuf_encoding()
            .map_err(|_| invalid("cannot encode node key"))?;
        if canonical != bytes {
            return Err(invalid("noncanonical node key encoding"));
        }
        Ok(Self { key })
    }

    /// Secret material: callers must persist it using owner-only permissions.
    pub fn secret_bytes(&self) -> io::Result<Vec<u8>> {
        self.key
            .to_protobuf_encoding()
            .map_err(|_| invalid("cannot encode node key"))
    }

    pub fn peer_id(&self) -> PeerId {
        self.key.public().to_peer_id()
    }

    pub fn keypair(&self) -> identity::Keypair {
        self.key.clone()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub node_id: PeerId,
    pub tls_id: [u8; 32],
    pub address: SocketAddr,
    pub issued_at: u64,
    pub expires_at: u64,
}

impl Binding {
    /// Canonical MMBD/u16-v1/public-key32/TLS-ID32/issued-u64/expires-u64/
    /// family-u8/address4-or-16/port-u16/signature64. Integers are big-endian.
    /// The domain prefix and the complete preceding body are signed together.
    pub fn sign(
        node: &NodeIdentity,
        tls_id: [u8; 32],
        address: SocketAddr,
        now: u64,
        ttl: u64,
    ) -> io::Result<Vec<u8>> {
        valid_address(address)?;
        if !(1..=MAX_TTL).contains(&ttl) {
            return Err(invalid("binding TTL must be 1..300 seconds"));
        }
        let expires = now
            .checked_add(ttl)
            .ok_or_else(|| invalid("binding expiry overflow"))?;
        let public = node
            .key
            .public()
            .try_into_ed25519()
            .map_err(|_| invalid("node key must be Ed25519"))?;
        let mut body = Vec::with_capacity(169);
        body.extend_from_slice(MAGIC);
        body.extend_from_slice(&VERSION.to_be_bytes());
        body.extend_from_slice(&public.to_bytes());
        body.extend_from_slice(&tls_id);
        body.extend_from_slice(&now.to_be_bytes());
        body.extend_from_slice(&expires.to_be_bytes());
        match address.ip() {
            IpAddr::V4(ip) => {
                body.push(4);
                body.extend_from_slice(&ip.octets());
            }
            IpAddr::V6(ip) => {
                body.push(6);
                body.extend_from_slice(&ip.octets());
            }
        }
        body.extend_from_slice(&address.port().to_be_bytes());
        let signature = node
            .key
            .sign(&signed_message(&body))
            .map_err(|_| invalid("binding signing failed"))?;
        if signature.len() != SIGNATURE_BYTES {
            return Err(invalid("invalid Ed25519 signature length"));
        }
        body.extend_from_slice(&signature);
        Ok(body)
    }

    pub fn verify(bytes: &[u8], expected: PeerId, now: u64) -> io::Result<Self> {
        let binding = Self::verify_any(bytes, now)?;
        if binding.node_id != expected {
            return Err(invalid("binding node ID mismatch"));
        }
        Ok(binding)
    }

    /// Verify an assertion without preselecting the node. The returned identity
    /// is authenticated only as its own signer; it is not an enrollment grant.
    pub fn verify_any(bytes: &[u8], now: u64) -> io::Result<Self> {
        // IPv4 is the shortest encoding. The IPv6 variant is exactly 12 bytes longer.
        if bytes.len() < 157 || bytes.len() > MAX_BINDING_BYTES {
            return Err(invalid("invalid binding length"));
        }
        let mut reader = Reader { bytes, offset: 0 };
        if &reader.take::<4>()? != MAGIC || u16::from_be_bytes(reader.take()?) != VERSION {
            return Err(invalid("unsupported binding format"));
        }
        let public_bytes = reader.take::<32>()?;
        let public = identity::ed25519::PublicKey::try_from_bytes(&public_bytes)
            .map_err(|_| invalid("invalid Ed25519 public key"))?;
        let node_id = identity::PublicKey::from(public).to_peer_id();
        let tls_id = reader.take()?;
        let issued_at = u64::from_be_bytes(reader.take()?);
        let expires_at = u64::from_be_bytes(reader.take()?);
        let ip = match reader.take::<1>()?[0] {
            4 => IpAddr::V4(Ipv4Addr::from(reader.take::<4>()?)),
            6 => IpAddr::V6(Ipv6Addr::from(reader.take::<16>()?)),
            _ => return Err(invalid("invalid binding address family")),
        };
        let address = SocketAddr::new(ip, u16::from_be_bytes(reader.take()?));
        valid_address(address)?;
        let signed_end = reader.offset;
        let signature = reader.take::<SIGNATURE_BYTES>()?;
        if reader.offset != bytes.len() {
            return Err(invalid("trailing binding bytes"));
        }
        let ttl = expires_at
            .checked_sub(issued_at)
            .ok_or_else(|| invalid("binding expiry precedes issue time"))?;
        if !(1..=MAX_TTL).contains(&ttl) || now >= expires_at {
            return Err(invalid("binding expired or invalid TTL"));
        }
        if issued_at > now && issued_at - now > CLOCK_SKEW {
            return Err(invalid("binding issued too far in future"));
        }
        let verifier = ed25519_dalek::VerifyingKey::from_bytes(&public_bytes)
            .map_err(|_| invalid("invalid Ed25519 public key"))?;
        verifier
            .verify_strict(
                &signed_message(&bytes[..signed_end]),
                &ed25519_dalek::Signature::from_bytes(&signature),
            )
            .map_err(|_| invalid("invalid binding signature"))?;
        Ok(Self {
            node_id,
            tls_id,
            address,
            issued_at,
            expires_at,
        })
    }
}

fn signed_message(body: &[u8]) -> Vec<u8> {
    let mut message = Vec::with_capacity(DOMAIN.len() + body.len());
    message.extend_from_slice(DOMAIN);
    message.extend_from_slice(body);
    message
}

fn valid_address(address: SocketAddr) -> io::Result<()> {
    if address.port() == 0
        || address.ip().is_unspecified()
        || address.ip().is_multicast()
        || matches!(address.ip(), IpAddr::V4(ip) if ip.is_broadcast())
    {
        return Err(invalid("invalid binding endpoint"));
    }
    if let SocketAddr::V6(v6) = address
        && (v6.scope_id() != 0 || v6.flowinfo() != 0)
    {
        return Err(invalid("scoped or flow-labelled binding endpoint"));
    }
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let end = self
            .offset
            .checked_add(N)
            .ok_or_else(|| invalid("binding offset overflow"))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| invalid("truncated binding"))?;
        self.offset = end;
        value.try_into().map_err(|_| invalid("truncated binding"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddrV6;

    fn node() -> NodeIdentity {
        NodeIdentity {
            key: identity::Keypair::ed25519_from_bytes([7; 32]).unwrap(),
        }
    }
    fn address() -> SocketAddr {
        "127.0.0.1:7777".parse().unwrap()
    }

    #[test]
    fn deterministic_sign_decode_and_reload_stability() {
        let node = node();
        let restored = NodeIdentity::from_bytes(&node.secret_bytes().unwrap()).unwrap();
        assert_eq!(restored.peer_id(), node.peer_id());
        let bytes = Binding::sign(&node, [3; 32], address(), 100, 300).unwrap();
        assert_eq!(bytes.len(), 157);
        assert_eq!(
            bytes,
            Binding::sign(&restored, [3; 32], address(), 100, 300).unwrap()
        );
        assert_eq!(
            Binding::verify(&bytes, node.peer_id(), 100).unwrap(),
            Binding {
                node_id: node.peer_id(),
                tls_id: [3; 32],
                address: address(),
                issued_at: 100,
                expires_at: 400,
            }
        );
        assert_eq!(node.keypair().public().to_peer_id(), node.peer_id());
    }

    #[test]
    fn every_tampered_byte_truncation_and_trailing_data_is_rejected() {
        let node = node();
        let bytes = Binding::sign(&node, [3; 32], address(), 100, 50).unwrap();
        for index in 0..bytes.len() {
            let mut altered = bytes.clone();
            altered[index] ^= 1;
            assert!(Binding::verify(&altered, node.peer_id(), 100).is_err());
        }
        for end in 0..bytes.len() {
            assert!(Binding::verify(&bytes[..end], node.peer_id(), 100).is_err());
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(Binding::verify(&trailing, node.peer_id(), 100).is_err());
        assert!(Binding::verify(&[0; MAX_BINDING_BYTES + 1], node.peer_id(), 100).is_err());
    }

    #[test]
    fn expiry_clock_skew_wrong_identity_and_overflow() {
        let node = node();
        let bytes = Binding::sign(&node, [3; 32], address(), 100, 10).unwrap();
        assert!(Binding::verify(&bytes, node.peer_id(), 109).is_ok());
        assert!(Binding::verify(&bytes, node.peer_id(), 110).is_err());
        assert!(Binding::verify(&bytes, node.peer_id(), 70).is_ok());
        assert!(Binding::verify(&bytes, node.peer_id(), 69).is_err());
        assert!(Binding::verify(&bytes, NodeIdentity::generate().peer_id(), 100).is_err());
        assert!(Binding::sign(&node, [3; 32], address(), u64::MAX, 1).is_err());
        assert!(Binding::sign(&node, [3; 32], address(), 0, 0).is_err());
        assert!(Binding::sign(&node, [3; 32], address(), 0, 301).is_err());
    }

    #[test]
    fn endpoint_validation_and_ipv6_roundtrip() {
        let node = node();
        for address in [
            "127.0.0.1:0".parse().unwrap(),
            "0.0.0.0:9".parse().unwrap(),
            "224.0.0.1:9".parse().unwrap(),
            "255.255.255.255:9".parse().unwrap(),
            "[::]:9".parse().unwrap(),
            "[ff02::1]:9".parse().unwrap(),
            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 9, 0, 1)),
            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 9, 1, 0)),
        ] {
            assert!(Binding::sign(&node, [3; 32], address, 100, 10).is_err());
        }
        for address in [
            "[::1]:7777".parse().unwrap(),
            "192.168.1.2:7777".parse().unwrap(),
            "[2001:db8::1]:7777".parse().unwrap(),
        ] {
            let bytes = Binding::sign(&node, [3; 32], address, 100, 10).unwrap();
            assert_eq!(
                Binding::verify(&bytes, node.peer_id(), 100)
                    .unwrap()
                    .address,
                address
            );
        }
    }

    #[test]
    fn malformed_private_keys_are_rejected_without_accepting_trailing_fields() {
        for bytes in [vec![], vec![0; 32], vec![0; MAX_KEY_BYTES + 1]] {
            assert!(NodeIdentity::from_bytes(&bytes).is_err());
        }
        let mut secret = node().secret_bytes().unwrap();
        secret.extend_from_slice(&[0x18, 0]);
        assert!(NodeIdentity::from_bytes(&secret).is_err());
    }

    #[test]
    fn tls_certificate_rotation_does_not_rotate_node_identity() {
        let node = node();
        let a = Binding::sign(&node, [1; 32], address(), 100, 10).unwrap();
        let b = Binding::sign(&node, [2; 32], address(), 101, 10).unwrap();
        let a = Binding::verify(&a, node.peer_id(), 101).unwrap();
        let b = Binding::verify(&b, node.peer_id(), 101).unwrap();
        assert_eq!(a.node_id, b.node_id);
        assert_ne!(a.tls_id, b.tls_id);
    }

    #[test]
    fn verify_any_authenticates_signer_and_rejects_weak_key_forgery() {
        let node = node();
        let mut bytes = Binding::sign(&node, [3; 32], address(), 100, 10).unwrap();
        assert_eq!(
            Binding::verify_any(&bytes, 100).unwrap().node_id,
            node.peer_id()
        );
        // Edwards identity A=R=(0,1), S=0 can satisfy non-strict verification
        // without knowing any private key. verify_strict must reject it.
        let mut weak = [0; 32];
        weak[0] = 1;
        bytes[6..38].copy_from_slice(&weak);
        let end = bytes.len();
        bytes[end - 64..].fill(0);
        bytes[end - 64..end - 32].copy_from_slice(&weak);
        assert!(Binding::verify_any(&bytes, 100).is_err());
    }
}
