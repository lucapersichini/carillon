//! Experimental loopback-only provider discovery; inference trust stays explicit.
pub mod identity;
pub mod node;
pub mod policy;
pub mod store;
use sha2::{Digest, Sha256};
use std::io;
pub const MAX_CATALOG: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey(pub [u8; 32]);
impl ExpertKey {
    pub fn new(model: [u8; 32], layer: u32, expert: u32, artifact: [u8; 32], layout: u16) -> Self {
        let mut digest = Sha256::new();
        digest.update(b"mesh-moe/expert-provider/v1\0");
        digest.update(model);
        digest.update(layer.to_be_bytes());
        digest.update(expert.to_be_bytes());
        digest.update(artifact);
        digest.update(layout.to_be_bytes());
        Self(digest.finalize().into())
    }
    pub fn record_key(self) -> libp2p::kad::RecordKey {
        libp2p::kad::RecordKey::new(&self.0)
    }
}
pub fn binding_key(peer: libp2p::PeerId) -> libp2p::kad::RecordKey {
    let mut hash = Sha256::new();
    hash.update(b"mesh-moe/node-binding/v1\0");
    hash.update(peer.to_bytes());
    libp2p::kad::RecordKey::new(&hash.finalize().to_vec())
}
pub fn unix_now() -> io::Result<u64> {
    Ok(std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_secs())
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
