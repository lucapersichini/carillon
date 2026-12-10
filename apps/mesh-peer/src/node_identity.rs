//! Owner-protected persistent node identity, separate from TLS certificate rotation.
use mesh_discovery::identity::{MAX_KEY_BYTES, NodeIdentity};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

pub fn load(path: &Path) -> io::Result<NodeIdentity> {
    let mut bytes = Vec::new();
    File::open(path.join("node-key.protobuf"))?
        .take((MAX_KEY_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    NodeIdentity::from_bytes(&bytes)
}

/// Creates a new private directory; existing directories and keys are never overwritten.
pub fn create(path: &Path) -> io::Result<(NodeIdentity, [u8; 32])> {
    let identity = NodeIdentity::generate();
    let tls_id = crate::tls::init_identity(path)?;
    crate::tls::write_new(&path.join("node-key.protobuf"), &identity.secret_bytes()?)?;
    Ok((identity, tls_id))
}
