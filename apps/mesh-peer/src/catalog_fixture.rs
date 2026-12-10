//! Authored BF16 experts and certificates shared by the tests of peers that serve real experts.
use super::tls::TlsTransport;
use mesh_engine::bf16::Bf16Kernel;
use mesh_model::ExpertPolicy;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub(crate) const INPUT: usize = 128;
pub(crate) const HIDDEN: usize = 64;
pub(crate) const EXPERTS: usize = 12;
pub(crate) const POLICY: ExpertPolicy = ExpertPolicy::OriginalBf16(Bf16Kernel::Auto);

/// A safetensors file of named tensors `(name, dtype, shape, bytes)`: an 8-byte header length, the JSON header
/// and the data, as the format defines them.
pub(crate) fn safetensors(tensors: &[(&str, &str, [usize; 2], &[u8])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0;
    for (name, dtype, shape, data) in tensors {
        header.insert(
            (*name).into(),
            json!({"dtype":dtype,"shape":shape,"data_offsets":[offset, offset + data.len()]}),
        );
        offset += data.len();
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    for (.., data) in tensors {
        file.extend_from_slice(data);
    }
    file
}

/// Twelve authored BF16 experts of three 64 x 128 matrices whose weights use six exponents of either sign.
pub(crate) fn fixture(root: &Path) {
    fs::create_dir(root).unwrap();
    let raw = vec![0.001f32; EXPERTS * INPUT]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let router = safetensors(&[("router", "F32", [EXPERTS, INPUT], &raw)]);
    fs::write(root.join("router.safetensors"), &router).unwrap();
    let mut experts = serde_json::Map::new();
    for id in 0..EXPERTS as u64 {
        let mut seed = 42u64 + id * 17;
        let mut matrix = |count: usize| {
            (0..count)
                .flat_map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let w = (((seed >> 32) & 1) as u16) << 15
                        | ((119 + (seed / 100) % 4) as u16) << 7
                        | ((seed >> 40) & 127) as u16;
                    w.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let (a, b, c) = (
            matrix(INPUT * HIDDEN),
            matrix(INPUT * HIDDEN),
            matrix(INPUT * HIDDEN),
        );
        let bytes = safetensors(&[
            ("gate", "BF16", [HIDDEN, INPUT], &a),
            ("up", "BF16", [HIDDEN, INPUT], &b),
            ("down", "BF16", [INPUT, HIDDEN], &c),
        ]);
        fs::write(root.join(format!("expert-{id}.safetensors")), &bytes).unwrap();
        experts.insert(
            id.to_string(),
            json!({"sha256":format!("{:x}",Sha256::digest(&bytes)),"names":["gate","up","down"]}),
        );
    }
    let manifest = json!({"format":"mesh-gated-catalog-v1","model":"authored-placement","revision":"1","normalization":"full-softmax","input_size":INPUT,"hidden_size":HIDDEN,"total_experts":EXPERTS,"top_k":2,"router":{"sha256":format!("{:x}",Sha256::digest(&router)),"names":["router"]},"experts":experts});
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

pub(crate) fn transport() -> TlsTransport {
    let certificate = |name: &str| {
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(vec![name.into()])
            .unwrap()
            .self_signed(&key)
            .unwrap();
        (cert.der().to_vec(), key.serialize_der())
    };
    let (a, key) = certificate("mesh-peer");
    let (b, _) = certificate("mesh-other");
    TlsTransport::from_der(a, key, b).unwrap()
}
