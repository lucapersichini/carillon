//! Authored buffers only: compare SHA256 implementations, never skip validation.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

fn hash(bytes: &[u8], native: bool) -> [u8; 32] {
    if native {
        ring::digest::digest(&ring::digest::SHA256, bytes)
            .as_ref()
            .try_into()
            .unwrap()
    } else {
        Sha256::digest(bytes).into()
    }
}
fn main() {
    let mut rows = Vec::new();
    for size in [4096, 1024 * 1024, 12 * 1024 * 1024] {
        let bytes: Vec<u8> = (0..size).map(|i| ((i * 37 + i / 97) % 251) as u8).collect();
        let gold = hash(&bytes, false);
        assert_eq!(gold, hash(&bytes, true));
        let iterations = (128 * 1024 * 1024 / size).clamp(8, 4096);
        for round in 0..3 {
            for native in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let start = Instant::now();
                for _ in 0..iterations {
                    assert_eq!(black_box(hash(black_box(&bytes), native)), gold);
                }
                rows.push(json!({"bytes":size,"iterations":iterations,"round":round,
                    "backend":if native {"ring-0.17.14"} else {"sha2-0.10.9"},
                    "wall_ns":start.elapsed().as_nanos(),"matched":true}));
            }
        }
    }
    let sha_ni = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("sha")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    println!(
        "{}",
        json!({"schema":"mesh-weight-integrity-bench-v1", "os":std::env::consts::OS,
        "arch":std::env::consts::ARCH,"sha_ni":sha_ni,"threads":1,"authored_only":true,
        "scope":"SHA256 only; no file I/O or model inference; buffers repeatedly reused", "samples":rows})
    );
}
