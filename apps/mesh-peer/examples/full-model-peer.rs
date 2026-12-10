//! Development full decoder / existing universal-peer protocol bridge.
use mesh_model::{RealCatalog, Result};
use mesh_peer::{
    Peer, Transport, quic::QuicTransport, session::SessionTransport, tls::TlsTransport,
};
use serde_json::json;
use std::{
    io::{self, Write},
    net::TcpListener,
    path::Path,
    time::{Duration, Instant},
};
#[path = "../../../crates/mesh-model/examples/compare-generation.rs"]
mod generation;
#[path = "session_support/lab_network.rs"]
mod lab_network;

fn main() -> Result<()> {
    let (a, private_lab) = lab_network::arguments(std::env::args().skip(1).collect());
    if a.len() != 7
        || !matches!(a[4].as_str(), "serve" | "serve-load" | "check")
        || !matches!(a[6].as_str(), "tls" | "persistent" | "quic")
    {
        return Err("usage: full-model-peer GENERATION_ROOT CATALOG_ROOT IDENTITY_DIR TRUST_CERT serve|serve-load|check ADDRESS tls|persistent|quic [--private-lab]".into());
    }
    let serving = a[4] != "check";
    let repeated = a[4] == "serve-load";
    let setup = Instant::now();
    let timeout = Duration::from_secs(10);
    let tls = TlsTransport::load(
        &Path::new(&a[2]).join("cert.der"),
        &Path::new(&a[2]).join("key.der"),
        Path::new(&a[3]),
    )?;
    let catalog = RealCatalog::open(Path::new(&a[1]), 33 * 1024 * 1024, 420 * 1024 * 1024)?;
    let ids = catalog
        .expert_ids()
        .into_iter()
        .filter(|i| (*i % 2 == 0) == serving)
        .collect();
    let peer = Peer::with_real_experts(catalog, ids, &tls)?;
    let address = lab_network::endpoint(&a[5], private_lab)?;
    if serving {
        if a[6] == "quic" {
            let endpoint = QuicTransport::bind(address, &tls)?;
            println!(
                "{}",
                json!({"ready":true,"address":endpoint.local_addr()?.to_string()})
            );
            io::stdout().flush()?;
            endpoint.serve(&peer, if repeated { 16 } else { 1 }, timeout)?;
        } else {
            let listener = TcpListener::bind(address)?;
            println!(
                "{}",
                json!({"ready":true,"address":listener.local_addr()?.to_string()})
            );
            io::stdout().flush()?;
            if a[6] == "persistent" {
                peer.serve_tls_persistent(listener, if repeated { 16 } else { 1 }, timeout, &tls)?;
            } else {
                peer.serve_tls(listener, if repeated { 4096 } else { 1024 }, timeout, &tls)?;
            }
        }
        return Ok(());
    }
    let persistent = SessionTransport::new(Some(&tls));
    let quic = if a[6] == "quic" {
        Some(QuicTransport::bind(lab_network::quic_bind(address), &tls)?)
    } else {
        None
    };
    let transport: &dyn Transport = match a[6].as_str() {
        "tls" => &tls,
        "persistent" => &persistent,
        _ => quic.as_ref().ok_or("missing QUIC transport")?,
    };
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    let describe_start = Instant::now();
    let ad = peer.describe_with(transport, address, timeout)?;
    let describe_ms = describe_start.elapsed().as_secs_f64() * 1000.;
    if ad.experts.is_empty() || ad.experts.iter().any(|i| i % 2 != 0) {
        return Err("unexpected remote inventory".into());
    }
    let mut remote_calls = 0;
    let mut remote_ms = 0.;
    let start = Instant::now();
    let report = generation::run(Path::new(&a[0]), |layer, id, input| {
        if id % 2 != 0 {
            return Ok(None);
        }
        let flat = u32::try_from(layer * 64 + id)?;
        let start = Instant::now();
        let output =
            peer.execute_advertised_expert_with(transport, address, input, timeout, &ad, flat)?;
        remote_ms += start.elapsed().as_secs_f64() * 1000.;
        remote_calls += 1;
        Ok(Some(output))
    })?;
    if remote_calls == 0 {
        return Err("remote path unexercised".into());
    }
    persistent.disconnect()?;
    if let Some(q) = &quic {
        q.disconnect()?;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"full-model-peer-check-v1","transport":a[6],
        "scope":"fixed-trace authenticated expert laboratory; no physical LAN or capacity scaling claim", "private_lab":private_lab,
        "wall_ms":start.elapsed().as_secs_f64()*1000.,"setup_ms":setup_ms,"describe_ms":describe_ms,
        "remote_calls":remote_calls,"remote_invocation_ms":remote_ms,
        "report":report})
        )?
    );
    Ok(())
}
