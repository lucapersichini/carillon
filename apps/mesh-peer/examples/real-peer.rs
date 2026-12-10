//! Explicit mTLS local/LAN component lab. Both roles use the same peer runtime.
use mesh_model::RealCatalog;
use mesh_peer::{
    Peer, Transport, quic::QuicTransport, session::SessionTransport, tls::TlsTransport,
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{self, Read, Write},
    net::TcpListener,
    path::Path,
    time::{Duration, Instant},
};
fn run() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if !(6..=7).contains(&a.len()) {
        return Err(
            "usage: real-peer ROOT IDENTITY_DIR TRUST_CERT serve|check ADDRESS even|odd [tls|quic]"
                .into(),
        );
    }
    let transport_name = a.get(6).map(String::as_str).unwrap_or("tls");
    if !matches!(transport_name, "tls" | "quic") {
        return Err("invalid transport; expected tls or quic".into());
    }
    let root = Path::new(&a[0]);
    let identity = Path::new(&a[1]);
    if !matches!(a[3].as_str(), "serve" | "check") || !matches!(a[5].as_str(), "even" | "odd") {
        return Err("invalid role/subset".into());
    }
    let tls = TlsTransport::load(
        &identity.join("cert.der"),
        &identity.join("key.der"),
        Path::new(&a[2]),
    )?;
    let catalog = RealCatalog::open(root, 32 * 1024 * 1024, 96 * 1024 * 1024)?;
    let ids: Vec<_> = catalog
        .expert_ids()
        .into_iter()
        .filter(|id| (*id % 2 == 0) == (a[5] == "even"))
        .collect();
    let peer = Peer::with_real_experts(catalog, ids, &tls)?;
    let timeout = Duration::from_secs(2);
    if a[3] == "serve" {
        if transport_name == "quic" {
            let endpoint = QuicTransport::bind(a[4].parse()?, &tls)?;
            println!(
                "{}",
                json!({"ready":true,"address":endpoint.local_addr()?.to_string(),"transport":"quic"})
            );
            io::stdout().flush()?;
            endpoint.serve(&peer, 1, timeout)?;
            return Ok(());
        }
        let listener = TcpListener::bind(&a[4])?;
        println!(
            "{}",
            json!({"ready":true,"address":listener.local_addr()?.to_string()})
        );
        io::stdout().flush()?;
        peer.serve_tls_persistent(listener, 1, timeout, &tls)?;
        return Ok(());
    }
    let address: std::net::SocketAddr = a[4].parse()?;
    let mut bytes = Vec::new();
    File::open(root.join("oracle.json"))?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("oracle byte limit".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    let samples = oracle["samples"].as_array().ok_or("missing samples")?;
    if samples.is_empty() || samples.len() > 16 {
        return Err("invalid sample count".into());
    }
    let start = Instant::now();
    let session = (transport_name == "tls").then(|| SessionTransport::new(Some(&tls)));
    let quic = if transport_name == "quic" {
        Some(QuicTransport::bind(
            if address.is_ipv4() {
                "0.0.0.0:0"
            } else {
                "[::]:0"
            }
            .parse()?,
            &tls,
        )?)
    } else {
        None
    };
    let transport: &dyn Transport = match (&session, &quic) {
        (Some(session), _) => session,
        (_, Some(quic)) => quic,
        _ => unreachable!("validated transport"),
    };
    let endpoint_setup_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let advertisement = peer.describe_with(transport, address, timeout)?;
    let describe_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut reports = Vec::new();
    for sample in samples {
        let vector = |v: &Value| -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
            v.as_array()
                .ok_or("missing vector")?
                .iter()
                .map(|x| {
                    let n = x.as_f64().ok_or("invalid number")? as f32;
                    if !n.is_finite() {
                        return Err("nonfinite number".into());
                    }
                    Ok(n)
                })
                .collect()
        };
        let input = vector(&sample["input"])?;
        let reference = vector(&sample["output"])?;
        let start = Instant::now();
        let result =
            peer.infer_advertised_with(transport, address, &input, timeout, &advertisement)?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        if result.output.len() != reference.len() || result.remote_experts == 0 {
            return Err("invalid/unexercised remote result".into());
        }
        let mut max_error = 0_f64;
        for (&x, &r) in result.output.iter().zip(&reference) {
            let e = (x as f64 - r as f64).abs();
            max_error = max_error.max(e);
            if e > 1e-5 + 1e-4 * (r as f64).abs() {
                return Err(format!("real distributed oracle mismatch: {e}").into());
            }
        }
        reports.push(json!({"sample":sample["name"],"remote_experts":result.remote_experts,"output_elements":result.output.len(),"max_abs_error":max_error,"wall_ms":wall_ms}));
    }
    let stats = if let Some(session) = &session {
        session.disconnect()?;
        session.stats()?
    } else {
        let quic = quic.as_ref().expect("validated transport");
        quic.disconnect()?;
        quic.stats()?
    };
    println!(
        "{}",
        json!({"status":"passed","transport":transport_name,"endpoint_setup_ms":endpoint_setup_ms,"describe_ms":describe_ms,"samples":reports,"connections":stats.connections,"requests":stats.requests,"reused_requests":stats.reused_requests})
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
