//! Opt-in laboratory node with one owner for inference and provider publication.
use crate::{cache_json, hex};
use mesh_discovery::{ExpertKey, identity::Binding, node::DiscoveryNode, unix_now};
use mesh_peer::{Peer, node_identity, service::ManagedTlsServer, tls::TlsPeerSet};
use mesh_storage::CachedModel;
use std::{
    collections::HashMap,
    io::{self, Write},
    net::{SocketAddr, TcpListener},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn positive(
    options: &HashMap<&str, &str>,
    flag: &str,
    default: usize,
    max: usize,
) -> Result<usize> {
    let value = options
        .get(flag)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(default);
    if value == 0 || value > max {
        return Err(format!("{flag} must be 1..{max}").into());
    }
    Ok(value)
}
fn required<'a>(options: &'a HashMap<&str, &str>, flag: &str) -> Result<&'a str> {
    options
        .get(flag)
        .copied()
        .ok_or_else(|| format!("{flag} required").into())
}

pub fn run(raw: Vec<String>) -> Result<()> {
    if raw.iter().any(|v| v == "--help") {
        println!(
            "mesh-peer node --node-dir DIR --catalog STORE --trusted-cert CERT [--trusted-cert CERT ...] [--bootstrap /ip4/127.0.0.1/tcp/PORT/p2p/ID] [--provide none|all|even|odd] [--listen 127.0.0.1:0] [--seconds 30] [--ttl-secs 10] [--cache-budget-mib 16] [--router-budget-mib 16] [--max-connections 1000]\nOpt-in loopback laboratory. At most 8 distinct explicitly trusted certificates. One process owns TCP mutual TLS serving and TCP/Noise DHT discovery. All offered weights are integrity-checked before networking. Remote records may outlive shutdown until TTL expiry. QUIC and persistent sessions remain available through the separate serve command."
        );
        return Ok(());
    }
    let mut options = HashMap::new();
    let mut trusted_paths = Vec::new();
    let mut args = raw.iter().skip(1);
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--node-dir"
                | "--catalog"
                | "--trusted-cert"
                | "--bootstrap"
                | "--provide"
                | "--listen"
                | "--seconds"
                | "--ttl-secs"
                | "--cache-budget-mib"
                | "--router-budget-mib"
                | "--max-connections"
        ) {
            return Err(format!("unknown node option: {flag}").into());
        }
        let value = args
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or("missing node option value")?;
        if flag == "--trusted-cert" {
            if trusted_paths.len() >= 8 {
                return Err("at most 8 trusted certificates".into());
            }
            trusted_paths.push(std::path::PathBuf::from(value));
        } else if options.insert(flag.as_str(), value.as_str()).is_some() {
            return Err(format!("duplicate node option: {flag}").into());
        }
    }
    // All configuration/trust/weight checks precede listener creation and publication.
    let identity_dir = Path::new(required(&options, "--node-dir")?);
    let catalog = Path::new(required(&options, "--catalog")?);
    if trusted_paths.is_empty() {
        return Err("--trusted-cert required".into());
    }
    let seconds = positive(&options, "--seconds", 30, 3600)?;
    let ttl = positive(&options, "--ttl-secs", 10, 300)?;
    if ttl < 2 {
        return Err("--ttl-secs must be 2..300".into());
    }
    let max_connections = positive(&options, "--max-connections", 1000, 1_000_000)?;
    let cache_budget = positive(&options, "--cache-budget-mib", 16, 4096)?
        .checked_mul(1024 * 1024)
        .ok_or("cache budget overflow")?;
    let router_budget = positive(&options, "--router-budget-mib", 16, 4096)?
        .checked_mul(1024 * 1024)
        .ok_or("router budget overflow")?;
    let listen: SocketAddr = options
        .get("--listen")
        .copied()
        .unwrap_or("127.0.0.1:0")
        .parse()?;
    if !listen.ip().is_loopback() {
        return Err("node is loopback-only".into());
    }
    let bootstrap = options
        .get("--bootstrap")
        .map(|text| {
            if text.len() > 512 {
                return Err("bootstrap too long".into());
            }
            let address = text.parse()?;
            mesh_discovery::policy::bootstrap(&address)?;
            Ok::<_, Box<dyn std::error::Error>>(address)
        })
        .transpose()?;
    let subset = options.get("--provide").copied().unwrap_or("none");
    if !matches!(subset, "none" | "all" | "even" | "odd") {
        return Err("invalid provide subset".into());
    }
    let started = Instant::now();
    let identity = node_identity::load(identity_dir)?;
    let trusted = TlsPeerSet::load(
        &identity_dir.join("cert.der"),
        &identity_dir.join("key.der"),
        &trusted_paths,
    )?;
    let tls = trusted.server_transport();
    let cached = CachedModel::open(catalog, cache_budget, router_budget)?;
    if cached.config().experts > mesh_discovery::MAX_CATALOG {
        return Err("node catalog exceeds 64 experts".into());
    }
    let catalog_keys = (0..cached.config().experts)
        .map(|id| {
            Ok(ExpertKey::new(
                cached.model_id(),
                0,
                id as u32,
                cached.expert_artifact_id(id)?,
                1,
            ))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let count = cached.config().experts as u32;
    let served: Vec<u32> = match subset {
        "all" => (0..count).collect(),
        "even" => (0..count).step_by(2).collect(),
        "odd" => (1..count).step_by(2).collect(),
        _ => vec![],
    };
    if served.len() > 32 {
        return Err("at most 32 offered experts".into());
    }
    // Verify one expert at a time, then discard unpinned decoded weights. This
    // does not require the entire offered bank to fit in the RAM payload budget.
    for &id in &served {
        drop(cached.cache().acquire(id as usize)?);
        cached.cache().clear_unpinned()?;
    }
    let peer = Arc::new(Peer::with_cached_experts(cached, served)?.authenticated(tls));
    let keys: Vec<_> = peer
        .advertisement()
        .experts
        .iter()
        .map(|&id| catalog_keys[id as usize])
        .collect();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let result = runtime.block_on(async {
        let mut discovery = DiscoveryNode::new(&identity, catalog_keys, Duration::from_secs(ttl as u64))?;
        let discovery_address = discovery.ready().await?;
        if let Some(address) = bootstrap { discovery.add_bootstrap(address)?; }
        let listener = TcpListener::bind(listen)?;
        let mut server = ManagedTlsServer::start(peer.clone(), tls.clone(), listener, max_connections, Duration::from_secs(2))?;
        let inference_address = server.local_addr();
        let startup_us = started.elapsed().as_secs_f64() * 1e6;
        println!("NODE_READY {{\"node_id\":\"{}\",\"tls_id\":\"{}\",\"inference_address\":\"{}\",\"discovery_address\":\"{}\",\"experts\":{:?}}}", identity.peer_id(), hex(&peer.advertisement().peer_id), inference_address, discovery_address, peer.advertisement().experts);
        io::stdout().flush()?;
        let serving_started = Instant::now();
        let stop = serving_started + Duration::from_secs(seconds as u64);
        let mut refresh = Instant::now();
        let mut reported = false;
        let reason = loop {
            if peer.model().cache_stats()?.is_some_and(|s| s.load_errors != 0) { break "storage-error"; }
            if server.is_finished() { break "service-stopped"; }
            if Instant::now() >= stop { break "duration"; }
            if !keys.is_empty() && Instant::now() >= refresh {
                let binding = Binding::sign(&identity, tls.local_id(), inference_address, unix_now()?, ttl as u64)?;
                // Publication is gated on the service owner's current state;
                // remote TTL records remain eventual hints, never liveness proof.
                if server.is_finished() { break "service-stopped"; }
                match discovery.publish(binding, &keys) {
                    Ok(()) => {},
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {},
                    Err(e) => return Err(e.into()),
                }
                refresh = Instant::now() + Duration::from_secs(if reported { (ttl / 2) as u64 } else { 1 });
            }
            discovery.drive_for(Duration::from_millis(50).min(stop.saturating_duration_since(Instant::now()))).await?;
            if !reported && !keys.is_empty() && !server.is_finished() && discovery.stats().publications > keys.len() as u64 {
                // A cumulative counter reports progress, not distinct-key quorum.
                println!("NODE_PUBLICATION_PROGRESS {}", identity.peer_id());
                io::stdout().flush()?;
                reported = true;
            }
        };
        let stats = discovery.stats();
        // Drop the swarm before stopping inference: no further refresh can occur
        // while the TLS worker is being cancelled/joined.
        drop(discovery);
        let service = server.stop()?;
        println!("{{\"command\":\"node-summary\",\"node_id\":\"{}\",\"reason\":\"{reason}\",\"startup_us\":{startup_us},\"serving_us\":{},\"service\":{{\"accepted\":{},\"completed\":{},\"failed\":{}}},\"discovery\":{{\"queries\":{},\"query_errors\":{},\"publications\":{},\"rejected_records\":{},\"connections\":{}}},\"cache\":{}}}", identity.peer_id(), serving_started.elapsed().as_secs_f64()*1e6, service.accepted, service.completed, service.failed, stats.queries, stats.query_errors, stats.publications, stats.rejected_records, stats.connections, cache_json(peer.model().cache_stats()?));
        if reason == "storage-error" { return Err("offered expert storage failed; node stopped".into()); }
        Ok(())
    });
    drop(runtime);
    result
}
