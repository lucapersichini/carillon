//! Fixed-trace three-process MoE: odd IDs local, even IDs split modulo four.
use mesh_model::{RealCatalog, Result};
use mesh_peer::{Peer, quic::QuicTransport, tls::TlsTransport};
use serde_json::json;
use std::{
    io::Write,
    net::TcpListener,
    path::Path,
    time::{Duration, Instant},
};
#[path = "multi_support/config.rs"]
mod configuration;
#[path = "multi_support/dispatch.rs"]
mod dispatch;
#[path = "../../../crates/mesh-model/examples/compare-generation.rs"]
mod generation;
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "multi_support/remote.rs"]
mod remote;
use configuration::config;
fn serve(a: &[String], private: bool) -> Result<()> {
    let shard: u32 = a[6].parse()?;
    if !matches!(shard, 0 | 2) || !matches!(a[5].as_str(), "tls" | "persistent" | "quic") {
        return Err("invalid shard/transport".into());
    }
    let tls = TlsTransport::load(
        &Path::new(&a[2]).join("cert.der"),
        &Path::new(&a[2]).join("key.der"),
        Path::new(&a[3]),
    )?;
    let cache_mib = a.get(7).map(|s| s.parse()).transpose()?.unwrap_or(420);
    if !(24..=2016).contains(&cache_mib) {
        return Err("worker cache must be 24..2016 MiB".into());
    }
    let catalog = RealCatalog::open(Path::new(&a[1]), 33 * 1024 * 1024, cache_mib * 1024 * 1024)?;
    let ids = catalog
        .expert_ids()
        .into_iter()
        .filter(|id| id % 4 == shard)
        .collect();
    let peer = Peer::with_real_experts(catalog, ids, &tls)?;
    let address = lab_network::endpoint(&a[4], private)?;
    if a[5] == "quic" {
        let endpoint = QuicTransport::bind(address, &tls)?;
        println!("{}", json!({"ready":true,"shard":shard}));
        std::io::stdout().flush()?;
        endpoint.serve(&peer, 32, Duration::from_secs(10))?;
    } else {
        let listener = TcpListener::bind(address)?;
        println!("{}", json!({"ready":true,"shard":shard}));
        std::io::stdout().flush()?;
        if a[5] == "persistent" {
            peer.serve_tls_persistent(listener, 32, Duration::from_secs(10), &tls)?;
        } else {
            peer.serve_tls(listener, 4096, Duration::from_secs(10), &tls)?;
        }
    }
    Ok(())
}
fn check(a: &[String], private: bool) -> Result<()> {
    if !matches!(a[5].as_str(), "serial" | "parallel") {
        return Err("dispatch must be serial or parallel".into());
    }
    let parallel = a[5] == "parallel";
    let clock = Instant::now();
    let (mode, workers) = config(Path::new(&a[4]), private)?;
    let tls = workers
        .iter()
        .map(|w| {
            TlsTransport::load(
                &Path::new(&a[3]).join("cert.der"),
                &Path::new(&a[3]).join("key.der"),
                &w.trust,
            )
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    if tls[0].trusted_id() == tls[1].trusted_id() {
        return Err("remote shards require distinct pinned identities".into());
    }
    let mut first = remote::Lane::open(
        Path::new(&a[2]),
        &tls[0],
        workers[0].address,
        &mode,
        workers[0].shard,
    )?;
    let mut second = match remote::Lane::open(
        Path::new(&a[2]),
        &tls[1],
        workers[1].address,
        &mode,
        workers[1].shard,
    ) {
        Ok(lane) => lane,
        Err(e) => {
            let _ = first.disconnect();
            return Err(e);
        }
    };
    let setup_ms = clock.elapsed().as_secs_f64() * 1000.;
    let started = Instant::now();
    let mut stats = dispatch::Stats::default();
    let result = generation::run_grouped(Path::new(&a[1]), &mut |layer, ids, input, local| {
        if stats.groups == 0 {
            eprintln!("GROUP_DISPATCH_STARTED");
        }
        dispatch::execute(
            ids,
            input.len(),
            parallel,
            local,
            |id| first.execute(layer, id, input),
            |id| second.execute(layer, id, input),
            &mut stats,
        )
    });
    let cleanup_first = first.disconnect();
    let cleanup_second = second.disconnect();
    let report = result?;
    cleanup_first?;
    cleanup_second?;
    if stats.groups != 48
        || first.calls == 0
        || second.calls == 0
        || (parallel && stats.three_lane_groups == 0)
    {
        return Err("multi-provider path not exercised".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"multi-model-peer-check-v1","transport":mode,"dispatch":a[5],"scope":"fixed two-step trace plus rejected-append replay; same-token three-lane execution, no general chat or LAN scaling claim","setup_ms":setup_ms,"wall_ms":started.elapsed().as_secs_f64()*1000.,"groups":stats.report(),"workers":[{"shard":0,"calls":first.calls,"invocation_ms":first.invocation_ms,"transport_stats":first.transport_stats()?},{"shard":2,"calls":second.calls,"invocation_ms":second.invocation_ms,"transport_stats":second.transport_stats()?}],"report":report})
        )?
    );
    Ok(())
}
fn main() -> Result<()> {
    let (a, private) = lab_network::arguments(std::env::args().skip(1).collect());
    match a.first().map(String::as_str) {
        Some("serve") if matches!(a.len(),7|8)=>serve(&a,private),
        Some("check") if a.len()==6=>check(&a,private),
        _=>Err("usage: multi-model-peer serve CATALOG IDENTITY TRUST_CERT ADDRESS tls|persistent|quic 0|2 [CACHE_MIB] [--private-lab]; or check GENERATION CATALOG IDENTITY CONFIG_JSON serial|parallel [--private-lab]".into())
    }
}
