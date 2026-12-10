//! Authored-fixture four-process correctness probe; no language-model loading.
use mesh_engine::ReferenceBackend;
use mesh_model::{ExpertPolicy, RealCatalog, Result};
use mesh_peer::{
    Peer,
    tls::{TlsPeerSet, certificate_id},
};
use serde_json::json;
use std::{io::Write, path::Path};
#[path = "resident_support/config.rs"]
mod configuration;
#[path = "resident_support/dispatch.rs"]
mod dispatch;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "resident_support/remote.rs"]
mod remote;
#[path = "resident_support/report.rs"]
mod report;
fn main() -> Result<()> {
    let (a, private) = lab_network::arguments(std::env::args().skip(1).collect());
    if a.len() != 3 {
        return Err("usage: resident-four-probe ROOT IDENTITY CONFIG [--private-lab]".into());
    }
    let cfg = configuration::load(Path::new(&a[2]), private)?;
    let trusts = cfg
        .workers
        .iter()
        .map(|w| w.trust.clone())
        .collect::<Vec<_>>();
    let pool = TlsPeerSet::load(
        &Path::new(&a[1]).join("cert.der"),
        &Path::new(&a[1]).join("key.der"),
        &trusts,
    )?;
    if pool.len() != 3 {
        return Err("three distinct pinned worker identities required".into());
    }
    let mut catalog = RealCatalog::open(Path::new(&a[0]), 1024 * 1024, 1024 * 1024)?;
    catalog.set_profiling(true);
    let shape = catalog.shape();
    if shape.experts != 4 || shape.input != 1 {
        return Err("probe requires authored four-expert scalar fixture".into());
    }
    let peer = Peer::with_resident_real_experts(
        catalog,
        vec![0],
        pool.server_transport(),
        ExpertPolicy::Auto,
    )?;
    let transports = trusts
        .iter()
        .map(|p| {
            Ok(pool
                .get(&certificate_id(&std::fs::read(p)?))
                .ok_or("untrusted worker")?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut one = remote::Lane::open(
        &peer,
        transports[0],
        cfg.workers[0].address,
        &cfg.mode,
        1,
        64,
    )?;
    let mut two = remote::Lane::open(
        &peer,
        transports[1],
        cfg.workers[1].address,
        &cfg.mode,
        2,
        64,
    )?;
    let mut three = remote::Lane::open(
        &peer,
        transports[2],
        cfg.workers[2].address,
        &cfg.mode,
        3,
        64,
    )?;
    println!("{}", json!({"phase":"ready"}));
    std::io::stdout().flush()?;
    // Controller removes authored payloads here, after all four admissions.
    let mut signal = String::new();
    std::io::stdin().read_line(&mut signal)?;
    if signal.trim() == "disconnect" {
        let before = report::peer(&peer)?;
        let started = std::time::Instant::now();
        let result = dispatch::execute(
            &[0, 1, 2, 3],
            1,
            true,
            |group| {
                group
                    .iter()
                    .map(|id| Ok(peer.model().execute_expert(*id, &[1.], &ReferenceBackend)?))
                    .collect()
            },
            |group| one.execute_many(0, group, &[1.]),
            |group| two.execute_many(0, group, &[1.]),
            |group| three.execute_many(0, group, &[1.]),
            &mut dispatch::Stats::default(),
        );
        let failed = result.is_err();
        // The dead owner is never replaced by local execution. Drain only live peers.
        let close = [
            two.finish_sessions(cfg.sessions),
            three.finish_sessions(cfg.sessions),
        ];
        for c in close {
            c?;
        }
        if !failed {
            return Err("disconnected resident owner unexpectedly succeeded".into());
        }
        println!(
            "{}",
            json!({"schema":"mesh-four-resident-failure-v1","expected_error":true,"wall_ms":started.elapsed().as_secs_f64()*1000.,"before":before,"after":report::peer(&peer)?})
        );
        return Ok(());
    }
    if signal.trim() != "execute" {
        return Err("missing controller execution signal".into());
    }
    let before = report::peer(&peer)?;
    let mut stats = dispatch::Stats::default();
    let mut outputs = Vec::new();
    for input in [-0.5, 0.25, 1.0] {
        for parallel in [false, true] {
            let values = dispatch::execute(
                &[0, 1, 2, 3],
                1,
                parallel,
                |group| {
                    group
                        .iter()
                        .map(|id| {
                            Ok(peer
                                .model()
                                .execute_expert(*id, &[input], &ReferenceBackend)?)
                        })
                        .collect()
                },
                |group| one.execute_many(0, group, &[input]),
                |group| two.execute_many(0, group, &[input]),
                |group| three.execute_many(0, group, &[input]),
                &mut stats,
            )?;
            outputs.push(json!({"input":input,"parallel":parallel,"outputs":values}));
        }
    }
    let network = json!([
        one.transport_stats()?,
        two.transport_stats()?,
        three.transport_stats()?
    ]);
    let drains = [
        one.finish_sessions(cfg.sessions)?,
        two.finish_sessions(cfg.sessions)?,
        three.finish_sessions(cfg.sessions)?,
    ];
    println!(
        "{}",
        json!({"schema":"mesh-four-resident-probe-v1","outputs":outputs,"dispatch":stats.report(),"network":network,"drained_sessions":drains,"before":before,"after":report::peer(&peer)?})
    );
    Ok(())
}
