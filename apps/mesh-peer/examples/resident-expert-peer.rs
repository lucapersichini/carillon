//! Bounded authenticated resident-shard lab service, not public discovery.
use mesh_model::{ExpertPolicy, RealCatalog, Result};
use mesh_peer::{
    Peer,
    quic::QuicTransport,
    tls::{TlsPeerSet, init_identity},
};
use serde_json::json;
use std::{
    io::{self, Write},
    net::TcpListener,
    path::Path,
    time::{Duration, Instant},
};
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "resident_support/head.rs"]
mod head;
#[path = "resident_support/heads.rs"]
mod heads;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[allow(dead_code)]
#[path = "cloud_support/model.rs"]
mod model;
#[path = "resident_support/qkv.rs"]
mod qkv;
#[path = "resident_support/report.rs"]
mod report;
/// Whether the owner `shard` of `shards` holds expert `id`: its own quarter (`id % shards == shard`) and, with replicas, the previous one.
fn held_by(id: usize, shard: usize, shards: usize, replicas: bool) -> bool {
    id % shards == shard || (replicas && (id + 1) % shards == shard)
}
fn main() -> Result<()> {
    let (a, private) = lab_network::arguments(std::env::args().skip(1).collect());
    if a.len() == 2 && a[0] == "--init-identity" {
        init_identity(Path::new(&a[1]))?;
        return Ok(());
    }
    if a.len() != 10 {
        return Err("usage: resident-expert-peer ROOT IDENTITY TRUST SHARD SHARDS CACHE_MIB ADDRESS persistent|quic SESSIONS METRICS_PATH [--private-lab]".into());
    }
    let shard: usize = a[3].parse()?;
    let shards: usize = a[4].parse()?;
    let mib: usize = a[5].parse()?;
    let sessions: usize = a[8].parse()?;
    if !(1..=16).contains(&shards)
        || shard >= shards
        || !(1..=16384).contains(&mib)
        || !(1..=256).contains(&sessions)
        || !matches!(a[7].as_str(), "persistent" | "quic")
    {
        return Err("invalid resident lab limits".into());
    }
    if Path::new(&a[9]).exists() || Path::new(&a[9]).with_extension("next").exists() {
        return Err("metrics output must be new".into());
    }
    // Experts run on at most two threads, bounded by the CPUs this unit may use; the laboratory
    // override only attributes gains.
    report::expert_thread_override()?;
    report::resident_layout_override()?;
    // Laboratory census of the activation of the experts this owner serves (ADR 0077).
    if report::activation_census()? {
        mesh_engine::bf16::census::enable(true);
    }
    // Laboratory approximation of its experts (ADR 0079), to measure end to end what leaving out the small entries costs.
    let (skip_activation, skip_input) = report::approximation()?;
    mesh_engine::bf16::approx::set(skip_activation, skip_input);
    // Laboratory selection of the neurons of its experts (ADR 0081, second part), set before any expert is built, to time and score it end to end.
    let selection = report::neuron_select()?;
    mesh_engine::bf16::select::set(selection);
    mesh_engine::bf16::select::set_profiling(selection.is_some());
    // Laboratory low-bit experts (ADR 0097, second test), set before any expert is built, to score them end to end.
    mesh_engine::bf16::select::set_lowbit_setting(report::lowbit()?);
    // Laboratory: the copy as the only form (ADR 0097, eighth test), set before any expert is built.
    mesh_engine::bf16::select::set_lowbit_only(report::lowbit_only()?);
    if let Some(plan) = report::lowbit_plan()? {
        mesh_engine::bf16::select::set_lowbit_plan(plan);
    }
    let address = lab_network::endpoint(&a[6], private)?;
    // TRUST is one pinned leaf, or several separated by commas (every session peer that may ask this owner, ADR 0073).
    let trusted: Vec<std::path::PathBuf> = a[2].split(',').map(std::path::PathBuf::from).collect();
    let pool = TlsPeerSet::load(
        &Path::new(&a[1]).join("cert.der"),
        &Path::new(&a[1]).join("key.der"),
        &trusted,
    )?;
    let tls = pool.server_transport();
    let start = Instant::now();
    let mut catalog = RealCatalog::open(
        Path::new(&a[0]),
        33 * 1024 * 1024,
        mib.checked_mul(1024 * 1024).ok_or("byte overflow")?,
    )?;
    catalog.set_profiling(true);
    // Experts shipped as low-bit copies (ADR 0097, ninth test): the catalog says what they are and the owner reports them like built copies. Building copies from
    // BF16 weights as well makes no sense, so that switch is refused with such a shard.
    if let Some(setting) = catalog.expert_copy() {
        if mesh_engine::bf16::select::lowbit_setting().is_some() {
            return Err(
                "this shard holds low-bit copies already: MESH_LAB_LOWBIT does not apply".into(),
            );
        }
        mesh_engine::bf16::select::set_lowbit_setting(Some(setting));
    }
    // Every expert is also held by the next owner of the ring when replicas are on: this owner holds the previous quarter too (ADR 0078).
    let replicas = report::replicas()? && shards >= 2;
    let hidden = catalog.shape().input;
    let ids = catalog
        .expert_ids()
        .into_iter()
        .filter(|id| held_by(*id as usize, shard, shards, replicas))
        .collect();
    let mut peer = Peer::with_resident_real_experts(catalog, ids, tls, ExpertPolicy::Auto)?;
    // The expert calls of the connections through one gate that counts them, runs them one at a time or groups the same expert's (laboratory, ADR 0096).
    if let Some(mode) = report::expert_combining()? {
        peer = peer.with_expert_combining(mode)?;
    }
    // The groups of a layer one after the other instead of side by side (laboratory control, ADR 0100).
    let _spin = report::spin_micros()?;
    let groups_one_by_one = report::groups_one_by_one()?;
    if groups_one_by_one {
        peer = peer.with_groups_one_by_one()?;
    }
    // Rows of the vocabulary head, when the shard directory lists them for this owner (ADR 0066).
    if let Some(rows) = head::load(Path::new(&a[0]), shard, hidden)? {
        peer = peer.with_dense_rows(rows)?;
    }
    // Rows of the query, key and value matrices of every layer, when the directory also holds the dense bundles of a session
    // peer (ADR 0075).
    // Only the first `qkv_owners` owners hold those rows, each its range of `2048 / qkv_owners` (the first eight of a ring by default, ADR 0085, ADR 0095).
    let qkv_owners = report::qkv_owners(shards)?;
    if shard < qkv_owners {
        for rows in qkv::load(Path::new(&a[0]), shard, qkv_owners)? {
            peer = peer.with_dense_rows(rows)?;
        }
    }
    // The rows of the attention output projection, on the first `out_owners` owners only and on none by default (ADR 0086).
    let out_owners = report::out_owners(shards)?;
    if shard < out_owners {
        for rows in qkv::load_out(Path::new(&a[0]), shard, out_owners)? {
            peer = peer.with_dense_rows(rows)?;
        }
    }
    // The prompt's rows, when they are split among other owners than the decode steps' (ADR 0090): the first `prompt_owners` owners each hold a share of
    // their own, besides their decode share if they have one.
    let prompt_owners = report::prompt_qkv_owners(shards, qkv_owners)?;
    if prompt_owners != qkv_owners && shard < prompt_owners {
        for rows in qkv::load_prompt(Path::new(&a[0]), shard, prompt_owners)? {
            peer = peer.with_dense_rows(rows)?;
        }
    }
    // The attention by heads, on the first `attention_owners` owners only and on none by default (ADR 0100): the layers of this owner's heads, and a K/V cache of them for each
    // session peer that asks. A directory that holds no dense bundles serves none, which an owner asked for the attention refuses to start with.
    let attention_owners = report::attention_owners(shards)?;
    if shard < attention_owners {
        // The four matrices of the heads as low-bit copies (ADR 0098), when the laboratory asks: the groups of 32 weights are fitted one by one, so a share of the heads is the
        // same numbers as the same rows and columns of the whole matrix's copy.
        report::dense_lowbit()?;
        let layers = heads::load(Path::new(&a[0]), shard, attention_owners)?;
        if layers.is_empty() {
            return Err(
                "this owner is asked for the attention by heads but holds no dense bundles".into(),
            );
        }
        // A session holds at most 512 positions of every layer by default (a prompt of at most 64 tokens, at most 64 generated and the guesses of a pass), 48 MiB for the model's 48
        // layers; `MESH_LAB_ATTENTION_CAPACITY` raises it (up to 4096) for long prompts, and a session's cache then starts at 256 positions and doubles as it needs. A session peer opens
        // one for each user it serves, at most sixty-four at once.
        peer = peer.with_attention_shards(mesh_peer::attention_shards::AttentionShards::new(
            layers,
            report::attention_capacity()?,
            64,
        )?)?;
    }
    let listener = if a[7] == "persistent" {
        Some(TcpListener::bind(address)?)
    } else {
        None
    };
    let quic = if a[7] == "quic" {
        Some(QuicTransport::bind(address, tls)?)
    } else {
        None
    };
    let bound = match &listener {
        Some(l) => l.local_addr()?,
        None => quic.as_ref().ok_or("missing endpoint")?.local_addr()?,
    };
    let before = report::peer(&peer)?;
    let ready = json!({"schema":"mesh-resident-worker-v1","phase":"ready","shard":shard,"shards":shards,"preload_ms":start.elapsed().as_secs_f64()*1000.,"address":bound.to_string(),"state":before});
    println!("{ready}");
    io::stdout().flush()?;
    // An owner that serves session peers for as long as they come ends when its stop file appears; the metrics of the last
    // completed session are already on disk.
    let stop_file = report::owner_stop_file()?;
    if let Some(stop) = stop_file.clone() {
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(500));
                if stop.exists() {
                    std::process::exit(0);
                }
            }
        });
    }
    // Each session is individually bounded; metrics are snapshotted after close.
    // The controller drains the declared session count outside measured work.
    // One session at a time unless the laboratory asks for several connections at once (ADR 0073): the sealed shard
    // answers them concurrently, each bit-identical to the same request served alone.
    let connections = report::owner_connections()?;
    let serve_session = || -> Result<()> {
        if let Some(endpoint) = &quic {
            endpoint.serve(&peer, 1, Duration::from_secs(10))?;
        } else {
            peer.serve_tls_persistent(
                listener.as_ref().ok_or("missing listener")?.try_clone()?,
                1,
                Duration::from_secs(10),
                tls,
            )?;
        }
        Ok(())
    };
    let snapshot = std::sync::Mutex::new(());
    // With several connections at once a session that fails (a peer that resets its connection, say) does not end the
    // owner: it is counted and reported in the metrics, and the job refuses a run that had any.
    let failures = std::sync::Mutex::new(Vec::<String>::new());
    let record = || -> Result<()> {
        let _turn = snapshot.lock().map_err(|_| "metrics lock poisoned")?;
        let errors = failures
            .lock()
            .map_err(|_| "failure list poisoned")?
            .clone();
        let data = serde_json::to_vec(
            &json!({"before":before,"after":report::peer(&peer)?,"session_errors":errors}),
        )?;
        let temporary = Path::new(&a[9]).with_extension("next");
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        f.write_all(&data)?;
        drop(f);
        std::fs::rename(temporary, &a[9])?;
        Ok(())
    };
    if connections == 1 || quic.is_some() {
        for _ in 0..sessions {
            serve_session()?;
            record()?;
        }
    } else {
        // An owner with a stop file serves for as long as session peers come, however many connections that takes (a
        // user opens one every 256 requests); otherwise it serves the declared number of sessions.
        let remaining = std::sync::atomic::AtomicUsize::new(if stop_file.is_some() {
            usize::MAX
        } else {
            sessions
        });
        let outcomes: Vec<Result<()>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..connections)
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        while remaining
                            .fetch_update(
                                std::sync::atomic::Ordering::SeqCst,
                                std::sync::atomic::Ordering::SeqCst,
                                |left| left.checked_sub(1),
                            )
                            .is_ok()
                        {
                            if let Err(error) = serve_session()
                                && let Ok(mut list) = failures.lock()
                            {
                                list.push(error.to_string());
                            }
                            record()?;
                        }
                        Ok(())
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|job| {
                    job.join()
                        .unwrap_or_else(|_| Err("a connection thread panicked".into()))
                })
                .collect()
        });
        for outcome in outcomes {
            outcome?;
        }
    }
    println!(
        "{}",
        json!({"phase":"finished","state":report::peer(&peer)?})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::held_by;
    #[test]
    fn an_owner_holds_its_quarter_and_with_replicas_the_previous_one_so_every_expert_is_held_twice()
    {
        for id in 0..1024 {
            let alone: Vec<usize> = (0..4).filter(|s| held_by(id, *s, 4, false)).collect();
            assert_eq!(alone, [id % 4], "one owner without replicas");
            let twice: Vec<usize> = (0..4).filter(|s| held_by(id, *s, 4, true)).collect();
            assert_eq!(twice, {
                let mut both = vec![id % 4, (id + 1) % 4];
                both.sort_unstable();
                both
            });
        }
        // 512 of the 1,024 experts per owner, as twice 256.
        assert_eq!((0..1024).filter(|id| held_by(*id, 2, 4, true)).count(), 512);
        assert_eq!(
            (0..1024).filter(|id| held_by(*id, 2, 4, false)).count(),
            256
        );
    }
    #[test]
    fn in_a_ring_of_eight_an_owner_holds_a_residue_and_with_replicas_the_previous_one() {
        for id in 0..1024 {
            let alone: Vec<usize> = (0..8).filter(|s| held_by(id, *s, 8, false)).collect();
            assert_eq!(alone, [id % 8]);
            let twice: Vec<usize> = (0..8).filter(|s| held_by(id, *s, 8, true)).collect();
            assert_eq!(twice, {
                let mut both = vec![id % 8, (id + 1) % 8];
                both.sort_unstable();
                both
            });
        }
        // 256 experts per owner with the second copies (the memory of one owner of four with one copy), 128 without.
        assert_eq!((0..1024).filter(|id| held_by(*id, 5, 8, true)).count(), 256);
        assert_eq!(
            (0..1024).filter(|id| held_by(*id, 5, 8, false)).count(),
            128
        );
    }
}
