//! Fixed-trace control-service laboratory, separate from expert RPC protocol v2.
use mesh_model::{Result, SessionId, SessionPool};
use mesh_peer::{
    session_rpc::{self, Backend, Code, Command, Limits, Outcome},
    tls::{TlsPeerSet, TlsTransport},
};
use mesh_protocol::Identity;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Write},
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "../../../crates/mesh-model/examples/stack_support/generation_fixture.rs"]
mod fixture;
#[path = "../../../crates/mesh-model/examples/stack_support/provider.rs"]
mod provider;
use bundles::{MIB, compare, names, open};
use fixture::{Fixture, compare_logits};
use provider::Provider;
#[path = "session_support/remote.rs"]
mod remote;
use remote::Remote;
#[path = "multi_support/config.rs"]
mod configuration;
#[path = "session_support/groups.rs"]
mod groups;
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "session_support/load.rs"]
mod load;
#[path = "multi_support/dispatch.rs"]
mod multi_dispatch;
#[path = "multi_support/remote.rs"]
mod multi_remote;
struct Multi<'a> {
    first: multi_remote::Lane<'a>,
    second: multi_remote::Lane<'a>,
}
impl Multi<'_> {
    fn snapshot(&self) -> (usize, f64) {
        (
            self.first.calls + self.second.calls,
            self.first.invocation_ms + self.second.invocation_ms,
        )
    }
    fn report(&self) -> Result<Value> {
        Ok(
            json!([{"shard":0,"calls":self.first.calls,"invocation_ms":self.first.invocation_ms,"transport_stats":self.first.transport_stats()?},{"shard":2,"calls":self.second.calls,"invocation_ms":self.second.invocation_ms,"transport_stats":self.second.transport_stats()?}]),
        )
    }
    fn disconnect(&self) -> Result<()> {
        let a = self.first.disconnect();
        let b = self.second.disconnect();
        a?;
        b
    }
}
struct ModelService<'a> {
    root: &'a Path,
    model: &'a Fixture,
    pool: SessionPool<'a>,
    provider: Provider<'a>,
    sessions: HashMap<Identity, (SessionId, Vec<u32>)>,
    events: Vec<Value>,
    remote: Option<Remote<'a>>,
    multi: Option<Multi<'a>>,
    failed_steps: usize,
    parallel: bool,
    lifecycle: Vec<Value>,
    started: Instant,
    peak_sessions: usize,
    peak_kv_bytes: usize,
}
impl ModelService<'_> {
    fn observe(&mut self, action: &str, ordinal: u64) {
        self.peak_sessions = self.peak_sessions.max(self.pool.len());
        self.peak_kv_bytes = self.peak_kv_bytes.max(self.pool.cache_payload_bytes());
        self.lifecycle.push(json!({"action":action,"session_ordinal":ordinal,"elapsed_ms":self.started.elapsed().as_secs_f64()*1000.,"contexts":self.pool.len(),"kv_bytes":self.pool.cache_payload_bytes()}));
    }
    fn step(&mut self, owner: Identity, position: u32) -> Result<Outcome> {
        let Some((id, tokens)) = self.sessions.get_mut(&owner) else {
            return Ok(Outcome::new(Code::NotOpen));
        };
        let actual = self.pool.position(*id)?;
        if actual != position as usize || actual >= 2 {
            return Ok(Outcome {
                code: Code::WrongPosition,
                position: u32::try_from(actual)?,
                token: tokens.last().copied(),
            });
        }
        let start = Instant::now();
        let r = &self.model.oracle["steps"][actual];
        let token = *tokens.last().ok_or("missing native token")?;
        if r["input_token"].as_u64() != Some(u64::from(token)) {
            return Err("native feedback divergence".into());
        }
        let d = &r["embedding"];
        if names(d, 1)? != ["model.embed_tokens.weight"] {
            return Err("embedding selection".into());
        }
        let input = open(self.root, d, &format!("input-{token}.safetensors"))?
            .matrices(&names(d, 1)?, MIB)?
            .pop()
            .ok_or("missing embedding")?;
        if input.rows() != 1 || input.cols() != 2048 {
            return Err("input shape".into());
        }
        self.pool.resume(*id)?;
        self.provider.reset_stats();
        let mut next = 0;
        let mut comparison = Value::Null;
        let provider = &mut self.provider;
        let model = self.model;
        let remote = &mut self.remote;
        let multi = &mut self.multi;
        let multi_before = multi.as_ref().map_or((0, 0.), Multi::snapshot);
        let remote_before = remote
            .as_ref()
            .map_or((0, 0.), |r| (r.calls, r.invocation_ms));
        let finish = |x: mesh_engine::Tensor| {
            let hidden = compare(x.data(), &r["layers"][15]["output"])?;
            let logits = model.head.forward(&x, 4 * MIB)?;
            let check = compare_logits(logits.data(), &r["logits"])?;
            next = u32::try_from((1..50304).fold(0, |best, i| {
                if logits.data()[i] > logits.data()[best] {
                    i
                } else {
                    best
                }
            }))?;
            let decoded = model.tokenizer.decode(&[next], false)?;
            if r["next_token_id"].as_u64() != Some(u64::from(next))
                || r["next_token_text"].as_str() != Some(decoded.as_str())
            {
                return Err("native greedy mismatch".into());
            }
            comparison = json!({"hidden":hidden,"logits":check});
            Ok(())
        };
        let mut group_stats = groups::Stats::default();
        let mut multi_stats = multi_dispatch::Stats::default();
        let result = if let Some(multi) = multi.as_mut() {
            self.pool.append_grouped_with(
                *id,
                &input,
                16 * MIB,
                |layer, ids, x| {
                    let before = provider.calls[layer].len();
                    let output = multi_dispatch::execute(
                        ids,
                        x.len(),
                        self.parallel,
                        |i| provider.execute(layer, i, x),
                        |i| multi.first.execute(layer, i, x),
                        |i| multi.second.execute(layer, i, x),
                        &mut multi_stats,
                    )?;
                    provider.calls[layer].truncate(before);
                    provider.calls[layer].extend(ids.iter().map(|i| *i as u64));
                    Ok(output)
                },
                finish,
            )
        } else if self.parallel {
            let remote = remote
                .as_mut()
                .ok_or("parallel groups require remote worker")?;
            self.pool.append_grouped_with(
                *id,
                &input,
                16 * MIB,
                |l, ids, x| groups::execute(provider, remote, l, ids, x, &mut group_stats),
                finish,
            )
        } else {
            self.pool.append_with(
                *id,
                &input,
                16 * MIB,
                |l, i, x| {
                    provider.execute_with(l, i, x, &mut |l, i, x| match remote {
                        Some(r) => r.execute(l, i, x),
                        None => Ok(None),
                    })
                },
                finish,
            )
        };
        self.pool.pause(*id)?;
        result?;
        let expected = r["layers"]
            .as_array()
            .ok_or("missing reference layers")?
            .iter()
            .map(|l| {
                let mut ids = l["routes"]
                    .as_array()
                    .ok_or("missing routes")?
                    .iter()
                    .map(|r| r["expert"].as_u64().ok_or("invalid expert"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                ids.sort_unstable();
                Ok(ids)
            })
            .collect::<Result<Vec<_>>>()?;
        self.provider.verify(&expected)?;
        if self
            .pool
            .layer_positions(*id)?
            .iter()
            .any(|p| *p != actual + 1)
        {
            return Err("K/V position mismatch".into());
        }
        tokens.push(next);
        self.events.push(json!({"session_ordinal":id.get(),"position":position,"next_token_id":next,"wall_ms":start.elapsed().as_secs_f64()*1000.,
            "group_dispatch":if self.multi.is_some() {multi_stats.report()} else {group_stats.report()},"remote_calls":self.multi.as_ref().map_or(0,|m|m.snapshot().0-multi_before.0)+self.remote.as_ref().map_or(0, |r| r.calls - remote_before.0),"remote_invocation_ms":self.multi.as_ref().map_or(0.,|m|m.snapshot().1-multi_before.1)+self.remote.as_ref().map_or(0., |r| r.invocation_ms - remote_before.1),"cache_hits":self.provider.cache.metrics().hits,"cache_misses":self.provider.cache.metrics().misses,"cache_evictions":self.provider.cache.metrics().evictions,"provider_prepare_ms":self.provider.prepare_ms,"expert_execution_ms":self.provider.compute_ms,"comparison":comparison}));
        Ok(Outcome {
            code: Code::Token,
            position: position + 1,
            token: Some(next),
        })
    }
}
impl Backend for ModelService<'_> {
    fn handle(&mut self, owner: Identity, command: Command) -> Outcome {
        match command {
            Command::Open => {
                if self.sessions.contains_key(&owner) {
                    return Outcome::new(Code::Busy);
                }
                let tokens = match self.model.tokenizer.encode("The", false) {
                    Ok(t) if t == [510] => t,
                    _ => return Outcome::new(Code::Fault),
                };
                match self.pool.admit_paused(2) {
                    Ok(id) => {
                        self.sessions.insert(owner, (id, tokens));
                        self.observe("admitted", id.get());
                        Outcome::new(Code::Opened)
                    }
                    Err(_) => Outcome::new(Code::Denied),
                }
            }
            Command::Next(p) => match self.step(owner, p) {
                Ok(outcome) => outcome,
                Err(error) => {
                    eprintln!("model step failed: {error}");
                    self.failed_steps += 1;
                    Outcome::new(Code::Fault)
                }
            },
            Command::Cancel => {
                if self.sessions.contains_key(&owner) {
                    self.cancel(owner);
                    Outcome::new(Code::Cancelled)
                } else {
                    Outcome::new(Code::NotOpen)
                }
            }
            Command::Status => match self.sessions.get(&owner) {
                Some((id, tokens)) => match self.pool.position(*id) {
                    Ok(p) => Outcome {
                        code: Code::State,
                        position: p as u32,
                        token: tokens.last().copied(),
                    },
                    Err(_) => Outcome::new(Code::Fault),
                },
                None => Outcome::new(Code::NotOpen),
            },
        }
    }
    fn cancel(&mut self, owner: Identity) {
        if let Some((id, _)) = self.sessions.remove(&owner) {
            let _ = self.pool.remove(id);
            self.observe("removed", id.get());
        }
    }
}
fn main() -> Result<()> {
    let (mut a, private_lab) = lab_network::arguments(std::env::args().skip(1).collect());
    // Separate opt-in tail preserves every existing single-worker invocation.
    let multi_args = if a.len() == 13 && a[8] == "--multi" {
        if !matches!(a[0].as_str(), "serve" | "serve-load")
            || !matches!(a[12].as_str(), "serial" | "parallel")
        {
            return Err("invalid multi-provider service mode".into());
        }
        Some(a.split_off(8))
    } else {
        None
    };
    if a.first().map(String::as_str) == Some("load") {
        return load::run(&a);
    }
    if matches!(a.first().map(String::as_str), Some("serve" | "serve-load"))
        && matches!(a.len(), 8 | 13 | 14)
    {
        let repeated = a[0] == "serve-load";
        let parallel = if let Some(args) = &multi_args {
            args[4] == "parallel"
        } else if a.len() == 14 {
            if a[13] != "parallel" {
                return Err("optional group mode must be parallel".into());
            }
            true
        } else {
            false
        };
        let root = Path::new(&a[1]);
        let identity = Path::new(&a[2]);
        let stop_file = std::path::PathBuf::from(&a[7]);
        if stop_file.exists() {
            return Err("stop marker already exists".into());
        }
        let trusted = TlsPeerSet::load(
            &identity.join("cert.der"),
            &identity.join("key.der"),
            &a[3..6]
                .iter()
                .map(std::path::PathBuf::from)
                .collect::<Vec<_>>(),
        )?;
        let remote_tls = if a.len() >= 13 {
            Some(TlsTransport::load(
                &Path::new(&a[9]).join("cert.der"),
                &Path::new(&a[9]).join("key.der"),
                Path::new(&a[10]),
            )?)
        } else {
            None
        };
        let remote = if let Some(tls) = &remote_tls {
            Some(Remote::open(
                Path::new(&a[8]),
                tls,
                &a[11],
                &a[12],
                private_lab,
            )?)
        } else {
            None
        };
        let cache_mib = multi_args
            .as_ref()
            .map(|args| args[3].parse::<usize>())
            .transpose()?
            .unwrap_or(840);
        if !(24..=2016).contains(&cache_mib) {
            return Err("local cache must be 24..2016 MiB".into());
        }
        let multi_config = multi_args
            .as_ref()
            .map(|args| configuration::config(Path::new(&args[2]), private_lab))
            .transpose()?;
        let multi_tls = multi_config
            .as_ref()
            .map(|(_, workers)| {
                workers
                    .iter()
                    .map(|w| {
                        TlsTransport::load(
                            &identity.join("cert.der"),
                            &identity.join("key.der"),
                            &w.trust,
                        )
                    })
                    .collect::<std::io::Result<Vec<_>>>()
            })
            .transpose()?;
        let multi = if let (Some((mode, workers)), Some(tls)) = (&multi_config, &multi_tls) {
            if tls[0].trusted_id() == tls[1].trusted_id() {
                return Err("remote shards require distinct pinned identities".into());
            }
            let first = multi_remote::Lane::open(
                Path::new(&multi_args.as_ref().ok_or("missing multi arguments")?[1]),
                &tls[0],
                workers[0].address,
                mode,
                workers[0].shard,
            )?;
            let second = match multi_remote::Lane::open(
                Path::new(&multi_args.as_ref().ok_or("missing multi arguments")?[1]),
                &tls[1],
                workers[1].address,
                mode,
                workers[1].shard,
            ) {
                Ok(l) => l,
                Err(e) => {
                    let _ = first.disconnect();
                    return Err(e);
                }
            };
            Some(Multi { first, second })
        } else {
            None
        };
        let model = Fixture::open(root)?;
        let mut backend = ModelService {
            root,
            model: &model,
            pool: SessionPool::new(
                &model.stack,
                if repeated { 3 } else { 2 },
                if repeated { 2 * MIB } else { MIB },
            )?,
            provider: if cache_mib == 840 {
                Provider::new(
                    root,
                    model.oracle["layers"].as_array().ok_or("missing layers")?,
                )?
            } else {
                Provider::with_cache(
                    root,
                    model.oracle["layers"].as_array().ok_or("missing layers")?,
                    cache_mib,
                )?
            },
            sessions: HashMap::new(),
            events: Vec::new(),
            remote,
            multi,
            failed_steps: 0,
            parallel,
            lifecycle: Vec::new(),
            started: Instant::now(),
            peak_sessions: 0,
            peak_kv_bytes: 0,
        };
        let address: std::net::SocketAddr = a[6].parse()?;
        if !address.ip().is_loopback() {
            return Err("session service laboratory is loopback-only".into());
        }
        let listener = TcpListener::bind(address)?;
        println!(
            "{}",
            json!({"ready":true,"address":listener.local_addr()?.to_string()})
        );
        io::stdout().flush()?;
        let stop = Arc::new(AtomicBool::new(false));
        let monitor = stop.clone();
        let watcher = thread::spawn(move || {
            while !monitor.load(Ordering::Acquire) {
                if stop_file.exists() {
                    monitor.store(true, Ordering::Release);
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        let result = session_rpc::serve(
            listener,
            trusted.server_transport().clone(),
            Limits {
                connections: 4,
                queue: if repeated { 3 } else { 2 },
                accepted: if repeated { 256 } else { 64 },
                io_timeout: Duration::from_secs(2),
                reply_timeout: Duration::from_secs(45),
                idle_lease: Duration::from_secs(5),
                lifetime: Duration::from_secs(if repeated { 600 } else { 180 }),
            },
            &mut backend,
            stop.clone(),
        );
        stop.store(true, Ordering::Release);
        watcher.join().map_err(|_| "stop monitor panicked")?;
        let cleanup_multi = backend.multi.as_ref().map(Multi::disconnect).transpose();
        let cleanup_remote = backend.remote.as_ref().map(Remote::disconnect).transpose();
        let stats = result?;
        cleanup_multi?;
        cleanup_remote?;
        if !backend.pool.is_empty()
            || backend.pool.cache_payload_bytes() != 0
            || !backend.sessions.is_empty()
        {
            return Err("session leak after shutdown".into());
        }
        let dispatch: Vec<_> = stats.dispatch.iter().map(|s| json!({"owner_ordinal":s.owner_ordinal,"sequence":s.sequence,"command":format!("{:?}",s.command),"code":format!("{:?}",s.code),"position":s.position,"queue_ms":s.queue_ms,"backend_ms":s.backend_ms})).collect();
        let transport_stats = backend
            .remote
            .as_ref()
            .map(Remote::transport_stats)
            .transpose()?;
        let multi_workers = backend.multi.as_ref().map(Multi::report).transpose()?;
        let m = backend.provider.cache.metrics();
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"schema":"session-service-check-v1","scope":"fixed two-step CPU model, loopback authenticated control; optional separate authenticated expert worker", "private_lab":private_lab,
            "load_profile":repeated,"lifecycle":backend.lifecycle,"peak_contexts":backend.peak_sessions,"peak_kv_bytes":backend.peak_kv_bytes,"dispatch":dispatch,"transport_stats":transport_stats,"parallel_groups":backend.parallel,"failed_steps":backend.failed_steps,"expert_transport":multi_config.as_ref().map(|(mode,_)|mode.as_str()).unwrap_or_else(||a.get(12).map(String::as_str).unwrap_or("local")),"multi_workers":multi_workers,"remote_calls":backend.multi.as_ref().map_or(0,|m|m.snapshot().0)+backend.remote.as_ref().map_or(0, |r| r.calls),
            "events":backend.events,"final_sessions":backend.pool.len(),"final_kv_bytes":backend.pool.cache_payload_bytes(),"dense_admission_bytes":model.dense_bytes,"model_initialization_ms":model.initialization_ms,
            "cache":{"hits":m.hits,"misses":m.misses,"resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes,"evictions":m.evictions,"budget_bytes":cache_mib*MIB},
            "stats":{"accepted":stats.accepted,"rejected":stats.rejected,"tls_failures":stats.tls_failures,"busy":stats.busy,"processed":stats.processed,"replayed":stats.replayed,"expired":stats.expired,"abandoned":stats.abandoned,"max_queue_wait_ms":stats.max_queue_wait_ms}})
            )?
        );
        return Ok(());
    }
    if a.len() < 4
        || !matches!(
            a[0].as_str(),
            "check"
                | "capacity"
                | "abandon"
                | "probe"
                | "untrusted"
                | "fault"
                | "abandon-load"
                | "probe-load"
        )
        || (a[0] == "check" && a.len() != 5)
        || (a[0] != "check" && a.len() != 4)
    {
        return Err("usage: session-service serve|serve-load ROOT IDENTITY TRUST_A TRUST_B TRUST_C ADDRESS STOP_FILE [CATALOG EXPERT_IDENTITY EXPERT_TRUST EXPERT_ADDRESS tls|persistent|quic [parallel] | --multi CATALOG CONFIG_JSON CACHE_MIB serial|parallel] [--private-lab] | check IDENTITY TRUST_SERVER ADDRESS START_MARKER | capacity|abandon|probe|untrusted|fault|abandon-load|probe-load IDENTITY TRUST_SERVER ADDRESS; load IDENTITY TRUST_SERVER ADDRESS START_MARKER ROUNDS DELAY_MS SEQUENCE_BASE".into());
    }
    let identity = Path::new(&a[1]);
    let tls = TlsTransport::load(
        &identity.join("cert.der"),
        &identity.join("key.der"),
        Path::new(&a[2]),
    )?;
    let address = a[3].parse()?;
    let invoke = |sequence, command| {
        session_rpc::invoke(&tls, address, sequence, command, Duration::from_secs(50))
    };
    if a[0] == "untrusted" {
        if invoke(1, Command::Open).is_ok() {
            return Err("untrusted connection accepted".into());
        }
        println!(
            "{}",
            json!({"status":"passed","scope":"untrusted TLS rejected"})
        );
        return Ok(());
    }
    if a[0] == "fault" {
        if invoke(200, Command::Open)?.code != Code::Opened {
            return Err("fault session not admitted".into());
        }
        let start = Instant::now();
        if invoke(201, Command::Next(0))?.code != Code::Fault
            || invoke(202, Command::Status)?.code != Code::NotOpen
        {
            return Err("remote failure did not release context".into());
        }
        println!(
            "{}",
            json!({"status":"passed","scope":"worker disconnected, no local fallback, failed context released","wall_ms":start.elapsed().as_secs_f64()*1000.})
        );
        return Ok(());
    }
    if a[0] == "capacity" {
        if invoke(1, Command::Open)?.code != Code::Denied {
            return Err("excess session accepted".into());
        }
    } else if matches!(a[0].as_str(), "abandon" | "abandon-load") {
        if invoke(
            if a[0] == "abandon-load" { 9001 } else { 100 },
            Command::Open,
        )?
        .code
            != Code::Opened
        {
            return Err("abandoned session not admitted".into());
        }
    } else if matches!(a[0].as_str(), "probe" | "probe-load") {
        if invoke(
            if a[0] == "probe-load" { 9002 } else { 101 },
            Command::Status,
        )?
        .code
            != Code::NotOpen
        {
            return Err("idle session did not expire".into());
        }
    } else {
        if invoke(1, Command::Open)?.code != Code::Opened {
            return Err("session not admitted".into());
        }
        println!("{}", json!({"ready":true}));
        io::stdout().flush()?;
        let wait = Instant::now();
        while !Path::new(&a[4]).exists() {
            if wait.elapsed() > Duration::from_secs(10) {
                return Err("start marker timeout".into());
            }
            thread::sleep(Duration::from_millis(10));
        }
        let start = Instant::now();
        let first = invoke(2, Command::Next(0))?;
        if first
            != (Outcome {
                code: Code::Token,
                position: 1,
                token: Some(806),
            })
        {
            return Err(format!("first response mismatch: {first:?}").into());
        }
        if invoke(2, Command::Next(1))?.code != Code::Replay {
            return Err("replay accepted".into());
        }
        if invoke(3, Command::Next(0))?.code != Code::WrongPosition {
            return Err("stale position accepted".into());
        }
        let second = invoke(4, Command::Next(1))?;
        if second
            != (Outcome {
                code: Code::Token,
                position: 2,
                token: Some(2181),
            })
        {
            return Err(format!("second response mismatch: {second:?}").into());
        }
        if invoke(5, Command::Status)?.position != 2 {
            return Err("status position mismatch".into());
        }
        if invoke(6, Command::Cancel)?.code != Code::Cancelled
            || invoke(7, Command::Next(2))?.code != Code::NotOpen
        {
            return Err("cancellation failed".into());
        }
        println!(
            "{}",
            json!({"status":"passed","wall_ms":start.elapsed().as_secs_f64()*1000.,"predictions":2,"replay_rejected":true,"wrong_position_rejected":true,"cancelled":true})
        );
        return Ok(());
    }
    println!("{}", json!({"status":"passed","scope":a[0]}));
    Ok(())
}
