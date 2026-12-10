use crate::{cache_json, hex};
use mesh_discovery::{
    ExpertKey,
    identity::Binding,
    node::{DiscoveryNode, ProviderLookupStats, Stats},
    unix_now,
};
use mesh_peer::{
    Peer, node_identity,
    tls::{TlsPeerSet, TlsTransport},
};
use mesh_storage::{CachedModel, DiskStore};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
mod early;

struct BindingTiming {
    elapsed_us: f64,
    success: bool,
}
#[derive(Default)]
struct LookupPhases {
    setup_us: f64,
    providers_us: f64,
    bindings_us: f64,
    shutdown_us: f64,
    provider: ProviderLookupStats,
    bindings: Vec<BindingTiming>,
    overlapped: bool,
    metadata_us: f64,
    metadata_rounds: u64,
    providers_during_metadata: u32,
}
impl LookupPhases {
    fn json(&self) -> String {
        let first = self.provider.first_provider.map(|t| t.as_secs_f64() * 1e6);
        let optional = |n: Option<f64>| n.map_or_else(|| "null".into(), |n| n.to_string());
        let tail = first.map(|first| (self.provider.elapsed.as_secs_f64() * 1e6 - first).max(0.0));
        let bindings = self
            .bindings
            .iter()
            .map(|b| {
                format!(
                    "{{\"elapsed_us\":{},\"success\":{}}}",
                    b.elapsed_us, b.success
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"setup_us\":{},\"providers_us\":{},\"bindings_us\":{},\"shutdown_us\":{},\"first_provider_us\":{},\"provider_tail_us\":{},\"provider_requests\":{},\"provider_successes\":{},\"provider_failures\":{},\"provider_pending\":{},\"provider_terminal_event\":{},\"provider_cap\":{},\"binding_attempts\":[{}],\"overlapped\":{},\"metadata_us\":{},\"metadata_rounds\":{},\"provider_cancelled\":{},\"providers_seen\":{},\"provider_failed\":{},\"providers_during_metadata\":{}}}",
            self.setup_us,
            self.providers_us,
            self.bindings_us,
            self.shutdown_us,
            optional(first),
            optional(tail),
            self.provider.requests,
            self.provider.successes,
            self.provider.failures,
            self.provider.pending,
            self.provider.terminal_event,
            self.provider.provider_cap,
            bindings,
            self.overlapped,
            self.metadata_us,
            self.metadata_rounds,
            self.provider.cancelled,
            self.provider.providers_seen,
            self.provider.failed,
            self.providers_during_metadata
        )
    }
}
fn number(
    options: &HashMap<String, String>,
    key: &str,
    default: usize,
    max: usize,
) -> Result<usize> {
    let n = options
        .get(key)
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(default);
    if n > max {
        return Err(format!("{key} exceeds {max}").into());
    }
    Ok(n)
}
pub fn run(raw: Vec<String>) -> Result<()> {
    if raw[0] == "init-node" {
        if raw.len() != 2 {
            return Err("mesh-peer init-node NEW-DIRECTORY".into());
        }
        let path = Path::new(&raw[1]);
        let (identity, tls_id) = node_identity::create(path)?;
        println!(
            "{{\"node_id\":\"{}\",\"tls_id\":\"{}\"}}",
            identity.peer_id(),
            hex(&tls_id)
        );
        return Ok(());
    }
    if raw.iter().any(|a| a == "--help") {
        println!(
            "mesh-peer dht-node --node-dir DIR --catalog STORE [--bootstrap /ip4/127.0.0.1/tcp/PORT/p2p/ID] [--provide none|all|even|odd] [--inference-address 127.0.0.1:PORT] [--seconds 30] [--ttl-secs 10]\nmesh-peer dht-lookup --node-dir DIR --catalog STORE --bootstrap ADDRESS [--expert 0] [--timeout-secs 8]\nmesh-peer dht-infer --node-dir DIR --catalog STORE --bootstrap ADDRESS --trusted-cert CERT [--trusted-cert CERT ...] [--timeout-secs 8] [--cache-budget-mib 16] [--iterations 1..32] [--health-cache on|off] [--discovery-mode full|early]\nLaboratory: loopback only, at most64 catalog experts,32 published experts, explicit TLS trust (max 8 distinct certificates; full prefers certificate order; early considers only candidates already arrived). init-node creates owner-protected stable node and TLS keys."
        );
        return Ok(());
    }
    let command = &raw[0];
    let mut options = HashMap::new();
    let mut trusted_paths = Vec::new();
    let mut args = raw.iter().skip(1);
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--node-dir"
                | "--catalog"
                | "--bootstrap"
                | "--provide"
                | "--inference-address"
                | "--seconds"
                | "--ttl-secs"
                | "--expert"
                | "--timeout-secs"
                | "--trusted-cert"
                | "--cache-budget-mib"
                | "--iterations"
                | "--health-cache"
                | "--discovery-mode"
        ) {
            return Err(format!("unknown discovery option: {flag}").into());
        }
        let value = args.next().ok_or("missing discovery option value")?;
        if value.starts_with("--") {
            return Err(format!("missing/duplicate option: {flag}").into());
        }
        if flag == "--trusted-cert" {
            if trusted_paths.len() >= 8 {
                return Err("at most 8 trusted certificates".into());
            }
            trusted_paths.push(PathBuf::from(value));
        } else if options.insert(flag.clone(), value.clone()).is_some() {
            return Err(format!("missing/duplicate option: {flag}").into());
        }
    }
    // Reject batch configuration before identity loading or any network activity.
    let discovery_mode = match options.get("--discovery-mode").map(String::as_str) {
        None | Some("full") => "full",
        Some("early") => "early",
        _ => return Err("discovery-mode must be full or early".into()),
    };
    if command != "dht-infer" && options.contains_key("--discovery-mode") {
        return Err("--discovery-mode requires dht-infer".into());
    }
    let iterations = number(&options, "--iterations", 1, 32)?;
    if iterations == 0 {
        return Err("iterations must be 1..32".into());
    }
    let health_enabled = match options.get("--health-cache").map(String::as_str) {
        None | Some("on") => true,
        Some("off") => false,
        _ => return Err("health-cache must be on or off".into()),
    };
    if command != "dht-infer"
        && ["--iterations", "--health-cache"]
            .iter()
            .any(|flag| options.contains_key(*flag))
    {
        return Err("batch options require dht-infer".into());
    }
    let path = PathBuf::from(options.get("--node-dir").ok_or("--node-dir required")?);
    let identity = node_identity::load(&path)?;
    if command == "dht-infer" && trusted_paths.is_empty() {
        return Err("dht-infer requires explicit --trusted-cert".into());
    }
    if command != "dht-infer" && !trusted_paths.is_empty() {
        return Err("--trusted-cert requires dht-infer".into());
    }
    // Validate the entire explicit trust set before any discovery networking.
    let trust = if command == "dht-infer" {
        Some(Arc::new(TlsPeerSet::load(
            &path.join("cert.der"),
            &path.join("key.der"),
            &trusted_paths,
        )?))
    } else {
        None
    };
    let catalog = PathBuf::from(options.get("--catalog").ok_or("--catalog required")?);
    let store = DiskStore::open(&catalog, 16 * 1024 * 1024)?;
    if store.config().experts > mesh_discovery::MAX_CATALOG {
        return Err("discovery catalog exceeds64 experts".into());
    }
    let keys: Vec<_> = (0..store.config().experts)
        .map(|id| {
            store
                .expert_artifact_id(id)
                .map(|artifact| ExpertKey::new(store.model_id(), 0, id as u32, artifact, 1))
        })
        .collect::<io::Result<_>>()?;
    let ttl = number(&options, "--ttl-secs", 10, 300)?;
    if ttl < 2 {
        return Err("TTL must be2..300 seconds".into());
    }
    let seconds = number(&options, "--seconds", 30, 3600)?;
    let timeout = number(&options, "--timeout-secs", 8, 30)?;
    if seconds == 0 || timeout == 0 {
        return Err("positive duration required".into());
    }
    let cached = if command == "dht-infer" {
        if options.contains_key("--expert") {
            return Err("dht-infer routes its own first expert; omit --expert".into());
        }
        let budget = number(&options, "--cache-budget-mib", 16, 4096)?
            .checked_mul(1024 * 1024)
            .ok_or("cache budget overflow")?;
        Some(CachedModel::open(&catalog, budget, 16 * 1024 * 1024)?)
    } else {
        None
    };
    let expert = if let Some(model) = &cached {
        model.routes(&model.input())?[0].expert
    } else {
        number(&options, "--expert", 0, store.config().experts - 1)?
    };
    // Common boundary for both discovery modes: inference state is constructed
    // before the timed discovery/execution request and shared with one worker.
    let peer = cached
        .map(|model| {
            Peer::with_cached_experts(model, vec![]).map(|peer| {
                Arc::new(peer.authenticated(trust.as_ref().unwrap().server_transport()))
            })
        })
        .transpose()?;
    let mut health = mesh_peer::replica::ReplicaHealth::default();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let started = Instant::now();
    let claims = runtime.block_on(async {
        let mut node =
            DiscoveryNode::new(&identity, keys.clone(), Duration::from_secs(ttl as u64))?;
        let address = node.ready().await?;
        if let Some(bootstrap) = options.get("--bootstrap") {
            if bootstrap.len() > 512 {
                return Err::<_, Box<dyn std::error::Error>>("bootstrap too long".into());
            }
            node.add_bootstrap(bootstrap.parse()?)?;
        }
        if command == "dht-node" {
            for flag in ["--expert", "--cache-budget-mib"] {
                if options.contains_key(flag) {
                    return Err(format!("{flag} is not a dht-node option").into());
                }
            }
            let provide = options
                .get("--provide")
                .map(String::as_str)
                .unwrap_or("none");
            let selected: Vec<usize> = match provide {
                "none" => vec![],
                "all" => (0..keys.len()).collect(),
                "even" => (0..keys.len()).step_by(2).collect(),
                "odd" => (1..keys.len()).step_by(2).collect(),
                _ => return Err("invalid provide subset".into()),
            };
            if selected.len() > 32 {
                return Err("at most32 local provider announcements".into());
            }
            let endpoint = if selected.is_empty() {
                None
            } else {
                let addr: SocketAddr = options
                    .get("--inference-address")
                    .ok_or("providers require --inference-address")?
                    .parse()?;
                if !addr.ip().is_loopback() || addr.port() == 0 {
                    return Err("only loopback inference endpoint allowed".into());
                }
                for &id in &selected {
                    File::open(store.expert_path(id)?)?;
                }
                Some(addr)
            };
            let cert_id = if endpoint.is_some() {
                let transport = TlsTransport::load(
                    &path.join("cert.der"),
                    &path.join("key.der"),
                    &path.join("cert.der"),
                )?;
                Some(transport.local_id())
            } else {
                None
            };
            println!("DHT_READY {address}");
            io::stdout().flush()?;
            let stop = Instant::now() + Duration::from_secs(seconds as u64);
            let mut refresh = Instant::now();
            let mut reported = false;
            loop {
                if Instant::now() >= stop {
                    break;
                }
                if let Some(endpoint) = endpoint
                    && Instant::now() >= refresh
                {
                    let binding = Binding::sign(
                        &identity,
                        cert_id.unwrap(),
                        endpoint,
                        unix_now()?,
                        ttl as u64,
                    )?;
                    match node.publish(
                        binding,
                        &selected.iter().map(|&i| keys[i]).collect::<Vec<_>>(),
                    ) {
                        Ok(()) => {}
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                        Err(e) => return Err(e.into()),
                    }
                    // Retry initial advertisements promptly while bootstrap is connecting.
                    // A long provider TTL must not imply a long initial recovery delay.
                    let refresh_seconds = if reported { ttl / 2 } else { 1 };
                    refresh = Instant::now() + Duration::from_secs(refresh_seconds as u64);
                }
                node.drive_for(
                    Duration::from_millis(100).min(stop.saturating_duration_since(Instant::now())),
                )
                .await?;
                if !reported
                    && !selected.is_empty()
                    && node.stats().publications > selected.len() as u64
                {
                    println!("DHT_PUBLISHED {}", identity.peer_id());
                    io::stdout().flush()?;
                    reported = true;
                }
            }
            println!(
                "{{\"command\":\"dht-node\",\"node_id\":\"{}\",\"stats\":{}}}",
                identity.peer_id(),
                stats_json(node.stats())
            );
            return Ok(None);
        }
        for flag in ["--provide", "--inference-address", "--seconds"] {
            if options.contains_key(flag) {
                return Err(format!("{flag} is a dht-node option").into());
            }
        }
        if !options.contains_key("--bootstrap") {
            return Err("lookup requires explicit --bootstrap".into());
        }
        let setup_us = started.elapsed().as_secs_f64() * 1e6;
        let deadline = Instant::now() + Duration::from_secs(timeout as u64);
        if discovery_mode == "early" {
            let selected = early::select(&mut node, keys[expert], peer.as_ref().unwrap().clone(),
                trust.as_ref().unwrap().clone(), deadline, &mut health, setup_us).await?;
            return Ok(Some((selected.phases.provider.providers_seen as usize, selected.claims,
                node.stats(), selected.binding_failures, selected.truncated,
                selected.phases, Some((selected.prepared, selected.selection)))));
        }
        let provider_started = Instant::now();
        let candidates = match node.find_providers(keys[expert], deadline).await {
            Ok(candidates) => candidates,
            Err(error) => {
                tracing::warn!(%error, lookup_us = started.elapsed().as_secs_f64() * 1e6,
                    provider = ?node.last_provider_lookup(), "DHT provider lookup failed");
                return Err(error.into());
            }
        };
        let providers_us = provider_started.elapsed().as_secs_f64() * 1e6;
        let provider = node.last_provider_lookup();
        let bindings_started = Instant::now();
        let mut claims = Vec::new();
        let mut bindings = Vec::new();
        let mut binding_failures = 0_u64;
        let mut attempted = 0;
        for candidate in &candidates {
            if Instant::now() >= deadline {
                break;
            }
            attempted += 1;
            // One stale/unavailable descriptor must not consume every candidate's
            // budget. Signed records remain hints; metadata failures send no input.
            let candidate_deadline = deadline.min(Instant::now() + Duration::from_secs(2));
            let binding_started = Instant::now();
            let binding = node.binding(*candidate, candidate_deadline).await;
            let elapsed_us = binding_started.elapsed().as_secs_f64() * 1e6;
            bindings.push(BindingTiming { elapsed_us, success: binding.is_ok() });
            match binding {
                Ok(binding) => claims.push(binding),
                Err(error) => {
                    binding_failures += 1;
                    tracing::warn!(%candidate, %error, elapsed_us, "provider descriptor unavailable");
                }
            }
        }
        Ok(Some((
            candidates.len(),
            claims,
            node.stats(),
            binding_failures,
            attempted < candidates.len(),
            LookupPhases { setup_us, providers_us, bindings_us: bindings_started.elapsed().as_secs_f64() * 1e6,
                shutdown_us: 0.0, provider, bindings, ..LookupPhases::default() },
            None,
        )))
    })?;
    let shutdown_started = Instant::now();
    drop(runtime);
    let shutdown_us = shutdown_started.elapsed().as_secs_f64() * 1e6;
    let Some((
        count,
        claims,
        stats,
        binding_failures,
        binding_lookup_truncated,
        mut phases,
        mut prepared,
    )) = claims
    else {
        return Ok(());
    };
    phases.shutdown_us = shutdown_us;
    let lookup_phases = phases.json();
    let lookup_us = started.elapsed().as_secs_f64() * 1e6;
    tracing::info!(lookup_us, lookup_phases = %lookup_phases, "DHT lookup completed");
    if command == "dht-lookup" {
        if options.contains_key("--cache-budget-mib") {
            return Err("inference options require dht-infer".into());
        }
        let encoded=claims.iter().map(|b|format!("{{\"node_id\":\"{}\",\"tls_id\":\"{}\",\"inference_address\":\"{}\",\"expires_at\":{}}}",b.node_id,hex(&b.tls_id),b.address,b.expires_at)).collect::<Vec<_>>().join(",");
        println!(
            "{{\"command\":\"dht-lookup\",\"expert\":{expert},\"provider_count\":{count},\"claims\":[{encoded}],\"lookup_us\":{lookup_us},\"lookup_phases\":{lookup_phases},\"binding_failures\":{binding_failures},\"binding_lookup_truncated\":{binding_lookup_truncated},\"stats\":{}}}",
            stats_json(stats)
        );
        return Ok(());
    }
    let trust = trust.unwrap();
    let peer = peer.unwrap();
    let input = peer.model().input();
    for iteration in 0..iterations {
        let start = Instant::now();
        // Both comparison modes reuse exactly the same discovered descriptors.
        // Their leases, trust and metadata are revalidated on every inference.
        if !health_enabled {
            health = mesh_peer::replica::ReplicaHealth::default();
        }
        let inference = if let Some((prepared, selection)) = prepared.take() {
            let provider = prepared.provider().clone();
            let result = prepared.execute(&peer, &trust, &input, Duration::from_secs(2))?;
            mesh_peer::replica::ReplicaInference {
                provider,
                result,
                selection,
            }
        } else {
            mesh_peer::replica::infer_replicated_with_health(
                &peer,
                &trust,
                &claims,
                &input,
                Duration::from_secs(2),
                Duration::from_secs(2),
                Instant::now() + Duration::from_secs(timeout as u64),
                &mut health,
            )?
        };
        let result = inference.result;
        let provider = inference.provider;
        let selection = inference.selection;
        let inference_us = start.elapsed().as_secs_f64() * 1e6;
        let request_us = if iteration == 0 {
            started.elapsed().as_secs_f64() * 1e6
        } else {
            inference_us
        };
        let output = result
            .output
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let lookup_reused = iteration > 0;
        let lookup_us = if lookup_reused { 0.0 } else { lookup_us };
        let lookup_phases = if lookup_reused {
            "null"
        } else {
            &lookup_phases
        };
        println!(
            "{{\"command\":\"dht-infer\",\"discovery_mode\":\"{discovery_mode}\",\"request_us\":{request_us},\"iteration\":{},\"health_cache\":{health_enabled},\"lookup_reused\":{lookup_reused},\"provider\":\"{}\",\"lookup_us\":{lookup_us},\"lookup_phases\":{lookup_phases},\"inference_us\":{inference_us},\"binding_failures\":{binding_failures},\"binding_lookup_truncated\":{binding_lookup_truncated},\"selection\":{},\"remote_experts\":{},\"cache\":{},\"output\":[{output}]}}",
            iteration + 1,
            provider.node_id,
            selection_json(selection),
            result.remote_experts,
            cache_json(peer.model().cache_stats()?)
        );
        io::stdout().flush()?;
    }
    Ok(())
}
fn selection_json(s: mesh_peer::replica::SelectionStats) -> String {
    format!(
        "{{\"candidates\":{},\"untrusted\":{},\"expired\":{},\"duplicate_endpoints\":{},\"invalid_endpoints\":{},\"probe_attempts\":{},\"probe_failures\":{},\"incompatible\":{},\"cooldown_skips\":{},\"probe_us\":{},\"selection_us\":{}}}",
        s.candidates,
        s.untrusted,
        s.expired,
        s.duplicate_endpoints,
        s.invalid_endpoints,
        s.probe_attempts,
        s.probe_failures,
        s.incompatible,
        s.cooldown_skips,
        s.probe_us,
        s.selection_us
    )
}
fn stats_json(s: Stats) -> String {
    format!(
        "{{\"queries\":{},\"query_errors\":{},\"publications\":{},\"rejected_records\":{},\"connections\":{}}}",
        s.queries, s.query_errors, s.publications, s.rejected_records, s.connections
    )
}
