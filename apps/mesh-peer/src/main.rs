use mesh_engine::{Config, ReferenceBackend};
use mesh_peer::{
    LoopbackTransport, Peer, Transport,
    tls::{TlsTransport, init_identity},
};
use mesh_protocol::Message;
use std::{
    io::{self, Write},
    net::{SocketAddr, TcpListener},
    time::{Duration, Instant},
};
fn run(raw: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    if raw.first().map(String::as_str) == Some("node") {
        return daemon::run(raw);
    }
    if matches!(
        raw.first().map(String::as_str),
        Some("init-node" | "dht-node" | "dht-lookup" | "dht-infer")
    ) {
        return discovery::run(raw);
    }
    if raw.first().map(String::as_str) == Some("init-identity") {
        if raw.len() != 2 {
            return Err("mesh-peer init-identity NEW-DIRECTORY".into());
        }
        let identity = init_identity(std::path::Path::new(&raw[1]))?;
        println!("{{\"peer_id\":\"{}\"}}", hex(&identity));
        return Ok(());
    }
    let mut args = Vec::new();
    let mut persistent = false;
    let mut expert_batches = false;
    let mut refresh_policy = false;
    let mut use_quic = false;
    let (mut cert, mut key, mut trust) = (None, None, None);
    let (mut cache_dir, mut cache_budget, mut router_budget, mut iterations) =
        (None, None, None, None);
    let mut timeout_secs = None;
    let mut trace_start = None;
    let (mut estimate_ttl, mut margin_us, mut margin_bps) = (None, None, None);
    let mut iterator = raw.into_iter();
    while let Some(arg) = iterator.next() {
        if arg == "--refresh-policy" {
            if refresh_policy {
                return Err("duplicate --refresh-policy".into());
            }
            refresh_policy = true;
            continue;
        }
        if arg == "--quic" {
            if use_quic {
                return Err("duplicate --quic".into());
            }
            use_quic = true;
            continue;
        }
        if arg == "--expert-batches" {
            if expert_batches {
                return Err("duplicate --expert-batches".into());
            }
            expert_batches = true;
            continue;
        }
        if arg == "--persistent" {
            if persistent {
                return Err("duplicate --persistent".into());
            }
            persistent = true;
            continue;
        }
        let slot = match arg.as_str() {
            "--tls-cert" => Some(&mut cert),
            "--tls-key" => Some(&mut key),
            "--trust-cert" => Some(&mut trust),
            "--cache-dir" => Some(&mut cache_dir),
            "--cache-budget-mib" => Some(&mut cache_budget),
            "--router-budget-mib" => Some(&mut router_budget),
            "--iterations" => Some(&mut iterations),
            "--timeout-secs" => Some(&mut timeout_secs),
            "--trace-start" => Some(&mut trace_start),
            "--estimate-ttl-ms" => Some(&mut estimate_ttl),
            "--switch-margin-us" => Some(&mut margin_us),
            "--switch-margin-bps" => Some(&mut margin_bps),
            _ if arg.starts_with("--") && arg != "--help" => {
                return Err(format!("unknown option: {arg}").into());
            }
            _ => None,
        };
        if let Some(slot) = slot {
            if slot.is_some() {
                return Err(format!("duplicate option: {arg}").into());
            }
            let value = iterator
                .next()
                .ok_or_else(|| format!("missing value for {arg}"))?;
            if value.starts_with("--") {
                return Err(format!("missing value for {arg}").into());
            }
            *slot = Some(std::path::PathBuf::from(value));
        } else {
            args.push(arg);
        }
    }
    if args.is_empty() || args[0] == "--help" {
        println!(
            "Global prefix: mesh-peer --etw [--etw-sample-every 1..1000000] COMMAND. Windows build with --features windows-etw; default sample interval16. ETW controller required for capture; INFO text suppressed, warnings/errors retained."
        );
        println!(
            "Discovery laboratory: init-node NEW-DIRECTORY; dht-node / dht-lookup / dht-infer --help. Separate loopback TCP/Noise control plane; inference trust remains explicit."
        );
        println!(
            "mesh-peer node --help: one opt-in process owns discovery and its authenticated expert service."
        );
        println!(
            "Experimental --quic on BOTH peers uses authenticated UDP/QUIC with one stream per request. Requires all TLS flags; do not combine with --persistent."
        );
        println!(
            "Optional --persistent on BOTH peers reuses one sequential connection (max 256 requests / 60 seconds); default remains one request per connection."
        );
        println!(
            "run-trace ADDRESS --iterations 1..256 --trace-start 0..4095 requires mutual TLS; end index <=4096. Deterministic varying-input JSONL, without a local full-model oracle.\nCache: --cache-dir EXISTING-STORE [--cache-budget-mib 16] [--router-budget-mib 16]. Cached dimensions and seed come from the manifest.\nmesh-peer run-distributed ADDRESS [--iterations 1] executes without a full local baseline; outputs JSON and cache metrics. --iterations is limited to 1..1000."
        );
        println!(
            "mesh-peer bench-roundtrips ADDRESS: opt-in bounded metadata reuse + expert batches; same TLS/cache/session flags; server requires --expert-batches; all routed experts remote, rotates baseline/cached/batched order.\nmesh-peer bench-peer ADDRESS --tls-cert CERT --tls-key KEY --trust-cert PEER-CERT [--iterations 1..1000]: authenticated Ping, alternating local/remote inference and exact-output validation; emits JSONL. bench-schedule uses the same flags, calibrates routed experts, then compares local, static remote and two-lane scheduling (top-k <=16). Both peers need matching weights for the local baseline. --timeout-secs 1..60 (default 2) bounds each operation."
        );
        println!(
            "bench-adaptive ADDRESS uses the same TLS/cache/session flags: compares local, static remote, frozen and online scheduling. --estimate-ttl-ms 1..300000 (10000), --switch-margin-us 1..1000000 (50), --switch-margin-bps 1..10000 (500). Estimates update only from verified online jobs; expired unchosen lanes require explicit recalibration."
        );
        println!(
            "bench-refresh ADDRESS uses the same TLS/cache/session flags: explicitly measures one routed remote expert, verifies it, then runs adaptive inference. Optional --refresh-policy selects a due alternative under a 30s window, four attempts and 500ms wall admission budget, minimum fresh age 5s. One refresh attempt per state per second; emits separate preparation, refresh and inference timings. No background exploration."
        );
        println!(
            "mesh-peer serve [127.0.0.1:7777] [max-connections=1000] [all|even|odd|none] [seed=42]\nmesh-peer compare [127.0.0.1:7777]\nmesh-peer inspect [127.0.0.1:7777]\nSynthetic defaults: 16 experts, top2, input64, hidden256, seed42.\nTLS: --tls-cert LOCAL-CERT.der --tls-key LOCAL-KEY.der --trust-cert PEER-CERT.der\nmesh-peer init-identity NEW-DIRECTORY\nWithout TLS, only loopback connections are accepted."
        );
        return Ok(());
    }
    if !matches!(
        args[0].as_str(),
        "serve"
            | "compare"
            | "inspect"
            | "run-distributed"
            | "run-trace"
            | "bench-peer"
            | "bench-roundtrips"
            | "bench-schedule"
            | "bench-adaptive"
            | "bench-refresh"
    ) {
        return Err("unknown command".into());
    }
    if expert_batches && args[0] != "serve" {
        return Err("--expert-batches requires serve".into());
    }
    if refresh_policy && args[0] != "bench-refresh" {
        return Err("--refresh-policy requires bench-refresh".into());
    }
    if cache_dir.is_none() && (cache_budget.is_some() || router_budget.is_some()) {
        return Err("cache budgets require --cache-dir".into());
    }
    if iterations.is_some()
        && !matches!(
            args[0].as_str(),
            "run-distributed"
                | "run-trace"
                | "bench-peer"
                | "bench-roundtrips"
                | "bench-schedule"
                | "bench-adaptive"
        )
    {
        return Err("--iterations requires run-distributed or bench-peer".into());
    }
    let iterations = number(iterations.as_deref(), 1)?;
    if trace_start.is_some() && args[0] != "run-trace" {
        return Err("--trace-start requires run-trace".into());
    }
    let trace_start: usize = trace_start
        .as_deref()
        .map(|p| p.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(0);
    if args[0] == "run-trace"
        && (iterations > 256
            || trace_start
                .checked_add(iterations)
                .is_none_or(|end| end > 4096))
    {
        return Err("trace requires <=256 samples within indices 0..4096".into());
    }
    if iterations > 1000 {
        return Err("iterations must be at most 1000".into());
    }
    let timeout_secs = number(timeout_secs.as_deref(), 2)?;
    if timeout_secs > 60 {
        return Err("--timeout-secs must be 1..60".into());
    }
    if args[0] != "bench-adaptive"
        && (estimate_ttl.is_some() || margin_us.is_some() || margin_bps.is_some())
    {
        return Err("estimate and switch options require bench-adaptive".into());
    }
    let ttl_ms = number(estimate_ttl.as_deref(), 10_000)?;
    let switch_us = number(margin_us.as_deref(), 50)?;
    let switch_bps = number(margin_bps.as_deref(), 500)?;
    if ttl_ms > 300_000 || switch_us > 1_000_000 || switch_bps > 10_000 {
        return Err("adaptive options exceed their bounds".into());
    }
    let adaptive_config = mesh_peer::adaptive::AdaptiveConfig {
        ttl: Duration::from_millis(ttl_ms as u64),
        margin: mesh_scheduler::online::SwitchMargin {
            absolute: Duration::from_micros(switch_us as u64),
            relative_bps: switch_bps as u16,
        },
    };
    if args[0] != "serve" && args.len() > 2 {
        return Err("unexpected positional arguments".into());
    }
    if args[0] == "serve" && (args.len() > 5 || (cache_dir.is_some() && args.len() > 4)) {
        return Err("invalid serve arguments; cached seed comes from manifest".into());
    }
    if use_quic && persistent {
        return Err("--quic is already persistent; do not combine with --persistent".into());
    }
    let security = match (cert, key, trust) {
        (None, None, None) => None,
        (Some(cert), Some(key), Some(trust)) => Some(TlsTransport::load(&cert, &key, &trust)?),
        _ => return Err("TLS requires --tls-cert, --tls-key and --trust-cert together".into()),
    };
    if matches!(
        args[0].as_str(),
        "bench-peer"
            | "bench-roundtrips"
            | "bench-schedule"
            | "bench-adaptive"
            | "bench-refresh"
            | "run-trace"
    ) && security.is_none()
    {
        return Err(format!(
            "{} requires explicit mutual TLS identity and trust flags",
            args[0]
        )
        .into());
    }
    if use_quic && security.is_none() {
        return Err("--quic requires mutual TLS identity and trust flags".into());
    }
    let address: SocketAddr = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("127.0.0.1:7777")
        .parse()?;
    let quic = if use_quic {
        let bind_address = if args[0] == "serve" {
            address
        } else if address.is_ipv6() {
            "[::]:0".parse()?
        } else {
            "0.0.0.0:0".parse()?
        };
        Some(mesh_peer::quic::QuicTransport::bind(
            bind_address,
            security.as_ref().unwrap(),
        )?)
    } else {
        None
    };
    let plain = LoopbackTransport;
    let one_shot: &dyn Transport = security
        .as_ref()
        .map(|s| s as &dyn Transport)
        .unwrap_or(&plain);
    let session = persistent.then(|| mesh_peer::session::SessionTransport::new(security.as_ref()));
    let tcp_transport: &dyn Transport = session
        .as_ref()
        .map(|s| s as &dyn Transport)
        .unwrap_or(one_shot);
    let transport: &dyn Transport = quic
        .as_ref()
        .map(|q| q as &dyn Transport)
        .unwrap_or(tcp_transport);
    let transport_name = if use_quic {
        "quic-mtls"
    } else if security.is_some() {
        "tls13-mtls"
    } else {
        "loopback-plaintext"
    };
    let cached = cache_dir
        .map(|path| {
            mesh_storage::CachedModel::open(
                &path,
                mib(cache_budget.as_deref(), 16)?,
                mib(router_budget.as_deref(), 16)?,
            )
        })
        .transpose()?;
    let count = cached
        .as_ref()
        .map(|m| m.config().experts as u32)
        .unwrap_or(16);
    let served: Vec<u32> = match args.get(3).map(String::as_str).unwrap_or("all") {
        "all" => (0..count).collect(),
        "even" => (0..count).step_by(2).collect(),
        "odd" => (1..count).step_by(2).collect(),
        "none" => vec![],
        _ => return Err("invalid served expert subset".into()),
    };
    let peer = if let Some(model) = cached {
        Peer::with_cached_experts(model, served)?
    } else {
        Peer::with_experts(
            Config {
                experts: 16,
                seed: args.get(4).map(String::as_str).unwrap_or("42").parse()?,
                ..Config::default()
            },
            served,
        )?
    };
    let peer = if expert_batches {
        peer.with_expert_batches()
    } else {
        peer
    };
    let peer = if let Some(tls) = &security {
        peer.authenticated(tls)
    } else {
        peer
    };
    let timeout = Duration::from_secs(timeout_secs as u64);
    match args[0].as_str() {
        "bench-roundtrips" => {
            let mut lease = None;
            for iteration in 0..iterations {
                let fields = bench_roundtrips::measure(
                    &peer, transport, address, timeout, iteration, &mut lease,
                )?;
                let config = peer.model().config();
                println!(
                    "{{\"command\":\"bench-roundtrips\",\"protocol_version\":{},\"transport\":\"{transport_name}\",\"iteration\":{iteration},\"input_size\":{},\"hidden_size\":{},\"top_k\":{},\"model_id\":\"{}\",{fields},\"cache\":{},\"session\":{}}}",
                    mesh_protocol::VERSION,
                    config.input_size,
                    config.hidden_size,
                    config.top_k,
                    hex(&peer.model().fingerprint()),
                    cache_json(peer.model().cache_stats()?),
                    session_json(if let Some(q) = &quic {
                        Some(q.stats()?)
                    } else {
                        session.as_ref().map(|s| s.stats()).transpose()?
                    })
                );
                io::stdout().flush()?;
            }
        }
        "run-trace" => {
            for index in trace_start..trace_start + iterations {
                let started = Instant::now();
                let input = mesh_engine::trace_input(peer.model().config(), index)?;
                let routes = peer.model().routes(&input)?;
                let result = peer.infer_remote_report_with(transport, address, &input, timeout)?;
                let elapsed_us = started.elapsed().as_secs_f64() * 1e6;
                let output = result
                    .output
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                println!(
                    "{{\"command\":\"run-trace\",\"trace_version\":1,\"input_index\":{index},\"model_id\":\"{}\",\"elapsed_us\":{elapsed_us},\"remote_experts\":{},\"routes\":{:?},\"cache\":{},\"session\":{},\"output\":[{output}]}}",
                    hex(&peer.model().fingerprint()),
                    result.remote_experts,
                    routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
                    cache_json(peer.model().cache_stats()?),
                    session_json(if let Some(q) = &quic {
                        Some(q.stats()?)
                    } else {
                        session.as_ref().map(|s| s.stats()).transpose()?
                    })
                );
            }
        }
        "bench-refresh" => {
            println!(
                "{}",
                bench_refresh::run(&peer, transport, address, timeout, refresh_policy)?
            );
        }
        "serve" => {
            if args.len() > 5 || (security.is_none() && !address.ip().is_loopback()) {
                return Err("invalid serve arguments; loopback only".into());
            }
            let limit: usize = args.get(2).map(String::as_str).unwrap_or("1000").parse()?;
            if limit == 0 || limit > 1_000_000 {
                return Err("invalid request limit".into());
            }
            if let Some(quic) = &quic {
                println!("READY {}", quic.local_addr()?);
                io::stdout().flush()?;
                quic.serve(&peer, limit, timeout)?;
            } else {
                let listener = TcpListener::bind(address)?;
                println!("READY {}", listener.local_addr()?);
                io::stdout().flush()?;
                if let Some(tls) = &security {
                    if persistent {
                        peer.serve_tls_persistent(listener, limit, timeout, tls)?;
                    } else {
                        peer.serve_tls(listener, limit, timeout, tls)?;
                    }
                } else {
                    if persistent {
                        peer.serve_persistent(listener, limit, timeout)?;
                    } else {
                        peer.serve(listener, limit, timeout)?;
                    }
                }
            }
            println!(
                "{{\"command\":\"serve-summary\",\"cache\":{}}}",
                cache_json(peer.model().cache_stats()?)
            );
        }
        "inspect" => {
            if args.len() > 2 {
                return Err("invalid inspect arguments".into());
            }
            let advertisement = peer.describe_with(transport, address, timeout)?;
            let peer_id = hex(&advertisement.peer_id);
            let model_id = hex(&advertisement.model_id);
            let version = mesh_protocol::VERSION;
            println!(
                "{{\"protocol_version\":{version},\"transport\":\"{transport_name}\",\"peer_id\":\"{peer_id}\",\"model_id\":\"{model_id}\",\"input_size\":{},\"hidden_size\":{},\"total_experts\":{},\"top_k\":{},\"experts\":{:?},\"local_cache\":{}}}",
                advertisement.input_size,
                advertisement.hidden_size,
                advertisement.total_experts,
                advertisement.top_k,
                advertisement.experts,
                cache_json(peer.model().cache_stats()?)
            );
        }
        "run-distributed" => {
            let input = peer.model().input();
            for iteration in 0..iterations {
                let start = Instant::now();
                let remote = peer.infer_remote_report_with(transport, address, &input, timeout)?;
                let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
                let output = remote
                    .output
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                println!(
                    "{{\"command\":\"run-distributed\",\"iteration\":{iteration},\"transport\":\"{transport_name}\",\"elapsed_us\":{elapsed_us},\"remote_experts\":{},\"discovery_us\":{},\"execution_us\":{},\"cache\":{},\"session\":{},\"output\":[{output}]}}",
                    remote.remote_experts,
                    remote.discovery_us,
                    remote.execution_us,
                    cache_json(peer.model().cache_stats()?),
                    session_json(if let Some(q) = &quic {
                        Some(q.stats()?)
                    } else {
                        session.as_ref().map(|s| s.stats()).transpose()?
                    })
                );
            }
        }
        "bench-adaptive" => {
            let calibration = bench_scheduled::calibrate(&peer, transport, address, timeout)?;
            let mut online = mesh_peer::adaptive::AdaptiveState::new(
                mesh_peer::adaptive::profile(&peer, transport, &calibration.advertisement, address),
                &calibration.seeds,
                adaptive_config,
            )?;
            println!(
                "{{\"command\":\"adaptive-calibration\",\"ttl_ms\":{ttl_ms},\"switch_margin_us\":{switch_us},\"switch_margin_bps\":{switch_bps},{}}}",
                calibration.json
            );
            io::stdout().flush()?;
            for iteration in 0..iterations {
                let fields = bench_adaptive::measure(
                    &peer,
                    transport,
                    address,
                    timeout,
                    &calibration,
                    &mut online,
                    iteration,
                )?;
                let stats = if let Some(q) = &quic {
                    Some(q.stats()?)
                } else {
                    session.as_ref().map(|s| s.stats()).transpose()?
                };
                println!(
                    "{{\"command\":\"bench-adaptive\",\"iteration\":{iteration},\"transport\":\"{transport_name}\",{fields},\"cache\":{},\"session\":{}}}",
                    cache_json(peer.model().cache_stats()?),
                    session_json(stats)
                );
                io::stdout().flush()?;
            }
        }
        "bench-schedule" => {
            let calibration = bench_scheduled::calibrate(&peer, transport, address, timeout)?;
            println!(
                "{{\"command\":\"schedule-calibration\",{}}}",
                calibration.json
            );
            io::stdout().flush()?;
            for iteration in 0..iterations {
                let fields = bench_scheduled::measure(
                    &peer,
                    transport,
                    address,
                    timeout,
                    &calibration,
                    iteration,
                )?;
                let stats = if let Some(q) = &quic {
                    Some(q.stats()?)
                } else {
                    session.as_ref().map(|s| s.stats()).transpose()?
                };
                println!(
                    "{{\"command\":\"bench-schedule\",\"iteration\":{iteration},\"transport\":\"{transport_name}\",{fields},\"cache\":{},\"session\":{}}}",
                    cache_json(peer.model().cache_stats()?),
                    session_json(stats)
                );
                io::stdout().flush()?;
            }
        }
        "bench-peer" => {
            for iteration in 0..iterations {
                let sample = benchmark::measure(&peer, transport, address, timeout, iteration)?;
                let config = peer.model().config();
                let session = if let Some(q) = &quic {
                    Some(q.stats()?)
                } else {
                    session.as_ref().map(|s| s.stats()).transpose()?
                };
                println!(
                    "{{\"command\":\"bench-peer\",\"protocol_version\":{},\"transport\":\"{transport_name}\",\"persistent\":{},\"iteration\":{iteration},\"timeout_secs\":{timeout_secs},\"model_id\":\"{}\",\"remote_peer_id\":\"{}\",\"experts\":{},\"top_k\":{},\"input_size\":{},\"hidden_size\":{},\"seed\":{},\"backend\":\"reference-rust-f32\",\"quantization\":\"none\",{},\"cache\":{},\"session\":{}}}",
                    mesh_protocol::VERSION,
                    persistent || use_quic,
                    hex(&peer.model().fingerprint()),
                    hex(&security.as_ref().unwrap().trusted_id()),
                    config.experts,
                    config.top_k,
                    config.input_size,
                    config.hidden_size,
                    config.seed,
                    sample.json_fields(),
                    cache_json(peer.model().cache_stats()?),
                    session_json(session),
                );
                io::stdout().flush()?;
            }
        }
        "compare" => {
            if args.len() > 2 {
                return Err("invalid compare arguments".into());
            }
            let start = Instant::now();
            peer.ping_with(transport, address, timeout)?;
            let ping_us = start.elapsed().as_secs_f64() * 1e6;

            let input = peer.model().input();
            let message = Message::Execute {
                request_id: 7,
                peer_id: peer.advertisement().peer_id,
                model_id: peer.advertisement().model_id,
                expert: 0,
                input: input.clone(),
            };
            let serialization_start = Instant::now();
            for _ in 0..1000 {
                let bytes =
                    std::hint::black_box(mesh_protocol::encode(std::hint::black_box(&message))?);
                std::hint::black_box(mesh_protocol::read_message(&mut bytes.as_slice())?);
            }
            let serialization_roundtrip_us =
                serialization_start.elapsed().as_secs_f64() * 1e6 / 1000.0;
            let start = Instant::now();
            let local = peer.model().infer(&input, &ReferenceBackend)?;
            let local_us = start.elapsed().as_secs_f64() * 1e6;
            let start = Instant::now();
            let remote = peer.infer_remote_report_with(transport, address, &input, timeout)?;
            let distributed_us = start.elapsed().as_secs_f64() * 1e6;
            let max_error = local
                .iter()
                .zip(&remote.output)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if max_error > 1e-6 {
                return Err("distributed output mismatch".into());
            }
            let protocol_version = mesh_protocol::VERSION;
            let remote_experts = remote.remote_experts;
            let local_experts = peer.model().config().top_k - remote_experts;
            let discovery_us = remote.discovery_us;
            let execution_us = remote.execution_us;
            println!(
                "{{\"protocol_version\":{protocol_version},\"transport\":\"{transport_name}\",\"matched\":true,\"remote_experts\":{remote_experts},\"local_experts\":{local_experts},\"discovery_us\":{discovery_us},\"execution_us\":{execution_us},\"ping_us\":{ping_us},\"local_us\":{local_us},\"distributed_us\":{distributed_us},\"serialization_roundtrip_us\":{serialization_roundtrip_us},\"max_abs_error\":{max_error}}}"
            );
        }
        _ => return Err("unknown command".into()),
    }
    if let Some(session) = &session {
        session.disconnect()?;
    }
    if let Some(quic) = &quic {
        quic.disconnect()?;
    }
    Ok(())
}
fn session_json(stats: Option<mesh_peer::session::SessionStats>) -> String {
    match stats {
        None => "null".into(),
        Some(s) => format!(
            "{{\"connections\":{},\"requests\":{},\"reused_requests\":{},\"failures\":{},\"setup_us\":{},\"tcp_connect_us\":{}}}",
            s.connections,
            s.requests,
            s.reused_requests,
            s.failures,
            s.setup_us,
            s.tcp_connect_us
                .map(|value| value.to_string())
                .unwrap_or_else(|| "null".into())
        ),
    }
}
fn number(
    path: Option<&std::path::Path>,
    default: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let n = match path {
        Some(p) => p.to_str().ok_or("invalid numeric option")?.parse()?,
        None => default,
    };
    if n == 0 {
        return Err("numeric option must be positive".into());
    }
    Ok(n)
}
fn mib(path: Option<&std::path::Path>, default: usize) -> io::Result<usize> {
    number(path, default)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?
        .checked_mul(1024 * 1024)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "budget overflow"))
}
fn cache_json(stats: Option<mesh_storage::CacheStats>) -> String {
    match stats {
        None => "null".into(),
        Some(s) => format!(
            "{{\"hits\":{},\"misses\":{},\"loads\":{},\"load_errors\":{},\"evictions\":{},\"busy\":{},\"bytes_read\":{},\"resident_bytes\":{},\"peak_payload_bytes\":{}}}",
            s.hits,
            s.misses,
            s.loads,
            s.load_errors,
            s.evictions,
            s.busy,
            s.bytes_read,
            s.resident_bytes,
            s.peak_payload_bytes
        ),
    }
}
fn hex(id: &[u8; 32]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}
fn entry() -> Result<(), Box<dyn std::error::Error>> {
    let (args, every) = mesh_peer::telemetry::parse_cli(std::env::args().skip(1).collect())?;
    let guard = if let Some(every) = every {
        // SAFETY: this provider lives in the CLI EXE; guard drops before returning
        // from entry, including command errors, before any process::exit call.
        Some(unsafe { mesh_peer::telemetry::EtwGuard::start(every)? })
    } else {
        None
    };
    let _ = tracing_subscriber::fmt()
        .with_target(false)
        .with_writer(std::io::stderr)
        .with_max_level(if every.is_some() {
            tracing::Level::WARN
        } else {
            tracing::Level::INFO
        })
        .try_init();
    let result = run(args);
    if let Some(guard) = &guard {
        let (sampled, errors) = guard.stats();
        eprintln!("mesh-peer ETW: sampled_requests={sampled} write_errors={errors}");
    }
    result
}
fn main() {
    if let Err(error) = entry() {
        eprintln!("mesh-peer: {error}");
        std::process::exit(2);
    }
}
mod bench_adaptive;
mod bench_refresh;
mod bench_roundtrips;
mod bench_scheduled;
mod benchmark;
mod daemon;
mod discovery;
