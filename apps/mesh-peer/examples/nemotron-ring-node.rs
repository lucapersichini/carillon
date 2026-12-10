//! ONE NODE of a ring that runs the REAL Nemotron-H model (ADR 0102 phase 3), as a process of its own that talks to the other nodes over the reliable authenticated UDP links (PERF-188): the program a PC (or a cloud machine)
//! runs. Every node of the ring runs it with the same checkpoint, ring size, addresses, secret and scenarios, and its own index; it reads the checkpoint, keeps its share of every layer (a 16th of the model at 16 nodes), links to
//! its butterfly partners (the nodes at index distance 1, 2, 4, ...), waits for all the nodes, then runs the SCENARIOS one after the other: each is a prompt run as one pass and a greedy continuation one token a pass, timed
//! pass by pass and layer by layer (compute and exchange), on the wire and the integer stack the scenario names. The result is JSON.
//!
//! `cargo run --release -p mesh-peer --features real-model --example nemotron-ring-node -- --model DIR --nodes 16 --me 3 --hosts 192.0.2.1,192.0.2.2,... --secret-file FILE --scenarios scenarios.json --out result-3.json`
//! (or one scenario from `--prompt 1,2,3 --tokens 32 --wire q8 --int base`; a scenario with no wire takes the ring's default, `DEFAULT_WIRE`). `scenarios.json` is a list of `{"name": "...", "prompt": [token ids], "tokens": 64, "wire": "f16" | "f32" | "q8", "int": "base" | "none" | MASK}`; the
//! integer stack is applied to the loaded share when a scenario first asks for it and stays (a scenario with `"int": "none"` cannot come after one that asked for the stack). A scenario's `"stop"` (a list of token ids)
//! ends its continuation after the first of them.
//! `--pieces N` (a scenario's `"pieces"`; 1, the default, to 4; the same on every node) sends each message of the 8-bit wire in N parts and forwards each part to the next butterfly step as soon as it is summed: the same bits,
//! less waiting on a slow network (`mesh_engine::allreduce`). `--datagram-bytes` is the largest payload of a datagram: 1,436 unless told, an Ethernet's packet. `--window N` and `--ack-every N` (a scenario's
//! `"window"`, `"ack_every"`) are the links' window of unacknowledged datagrams and their acknowledgements of their own, for a prompt's long messages; not given, they follow the datagrams' size (`default_window`: 64 and
//! every 16 at an Ethernet's, 8 and never above it).
//!
//! The sockets: with `--port-scheme node` (the default, for several nodes on one PC) node `a` binds UDP port `base-port + a * 8 + b` for its link to the partner at index distance `2^b` and connects it to the partner's port for
//! the same pair on the partner's address; with `--port-scheme bit` (one node a machine) the port is `base-port + b` on both sides. The nodes are started together by the caller; each binds its sockets first (so that no datagram of an
//! earlier node meets a closed port) and then loads for minutes: the links wait up to `--startup-secs` for their partners, then 10 seconds, and every scenario begins with a barrier of the nodes.
//! The prompt is a list of token ids; the text of a prompt and of the continuation is the caller's tokenizer's business.
//! The ring's secret (64 hexadecimal digits, the same on every node) is `--secret-file FILE`, or `--secret HEX` (which other programs of the PC can read in the list of processes); without one a node starts only if
//! it listens and talks on this PC's own addresses.
//!
//! A CONVERSATION instead of scenarios (`--converse ADDR`, the same on every node; `mesh_engine::nemotron_ring::Conversation`): the nodes keep what they read, and node 0 takes requests on ADDR (a loopback address:
//! the requests are NOT authenticated, and any other address is refused), one JSON object a line (any other line ends the connection), one connection at a time, and hands each to the ring over its own links:
//!   {"append": [ids], "max_new": 400, "stop": [11]}   read the ids and write; answered by one {"token": id} a line as written, then {"done": true, "tokens": n, "stopped": bool, "first_ms": f, "ms": f, "positions": p}
//!   {"read": [ids]}                                    read and write nothing        {"mark": true}   save the point reached ({"mark": k})
//!   {"back": k}                                        go back to a saved point (later ones are forgotten)      {"reset": true}   start again      {"quit": true}   end the ring
//! The ids are added to what the ring holds: send only what is new. The wire and integer stack are `--wire` and `--int` (the product's by default).
#![recursion_limit = "512"]
use mesh_engine::allreduce::{DEFAULT_WIRE, Exchange, Wire, butterfly_sum_wire};
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::intmat::{IntKernel, set_chunk_override, set_kernel_override};
use mesh_engine::mamba2::{MAMBA_PHASES, set_mamba_profile, take_mamba_profile};
use mesh_engine::nemotron_ring::{
    Command, Conversation, MOE_PHASES, PassTimes, RingNode, force_generic_router, set_moe_profile,
    share_command, take_moe_profile,
};
use mesh_model::nemotron::{load_ring_bundle, load_ring_nodes};
use mesh_model::{CostAwareDrafter, Drafter, RowCost};
use mesh_peer::fast_core;
use mesh_peer::ring_access;
use mesh_peer::udp_exchange::{ETHERNET_PAYLOAD, UdpExchange, default_window};
use mesh_peer::udp_link::greet_sockets;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// One prompt and its continuation on a wire and an integer stack.
#[derive(Clone)]
struct Scenario {
    name: String,
    prompt: Vec<u32>,
    tokens: usize,
    wire: Wire,
    /// `None`: the BF16 share as it was read.
    parts: Option<IntParts>,
    /// Guesses: the rows of a pass at most (the last token and its guesses) and the cost of a row the drafter weighs them by.
    draft: Option<Draft>,
    /// The integer kernel this scenario runs with (`plain`, `avx2`, `vnni`); `None`: the CPU's best. The bits are the same whichever runs.
    kernel: Option<IntKernel>,
    /// The payload of the datagrams of this scenario's exchanges; `None`: the run's `--datagram-bytes`.
    datagram: Option<usize>,
    /// A measurement of what a row of a pass costs: every pass carries `rows` rows (the last token and the next tokens of the continuation of the scenario `oracle_from`, which are the model's own, so every guess is right), with or
    /// without the Mamba-2 states kept for a rollback that never happens.
    force: Option<Force>,
    oracle_from: Option<String>,
    /// Busy polling of the links' sockets for this scenario, in microseconds (0: off).
    busy_poll: Option<u32>,
    /// The Mamba-2 rollback of this scenario: the way before PERF-219 (`copy`) or the new one (`replay`, the default).
    copy_rollback: bool,
    /// The inputs the integer kernel takes at a time in this scenario (1 to 4); `None`: the CPU's default (2 with AVX-VNNI or AVX2, 4 with AVX-512 VNNI).
    chunk: Option<usize>,
    /// The threads the experts of a layer are shared among in this scenario (1 to 4; `None`: 1, one after the other).
    expert_parallel: Option<usize>,
    /// The threads of the dense layers (Mamba-2, attention, the experts' shared part) and of one expert in this scenario; `None`: the run's `--threads` and `--expert-threads`. The bits are the same whichever count runs.
    threads: Option<(usize, usize)>,
    /// The router of the experts' layers in this scenario: `generic` is the loop of before the AVX2 one (the same bits, slower), `None` the CPU's best.
    router_generic: bool,
    /// A measurement of the exchange step alone: no model pass, `count` swaps with the partners at index distance 1 and 8 for each of the sizes (bytes of a message).
    ping: Option<Ping>,
    /// Guesses from the model's own draft layer (Nemotron 3.5 Lightning's MTP, in the bundle): the chain of drafts it makes after every step, this many tokens. The tokens are the greedy ones whatever the drafts are.
    mtp: Option<usize>,
    /// The lowest timeout before a link retransmits, in microseconds, for this scenario (`None`: the links' own, 300). The acknowledgement of a message rides on the partner's next one on that link, a layer later, so a timeout
    /// close to the layer's time retransmits messages that were not lost (the scenario's counters of the links say how many).
    rto_min_us: Option<u64>,
    /// The fewest datagrams a message of 4,096 bytes or more is cut into in this scenario (1 to 4; `None`: the run's `--min-datagrams`): 1 is the way before PERF-229, for a side by side on the same nodes.
    min_datagrams: Option<usize>,
    /// Whether the read-ahead during the exchange includes the router of the next layer of experts in this scenario (`None`: the node's own, on): false is the way before PERF-230, for a side by side on the same nodes.
    router_ahead: Option<bool>,
    /// An emulated network card for this scenario (`UdpExchange::set_link_limit`): megabits a second (0: none), the Ethernet MTU, and whether a store-and-forward switch sits between the nodes; `None`: the run's `--link-mbps`,
    /// `--link-mtu`, `--link-switch`. For the ring of a cloud cluster to behave like one on a slower LAN (1,000: an office's gigabit Ethernet); the cluster's own latency stays.
    link: Option<(u32, usize, bool)>,
    /// In how many parts a message of the 8-bit wire goes in this scenario, each forwarded as soon as it is summed (`UdpExchange::set_pieces`, 1 to 4; `None`: the run's `--pieces`). The tokens do not depend on it.
    pieces: Option<usize>,
    /// The window of every link in this scenario: the most datagrams unacknowledged at once (`UdpLink::set_window`; `None`: the run's `--window`). The tokens do not depend on it.
    window: Option<usize>,
    /// An acknowledgement of its own after this many delivered datagrams that nothing answered (`UdpLink::set_ack_every`; 0: never; `None`: the run's `--ack-every`). The tokens do not depend on it.
    ack_every: Option<usize>,
    /// Token ids that end the continuation: the scenario stops after the first of them (which is kept), before `tokens` are made. Every node has the same tokens, so every node stops at the same place.
    stop: Vec<u32>,
}

#[derive(Clone)]
struct Ping {
    bytes: Vec<usize>,
    count: usize,
    /// 0: swaps with the partners at index distance 1 and 8, one at a time. 1 to 4: the same message to the first `fan` of the partners at distance 1, 2, 4 and 8 AT ONCE, then theirs (PERF-233: what one more message
    /// in the same round costs, to tell whether a round to every node could beat the butterfly's four steps).
    fan: usize,
}

#[derive(Clone, Copy)]
struct Force {
    rows: usize,
    record: bool,
}

#[derive(Clone, Copy)]
struct Draft {
    rows: usize,
    fixed_ms: f64,
    per_row_ms: f64,
}

struct Args {
    /// The checkpoint's directory, or this node's bundle (`nemotron-ring-bundle`): exactly one.
    model: Option<PathBuf>,
    bundle: Option<PathBuf>,
    nodes: usize,
    me: usize,
    hosts: Vec<String>,
    bind: String,
    base_port: u16,
    port_by_bit: bool,
    secret: [u8; 32],
    scenarios: Vec<Scenario>,
    dense: usize,
    experts: usize,
    out: Option<PathBuf>,
    startup: Duration,
    placement: bool,
    datagram: usize,
    /// The fewest datagrams a message of 4,096 bytes or more is cut into (`--min-datagrams`, 1 to 4; 1 unless the launcher says 2 for a private network, PERF-229).
    min_datagrams: usize,
    /// The run's emulated network card (`--link-mbps`, `--link-mtu`, `--link-switch`; 0 megabits: none): see `Scenario::link`.
    link: (u32, usize, bool),
    head: usize,
    /// In how many parts a message of the 8-bit wire goes (`--pieces`, 1 to 4; 1, the default, whole): the same on every node.
    pieces: usize,
    /// Every link's window and acknowledgements of their own (`--window`, `--ack-every`; `None`: what the datagrams' size takes, `default_window`): see `Scenario`.
    window: Option<usize>,
    ack_every: Option<usize>,
    /// A conversation instead of scenarios (`--converse ADDR`): the address node 0 takes requests on, with the run's wire and integer stack.
    converse: Option<String>,
    wire: Wire,
    parts: Option<IntParts>,
}

fn parse_wire(value: &str) -> Result<Wire> {
    match value {
        "f16" => Ok(Wire::F16),
        "f32" => Ok(Wire::F32),
        "q8" => Ok(Wire::Q8),
        other => Err(format!("the wire is f16, f32 or q8, not {other}").into()),
    }
}

/// The integer parts: `base`, `none` or the mask of `IntParts::from_mask` (1 routed, 2 Mamba-2, 4 shared, 8 attention) with the widths 6 and 6.
fn parse_parts(value: &str) -> Result<Option<IntParts>> {
    Ok(match value {
        "base" => Some(IntParts::BASE),
        "none" => None,
        mask => Some(
            IntParts::from_mask(mask.parse()?)
                .with_mamba_bits(6)
                .with_attention_bits(6),
        ),
    })
}

fn scenarios_from_file(path: &str) -> Result<Vec<Scenario>> {
    let list: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut out = Vec::new();
    for item in list.as_array().ok_or("the scenarios are a JSON list")? {
        let text = |key: &str| item[key].as_str().ok_or(format!("a scenario needs {key}"));
        out.push(Scenario {
            name: text("name")?.to_string(),
            prompt: item["prompt"]
                .as_array()
                .ok_or("a scenario needs a prompt of token ids")?
                .iter()
                .map(|v| v.as_u64().map(|v| v as u32).ok_or("a token id is a number"))
                .collect::<std::result::Result<_, _>>()?,
            tokens: item["tokens"].as_u64().ok_or("a scenario needs tokens")? as usize,
            wire: item["wire"]
                .as_str()
                .map(parse_wire)
                .transpose()?
                .unwrap_or(DEFAULT_WIRE),
            parts: parse_parts(item["int"].as_str().unwrap_or("base"))?,
            draft: match item.get("draft") {
                None | Some(serde_json::Value::Null) => None,
                Some(d) => Some(Draft {
                    rows: d["rows"].as_u64().ok_or("a draft needs rows")? as usize,
                    fixed_ms: d["fixed_ms"].as_f64().ok_or("a draft needs fixed_ms")?,
                    per_row_ms: d["per_row_ms"].as_f64().ok_or("a draft needs per_row_ms")?,
                }),
            },
            kernel: match item.get("kernel").and_then(|k| k.as_str()) {
                None => None,
                Some(name) => Some(
                    IntKernel::ALL
                        .into_iter()
                        .find(|k| k.name() == name)
                        .ok_or("the kernel is plain, avx2 or vnni")?,
                ),
            },
            datagram: item
                .get("datagram")
                .and_then(|d| d.as_u64())
                .map(|d| d as usize),
            force: match item.get("force") {
                None | Some(serde_json::Value::Null) => None,
                Some(f) => Some(Force {
                    rows: f["rows"].as_u64().ok_or("force needs rows")? as usize,
                    record: f["record"].as_bool().ok_or("force needs record")?,
                }),
            },
            oracle_from: item
                .get("oracle_from")
                .and_then(|o| o.as_str())
                .map(str::to_string),
            busy_poll: item
                .get("busy_poll")
                .and_then(|b| b.as_u64())
                .map(|b| b as u32),
            copy_rollback: item.get("rollback").and_then(|r| r.as_str()) == Some("copy"),
            chunk: item
                .get("chunk")
                .and_then(|c| c.as_u64())
                .map(|c| c as usize),
            expert_parallel: item
                .get("expert_parallel")
                .and_then(|c| c.as_u64())
                .map(|c| c as usize),
            threads: match item.get("threads") {
                None | Some(serde_json::Value::Null) => None,
                Some(t) => Some((
                    t["dense"].as_u64().ok_or("threads needs dense")? as usize,
                    t["experts"].as_u64().ok_or("threads needs experts")? as usize,
                )),
            },
            router_generic: match item.get("router").and_then(|r| r.as_str()) {
                None | Some("auto") => false,
                Some("generic") => true,
                Some(_) => return Err("the router is auto or generic".into()),
            },
            ping: match item.get("ping") {
                None | Some(serde_json::Value::Null) => None,
                Some(p) => Some(Ping {
                    bytes: p["bytes"]
                        .as_array()
                        .ok_or("ping needs bytes")?
                        .iter()
                        .filter_map(|v| v.as_u64().map(|v| v as usize))
                        .collect(),
                    count: p["count"].as_u64().ok_or("ping needs count")? as usize,
                    fan: p.get("fan").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                }),
            },
            mtp: match item.get("mtp") {
                None | Some(serde_json::Value::Null) => None,
                Some(m) => Some(m["depth"].as_u64().ok_or("mtp needs depth")? as usize),
            },
            rto_min_us: item.get("rto_min_us").and_then(|v| v.as_u64()),
            min_datagrams: item
                .get("min_datagrams")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            router_ahead: item.get("router_ahead").and_then(|v| v.as_bool()),
            link: match item.get("link") {
                None | Some(serde_json::Value::Null) => None,
                Some(l) => Some((
                    l["mbps"].as_u64().ok_or("link needs mbps (0: no limit)")? as u32,
                    l.get("mtu").and_then(|v| v.as_u64()).unwrap_or(1500) as usize,
                    l.get("switch").and_then(|v| v.as_bool()).unwrap_or(false),
                )),
            },
            pieces: item
                .get("pieces")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            window: item
                .get("window")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            ack_every: item
                .get("ack_every")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            stop: match item.get("stop") {
                None | Some(serde_json::Value::Null) => Vec::new(),
                Some(list) => list
                    .as_array()
                    .ok_or("stop is a list of token ids")?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .map(|v| v as u32)
                            .ok_or("a stop token id is a number")
                    })
                    .collect::<std::result::Result<_, _>>()?,
            },
        });
    }
    Ok(out)
}

fn args() -> Result<Args> {
    let (mut model, mut bundle, mut nodes, mut me, mut hosts) =
        (None, None, None, None, Vec::new());
    let (mut bind, mut base_port) = (None::<String>, 47000_u16);
    let (mut secret_given, mut secret_file) = (None::<String>, None::<PathBuf>);
    let (mut prompt, mut tokens, mut dense, mut experts) = (Vec::new(), 16_usize, 2_usize, 1_usize);
    let (mut wire, mut parts, mut out, mut startup, mut placement) =
        (DEFAULT_WIRE, Some(IntParts::BASE), None, 900_u64, true);
    let (mut datagram, mut port_by_bit, mut scenarios, mut head) =
        (ETHERNET_PAYLOAD, false, None, 0_usize);
    let mut min_datagrams = mesh_peer::udp_exchange::DEFAULT_MIN_DATAGRAMS;
    let mut link = (0_u32, 1500_usize, false);
    let mut pieces = 1_usize;
    let (mut window, mut ack_every) = (None, None);
    let mut converse = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--no-placement" {
            placement = false;
            continue;
        }
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--bundle" => bundle = Some(PathBuf::from(value)),
            "--nodes" => nodes = Some(value.parse()?),
            "--me" => me = Some(value.parse()?),
            "--hosts" => hosts = value.split(',').map(str::to_string).collect(),
            "--bind" => bind = Some(value),
            "--base-port" => base_port = value.parse()?,
            "--port-scheme" => {
                port_by_bit = match value.as_str() {
                    "bit" => true,
                    "node" => false,
                    other => {
                        return Err(format!("--port-scheme is node or bit, not {other}").into());
                    }
                };
            }
            "--secret" => secret_given = Some(value),
            "--secret-file" => secret_file = Some(PathBuf::from(value)),
            "--scenarios" => scenarios = Some(scenarios_from_file(&value)?),
            "--prompt" => {
                prompt = value
                    .split(',')
                    .map(|t| t.trim().parse())
                    .collect::<std::result::Result<_, _>>()?;
            }
            "--tokens" => tokens = value.parse()?,
            "--threads" => dense = value.parse()?,
            "--expert-threads" => experts = value.parse()?,
            // the threads of the output head: 0, the default, takes the PC's parallelism up to 4
            "--head-threads" => head = value.parse()?,
            "--wire" => wire = parse_wire(&value)?,
            "--int" => parts = parse_parts(&value)?,
            "--out" => out = Some(PathBuf::from(value)),
            "--startup-secs" => startup = value.parse()?,
            // the largest payload of a datagram: 1,436 unless told (an Ethernet's packet with no fragments); lower for a network with a smaller MTU, 8192 in a private network with jumbo frames
            "--datagram-bytes" => datagram = value.parse()?,
            // the fewest datagrams a message of 4,096 bytes or more is cut into: 2 is faster in a private network (PERF-229), 1 is the way before
            "--min-datagrams" => min_datagrams = value.parse()?,
            // an emulated network card for the whole run (`LinkLimit`): megabits a second (1000 is a gigabit LAN; 0, the default: none), the Ethernet MTU, a store-and-forward switch (true or false)
            // the parts a message of the 8-bit wire goes in, forwarded as they are summed: 1 (the default) is the whole message
            "--pieces" => pieces = value.parse()?,
            // the most datagrams a link keeps unacknowledged, and after how many delivered ones it acknowledges on its own (0: never); not given: what the datagrams' size takes (`default_window`)
            "--window" => window = Some(value.parse()?),
            // a conversation instead of scenarios: node 0 takes requests on this address (a loopback one: they are not authenticated)
            "--converse" => converse = Some(value),
            "--ack-every" => ack_every = Some(value.parse()?),
            "--link-mbps" => link.0 = value.parse()?,
            "--link-mtu" => link.1 = value.parse()?,
            "--link-switch" => link.2 = value.parse()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let nodes: usize = nodes.ok_or("--nodes")?;
    let me: usize = me.ok_or("--me")?;
    if nodes > 1 && hosts.len() != nodes {
        return Err("--hosts lists the address of every node of the ring".into());
    }
    // without a secret the ring stays on this PC
    let with_secret = secret_given.is_some() || secret_file.is_some();
    let bind = ring_access::listens_on(bind, with_secret, hosts.get(me).map(String::as_str));
    let reached: Vec<String> = hosts
        .iter()
        .cloned()
        .chain((nodes > 1).then(|| bind.clone()))
        .collect();
    let secret = ring_access::secret(secret_given.as_deref(), secret_file.as_deref(), &reached)?;
    if secret_given.is_some() {
        eprintln!(
            "node {me}: a --secret on the command line can be read in the list of processes; --secret-file keeps it out"
        );
    }
    // the requests of a conversation are not authenticated: they come from this PC only
    if let Some(address) = &converse {
        let mut resolved = std::net::ToSocketAddrs::to_socket_addrs(address.as_str())?.peekable();
        if resolved.peek().is_none() || !resolved.all(|a| a.ip().is_loopback()) {
            return Err(
                "--converse takes a loopback address: its requests are not authenticated".into(),
            );
        }
    }
    let scenarios = match scenarios {
        Some(list) => list,
        None => vec![Scenario {
            name: "run".to_string(),
            prompt,
            tokens,
            wire,
            parts,
            draft: None,
            kernel: None,
            datagram: None,
            force: None,
            oracle_from: None,
            busy_poll: None,
            copy_rollback: false,
            chunk: None,
            expert_parallel: None,
            threads: None,
            router_generic: false,
            ping: None,
            mtp: None,
            rto_min_us: None,
            min_datagrams: None,
            router_ahead: None,
            link: None,
            pieces: None,
            window: None,
            ack_every: None,
            stop: Vec::new(),
        }],
    };
    let scenarios = if converse.is_some() {
        Vec::new()
    } else {
        scenarios
    };
    if converse.is_none()
        && (scenarios.is_empty()
            || scenarios
                .iter()
                .any(|s| s.prompt.is_empty() || s.tokens == 0))
    {
        return Err(
            "every scenario has a prompt of at least one token id and at least one token".into(),
        );
    }
    // the integer stack is applied to the share in place and cannot be taken off: BF16 scenarios come first
    let mut converted = false;
    for s in &scenarios {
        match (s.parts.is_some(), converted) {
            (true, _) => converted = true,
            (false, true) => {
                return Err(format!(
                    "scenario {}: the BF16 share cannot come back after the integer stack",
                    s.name
                )
                .into());
            }
            (false, false) => {}
        }
    }
    Ok(Args {
        model,
        bundle,
        nodes,
        me,
        hosts,
        bind,
        base_port,
        port_by_bit,
        secret,
        scenarios,
        dense,
        experts,
        out,
        startup: Duration::from_secs(startup),
        placement,
        datagram,
        min_datagrams,
        link,
        pieces,
        window,
        ack_every,
        converse,
        wire,
        parts,
        head: if head == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
        } else {
            head
        },
    })
}

/// The resident set of this process in MiB (Linux; 0 where it is not known).
fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0., |kib| kib / 1024.)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("nemotron-ring-node: {e}");
        std::process::exit(1);
    }
}

/// Every node waits here for all the others (a butterfly of one value that must sum to the number of nodes), for up to `patience`, then the links go back to their short patience.
fn barrier(me: usize, nodes: usize, exchange: &mut UdpExchange, patience: Duration) -> Result<f64> {
    let started = Instant::now();
    exchange.set_give_up(patience);
    let mut one = [1_f32];
    butterfly_sum_wire(me, nodes, &mut one, exchange, Wire::F32)
        .map_err(|e| exchange.describe_failure(me, e))?;
    if one[0] != nodes as f32 {
        return Err("the nodes did not all join the ring".into());
    }
    exchange.set_give_up(Duration::from_secs(10));
    Ok(started.elapsed().as_secs_f64())
}

/// The exchange step alone, by the size of a message and by partner: `count` swaps (both sides send and receive at once, as a step of the butterfly does) with the node at index distance 1 and at distance 8, after a few that warm the links;
/// per size and distance the median, the 10th and the 90th percentile of a swap, in microseconds (the message is FP16 values, two bytes each, as the ring's wire is).
fn run_ping(a: &Args, p: &Ping, exchange: &mut UdpExchange) -> Result<serde_json::Value> {
    let mut out = Vec::new();
    if p.fan > 0 {
        let partners: Vec<usize> = [1_usize, 2, 4, 8]
            .iter()
            .take(p.fan)
            .filter(|&&d| d < a.nodes)
            .map(|&d| a.me ^ d)
            .collect();
        for &bytes in &p.bytes {
            let values = (bytes / 2).max(1);
            let send = vec![0.5_f32; values];
            let mut recv = vec![0_f32; values];
            let mut times = Vec::with_capacity(p.count);
            for i in 0..p.count + 50 {
                let t = Instant::now();
                exchange
                    .fan_f16(&partners, &send, &mut recv)
                    .map_err(|e| format!("node {}: the fan-out step failed: {e}", a.me))?;
                if i >= 50 {
                    times.push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            times.sort_by(f64::total_cmp);
            out.push(serde_json::json!({
                "fan": partners.len(), "bytes": bytes, "count": p.count,
                "p10_us": quantile(&times, 0.1), "p50_us": quantile(&times, 0.5), "p90_us": quantile(&times, 0.9), "mean_us": times.iter().sum::<f64>() / times.len().max(1) as f64,
            }));
        }
        return Ok(serde_json::Value::Array(out));
    }
    for distance in [1_usize, 8] {
        if distance >= a.nodes {
            continue;
        }
        let partner = a.me ^ distance;
        for &bytes in &p.bytes {
            let values = (bytes / 2).max(1);
            let send = vec![0.5_f32; values];
            let mut recv = vec![0_f32; values];
            let mut times = Vec::with_capacity(p.count);
            for i in 0..p.count + 50 {
                let t = Instant::now();
                exchange
                    .swap_f16(partner, &send, &mut recv)
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
                if i >= 50 {
                    times.push(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            times.sort_by(f64::total_cmp);
            out.push(serde_json::json!({
                "distance": distance, "bytes": bytes, "count": p.count,
                "p10_us": quantile(&times, 0.1), "p50_us": quantile(&times, 0.5), "p90_us": quantile(&times, 0.9), "mean_us": times.iter().sum::<f64>() / times.len().max(1) as f64,
            }));
        }
    }
    Ok(serde_json::Value::Array(out))
}

/// The swaps of a scenario by their place in the butterfly (step 0 is the partner at index distance 1, the swap that follows a layer's compute; 1, 2 and 3 the partners at distance 2, 4 and 8) and by the size of the message in
/// values: how many, the mean, the median and the 90th percentile of the microseconds a swap took, for every pair with at least 200 swaps.
fn steps_json(me: usize, samples: &[mesh_peer::udp_exchange::StepSample]) -> serde_json::Value {
    let mut groups: std::collections::BTreeMap<(u32, u32), Vec<f64>> =
        std::collections::BTreeMap::new();
    for sample in samples {
        let step = (me ^ usize::from(sample.partner)).trailing_zeros();
        groups
            .entry((step, sample.values))
            .or_default()
            .push(f64::from(sample.micros));
    }
    serde_json::Value::Array(
        groups
            .into_iter()
            .filter(|(_, v)| v.len() >= 200)
            .map(|((step, values), mut v)| {
                v.sort_by(f64::total_cmp);
                serde_json::json!({
                    "step": step, "values": values, "count": v.len(),
                    "mean_us": v.iter().sum::<f64>() / v.len() as f64, "p50_us": quantile(&v, 0.5), "p90_us": quantile(&v, 0.9),
                })
            })
            .collect(),
    )
}

/// One scenario: the prompt as one pass, then the continuation a token a pass; returns what was measured.
fn run_scenario(
    a: &Args,
    s: &Scenario,
    node: &mut RingNode,
    exchange: &mut UdpExchange,
    layers: usize,
    oracles: &HashMap<String, Vec<u32>>,
) -> Result<serde_json::Value> {
    node.reset();
    set_kernel_override(s.kernel);
    set_chunk_override(s.chunk);
    if let Some(bytes) = s.datagram {
        exchange.set_datagram_payload(bytes)?;
    }
    let busy_applied = s.busy_poll.map(|micros| exchange.set_busy_poll(micros));
    if let Some(micros) = s.rto_min_us {
        exchange.set_rto_min(Duration::from_micros(micros));
    }
    if let Some(datagrams) = s.min_datagrams {
        exchange.set_min_datagrams(datagrams)?;
    }
    if let Some((mbps, mtu, switch)) = s.link
        && !exchange.set_link_limit(mbps, mtu, switch)?
    {
        return Err(format!("scenario {}: a link refused the network card", s.name).into());
    }
    exchange.set_pieces(s.pieces.unwrap_or(a.pieces))?;
    let (window_default, ack_default) = default_window(s.datagram.unwrap_or(a.datagram));
    let (window, ack_every) = (
        s.window.or(a.window).unwrap_or(window_default),
        s.ack_every.or(a.ack_every).unwrap_or(ack_default),
    );
    exchange.set_window(window)?;
    exchange.set_ack_every(ack_every);
    let links_before = exchange.link_totals();
    let ping_result = s
        .ping
        .as_ref()
        .map(|p| run_ping(a, p, exchange))
        .transpose()?;
    let kernel_name = IntKernel::best().describe();
    let oracle: Option<&Vec<u32>> = match (&s.force, &s.oracle_from) {
        (Some(_), Some(name)) => Some(oracles.get(name).ok_or(format!(
            "scenario {}: the tokens of {name} are not known (it must come first)",
            s.name
        ))?),
        (Some(_), None) => {
            return Err(format!("scenario {}: force needs oracle_from", s.name).into());
        }
        _ => None,
    };
    // the threads of this scenario, for its prefill too (every scenario names its own or takes the run's; the end of the scenario puts the run's back)
    let (dense, experts) = s.threads.unwrap_or((a.dense, a.experts));
    node.set_threads(dense, experts);
    force_generic_router(s.router_generic);
    if let Some(on) = s.router_ahead {
        node.set_router_ahead(on);
    }
    let mut pass_detail: Vec<(usize, f64, f64, f64)> = Vec::new();
    let mut oracle_misses = 0_usize;
    let mut times = PassTimes::default();
    let t0 = Instant::now();
    let first = node
        .next_token_after(&s.prompt, exchange, s.wire, Some(&mut times))
        .map_err(|e| exchange.describe_failure(a.me, e))?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let prefill_times = times.clone();
    // what the links did for the prompt alone (its long messages)
    let links_prefill = exchange.link_totals();
    // from here the time of every swap of the node is logged (the decode's passes; the draft layer's prefill is in it too, and left out of the summary by its few swaps)
    exchange.record_steps(true);
    // and the time of the phases of every layer of experts (the norm, the router, the choice of experts, the rounding of the input, the shared expert, the routed ones: PERF-230)
    let _ = take_moe_profile();
    let _ = take_mamba_profile();
    set_moe_profile(true);
    set_mamba_profile(true);
    let mut tokens = vec![first];
    let (mut walls, mut computes, mut exchanges) = (Vec::new(), Vec::new(), Vec::new());
    // per kind (M, E, *): the compute and the exchange of its layers a pass, summed over the decode passes
    let mut kinds = [(0_f64, 0_f64); 3];
    let (mut head_us, mut argmax_us, mut embed_us) = (0_f64, 0_f64, 0_f64);
    let mut per_layer = vec![(0_f64, 0_f64); layers];
    // guesses: the drafter looks at the context (the same on every node, so every node guesses the same tokens), the pass carries the last token and the guesses
    let mut context = s.prompt.clone();
    context.push(first);
    let mut drafter = s
        .draft
        .map(|d| CostAwareDrafter::new(RowCost::new(d.fixed_ms, d.per_row_ms)));
    node.set_copy_rollback(s.copy_rollback);
    node.set_expert_parallel(s.expert_parallel.unwrap_or(1));
    node.set_speculative(s.draft.is_some() || s.mtp.is_some() || s.force.is_some_and(|f| f.record));
    let (mut drafted_total, mut accepted_total, mut rows_total) = (0_usize, 0_usize, 0_usize);
    // the draft layer: the prompt's rows (the next token of every position, the prompt's own and then the first the model made, with the hidden states of the prefill) go into it, which gives the first drafts
    let mut mtp_drafts: Vec<u32> = Vec::new();
    let mut mtp_detail: Vec<(f64, f64, usize, usize)> = Vec::new();
    let mut mtp_prefill_ms = 0_f64;
    if let Some(depth) = s.mtp {
        if !node.has_mtp() {
            return Err(format!(
                "scenario {}: mtp needs a checkpoint or a bundle with a draft layer",
                s.name
            )
            .into());
        }
        let t = Instant::now();
        let mut committed: Vec<u32> = s.prompt[1..].to_vec();
        committed.push(first);
        mtp_drafts = node
            .mtp_draft(&committed, exchange, s.wire, depth)
            .map_err(|e| exchange.describe_failure(a.me, e))?;
        mtp_prefill_ms = t.elapsed().as_secs_f64() * 1e3;
    }
    let mut stopped = s.stop.contains(&first);
    while tokens.len() < s.tokens && !stopped {
        let t = Instant::now();
        let last = *tokens.last().ok_or("no token")?;
        let mut pass_rows = 1_usize;
        let new = match (&mut drafter, s.draft) {
            _ if s.force.is_some() => {
                let (f, oracle) = (s.force.ok_or("force")?, oracle.ok_or("oracle")?);
                let at = tokens.len();
                let want = (f.rows.max(1) - 1).min(oracle.len().saturating_sub(at));
                let drafts = &oracle[at..at + want];
                pass_rows = 1 + want;
                let new = if f.record {
                    let (new, _) = node
                        .speculative_step(last, drafts, exchange, s.wire, Some(&mut times))
                        .map_err(|e| exchange.describe_failure(a.me, e))?;
                    new
                } else {
                    let mut ids = vec![last];
                    ids.extend_from_slice(drafts);
                    let outs = node
                        .next_tokens_timed(&ids, exchange, s.wire, Some(&mut times))
                        .map_err(|e| exchange.describe_failure(a.me, e))?;
                    let right = drafts.iter().zip(&outs).take_while(|(d, o)| d == o).count();
                    outs[..=right].to_vec()
                };
                // the guesses are the model's own tokens: a short pass means the model gave another token (a wrong kernel, or a bug)
                oracle_misses += (pass_rows - new.len()).min(want);
                (drafted_total, accepted_total, rows_total) = (
                    drafted_total + want,
                    accepted_total + new.len() - 1,
                    rows_total + pass_rows,
                );
                new
            }
            _ if s.mtp.is_some() => {
                let depth = s.mtp.ok_or("mtp")?;
                let drafts = std::mem::take(&mut mtp_drafts);
                let (new, accepted, next) = node
                    .mtp_speculative_step(last, &drafts, exchange, s.wire, Some(&mut times), depth)
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
                pass_rows = 1 + drafts.len();
                (drafted_total, accepted_total, rows_total) = (
                    drafted_total + drafts.len(),
                    accepted_total + accepted,
                    rows_total + pass_rows,
                );
                mtp_drafts = next;
                // what the pass itself took (the verification, as `times` timed it) and what the drafting after it took
                let verification_ms = f64::from(times.total_us as f32) / 1e3;
                mtp_detail.push((
                    verification_ms,
                    (t.elapsed().as_secs_f64() * 1e3 - verification_ms).max(0.),
                    drafts.len(),
                    accepted,
                ));
                new
            }
            (Some(drafter), Some(d)) => {
                let drafts = drafter.propose(&context, d.rows.saturating_sub(1));
                let (new, accepted) = node
                    .speculative_step(last, &drafts, exchange, s.wire, Some(&mut times))
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
                drafter.observe(drafts.len(), accepted);
                (drafted_total, accepted_total, rows_total) = (
                    drafted_total + drafts.len(),
                    accepted_total + accepted,
                    rows_total + 1 + drafts.len(),
                );
                new
            }
            _ => vec![
                node.next_tokens_timed(&[last], exchange, s.wire, Some(&mut times))
                    .map_err(|e| exchange.describe_failure(a.me, e))?[0],
            ],
        };
        walls.push(t.elapsed().as_secs_f64() * 1e3);
        context.extend_from_slice(&new);
        tokens.extend_from_slice(&new);
        // the end of the continuation: the first stop token is its last (what a pass of guesses made after it is dropped)
        if let Some(at) = new.iter().position(|t| s.stop.contains(t)) {
            tokens.truncate(tokens.len() - new.len() + at + 1);
            stopped = true;
        }
        computes.push(
            times
                .layer_compute_us
                .iter()
                .map(|&x| f64::from(x))
                .sum::<f64>()
                / 1e3,
        );
        exchanges.push(
            times
                .layer_exchange_us
                .iter()
                .map(|&x| f64::from(x))
                .sum::<f64>()
                / 1e3,
        );
        pass_detail.push((
            pass_rows,
            walls[walls.len() - 1],
            computes[computes.len() - 1],
            exchanges[exchanges.len() - 1],
        ));
        for (li, layer) in per_layer.iter_mut().enumerate() {
            let k = match node.letter(li) {
                'M' => 0,
                'E' => 1,
                _ => 2,
            };
            kinds[k].0 += f64::from(times.layer_compute_us[li]);
            kinds[k].1 += f64::from(times.layer_exchange_us[li]);
            layer.0 += f64::from(times.layer_compute_us[li]);
            layer.1 += f64::from(times.layer_exchange_us[li]);
        }
        head_us += times.head_us;
        argmax_us += times.argmax_us;
        embed_us += times.embed_us;
    }
    node.set_speculative(false);
    node.set_copy_rollback(false);
    node.set_expert_parallel(1);
    node.set_threads(a.dense, a.experts);
    force_generic_router(false);
    node.set_router_ahead(true);
    set_moe_profile(false);
    set_mamba_profile(false);
    let (moe_layers, moe_ns) = take_moe_profile();
    let (mamba_steps, mamba_ns) = take_mamba_profile();
    set_kernel_override(None);
    set_chunk_override(None);
    exchange.set_datagram_payload(a.datagram)?;
    if s.busy_poll.is_some() {
        exchange.set_busy_poll(mesh_peer::udp_link::default_busy_poll_micros());
    }
    if s.rto_min_us.is_some() {
        exchange.set_rto_min(mesh_peer::udp_link::RTO_MIN);
    }
    if s.min_datagrams.is_some() {
        exchange.set_min_datagrams(a.min_datagrams)?;
    }
    if s.link.is_some() {
        exchange.set_link_limit(a.link.0, a.link.1, a.link.2)?;
    }
    exchange.set_pieces(a.pieces)?;
    let (window_default, ack_default) = default_window(a.datagram);
    exchange.set_window(a.window.unwrap_or(window_default))?;
    exchange.set_ack_every(a.ack_every.unwrap_or(ack_default));
    let links_after = exchange.link_totals();
    let steps = steps_json(a.me, &exchange.take_steps());
    exchange.record_steps(false);
    tokens.truncate(s.tokens);
    let passes = walls.len().max(1) as f64;
    let mut sorted = walls.clone();
    sorted.sort_by(f64::total_cmp);
    let (p50, mean) = (quantile(&sorted, 0.5), walls.iter().sum::<f64>() / passes);
    let decode_ms_total: f64 = walls.iter().sum();
    let tokens_per_second = if decode_ms_total > 0. {
        tokens.len().saturating_sub(1) as f64 * 1000. / decode_ms_total
    } else {
        0.
    };
    let link_used = s.link.unwrap_or(a.link);
    Ok(serde_json::json!({
        "name": s.name, "wire": match s.wire { Wire::F16 => "f16", Wire::F32 => "f32", Wire::Q8 => "q8", Wire::Q6 => "q6", Wire::Q4 => "q4", Wire::Fine(_) => "fine" },
        "integer_parts": s.parts.map(|p| format!("{p:?}")),
        "prompt_tokens": s.prompt.len(), "prefill_ms": prefill_ms,
        "prefill_compute_ms": prefill_times.layer_compute_us.iter().map(|&x| f64::from(x)).sum::<f64>() / 1e3,
        "prefill_exchange_ms": prefill_times.layer_exchange_us.iter().map(|&x| f64::from(x)).sum::<f64>() / 1e3,
        "tokens": tokens,
        "kernel": kernel_name, "datagram": s.datagram.unwrap_or(a.datagram),
        "busy_poll": s.busy_poll.map(|m| serde_json::json!({"micros": m, "applied": busy_applied})), "ping": ping_result,
        "rollback": if s.copy_rollback { "copy" } else { "replay" }, "chunk": s.chunk, "expert_parallel": s.expert_parallel, "threads": [dense, experts], "router": if s.router_generic { "generic" } else { "auto" },
        "force": s.force.map(|f| serde_json::json!({"rows": f.rows, "record": f.record})), "oracle_from": s.oracle_from, "oracle_misses": oracle_misses,
        "pass_detail": pass_detail.iter().map(|&(r, w, c, e)| serde_json::json!([r, w, c, e])).collect::<Vec<_>>(),
        "draft": s.draft.map(|d| serde_json::json!({"rows": d.rows, "fixed_ms": d.fixed_ms, "per_row_ms": d.per_row_ms})),
        "mtp": s.mtp.map(|depth| serde_json::json!({
            "depth": depth, "prefill_draft_ms": mtp_prefill_ms,
            "verification_ms_mean": mtp_detail.iter().map(|d| d.0).sum::<f64>() / mtp_detail.len().max(1) as f64,
            "draft_ms_mean": mtp_detail.iter().map(|d| d.1).sum::<f64>() / mtp_detail.len().max(1) as f64,
            // a pass: the verification's ms, the drafting's ms, the drafts it carried, how many were accepted
            "detail": mtp_detail.iter().map(|&(v, d, n, a)| serde_json::json!([v, d, n, a])).collect::<Vec<_>>(),
        })),
        "speculation": serde_json::json!({
            "passes": walls.len(), "drafted": drafted_total, "accepted": accepted_total,
            "tokens_per_pass": (tokens.len().saturating_sub(1)) as f64 / passes, "rows_per_pass": if s.draft.is_some() || s.mtp.is_some() { rows_total as f64 / passes } else { 1. },
            "acceptance": if drafted_total > 0 { accepted_total as f64 / drafted_total as f64 } else { 0. },
        }),
        "decode_passes": walls.len(),
        "decode_ms": { "p50": p50, "mean": mean, "min": sorted.first(), "max": sorted.last(), "p90": quantile(&sorted, 0.9) },
        // the tokens a second of the decode: the tokens after the prompt's own over the time of the passes that made them (a pass makes one token, or several with guesses)
        "tokens_per_second": tokens_per_second,
        "tokens_per_second_p50": if p50 > 0. { 1000. / p50 } else { 0. },
        "tokens_per_second_mean": if mean > 0. { 1000. / mean } else { 0. },
        "per_pass_ms": {
            "compute_mean": computes.iter().sum::<f64>() / passes,
            "exchange_mean": exchanges.iter().sum::<f64>() / passes,
            "embed": embed_us / passes / 1e3, "head": head_us / passes / 1e3, "argmax_exchange": argmax_us / passes / 1e3,
            "mamba": {"compute": kinds[0].0 / passes / 1e3, "exchange": kinds[0].1 / passes / 1e3},
            "moe": {"compute": kinds[1].0 / passes / 1e3, "exchange": kinds[1].1 / passes / 1e3},
            "attention": {"compute": kinds[2].0 / passes / 1e3, "exchange": kinds[2].1 / passes / 1e3},
        },
        "per_layer_us": per_layer.iter().enumerate().map(|(i, (c, e))| serde_json::json!([node.letter(i).to_string(), c / passes, e / passes])).collect::<Vec<_>>(),
        "links": exchange.link_counters().iter().map(|(p, s, d, r)| serde_json::json!({"partner": p, "sent": s, "delivered": d, "retransmitted": r})).collect::<Vec<_>>(),
        // what the node's links did during THIS scenario (every link summed): the datagrams sent, the ones delivered, the ones sent again, the copies received of messages already delivered, the acknowledgements sent alone
        "rto_min_us": s.rto_min_us, "min_datagrams": s.min_datagrams, "router_ahead": s.router_ahead, "pieces": s.pieces.unwrap_or(a.pieces), "window": window, "ack_every": ack_every, "stopped": stopped,
        "prefill_links": {
            "sent": links_prefill.sent - links_before.sent, "retransmitted": links_prefill.retransmitted - links_before.retransmitted,
            "duplicates": links_prefill.duplicates - links_before.duplicates, "acks_alone": links_prefill.acks_alone - links_before.acks_alone,
        },
        // the network card of the scenario (the run's when it names none): megabits a second (0: none), the MTU, the switch
        "link": serde_json::json!({"mbps": link_used.0, "mtu": link_used.1, "switch": link_used.2}),
        // the mean time of each phase of a layer of experts over the decode's layers, in microseconds, and how many layers were timed
        "moe_phases_us": serde_json::json!({
            "layers": moe_layers,
            "phases": MOE_PHASES.iter().zip(moe_ns).map(|(name, ns)| (name.to_string(), serde_json::json!(ns as f64 / moe_layers.max(1) as f64 / 1e3))).collect::<serde_json::Map<_, _>>(),
        }),
        // the same for the Mamba-2 layers (PERF-232): the norm, the input projection, the convolution, the recurrence, the gate, the output projection
        "mamba_phases_us": serde_json::json!({
            "layers": mamba_steps,
            "phases": MAMBA_PHASES.iter().zip(mamba_ns).map(|(name, ns)| (name.to_string(), serde_json::json!(ns as f64 / mamba_steps.max(1) as f64 / 1e3))).collect::<serde_json::Map<_, _>>(),
        }),
        "exchange_steps": steps,
        "links_delta": {
            "sent": links_after.sent - links_before.sent, "delivered": links_after.delivered - links_before.delivered,
            "retransmitted": links_after.retransmitted - links_before.retransmitted, "duplicates": links_after.duplicates - links_before.duplicates,
            "ahead": links_after.ahead - links_before.ahead, "rejected": links_after.rejected - links_before.rejected, "acks_alone": links_after.acks_alone - links_before.acks_alone,
        },
    }))
}

/// The rows a pass of a conversation reads at most: a long addition is read in passes of these (it bounds the memory and the size of a message).
const PASS_ROWS: usize = 1024;
/// The positions a conversation may reach (the attention caches grow with them: about 6 KB a position a node at the real widths).
const MOST_POSITIONS: usize = 262_144;
/// How often the first node says nothing to the ring while it waits for a request (far below the links' 10 s of patience).
const IDLE_EVERY: Duration = Duration::from_secs(1);

/// A request of a program to node 0 as a command of the ring, or why it is refused (before anything is handed to the ring).
fn parse_request(
    line: &str,
    talk: &Conversation,
    positions: usize,
    vocab: usize,
) -> std::result::Result<Command, String> {
    let item: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("not a JSON object: {e}"))?;
    let object = item.as_object().ok_or("a request is a JSON object")?;
    let ids = |key: &str, most: usize| -> std::result::Result<Vec<u32>, String> {
        let list = item[key]
            .as_array()
            .ok_or(format!("{key} is a list of token ids"))?;
        let ids: Option<Vec<u32>> = list
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|&v| (v as usize) < vocab)
                    .map(|v| v as u32)
            })
            .collect();
        ids.filter(|ids| ids.len() <= most)
            .ok_or(format!("{key} is at most {most} token ids below {vocab}"))
    };
    let only = |keys: &[&str]| -> std::result::Result<(), String> {
        object
            .keys()
            .all(|k| keys.contains(&k.as_str()))
            .then_some(())
            .ok_or(format!("the request takes only {keys:?}"))
    };
    let room = MOST_POSITIONS.saturating_sub(positions + 1);
    if object.contains_key("append") {
        only(&["append", "max_new", "stop"])?;
        let ids_new = ids("append", room)?;
        let max_new = item["max_new"]
            .as_u64()
            .filter(|&n| (1..=8192).contains(&n))
            .ok_or("max_new is 1 to 8192")? as usize;
        let stop = if object.contains_key("stop") {
            ids("stop", 8)?
        } else {
            Vec::new()
        };
        if ids_new.is_empty() && talk.pending().is_none() {
            return Err("nothing to write on from: the conversation is empty".into());
        }
        if ids_new.len() + max_new > room {
            return Err(format!(
                "the conversation would pass {MOST_POSITIONS} positions"
            ));
        }
        // this node writes the likeliest token only
        return Ok(Command::Reply {
            ids: ids_new,
            max_new,
            stop,
            choice: mesh_engine::choice::Choice::GREEDY,
        });
    }
    if object.contains_key("read") {
        only(&["read"])?;
        return Ok(Command::Read {
            ids: ids("read", room)?,
        });
    }
    if object.contains_key("back") {
        only(&["back"])?;
        let mark = item["back"]
            .as_u64()
            .filter(|&k| (k as usize) < talk.marks())
            .ok_or(format!("back takes a saved point below {}", talk.marks()))?;
        return Ok(Command::Back {
            mark: mark as usize,
        });
    }
    for (key, command) in [
        ("mark", Command::Mark),
        ("reset", Command::Reset),
        ("quit", Command::Quit),
    ] {
        if object.contains_key(key) {
            only(&[key])?;
            return Ok(command);
        }
    }
    Err("a request has one of append, read, mark, back, reset, quit".into())
}

/// One command on this node, the same on every node. `say` gets node 0's lines (a token as it is written, then what was done); it is a no-op elsewhere.
fn obey(
    command: &Command,
    talk: &mut Conversation,
    node: &mut RingNode,
    exchange: &mut UdpExchange,
    a: &Args,
    say: &mut dyn FnMut(serde_json::Value),
) -> mesh_engine::Result<()> {
    let started = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    match command {
        Command::Idle => {}
        Command::Read { ids } => {
            talk.read(node, ids, exchange, a.wire)?;
            say(serde_json::json!({"ok": true, "ms": ms(started), "positions": node.positions()}));
        }
        Command::Reply {
            ids, max_new, stop, ..
        } => {
            let mut first_ms = 0.;
            let done = talk.reply(node, ids, *max_new, stop, exchange, a.wire, &mut |token| {
                if first_ms == 0. {
                    first_ms = ms(started);
                }
                say(serde_json::json!({"token": token}));
            })?;
            say(
                serde_json::json!({"done": true, "tokens": done.tokens, "stopped": done.stopped, "first_ms": first_ms, "ms": ms(started), "positions": node.positions()}),
            );
        }
        Command::Mark => {
            let mark = talk.mark(node);
            say(serde_json::json!({"ok": true, "mark": mark, "positions": node.positions()}));
        }
        Command::Back { mark } => {
            talk.back(node, *mark)?;
            say(serde_json::json!({"ok": true, "positions": node.positions()}));
        }
        Command::Save { .. } | Command::Load { .. } => {
            say(serde_json::json!({"error": "this node does not save conversations"}))
        }
        Command::Switch { .. }
        | Command::Close { .. }
        | Command::Together { .. }
        | Command::Turn { .. }
        | Command::Step { .. } => {
            say(serde_json::json!({"error": "this node holds one conversation"}))
        }
        Command::Reset => {
            talk.reset(node);
            say(serde_json::json!({"ok": true, "positions": node.positions()}));
        }
        Command::Quit => say(serde_json::json!({"ok": true})),
    }
    Ok(())
}

/// The requests of one program after another: each line goes to the ring with a channel for its answers, which are written back as they come. A line that is not a request ends the connection (`ring_access`).
fn take_requests(
    listener: std::net::TcpListener,
    to_ring: std::sync::mpsc::Sender<(String, std::sync::mpsc::Sender<String>)>,
) {
    use std::io::Write;
    for stream in listener.incoming().flatten() {
        let _ = stream.set_nodelay(true);
        let Ok(mut writer) = stream.try_clone() else {
            continue;
        };
        let mut reader = std::io::BufReader::new(stream);
        loop {
            let line = match ring_access::next_request(&mut reader, ring_access::LONGEST_REQUEST) {
                ring_access::Request::Line(line) => line,
                ring_access::Request::End => break,
                ring_access::Request::Refused(why) => {
                    let _ = writeln!(writer, "{}", serde_json::json!({"error": why}))
                        .and_then(|()| writer.flush());
                    let _ = writer.shutdown(std::net::Shutdown::Both);
                    break;
                }
            };
            let (answer, answers) = std::sync::mpsc::channel();
            if to_ring.send((line, answer)).is_err() {
                return;
            }
            // the ring drops its end when the request is done; a program that has gone does not stop the ring
            for text in answers {
                let _ = writeln!(writer, "{text}").and_then(|()| writer.flush());
            }
        }
    }
}

/// The conversation of the ring: node 0 takes the requests and hands each to every node (`share_command`), every node obeys it on its share.
fn converse(
    a: &Args,
    address: &str,
    vocab: usize,
    node: &mut RingNode,
    exchange: &mut UdpExchange,
) -> Result<()> {
    let mut talk = Conversation::new(PASS_ROWS);
    node.reset();
    if a.me != 0 {
        loop {
            let command = share_command(a.me, a.nodes, None, exchange)
                .map_err(|e| exchange.describe_failure(a.me, e))?;
            if command == Command::Quit {
                return Ok(());
            }
            obey(&command, &mut talk, node, exchange, a, &mut |_| {})
                .map_err(|e| exchange.describe_failure(a.me, e))?;
        }
    }
    let listener = std::net::TcpListener::bind(address)?;
    println!("node 0: the conversation takes requests on {address} (not authenticated)");
    let (to_ring, requests) = std::sync::mpsc::channel();
    std::thread::spawn(move || take_requests(listener, to_ring));
    loop {
        let (line, answer) = match requests.recv_timeout(IDLE_EVERY) {
            Ok(request) => request,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                share_command(0, a.nodes, Some(&Command::Idle), exchange)
                    .map_err(|e| exchange.describe_failure(0, e))?;
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let mut say = |value: serde_json::Value| {
            let _ = answer.send(value.to_string());
        };
        let command = match parse_request(&line, &talk, node.positions(), vocab) {
            Ok(command) => command,
            Err(why) => {
                say(serde_json::json!({"error": why}));
                continue;
            }
        };
        share_command(0, a.nodes, Some(&command), exchange)
            .map_err(|e| exchange.describe_failure(0, e))?;
        obey(&command, &mut talk, node, exchange, a, &mut say)
            .map_err(|e| exchange.describe_failure(0, e))?;
        if command == Command::Quit {
            return Ok(());
        }
    }
}

fn run() -> Result<()> {
    let a = args()?;
    let t_start = Instant::now();
    if a.placement {
        match fast_core::pin_to_fastest_core(a.me)? {
            Some(cpu) => println!(
                "node {}: its thread is pinned to the fast core's CPU {cpu}",
                a.me
            ),
            None => println!("node {}: one class of core, nothing pinned", a.me),
        }
    }
    // the sockets first: a partner that is ready before this node must not meet a closed port
    let mut sockets = Vec::new();
    let mut step = 1;
    while step < a.nodes {
        let (partner, bit) = (a.me ^ step, step.trailing_zeros() as u16);
        let (mine, theirs) = if a.port_by_bit {
            (a.base_port + bit, a.base_port + bit)
        } else {
            (
                a.base_port + a.me as u16 * 8 + bit,
                a.base_port + partner as u16 * 8 + bit,
            )
        };
        let socket = std::net::UdpSocket::bind((a.bind.as_str(), mine))?;
        socket.connect((a.hosts[partner].as_str(), theirs))?;
        sockets.push((partner, socket));
        step <<= 1;
    }
    let t_load = Instant::now();
    let (cfg, mut node): (_, RingNode) = match (&a.model, &a.bundle) {
        (Some(dir), None) => {
            println!("node {}: reading the checkpoint {}", a.me, dir.display());
            let (cfg, mut nodes) = load_ring_nodes(dir, a.nodes, &[a.me], |i| {
                if i % 8 == 7 {
                    println!(
                        "node {}: layer {} read, {:.0} s",
                        a.me,
                        i + 1,
                        t_start.elapsed().as_secs_f64()
                    );
                }
            })?;
            (cfg, nodes.pop().ok_or("no node")?)
        }
        (None, Some(path)) => {
            println!("node {}: reading the bundle {}", a.me, path.display());
            let (cfg, node) = load_ring_bundle(path)?;
            if node.nodes() != a.nodes || node.me() != a.me {
                return Err(format!(
                    "the bundle is node {} of {}, not node {} of {}",
                    node.me(),
                    node.nodes(),
                    a.me,
                    a.nodes
                )
                .into());
            }
            (cfg, node)
        }
        _ => {
            return Err(
                "exactly one of --model (the checkpoint) and --bundle (this node's bundle)".into(),
            );
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_loaded = rss_mib();
    node.set_threads(a.dense, a.experts);
    node.set_head_threads(a.head);
    println!(
        "node {}: share read in {load_s:.0} s, {rss_loaded:.0} MiB resident",
        a.me
    );
    let mut exchange = UdpExchange::new(a.nodes);
    exchange.set_datagram_payload(a.datagram)?;
    exchange.set_min_datagrams(a.min_datagrams)?;
    exchange.set_pieces(a.pieces)?;
    // every link greets its partner and gets keys of its own; a partner not started yet is waited for
    for (partner, link) in greet_sockets(a.me, a.nodes, sockets, &a.secret, a.startup)? {
        exchange.set_link(partner, link.with_give_up(a.startup));
    }
    let (window_default, ack_default) = default_window(a.datagram);
    let (window, ack_every) = (
        a.window.unwrap_or(window_default),
        a.ack_every.unwrap_or(ack_default),
    );
    exchange.set_window(window)?;
    exchange.set_ack_every(ack_every);
    println!(
        "node {}: datagrams of up to {} bytes of payload, a window of {window} unacknowledged, an acknowledgement of its own every {ack_every} (0: never)",
        a.me, a.datagram
    );
    // the run's emulated network card, if it has one (every scenario that names none runs with it)
    if a.link.0 > 0 {
        if !exchange.set_link_limit(a.link.0, a.link.1, a.link.2)? {
            return Err("a link refused the network card".into());
        }
        println!(
            "node {}: network card emulated at {} Mbit/s, MTU {}, switch {}",
            a.me,
            a.link.0,
            a.link.1,
            if a.link.2 {
                "store-and-forward"
            } else {
                "none"
            }
        );
    }
    // the sockets were given the default busy polling when they were made; asking again says whether this system took it
    let busy_default = exchange.set_busy_poll(mesh_peer::udp_link::default_busy_poll_micros());
    println!(
        "node {}: busy polling of the link sockets {}",
        a.me,
        if busy_default {
            "on"
        } else {
            "not available here"
        }
    );
    let waited_s = barrier(a.me, a.nodes, &mut exchange, a.startup)?;
    println!(
        "node {}: the ring of {} is complete (waited {waited_s:.0} s)",
        a.me, a.nodes
    );

    if let Some(address) = &a.converse {
        if let Some(parts) = a.parts
            && node.integer_parts() != parts
        {
            let t = Instant::now();
            node = node.with_integer_stack(parts)?;
            println!(
                "node {}: the integer stack on the share in {:.0} s, {:.0} MiB resident",
                a.me,
                t.elapsed().as_secs_f64(),
                rss_mib()
            );
        }
        barrier(a.me, a.nodes, &mut exchange, Duration::from_secs(300))?;
        converse(&a, address, cfg.vocab, &mut node, &mut exchange)?;
        exchange.finish()?;
        println!("node {}: the conversation has ended", a.me);
        return Ok(());
    }

    let layers = cfg.pattern.len();
    let mut results: Vec<serde_json::Value> = Vec::new();
    let mut oracles: HashMap<String, Vec<u32>> = HashMap::new();
    let mut integer_s = 0_f64;
    // the document of the run so far: written after EVERY scenario (`partial` true) and at the end (false), so that a link that fails in the last scenario does not take the results of the others with it (2026-11-23: it did)
    let document = |results: &[serde_json::Value], integer_s: f64, partial: bool| {
        serde_json::json!({
            "node": a.me, "nodes": a.nodes, "threads": [a.dense, a.experts], "datagram_bytes": a.datagram, "partial": partial,
            "busy_poll_default": {"micros": mesh_peer::udp_link::default_busy_poll_micros(), "applied": busy_default}, "int_kernel": mesh_engine::intmat::IntKernel::best().describe(), "cpu_has_avx_vnni": std::arch::is_x86_feature_detected!("avxvnni"), "cpu_has_avx512_vnni": std::arch::is_x86_feature_detected!("avx512vnni"),
            "load_s": load_s, "integer_stack_s": integer_s, "waited_for_ring_s": waited_s,
            "rss_mib_loaded": rss_loaded, "rss_mib_end": rss_mib(),
            "scenarios": results,
            "wall_s": t_start.elapsed().as_secs_f64(),
        })
    };
    for s in &a.scenarios {
        // the integer stack is put on the share the first time a scenario asks for it (the nodes do it at their own pace: the barrier after it waits)
        if let Some(parts) = s.parts
            && node.integer_parts() != parts
        {
            let t = Instant::now();
            node = node.with_integer_stack(parts)?;
            integer_s += t.elapsed().as_secs_f64();
            println!(
                "node {}: the integer stack on the share in {:.0} s, {:.0} MiB resident",
                a.me,
                t.elapsed().as_secs_f64(),
                rss_mib()
            );
        }
        barrier(a.me, a.nodes, &mut exchange, Duration::from_secs(300))?;
        println!("node {}: scenario {}", a.me, s.name);
        let result = run_scenario(&a, s, &mut node, &mut exchange, layers, &oracles)?;
        oracles.insert(
            s.name.clone(),
            result["tokens"].as_array().map_or_else(Vec::new, |t| {
                t.iter()
                    .filter_map(|v| v.as_u64().map(|v| v as u32))
                    .collect()
            }),
        );
        println!(
            "node {}: {} {:.1} tokens a second (p50 pass {:.1} ms)",
            a.me,
            s.name,
            result["tokens_per_second"].as_f64().unwrap_or(0.),
            result["decode_ms"]["p50"].as_f64().unwrap_or(0.)
        );
        results.push(result);
        if let Some(path) = &a.out {
            // a file beside the result, renamed over it: a reader never sees half a document
            let partial_path = path.with_extension("partial");
            std::fs::write(
                &partial_path,
                serde_json::to_string_pretty(&document(&results, integer_s, true))?,
            )?;
            std::fs::rename(&partial_path, path)?;
        }
    }
    exchange.finish()?;
    let json = document(&results, integer_s, false);
    let text = serde_json::to_string_pretty(&json)?;
    println!("RESULT {}", serde_json::to_string(&json)?);
    if let Some(path) = &a.out {
        std::fs::write(path, text)?;
    }
    Ok(())
}
