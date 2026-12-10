//! THE SUPERVISOR OF ONE PC (`mesh_peer::supervisor`; roadmap R3.2). Start it on every PC with the folder of node files the PC has (it may be empty) and the ring's secret; it does the rest: finds the other PCs,
//! chooses the ring they can form, runs this PC's node of it (`qwen-ring-node`), forms it again when a PC goes or comes, and copies from the others the files this PC should hold.
//!
//! `qwen-ring-supervisor --files FOLDER --secret-file FILE [--converse 127.0.0.1:7000] [--local-key-file FILE | --no-local-key]`
//!
//! Or `qwen-ring-supervisor --config FILE`, the flags in a configuration (`qwen-ring-setup new-ring` and `join` make one, in this user's own folder; with no `--files` and no `--config` that one is read when it is there); flags
//! given as well win over it, and `--peer`s add to its own. A setting it does not know is refused. `qwen-ring-setup install` makes the supervisor start when its user logs in.
//!
//! `--files FOLDER`: the node files of a ring of 16 (`qwen36-ring-bundle --nodes 16`), those the PC has; the supervisor copies others there and keeps its own things in `FOLDER/supervisor` (its name, the list of PCs, the
//! last nodes' logs). `--secret-file FILE`: 64 hexadecimal digits, the same on every PC; without it only supervisors on this PC. `--converse ADDR` on the PC people ask from: a loopback address that stays the same while
//! rings come and go; it takes the node's conversation requests (`qwen-ring-node`) and `{"supervisor": "status"}`, from programs that offer the PC's key first (R1): 64 hexadecimal digits in `--local-key-file FILE`, made there if there is none
//! (default: this user's own folder, `ring_access::default_key_file`; the interface and the agent's launcher read it there; it never leaves the PC and is not the ring's secret); this PC's node takes requests with the same key. `--no-local-key`: any
//! program of this PC may ask (for trials).
//!
//! `--builder-key KEY` (64 hexadecimal digits: the public key of whoever builds this ring's node files, which `qwen-ring-setup new-ring` makes and every `join` takes): the node files are then held, given and copied only if they are what a list
//! signed by that builder says (`qwen-ring-setup sign` on the builder's PC makes the list, in `node-files.manifest` in the files' folder; the other PCs take it from one another by copy). Without it the seals alone (a file is believed as
//! it is first seen). With it and no list yet, no file is held.
//!
//! WHERE NODE 0 IS ON ANOTHER PC, a program asks it at this PC's `--converse` all the same: the supervisor passes the conversation to that PC's supervisor over TCP on `--port`, sealed with a key made from the
//! ring's secret (AES-256-GCM, both ends showing the secret first), and that one passes it to its node 0 with its own PC's key. `--guest`: this PC only asks (the coding agent's PC): it holds no files, takes no place in
//! a ring and copies nothing, until a program says `{"supervisor": "join"}` at its door (with the PC's key; `{"supervisor": "leave"}` makes it a guest again). The configuration file it was started with keeps the
//! choice (`"guest": true`); started with `--guest` on the command line it stays a guest at every start.
//!
//! THE OTHERS are found by broadcast on the local network. Where the network does not carry broadcasts: `--peer HOST[:PORT]`, on one PC at least, the address of another (it passes the others on).
//!
//! Further: `--port N` (47500; the supervisors', UDP between them and TCP for files), `--base-port N` (47000; the nodes' links, UDP, 256 numbers from it, as the deciding PC says), `--bind IP`, `--no-broadcast`, `--name NAME` (the PC's, as shown; its own name unless given),
//! `--node PROGRAM` (`qwen-ring-node` beside this program unless given), `--no-copy` (no file is copied to this PC), `--copy-limit MB` (the most a copy to this PC takes of the network, in millions of bytes a second;
//! without it, all there is while there is no ring, 25 while one runs), `--timing key=seconds,...` (lost, settle, adopt, form, idle, exclude, steady, roster, away, rescue, stuck; for trials),
//! and after `--` flags passed to this PC's node.
use mesh_peer::lines::Lines;
use mesh_peer::ring_access;
use mesh_peer::supervisor::decide::Timing;
use mesh_peer::supervisor::manifest;
use mesh_peer::supervisor::run::{Config, RING_NUMBERS, run};
use mesh_peer::supervisor::setup;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn timing(list: &str) -> Result<Timing> {
    let mut t = Timing::default();
    for entry in list.split(',') {
        let (key, seconds) = entry.split_once('=').ok_or("--timing is key=seconds,...")?;
        let value = Duration::from_secs_f64(
            seconds
                .parse::<f64>()
                .ok()
                .filter(|s| (0.0..=86_400.0).contains(s))
                .ok_or("--timing takes seconds")?,
        );
        *match key {
            "lost" => &mut t.lost,
            "settle" => &mut t.settle,
            "adopt" => &mut t.adopt,
            "form" => &mut t.form,
            "idle" => &mut t.idle,
            "exclude" => &mut t.exclude,
            "steady" => &mut t.steady,
            "roster" => &mut t.roster,
            "away" => &mut t.away,
            "rescue" => &mut t.rescue,
            "stuck" => &mut t.stuck,
            other => return Err(format!("--timing has no {other}").into()),
        } = value;
    }
    Ok(t)
}

/// The flags to read: what a configuration file stands for (the one given by `--config FILE`, or, when no `--files` is given, this user's own made by `qwen-ring-setup`, if there is one), then those of the command
/// line, which win; the flags for the node go last, after `--`. And the configuration file read, if any.
fn flags_to_read() -> Result<(Vec<String>, Option<PathBuf>)> {
    let given: Vec<String> = std::env::args().skip(1).collect();
    let split = given.iter().position(|a| a == "--").unwrap_or(given.len());
    let (own, after) = given.split_at(split);
    let (mut explicit, mut rest) = (None, Vec::new());
    let mut it = own.iter();
    while let Some(flag) = it.next() {
        if flag == "--config" {
            explicit = Some(PathBuf::from(it.next().ok_or("--config needs a value")?));
        } else {
            rest.push(flag.clone());
        }
    }
    let wanted = match explicit {
        Some(file) => Some(file),
        None if !rest.iter().any(|f| f == "--files") => setup::Paths::of_this_user()
            .ok()
            .map(|p| p.config)
            .filter(|c| c.is_file()),
        None => None,
    };
    let (mut flags, mut node) = (Vec::new(), Vec::new());
    if let Some(file) = &wanted {
        let text = std::fs::read_to_string(file)
            .map_err(|e| format!("--config {}: {e}", file.display()))?;
        (flags, node) =
            setup::config_args(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    }
    flags.extend(rest);
    node.extend(after.iter().skip(1).cloned());
    if !node.is_empty() {
        flags.push("--".to_string());
        flags.extend(node);
    }
    Ok((flags, wanted))
}

fn arguments() -> Result<Config> {
    let (mut files, mut secret_file, mut converse, mut peers, mut node) =
        (None, None, None, Vec::new(), None);
    let (mut local_key_file, mut local_key, mut guest) = (None::<PathBuf>, true, false);
    let (
        mut port,
        mut base_port,
        mut bind,
        mut broadcast,
        mut copy,
        mut name,
        mut times,
        mut node_args,
    ) = (
        47500_u16,
        47000_u16,
        None::<Ipv4Addr>,
        true,
        true,
        None,
        Timing::default(),
        Vec::new(),
    );
    let mut copy_limit = 0_u64;
    let mut builder = None::<[u8; 32]>;
    let (flags, config_file) = flags_to_read()?;
    let mut it = flags.into_iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--no-broadcast" => broadcast = false,
            "--no-copy" => copy = false,
            "--no-local-key" => local_key = false,
            "--guest" => guest = true,
            "--" => node_args = it.by_ref().collect(),
            _ => {
                let value = it.next().ok_or(format!("{flag} needs a value"))?;
                match flag.as_str() {
                    "--files" => files = Some(PathBuf::from(value)),
                    "--secret-file" => secret_file = Some(PathBuf::from(value)),
                    "--local-key-file" => local_key_file = Some(PathBuf::from(value)),
                    "--converse" => converse = Some(value),
                    "--builder-key" => builder = Some(manifest::parse_key(&value)?),
                    "--peer" => peers.push(value),
                    "--port" => port = value.parse()?,
                    "--base-port" => {
                        base_port = value
                            .parse::<u16>()
                            .ok()
                            .filter(|&n| n <= u16::MAX - 2 * RING_NUMBERS)
                            .ok_or("--base-port: 256 numbers from it are taken")?
                    }
                    "--bind" => bind = Some(value.parse()?),
                    "--name" => name = Some(value),
                    "--node" => node = Some(PathBuf::from(value)),
                    "--timing" => times = timing(&value)?,
                    "--copy-limit" => {
                        copy_limit = value
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| (1..=100_000).contains(&n))
                            .ok_or("--copy-limit takes millions of bytes a second, 1 or more")?
                            * 1_000_000
                    }
                    other => return Err(format!("unknown flag {other}").into()),
                }
            }
        }
    }
    let files: PathBuf = files.ok_or("--files FOLDER: the folder of this PC's node files (it may be empty); or a configuration made by `qwen-ring-setup new-ring` or `join`, which this program reads when it is given no --files")?;
    std::fs::create_dir_all(&files)?;
    let peers: Vec<SocketAddr> = peers
        .iter()
        .map(|p| {
            let with_port = if p.contains(':') {
                p.clone()
            } else {
                format!("{p}:{port}")
            };
            with_port
                .to_socket_addrs()?
                .find(SocketAddr::is_ipv4)
                .ok_or_else(|| format!("--peer {p}: no IPv4 address").into())
        })
        .collect::<Result<_>>()?;
    // without a secret nothing leaves this PC
    broadcast &= secret_file.is_some();
    let bind = bind.unwrap_or(if secret_file.is_some() {
        Ipv4Addr::UNSPECIFIED
    } else {
        Ipv4Addr::LOCALHOST
    });
    let mut reached: Vec<String> = peers.iter().map(|p| p.ip().to_string()).collect();
    reached.push(bind.to_string());
    let secret = ring_access::secret(None, secret_file.as_deref(), &reached)?;
    let converse = converse
        .map(|address| -> Result<SocketAddr> {
            let all: Vec<SocketAddr> = address.to_socket_addrs()?.collect();
            if all.is_empty() || !all.iter().all(|a| a.ip().is_loopback()) {
                return Err(
                    "--converse takes a loopback address: its requests come from this PC only"
                        .into(),
                );
            }
            Ok(all[0])
        })
        .transpose()?;
    let local_key = match (local_key, local_key_file) {
        (false, Some(_)) => return Err("--no-local-key and --local-key-file, not both".into()),
        (false, None) => None,
        (true, Some(file)) => Some(file),
        (true, None) => Some(ring_access::default_key_file().ok_or("no folder for the PC's key is known on this system: --local-key-file FILE (or --no-local-key)")?),
    };
    let node = match node {
        Some(node) => node,
        None => std::env::current_exe()?.with_file_name(if cfg!(windows) {
            "qwen-ring-node.exe"
        } else {
            "qwen-ring-node"
        }),
    };
    if !node.is_file() {
        return Err(format!(
            "the node program {} is not there (--node PROGRAM)",
            node.display()
        )
        .into());
    }
    let name = name
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .or_else(|| {
            std::fs::read_to_string("/etc/hostname")
                .ok()
                .map(|n| n.trim().to_string())
        })
        .unwrap_or_else(|| "a PC".into());
    Ok(Config {
        files,
        secret,
        secret_file,
        bind,
        port,
        peers: peers
            .into_iter()
            .filter(|p| !matches!(p.ip(), IpAddr::V4(ip) if ip.is_unspecified()))
            .collect(),
        broadcast,
        converse,
        local_key,
        builder,
        node,
        node_args,
        base_port,
        name,
        copy,
        copy_limit,
        timing: times,
        guest,
        config_file,
    })
}

fn main() {
    // what the supervisor says goes out through a thread of its own: it never waits for its log (PERF-350)
    let lines = match Lines::new(std::io::stdout(), std::io::stderr()) {
        Ok(lines) => Arc::new(lines),
        Err(e) => {
            eprintln!("qwen-ring-supervisor: {e}");
            std::process::exit(1);
        }
    };
    let began = Instant::now();
    let said = lines.clone();
    let done = arguments().and_then(|config| {
        Ok(run(
            config,
            Arc::new(move |line| {
                said.out(format!("{:8.1} s  {line}", began.elapsed().as_secs_f64()))
            }),
        )?)
    });
    if let Err(e) = done {
        lines.err(format!("qwen-ring-supervisor: {e}"));
        lines.flush(Duration::from_secs(10));
        std::process::exit(1);
    }
}
