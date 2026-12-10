//! The supervisor of one PC at work. One thread hears and answers the others and keeps the picture; it never waits for the disk (PERF-350: this system can hold a write for minutes). The folder is looked at, the
//! node program run and watched, and files copied, each on a thread of its own.
use super::copy::{self, Progress, Taken, Wanted};
use super::decide::{self, Absent, Advance, Decider, Peer, Timing, model_of};
use super::door::{self, Door};
use super::files::{self, Holding, Model};
use super::manifest;
use super::plan::{self, FILES, Id, Pc};
use super::seal::{self, Manner, Seals, Signed};
use super::setup;
use super::talk;
use super::wire::{self, Beat, Copying, Key, Known, Last, NodeState, Phase, Plan};
use crate::node_status::{Activity, Node, NodeStats};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Seek, SeekFrom};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const BEAT_EVERY: Duration = Duration::from_secs(1);
/// A turn of the supervisor's thread longer than this is said.
const HELD: Duration = Duration::from_secs(2);
const LOOK_EVERY: Duration = Duration::from_secs(2);
/// How often a PC that holds the signed list of the files asks another for a newer one.
const LIST_EVERY: Duration = Duration::from_secs(30);

/// How long a PC whose file was refused `strikes` times before is not asked for it again: 10 s, 20 s, 40 s, ... up to 10 minutes (the whole file, some 200 MB of the real model's, is moved at every try).
fn copy_retry_after(strikes: u32) -> Duration {
    Duration::from_secs((10u64 << strikes.min(6)).min(600))
}
const WRITE_LIST_EVERY: Duration = Duration::from_secs(10);
/// A PC not heard for this long is struck from the list, and the files are dealt without it.
const FORGET_S: u64 = 7 * 24 * 3600;
/// What copies may take of the network while a ring runs, bytes a second (without a ring, all it gives).
const COPY_BESIDE_A_RING: u64 = 25_000_000;
/// Files are on their way while something more of them arrived somewhere within this long.
const ARRIVING: Duration = Duration::from_secs(10);
/// The node logs kept.
const LOGS: usize = 8;
/// The network numbers a ring's links may take, from its base; each ring takes the other half of twice as many than the one before.
pub const RING_NUMBERS: u16 = 128;
/// The conversation numbers of node 0 the programs of one PC ask with: a block of these from `talk * CONVERSATIONS_A_PC` (the node takes numbers below 2^20), so that two PCs' programs never take the same conversation.
pub const CONVERSATIONS_A_PC: u32 = 8;
const TALK_BLOCKS: u32 = (1 << 20) / CONVERSATIONS_A_PC - 1;
/// The conversations a node started here holds at once unless its flags say (`--conversations`): enough for the programs of 16 PCs of 4 at once each. Each held conversation keeps its caches in the node's memory.
const CONVERSATIONS_HELD: &str = "64";

pub struct Config {
    /// The folder of node files; the supervisor keeps its own things in `supervisor` in it.
    pub files: PathBuf,
    pub secret: [u8; 32],
    /// Passed to the nodes; none for a ring on this PC alone.
    pub secret_file: Option<PathBuf>,
    pub bind: Ipv4Addr,
    pub port: u16,
    /// Supervisors to speak to besides those found by broadcast.
    pub peers: Vec<SocketAddr>,
    pub broadcast: bool,
    /// Where programs on this PC ask the ring (loopback), if people ask from this PC.
    pub converse: Option<SocketAddr>,
    /// The file of the PC's key (`ring_access::local_key`): the door takes requests only from programs that offer it first, and this PC's node is started with the same file, so that its own port takes them from nobody else.
    /// None: any program of this PC may ask both.
    pub local_key: Option<PathBuf>,
    /// The public key of whoever builds this ring's node files. Given: no file is held, given or copied unless it is what a list signed by that builder says (`manifest`), the list being taken from the other PCs when this PC has none. None: the seals alone (trust on first use).
    pub builder: Option<[u8; 32]>,
    pub node: PathBuf,
    pub node_args: Vec<String>,
    pub base_port: u16,
    pub name: String,
    /// Whether files this PC should hold are copied from the others, and the most a copy to this PC takes of the network, bytes a second (0: no limit of its own).
    pub copy: bool,
    pub copy_limit: u64,
    pub timing: Timing,
    /// This PC only asks, at the start (`--guest`): it says it holds no files, takes no place in a ring and copies nothing, until a program at its door says `{"supervisor": "join"}`.
    pub guest: bool,
    /// The configuration file it was started with, where a change of `guest` is kept (none: the change lasts until it stops).
    pub config_file: Option<PathBuf>,
}

pub type Say = Arc<dyn Fn(String) + Send + Sync>;

/// What the thread that runs the node is asked: the plan in force, this PC's place in it, and the addresses of its members once all are known.
#[derive(Clone, Default, PartialEq)]
struct Order {
    plan: Plan,
    place: Option<usize>,
    hosts: Option<Vec<IpAddr>>,
}

/// What the copying thread is asked.
#[derive(Clone, Default)]
struct Wants {
    missing: u16,
    model: Option<Model>,
    sources: Vec<(u16, SocketAddr)>,
    beside_a_ring: bool,
    /// What is missing is what makes a ring soonest where there is none: a copy of anything else is broken off.
    urgent: bool,
    /// This PC only asks now: a copy under way is broken off.
    guest: bool,
}

#[derive(Default)]
struct Shared {
    holding: Holding,
    /// The model whose files count where the folder holds several.
    prefer: Option<Model>,
    looked: bool,
    order: Order,
    node: NodeState,
    /// Node 0's own address, while the node here is node 0 and takes requests.
    node_door: Option<SocketAddr>,
    wants: Wants,
    copying: Option<usize>,
    progress: Arc<Progress>,
    list: Option<String>,
    /// The supervisors heard, where they give files (and the signed list of them).
    list_from: Vec<SocketAddr>,
}

type Together = Arc<Mutex<Shared>>;

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn random() -> io::Result<u64> {
    getrandom::u64().map_err(|e| io::Error::other(e.to_string()))
}

/// This PC's name among the supervisors: made at the first start, kept in the folder.
fn identity(own: &Path) -> io::Result<Id> {
    let path = own.join("id");
    if let Some(id) = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| u64::from_str_radix(t.trim(), 16).ok())
    {
        return Ok(id);
    }
    let id = random()?;
    std::fs::write(path, format!("{id:016x}\n"))?;
    Ok(id)
}

/// A PC of the list.
#[derive(Clone, Debug, PartialEq)]
struct Listed {
    held: u16,
    wanted: u16,
    front: bool,
    /// It only asks: no files are dealt to it.
    guest: bool,
    heard_s: u64,
    name: String,
}

fn read_list(text: &str) -> BTreeMap<Id, Listed> {
    let Ok(Value::Array(entries)) = serde_json::from_str(text) else {
        return BTreeMap::new();
    };
    entries
        .iter()
        .filter_map(|e| {
            let id = u64::from_str_radix(e["id"].as_str()?, 16).ok()?;
            let listed = Listed {
                held: u16::try_from(e["held"].as_u64()?).ok()?,
                wanted: u16::try_from(e["wanted"].as_u64()?).ok()?,
                front: e["front"].as_bool()?,
                // a list written before there were guests has none
                guest: e["guest"].as_bool().unwrap_or(false),
                heard_s: e["heard"].as_u64()?,
                name: e["name"].as_str()?.to_string(),
            };
            Some((id, listed))
        })
        .collect()
}

/// What the deciding says, with the PCs' names in place of their numbers.
fn named(said: &str, list: &BTreeMap<Id, Listed>) -> String {
    list.iter()
        .filter(|(_, l)| !l.name.is_empty())
        .fold(said.to_string(), |said, (id, l)| {
            said.replace(&format!("{id:016x}"), &l.name)
        })
}

fn write_list(list: &BTreeMap<Id, Listed>) -> String {
    Value::Array(list.iter().map(|(id, l)| json!({"id": format!("{id:016x}"), "held": l.held, "wanted": l.wanted, "front": l.front, "guest": l.guest, "heard": l.heard_s, "name": l.name})).collect()).to_string()
}

/// The block of conversation numbers of this PC's programs (`CONVERSATIONS_A_PC`): chosen at random once and kept in the folder; chosen again when another PC is found to have the same.
fn talk_block(own: &Path, taken: &BTreeSet<u32>) -> io::Result<u32> {
    let path = own.join("talk");
    if let Some(block) = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| t.trim().parse::<u32>().ok())
        .filter(|b| (1..=TALK_BLOCKS).contains(b) && !taken.contains(b))
    {
        return Ok(block);
    }
    let block = loop {
        let block = 1 + (random()? % u64::from(TALK_BLOCKS)) as u32;
        if !taken.contains(&block) {
            break block;
        }
    };
    std::fs::write(&path, format!("{block}\n"))?;
    Ok(block)
}

fn look_at_the_folder(folder: PathBuf, own: PathBuf, together: Together, seals: Arc<Seals>) {
    let mut written = Instant::now();
    loop {
        let prefer = together.lock().expect("shared").prefer;
        let mut holding = files::scan(&folder, prefer);
        // a file counts as held once it is found sound (`seal`): the others are being read, or are not what their seals say
        let sound = seals.sound_mask(&folder);
        for file in files_of(holding.mask & !sound) {
            holding.unused.push(format!(
                "{}: not held yet, its contents are not yet found to be what its seal says",
                files::name(file)
            ));
            holding.bytes[file] = 0;
        }
        holding.mask &= sound;
        let list = {
            let mut shared = together.lock().expect("shared");
            shared.holding = holding;
            shared.looked = true;
            if written.elapsed() >= WRITE_LIST_EVERY {
                shared.list.take()
            } else {
                None
            }
        };
        if let Some(text) = list {
            let part = own.join("known.json.part");
            if std::fs::write(&part, text).is_ok() {
                let _ = std::fs::rename(part, own.join("known.json"));
            }
            written = Instant::now();
        }
        std::thread::sleep(LOOK_EVERY);
    }
}

/// Reads the node files through to find them sound (`seal`): what has no seal is sealed, what is not what its seal says is set aside, and every file is read again about once a day, slowly, at a moment when the ring is
/// not at work for a request (the ring's computing is the limit of its speed, and what a reading beside it would cost has not been measured) or, on the file's last day, whatever the ring is doing. Whether the ring is at
/// work is read from the count of messages its node says it has sent (`node_status::Activity`): the node says it every 5 s, so a request that begins during a reading is noticed within about that time.
fn check_the_files(
    folder: PathBuf,
    builder: Option<[u8; 32]>,
    together: Together,
    seals: Arc<Seals>,
    say: Say,
) {
    let activity = RefCell::new(Activity::new());
    let at_work = || {
        let node = {
            let shared = together.lock().expect("shared");
            match shared.node.phase {
                Phase::Loading | Phase::Joining => Node::Starting,
                Phase::Ready => Node::Ready(shared.node.stats),
                Phase::Idle | Phase::Ended | Phase::CannotLoad => Node::Absent,
            }
        };
        activity.borrow_mut().at_work(node, Instant::now())
    };
    // what was last said of the signed list, so that it is said again only when it changes
    let mut said_of_the_list = String::new();
    loop {
        let list = builder.as_ref().map(|key| manifest::read(&folder, key));
        let (signed, now) = match &list {
            None => (Signed::Off, String::new()),
            Some(Ok(Some(list))) => (Signed::List(list), format!("the signed list of the node files made at {} is in force: a file is held only if it is what it says", list.made)),
            Some(Ok(None)) => (Signed::Missing, "no list of the node files signed by this ring's builder is here: no file is held until one comes (from another PC, or `qwen-ring-setup sign` on the PC that built them)".to_string()),
            Some(Err(why)) => (Signed::Missing, format!("{why}: no file is held until a list signed by this ring's builder comes")),
        };
        if now != said_of_the_list {
            if !now.is_empty() {
                say(now.clone());
            }
            said_of_the_list = now;
        }
        let manner = Manner {
            signed,
            scrub_every: Some(seal::SCRUB_EVERY),
            quiet_from: seal::SCRUB_QUIET_FROM,
            wait: &at_work,
            rate: seal::SCRUB_RATE,
        };
        for line in seal::check_files(&folder, &seals, &manner).said {
            say(line);
        }
        // the node's count is followed between two readings too: a reading that begins must know what the ring was doing just before
        at_work();
        std::thread::sleep(LOOK_EVERY);
    }
}

/// Keeps the signed list of the node files here, and up to date. While there is none every PC heard is asked for one, and a list that is not signed by this ring's builder is refused and said (once); once there is one, a PC at a time is asked now and
/// then, and a list made later replaces it. The list spreads from the builder's PC by copy, as the files do; whoever gives it, it is the builder's or it is not kept.
fn keep_the_list(folder: PathBuf, builder: [u8; 32], key: Key, together: Together, say: Say) {
    let mut turn = random().unwrap_or(0) as usize;
    let mut refused: BTreeSet<(SocketAddr, String)> = BTreeSet::new();
    loop {
        let peers = together.lock().expect("shared").list_from.clone();
        let have = manifest::read(&folder, &builder)
            .ok()
            .flatten()
            .map(|list| list.made);
        turn = turn.wrapping_add(1);
        let ask: Vec<SocketAddr> = if have.is_none() {
            peers
        } else {
            peers
                .get(turn % peers.len().max(1))
                .copied()
                .into_iter()
                .collect()
        };
        for from in ask {
            // a PC that has none, or did not answer, is passed over: the others are asked
            let Ok(Some(text)) = copy::take_list(from, &key) else {
                continue;
            };
            match manifest::verify(&text, &builder) {
                Ok(list)
                    if manifest::read(&folder, &builder)
                        .ok()
                        .flatten()
                        .is_none_or(|own| own.made < list.made) =>
                {
                    match manifest::keep(&folder, &text) {
                        Ok(()) => say(format!(
                            "took the signed list of the node files made at {} from {from}",
                            list.made
                        )),
                        Err(e) => say(format!(
                            "could not keep the signed list of the node files: {e}"
                        )),
                    }
                }
                Ok(_) => {}
                Err(why) => {
                    if refused.insert((from, why.clone())) {
                        say(format!(
                            "the list of the node files that {from} gave is refused: {why}"
                        ));
                    }
                }
            }
        }
        std::thread::sleep(if have.is_none() {
            LOOK_EVERY
        } else {
            LIST_EVERY
        });
    }
}

/// The node program running, and how far its log was read.
struct Running {
    child: Child,
    log: PathBuf,
    read: u64,
    left: String,
    place: usize,
    door: SocketAddr,
}

fn free_port() -> io::Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

fn start_node(
    c: &Config,
    own: &Path,
    order: &Order,
    place: usize,
    hosts: &[IpAddr],
) -> io::Result<Running> {
    // the earlier logs, but the last few, are removed
    let mut logs: Vec<(u64, PathBuf)> = std::fs::read_dir(own)?
        .flatten()
        .filter_map(|e| {
            Some((
                e.file_name()
                    .to_str()?
                    .strip_prefix("node-")?
                    .strip_suffix(".log")?
                    .parse()
                    .ok()?,
                e.path(),
            ))
        })
        .collect();
    logs.sort();
    for (_, old) in logs.iter().take(logs.len().saturating_sub(LOGS - 1)) {
        let _ = std::fs::remove_file(old);
    }
    let path = own.join(format!("node-{}.log", order.plan.epoch));
    let log = std::fs::File::create(&path)?;
    let door = SocketAddr::from((Ipv4Addr::LOCALHOST, free_port()?));
    let here = hosts
        .iter()
        .enumerate()
        .all(|(i, host)| i == place || host.is_loopback());
    let mut command = Command::new(&c.node);
    command
        .arg("--bundle")
        .arg(&c.files)
        .args([
            "--nodes",
            &hosts.len().to_string(),
            "--me",
            &place.to_string(),
        ])
        .args([
            "--hosts",
            &hosts
                .iter()
                .enumerate()
                .map(|(i, h)| {
                    if i == place {
                        "127.0.0.1".to_string()
                    } else {
                        h.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(","),
        ])
        .args([
            "--base-port",
            &order.plan.base_port.to_string(),
            "--converse",
            &door.to_string(),
            "--end-with-stdin",
        ])
        .args([
            "--startup-secs",
            &c.timing.form.as_secs().max(1).to_string(),
        ]);
    if here {
        command.args(["--bind", "127.0.0.1"]);
    }
    if let Some(file) = &c.secret_file {
        command.arg("--secret-file").arg(file);
    }
    if let Some(file) = &c.local_key {
        command.arg("--converse-key-file").arg(file);
    }
    // where this PC's node keeps the conversations the interface asks it to save (sealed with the ring's secret); nothing is written there unless one is asked for. The same folder for every ring this PC is in: a save belongs to
    // one place of one size and is found again by a later ring of the same
    if !c.node_args.iter().any(|a| a == "--state-dir") {
        command.arg("--state-dir").arg(own.join("saves"));
    }
    // node 0 holds the conversations of the programs of every PC, each PC's with numbers of its own (`talk_block`)
    if !c.node_args.iter().any(|a| a == "--conversations") {
        command.args(["--conversations", CONVERSATIONS_HELD]);
    }
    // the node's standard input stays open as long as this program holds it: when this program ends, however it ends, the node ends
    let child = command
        .args(&c.node_args)
        .stdin(Stdio::piped())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    Ok(Running {
        child,
        log: path,
        read: 0,
        left: String::new(),
        place,
        door,
    })
}

/// The new lines of a log since the last look.
fn new_lines(running: &mut Running) -> Vec<String> {
    let mut bytes = Vec::new();
    if let Ok(mut file) = std::fs::File::open(&running.log)
        && file.seek(SeekFrom::Start(running.read)).is_ok()
        && file.read_to_end(&mut bytes).is_ok()
    {
        running.read += bytes.len() as u64;
    }
    running.left.push_str(&String::from_utf8_lossy(&bytes));
    let mut lines = Vec::new();
    while let Some(end) = running.left.find('\n') {
        lines.push(
            running
                .left
                .drain(..=end)
                .collect::<String>()
                .trim_end()
                .to_string(),
        );
    }
    lines
}

/// What a line of a node's log says of how far it is.
fn reached(line: &str) -> Option<Phase> {
    if line.contains(": share ready in ") {
        Some(Phase::Joining)
    } else if line.contains("the ring of ") && line.contains(" is complete") {
        Some(Phase::Ready)
    } else {
        None
    }
}

fn run_the_node(c: Arc<Config>, own: PathBuf, together: Together, say: Say) {
    let mut applied = Plan::default();
    let mut running: Option<Running> = None;
    let mut to_start = false;
    let mut last_line = String::new();
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let order = together.lock().expect("shared").order.clone();
        if order.plan != applied {
            if let Some(mut old) = running.take() {
                let _ = old.child.kill();
                let _ = old.child.wait();
            }
            applied = order.plan.clone();
            to_start = order.place.is_some();
            let mut shared = together.lock().expect("shared");
            // this PC has taken its place only once its node runs: a ring whose members' addresses it never learns is given up as one it did not take its place in
            shared.node = NodeState {
                stats: None,
                epoch: applied.epoch,
                phase: Phase::Idle,
                why: String::new(),
            };
            shared.node_door = None;
        }
        // this PC left the ring in force (it only asks now): its node ends, and the ring is formed again without it
        if order.place.is_none() && (running.is_some() || to_start) {
            if let Some(mut old) = running.take() {
                let _ = old.child.kill();
                let _ = old.child.wait();
            }
            to_start = false;
            let mut shared = together.lock().expect("shared");
            shared.node = NodeState {
                stats: None,
                epoch: applied.epoch,
                phase: Phase::Ended,
                why: "this PC left the ring".into(),
            };
            shared.node_door = None;
            say(format!(
                "ring {}: this PC left the ring; its node is stopped",
                applied.epoch
            ));
        }
        if to_start && let (Some(place), Some(hosts)) = (order.place, &order.hosts) {
            to_start = false;
            last_line.clear();
            match start_node(&c, &own, &order, place, hosts) {
                Ok(node) => {
                    say(format!(
                        "ring {}: node {place} of {} started",
                        applied.epoch,
                        hosts.len()
                    ));
                    together.lock().expect("shared").node.phase = Phase::Loading;
                    running = Some(node);
                }
                Err(e) => {
                    say(format!(
                        "ring {}: the node program did not start: {e}",
                        applied.epoch
                    ));
                    together.lock().expect("shared").node = NodeState {
                        stats: None,
                        epoch: applied.epoch,
                        phase: Phase::CannotLoad,
                        why: format!("the node program did not start: {e}"),
                    };
                }
            }
        }
        let Some(node) = running.as_mut() else {
            continue;
        };
        let ended = node.child.try_wait().ok().flatten();
        for line in new_lines(node) {
            // a status line (every few seconds) is not what the node last said of why it ended
            let status = NodeStats::parse(&line);
            if status.is_none()
                && !line.trim().is_empty()
                && (!last_line.contains("qwen-ring-node:") || line.contains("qwen-ring-node:"))
            {
                last_line.clone_from(&line);
            }
            let mut shared = together.lock().expect("shared");
            if let Some(phase) = reached(&line) {
                shared.node.phase = phase;
                say(format!(
                    "ring {}: this node is {}",
                    applied.epoch,
                    phase.word()
                ));
            }
            // what the node says of itself every few seconds (`node_status`)
            if status.is_some() {
                shared.node.stats = status;
            }
            if node.place == 0 && line.contains("takes requests") {
                shared.node_door = Some(node.door);
            }
        }
        if let Some(status) = ended {
            let mut shared = together.lock().expect("shared");
            shared.node.phase = if shared.node.phase == Phase::Loading {
                Phase::CannotLoad
            } else {
                Phase::Ended
            };
            shared.node.why = last_line.chars().take(200).collect();
            // a node that has ended holds no memory and sends nothing
            shared.node.stats = None;
            shared.node_door = None;
            say(format!(
                "ring {}: this node ended ({status}): {}",
                applied.epoch, shared.node.why
            ));
            running = None;
        }
    }
}

/// The lower of two limits, where 0 is none.
fn lower(one: u64, other: u64) -> u64 {
    match (one, other) {
        (0, other) => other,
        (one, 0) => one,
        (one, other) => one.min(other),
    }
}

fn copy_what_is_missing(
    folder: PathBuf,
    builder: Option<[u8; 32]>,
    key: Key,
    seals: Arc<Seals>,
    limit: u64,
    together: Together,
    say: Say,
) {
    let progress = together.lock().expect("shared").progress.clone();
    // who is not asked for which file again before when
    let mut failed: BTreeMap<(SocketAddr, usize), Instant> = BTreeMap::new();
    // how many times running that PC has given a file that was refused (what it sent is not what the seal or the signed list says): it is asked again after 10 s, 20 s, 40 s... up to 10 minutes, for the whole file is moved at every try
    let mut refused: BTreeMap<(SocketAddr, usize), u32> = BTreeMap::new();
    let mut turn = random().unwrap_or(0) as usize;
    loop {
        std::thread::sleep(Duration::from_millis(500));
        // with a builder, nothing is copied until there is the list that says what the files are (it is asked for by its own thread)
        let list = match builder {
            None => None,
            Some(key) => match manifest::read(&folder, &key) {
                Ok(Some(list)) => Some(list),
                _ => continue,
            },
        };
        let wants = together.lock().expect("shared").wants.clone();
        failed.retain(|_, until| *until > Instant::now());
        turn = turn.wrapping_add(1);
        let next = (0..FILES)
            .filter(|&f| wants.missing & 1 << f != 0)
            .find_map(|file| {
                let holders: Vec<SocketAddr> = wants
                    .sources
                    .iter()
                    .filter(|&&(held, at)| {
                        held & 1 << file != 0 && !failed.contains_key(&(at, file))
                    })
                    .map(|&(_, at)| at)
                    .collect();
                (!holders.is_empty()).then(|| (file, holders[turn % holders.len()]))
            });
        let Some((file, from)) = next else { continue };
        let began = Instant::now();
        let watch = together.clone();
        let rate = move || {
            let s = watch.lock().expect("shared");
            (!s.wants.guest && (!s.wants.urgent || s.wants.missing & 1 << file != 0)).then(|| {
                lower(
                    limit,
                    if s.wants.beside_a_ring {
                        COPY_BESIDE_A_RING
                    } else {
                        0
                    },
                )
            })
        };
        let begun = || {
            together.lock().expect("shared").copying = Some(file);
            say(format!("copying {} from {from}", files::name(file)));
        };
        match copy::take(
            &Wanted {
                from,
                folder: &folder,
                key: &key,
                seals: &seals,
                file,
                model: wants.model,
                signed: list.as_ref().map(|list| list.entry(file)),
            },
            rate,
            &progress,
            begun,
        ) {
            Ok(Taken::Arrived(_)) => {
                refused.remove(&(from, file));
                say(format!(
                    "copied {} ({} MB in {:.0} s)",
                    files::name(file),
                    progress.of.load(Ordering::Relaxed) / 1_000_000,
                    began.elapsed().as_secs_f64()
                ));
            }
            Ok(Taken::Left) => say(format!(
                "{} broken off: other files are needed first",
                files::name(file)
            )),
            Ok(Taken::Busy) => {
                failed.insert((from, file), Instant::now() + Duration::from_secs(3));
                continue; // it is giving to others
            }
            Err(e) => {
                let wait = if e.kind() == io::ErrorKind::InvalidData {
                    // refused: what that PC sends is not what it should be; it will send the same again, so it is asked less and less often
                    let strikes = refused.entry((from, file)).or_insert(0);
                    let wait = copy_retry_after(*strikes);
                    *strikes = strikes.saturating_add(1);
                    wait
                } else {
                    Duration::from_secs(10)
                };
                say(format!(
                    "{} not copied from {from}: {e}{}",
                    files::name(file),
                    if wait > Duration::from_secs(10) {
                        format!(" (not asked again for {} s)", wait.as_secs())
                    } else {
                        String::new()
                    }
                ));
                failed.insert((from, file), Instant::now() + wait);
            }
        }
        // the folder is looked at again before the next one is chosen
        together.lock().expect("shared").copying = None;
        std::thread::sleep(LOOK_EVERY + Duration::from_millis(500));
    }
}

struct Heard {
    beat: Beat,
    from: SocketAddr,
    at: Instant,
}

fn files_of(mask: u16) -> Vec<usize> {
    (0..FILES).filter(|&f| mask & 1 << f != 0).collect()
}

/// Why there is no ring when no PC there holds some files: which, and which PCs known to hold them are not there.
fn lacking(gone: u16, list: &BTreeMap<Id, Listed>, peers: &[Peer]) -> String {
    let files = files_of(gone)
        .into_iter()
        .map(files::name)
        .collect::<Vec<_>>()
        .join(", ");
    let owners: Vec<&str> = list
        .iter()
        .filter(|&(&i, l)| {
            l.held & gone != 0 && !l.name.is_empty() && !peers.iter().any(|p| p.id == i)
        })
        .map(|(_, l)| l.name.as_str())
        .collect();
    if owners.is_empty() {
        format!(
            "no PC that is on has {files}, and no PC known has them: put them in the folder of one"
        )
    } else {
        format!(
            "no PC that is on has {files}; turn on a PC that has them: {}",
            owners.join(", ")
        )
    }
}

/// What answers `{"supervisor": "join"}` and `{"supervisor": "leave"}` at the door: this PC takes a place in rings from now on, or only asks. Joining wants room for a pair of the node files where they go. The choice is
/// kept in the configuration file, where there is one.
fn join_or_leave(
    guest: Arc<AtomicBool>,
    config_file: Option<PathBuf>,
    folder: PathBuf,
    say: Say,
) -> door::Admin {
    Arc::new(move |word: &str| {
        let to_guest = match word {
            "join" => false,
            "leave" => true,
            _ => {
                return json!({"error": format!("this supervisor takes \"status\", \"join\" or \"leave\", not \"{word}\"")});
            }
        };
        if !to_guest
            && guest.load(Ordering::SeqCst)
            && let Some(free) = setup::free_bytes(&folder).filter(|&free| free < setup::PAIR_BYTES)
        {
            return json!({"error": format!("this PC has {:.0} GB free where the node files go; a place in the ring takes about {:.0} GB", free as f64 / 1e9, setup::PAIR_BYTES as f64 / 1e9)});
        }
        let changed = guest.swap(to_guest, Ordering::SeqCst) != to_guest;
        let kept = config_file.as_deref().map_or_else(|| Err("started without a configuration file: the choice lasts until the supervisor stops".to_string()), |file| setup::set_guest(file, to_guest));
        if changed {
            say(if to_guest {
                "this PC leaves the ring: from now on it only asks".to_string()
            } else {
                "this PC joins the ring: it is dealt files and takes a place when a ring is formed"
                    .to_string()
            });
        }
        if let Err(why) = &kept {
            say(format!("the choice is not kept for the next start: {why}"));
        }
        json!({"supervisor": word, "guest": to_guest, "changed": changed, "kept": kept.is_ok(), "why": kept.err()})
    })
}

/// Runs the supervisor of this PC. Returns only if it cannot begin.
pub fn run(c: Config, say: Say) -> io::Result<()> {
    let own = c.files.join("supervisor");
    crate::ring_access::private_folder(&own)?;
    let id = identity(&own)?;
    let start = random()?;
    let mut talk_at = talk_block(&own, &BTreeSet::new())?;
    let (beats, copies, talks) = (
        Key::new(&c.secret, "beats"),
        Key::new(&c.secret, "copies"),
        Key::new(&c.secret, "talk"),
    );
    // whether this PC only asks now: changed at its door (`join`, `leave`), read at every turn
    let guest = Arc::new(AtomicBool::new(c.guest));
    let socket = UdpSocket::bind((c.bind, c.port)).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "the supervisors' port {}: {e} (is a supervisor running already?)",
                c.port
            ),
        )
    })?;
    socket.set_broadcast(c.broadcast)?;
    socket.set_read_timeout(Some(Duration::from_millis(100)))?;
    // files are asked for over TCP on the same number: one number for the administrator to let through
    let giving = TcpListener::bind((c.bind, c.port)).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("the supervisors' port {} for files: {e}", c.port),
        )
    })?;
    let mut list = read_list(&std::fs::read_to_string(own.join("known.json")).unwrap_or_default());
    let together: Together = Arc::default();
    // made before any node starts: the nodes read it too, and a program that asks finds it
    let key = c
        .local_key
        .as_deref()
        .map(|file| {
            crate::ring_access::local_key(file).map_err(|e| {
                io::Error::new(e.kind(), format!("the PC's key {}: {e}", file.display()))
            })
        })
        .transpose()?;
    let door = c.converse.map(|at| -> io::Result<Arc<Door>> {
        let listener = TcpListener::bind(at)?;
        let door = Door::new(door::PATIENCE, key.clone(), Some(talks.clone()));
        door.on_supervisor(join_or_leave(
            guest.clone(),
            c.config_file.clone(),
            c.files.clone(),
            say.clone(),
        ));
        door.serve(listener);
        say(format!(
            "programs of this PC ask the ring at {at}{}",
            if key.is_some() {
                ", with the PC's key"
            } else {
                ", with no key: any program of this PC may ask"
            }
        ));
        Ok(door)
    });
    let door = door.transpose()?;
    if c.guest {
        say("this PC only asks: it holds no files and takes no place in a ring until it is told to join".into());
    }
    // the files found sound, remembered between starts
    let seals = Arc::new(Seals::open(&own));
    // where this PC's node 0 takes requests, for the other PCs' programs that ask it through this supervisor
    let here = Arc::new(Mutex::new(talk::Here::default()));
    {
        let say = say.clone();
        let giver = Arc::new(talk::Giver {
            key: talks.clone(),
            here: here.clone(),
            local_key: key.clone(),
        });
        copy::give(
            giving,
            c.files.clone(),
            copies.clone(),
            seals.clone(),
            giver,
            move |line| say(line),
        );
    }
    let c = Arc::new(c);
    {
        let (folder, own, together, seals) = (
            c.files.clone(),
            own.clone(),
            together.clone(),
            seals.clone(),
        );
        std::thread::Builder::new()
            .name("folder".into())
            .spawn(move || look_at_the_folder(folder, own, together, seals))?;
    }
    {
        let (folder, builder, together, seals, say) = (
            c.files.clone(),
            c.builder,
            together.clone(),
            seals.clone(),
            say.clone(),
        );
        std::thread::Builder::new()
            .name("seals".into())
            .spawn(move || check_the_files(folder, builder, together, seals, say))?;
    }
    if let Some(builder) = c.builder {
        say(format!(
            "the node files are held to a list signed by this ring's builder (key {})",
            manifest::fingerprint(&builder)
        ));
        let (folder, key, together, say) = (
            c.files.clone(),
            copies.clone(),
            together.clone(),
            say.clone(),
        );
        std::thread::Builder::new()
            .name("list".into())
            .spawn(move || keep_the_list(folder, builder, key, together, say))?;
    }
    {
        let (c, own, together, say) = (c.clone(), own.clone(), together.clone(), say.clone());
        std::thread::Builder::new()
            .name("node".into())
            .spawn(move || run_the_node(c, own, together, say))?;
    }
    if c.copy {
        let (folder, builder, together, seals, say) = (
            c.files.clone(),
            c.builder,
            together.clone(),
            seals.clone(),
            say.clone(),
        );
        let limit = c.copy_limit;
        std::thread::Builder::new()
            .name("copies".into())
            .spawn(move || {
                copy_what_is_missing(folder, builder, copies, seals, limit, together, say)
            })?;
    }
    while !together.lock().expect("shared").looked {
        std::thread::sleep(Duration::from_millis(50));
    }
    say(format!(
        "supervisor {} ({id:016x}) listens on port {}; it holds files {:?}",
        c.name,
        c.port,
        files_of(together.lock().expect("shared").holding.mask)
    ));

    let began = Instant::now();
    let mut heard: BTreeMap<Id, Heard> = BTreeMap::new();
    let mut last: BTreeMap<Id, Last> = BTreeMap::new();
    let mut addresses: BTreeSet<SocketAddr> = c.peers.iter().copied().collect();
    let mut plan = Plan::default();
    let mut decider = Decider::default();
    let mut wanted: BTreeMap<Id, u16> = BTreeMap::new();
    let mut members: (BTreeSet<Id>, Instant) = (BTreeSet::new(), began);
    let mut absent = Absent::default();
    // how far each PC's files have got, when something last got further, and the PCs given files first as last said
    let (mut arrivals, mut arrived): (BTreeMap<Id, Advance>, Option<Instant>) =
        (BTreeMap::new(), None);
    let mut given_said: BTreeMap<Id, u16> = BTreeMap::new();
    let (mut seq, mut sent) = (0_u64, None::<Instant>);
    let mut alive_before: BTreeSet<Id> = BTreeSet::new();
    let mut warned: BTreeSet<SocketAddr> = BTreeSet::new();
    let mut buffer = vec![0_u8; wire::LONGEST];
    let mut unused_said: Vec<String> = Vec::new();
    let mut round = Instant::now();
    // the PCs a message to whom could not be sent, and why, each said once
    let mut unsent: BTreeSet<(SocketAddr, io::ErrorKind)> = BTreeSet::new();
    loop {
        // this thread turns several times a second; held longer, whatever held it, the others may have taken this PC for gone
        if round.elapsed() >= HELD {
            say(format!(
                "this supervisor did not run for {:.1} s",
                round.elapsed().as_secs_f64()
            ));
        }
        round = Instant::now();
        // what arrived: until nothing is waiting or a tenth of a second passed
        let listening = Instant::now();
        while let Ok((n, from)) = socket.recv_from(&mut buffer) {
            match wire::open(&beats, &buffer[..n]) {
                Some(beat) if beat.id != id => {
                    if wire::fresh(&beat, last.get(&beat.id).copied(), now_s()) {
                        last.insert(
                            beat.id,
                            Last {
                                start: beat.start,
                                seq: beat.seq,
                            },
                        );
                        addresses.insert(from);
                        if let Some(before) = heard.get(&beat.id)
                            && (c.timing.lost / 2..c.timing.lost * 8).contains(&before.at.elapsed())
                            && before.beat.start == beat.start
                        {
                            say(format!(
                                "{} was not heard for {:.1} s",
                                beat.name,
                                before.at.elapsed().as_secs_f64()
                            ));
                        }
                        if addresses.len() < 64 {
                            addresses.extend(
                                beat.addresses
                                    .iter()
                                    .filter(|a| from.ip().is_loopback() || !a.ip().is_loopback()),
                            );
                        }
                        for k in beat.known.iter().filter(|k| k.id != id) {
                            let heard_s = now_s().saturating_sub(k.unheard_s);
                            if list.get(&k.id).is_none_or(|l| l.heard_s < heard_s) {
                                let name =
                                    list.get(&k.id).map_or_else(String::new, |l| l.name.clone());
                                list.insert(
                                    k.id,
                                    Listed {
                                        held: k.held,
                                        wanted: k.wanted,
                                        front: k.front,
                                        guest: k.guest,
                                        heard_s,
                                        name,
                                    },
                                );
                            }
                        }
                        let asked = list.get(&beat.id).map_or(0, |l| l.wanted);
                        list.insert(
                            beat.id,
                            Listed {
                                held: beat.held,
                                wanted: asked,
                                front: beat.front,
                                guest: beat.guest,
                                heard_s: now_s(),
                                name: beat.name.clone(),
                            },
                        );
                        heard.insert(
                            beat.id,
                            Heard {
                                beat,
                                from,
                                at: Instant::now(),
                            },
                        );
                    } else if beat.time.abs_diff(now_s()) > wire::CLOCKS_APART_S
                        && warned.insert(from)
                    {
                        say(format!(
                            "{} at {from} is not taken in: its clock and this PC's differ by {} s",
                            beat.name,
                            beat.time.abs_diff(now_s())
                        ));
                    }
                }
                Some(_) => {}
                None => {
                    if warned.insert(from) {
                        say(format!(
                            "a datagram from {from} is not sealed with this ring's secret"
                        ));
                    }
                }
            }
            if listening.elapsed() >= Duration::from_millis(100) {
                break;
            }
        }

        let (holding, node, node_door, copying) = {
            let s = together.lock().expect("shared");
            let copying = s.copying.map(|file| Copying {
                file: file as u8,
                done: s.progress.done.load(Ordering::Relaxed),
                of: s.progress.of.load(Ordering::Relaxed),
            });
            (s.holding.clone(), s.node.clone(), s.node_door, copying)
        };
        if holding.unused != unused_said {
            unused_said.clone_from(&holding.unused);
            for why in &unused_said {
                say(format!("not used: {why}"));
            }
        }
        let front = c.converse.is_some();
        let busy = door.as_ref().is_some_and(|d| d.busy(c.timing.idle));
        // a PC that only asks says it holds nothing: no ring counts on its files, and none are dealt to it
        let guest_now = guest.load(Ordering::SeqCst);
        let (held, held_model) = if guest_now {
            (0, None)
        } else {
            (holding.mask, holding.model)
        };
        let mine = list.get(&id).map_or(0, |l| l.wanted);
        list.insert(
            id,
            Listed {
                held,
                wanted: mine,
                front,
                guest: guest_now,
                heard_s: now_s(),
                name: c.name.clone(),
            },
        );
        list.retain(|_, l| now_s().saturating_sub(l.heard_s) < FORGET_S);

        let alive: BTreeSet<Id> = heard
            .iter()
            .filter(|(_, h)| h.at.elapsed() < c.timing.lost)
            .map(|(&i, _)| i)
            .chain([id])
            .collect();
        // two PCs whose programs would take the same conversation numbers: the one with the larger name takes others
        let others_talk: BTreeSet<u32> = alive
            .iter()
            .filter(|&&i| i != id)
            .filter_map(|i| heard.get(i))
            .map(|h| h.beat.talk)
            .collect();
        if alive
            .iter()
            .any(|&i| i < id && heard.get(&i).is_some_and(|h| h.beat.talk == talk_at))
        {
            let _ = std::fs::remove_file(own.join("talk"));
            match talk_block(&own, &others_talk) {
                Ok(block) => {
                    say(format!(
                        "another PC's programs ask with the conversation numbers of this PC's: this PC's take those from {} on",
                        block * CONVERSATIONS_A_PC
                    ));
                    talk_at = block;
                }
                Err(e) => say(format!(
                    "the conversation numbers of this PC's programs could not be chosen again: {e}"
                )),
            }
        }
        let name_of = |i: Id, list: &BTreeMap<Id, Listed>| {
            list.get(&i)
                .filter(|l| !l.name.is_empty())
                .map_or_else(|| format!("{i:016x}"), |l| l.name.clone())
        };
        for &new in alive.difference(&alive_before) {
            if new != id {
                let h = &heard[&new];
                let asks = match (h.beat.guest, h.beat.front) {
                    (true, _) => ", it only asks",
                    (false, true) => ", people ask from it",
                    (false, false) => "",
                };
                say(format!(
                    "{} is there ({}, files {:?}{asks})",
                    h.beat.name,
                    h.from.ip(),
                    files_of(h.beat.held)
                ));
            }
        }
        for &gone in alive_before.difference(&alive) {
            say(format!("{} is not heard any more", name_of(gone, &list)));
        }
        alive_before.clone_from(&alive);

        let before = plan.clone();
        for i in &alive {
            if let Some(h) = heard.get(i)
                && h.beat.plan.replaces(&plan)
            {
                plan = h.beat.plan.clone();
            }
        }
        let decides = *alive.first().expect("this PC at least");
        let peers: Vec<Peer> = alive
            .iter()
            .map(|&i| match heard.get(&i) {
                // three beats missing, or half of what makes a PC gone, whichever is longer
                Some(h) if i != id => Peer {
                    id: i,
                    held: h.beat.held,
                    model: h.beat.model,
                    front: h.beat.front,
                    guest: h.beat.guest,
                    busy: h.beat.busy,
                    quiet: h.at.elapsed() > (c.timing.lost / 2).max(BEAT_EVERY * 3),
                    copying: h.beat.copying.map(|c| (c.file, c.done)),
                    node: h.beat.node.clone(),
                },
                _ => Peer {
                    id,
                    held,
                    model: held_model,
                    front,
                    guest: guest_now,
                    busy,
                    quiet: false,
                    copying: copying.map(|c| (c.file, c.done)),
                    node: node.clone(),
                },
            })
            .collect();
        let model = model_of(&peers);
        decider.watch(Instant::now(), &peers, &plan);
        // who is to hold what first, where no ring can be formed; and whether that is so
        let (mut first, mut urgent): (Option<BTreeMap<Id, u16>>, bool) = (None, false);
        if decides == id && began.elapsed() >= c.timing.settle {
            // a ring takes other numbers than the one before it, which may still be ending
            let base = c.base_port + if plan.epoch % 2 == 0 { RING_NUMBERS } else { 0 };
            if let Some(next) = decider.step(Instant::now(), &c.timing, &peers, &plan, base) {
                say(format!("this PC decides: {}", named(&decider.why, &list)));
                plan = next;
            }
            // PCs that stay away so long that those left are less of a ring than their number could be are dealt without: the files are then copied among those there
            let gone = absent.step(Instant::now(), &c.timing, &peers, list.keys().copied());
            if !gone.is_empty() {
                say(format!(
                    "the PCs there could make a larger ring: the files are dealt without {}",
                    gone.iter()
                        .map(|&i| name_of(i, &list))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            // the files are dealt for the PCs of the list, once it has stayed the same a while; a PC with files of another model is not counted, nor one that only asks
            let listed: BTreeSet<Id> = list
                .iter()
                .filter(|&(&i, l)| !l.guest && !absent.contains(i))
                .map(|(&i, _)| i)
                .collect();
            if listed != members.0 {
                members = (listed, Instant::now());
            }
            if members.1.elapsed() >= c.timing.roster {
                let other: BTreeSet<Id> = peers
                    .iter()
                    .filter(|p| p.held != 0 && p.model != model)
                    .map(|p| p.id)
                    .collect();
                let pcs: Vec<Pc> = list
                    .iter()
                    .filter(|&(&i, l)| !l.guest && !other.contains(&i) && !absent.contains(i))
                    .map(|(&i, l)| Pc {
                        id: i,
                        held: l.held,
                        front: l.front,
                        place: None,
                        wanted: l.wanted,
                    })
                    .collect();
                let dealt = plan::holdings(&pcs);
                if !dealt.is_empty() && dealt != wanted {
                    for (&i, &files) in &dealt {
                        say(format!(
                            "{} is to hold files {:?}",
                            name_of(i, &list),
                            files_of(files)
                        ));
                    }
                    wanted = dealt;
                }
            }
            first = decider.urgent(
                Instant::now(),
                &c.timing,
                &peers,
                &plan,
                absent.any(),
                &wanted,
            );
            urgent = first.is_some();
            let given = if urgent {
                decider.given()
            } else {
                BTreeMap::new()
            };
            if given != given_said {
                for (&i, &files) in &given {
                    say(format!(
                        "no ring can be formed with what the PCs hold: {} is given files {:?} first",
                        name_of(i, &list),
                        files_of(files & !list.get(&i).map_or(0, |l| l.held))
                    ));
                }
                given_said = given;
            }
        } else {
            members = (BTreeSet::new(), Instant::now());
            absent = Absent::default();
            if let Some(h) = heard.get(&decides)
                && !h.beat.wanted.is_empty()
            {
                wanted = h.beat.wanted.iter().copied().collect();
                urgent = h.beat.urgent;
            }
        }
        // what is asked of every PC now: the ordinary dealing, or what makes a ring soonest where there is none
        let asked = first.unwrap_or_else(|| wanted.clone());
        for (&i, &files) in &wanted {
            if let Some(l) = list.get_mut(&i) {
                l.wanted = files;
            }
        }
        if plan != before {
            sent = None;
            if plan.members.is_empty() {
                say(format!("ring {}: none", plan.epoch));
            } else {
                say(format!(
                    "ring {}: {} nodes: {}",
                    plan.epoch,
                    plan.members.len(),
                    plan.members
                        .iter()
                        .map(|&m| name_of(m, &list))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }

        // a PC that only asks has no place, even in a ring made before it left: its node is stopped
        let place = if guest_now { None } else { plan.place_of(id) };
        let hosts: Option<Vec<IpAddr>> = plan
            .members
            .iter()
            .map(|m| {
                if *m == id {
                    Some(IpAddr::V4(Ipv4Addr::LOCALHOST))
                } else {
                    heard.get(m).map(|h| h.from.ip())
                }
            })
            .collect();
        let sources: Vec<(u16, SocketAddr)> = alive
            .iter()
            .filter_map(|i| heard.get(i))
            .filter(|h| h.beat.model.is_some() && h.beat.model == model)
            .map(|h| (h.beat.held, SocketAddr::new(h.from.ip(), h.beat.copy_port)))
            .collect();
        {
            let mut s = together.lock().expect("shared");
            s.prefer = model;
            let order = Order {
                plan: plan.clone(),
                place,
                hosts: place.and(hosts.clone()),
            };
            s.order = order;
            let missing = if guest_now {
                0
            } else {
                asked.get(&id).map_or(0, |w| w & !holding.mask)
            };
            s.wants = Wants {
                missing,
                model,
                sources,
                beside_a_ring: !plan.members.is_empty(),
                urgent,
                guest: guest_now,
            };
            s.list_from = alive
                .iter()
                .filter(|&&i| i != id)
                .filter_map(|i| heard.get(i))
                .map(|h| SocketAddr::new(h.from.ip(), h.beat.copy_port))
                .collect();
            s.list = Some(write_list(&list));
        }

        // the copies under way, and whether anything more of any file arrived since the last look
        let copies: BTreeMap<Id, Copying> = alive
            .iter()
            .filter_map(|&i| {
                if i == id {
                    copying.map(|c| (i, c))
                } else {
                    heard.get(&i).and_then(|h| h.beat.copying).map(|c| (i, c))
                }
            })
            .collect();
        for p in &peers {
            if arrivals.entry(p.id).or_default().step(p.held, p.copying) {
                arrived = Some(Instant::now());
            }
        }
        arrivals.retain(|i, _| list.contains_key(i));
        let gone = decide::missing(&peers);

        // where people ask: node 0 when it is here and takes requests; or, once the ring is complete, through the supervisor of the PC it is on. Other PCs' programs ask it here through this one
        let ready = place == Some(0) && node.epoch == plan.epoch;
        let complete = decide::complete(&peers, &plan);
        *here.lock().expect("where node 0 is") = talk::Here {
            epoch: plan.epoch,
            node: if ready { node_door } else { None },
        };
        let target = if ready {
            node_door.map(door::Node::Here)
        } else if complete {
            plan.members
                .first()
                .filter(|&&first| first != id)
                .and_then(|first| heard.get(first))
                .map(|h| door::Node::Far {
                    at: SocketAddr::new(h.from.ip(), h.beat.copy_port),
                    epoch: plan.epoch,
                })
        } else {
            None
        };
        let why = if plan.members.is_empty() {
            let lacks = |i: Id| {
                asked.get(&i).copied().unwrap_or(0) & !list.get(&i).map_or(0, |l| l.held) != 0
            };
            if gone != 0 {
                lacking(gone, &list, &peers)
            } else if let Some((&i, copy)) = copies.iter().find(|&(&i, _)| lacks(i)) {
                format!(
                    "the files a ring needs are on their way: {} is receiving {} ({} %)",
                    name_of(i, &list),
                    files::name(usize::from(copy.file) % FILES),
                    copy.done.saturating_mul(100) / copy.of.max(1)
                )
            } else if decider.why.is_empty() || decides != id {
                "there are not two PCs with the files a ring needs".to_string()
            } else {
                named(&decider.why, &list)
            }
        } else if place == Some(0) {
            "the ring is starting".to_string()
        } else {
            format!(
                "node 0 of the ring is on {}",
                name_of(plan.members[0], &list)
            )
        };
        if let Some(door) = &door {
            let pcs: Vec<Value> = list
                .iter()
                .map(|(&i, l)| {
                    let p = peers.iter().find(|p| p.id == i);
                    json!({
                        "id": format!("{i:016x}"), "name": l.name, "here": i == id, "heard": p.is_some(), "unheard_s": now_s().saturating_sub(l.heard_s), "address": heard.get(&i).map(|h| h.from.ip().to_string()),
                        "front": l.front, "guest": l.guest, "files": files_of(l.held), "should_hold": files_of(asked.get(&i).copied().unwrap_or(0)), "place": plan.place_of(i),
                        "copying": copies.get(&i).map(|c| json!({"file": files::name(usize::from(c.file) % FILES), "bytes": c.done, "of": c.of})),
                        "node": p.map(|p| p.node.phase.word()), "why": p.map(|p| p.node.why.clone()).filter(|w| !w.is_empty()),
                        "stats": p.and_then(|p| p.node.stats).map(|s| json!({"memory_mb": s.memory_mb, "links_sent": s.sent, "links_resent": s.resent, "drafts": s.drafts, "drafts_taken": s.taken})),
                    })
                })
                .collect();
            // a ring is on its way while one is being formed, or while there are all the files for one among the PCs and more of them arrive
            let coming = !complete
                && (!plan.members.is_empty()
                    || (gone == 0
                        && peers.len() >= 2
                        && arrived.is_some_and(|t| t.elapsed() < ARRIVING)));
            let ring = json!({"number": plan.epoch, "nodes": plan.members.len(), "state": if plan.members.is_empty() { "none" } else if complete { "complete" } else { "starting" }, "why": if complete { String::new() } else { why.clone() },
                "coming": coming, "missing_files": files_of(gone)});
            // `forwards`: node 0 is asked here wherever it is; `conversations`: the numbers this PC's programs ask it with
            let status = json!({"supervisor": "status", "pc": c.name, "decides": name_of(decides, &list), "ring": ring, "pcs": pcs, "copying_here": copying.map(|c| files::name(usize::from(c.file) % FILES)),
                "guest": guest_now, "forwards": true, "conversations": {"first": talk_at * CONVERSATIONS_A_PC, "count": CONVERSATIONS_A_PC}});
            door.set(target, coming, &why, status);
        }

        if sent.is_none_or(|t| t.elapsed() >= BEAT_EVERY) {
            sent = Some(Instant::now());
            seq += 1;
            let known: Vec<Known> = list
                .iter()
                .filter(|(i, _)| **i != id)
                .take(48)
                .map(|(&i, l)| Known {
                    id: i,
                    held: l.held,
                    wanted: l.wanted,
                    front: l.front,
                    guest: l.guest,
                    unheard_s: now_s().saturating_sub(l.heard_s),
                })
                .collect();
            let beat = Beat {
                id,
                start,
                seq,
                time: now_s(),
                name: c.name.clone(),
                copy_port: c.port,
                held,
                model: held_model,
                front,
                guest: guest_now,
                talk: talk_at,
                busy,
                copying,
                urgent,
                node: node.clone(),
                plan: plan.clone(),
                wanted: asked.iter().map(|(&i, &w)| (i, w)).collect(),
                known,
                addresses: alive
                    .iter()
                    .filter_map(|i| heard.get(i))
                    .map(|h| h.from)
                    .take(32)
                    .collect(),
            };
            let datagram = wire::seal(&beats, &beat);
            let everyone = c
                .broadcast
                .then(|| SocketAddr::from((Ipv4Addr::BROADCAST, c.port)));
            for &to in addresses.iter().chain(everyone.iter()) {
                // a PC that is off, or a network that does not carry broadcasts, shows by its silence; one that is heard and cannot be sent to is said
                if let Err(e) = socket.send_to(&datagram, to)
                    && heard
                        .values()
                        .any(|h| h.from == to && h.at.elapsed() < c.timing.lost)
                    && unsent.insert((to, e.kind()))
                {
                    say(format!("a message to {to} could not be sent: {e}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pc_that_gives_a_refused_file_is_asked_less_and_less_often() {
        let waits: Vec<u64> = (0..9).map(|n| copy_retry_after(n).as_secs()).collect();
        assert_eq!(waits, [10, 20, 40, 80, 160, 320, 600, 600, 600]);
        assert_eq!(copy_retry_after(u32::MAX).as_secs(), 600);
    }

    #[test]
    fn the_list_of_pcs_reads_back() {
        let list: BTreeMap<Id, Listed> = [
            (
                u64::MAX,
                Listed {
                    held: 3,
                    wanted: 15,
                    front: true,
                    guest: false,
                    heard_s: 9,
                    name: "pc-1".into(),
                },
            ),
            (
                1,
                Listed {
                    held: 0,
                    wanted: 0,
                    front: true,
                    guest: true,
                    heard_s: 0,
                    name: String::new(),
                },
            ),
        ]
        .into_iter()
        .collect();
        assert_eq!(read_list(&write_list(&list)), list);
        // a list written before there were PCs that only ask
        assert!(!read_list(r#"[{"id":"0000000000000001","held":3,"wanted":3,"front":false,"heard":1,"name":"pc-2"}]"#)[&1].guest);
        assert_eq!(
            named("PC ffffffffffffffff and PC 0000000000000001", &list),
            "PC pc-1 and PC 0000000000000001"
        );
        assert!(read_list("nothing").is_empty());
    }

    #[test]
    fn files_that_no_pc_there_has_are_named_with_who_has_them() {
        let listed = |held, name: &str| Listed {
            held,
            wanted: 0,
            front: false,
            guest: false,
            heard_s: 0,
            name: name.into(),
        };
        let list: BTreeMap<Id, Listed> = [(1, listed(0x0001, "pc-0")), (2, listed(0x0002, "pc-1"))]
            .into_iter()
            .collect();
        let there = [Peer {
            id: 1,
            held: 1,
            model: Some(1),
            front: true,
            guest: false,
            busy: false,
            quiet: false,
            copying: None,
            node: NodeState::default(),
        }];
        assert_eq!(
            lacking(0x0002, &list, &there),
            "no PC that is on has node-01-of-16.bundle; turn on a PC that has them: pc-1"
        );
        assert!(lacking(0x8000, &list, &there).contains("no PC known has them"));
        assert_eq!(
            (lower(0, 0), lower(5, 0), lower(0, 7), lower(9, 7)),
            (0, 5, 7, 7)
        );
    }

    #[test]
    fn a_pc_s_conversation_numbers_are_kept_and_chosen_again_when_taken() {
        let own = std::env::temp_dir().join(format!("mesh-moe-talk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&own);
        std::fs::create_dir_all(&own).unwrap();
        let first = talk_block(&own, &BTreeSet::new()).unwrap();
        assert!((1..=TALK_BLOCKS).contains(&first));
        // the node takes conversation numbers below 2^20
        const { assert!((TALK_BLOCKS + 1) * CONVERSATIONS_A_PC <= 1 << 20) };
        assert_eq!(talk_block(&own, &BTreeSet::new()).unwrap(), first, "kept");
        let taken: BTreeSet<u32> = [first].into_iter().collect();
        let other = talk_block(&own, &taken).unwrap();
        assert_ne!(other, first);
        assert_eq!(
            talk_block(&own, &BTreeSet::new()).unwrap(),
            other,
            "and the new one kept"
        );
        std::fs::remove_dir_all(own).unwrap();
    }

    #[test]
    fn a_node_s_log_says_how_far_it_is() {
        assert_eq!(
            reached("node 3: share ready in 27 s: 1709 MB of layers"),
            Some(Phase::Joining)
        );
        assert_eq!(
            reached("node 3: the ring of 16 is complete (waited 2 s)"),
            Some(Phase::Ready)
        );
        assert_eq!(
            reached("node 3: reading its share from 2 of the files"),
            None
        );
    }
}
