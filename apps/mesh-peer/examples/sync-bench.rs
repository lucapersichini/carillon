//! Cloud-only laboratory (ADR 0099): what one synchronisation of a layer costs when more nodes share its work. No model, no key, no certificate: the frames are zeros.
//! `sync-bench node INDEX ADDR0,ADDR1,..` runs on every node of a ring at once (the addresses are the listening addresses, in node order): the nodes connect into a full
//! mesh, then run the same list of cases in step and print one line of JSON with the microseconds of every round as the node saw it. `sync-bench tls-cost` measures,
//! on the loopback of one node, what the record layer of rustls (as the product uses it) adds to a round trip of the same sizes, so that the cost of the encryption can be added to
//! the raw figures. The cases are the shapes of a layer if its dense work were split over `n` nodes (ADR 0099): a star (a hub asks every worker, the workers compute for
//! `work` microseconds and answer), an all-to-all (every node sends its partial result to every other and waits for theirs), a butterfly (recursive doubling, no hub, log2(n) steps of swaps with one partner; PERF-180), the ask of the experts (the hub asks eight
//! workers chosen at random) and the two together as a layer.
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The bytes of one token's partial result: 2,048 hidden values of 4 bytes.
const TOKEN_BYTES: usize = 8_192;
/// The ask of one token's experts, as a decode step sends it, and its answer (ADR 0091).
const ASK_BYTES: usize = 8_200;
const ANSWER_BYTES: usize = 3_080;
/// Largest payload a frame carries.
const LIMIT: usize = 4 << 20;
/// A frame is a header of 16 bytes (kind, padding, payload length, reply length asked for, microseconds of work) and the payload.
const HEADER: usize = 16;
const ASK: u8 = 0;
const PUSH: u8 = 1;
const REPLY: u8 = 2;
/// How long a node waits for the others before it gives up (SYNC_BENCH_PATIENCE seconds changes it, for a rehearsal; a launch uses 60).
fn patience() -> Duration {
    static PATIENCE: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *PATIENCE.get_or_init(|| {
        Duration::from_secs(
            std::env::var("SYNC_BENCH_PATIENCE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(60),
        )
    })
}

/// How a node waits for the frames it needs: spinning on the counters, or sleeping on a condition variable that the readers signal.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Wait {
    Spin,
    Sleep,
}

/// What every thread of a node shares: the counters of frames received from each peer and the writing half of each link.
struct Shared {
    me: usize,
    n: usize,
    pushes: Vec<AtomicU64>,
    replies: Vec<AtomicU64>,
    writers: Vec<Option<Mutex<TcpStream>>>,
    sleeping: AtomicBool,
    lock: Mutex<()>,
    signal: Condvar,
    failed: AtomicBool,
}

impl Shared {
    fn wake(&self) {
        if self.sleeping.load(Ordering::Relaxed) {
            let _guard = self.lock.lock().unwrap();
            self.signal.notify_all();
        }
    }
    fn write(&self, peer: usize, frame: &[u8]) -> std::io::Result<()> {
        let writer = self.writers[peer]
            .as_ref()
            .ok_or_else(|| std::io::Error::from(ErrorKind::NotConnected))?;
        writer.lock().unwrap().write_all(frame)
    }
    /// Blocks until `counter` reaches `target`.
    fn wait(
        &self,
        counter: &AtomicU64,
        target: u64,
        what: &str,
        peer: usize,
    ) -> std::io::Result<()> {
        let start = Instant::now();
        let timed_out = || {
            std::io::Error::new(
                ErrorKind::TimedOut,
                format!(
                    "node {} waiting for {what} {target} from node {peer}, it has {}; pushes seen {:?} replies seen {:?}",
                    self.me,
                    counter.load(Ordering::Acquire),
                    self.pushes
                        .iter()
                        .map(|c| c.load(Ordering::Acquire))
                        .collect::<Vec<_>>(),
                    self.replies
                        .iter()
                        .map(|c| c.load(Ordering::Acquire))
                        .collect::<Vec<_>>()
                ),
            )
        };
        if self.sleeping.load(Ordering::Relaxed) {
            let mut guard = self.lock.lock().unwrap();
            while counter.load(Ordering::Acquire) < target {
                if self.failed.load(Ordering::Relaxed) || start.elapsed() > patience() {
                    return Err(timed_out());
                }
                guard = self
                    .signal
                    .wait_timeout(guard, Duration::from_millis(50))
                    .unwrap()
                    .0;
            }
            return Ok(());
        }
        let mut spins = 0u32;
        while counter.load(Ordering::Acquire) < target {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins & 0xFFFF == 0
                && (self.failed.load(Ordering::Relaxed) || start.elapsed() > patience())
            {
                return Err(timed_out());
            }
        }
        Ok(())
    }
}

/// Milliseconds since the epoch, for the lines of a traced rehearsal (the nodes share a clock there).
fn stamp() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn header(kind: u8, payload: usize, reply: usize, work: u32) -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[0] = kind;
    h[4..8].copy_from_slice(&(payload as u32).to_le_bytes());
    h[8..12].copy_from_slice(&(reply as u32).to_le_bytes());
    h[12..16].copy_from_slice(&work.to_le_bytes());
    h
}

/// Busy-waits for `us` microseconds: the stand-in for a node's arithmetic.
fn spin(us: u32) {
    if us == 0 {
        return;
    }
    let start = Instant::now();
    let limit = Duration::from_micros(u64::from(us));
    while start.elapsed() < limit {
        std::hint::spin_loop();
    }
}

/// Reads the frames of one peer: an ask is answered after its work, a push or a reply is counted.
fn reader(shared: Arc<Shared>, peer: usize, mut stream: TcpStream) {
    let mut head = [0u8; HEADER];
    let (mut payload, mut out) = (Vec::new(), Vec::new());
    loop {
        // The end of the stream is how a node that has finished says so; only a broken frame is a failure.
        if let Err(error) = stream.read_exact(&mut head) {
            if std::env::var_os("SYNC_BENCH_TRACE").is_some() {
                eprintln!(
                    "{} node {}: reader of node {peer} ends: {error}",
                    stamp(),
                    shared.me
                );
            }
            return;
        }
        let len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let reply = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let work = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
        if len > LIMIT || reply > LIMIT {
            shared.failed.store(true, Ordering::Relaxed);
            return;
        }
        payload.resize(len, 0);
        if len > 0 && stream.read_exact(&mut payload).is_err() {
            return;
        }
        match head[0] {
            ASK => {
                spin(work);
                out.clear();
                out.extend_from_slice(&header(REPLY, reply, 0, 0));
                out.resize(HEADER + reply, 0);
                if shared.write(peer, &out).is_err() {
                    shared.failed.store(true, Ordering::Relaxed);
                    return;
                }
            }
            PUSH => {
                shared.pushes[peer].fetch_add(1, Ordering::Release);
                shared.wake();
            }
            REPLY => {
                shared.replies[peer].fetch_add(1, Ordering::Release);
                shared.wake();
            }
            _ => {
                shared.failed.store(true, Ordering::Relaxed);
                return;
            }
        }
    }
}

/// One node: its links, and how many frames of each kind it has already consumed from every peer.
struct Node {
    shared: Arc<Shared>,
    consumed_pushes: Vec<u64>,
    expected_replies: Vec<u64>,
    scratch: Vec<u8>,
    random: u64,
}

impl Node {
    fn send(
        &mut self,
        peer: usize,
        kind: u8,
        payload: usize,
        reply: usize,
        work: u32,
    ) -> std::io::Result<()> {
        self.scratch.clear();
        self.scratch
            .extend_from_slice(&header(kind, payload, reply, work));
        self.scratch.resize(HEADER + payload, 0);
        self.shared.write(peer, &self.scratch)
    }
    /// A round of pushes: every node of `senders` sends `bytes` to every node of `receivers`, and every receiver waits for the frames of the senders.
    /// `before` is the work the senders do first (their arithmetic); a node in neither list does nothing.
    fn push_round(
        &mut self,
        senders: &[usize],
        receivers: &[usize],
        bytes: usize,
        before: u32,
    ) -> std::io::Result<()> {
        let me = self.shared.me;
        if senders.contains(&me) {
            spin(before);
            for &peer in receivers {
                if peer != me {
                    self.send(peer, PUSH, bytes, 0, 0)?;
                }
            }
        }
        if receivers.contains(&me) {
            for &peer in senders {
                if peer != me {
                    self.consumed_pushes[peer] += 1;
                    let target = self.consumed_pushes[peer];
                    self.shared
                        .wait(&self.shared.pushes[peer], target, "push", peer)?;
                }
            }
        }
        Ok(())
    }
    /// The hub asks every target (`bytes` out, `answer` back, `work` microseconds on the target) and waits for all the answers.
    fn ask_round(
        &mut self,
        targets: &[usize],
        bytes: usize,
        answer: usize,
        work: u32,
    ) -> std::io::Result<()> {
        for &peer in targets {
            self.expected_replies[peer] += 1;
            self.send(peer, ASK, bytes, answer, work)?;
        }
        for &peer in targets {
            let target = self.expected_replies[peer];
            self.shared
                .wait(&self.shared.replies[peer], target, "reply", peer)?;
        }
        Ok(())
    }
    fn barrier(&mut self) -> std::io::Result<()> {
        let all: Vec<usize> = (0..self.shared.n).collect();
        self.push_round(&all, &all, 1, 0)
    }
    /// Eight distinct workers among 1..n, the same on every node that calls it in step (the nodes share the generator's state).
    fn choose(&mut self, group: usize, count: usize) -> Vec<usize> {
        let mut pool: Vec<usize> = (1..group).collect();
        let mut chosen = Vec::new();
        while chosen.len() < count.min(pool.len()) {
            self.random = self
                .random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let at = ((self.random >> 33) as usize) % pool.len();
            chosen.push(pool.swap_remove(at));
        }
        chosen
    }
}

/// One case: what happens in a round, among how many nodes, with how many tokens' bytes.
#[derive(Clone, Debug)]
struct Case {
    name: String,
    kind: Kind,
    group: usize,
    tokens: usize,
    work: u32,
    rounds: usize,
    wait: Wait,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// The hub (node 0) asks every other node of the group; they work and answer.
    Star,
    /// Every node of the group works, sends its partial to every other and waits for theirs.
    AllToAll,
    /// Recursive doubling (PERF-180): every node works, then in log2(group) steps swaps its running sum with the node whose index differs in one bit (4 steps at 16 nodes); no hub, 4 messages out and 4 in a node.
    Butterfly,
    /// The hub asks eight workers of the group chosen at random (the experts' ask).
    Experts,
    /// A layer with the dense work split: a star for the attention, the hub's router, the experts' ask, the hub's combine.
    LayerStar,
    /// The same layer without a hub: an all-to-all for the attention, every node's router, an all-to-all of the eight owners' results, every node's combine.
    LayerMesh,
}

/// The work a node does for a layer outside the exchanges, in microseconds: the router and the norms after the attention, the combine after the experts, as measured in PERF-154.
const ROUTER_US: u32 = 90;
const COMBINE_US: u32 = 20;
/// The arithmetic of a node's share of the attention (one sixteenth of the dense work, at four threads) and of one expert (the 4/5 copy at four threads).
const SLICE_US: u32 = 35;
const EXPERT_US: u32 = 70;

fn cases(scale: usize) -> Vec<Case> {
    let rounds = |tokens: usize| {
        (match tokens {
            1 => 1500,
            3 => 1000,
            _ => 800,
        } / scale)
            .max(30)
    };
    let mut list = Vec::new();
    let mut add = |name: String, kind: Kind, group: usize, tokens: usize, work: u32, wait: Wait| {
        list.push(Case {
            name,
            kind,
            group,
            tokens,
            work,
            rounds: rounds(tokens),
            wait,
        });
    };
    // In the order of what decides the question, so that a run that stops early has the cases that matter: the layers and the expert asks at sixteen nodes,
    // the star and the all-to-all at sixteen, then the same at eight and four, and last the waits that sleep.
    for tokens in [1, 5] {
        add(
            format!("layer_star_n16_t{tokens}"),
            Kind::LayerStar,
            16,
            tokens,
            SLICE_US,
            Wait::Spin,
        );
        add(
            format!("layer_mesh_n16_t{tokens}"),
            Kind::LayerMesh,
            16,
            tokens,
            SLICE_US,
            Wait::Spin,
        );
        add(
            format!("experts_n9_t{tokens}_w{EXPERT_US}"),
            Kind::Experts,
            9,
            tokens,
            EXPERT_US,
            Wait::Spin,
        );
        add(
            format!("experts_n16_t{tokens}_w{EXPERT_US}"),
            Kind::Experts,
            16,
            tokens,
            EXPERT_US,
            Wait::Spin,
        );
    }
    for group in [16, 8, 4] {
        for tokens in [1, 3, 5] {
            for work in [SLICE_US, 0] {
                add(
                    format!("star_n{group}_t{tokens}_w{work}"),
                    Kind::Star,
                    group,
                    tokens,
                    work,
                    Wait::Spin,
                );
                add(
                    format!("alltoall_n{group}_t{tokens}_w{work}"),
                    Kind::AllToAll,
                    group,
                    tokens,
                    work,
                    Wait::Spin,
                );
                add(
                    format!("butterfly_n{group}_t{tokens}_w{work}"),
                    Kind::Butterfly,
                    group,
                    tokens,
                    work,
                    Wait::Spin,
                );
            }
        }
        if group == 8 {
            for tokens in [1, 5] {
                add(
                    format!("layer_star_n8_t{tokens}"),
                    Kind::LayerStar,
                    8,
                    tokens,
                    SLICE_US,
                    Wait::Spin,
                );
                add(
                    format!("layer_mesh_n8_t{tokens}"),
                    Kind::LayerMesh,
                    8,
                    tokens,
                    SLICE_US,
                    Wait::Spin,
                );
            }
        }
    }
    // The same exchanges at sixteen nodes with the waits sleeping on a condition variable instead of spinning.
    add(
        "star_n16_t1_w35_sleep".into(),
        Kind::Star,
        16,
        1,
        SLICE_US,
        Wait::Sleep,
    );
    add(
        "alltoall_n16_t1_w35_sleep".into(),
        Kind::AllToAll,
        16,
        1,
        SLICE_US,
        Wait::Sleep,
    );
    add(
        "layer_star_n16_t1_sleep".into(),
        Kind::LayerStar,
        16,
        1,
        SLICE_US,
        Wait::Sleep,
    );
    add(
        "layer_mesh_n16_t1_sleep".into(),
        Kind::LayerMesh,
        16,
        1,
        SLICE_US,
        Wait::Sleep,
    );
    list
}

/// Runs one round of `case` on `node`; the hub is node 0.
fn round(node: &mut Node, case: &Case) -> std::io::Result<()> {
    let me = node.shared.me;
    let group: Vec<usize> = (0..case.group).collect();
    let workers: Vec<usize> = (1..case.group).collect();
    let bytes = TOKEN_BYTES * case.tokens;
    let (ask, answer) = (ASK_BYTES * case.tokens, ANSWER_BYTES * case.tokens);
    match case.kind {
        Kind::Star => {
            if me == 0 {
                node.ask_round(&workers, bytes, bytes, case.work)?;
            }
        }
        Kind::AllToAll => {
            if me < case.group {
                node.push_round(&group, &group, bytes, case.work)?;
            }
        }
        Kind::Butterfly => {
            if me < case.group {
                spin(case.work);
                // In step s the node and its partner (index xor 2^s) swap what they hold; after log2(group) steps every node has the sum of all.
                let mut step = 1;
                while step < case.group {
                    let peer = me ^ step;
                    node.send(peer, PUSH, bytes, 0, 0)?;
                    node.consumed_pushes[peer] += 1;
                    let target = node.consumed_pushes[peer];
                    node.shared
                        .wait(&node.shared.pushes[peer], target, "push", peer)?;
                    step <<= 1;
                }
            }
        }
        Kind::Experts => {
            if me == 0 {
                let chosen = node.choose(case.group, 8);
                node.ask_round(&chosen, ask, answer, case.work)?;
            }
        }
        Kind::LayerStar => {
            if me == 0 {
                node.ask_round(&workers, bytes, bytes, case.work)?;
                spin(ROUTER_US);
                let chosen = node.choose(case.group, 8);
                node.ask_round(&chosen, ask, answer, EXPERT_US)?;
                spin(COMBINE_US);
            }
        }
        Kind::LayerMesh => {
            if me < case.group {
                node.push_round(&group, &group, bytes, case.work)?;
                spin(ROUTER_US);
                // Every node draws the same eight owners of the experts: they compute and send their results to everyone.
                let mut chosen = node.choose(case.group, 8);
                chosen.sort_unstable();
                node.push_round(&chosen, &group, answer, EXPERT_US)?;
                spin(COMBINE_US);
            }
        }
    }
    Ok(())
}

/// The nodes in the case: those whose round time means something. Star and expert cases are measured at the hub; the others by every node of the group.
fn measured_here(case: &Case, me: usize) -> bool {
    match case.kind {
        Kind::Star | Kind::Experts | Kind::LayerStar => me == 0,
        Kind::AllToAll | Kind::Butterfly | Kind::LayerMesh => me < case.group,
    }
}

fn run_case(node: &mut Node, case: &Case) -> std::io::Result<Option<Stats>> {
    node.shared
        .sleeping
        .store(case.wait == Wait::Sleep, Ordering::Relaxed);
    node.barrier()?;
    let me = node.shared.me;
    let mut samples = Vec::new();
    if me < case.group {
        // The generator restarts in the same state on every node at the start of a case, so the draws agree.
        node.random = 0x9E3779B97F4A7C15;
        for _ in 0..case.rounds / 10 + 20 {
            round(node, case)?;
        }
        for _ in 0..case.rounds {
            let clock = Instant::now();
            round(node, case)?;
            samples.push(clock.elapsed().as_secs_f64() * 1e6);
        }
    }
    node.barrier()?;
    node.shared.sleeping.store(false, Ordering::Relaxed);
    Ok((measured_here(case, me) && !samples.is_empty()).then(|| Stats::of(samples)))
}

/// The microseconds of a case: how many rounds, and the minimum, the 10th, 50th, 90th and 99th percentile and the mean.
#[derive(Debug)]
struct Stats {
    n: usize,
    min: f64,
    p10: f64,
    p50: f64,
    p90: f64,
    p99: f64,
    mean: f64,
}

impl Stats {
    fn of(mut samples: Vec<f64>) -> Self {
        samples.sort_by(f64::total_cmp);
        let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
        Self {
            n: samples.len(),
            min: samples[0],
            p10: at(0.1),
            p50: at(0.5),
            p90: at(0.9),
            p99: at(0.99),
            mean: samples.iter().sum::<f64>() / samples.len() as f64,
        }
    }
    fn render(&self) -> String {
        format!(
            "{{\"n\":{},\"min\":{:.1},\"p10\":{:.1},\"p50\":{:.1},\"p90\":{:.1},\"p99\":{:.1},\"mean\":{:.1}}}",
            self.n, self.min, self.p10, self.p50, self.p90, self.p99, self.mean
        )
    }
}

/// Connects the node into a full mesh and starts a reader for every link: a node dials the nodes below it and accepts the ones above.
fn connect(me: usize, addresses: &[String], listener: TcpListener) -> Result<Node> {
    let n = addresses.len();
    let mut streams: Vec<Option<TcpStream>> = (0..n).map(|_| None).collect();
    let deadline = Instant::now() + patience();
    for peer in 0..me {
        let mut stream = loop {
            match TcpStream::connect(&addresses[peer]) {
                Ok(stream) => break stream,
                Err(error) if Instant::now() >= deadline => return Err(error.into()),
                Err(_) => std::thread::sleep(Duration::from_millis(200)),
            }
        };
        stream.write_all(&(me as u32).to_le_bytes())?;
        streams[peer] = Some(stream);
    }
    listener.set_nonblocking(true)?;
    let mut waiting = n - 1 - me;
    while waiting > 0 {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false)?;
                let mut hello = [0u8; 4];
                stream.read_exact(&mut hello)?;
                let peer = u32::from_le_bytes(hello) as usize;
                if peer <= me || peer >= n || streams[peer].is_some() {
                    return Err("unexpected node in the mesh".into());
                }
                streams[peer] = Some(stream);
                waiting -= 1;
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err("the other nodes did not connect".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => return Err(error.into()),
        }
    }
    let mut writers = Vec::new();
    let mut halves = Vec::new();
    for (peer, stream) in streams.into_iter().enumerate() {
        match stream {
            Some(stream) => {
                stream.set_nodelay(true)?;
                writers.push(Some(Mutex::new(stream.try_clone()?)));
                halves.push((peer, stream));
            }
            None => writers.push(None),
        }
    }
    let shared = Arc::new(Shared {
        me,
        n,
        pushes: (0..n).map(|_| AtomicU64::new(0)).collect(),
        replies: (0..n).map(|_| AtomicU64::new(0)).collect(),
        writers,
        sleeping: AtomicBool::new(false),
        lock: Mutex::new(()),
        signal: Condvar::new(),
        failed: AtomicBool::new(false),
    });
    for (peer, stream) in halves {
        let shared = shared.clone();
        std::thread::spawn(move || reader(shared, peer, stream));
    }
    Ok(Node {
        shared,
        consumed_pushes: vec![0; n],
        expected_replies: vec![0; n],
        scratch: Vec::new(),
        random: 0x9E3779B97F4A7C15,
    })
}

/// Everything one node measured, as a line of JSON. A wait that gives up ends the run with what was measured until then and says why (`"error"`): a stall of the
/// network in the middle of a launch must not lose the cases that were done.
fn run_node(
    me: usize,
    addresses: &[String],
    listener: TcpListener,
    scale: usize,
) -> Result<String> {
    let mut node = connect(me, addresses, listener)?;
    let trace = std::env::var_os("SYNC_BENCH_TRACE").is_some();
    // A rehearsal with more nodes than cores sleeps in every wait: spinning nodes would take the cores from each other.
    let sleepy = std::env::var_os("SYNC_BENCH_SLEEP").is_some();
    // A rehearsal can run the cases whose name has this text only.
    let only = std::env::var("SYNC_BENCH_ONLY").ok();
    let mut out = Vec::new();
    let mut error = None;
    for mut case in cases(scale) {
        if sleepy {
            case.wait = Wait::Sleep;
        }
        // A group larger than the ring does not exist in it: every node leaves it out.
        if case.group > addresses.len()
            || only
                .as_ref()
                .is_some_and(|text| !case.name.contains(text.as_str()))
        {
            continue;
        }
        if trace {
            eprintln!("{} node {me}: {}", stamp(), case.name);
        }
        match run_case(&mut node, &case) {
            Ok(Some(stats)) => out.push(format!("\"{}\":{}", case.name, stats.render())),
            Ok(None) => {}
            Err(e) => {
                error = Some(format!("{}: {e}", case.name));
                break;
            }
        }
    }
    let error = error.map_or(String::new(), |e| format!(",\"error\":{:?}", e));
    Ok(format!(
        "{{\"schema\":\"mesh-sync-bench-v1\",\"index\":{me},\"nodes\":{},\"cpus\":{},\"cases\":{{{}}}{error}}}",
        addresses.len(),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        out.join(",")
    ))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("node") if a.len() == 3 => {
            let me: usize = a[1].parse()?;
            let addresses: Vec<String> = a[2].split(',').map(str::to_owned).collect();
            if me >= addresses.len() || addresses.len() < 2 {
                return Err("INDEX must be one of the addresses".into());
            }
            let port = addresses[me]
                .rsplit(':')
                .next()
                .ok_or("address without a port")?;
            let listener = TcpListener::bind(format!("0.0.0.0:{port}"))?;
            // SYNC_BENCH_SCALE divides the number of rounds of every case (a rehearsal on one machine uses a large one).
            let scale = std::env::var("SYNC_BENCH_SCALE")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|s| *s >= 1)
                .unwrap_or(1);
            match run_node(me, &addresses, listener, scale) {
                Ok(line) => {
                    println!("{line}");
                    Ok(())
                }
                Err(error) => {
                    eprintln!("{} node {me}: ERROR {error}", stamp());
                    Err(error)
                }
            }
        }
        Some("tls-cost") if a.len() == 1 => {
            println!("{}", tls_cost(1)?);
            Ok(())
        }
        _ => Err("sync-bench node INDEX ADDR0,ADDR1,.. | sync-bench tls-cost".into()),
    }
}

// ----------------------------------------------------------------------------------------------------------------------------------------------------
// The record layer: what rustls (ring, TLS 1.3, as the product uses it) adds to a round trip on the loopback.

/// A request and the size of its answer, as one frame of the echo of `tls_cost` (two little-endian u32 and then the bytes).
fn echo_frame(request: usize, answer: usize) -> Vec<u8> {
    let mut frame = Vec::with_capacity(8 + request);
    frame.extend_from_slice(&(request as u32).to_le_bytes());
    frame.extend_from_slice(&(answer as u32).to_le_bytes());
    frame.resize(8 + request, 0);
    frame
}

/// Answers frames on `stream` until the client closes it.
fn echo<S: Read + Write>(mut stream: S) -> std::io::Result<()> {
    let mut head = [0u8; 8];
    let (mut request, mut answer) = (Vec::new(), Vec::new());
    loop {
        if stream.read_exact(&mut head).is_err() {
            return Ok(());
        }
        let length = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let reply = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        if length > LIMIT || reply > LIMIT {
            return Err(ErrorKind::InvalidData.into());
        }
        request.resize(length, 0);
        stream.read_exact(&mut request)?;
        answer.resize(reply, 0);
        stream.write_all(&answer)?;
        stream.flush()?;
    }
}

fn ask<S: Read + Write>(
    stream: &mut S,
    frame: &[u8],
    answer: &mut Vec<u8>,
    reply: usize,
) -> std::io::Result<()> {
    stream.write_all(frame)?;
    stream.flush()?;
    answer.resize(reply, 0);
    stream.read_exact(answer)
}

/// Reads exactly `buf.len()` bytes from a non-blocking stream by spinning: the thread that waits is the thread that reads, no sleep in the kernel (PERF-181).
fn read_exact_spin<S: Read>(stream: &mut S, buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match stream.read(&mut buf[done..]) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_all_spin<S: Write>(stream: &mut S, buf: &[u8]) -> std::io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match stream.write(&buf[done..]) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock => std::hint::spin_loop(),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `echo` with a non-blocking stream and spinning waits.
fn echo_spin(mut stream: TcpStream) -> std::io::Result<()> {
    stream.set_nonblocking(true)?;
    let mut head = [0u8; 8];
    let (mut request, mut answer) = (Vec::new(), Vec::new());
    loop {
        if read_exact_spin(&mut stream, &mut head).is_err() {
            return Ok(());
        }
        let length = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let reply = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        if length > LIMIT || reply > LIMIT {
            return Err(ErrorKind::InvalidData.into());
        }
        request.resize(length, 0);
        read_exact_spin(&mut stream, &mut request)?;
        answer.resize(reply, 0);
        write_all_spin(&mut stream, &answer)?;
    }
}

fn ask_spin(
    stream: &mut TcpStream,
    frame: &[u8],
    answer: &mut Vec<u8>,
    reply: usize,
) -> std::io::Result<()> {
    write_all_spin(stream, frame)?;
    answer.resize(reply, 0);
    read_exact_spin(stream, answer)
}

fn measure(n: usize, mut f: impl FnMut() -> std::io::Result<()>) -> Result<Stats> {
    for _ in 0..n / 10 + 20 {
        f()?;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let clock = Instant::now();
        f()?;
        out.push(clock.elapsed().as_secs_f64() * 1e6);
    }
    Ok(Stats::of(out))
}

fn tls_cost(scale: usize) -> Result<String> {
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
    use rustls::{
        ClientConfig, ClientConnection, RootCertStore, ServerConfig, ServerConnection, StreamOwned,
    };
    let key = rcgen::KeyPair::generate()?;
    let mut params = rcgen::CertificateParams::new(vec!["mesh-peer".into()])?;
    params.key_usages = vec![rcgen::KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![rcgen::ExtendedKeyUsagePurpose::ServerAuth];
    let cert = CertificateDer::from(params.self_signed(&key)?.der().to_vec());
    let private = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der()));
    let mut provider = rustls::crypto::ring::default_provider();
    // `SYNC_BENCH_SUITE=aes128|aes256|chacha` keeps one TLS 1.3 suite (PERF-181: what the choice of the record cipher costs); by default the provider's own order.
    if let Ok(name) = std::env::var("SYNC_BENCH_SUITE") {
        let wanted = match name.as_str() {
            "aes128" => rustls::CipherSuite::TLS13_AES_128_GCM_SHA256,
            "aes256" => rustls::CipherSuite::TLS13_AES_256_GCM_SHA384,
            "chacha" => rustls::CipherSuite::TLS13_CHACHA20_POLY1305_SHA256,
            other => return Err(format!("unknown SYNC_BENCH_SUITE {other}").into()),
        };
        provider.cipher_suites.retain(|s| s.suite() == wanted);
    }
    let provider = Arc::new(provider);
    let server = Arc::new(
        ServerConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_no_client_auth()
            .with_single_cert(vec![cert.clone()], private)?,
    );
    let mut roots = RootCertStore::empty();
    roots.add(cert)?;
    let client = Arc::new(
        ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let shapes: [(&str, usize, usize); 4] = [
        ("partial_1token", TOKEN_BYTES, TOKEN_BYTES),
        ("decode_ask", ASK_BYTES, ANSWER_BYTES),
        ("partial_5tokens", 5 * TOKEN_BYTES, 5 * TOKEN_BYTES),
        ("partial_8tokens", 8 * TOKEN_BYTES, 8 * TOKEN_BYTES),
    ];
    let calls = |reply: usize| (if reply > 100_000 { 400 } else { 3000 } / scale).max(40);
    // Raw TCP on the loopback.
    let raw_listener = TcpListener::bind("127.0.0.1:0")?;
    let raw_address = raw_listener.local_addr()?;
    std::thread::spawn(move || {
        if let Ok((stream, _)) = raw_listener.accept() {
            let _ = stream.set_nodelay(true);
            let _ = echo(stream);
        }
    });
    let mut raw = TcpStream::connect(raw_address)?;
    raw.set_nodelay(true)?;
    let mut answer = Vec::new();
    let mut rows = Vec::new();
    let mut raw_stats = Vec::new();
    for (name, request, reply) in shapes {
        let frame = echo_frame(request, reply);
        raw_stats.push((
            name,
            measure(calls(reply), || ask(&mut raw, &frame, &mut answer, reply))?,
        ));
    }
    drop(raw);
    // The same raw round trip with the waiting thread spinning on a non-blocking socket instead of sleeping in a blocking read (PERF-181: what the wake-up of a sleeping thread costs).
    let spin_listener = TcpListener::bind("127.0.0.1:0")?;
    let spin_address = spin_listener.local_addr()?;
    std::thread::spawn(move || {
        if let Ok((stream, _)) = spin_listener.accept() {
            let _ = stream.set_nodelay(true);
            let _ = echo_spin(stream);
        }
    });
    let mut spin_client = TcpStream::connect(spin_address)?;
    spin_client.set_nodelay(true)?;
    spin_client.set_nonblocking(true)?;
    let mut spin_stats = Vec::new();
    for (_, request, reply) in shapes {
        let frame = echo_frame(request, reply);
        spin_stats.push(measure(calls(reply), || {
            ask_spin(&mut spin_client, &frame, &mut answer, reply)
        })?);
    }
    drop(spin_client);
    // The same through TLS 1.3 (the handshake is not in the loop).
    let tls_listener = TcpListener::bind("127.0.0.1:0")?;
    let tls_address = tls_listener.local_addr()?;
    std::thread::spawn(move || {
        if let Ok((socket, _)) = tls_listener.accept() {
            let _ = socket.set_nodelay(true);
            if let Ok(conn) = ServerConnection::new(server) {
                let _ = echo(StreamOwned::new(conn, socket));
            }
        }
    });
    let socket = TcpStream::connect(tls_address)?;
    socket.set_nodelay(true)?;
    let mut tls = StreamOwned::new(
        ClientConnection::new(client, ServerName::try_from("mesh-peer")?)?,
        socket,
    );
    while tls.conn.is_handshaking() {
        tls.conn.complete_io(&mut tls.sock)?;
    }
    let suite = format!(
        "{:?}",
        tls.conn.negotiated_cipher_suite().map(|s| s.suite())
    );
    for (((name, request, reply), (_, raw)), spin) in shapes.iter().zip(&raw_stats).zip(&spin_stats)
    {
        let frame = echo_frame(*request, *reply);
        let stats = measure(calls(*reply), || ask(&mut tls, &frame, &mut answer, *reply))?;
        // A round trip is two records, each encrypted once and decrypted once, one after the other.
        let per_message = (stats.p50 - raw.p50) / 2.;
        rows.push(format!(
            "\"{name}\":{{\"request\":{request},\"answer\":{reply},\"raw\":{},\"raw_spin\":{},\"tls\":{},\"tls_added_per_message_p50\":{per_message:.1}}}",
            raw.render(),
            spin.render(),
            stats.render()
        ));
    }
    Ok(format!(
        "{{\"schema\":\"mesh-tls-cost-v1\",\"cpus\":{},\"suite\":\"{suite}\",\"shapes\":{{{}}}}}",
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        rows.join(",")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` nodes on the loopback, each on its own thread, in step.
    fn mesh(n: usize, scale: usize) -> Vec<String> {
        let listeners: Vec<TcpListener> = (0..n)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let addresses: Vec<String> = listeners
            .iter()
            .map(|l| l.local_addr().unwrap().to_string())
            .collect();
        let handles: Vec<_> = listeners
            .into_iter()
            .enumerate()
            .map(|(me, listener)| {
                let addresses = addresses.clone();
                std::thread::spawn(move || run_node(me, &addresses, listener, scale).unwrap())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }

    /// A pair of connected loopback streams.
    fn loopback_pair() -> std::io::Result<(TcpStream, TcpStream)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let a = TcpStream::connect(listener.local_addr()?)?;
        let (b, _) = listener.accept()?;
        a.set_nodelay(true)?;
        b.set_nodelay(true)?;
        Ok((a, b))
    }

    /// The leanest butterfly (PERF-183): `n` nodes on their own threads, one TCP link per step to the partner (index xor 2^step), and in every step a node writes one frame of
    /// `tokens` x 8,192 bytes and reads the partner's with ONE blocking read on its own thread: no reader thread, no counters, no header, no zero fill, no allocation in the loop.
    /// With `spin` the reads and writes are non-blocking and spin. Returns the p50 of a round at node 0 and the mean of the p50 of every node, in microseconds.
    fn direct_butterfly(
        n: usize,
        tokens: usize,
        rounds: usize,
        spin: bool,
    ) -> std::io::Result<(f64, f64)> {
        let steps = n.trailing_zeros() as usize;
        let mut links: Vec<Vec<Option<TcpStream>>> =
            (0..n).map(|_| (0..steps).map(|_| None).collect()).collect();
        for i in 0..n {
            for s in 0..steps {
                let j = i ^ (1 << s);
                if i < j {
                    let (a, b) = loopback_pair()?;
                    links[i][s] = Some(a);
                    links[j][s] = Some(b);
                }
            }
        }
        let bytes = TOKEN_BYTES * tokens;
        let barrier = Arc::new(std::sync::Barrier::new(n));
        let handles: Vec<_> = links
            .into_iter()
            .map(|mut mine| {
                let barrier = barrier.clone();
                std::thread::spawn(move || -> std::io::Result<f64> {
                    let frame = vec![0u8; bytes];
                    let mut got = vec![0u8; bytes];
                    if spin {
                        for link in mine.iter().flatten() {
                            link.set_nonblocking(true)?;
                        }
                    }
                    let warm = rounds / 10 + 20;
                    let mut samples = Vec::with_capacity(rounds);
                    barrier.wait();
                    for k in 0..warm + rounds {
                        let clock = Instant::now();
                        for link in mine.iter_mut().flatten() {
                            if spin {
                                write_all_spin(link, &frame)?;
                                read_exact_spin(link, &mut got)?;
                            } else {
                                link.write_all(&frame)?;
                                link.read_exact(&mut got)?;
                            }
                        }
                        if k >= warm {
                            samples.push(clock.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    barrier.wait();
                    samples.sort_by(f64::total_cmp);
                    Ok(samples[samples.len() / 2])
                })
            })
            .collect();
        let p50s: Vec<f64> = handles
            .into_iter()
            .map(|h| h.join().expect("a node thread panicked"))
            .collect::<std::io::Result<_>>()?;
        Ok((p50s[0], p50s.iter().sum::<f64>() / p50s.len() as f64))
    }

    /// Who a node talks to in each step of an exchange (PERF-186): `butterfly` one partner a step (index xor 2^step), `radix4` three partners a step (two bits of the index at a time, the last step one or three), `alltoall` every other node in one step.
    fn plan(shape: &str, n: usize, me: usize) -> Vec<Vec<usize>> {
        match shape {
            "butterfly" => (0..n.trailing_zeros())
                .map(|s| vec![me ^ (1 << s)])
                .collect(),
            "radix4" => {
                let bits = n.trailing_zeros() as usize;
                let (mut steps, mut at) = (Vec::new(), 0);
                while at < bits {
                    let take = (bits - at).min(2);
                    steps.push((1..(1usize << take)).map(|x| me ^ (x << at)).collect());
                    at += take;
                }
                steps
            }
            "alltoall" => vec![(0..n).filter(|&j| j != me).collect()],
            other => panic!("unknown shape {other}"),
        }
    }

    /// An exchange of `tokens` x 8,192 bytes along `plan(shape, ...)` on the loopback of this PC, one thread a node, over TCP or UDP datagrams (connected sockets, blocking reads with a 5 s timeout):
    /// in every step a node writes its frame to all its partners of that step, then reads all of theirs, each with one call. Returns the p50 of a round at node 0 and the mean of the nodes' p50, in microseconds.
    fn direct_exchange(
        n: usize,
        tokens: usize,
        rounds: usize,
        shape: &str,
        udp: bool,
    ) -> std::io::Result<(f64, f64)> {
        use std::collections::HashMap;
        enum Link {
            Tcp(TcpStream),
            Udp(std::net::UdpSocket),
        }
        let mut links: Vec<HashMap<usize, Link>> = (0..n).map(|_| HashMap::new()).collect();
        for i in 0..n {
            for step in plan(shape, n, i) {
                for j in step {
                    if i < j && !links[i].contains_key(&j) {
                        if udp {
                            let a = std::net::UdpSocket::bind("127.0.0.1:0")?;
                            let b = std::net::UdpSocket::bind("127.0.0.1:0")?;
                            a.connect(b.local_addr()?)?;
                            b.connect(a.local_addr()?)?;
                            for s in [&a, &b] {
                                s.set_read_timeout(Some(Duration::from_secs(5)))?;
                            }
                            links[i].insert(j, Link::Udp(a));
                            links[j].insert(i, Link::Udp(b));
                        } else {
                            let (a, b) = loopback_pair()?;
                            links[i].insert(j, Link::Tcp(a));
                            links[j].insert(i, Link::Tcp(b));
                        }
                    }
                }
            }
        }
        let bytes = TOKEN_BYTES * tokens;
        let barrier = Arc::new(std::sync::Barrier::new(n));
        let handles: Vec<_> = links
            .into_iter()
            .enumerate()
            .map(|(me, mut mine)| {
                let barrier = barrier.clone();
                let steps = plan(shape, n, me);
                std::thread::spawn(move || -> std::io::Result<f64> {
                    let frame = vec![0u8; bytes];
                    let mut got = vec![0u8; bytes];
                    let warm = rounds / 10 + 20;
                    let mut samples = Vec::with_capacity(rounds);
                    barrier.wait();
                    for k in 0..warm + rounds {
                        let clock = Instant::now();
                        for step in &steps {
                            for p in step {
                                match mine.get_mut(p).expect("a link") {
                                    Link::Tcp(s) => s.write_all(&frame)?,
                                    Link::Udp(s) => {
                                        s.send(&frame)?;
                                    }
                                }
                            }
                            for p in step {
                                match mine.get_mut(p).expect("a link") {
                                    Link::Tcp(s) => s.read_exact(&mut got)?,
                                    Link::Udp(s) => {
                                        let len = s.recv(&mut got)?;
                                        if len != bytes {
                                            return Err(ErrorKind::InvalidData.into());
                                        }
                                    }
                                }
                            }
                        }
                        if k >= warm {
                            samples.push(clock.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    barrier.wait();
                    samples.sort_by(f64::total_cmp);
                    Ok(samples[samples.len() / 2])
                })
            })
            .collect();
        let p50s: Vec<f64> = handles
            .into_iter()
            .map(|h| h.join().expect("a node thread panicked"))
            .collect::<std::io::Result<_>>()?;
        Ok((p50s[0], p50s.iter().sum::<f64>() / p50s.len() as f64))
    }

    /// The round trip of `bytes` as a UDP datagram on the loopback, a blocking read each side (PERF-186): the floor of a message on this PC without the TCP stack. p50 in microseconds.
    fn udp_echo(bytes: usize, calls: usize) -> std::io::Result<f64> {
        let a = std::net::UdpSocket::bind("127.0.0.1:0")?;
        let b = std::net::UdpSocket::bind("127.0.0.1:0")?;
        a.connect(b.local_addr()?)?;
        b.connect(a.local_addr()?)?;
        for s in [&a, &b] {
            s.set_read_timeout(Some(Duration::from_secs(5)))?;
        }
        let echo = std::thread::spawn(move || {
            let mut buf = vec![0u8; 65536];
            while let Ok(len) = b.recv(&mut buf) {
                if b.send(&buf[..len]).is_err() {
                    break;
                }
            }
        });
        let frame = vec![0u8; bytes];
        let mut got = vec![0u8; bytes];
        let mut samples = Vec::with_capacity(calls);
        for k in 0..calls + calls / 10 + 20 {
            let clock = Instant::now();
            a.send(&frame)?;
            a.recv(&mut got)?;
            if k >= calls / 10 + 20 {
                samples.push(clock.elapsed().as_secs_f64() * 1e6);
            }
        }
        drop(a);
        let _ = echo.join();
        samples.sort_by(f64::total_cmp);
        Ok(samples[samples.len() / 2])
    }

    /// The three questions of PERF-186 that the loopback of this PC can answer: the UDP round trip against TCP's, a one-step swap of two nodes over TCP and UDP, and the radix-4 exchange against the butterfly and the all-to-all (4 and 8 nodes, 1 and 3 tokens).
    /// `cargo test --release -p mesh-peer --example sync-bench -- exchange_plans_lines --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn exchange_plans_lines() {
        for tokens in [1usize, 3] {
            println!(
                "udp_echo_t{tokens} {:.1}",
                udp_echo(TOKEN_BYTES * tokens, 3000).unwrap()
            );
        }
        for (n, shapes) in [
            (2usize, &["butterfly"][..]),
            (4, &["butterfly", "radix4", "alltoall"][..]),
            (8, &["butterfly", "radix4", "alltoall"][..]),
        ] {
            for tokens in [1usize, 3] {
                for shape in shapes {
                    for (udp, label) in [(false, "tcp"), (true, "udp")] {
                        let (first, mean) = direct_exchange(n, tokens, 1500, shape, udp).unwrap();
                        println!("exchange_{label}_n{n}_t{tokens}_{shape} {first:.1} {mean:.1}");
                    }
                }
            }
        }
    }

    /// A UDP port that drops a share of what it sends (permille, a deterministic generator): the loss of a real network, on the loopback (PERF-188).
    struct LossyUdp {
        inner: mesh_peer::udp_link::ConnectedUdp,
        state: u64,
        drop_permille: u64,
    }

    impl mesh_peer::udp_link::DatagramPort for LossyUdp {
        fn send(&mut self, datagram: &[u8]) -> std::io::Result<()> {
            self.state = self
                .state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (self.state >> 33) % 1000 < self.drop_permille {
                return Ok(());
            }
            self.inner.send(datagram)
        }
        fn try_recv(&mut self, buf: &mut [u8]) -> std::io::Result<Option<usize>> {
            self.inner.try_recv(buf)
        }
    }

    /// The exchange of PERF-188: the `mesh_peer::udp_link` link (AES-128-GCM, sequence numbers, acknowledgements, retransmission) over connected UDP sockets on the loopback, one thread a node, the plan of `shape`,
    /// `drop_permille` of the datagrams lost. Returns, for node 0, the p50, p99 and mean of a round in microseconds, and the retransmissions of the whole run.
    fn link_exchange(
        n: usize,
        tokens: usize,
        rounds: usize,
        shape: &str,
        drop_permille: u64,
    ) -> std::io::Result<(f64, f64, f64, u64)> {
        use mesh_peer::udp_link::{ConnectedUdp, Role, SessionKeys, UdpLink};
        use std::collections::HashMap;
        type Link = UdpLink<LossyUdp>;
        let mut links: Vec<HashMap<usize, Link>> = (0..n).map(|_| HashMap::new()).collect();
        let secret = [0x42_u8; 32];
        let mut salt = 1u64;
        for i in 0..n {
            for step in plan(shape, n, i) {
                for j in step {
                    if i < j && !links[i].contains_key(&j) {
                        let a = std::net::UdpSocket::bind("127.0.0.1:0")?;
                        let b = std::net::UdpSocket::bind("127.0.0.1:0")?;
                        a.connect(b.local_addr()?)?;
                        b.connect(a.local_addr()?)?;
                        // links of one process over its own loopback: the two nodes' numbers keep their keys apart
                        let pair = format!("sync-bench {i} {j}");
                        let mk = |socket, role, seed| {
                            UdpLink::new(
                                LossyUdp {
                                    inner: ConnectedUdp::new(socket).expect("a socket"),
                                    state: seed,
                                    drop_permille,
                                },
                                SessionKeys::for_session(&secret, pair.as_bytes(), role)
                                    .expect("keys"),
                            )
                        };
                        salt += 2;
                        links[i].insert(j, mk(a, Role::Initiator, salt));
                        links[j].insert(i, mk(b, Role::Responder, salt + 1));
                    }
                }
            }
        }
        let bytes = TOKEN_BYTES * tokens;
        let barrier = Arc::new(std::sync::Barrier::new(n));
        let handles: Vec<_> = links
            .into_iter()
            .enumerate()
            .map(|(me, mut mine)| {
                let barrier = barrier.clone();
                let steps = plan(shape, n, me);
                std::thread::spawn(move || -> std::io::Result<(Vec<f64>, u64)> {
                    let frame = vec![0u8; bytes];
                    let mut got = Vec::new();
                    let warm = rounds / 10 + 20;
                    let mut samples = Vec::with_capacity(rounds);
                    barrier.wait();
                    for k in 0..warm + rounds {
                        let clock = Instant::now();
                        for step in &steps {
                            for p in step {
                                mine.get_mut(p).expect("a link").send(&frame)?;
                            }
                            for p in step {
                                // While this link is waited on, the others are serviced: a message of ours lost on one of them is retransmitted now, not when it is next waited on (a peer may be waiting for it).
                                let mut link = mine.remove(p).expect("a link");
                                let served = {
                                    let mut serve = || -> std::io::Result<()> {
                                        for other in mine.values_mut() {
                                            other.service()?;
                                        }
                                        Ok(())
                                    };
                                    link.recv_serving(&mut got, &mut serve)
                                };
                                mine.insert(*p, link);
                                served?;
                            }
                        }
                        if k >= warm {
                            samples.push(clock.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    // No barrier here: a node waiting at one could not retransmit the message a peer is waiting for. Every link is acknowledged first, then all are serviced until everything is acknowledged, and for a moment more so that no
                    // node leaves another retransmitting.
                    for link in mine.values_mut() {
                        link.acknowledge()?;
                    }
                    let started = Instant::now();
                    while mine.values().any(|l| l.unacknowledged() > 0) {
                        for link in mine.values_mut() {
                            link.service()?;
                        }
                        if started.elapsed() > Duration::from_secs(5) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "a link was not acknowledged at the end",
                            ));
                        }
                        std::thread::yield_now();
                    }
                    let until = Instant::now() + Duration::from_millis(60);
                    while Instant::now() < until {
                        for link in mine.values_mut() {
                            link.service()?;
                        }
                        std::thread::yield_now();
                    }
                    let retransmitted = mine.values().map(|l| l.stats().retransmitted).sum();
                    Ok((samples, retransmitted))
                })
            })
            .collect();
        let mut first = Vec::new();
        let mut retransmitted = 0;
        for (i, h) in handles.into_iter().enumerate() {
            let (samples, r) = h.join().expect("a node thread panicked")?;
            retransmitted += r;
            if i == 0 {
                first = samples;
            }
        }
        let mean = first.iter().sum::<f64>() / first.len() as f64;
        first.sort_by(f64::total_cmp);
        let at = |q: f64| first[((first.len() - 1) as f64 * q).round() as usize];
        Ok((at(0.5), at(0.99), mean, retransmitted))
    }

    /// How long a blocking read of a UDP socket with a 2 ms timeout really lasts on this PC (the timeout of a retransmission).
    fn udp_timeout_accuracy() -> Vec<f64> {
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(2)))
            .unwrap();
        let mut buf = [0u8; 16];
        let mut took: Vec<f64> = (0..40)
            .map(|_| {
                let clock = Instant::now();
                let _ = socket.recv(&mut buf);
                clock.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        took.sort_by(f64::total_cmp);
        took
    }

    /// The link of PERF-188 on the loopback: the butterfly and radix-4 steps with sequence numbers, authenticated encryption and acknowledgements, at 0, 0.1, 1 and 5 percent loss (lines `link_n{n}_t{t}_{shape}_loss{permille} p50 p99 mean retransmissions`), and the accuracy of a 2 ms socket timeout.
    /// `cargo test --release -p mesh-peer --example sync-bench -- link_lines --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn link_lines() {
        let took = udp_timeout_accuracy();
        println!(
            "udp_timeout_2ms_took_ms min {:.2} p50 {:.2} p90 {:.2} max {:.2}",
            took[0],
            took[took.len() / 2],
            took[took.len() * 9 / 10],
            took[took.len() - 1]
        );
        for (n, shapes) in [
            (2usize, &["butterfly"][..]),
            (4, &["butterfly", "radix4"][..]),
            (8, &["butterfly"][..]),
        ] {
            for tokens in [1usize, 3] {
                for shape in shapes {
                    for loss in [0u64, 1, 10, 50] {
                        let rounds = if loss == 0 { 1500 } else { 600 };
                        match link_exchange(n, tokens, rounds, shape, loss) {
                            Ok((p50, p99, mean, re)) => println!(
                                "link_n{n}_t{tokens}_{shape}_loss{loss} {p50:.1} {p99:.1} {mean:.1} {re}"
                            ),
                            Err(e) => println!("link_n{n}_t{tokens}_{shape}_loss{loss} FAILED {e}"),
                        }
                    }
                }
            }
        }
    }

    /// The link and the raw UDP exchange side by side, in the same machine state (PERF-188): lines `link_vs_raw_n{n}_t1_butterfly link_p50 link_mean raw_first raw_mean`.
    /// `cargo test --release -p mesh-peer --example sync-bench -- link_vs_raw_lines --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn link_vs_raw_lines() {
        // `LINK_NODES=2,4` limits the sizes (a run pinned to two CPUs cannot hold eight spinning nodes).
        let sizes: Vec<usize> = std::env::var("LINK_NODES")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![2, 4, 8]);
        for n in sizes {
            for _ in 0..2 {
                let (p50, _, mean, _) = link_exchange(n, 1, 1500, "butterfly", 0).unwrap();
                let (first, raw_mean) = direct_exchange(n, 1, 1500, "butterfly", true).unwrap();
                println!(
                    "link_vs_raw_n{n}_t1_butterfly {p50:.1} {mean:.1} {first:.1} {raw_mean:.1}"
                );
            }
        }
    }

    /// The plans and the exchange run to the end over TCP and UDP (a check, short).
    #[test]
    fn the_exchange_plans_run_to_the_end() {
        assert_eq!(plan("butterfly", 8, 5), vec![vec![4], vec![7], vec![1]]);
        assert_eq!(plan("radix4", 16, 5), vec![vec![4, 7, 6], vec![1, 13, 9]]);
        assert_eq!(plan("radix4", 8, 5), vec![vec![4, 7, 6], vec![1]]);
        assert_eq!(plan("alltoall", 4, 2), vec![vec![0, 1, 3]]);
        for shape in ["butterfly", "radix4", "alltoall"] {
            for udp in [false, true] {
                let (first, mean) = direct_exchange(4, 1, 30, shape, udp).unwrap();
                assert!(first > 0.0 && mean > 0.0, "{shape} udp {udp}");
            }
        }
    }

    /// The leanest butterfly on this PC (PERF-183), blocking and spinning, for 4 and 8 nodes and 1, 3, 5 tokens: lines `direct_butterfly_n8_t1_block node0_p50 mean_p50`.
    /// `cargo test --release -p mesh-peer --example sync-bench -- direct_butterfly_lines --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn direct_butterfly_lines() {
        for n in [4usize, 8] {
            for tokens in [1usize, 3, 5] {
                for (spin, label) in [(false, "block"), (true, "spin")] {
                    let (first, mean) = direct_butterfly(n, tokens, 2000, spin).unwrap();
                    println!("direct_butterfly_n{n}_t{tokens}_{label} {first:.1} {mean:.1}");
                }
            }
        }
    }

    /// The leanest butterfly runs and every node finishes (a check, short).
    #[test]
    fn the_direct_butterfly_runs_to_the_end() {
        let (first, mean) = direct_butterfly(4, 1, 50, false).unwrap();
        assert!(first > 0.0 && mean > 0.0);
        let (first, _) = direct_butterfly(8, 2, 30, true).unwrap();
        assert!(first > 0.0);
    }

    /// A rehearsal on one machine (PERF-180): `SYNC_BENCH_NODES` nodes (8 by default) on the loopback, each on its own thread, and the line of every node printed; `SYNC_BENCH_ONLY`, `SYNC_BENCH_SLEEP` and `SYNC_BENCH_SCALE` apply.
    /// `cargo test --release -p mesh-peer --example sync-bench -- loopback_lines --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn loopback_lines() {
        let n: usize = std::env::var("SYNC_BENCH_NODES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        for line in mesh(n, 1) {
            println!("{line}");
        }
    }

    #[test]
    fn the_list_of_cases_is_the_same_for_every_node_and_names_are_unique() {
        let list = cases(1);
        let mut names: Vec<&str> = list.iter().map(|c| c.name.as_str()).collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count);
        // 3 groups x 3 sizes x 2 works x 3 exchanges (star, all-to-all, butterfly), 4 expert cases, 8 layer cases, 4 sleeping.
        assert_eq!(count, 54 + 4 + 8 + 4);
        assert!(list.iter().all(|c| c.group <= 16 && c.rounds >= 30));
        assert_eq!(cases(40).iter().map(|c| c.rounds).max(), Some(37));
    }

    #[test]
    fn four_nodes_run_every_case_in_step_and_each_reports_what_it_measured() {
        let lines = mesh(4, 60);
        assert_eq!(lines.len(), 4);
        // The hub measures the stars, the expert asks and the layers with a hub; every node of the group the all-to-alls.
        assert!(lines[0].contains("\"star_n4_t1_w0\":{\"n\":"));
        assert!(!lines[1].contains("\"star_n4_t1_w0\""));
        for line in &lines {
            assert!(line.starts_with("{\"schema\":\"mesh-sync-bench-v1\""));
            assert_eq!(line.matches('{').count(), line.matches('}').count());
            assert!(line.contains("\"alltoall_n4_t1_w35\":{\"n\":"));
            assert!(line.contains("\"butterfly_n4_t1_w35\":{\"n\":"));
            // The groups larger than the ring are not run, and the nodes outside a smaller group measure nothing.
            assert!(!line.contains("_n8_"));
            assert!(!line.contains("_n16_"));
        }
    }

    #[test]
    fn a_smaller_group_leaves_the_other_nodes_waiting_at_the_barriers_and_measuring_nothing() {
        let lines = mesh(8, 120);
        assert!(lines[7].contains("\"alltoall_n8_t1_w0\""));
        // The layers need eight nodes: the hub measures the one with a hub, every node of the group the one without.
        assert!(
            lines[0].contains("\"layer_star_n8_t1\":{\"n\":")
                && !lines[7].contains("\"layer_star_n8_t1\"")
        );
        assert!(
            lines[0].contains("\"layer_mesh_n8_t1\":{\"n\":")
                && lines[7].contains("\"layer_mesh_n8_t1\":{\"n\":")
        );
        assert!(!lines[7].contains("\"alltoall_n4_t1_w0\""));
        assert!(lines[3].contains("\"alltoall_n4_t1_w0\""));
        assert!(
            !lines[0].contains("\"experts_n9_t1_w70\""),
            "a group of nine does not exist in a ring of eight"
        );
    }

    #[test]
    fn the_cost_of_the_record_layer_is_reported_for_every_shape() {
        let text = tls_cost(60).unwrap();
        assert!(text.starts_with("{\"schema\":\"mesh-tls-cost-v1\""));
        for shape in [
            "partial_1token",
            "decode_ask",
            "partial_5tokens",
            "partial_8tokens",
        ] {
            assert!(
                text.contains(&format!("\"{shape}\":{{\"request\":")),
                "{shape}"
            );
        }
        assert!(text.contains("TLS13_"), "{text}");
        // The same round trip with a spinning waiter (PERF-181) is reported next to the blocking one.
        assert_eq!(text.matches("\"raw_spin\":{\"n\":").count(), 4, "{text}");
        assert_eq!(text.matches('{').count(), text.matches('}').count());
    }
}
