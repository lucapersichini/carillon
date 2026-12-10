//! A ring of owners of a SYNTHETIC hybrid Mamba-2 / squared-ReLU MoE model (the geometry of Nemotron 3 Nano, made-up weights) on one PC (PERF-190): each node is a thread that runs its share of every layer with the
//! engine's kernels (the squared-ReLU expert kernel of PERF-187 among them) and then all-reduces the layer's partial output with the others over the reliable authenticated UDP link of PERF-188 (AES-128-GCM,
//! a butterfly: `allreduce::butterfly_sum`, the same bits on every node). It is the first run in which the kernels, the link and the butterfly are in one loop with the data flowing through them.
//!
//! What it checks: a ring pass equals the same nodes run one after the other in one thread and summed with `tree_sum_reference`, bit for bit, on every node, for several passes (the `check` mode).
//! What it times: a pass of the ring (the milliseconds a token costs this ring), split into the nodes' compute and the exchange (which includes waiting for the slowest node), and the same nodes without any exchange
//! (the `compute` mode: what sharing one PC's memory and cores costs them).
//! What it is not: separate PCs. The nodes share this PC's memory bandwidth and cores, so their compute is slower than a PC of their own would give; the network is the loopback (no wire, no latency, no loss); the
//! weights are made up; one thread a node in the thread modes (the parked pool of the expert kernels is shared by a process).
//!
//! The `procs` mode (PERF-191) is one PROCESS a node, so that each node has its own pool of expert workers and its own dense threads (`HYBRID_DENSE_THREADS`, `HYBRID_EXPERT_THREADS`, 1 to 4, 2 each by default on a PC with 4 or more CPUs): the parent computes
//! (or reads from a cache file) the reference hashes of the nodes run one after the other with one thread, starts the nodes, which find each other through port files in a work directory (`HYBRID_WORK`) and run the
//! passes over the UDP link, and compares every node's hash of every checked pass with the reference, so that the multi-thread kernels are checked for the same bits too. `HYBRID_MASKS` (hex masks, comma
//! separated, one a node) pins each node to logical CPUs (Windows). With one node there is no exchange: the owner alone at that many threads.
//!
//! `HYBRID_NODES` (2), `HYBRID_ROWS` (1), `HYBRID_PASSES` (10, the first two not counted), `HYBRID_CHECK_PASSES` (3), `HYBRID_POSITIONS` (256: a context of 2,048 split among 8 owners), `HYBRID_ZERO` (0.909: the census's
//! fraction of zero neurons), `HYBRID_COPIES` (3), `HYBRID_MODE` (`all`, `check`, `compute`, `ring` or `procs`). About 2.1 GB a node.
//! `cargo run --release -p mesh-peer --example hybrid-ring-bench`
use mesh_engine::allreduce::{DEFAULT_WIRE, Wire, butterfly_sum_wire, tree_sum_reference_wire};
use mesh_engine::hybrid_owner::{
    HybridNode, IntParts, LAYERS, PATTERN, ROW_VALUES, RingPass, default_expert_threads,
    default_threads,
};
use mesh_engine::read_ahead::ReadAheadGate;
use mesh_peer::fast_core;
use mesh_peer::udp_exchange::{UdpExchange, loopback_mesh};
use mesh_peer::udp_link::greet_sockets;
use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Barrier;
use std::time::{Duration, Instant};

fn wire_name() -> &'static str {
    match wire() {
        Wire::F32 => "f32",
        Wire::F16 => "f16",
        Wire::Q8 => "q8",
        Wire::Q6 => "q6",
        Wire::Q4 => "q4",
        Wire::Fine(_) => "fine",
    }
}

/// The wire of the run: `HYBRID_WIRE` = `q8`, `f16` or `f32`, the ring's default (`DEFAULT_WIRE`: the 8-bit blocks, the owner's decision of 2026-11-26) when it is not set.
fn wire() -> Wire {
    static WIRE: std::sync::OnceLock<Wire> = std::sync::OnceLock::new();
    *WIRE.get_or_init(|| match std::env::var("HYBRID_WIRE").as_deref() {
        Ok("f32") => Wire::F32,
        Ok("f16") => Wire::F16,
        Ok("q8") => Wire::Q8,
        _ => DEFAULT_WIRE,
    })
}

/// FNV-1a of the bits of a vector: a pass's final stream, for comparing runs.
fn hash_bits(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

struct NodeRun {
    /// per pass: wall ms, compute ms, exchange ms
    passes: Vec<(f64, f64, f64)>,
    /// per pass: the hash of the final residual stream
    hashes: Vec<u64>,
    /// per pass and layer (pass-major): microseconds of the layer's compute and of its exchange, to tell the wait for the slowest node from the transport
    layer_us: Vec<(f32, f32)>,
    /// per pass and layer: the logical CPU the node's own thread ran on when the layer began, when its exchange began and when it ended (255 where it is not known)
    layer_cpu: Vec<[u8; 3]>,
}

/// The logical CPU this thread is running on now (Windows: `GetCurrentProcessorNumber`, no system call).
#[cfg(windows)]
fn current_cpu() -> u8 {
    unsafe extern "system" {
        fn GetCurrentProcessorNumber() -> u32;
    }
    // SAFETY: a kernel32 call without arguments.
    unsafe { GetCurrentProcessorNumber() }.min(254) as u8
}

#[cfg(not(windows))]
fn current_cpu() -> u8 {
    255
}

/// Reads the weights of a layer into the cache while the node waits for the exchange of the layer before (`HYBRID_PREFETCH=1`, PERF-196): a thread that, asked for layer `li`, touches one value of every 64 bytes of the
/// weights `HybridNode::prefetch_plan` names for it. The newest request wins. It reads nothing the compute does not read next, writes nothing, changes no bit.
struct Prefetcher {
    tx: Option<std::sync::mpsc::Sender<usize>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Prefetcher {
    fn new(plan: Vec<Vec<std::sync::Arc<[u16]>>>) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<usize>();
        let handle = std::thread::spawn(move || {
            let mut sink = 0_u64;
            while let Some(mut li) = recv_spin(&rx) {
                while let Ok(newer) = rx.try_recv() {
                    li = newer;
                }
                for weights in &plan[li] {
                    for line in weights.chunks(32) {
                        sink = sink.wrapping_add(u64::from(line[0]));
                    }
                }
            }
            std::hint::black_box(sink);
        });
        Self {
            tx: Some(tx),
            handle: Some(handle),
        }
    }

    fn request(&self, layer: usize) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(layer);
        }
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Busy-waits `micros` microseconds: a stand-in for the exchange of a ring of more PCs than this one can run (`HYBRID_FAKE_WAIT_US`).
fn spin_for(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// One node's passes: every layer's partial, all-reduced over `exchange` (or kept local when there is none), mixed into the stream.
fn run_node(
    me: usize,
    n: usize,
    node: &mut HybridNode,
    mut exchange: Option<&mut UdpExchange>,
    cfg: RingPass,
    passes: usize,
    barrier: &Barrier,
) -> Result<NodeRun, String> {
    let mut out = vec![0_f32; cfg.rows * ROW_VALUES];
    let mut run = NodeRun {
        passes: Vec::new(),
        hashes: Vec::new(),
        layer_us: Vec::new(),
        layer_cpu: Vec::new(),
    };
    barrier.wait();
    // `HYBRID_FAKE_WAIT_US`: a wait after every layer's exchange (the exchange of a ring of 16 PCs is 4 steps of about 55 us); `HYBRID_PREFETCH=1`: the next layer's known weights are read into the cache meanwhile
    let fake_wait = env_usize("HYBRID_FAKE_WAIT_US", 0) as u64;
    // 1: a helper thread reads the next layer's weights (into the shared cache); 2: the pool threads that will compute the next layer touch their own parts, in the wait window
    let prefetch_mode = prefetch_mode();
    let prefetcher = (prefetch_mode == 1).then(|| Prefetcher::new(node.prefetch_plan()));
    let gate = ReadAheadGate::new();
    let read_ahead_lines = env_usize("HYBRID_READ_AHEAD_LINES", 64);
    for p in 0..passes {
        let mut st = node
            .begin(cfg, 1000 + p as u64)
            .map_err(|e| e.to_string())?;
        let started = Instant::now();
        let (mut compute, mut exchanged) = (Duration::ZERO, Duration::ZERO);
        for li in 0..LAYERS {
            let t0 = Instant::now();
            let cpu0 = current_cpu();
            node.layer(li, &mut st, &mut out)
                .map_err(|e| e.to_string())?;
            let t1 = Instant::now();
            let cpu1 = current_cpu();
            if let Some(prefetcher) = &prefetcher {
                prefetcher.request((li + 1) % LAYERS);
            }
            if prefetch_mode == 2 {
                node.prefetch_layer((li + 1) % LAYERS, cfg.dense_threads, cfg.expert_threads);
            }
            // 3, the adaptive read-ahead: the pool workers read their parts until the exchange is over, this thread reads its own between two polls of the socket (and of the wait)
            let mut cursor = (prefetch_mode == 3).then(|| {
                node.read_ahead(
                    (li + 1) % LAYERS,
                    cfg.dense_threads,
                    cfg.expert_threads,
                    &gate,
                )
            });
            if let Some(ex) = exchange.as_deref_mut() {
                ex.set_read_ahead(cursor.take());
                let result = butterfly_sum_wire(me, n, &mut out, ex, wire());
                cursor = ex.take_read_ahead();
                if let Err(e) = result {
                    return Err(ex.describe_failure(me, e));
                }
            }
            if fake_wait > 0 {
                // the wait counts from the end of the layer, whatever the exchange took of it
                let until = t1 + Duration::from_micros(fake_wait);
                while Instant::now() < until {
                    match cursor.as_mut() {
                        Some(c) => {
                            c.step(read_ahead_lines);
                        }
                        None => std::hint::spin_loop(),
                    }
                }
            }
            if prefetch_mode == 3 {
                // the exchange is over: whatever the workers are still reading stops
                gate.cancel();
            }
            let t2 = Instant::now();
            let cpu2 = current_cpu();
            st.advance(&out);
            compute += t1 - t0;
            exchanged += t2 - t1;
            run.layer_us.push((
                (t1 - t0).as_secs_f64() as f32 * 1e6,
                (t2 - t1).as_secs_f64() as f32 * 1e6,
            ));
            run.layer_cpu.push([cpu0, cpu1, cpu2]);
        }
        let t0 = Instant::now();
        std::hint::black_box(node.head(&st));
        compute += t0.elapsed();
        let wall = started.elapsed();
        run.passes.push((
            wall.as_secs_f64() * 1e3,
            compute.as_secs_f64() * 1e3,
            exchanged.as_secs_f64() * 1e3,
        ));
        run.hashes.push(hash_bits(&st.x));
    }
    Ok(run)
}

/// `HYBRID_EXCH_THREAD=1` (the `whole` schedule): the exchange of a layer runs on a thread of its own, taking the fast core, while the node's own thread does what it can in the meantime: with `HYBRID_PREFETCH=2` it has the
/// pool threads read the next layer's projection weights into the caches of the cores that will compute them (PERF-196). `HYBRID_FAKE_WAIT_US` makes the exchange last at least that long (the exchange of a ring of more PCs).
fn exch_thread() -> bool {
    env_usize("HYBRID_EXCH_THREAD", 0) == 1
}

/// `run_node` with the exchange on its own thread (see `exch_thread`). The bits are those of `run_node`: only when things run changes.
fn run_node_exch_thread(
    me: usize,
    n: usize,
    node: &mut HybridNode,
    exchange: Option<&mut UdpExchange>,
    cfg: RingPass,
    passes: usize,
    pin_exchange: bool,
) -> Result<NodeRun, String> {
    let fake_wait = env_usize("HYBRID_FAKE_WAIT_US", 0) as u64;
    let prefetch = prefetch_mode() == 2;
    let mut out = vec![0_f32; cfg.rows * ROW_VALUES];
    let mut run = NodeRun {
        passes: Vec::new(),
        hashes: Vec::new(),
        layer_us: Vec::new(),
        layer_cpu: Vec::new(),
    };
    let outcome: Result<(), String> = std::thread::scope(|s| {
        let (job_tx, job_rx) = std::sync::mpsc::channel::<Vec<f32>>();
        let (res_tx, res_rx) = std::sync::mpsc::channel::<Result<Vec<f32>, String>>();
        let worker = s.spawn(move || {
            let mut exchange = exchange;
            if pin_exchange {
                let _ = fast_core::pin_to_fastest_core(me);
            }
            while let Some(mut v) = recv_spin_for(&job_rx, 3000) {
                let started = Instant::now();
                let r = match exchange.as_deref_mut() {
                    Some(ex) => match butterfly_sum_wire(me, n, &mut v, ex, wire()) {
                        Ok(()) => Ok(v),
                        Err(e) => Err(ex.describe_failure(me, e)),
                    },
                    None => Ok(v),
                };
                if fake_wait > 0 {
                    spin_for(fake_wait.saturating_sub(started.elapsed().as_micros() as u64));
                }
                let failed = r.is_err();
                if res_tx.send(r).is_err() || failed {
                    break;
                }
            }
        });
        let result = (|| -> Result<(), String> {
            for p in 0..passes {
                let mut st = node
                    .begin(cfg, 1000 + p as u64)
                    .map_err(|e| e.to_string())?;
                let started = Instant::now();
                let (mut compute, mut exchanged) = (Duration::ZERO, Duration::ZERO);
                for li in 0..LAYERS {
                    let t0 = Instant::now();
                    node.layer(li, &mut st, &mut out)
                        .map_err(|e| e.to_string())?;
                    let t1 = Instant::now();
                    job_tx
                        .send(out.clone())
                        .map_err(|_| "the exchange thread ended".to_string())?;
                    if prefetch {
                        node.prefetch_layer(
                            (li + 1) % LAYERS,
                            cfg.dense_threads,
                            cfg.expert_threads,
                        );
                    }
                    let sum = recv_spin_for(&res_rx, 3000)
                        .ok_or_else(|| "the exchange thread ended".to_string())??;
                    let t2 = Instant::now();
                    out.copy_from_slice(&sum);
                    st.advance(&out);
                    compute += t1 - t0;
                    exchanged += t2 - t1;
                    run.layer_us.push((
                        (t1 - t0).as_secs_f64() as f32 * 1e6,
                        (t2 - t1).as_secs_f64() as f32 * 1e6,
                    ));
                    run.layer_cpu.push([255; 3]);
                }
                let t0 = Instant::now();
                std::hint::black_box(node.head(&st));
                compute += t0.elapsed();
                run.passes.push((
                    started.elapsed().as_secs_f64() * 1e3,
                    compute.as_secs_f64() * 1e3,
                    exchanged.as_secs_f64() * 1e3,
                ));
                run.hashes.push(hash_bits(&st.x));
            }
            Ok(())
        })();
        drop(job_tx);
        let _ = worker.join();
        result
    });
    outcome?;
    Ok(run)
}

/// The nodes as threads, with the links (or without any exchange); the runs of every node, in node order.
fn run_threads(
    nodes: &mut [HybridNode],
    cfg: RingPass,
    passes: usize,
    exchanged: bool,
) -> Result<Vec<NodeRun>, String> {
    let n = nodes.len();
    let mut exchanges = if exchanged {
        loopback_mesh(n).map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let barrier = Barrier::new(n);
    let results: Vec<Result<NodeRun, String>> = std::thread::scope(|s| {
        let mut ex_iter = exchanges.iter_mut();
        let handles: Vec<_> = nodes
            .iter_mut()
            .enumerate()
            .map(|(me, node)| {
                let ex = if exchanged { ex_iter.next() } else { None };
                let barrier = &barrier;
                s.spawn(move || {
                    let mut ex = ex;
                    let run = run_node(me, n, node, ex.as_deref_mut(), cfg, passes, barrier);
                    // the link is finished only after a good run: after an error the peers are not waited for
                    if run.is_ok()
                        && let Some(ex) = ex
                    {
                        ex.finish().map_err(|e| e.to_string())?;
                    }
                    run
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("a node panicked".to_string()))
            })
            .collect()
    });
    results.into_iter().collect()
}

/// The same nodes run one after the other in this thread, each layer's partials summed in the order of a balanced tree (`tree_sum_reference`): the hash of every node's stream after every pass.
fn reference(
    nodes: &mut [HybridNode],
    cfg: RingPass,
    passes: usize,
) -> Result<Vec<Vec<u64>>, String> {
    let n = nodes.len();
    let mut hashes = vec![Vec::new(); n];
    for p in 0..passes {
        let mut states: Vec<_> = nodes
            .iter()
            .map(|node| node.begin(cfg, 1000 + p as u64).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        for li in 0..LAYERS {
            let mut parts = Vec::with_capacity(n);
            for (node, st) in nodes.iter_mut().zip(states.iter_mut()) {
                let mut out = vec![0_f32; cfg.rows * ROW_VALUES];
                node.layer(li, st, &mut out).map_err(|e| e.to_string())?;
                parts.push(out);
            }
            let sum = tree_sum_reference_wire(&parts, wire()).map_err(|e| e.to_string())?;
            for st in states.iter_mut() {
                st.advance(&sum);
            }
        }
        for (i, st) in states.iter().enumerate() {
            hashes[i].push(hash_bits(&st.x));
        }
    }
    Ok(hashes)
}

/// How a pass is scheduled (`HYBRID_SCHEDULE`, `procs` mode): `whole` (the rows of the pass together, the exchange of a layer blocks the node), `halves` (the pass cut in two halves of rows, a layer's two halves run one
/// after the other, each exchanged before the next starts: the cost of the cut alone) or `overlap` (the same halves, but the exchange of one half runs on a thread of its own while the node computes the other half).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Whole,
    Halves,
    Overlap,
}

fn schedule() -> Schedule {
    static SCHEDULE: std::sync::OnceLock<Schedule> = std::sync::OnceLock::new();
    *SCHEDULE.get_or_init(|| match std::env::var("HYBRID_SCHEDULE").as_deref() {
        Ok("halves") => Schedule::Halves,
        Ok("overlap") => Schedule::Overlap,
        _ => Schedule::Whole,
    })
}

fn schedule_name() -> &'static str {
    match schedule() {
        Schedule::Whole => "whole",
        Schedule::Halves => "halves",
        Schedule::Overlap => "overlap",
    }
}

/// The two halves of a pass of `cfg.rows` rows (at least 2): the first has the lower half of the rows.
fn halves_of(cfg: RingPass) -> (RingPass, RingPass) {
    let first = cfg.rows / 2;
    (
        RingPass { rows: first, ..cfg },
        RingPass {
            rows: cfg.rows - first,
            ..cfg
        },
    )
}

/// FNV-1a over several vectors one after the other: the final streams of the two halves of a pass.
fn hash_halves(a: &[f32], b: &[f32]) -> u64 {
    a.iter().chain(b).fold(0xcbf2_9ce4_8422_2325_u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The nodes of the `halves` and `overlap` schedules run one after the other in this thread, layer by layer, the first half then the second, each layer's partials of a half summed as a tree on the wire: the hash of every
/// node's two final streams after every pass. The overlap changes WHEN things run, not what is computed or summed, so both schedules must give these bits.
fn reference_halves(
    nodes: &mut [HybridNode],
    cfg: RingPass,
    passes: usize,
) -> Result<Vec<Vec<u64>>, String> {
    let n = nodes.len();
    let (cfg_a, cfg_b) = halves_of(cfg);
    let mut hashes = vec![Vec::new(); n];
    for p in 0..passes {
        let begin = |nodes: &[HybridNode], half: RingPass, seed: u64| {
            nodes
                .iter()
                .map(|node| node.begin(half, seed).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, String>>()
        };
        let mut states_a = begin(nodes, cfg_a, 1000 + p as u64)?;
        let mut states_b = begin(nodes, cfg_b, 5000 + p as u64)?;
        for li in 0..LAYERS {
            for (half, states) in [(cfg_a, &mut states_a), (cfg_b, &mut states_b)] {
                let mut parts = Vec::with_capacity(n);
                for (node, st) in nodes.iter_mut().zip(states.iter_mut()) {
                    let mut out = vec![0_f32; half.rows * ROW_VALUES];
                    node.layer(li, st, &mut out).map_err(|e| e.to_string())?;
                    parts.push(out);
                }
                let sum = tree_sum_reference_wire(&parts, wire()).map_err(|e| e.to_string())?;
                for st in states.iter_mut() {
                    st.advance(&sum);
                }
            }
        }
        for i in 0..n {
            hashes[i].push(hash_halves(&states_a[i].x, &states_b[i].x));
        }
    }
    Ok(hashes)
}

/// Receives, spinning for a moment before it sleeps: a wake-up from a blocking wait costs tens of microseconds, the exchange of a half is shorter than that.
fn recv_spin<T>(rx: &std::sync::mpsc::Receiver<T>) -> Option<T> {
    recv_spin_for(rx, 300)
}

/// `recv_spin` with the time to spin before sleeping: a thread that must answer within microseconds (the exchange thread, the node's wait for it) spins for milliseconds, so that it is never asleep during a pass.
fn recv_spin_for<T>(rx: &std::sync::mpsc::Receiver<T>, micros: u64) -> Option<T> {
    let until = Instant::now() + Duration::from_micros(micros);
    loop {
        match rx.try_recv() {
            Ok(v) => return Some(v),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        if Instant::now() >= until {
            break;
        }
        std::hint::spin_loop();
    }
    rx.recv().ok()
}

/// One node's passes in two halves of rows (see `Schedule`). Without an exchange (one node) the partial is the sum and nothing overlaps. `overlap`: a thread of the node does the exchanges, in the order the halves are
/// submitted (the first half of layer 0, the second half of layer 0, the first half of layer 1, ...: the same order on every node, so the messages of a link match); the node computes the second half of a layer while the
/// first half's sum is being exchanged, and the first half of the next layer while the second half's is. `pin_exchange`: that thread takes the fast core (`fast_core`).
#[allow(clippy::too_many_arguments)]
fn run_node_halves(
    me: usize,
    n: usize,
    node: &mut HybridNode,
    exchange: Option<&mut UdpExchange>,
    cfg: RingPass,
    passes: usize,
    overlap: bool,
    pin_exchange: bool,
) -> Result<NodeRun, String> {
    let (cfg_a, cfg_b) = halves_of(cfg);
    let mut out_a = vec![0_f32; cfg_a.rows * ROW_VALUES];
    let mut out_b = vec![0_f32; cfg_b.rows * ROW_VALUES];
    let mut run = NodeRun {
        passes: Vec::new(),
        hashes: Vec::new(),
        layer_us: Vec::new(),
        layer_cpu: Vec::new(),
    };
    let fail = |ex: &mut UdpExchange, e: mesh_engine::EngineError| ex.describe_failure(me, e);
    let finish_pass = |run: &mut NodeRun,
                       node: &HybridNode,
                       st_a: &mesh_engine::hybrid_owner::PassState,
                       st_b: &mesh_engine::hybrid_owner::PassState,
                       started: Instant,
                       compute: Duration,
                       exchanged: Duration,
                       head_time: &mut Duration| {
        // the head's weights are read once for the rows of both halves
        let t0 = Instant::now();
        let mut x = st_a.x.clone();
        x.extend_from_slice(&st_b.x);
        std::hint::black_box(node.head_of(&x, cfg.rows, cfg.dense_threads));
        *head_time = t0.elapsed();
        let wall = started.elapsed();
        run.passes.push((
            wall.as_secs_f64() * 1e3,
            (compute + *head_time).as_secs_f64() * 1e3,
            exchanged.as_secs_f64() * 1e3,
        ));
        run.hashes.push(hash_halves(&st_a.x, &st_b.x));
    };
    let mut head_time = Duration::ZERO;
    if !overlap || exchange.is_none() {
        // the halves one after the other, each exchanged on the node's own thread before the next starts
        let mut exchange = exchange;
        for p in 0..passes {
            let mut st_a = node
                .begin(cfg_a, 1000 + p as u64)
                .map_err(|e| e.to_string())?;
            let mut st_b = node
                .begin(cfg_b, 5000 + p as u64)
                .map_err(|e| e.to_string())?;
            let started = Instant::now();
            let (mut compute, mut exchanged) = (Duration::ZERO, Duration::ZERO);
            for li in 0..LAYERS {
                let (mut layer_compute, mut layer_exchange) = (Duration::ZERO, Duration::ZERO);
                for (st, out) in [(&mut st_a, &mut out_a), (&mut st_b, &mut out_b)] {
                    let t0 = Instant::now();
                    node.layer(li, st, out).map_err(|e| e.to_string())?;
                    let t1 = Instant::now();
                    if let Some(ex) = exchange.as_deref_mut()
                        && let Err(e) = butterfly_sum_wire(me, n, out, ex, wire())
                    {
                        return Err(fail(ex, e));
                    }
                    let t2 = Instant::now();
                    st.advance(out);
                    layer_compute += t1 - t0;
                    layer_exchange += t2 - t1;
                }
                compute += layer_compute;
                exchanged += layer_exchange;
                run.layer_us.push((
                    layer_compute.as_secs_f64() as f32 * 1e6,
                    layer_exchange.as_secs_f64() as f32 * 1e6,
                ));
                run.layer_cpu.push([255; 3]);
            }
            finish_pass(
                &mut run,
                node,
                &st_a,
                &st_b,
                started,
                compute,
                exchanged,
                &mut head_time,
            );
        }
        return Ok(run);
    }
    let ex = exchange.expect("an exchange");
    let outcome: Result<(), String> = std::thread::scope(|s| {
        let (job_tx, job_rx) = std::sync::mpsc::channel::<Vec<f32>>();
        let (res_tx, res_rx) = std::sync::mpsc::channel::<Result<Vec<f32>, String>>();
        let worker = s.spawn(move || {
            if pin_exchange {
                let _ = fast_core::pin_to_fastest_core(me);
            }
            while let Some(mut v) = recv_spin(&job_rx) {
                let r = match butterfly_sum_wire(me, n, &mut v, ex, wire()) {
                    Ok(()) => Ok(v),
                    Err(e) => Err(fail(ex, e)),
                };
                let failed = r.is_err();
                if res_tx.send(r).is_err() || failed {
                    break;
                }
            }
        });
        let wait = |waited: &mut Duration| -> Result<Vec<f32>, String> {
            let t = Instant::now();
            let r = recv_spin(&res_rx).ok_or_else(|| "the exchange thread ended".to_string())?;
            *waited += t.elapsed();
            r
        };
        let result = (|| -> Result<(), String> {
            for p in 0..passes {
                let mut st_a = node
                    .begin(cfg_a, 1000 + p as u64)
                    .map_err(|e| e.to_string())?;
                let mut st_b = node
                    .begin(cfg_b, 5000 + p as u64)
                    .map_err(|e| e.to_string())?;
                let started = Instant::now();
                let (mut compute, mut exchanged) = (Duration::ZERO, Duration::ZERO);
                let send = |v: &[f32]| {
                    job_tx
                        .send(v.to_vec())
                        .map_err(|_| "the exchange thread ended".to_string())
                };
                for li in 0..LAYERS {
                    let mut waited = Duration::ZERO;
                    let t0 = Instant::now();
                    node.layer(li, &mut st_a, &mut out_a)
                        .map_err(|e| e.to_string())?;
                    let mut layer_compute = t0.elapsed();
                    send(&out_a)?;
                    if li > 0 {
                        // the second half of the previous layer was exchanged while the first half of this one was computed
                        let sum = wait(&mut waited)?;
                        st_b.advance(&sum);
                    }
                    let t1 = Instant::now();
                    node.layer(li, &mut st_b, &mut out_b)
                        .map_err(|e| e.to_string())?;
                    layer_compute += t1.elapsed();
                    send(&out_b)?;
                    // the first half's sum was exchanged while the second half was computed
                    let sum = wait(&mut waited)?;
                    st_a.advance(&sum);
                    compute += layer_compute;
                    exchanged += waited;
                    run.layer_us.push((
                        layer_compute.as_secs_f64() as f32 * 1e6,
                        waited.as_secs_f64() as f32 * 1e6,
                    ));
                    run.layer_cpu.push([255; 3]);
                }
                let mut waited = Duration::ZERO;
                let sum = wait(&mut waited)?;
                st_b.advance(&sum);
                exchanged += waited;
                if let Some(last) = run.layer_us.last_mut() {
                    last.1 += waited.as_secs_f64() as f32 * 1e6;
                }
                finish_pass(
                    &mut run,
                    node,
                    &st_a,
                    &st_b,
                    started,
                    compute,
                    exchanged,
                    &mut head_time,
                );
            }
            Ok(())
        })();
        drop(job_tx);
        let _ = worker.join();
        result
    });
    outcome?;
    Ok(run)
}

/// The BASE of the ring (ADR 0101, PERF-198): the levers that gained in every measurement are on unless an experiment turns them off (`HYBRID_PREFETCH=0`, `HYBRID_PLACEMENT=off`, `HYBRID_DENSE_THREADS=1`,
/// `HYBRID_EXPERT_THREADS=1`, `HYBRID_WIRE=f32`, `HYBRID_INT_UP=0`): the adaptive read-ahead (3), the node's thread on a core of the fastest class, 2 dense threads on a PC with at least 4 logical CPUs and one expert thread with the integer kernel
/// (two with BF16 experts), the FP16 wire, the integer kernel on the slices, the shared expert, the attention and the Mamba-2 projections (6 bits).
fn prefetch_mode() -> usize {
    env_usize("HYBRID_PREFETCH", 3)
}

/// The routed experts as NEURON SLICES (PERF-200, PERF-201), the base of the ring: every node computes its 1/16 of the neurons of every distinct expert of the pass, instead of the busiest owner's whole experts of 3 copies.
/// Measured in the ring: the owner alone 17 percent shorter at one row (compute -4.7 ms), 3 to 10 at 2 to 6 rows, two nodes on one PC 23 to 29 percent shorter, the same exactness check. A node holds 3.7 GB of slices (the
/// real design; the copies' bench node holds 2 GB of aliased experts), so with more than 2 nodes on one PC the default stays the copies design (`HYBRID_SLICED=1` to force the slices, `0` for the copies).
fn sliced() -> bool {
    match std::env::var("HYBRID_SLICED").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => env_usize("HYBRID_NODES", 2) <= 2,
    }
}

/// `HYBRID_LOWBIT_UP=4` (build with `--features lowbit`, PERF-204): the routed slices compute their up projection from a copy at that many bits (2 to 5); 0 or unset: BF16. An approximation of the model, not its bits.
fn lowbit_up() -> u8 {
    env_usize("HYBRID_LOWBIT_UP", 0) as u8
}

/// THE INTEGER KERNEL (PERF-206, PERF-207), in the base of the sliced ring since 2026-11-21 (the owner's decision, ADR 0101 decision 5): `HYBRID_INT_UP` is a bit mask, 1 the routed slices compute their up projection with the integer
/// kernel of `intmat` (4-bit codes against an input rounded to 8 bits, a quarter of the up bytes), 2 the Mamba-2 projections do (at `HYBRID_INT_MAMBA_BITS` bits, 6 by default), 4 the shared expert's up projection does,
/// 8 the attention's four projections do; unset: 15 (all of them) for the sliced design, `0` for BF16. An approximation of the model, not its bits (Granite: +0.007 / +0.015 nats, inside the rule); the same bits on every CPU and
/// at any thread count. The copies design (`HYBRID_SLICED=0`) has no integer parts. The defaults are those of `IntParts::BASE`; `HYBRID_LOWBIT_UP` (an experiment of its own) turns the default off, and setting both is refused.
fn int_up() -> usize {
    if !sliced() {
        return 0;
    }
    let default = if lowbit_up() > 0 {
        0
    } else {
        IntParts::BASE.mask()
    };
    let mask = env_usize("HYBRID_INT_UP", default);
    assert!(
        mask <= 15,
        "HYBRID_INT_UP is a mask of 4 bits (1 routed, 2 Mamba-2, 4 shared, 8 attention), not {mask}"
    );
    assert!(
        mask == 0 || lowbit_up() == 0,
        "HYBRID_LOWBIT_UP and HYBRID_INT_UP are two different experiments: set HYBRID_INT_UP=0 with HYBRID_LOWBIT_UP"
    );
    mask
}

fn int_mamba_bits() -> u8 {
    let bits = env_usize(
        "HYBRID_INT_MAMBA_BITS",
        usize::from(IntParts::BASE.mamba_bits),
    );
    assert!(
        (4..=7).contains(&bits),
        "HYBRID_INT_MAMBA_BITS is 4 to 7, not {bits}"
    );
    bits as u8
}

/// Bits of a code of the attention's projections (`HYBRID_INT_ATTENTION_BITS`, 4 to 7; 6 by default, the real Nemotron's quality needs it: PERF-212).
fn int_attention_bits() -> u8 {
    let bits = env_usize(
        "HYBRID_INT_ATTENTION_BITS",
        usize::from(IntParts::BASE.attention_bits),
    );
    assert!(
        (4..=7).contains(&bits),
        "HYBRID_INT_ATTENTION_BITS is 4 to 7, not {bits}"
    );
    bits as u8
}

/// The integer parts the run asks for: `IntParts::BASE` unless the environment says otherwise.
fn int_parts() -> IntParts {
    IntParts::from_mask(int_up())
        .with_mamba_bits(int_mamba_bits())
        .with_attention_bits(int_attention_bits())
}

/// Node `i` (its salt is `i + 1`) of the model the run is about: the copies' owner or the sliced one.
fn new_node(i: usize, positions: usize) -> HybridNode {
    if sliced() && int_up() > 0 {
        return HybridNode::new_sliced_int_ring(i + 1, positions, int_parts())
            .expect("the integer parts");
    }
    #[cfg(feature = "lowbit")]
    if sliced() && lowbit_up() > 0 {
        return HybridNode::new_sliced_lowbit(i + 1, positions, lowbit_up())
            .expect("the low-bit slices");
    }
    if sliced() {
        HybridNode::new_sliced(i + 1, positions)
    } else {
        HybridNode::new(i + 1, positions)
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The lines of a timed run: node 0's pass p50 and mean, the compute and the exchange of node 0, the slowest node's mean pass.
fn report(label: &str, n: usize, rows: usize, runs: &[NodeRun], skip: usize) {
    let skew_from = skip;
    let counted = |run: &NodeRun| -> Vec<(f64, f64, f64)> { run.passes[skip..].to_vec() };
    let first = counted(&runs[0]);
    let walls: Vec<f64> = first.iter().map(|p| p.0).collect();
    let mean =
        |f: fn(&(f64, f64, f64)) -> f64| first.iter().map(f).sum::<f64>() / first.len() as f64;
    let slowest = runs
        .iter()
        .map(|r| {
            let c = counted(r);
            c.iter().map(|p| p.0).sum::<f64>() / c.len() as f64
        })
        .fold(0.0, f64::max);
    // the transport alone and the wait for the slowest node: in a layer the node that computed last waits for nobody, so the least exchange time over the nodes is the transport (a floor);
    // the longest compute over the nodes less the mean compute is what the others wait for
    let counted_layers = (runs[0].layer_us.len() / runs[0].passes.len()) * skew_from;
    let layers_total = runs[0].layer_us.len();
    let (mut floor, mut skew) = (0.0_f64, 0.0_f64);
    for at in counted_layers..layers_total {
        floor += runs
            .iter()
            .map(|r| f64::from(r.layer_us[at].1))
            .fold(f64::MAX, f64::min);
        let times: Vec<f64> = runs.iter().map(|r| f64::from(r.layer_us[at].0)).collect();
        skew += times.iter().copied().fold(0.0, f64::max)
            - times.iter().sum::<f64>() / times.len() as f64;
    }
    let cells = (layers_total - counted_layers) as f64;
    println!(
        "hybrid_ring {label} n={n} rows={rows} floor_us_per_layer={:.0} skew_us_per_layer={:.0} pass_p50_ms={:.1} pass_mean_ms={:.1} slowest_node_mean_ms={slowest:.1} compute_ms={:.1} exchange_ms={:.1} exchange_us_per_layer={:.0}",
        floor / cells,
        skew / cells,
        median(walls),
        mean(|p| p.0),
        mean(|p| p.1),
        mean(|p| p.2),
        mean(|p| p.2) * 1e3 / LAYERS as f64,
    );
    // node 0's compute by the kind of layer (23 Mamba-2, 23 MoE, 6 attention), milliseconds a pass
    let passes_run = runs[0].passes.len();
    let mut by_kind = [0.0_f64; 3];
    for pass in skip..passes_run {
        for (li, kind) in PATTERN.bytes().enumerate() {
            let slot = match kind {
                b'M' => 0,
                b'E' => 1,
                _ => 2,
            };
            by_kind[slot] += f64::from(runs[0].layer_us[pass * LAYERS + li].0);
        }
    }
    let counted = (passes_run - skip) as f64 * 1e3;
    println!(
        "hybrid_ring {label} n={n} rows={rows} node0_compute_ms_by_layer_kind mamba={:.1} moe={:.1} attention={:.1}",
        by_kind[0] / counted,
        by_kind[1] / counted,
        by_kind[2] / counted
    );
    // where the nodes' own threads ran: the logical CPUs below `HYBRID_P_CPUS` are the performance cores' (4 on the i7-1355U: two P cores with two threads each, the efficiency cores after them)
    if runs[0].layer_cpu.first().is_some_and(|c| c[0] != 255) {
        let p_cpus = env_usize("HYBRID_P_CPUS", 4) as u8;
        let is_p = |c: u8| c < p_cpus;
        let first_cell = layers_total / passes_run * skip;
        let (mut cells_n, mut compute_p, mut start_p, mut end_p, mut moved) = (0_usize, 0, 0, 0, 0);
        let (mut floor_p, mut floor_e) = ((0_usize, 0.0_f64), (0_usize, 0.0_f64));
        for at in first_cell..layers_total {
            for r in runs {
                let c = r.layer_cpu[at];
                cells_n += 1;
                compute_p += usize::from(is_p(c[0]));
                start_p += usize::from(is_p(c[1]));
                end_p += usize::from(is_p(c[2]));
                moved += usize::from(is_p(c[1]) != is_p(c[2]));
            }
            if let Some(best) = runs
                .iter()
                .min_by(|a, b| a.layer_us[at].1.total_cmp(&b.layer_us[at].1))
            {
                let slot = if is_p(best.layer_cpu[at][2]) {
                    &mut floor_p
                } else {
                    &mut floor_e
                };
                slot.0 += 1;
                slot.1 += f64::from(best.layer_us[at].1);
            }
        }
        let pct = |k: usize| 100.0 * k as f64 / cells_n as f64;
        let mean_of = |s: (usize, f64)| if s.0 == 0 { 0.0 } else { s.1 / s.0 as f64 };
        println!(
            "hybrid_ring {label} n={n} rows={rows} placement: node thread on P cpus at the layer's start {:.0}% / exchange start {:.0}% / exchange end {:.0}%, moved P<->E during the exchange {:.0}%; floor cells (the least exchange of a layer) {} on P cpus mean {:.0} us, {} on E cpus mean {:.0} us",
            pct(compute_p),
            pct(start_p),
            pct(end_p),
            pct(moved),
            floor_p.0,
            mean_of(floor_p),
            floor_e.0,
            mean_of(floor_e),
        );
    }
}

/// The settings of a run, from the environment: the parent passes its own on to the nodes it starts.
#[derive(Clone, Copy)]
struct Params {
    n: usize,
    rows: usize,
    passes: usize,
    check_passes: usize,
    positions: usize,
    copies: usize,
    zero: f64,
    dense_threads: usize,
    expert_threads: usize,
}

impl Params {
    fn from_env() -> Self {
        Self {
            n: env_usize("HYBRID_NODES", 2),
            rows: env_usize("HYBRID_ROWS", 1),
            passes: env_usize("HYBRID_PASSES", 10).max(3),
            check_passes: env_usize("HYBRID_CHECK_PASSES", 3).max(1),
            positions: env_usize("HYBRID_POSITIONS", 256),
            copies: env_usize("HYBRID_COPIES", 3),
            zero: std::env::var("HYBRID_ZERO")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.909),
            dense_threads: env_usize("HYBRID_DENSE_THREADS", default_threads()).clamp(1, 8),
            expert_threads: env_usize(
                "HYBRID_EXPERT_THREADS",
                default_expert_threads(sliced() && int_up() & 1 != 0),
            )
            .clamp(1, 8),
        }
    }
}

/// Writes a small file so that a reader never sees half of it.
fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Waits for a file to appear and returns its text (a file being renamed into place can refuse a read for a moment on Windows: tried again).
fn wait_for_file(path: &Path, limit: Duration) -> Result<String, String> {
    let until = Instant::now() + limit;
    loop {
        match std::fs::read_to_string(path) {
            Ok(text) => return Ok(text),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                ) => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
        if Instant::now() > until {
            return Err(format!("{} did not appear", path.display()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Pins this process (all its threads) to the logical CPUs of `mask`.
#[cfg(windows)]
fn pin_process(mask: usize) -> io::Result<()> {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetProcessAffinityMask(process: *mut std::ffi::c_void, mask: usize) -> i32;
    }
    // SAFETY: two kernel32 calls: the pseudo-handle of this process and a mask, both by value, no memory is shared.
    if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn pin_process(_mask: usize) -> io::Result<()> {
    Err(io::Error::other("pinning is only done on Windows here"))
}

/// Sets the calling thread's priority relative to its process's class (Windows: -2 lowest, 0 normal, 2 highest, 15 time critical).
#[cfg(windows)]
fn set_thread_priority(level: i32) -> io::Result<()> {
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    // SAFETY: two kernel32 calls: the pseudo-handle of this thread and a level, both by value.
    if unsafe { SetThreadPriority(GetCurrentThread(), level) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn set_thread_priority(_level: i32) -> io::Result<()> {
    Err(io::Error::other(
        "thread priority is only set on Windows here",
    ))
}

/// A node's result, as text for its parent: the hashes, the passes' times and the layers' times.
fn write_result(path: &Path, run: &NodeRun) -> io::Result<()> {
    let mut text = String::new();
    for h in &run.hashes {
        let _ = writeln!(text, "hash {h:016x}");
    }
    for (wall, compute, exchanged) in &run.passes {
        let _ = writeln!(text, "pass {wall} {compute} {exchanged}");
    }
    for (compute, exchanged) in &run.layer_us {
        let _ = writeln!(text, "layer {compute} {exchanged}");
    }
    for [a, b, c] in &run.layer_cpu {
        let _ = writeln!(text, "cpu {a} {b} {c}");
    }
    write_atomic(path, &text)
}

fn read_result(text: &str) -> Result<NodeRun, String> {
    let mut run = NodeRun {
        passes: Vec::new(),
        hashes: Vec::new(),
        layer_us: Vec::new(),
        layer_cpu: Vec::new(),
    };
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let bad = || format!("a result line is not understood: {line}");
        match words.next() {
            Some("hash") => run
                .hashes
                .push(u64::from_str_radix(words.next().ok_or_else(bad)?, 16).map_err(|_| bad())?),
            Some("pass") => {
                let mut v = words.map(|w| w.parse::<f64>().map_err(|_| bad()));
                run.passes.push((
                    v.next().ok_or_else(bad)??,
                    v.next().ok_or_else(bad)??,
                    v.next().ok_or_else(bad)??,
                ));
            }
            Some("layer") => {
                let mut v = words.map(|w| w.parse::<f32>().map_err(|_| bad()));
                run.layer_us
                    .push((v.next().ok_or_else(bad)??, v.next().ok_or_else(bad)??));
            }
            Some("cpu") => {
                let mut v = words.map(|w| w.parse::<u8>().map_err(|_| bad()));
                run.layer_cpu.push([
                    v.next().ok_or_else(bad)??,
                    v.next().ok_or_else(bad)??,
                    v.next().ok_or_else(bad)??,
                ]);
            }
            _ => return Err(bad()),
        }
    }
    Ok(run)
}

/// One node as its own process (`HYBRID_CHILD` is its index): builds its share, finds its butterfly partners through port files in `HYBRID_DIR`, runs the passes and writes its result there.
fn child_main(me: usize) -> Result<(), String> {
    let p = Params::from_env();
    let dir = PathBuf::from(std::env::var("HYBRID_DIR").map_err(|_| "HYBRID_DIR is not set")?);
    if let Ok(mask) = std::env::var("HYBRID_MASK")
        && !mask.is_empty()
    {
        let mask = usize::from_str_radix(mask.trim_start_matches("0x"), 16)
            .map_err(|e| format!("HYBRID_MASK: {e}"))?;
        pin_process(mask).map_err(|e| format!("pinning: {e}"))?;
    }
    if let Ok(cpu) = std::env::var("HYBRID_MAIN_CPU")
        && !cpu.is_empty()
    {
        let cpu: usize = cpu.parse().map_err(|e| format!("HYBRID_MAIN_CPU: {e}"))?;
        fast_core::pin_current_thread(cpu)
            .map_err(|e| format!("pinning the node's thread: {e}"))?;
    }
    // (several nodes on one PC compete for its few fast cores: with 2 nodes at 2 + 2 threads on a 2-performance-core laptop the placement cost 31 ms of a 6-row pass, PERF-198; a PC of its own does not have that
    // problem: `HYBRID_PLACEMENT=off` for such a test)
    // `HYBRID_PLACEMENT=off` leaves the placement to the scheduler; by default the node's own thread (the one that exchanges) goes to a core of the fastest class (`mesh_peer::fast_core`), node `me` to the `me`-th of them, as the nodes of a test share one PC
    // (with the `overlap` schedule the exchange thread takes the fast core, the node's own thread stays free)
    let auto_placement = std::env::var("HYBRID_PLACEMENT").as_deref() != Ok("off");
    if auto_placement && schedule() != Schedule::Overlap && !exch_thread() {
        match fast_core::pin_to_fastest_core(me).map_err(|e| format!("placement: {e}"))? {
            Some(cpu) => println!("node {me}: its thread is pinned to the fast core's CPU {cpu}"),
            None => println!("node {me}: the PC has one class of core, nothing pinned"),
        }
    }
    if let Ok(level) = std::env::var("HYBRID_MAIN_PRIORITY")
        && !level.is_empty()
    {
        let level: i32 = level
            .parse()
            .map_err(|e| format!("HYBRID_MAIN_PRIORITY: {e}"))?;
        set_thread_priority(level).map_err(|e| format!("thread priority: {e}"))?;
    }
    let limit = Duration::from_secs(180);
    let mut node = new_node(me, p.positions);
    // node 0 reads the mean on its own share and the others take it from it: the same input rows everywhere
    let mean_file = dir.join("mean");
    let mean = if me == 0 {
        let mean = node.input_mean_for_zero_fraction(p.zero);
        write_atomic(&mean_file, &mean.to_bits().to_string()).map_err(|e| e.to_string())?;
        mean
    } else {
        f32::from_bits(
            wait_for_file(&mean_file, limit)?
                .trim()
                .parse::<u32>()
                .map_err(|e| e.to_string())?,
        )
    };
    let mut exchange = UdpExchange::new(p.n);
    let mut sockets = Vec::new();
    let mut step = 1;
    while step < p.n {
        let partner = me ^ step;
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let port = socket.local_addr().map_err(|e| e.to_string())?.port();
        write_atomic(&dir.join(format!("port-{me}-{partner}")), &port.to_string())
            .map_err(|e| e.to_string())?;
        sockets.push((partner, socket));
        step <<= 1;
    }
    for (partner, socket) in &sockets {
        let port: u16 = wait_for_file(&dir.join(format!("port-{partner}-{me}")), limit)?
            .trim()
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        socket
            .connect(("127.0.0.1", port))
            .map_err(|e| e.to_string())?;
    }
    // a key for a bench over this PC's own loopback; the links' keys are new at every run
    let secret = [0x42_u8; 32];
    for (partner, link) in
        greet_sockets(me, p.n, sockets, &secret, limit).map_err(|e| e.to_string())?
    {
        exchange.set_link(partner, link);
    }
    // everyone built and linked before the first pass
    write_atomic(&dir.join(format!("ready-{me}")), "1").map_err(|e| e.to_string())?;
    for other in 0..p.n {
        wait_for_file(&dir.join(format!("ready-{other}")), limit)?;
    }
    let cfg = RingPass {
        rows: p.rows,
        positions: p.positions,
        mean,
        skip: true,
        copies: p.copies,
        real_routes: true,
        dense_threads: p.dense_threads,
        expert_threads: p.expert_threads,
        sliced: sliced(),
    };
    let barrier = Barrier::new(1);
    let ex = if p.n > 1 { Some(&mut exchange) } else { None };
    let run = match schedule() {
        Schedule::Whole if exch_thread() => {
            run_node_exch_thread(me, p.n, &mut node, ex, cfg, p.passes, auto_placement)?
        }
        Schedule::Whole => run_node(me, p.n, &mut node, ex, cfg, p.passes, &barrier)?,
        Schedule::Halves | Schedule::Overlap => {
            if cfg.rows < 2 {
                return Err("the halves and overlap schedules need at least 2 rows".to_string());
            }
            run_node_halves(
                me,
                p.n,
                &mut node,
                ex,
                cfg,
                p.passes,
                schedule() == Schedule::Overlap,
                auto_placement,
            )?
        }
    };
    if p.n > 1 {
        exchange.finish().map_err(|e| e.to_string())?;
    }
    write_result(&dir.join(format!("result-{me}")), &run).map_err(|e| e.to_string())
}

/// The hashes of the nodes run one after the other with one thread and summed as a tree, for `check_passes` passes; read from the work directory when an earlier run of the same shape wrote them (delete
/// the `ref-*` files after a change to a kernel).
fn reference_hashes(p: &Params, work: &Path) -> Result<Vec<Vec<u64>>, String> {
    let file = work.join(format!(
        "ref-n{}-r{}-c{}-pos{}-k{}-z{}-w{:?}-s{}-l{}-{}.txt",
        p.n,
        p.rows,
        p.check_passes,
        p.positions,
        p.copies,
        p.zero,
        wire(),
        u8::from(sliced()),
        usize::from(lowbit_up()) + 10 * int_up() + 1000 * usize::from(int_mamba_bits()),
        // the two half schedules have one reference
        if schedule() == Schedule::Whole {
            "whole"
        } else {
            "halves"
        }
    ));
    if let Ok(text) = std::fs::read_to_string(&file) {
        let parsed: Option<Vec<Vec<u64>>> = text
            .lines()
            .map(|l| {
                l.split_whitespace()
                    .map(|h| u64::from_str_radix(h, 16).ok())
                    .collect()
            })
            .collect();
        if let Some(h) = parsed
            && h.len() == p.n
            && h.iter().all(|v| v.len() == p.check_passes)
        {
            return Ok(h);
        }
    }
    let positions = p.positions;
    let mut nodes: Vec<HybridNode> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..p.n)
            .map(|i| s.spawn(move || new_node(i, positions)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node was built"))
            .collect()
    });
    let cfg = RingPass {
        rows: p.rows,
        positions: p.positions,
        mean: nodes[0].input_mean_for_zero_fraction(p.zero),
        skip: true,
        copies: p.copies,
        real_routes: true,
        dense_threads: 1,
        expert_threads: 1,
        sliced: sliced(),
    };
    let hashes = if schedule() == Schedule::Whole {
        reference(&mut nodes, cfg, p.check_passes)?
    } else {
        reference_halves(&mut nodes, cfg, p.check_passes)?
    };
    let mut text = String::new();
    for node in &hashes {
        let line: Vec<String> = node.iter().map(|h| format!("{h:016x}")).collect();
        let _ = writeln!(text, "{}", line.join(" "));
    }
    std::fs::write(&file, text).map_err(|e| e.to_string())?;
    Ok(hashes)
}

/// The `procs` mode: the reference, then one process a node, then the comparison and the report. Returns whether every node's hashes are the reference's.
fn procs_main(p: Params) -> Result<bool, String> {
    let work = std::env::var("HYBRID_WORK")
        .map_or_else(|_| std::env::temp_dir().join("hybrid-ring"), PathBuf::from);
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let expected = reference_hashes(&p, &work)?;
    // a directory no earlier run used: the process id alone is reused by Windows within minutes, and the port and `ready` files an earlier run left in a reused directory made the nodes connect to stale ports (both nodes
    // then retransmitted their first datagram for 5 seconds and gave up: one run in about 70)
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let run_dir = work.join(format!("run-{}-{stamp}", std::process::id()));
    std::fs::create_dir(&run_dir).map_err(|e| format!("{}: {e}", run_dir.display()))?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let masks: Vec<String> = std::env::var("HYBRID_MASKS")
        .unwrap_or_default()
        .split(',')
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .collect();
    // the logical CPU each node's own thread (the one that exchanges) is pinned to, a list like the masks
    let main_cpus: Vec<String> = std::env::var("HYBRID_MAIN_CPUS")
        .unwrap_or_default()
        .split(',')
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .collect();
    println!(
        "starting {} node processes, {} dense and {} expert threads each, masks {:?}, main cpus {:?}",
        p.n, p.dense_threads, p.expert_threads, masks, main_cpus
    );
    let mut children = Vec::new();
    for me in 0..p.n {
        let out = std::fs::File::create(run_dir.join(format!("node-{me}.out")))
            .map_err(|e| e.to_string())?;
        let err = std::fs::File::create(run_dir.join(format!("node-{me}.err")))
            .map_err(|e| e.to_string())?;
        let mut command = std::process::Command::new(&exe);
        command
            .env("HYBRID_CHILD", me.to_string())
            .env("HYBRID_DIR", &run_dir)
            .stdout(out)
            .stderr(err);
        match masks.get(me) {
            Some(mask) => command.env("HYBRID_MASK", mask),
            None => command.env_remove("HYBRID_MASK"),
        };
        match main_cpus.get(me) {
            Some(cpu) => command.env("HYBRID_MAIN_CPU", cpu),
            None => command.env_remove("HYBRID_MAIN_CPU"),
        };
        children.push(command.spawn().map_err(|e| e.to_string())?);
    }
    let started = Instant::now();
    let mut done = vec![false; p.n];
    let mut failed = None;
    while done.iter().any(|d| !d) && failed.is_none() {
        for (me, child) in children.iter_mut().enumerate() {
            if !done[me]
                && let Some(status) = child.try_wait().map_err(|e| e.to_string())?
            {
                done[me] = true;
                if !status.success() {
                    failed = Some(format!("node {me} exited with {status}"));
                }
            }
        }
        if started.elapsed() > Duration::from_secs(900) {
            failed = Some("the nodes did not finish in 15 minutes".to_string());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    if let Some(why) = failed {
        for child in &mut children {
            let _ = child.kill();
            let _ = child.wait();
        }
        let errors: Vec<String> = (0..p.n)
            .map(|me| {
                std::fs::read_to_string(run_dir.join(format!("node-{me}.err"))).unwrap_or_default()
            })
            .collect();
        return Err(format!("{why}; stderr of the nodes: {errors:?}"));
    }
    let runs: Vec<NodeRun> = (0..p.n)
        .map(|me| {
            read_result(
                &std::fs::read_to_string(run_dir.join(format!("result-{me}")))
                    .map_err(|e| e.to_string())?,
            )
        })
        .collect::<Result<_, _>>()?;
    let same_everywhere = runs.iter().all(|r| r.hashes == runs[0].hashes);
    let equals_reference = runs
        .iter()
        .zip(&expected)
        .all(|(r, want)| r.hashes[..p.check_passes] == want[..]);
    println!(
        "hybrid_ring check_procs n={} rows={} dense_threads={} expert_threads={} wire={} schedule={} passes={}: same bits on every node {same_everywhere}, equal to the nodes run one after the other with one thread and summed as a tree {equals_reference}, hashes {:016x?}",
        p.n,
        p.rows,
        p.dense_threads,
        p.expert_threads,
        wire_name(),
        schedule_name(),
        p.check_passes,
        &runs[0].hashes[..p.check_passes]
    );
    report(
        &format!(
            "procs_d{}_e{}_{}_{}{}",
            p.dense_threads,
            p.expert_threads,
            wire_name(),
            schedule_name(),
            if sliced() && int_up() > 0 {
                format!("_sliced_intup{}_m{}", int_up(), int_mamba_bits())
            } else if sliced() && lowbit_up() > 0 {
                format!("_sliced_lowup{}", lowbit_up())
            } else if sliced() {
                "_sliced".to_string()
            } else {
                String::new()
            }
        ),
        p.n,
        p.rows,
        &runs,
        2,
    );
    Ok(same_everywhere && equals_reference)
}

fn main() {
    if let Ok(me) = std::env::var("HYBRID_CHILD") {
        let result = me
            .parse::<usize>()
            .map_err(|e| e.to_string())
            .and_then(child_main);
        if let Err(e) = result {
            eprintln!("node failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    let p = Params::from_env();
    let Params {
        n,
        rows,
        passes,
        check_passes,
        positions,
        copies,
        zero,
        ..
    } = p;
    let mode = std::env::var("HYBRID_MODE").unwrap_or_else(|_| "all".to_string());
    if !n.is_power_of_two() {
        eprintln!("HYBRID_NODES must be a power of two");
        std::process::exit(2);
    }
    if mode == "procs" {
        match procs_main(p) {
            Ok(true) => return,
            Ok(false) => std::process::exit(1),
            Err(e) => {
                eprintln!("procs failed: {e}");
                std::process::exit(1)
            }
        }
    }
    println!(
        "building {n} nodes of about 2 GB (made-up weights), rows {rows}, {positions} positions, {copies} copies, {:.1}% zero neurons ...",
        zero * 100.
    );
    let started = Instant::now();
    let mut nodes: Vec<HybridNode> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n)
            .map(|i| s.spawn(move || new_node(i, positions)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node was built"))
            .collect()
    });
    println!("built in {:.1} s", started.elapsed().as_secs_f64());
    let mean = nodes[0].input_mean_for_zero_fraction(zero);
    let cfg = RingPass {
        rows,
        positions,
        mean,
        skip: true,
        copies,
        real_routes: true,
        dense_threads: 1,
        expert_threads: 1,
        sliced: sliced(),
    };
    let mut ok = true;
    if mode == "all" || mode == "check" {
        for node in nodes.iter_mut() {
            node.reset();
        }
        let expected = reference(&mut nodes, cfg, check_passes).unwrap_or_else(|e| {
            eprintln!("reference failed: {e}");
            std::process::exit(1)
        });
        for node in nodes.iter_mut() {
            node.reset();
        }
        let runs = run_threads(&mut nodes, cfg, check_passes, true).unwrap_or_else(|e| {
            eprintln!("ring failed: {e}");
            std::process::exit(1)
        });
        let same_everywhere = runs.iter().all(|r| r.hashes == runs[0].hashes);
        let equals_reference = runs
            .iter()
            .zip(&expected)
            .all(|(r, want)| &r.hashes == want);
        ok = same_everywhere && equals_reference;
        println!(
            "hybrid_ring check n={n} rows={rows} passes={check_passes}: same bits on every node {same_everywhere}, equal to the nodes run one after the other and summed as a tree {equals_reference}, hashes {:016x?}",
            runs[0].hashes
        );
    }
    if mode == "all" || mode == "compute" {
        for node in nodes.iter_mut() {
            node.reset();
        }
        let runs = run_threads(&mut nodes, cfg, passes, false).unwrap_or_else(|e| {
            eprintln!("compute run failed: {e}");
            std::process::exit(1)
        });
        report("compute_only", n, rows, &runs, 2);
    }
    if mode == "all" || mode == "ring" {
        for node in nodes.iter_mut() {
            node.reset();
        }
        let runs = run_threads(&mut nodes, cfg, passes, true).unwrap_or_else(|e| {
            eprintln!("ring run failed: {e}");
            std::process::exit(1)
        });
        report("ring_udp", n, rows, &runs, 2);
    }
    if !ok {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vectors with a wide range of magnitudes and both signs, so that the order of the additions shows in the last bits.
    fn shares(n: usize, len: usize) -> Vec<Vec<f32>> {
        let mut state = 7_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        (0..n)
            .map(|_| {
                (0..len)
                    .map(|_| {
                        let mantissa = (next() & 0xFFFF) as f32 / 65536.0 - 0.5;
                        mantissa * (1_u32 << (next() % 12)) as f32
                    })
                    .collect()
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// A pass is cut in two halves of rows (the first the lower half), and the halves hash differently from the whole.
    #[test]
    fn a_pass_is_cut_in_two_halves_of_rows() {
        let cfg = RingPass {
            rows: 6,
            positions: 256,
            mean: 0.0,
            skip: true,
            copies: 3,
            real_routes: true,
            dense_threads: 1,
            expert_threads: 1,
            sliced: sliced(),
        };
        for (rows, first, second) in [(2, 1, 1), (3, 1, 2), (6, 3, 3), (7, 3, 4)] {
            let (a, b) = halves_of(RingPass { rows, ..cfg });
            assert_eq!((a.rows, b.rows), (first, second), "{rows} rows");
        }
        assert_ne!(
            hash_halves(&[1.0, 2.0], &[3.0]),
            hash_halves(&[1.0], &[2.0, 3.0]) ^ 1
        );
        assert_eq!(
            hash_halves(&[1.0, 2.0], &[3.0]),
            hash_halves(&[1.0], &[2.0, 3.0]),
            "the hash is of the rows one after the other"
        );
    }

    /// The butterfly over the authenticated UDP link sums like the balanced tree, bit for bit, on every node, on the 4-byte wire and on the 2-byte FP16 wire (against the reference that rounds the running sums), for one
    /// row and for six (two messages a swap), on 2, 4 and 8 nodes, and the links carry on to a second exchange (the next layer).
    #[test]
    fn the_butterfly_over_the_link_equals_the_tree_sum_on_every_node() {
        for w in [Wire::F32, Wire::F16, Wire::Q8] {
            for n in [2usize, 4, 8] {
                for rows in [1usize, 6] {
                    let parts = shares(n, rows * ROW_VALUES);
                    let want = tree_sum_reference_wire(&parts, w).unwrap();
                    let mut exchanges = loopback_mesh(n).unwrap();
                    let got: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
                        let handles: Vec<_> = exchanges
                            .iter_mut()
                            .zip(parts.iter())
                            .enumerate()
                            .map(|(me, (ex, part))| {
                                s.spawn(move || {
                                    let mut first = part.clone();
                                    butterfly_sum_wire(me, n, &mut first, ex, w).unwrap();
                                    let mut second = first.clone();
                                    butterfly_sum_wire(me, n, &mut second, ex, w).unwrap();
                                    ex.finish().unwrap();
                                    (first, second)
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    let want_second = tree_sum_reference_wire(&vec![want.clone(); n], w).unwrap();
                    for (me, (first, second)) in got.iter().enumerate() {
                        assert_eq!(
                            bits(first),
                            bits(&want),
                            "{w:?} n {n} rows {rows} node {me}: first exchange"
                        );
                        assert_eq!(
                            bits(second),
                            bits(&want_second),
                            "{w:?} n {n} rows {rows} node {me}: second exchange"
                        );
                    }
                }
            }
        }
    }
}
