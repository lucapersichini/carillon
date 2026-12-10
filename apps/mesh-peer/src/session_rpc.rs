//! Opt-in bounded control service. One active context and in-flight RPC per
//! pinned identity; fixed frames, explicit request sequence, no automatic replay.
use crate::{
    invalid,
    tls::{TlsTransport, control},
};
use mesh_protocol::Identity;
use std::{
    collections::{HashMap, HashSet},
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};
const MAGIC: [u8; 4] = [b'M', b'S', 0, 1];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Open,
    Next(u32),
    Cancel,
    Status,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Code {
    Opened,
    Token,
    Cancelled,
    Busy,
    NotOpen,
    WrongPosition,
    Replay,
    Fault,
    State,
    Denied,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub code: Code,
    pub position: u32,
    pub token: Option<u32>,
}
impl Outcome {
    pub fn new(code: Code) -> Self {
        Self {
            code,
            position: 0,
            token: None,
        }
    }
}
pub trait Backend {
    fn handle(&mut self, owner: Identity, command: Command) -> Outcome;
    fn cancel(&mut self, owner: Identity);
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub connections: usize,
    pub queue: usize,
    pub accepted: usize,
    pub io_timeout: Duration,
    pub reply_timeout: Duration,
    pub idle_lease: Duration,
    pub lifetime: Duration,
}
impl Limits {
    fn validate(self) -> io::Result<()> {
        if !(1..=8).contains(&self.connections)
            || !(1..=8).contains(&self.queue)
            || !(1..=256).contains(&self.accepted)
            || [self.io_timeout, self.reply_timeout, self.idle_lease]
                .iter()
                .any(|d| d.is_zero() || *d > Duration::from_secs(60))
            || self.lifetime.is_zero()
            || self.lifetime > Duration::from_secs(600)
        {
            return Err(invalid("invalid session service limits"));
        }
        Ok(())
    }
}
#[derive(Debug)]
pub struct DispatchSample {
    /// Stable service-local ordinal, not a certificate or public peer ID.
    pub owner_ordinal: u8,
    pub sequence: u64,
    pub command: Command,
    pub code: Code,
    pub position: u32,
    pub queue_ms: f64,
    pub backend_ms: f64,
}
#[derive(Default, Debug)]
pub struct Stats {
    /// Backend dispatches only; bounded by the accepted-connection budget.
    pub dispatch: Vec<DispatchSample>,
    pub accepted: u64,
    pub rejected: u64,
    pub tls_failures: u64,
    pub busy: u64,
    pub processed: u64,
    pub replayed: u64,
    pub expired: u64,
    pub abandoned: u64,
    pub max_queue_wait_ms: f64,
}
#[derive(Default)]
struct Counters {
    accepted: AtomicU64,
    rejected: AtomicU64,
    tls: AtomicU64,
    busy: AtomicU64,
    active: AtomicUsize,
}
struct Task {
    owner: Identity,
    sequence: u64,
    command: Command,
    reply: SyncSender<Outcome>,
    abandoned: Arc<AtomicBool>,
    queued: Instant,
}
struct Owner {
    ordinal: u8,
    sequence: u64,
    last_seen: Instant,
    active: bool,
    abandoned: Arc<AtomicBool>,
}
// Pause the idle clock only for time actually spent waiting in our bounded
// queue. An on-time replay does not refresh the remaining idle allowance.
fn account_queue_wait(state: &mut Owner, queued: Instant, now: Instant, lease: Duration) -> bool {
    if queued.saturating_duration_since(state.last_seen) >= lease {
        return true;
    }
    let waited = now.saturating_duration_since(queued.max(state.last_seen));
    state.last_seen = state.last_seen.checked_add(waited).unwrap_or(now);
    false
}

fn read_request(r: &mut impl Read) -> io::Result<(u64, Command)> {
    let mut b = [0; 17];
    r.read_exact(&mut b)?;
    if b[..4] != MAGIC {
        return Err(invalid("session version/magic"));
    }
    let sequence = u64::from_be_bytes(
        b[4..12]
            .try_into()
            .map_err(|_| invalid("fixed frame shape"))?,
    );
    let position = u32::from_be_bytes(
        b[13..17]
            .try_into()
            .map_err(|_| invalid("fixed frame shape"))?,
    );
    let command = match b[12] {
        0 if position == 0 => Command::Open,
        1 => Command::Next(position),
        2 if position == 0 => Command::Cancel,
        3 if position == 0 => Command::Status,
        _ => return Err(invalid("session opcode/position")),
    };
    if sequence == 0 {
        return Err(invalid("zero session request sequence"));
    }
    Ok((sequence, command))
}
fn write_request(w: &mut impl Write, sequence: u64, command: Command) -> io::Result<()> {
    if sequence == 0 {
        return Err(invalid("zero session request sequence"));
    }
    let mut b = [0; 17];
    b[..4].copy_from_slice(&MAGIC);
    b[4..12].copy_from_slice(&sequence.to_be_bytes());
    let (code, position) = match command {
        Command::Open => (0, 0),
        Command::Next(p) => (1, p),
        Command::Cancel => (2, 0),
        Command::Status => (3, 0),
    };
    b[12] = code;
    b[13..].copy_from_slice(&position.to_be_bytes());
    w.write_all(&b)?;
    w.flush()
}
fn write_reply(w: &mut impl Write, sequence: u64, outcome: Outcome) -> io::Result<()> {
    let mut b = [0; 21];
    b[..4].copy_from_slice(&MAGIC);
    b[4..12].copy_from_slice(&sequence.to_be_bytes());
    b[12] = outcome.code as u8;
    b[13..17].copy_from_slice(&outcome.position.to_be_bytes());
    b[17..].copy_from_slice(&outcome.token.unwrap_or(u32::MAX).to_be_bytes());
    w.write_all(&b)?;
    w.flush()
}
fn read_reply(r: &mut impl Read, sequence: u64) -> io::Result<Outcome> {
    let mut b = [0; 21];
    r.read_exact(&mut b)?;
    if b[..4] != MAGIC || b[4..12] != sequence.to_be_bytes() {
        return Err(invalid("session reply version/request mismatch"));
    }
    let code = match b[12] {
        0 => Code::Opened,
        1 => Code::Token,
        2 => Code::Cancelled,
        3 => Code::Busy,
        4 => Code::NotOpen,
        5 => Code::WrongPosition,
        6 => Code::Replay,
        7 => Code::Fault,
        8 => Code::State,
        9 => Code::Denied,
        _ => return Err(invalid("session reply code")),
    };
    let position = u32::from_be_bytes(
        b[13..17]
            .try_into()
            .map_err(|_| invalid("fixed frame shape"))?,
    );
    let token = u32::from_be_bytes(
        b[17..]
            .try_into()
            .map_err(|_| invalid("fixed frame shape"))?,
    );
    Ok(Outcome {
        code,
        position,
        token: (token != u32::MAX).then_some(token),
    })
}
/// Exactly one request per authenticated TLS connection. No retry/fallback.
pub fn invoke(
    tls: &TlsTransport,
    address: SocketAddr,
    sequence: u64,
    command: Command,
    timeout: Duration,
) -> io::Result<Outcome> {
    let mut stream = control::connect(tls, address, timeout)?;
    write_request(&mut stream, sequence, command)?;
    let reply = read_reply(&mut stream, sequence)?;
    stream.conn.send_close_notify();
    let _ = stream.flush();
    Ok(reply)
}
fn send_reply(channel: &mut control::Accepted, sequence: u64, outcome: Outcome) -> io::Result<()> {
    write_reply(&mut channel.stream, sequence, outcome)?;
    channel.stream.conn.send_close_notify();
    channel.stream.flush()
}
struct InFlight {
    owner: Identity,
    owners: Arc<Mutex<HashSet<Identity>>>,
}
impl Drop for InFlight {
    fn drop(&mut self) {
        if let Ok(mut owners) = self.owners.lock() {
            owners.remove(&self.owner);
        }
    }
}
fn connection(
    tls: &TlsTransport,
    socket: std::net::TcpStream,
    limits: Limits,
    tx: &SyncSender<Task>,
    owners: Arc<Mutex<HashSet<Identity>>>,
    c: &Counters,
) -> io::Result<()> {
    let mut channel = match control::accept(tls, socket, limits.io_timeout) {
        Ok(s) => s,
        Err(e) => {
            c.tls.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
    };
    let (sequence, command) = read_request(&mut channel.stream)?;
    {
        let mut locked = owners
            .lock()
            .map_err(|_| invalid("owner admission poisoned"))?;
        if !locked.insert(channel.owner) {
            c.busy.fetch_add(1, Ordering::Relaxed);
            return send_reply(&mut channel, sequence, Outcome::new(Code::Busy));
        }
    }
    let _guard = InFlight {
        owner: channel.owner,
        owners,
    };
    let abandoned = Arc::new(AtomicBool::new(false));
    let (reply, response) = mpsc::sync_channel(1);
    let task = Task {
        owner: channel.owner,
        sequence,
        command,
        reply,
        abandoned: abandoned.clone(),
        queued: Instant::now(),
    };
    if tx.try_send(task).is_err() {
        c.busy.fetch_add(1, Ordering::Relaxed);
        return send_reply(&mut channel, sequence, Outcome::new(Code::Busy));
    }
    let outcome = match response.recv_timeout(limits.reply_timeout) {
        Ok(r) => r,
        Err(_) => {
            abandoned.store(true, Ordering::Release);
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "session reply wait",
            ));
        }
    };
    channel.stream.sock.deadline = Instant::now() + limits.io_timeout;
    let result = send_reply(&mut channel, sequence, outcome);
    if result.is_err() {
        abandoned.store(true, Ordering::Release);
    }
    result
}
/// Blocking single-owner backend actor plus bounded handshake/I/O workers.
/// Stop/leases do not preempt a synchronous backend operation.
pub fn serve(
    listener: TcpListener,
    tls: TlsTransport,
    limits: Limits,
    backend: &mut impl Backend,
    stop: Arc<AtomicBool>,
) -> io::Result<Stats> {
    limits.validate()?;
    if !listener.local_addr()?.ip().is_loopback() {
        return Err(invalid("session control laboratory is loopback-only"));
    }
    let mut stats = Stats::default();
    stats
        .dispatch
        .try_reserve_exact(limits.accepted)
        .map_err(io::Error::other)?;
    listener.set_nonblocking(true)?;
    let (tx, rx) = mpsc::sync_channel(limits.queue);
    let counters = Arc::new(Counters::default());
    let count = counters.clone();
    let halted = stop.clone();
    let owners = Arc::new(Mutex::new(HashSet::new()));
    let pending_owners = owners.clone();
    let acceptor = thread::spawn(move || {
        let mut workers = Vec::new();
        while !halted.load(Ordering::Acquire)
            && count.accepted.load(Ordering::Relaxed) < limits.accepted as u64
        {
            match listener.accept() {
                Ok((socket, _)) => {
                    count.accepted.fetch_add(1, Ordering::Relaxed);
                    if count.active.load(Ordering::Acquire) >= limits.connections {
                        count.rejected.fetch_add(1, Ordering::Relaxed);
                        drop(socket);
                        continue;
                    }
                    count.active.fetch_add(1, Ordering::AcqRel);
                    let tls = tls.clone();
                    let tx = tx.clone();
                    let owners = owners.clone();
                    let count = count.clone();
                    workers.push(thread::spawn(move || {
                        let result = connection(&tls, socket, limits, &tx, owners, &count);
                        #[cfg(test)]
                        if let Err(e) = &result {
                            eprintln!("session test connection: {e}");
                        }
                        let _ = result;
                        count.active.fetch_sub(1, Ordering::AcqRel);
                    }));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(_) => break,
            }
        }
        drop(tx);
        workers
    });
    let mut states: HashMap<Identity, Owner> = HashMap::new();
    let start = Instant::now();
    while !stop.load(Ordering::Acquire) && start.elapsed() < limits.lifetime {
        for (id, state) in &mut states {
            let pending = pending_owners
                .lock()
                .map(|p| p.contains(id))
                .unwrap_or(false);
            if state.active
                && (state.abandoned.load(Ordering::Acquire)
                    || (!pending && state.last_seen.elapsed() >= limits.idle_lease))
            {
                backend.cancel(*id);
                state.active = false;
                if state.abandoned.load(Ordering::Acquire) {
                    stats.abandoned += 1
                } else {
                    stats.expired += 1
                }
            }
        }
        let task = match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(t) => t,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
        };
        stats.max_queue_wait_ms = stats
            .max_queue_wait_ms
            .max(task.queued.elapsed().as_secs_f64() * 1000.);
        if !states.contains_key(&task.owner) && states.len() == 8 {
            let _ = task.reply.try_send(Outcome::new(Code::Denied));
            continue;
        }
        let ordinal = (states.len() + 1) as u8;
        let state = states.entry(task.owner).or_insert_with(|| Owner {
            ordinal,
            sequence: 0,
            last_seen: Instant::now(),
            active: false,
            abandoned: task.abandoned.clone(),
        });
        if state.active && account_queue_wait(state, task.queued, Instant::now(), limits.idle_lease)
        {
            backend.cancel(task.owner);
            state.active = false;
            stats.expired += 1;
        }
        if task.sequence <= state.sequence {
            stats.replayed += 1;
            let _ = task.reply.try_send(Outcome::new(Code::Replay));
            continue;
        }
        state.sequence = task.sequence;
        if task.abandoned.load(Ordering::Acquire) || task.queued.elapsed() >= limits.reply_timeout {
            if state.active {
                backend.cancel(task.owner);
                state.active = false;
                stats.abandoned += 1;
            }
            let _ = task.reply.try_send(Outcome::new(Code::Fault));
            continue;
        }
        let queue_ms = task.queued.elapsed().as_secs_f64() * 1000.;
        let backend_start = Instant::now();
        let outcome = backend.handle(task.owner, task.command);
        stats.dispatch.push(DispatchSample {
            owner_ordinal: state.ordinal,
            sequence: task.sequence,
            command: task.command,
            code: outcome.code,
            position: outcome.position,
            queue_ms,
            backend_ms: backend_start.elapsed().as_secs_f64() * 1000.,
        });
        stats.processed += 1;
        state.last_seen = Instant::now();
        state.abandoned = task.abandoned.clone();
        match outcome.code {
            Code::Opened | Code::Token | Code::State => state.active = true,
            Code::Cancelled | Code::NotOpen => state.active = false,
            Code::Fault => {
                backend.cancel(task.owner);
                state.active = false;
            }
            _ => {}
        }
        if task.abandoned.load(Ordering::Acquire) {
            backend.cancel(task.owner);
            state.active = false;
            stats.abandoned += 1;
        }
        let _ = task.reply.try_send(outcome);
    }
    stop.store(true, Ordering::Release);
    drop(rx);
    let workers = acceptor
        .join()
        .map_err(|_| io::Error::other("session acceptor panicked"))?;
    for worker in workers {
        let _ = worker.join();
    }
    for (id, state) in states {
        if state.active {
            backend.cancel(id);
        }
    }
    stats.accepted = counters.accepted.load(Ordering::Relaxed);
    stats.rejected = counters.rejected.load(Ordering::Relaxed);
    stats.tls_failures = counters.tls.load(Ordering::Relaxed);
    stats.busy = counters.busy.load(Ordering::Relaxed);
    Ok(stats)
}

#[cfg(test)]
mod tests;
