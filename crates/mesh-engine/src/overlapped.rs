//! Several sums of the ring IN FLIGHT at once (PERF-266): a sum asked for sends its first step at once, even while an earlier sum still waits for its partners, so the waits of the sums overlap instead of adding up.
//!
//! The thread waits as a blocking sum does (PERF-291): it asks the system about the partners it waits for, about the other links only every `SERVE_EVERY` (asking them at every turn is a system call a link, which
//! delays what is waited for: PERF-188), and gives the processor away only after `SPIN` with nothing arrived.
//!
//! Each sum does exactly what `allreduce` does for a short message: the same steps (two bits of the index a step with groups of four, else one), the same rounding of the running sum before each step, the same order of
//! additions, so the same bits. A sum receives a step only after every older sum has received that step, and sends its next step then, so the messages on every link come in the order of the sums on every node, whatever
//! the timing. For short messages only (a decoding token's): a send does not wait for the partner, so a long message would fill the link's window with nobody reading (`Exchange::overlaps`).
use crate::allreduce::{
    Exchange, Wire, pack_message, packed_bytes, packs, round_for_wire, scatter_applies,
    unpack_message,
};
use crate::fp16::{pack_f16_into, unpack_f16_into};
use crate::{EngineError, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvError, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// How long a thread waits turning for what the other thread of a pass in parts hands it (a partial to sum, a sum) before it sleeps: waking a sleeping thread costs tens of microseconds, more on a virtual
/// machine, and a pass of several rows hands over hundreds of times (PERF-315). After this long with nothing it sleeps all the same, so an idle ring costs nothing.
const HOT: Duration = Duration::from_millis(1);
/// How long of that it keeps the processor without offering it to another thread.
const HOT_ALONE: Duration = Duration::from_micros(20);

static HOT_HANDOFF: AtomicBool = AtomicBool::new(false);

/// Whether the hand-overs of a pass in parts are waited for turning for a while, or asleep (the default): turning is OFF until the ring of 16 shows it pays, since on a laptop whose cores share work it slowed the
/// computing (PERF-315). For the whole process; the same bits either way.
pub fn set_hot_handoff(on: bool) {
    HOT_HANDOFF.store(on, Relaxed);
}

/// The next thing from `from`, waited for turning for a while (`set_hot_handoff`).
pub(crate) fn receive<T>(from: &Receiver<T>) -> std::result::Result<T, RecvError> {
    turning(&mut &*from, |from| from.try_recv(), |from| from.recv())
}

/// The next sum asked of the thread of the exchanges, waited for as `receive` waits.
pub(crate) fn next_asked<A: Asking>(asked: &mut A) -> std::result::Result<Vec<f32>, RecvError> {
    turning(asked, A::look, A::wait)
}

fn turning<S, T>(
    from: &mut S,
    look: impl Fn(&mut S) -> std::result::Result<T, TryRecvError>,
    wait: impl FnOnce(&mut S) -> std::result::Result<T, RecvError>,
) -> std::result::Result<T, RecvError> {
    if HOT_HANDOFF.load(Relaxed) {
        let began = Instant::now();
        loop {
            match look(from) {
                Ok(thing) => return Ok(thing),
                Err(TryRecvError::Disconnected) => return Err(RecvError),
                Err(TryRecvError::Empty) => {}
            }
            let waited = began.elapsed();
            if waited >= HOT {
                break;
            }
            if waited >= HOT_ALONE {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
    wait(from)
}

/// Where the thread of the exchanges takes the sums asked of it from, in the one order every node asks them.
pub trait Asking {
    /// The next sum if it has been asked, without waiting.
    fn look(&mut self) -> std::result::Result<Vec<f32>, TryRecvError>;
    /// The next sum, waited for.
    fn wait(&mut self) -> std::result::Result<Vec<f32>, RecvError>;
}

/// Where the thread of the exchanges gives the sums back, in the order it took them.
pub trait Answering {
    /// Whether somebody could still take it.
    fn give(&mut self, sum: Result<Vec<f32>>) -> bool;
}

impl Asking for Receiver<Vec<f32>> {
    fn look(&mut self) -> std::result::Result<Vec<f32>, TryRecvError> {
        self.try_recv()
    }
    fn wait(&mut self) -> std::result::Result<Vec<f32>, RecvError> {
        self.recv()
    }
}

impl Answering for Sender<Result<Vec<f32>>> {
    fn give(&mut self, sum: Result<Vec<f32>>) -> bool {
        self.send(sum).is_ok()
    }
}

/// The ends of several lanes taken in turn (PERF-320): of every `per` sums (one a part), sum `k` is lane `(k % per) % lanes`'s. The order is the same whatever the lanes' timing, so every node sends its
/// messages in the same order. One lane takes them all.
pub struct InTurn<T> {
    lanes: Vec<T>,
    per: usize,
    at: usize,
    /// Whose each sum is, sum by sum, instead of the turns of `per` (`ordered`).
    order: Option<std::sync::Arc<[usize]>>,
}

impl<T> InTurn<T> {
    pub fn new(lanes: Vec<T>, per: usize) -> Self {
        Self {
            lanes,
            per: per.max(1),
            at: 0,
            order: None,
        }
    }
    /// The ends of lanes whose sums come in the order `order` gives: sum `k` is lane `order[k]`'s; no more sums than `order` holds are taken.
    pub fn ordered(lanes: Vec<T>, order: std::sync::Arc<[usize]>) -> Self {
        Self {
            lanes,
            per: 1,
            at: 0,
            order: Some(order),
        }
    }
    fn lane(&self) -> usize {
        match &self.order {
            Some(order) => order.get(self.at).copied().unwrap_or(0),
            None => (self.at % self.per) % self.lanes.len(),
        }
    }
}

impl Asking for InTurn<Receiver<Vec<f32>>> {
    fn look(&mut self) -> std::result::Result<Vec<f32>, TryRecvError> {
        let lane = self.lane();
        let sum = self.lanes[lane].try_recv()?;
        self.at += 1;
        Ok(sum)
    }
    fn wait(&mut self) -> std::result::Result<Vec<f32>, RecvError> {
        let lane = self.lane();
        let sum = self.lanes[lane].recv()?;
        self.at += 1;
        Ok(sum)
    }
}

impl Answering for InTurn<Sender<Result<Vec<f32>>>> {
    fn give(&mut self, sum: Result<Vec<f32>>) -> bool {
        let lane = self.lane();
        self.at += 1;
        self.lanes[lane].send(sum).is_ok()
    }
}

/// How long nothing may arrive for any sum in flight before the ring is given up.
const PATIENCE: Duration = Duration::from_secs(60);
/// How long nothing arrives before the thread gives the processor away between its turns (as a blocking wait of `mesh_peer::udp_link` does).
const SPIN: Duration = Duration::from_micros(300);
/// How often every link is looked at, the ones waited for or not (acknowledgements and retransmissions).
const SERVE_EVERY: Duration = Duration::from_micros(100);

/// How the thread of the sums waits while nothing it waits for has arrived: how often it asks the system about EVERY link (the partners it waits for are asked at every turn), and how long it goes on turning before it
/// gives the processor away. The default is a blocking wait's; `FIRST` is PERF-266's first version, and the two changes apart are for measuring which of them mattered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waiting {
    pub serve_every: Duration,
    pub spin: Duration,
}

impl Default for Waiting {
    fn default() -> Self {
        Waiting {
            serve_every: SERVE_EVERY,
            spin: SPIN,
        }
    }
}

impl Waiting {
    /// Every link at every turn, the processor given away at every turn with nothing: how the thread waited until PERF-291.
    pub const FIRST: Waiting = Waiting {
        serve_every: Duration::ZERO,
        spin: Duration::ZERO,
    };
}

static TURNS: AtomicU64 = AtomicU64::new(0);
static LOOKS: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);

/// For measurements: what the threads of the sums did since the last call, once they have ended: turns of their loop, looks at every link (`poll_links`), times they gave the processor away.
pub fn take_counts() -> (u64, u64, u64) {
    (
        TURNS.swap(0, Relaxed),
        LOOKS.swap(0, Relaxed),
        YIELDS.swap(0, Relaxed),
    )
}

/// What one thread did, added to the totals when it ends.
#[derive(Default)]
struct Counts {
    turns: u64,
    looks: u64,
    yields: u64,
}

impl Drop for Counts {
    fn drop(&mut self) {
        TURNS.fetch_add(self.turns, Relaxed);
        LOOKS.fetch_add(self.looks, Relaxed);
        YIELDS.fetch_add(self.yields, Relaxed);
    }
}

struct Summing {
    /// Among whom and on what wire it is summed.
    ring: Ring,
    values: Vec<f32>,
    /// The bits of the index the current step joins start here.
    first: u32,
    /// The step this sum waits for, counted from 0.
    step: u32,
    /// The partners of the step, and what has arrived of each one's message.
    partners: Vec<usize>,
    got: Vec<(Vec<u8>, usize)>,
}

#[derive(Clone, Copy)]
struct Ring {
    me: usize,
    nodes: usize,
    /// 2: groups of four; 1: pairs.
    width: u32,
    wire: Wire,
}

impl Ring {
    /// The bytes of `values` as the wire carries them, after rounding them in place as a step of the sum does.
    fn pack(&self, values: &mut [f32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        match self.wire {
            wire if packs(wire) => pack_message(values, wire, &mut bytes)?,
            Wire::F16 => {
                round_for_wire(values, self.wire)?;
                bytes.resize(2 * values.len(), 0);
                pack_f16_into(values, &mut bytes);
            }
            _ => {
                round_for_wire(values, self.wire)?;
                bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        Ok(bytes)
    }

    fn unpack(&self, bytes: &[u8], values: &mut [f32]) {
        match self.wire {
            wire if packs(wire) => unpack_message(bytes, wire, values),
            Wire::F16 => unpack_f16_into(bytes, values),
            _ => values
                .iter_mut()
                .zip(bytes.as_chunks::<4>().0)
                .for_each(|(v, b)| *v = f32::from_le_bytes(*b)),
        }
    }

    /// Rounds the running sum and sends it to the partners of the step the sum is at, which it then waits for.
    fn send<E: Exchange>(&self, sum: &mut Summing, link: &mut E) -> Result<()> {
        let bits = self.nodes.trailing_zeros();
        let width = (bits - sum.first).min(self.width);
        sum.partners = (1..1_usize << width)
            .map(|d| self.me ^ (d << sum.first))
            .collect();
        let bytes = self.pack(&mut sum.values)?;
        for &partner in &sum.partners {
            link.send_piece(partner, &bytes)?;
        }
        sum.got = sum
            .partners
            .iter()
            .map(|_| (vec![0; bytes.len()], 0))
            .collect();
        Ok(())
    }

    /// Takes in what has arrived for the step; when all of it has, adds it and sends the next step. Whether the sum moved, and whether it is done.
    fn advance<E: Exchange>(&self, sum: &mut Summing, link: &mut E) -> Result<(bool, bool)> {
        let mut moved = false;
        let mut all = true;
        for (&partner, (bytes, filled)) in sum.partners.iter().zip(&mut sum.got) {
            if *filled < bytes.len() {
                let before = *filled;
                if !link.poll_piece(partner, bytes, filled)? {
                    all = false;
                }
                moved |= *filled > before;
            }
        }
        if !all {
            return Ok((moved, false));
        }
        let n = sum.values.len();
        let width = sum.partners.len().trailing_ones();
        let mine = (self.me >> sum.first) & ((1 << width) - 1);
        let own = std::mem::take(&mut sum.values);
        // the vectors by their place in the group: the partner at distance d holds place `mine ^ d`
        let vectors: Vec<Vec<f32>> = sum
            .got
            .iter()
            .map(|(bytes, _)| {
                let mut values = vec![0_f32; n];
                self.unpack(bytes, &mut values);
                values
            })
            .collect();
        let place = |j: usize| -> &[f32] {
            if j == mine {
                &own
            } else {
                &vectors[(j ^ mine) - 1]
            }
        };
        sum.values = if width == 2 {
            (0..n)
                .map(|i| (place(0)[i] + place(1)[i]) + (place(2)[i] + place(3)[i]))
                .collect()
        } else {
            (0..n).map(|i| place(0)[i] + place(1)[i]).collect()
        };
        sum.first += width;
        sum.step += 1;
        if sum.first >= self.nodes.trailing_zeros() {
            return Ok((true, true));
        }
        self.send(sum, link)?;
        Ok((true, false))
    }
}

/// Sums every vector asked for over the ring, several at once, and answers them in the order asked; ends when the asking side is gone and nothing is in flight. `radix` 4: groups of four, else pairs; `nodes` at least 2.
#[allow(clippy::too_many_arguments)]
pub fn sum_overlapped<E: Exchange>(
    me: usize,
    nodes: usize,
    wire: Wire,
    radix: usize,
    waiting: Waiting,
    link: &mut E,
    asked: impl Asking,
    answer: impl Answering,
) {
    sum_overlapped_among(me, nodes, wire, radix, waiting, link, asked, answer, |_| {
        None
    })
}

/// `sum_overlapped` where some sums are a split attention's tables (PERF-332): sum `k`, counted in the order asked, with `among(k) = Some(of)` is summed in float32 among the `of` nodes of this node's group (those
/// whose index differs in its lowest bits; `of` a power of two), the others over the whole ring on `wire`. Both go by the steps of the ring's radix, so each link carries the messages of the same step of every
/// sum, and every node takes them in one order. A table's values have one node each that is not zero (`sum_among`), so the way they are added changes no bit.
#[allow(clippy::too_many_arguments)]
pub fn sum_overlapped_among<E: Exchange>(
    me: usize,
    nodes: usize,
    wire: Wire,
    radix: usize,
    waiting: Waiting,
    link: &mut E,
    mut asked: impl Asking,
    mut answer: impl Answering,
    among: impl Fn(usize) -> Option<usize>,
) {
    let ring = Ring {
        me,
        nodes,
        width: if radix == 4 && nodes >= 4 { 2 } else { 1 },
        wire,
    };
    let mut taken = 0_usize;
    let mut counts = Counts::default();
    let mut run = || -> Result<()> {
        let mut flying: VecDeque<(Summing, bool)> = VecDeque::new();
        let mut open = true;
        let mut quiet = Instant::now();
        let mut served = Instant::now();
        while open || !flying.is_empty() {
            // new sums send their first step at once; with nothing in flight the thread sleeps until one is asked for
            loop {
                // with nothing in flight and nothing asked: what the links still hold goes out (`end_pieces`), then the thread sleeps until a sum is asked for
                let values = match asked.look() {
                    Ok(values) => values,
                    Err(TryRecvError::Empty) if !flying.is_empty() => break,
                    Err(TryRecvError::Empty) => {
                        link.end_pieces()?;
                        match next_asked(&mut asked) {
                            Ok(values) => values,
                            Err(_) => {
                                open = false;
                                break;
                            }
                        }
                    }
                    Err(TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                };
                let of_sum = match among(taken) {
                    Some(of) => Ring {
                        nodes: of,
                        wire: Wire::F32,
                        ..ring
                    },
                    None => ring,
                };
                taken += 1;
                let mut sum = Summing {
                    ring: of_sum,
                    values,
                    first: 0,
                    step: 0,
                    partners: Vec::new(),
                    got: Vec::new(),
                };
                of_sum.send(&mut sum, link)?;
                flying.push_back((sum, false));
                quiet = Instant::now();
            }
            // each sum may receive a step only once every older sum has received it
            let mut moved = false;
            let mut oldest_step = u32::MAX;
            for (sum, done) in &mut flying {
                if !*done && sum.step < oldest_step {
                    let ring = sum.ring;
                    let (here, finished) = ring.advance(sum, link)?;
                    moved |= here;
                    *done = finished;
                }
                if !*done {
                    oldest_step = oldest_step.min(sum.step);
                }
            }
            while flying.front().is_some_and(|(_, done)| *done) {
                let (sum, _) = flying.pop_front().expect("looked at");
                if !answer.give(Ok(sum.values)) {
                    return Ok(());
                }
            }
            counts.turns += 1;
            link.release_pieces()?;
            if served.elapsed() >= waiting.serve_every {
                link.poll_links()?;
                counts.looks += 1;
                served = Instant::now();
            }
            if moved {
                quiet = Instant::now();
            } else if !flying.is_empty() {
                let waited = quiet.elapsed();
                if waited > PATIENCE {
                    return Err(EngineError::InvalidConfig(
                        "nothing arrived for the sums in flight",
                    ));
                }
                if waited > waiting.spin {
                    counts.yields += 1;
                    std::thread::yield_now();
                }
            }
        }
        link.end_pieces()
    };
    if let Err(e) = run() {
        let _ = answer.give(Err(e));
    }
}

/// The bytes before every message of a scattered sum in flight: the sum's number in its pass (4), the step (1), none (1), the message's length (2).
const SHARE_HEAD: usize = 8;

/// A scattered sum in flight (`sum_shares_overlapped`).
struct Share {
    seq: u32,
    values: Vec<f32>,
    /// The step it waits for: scatter levels `0..levels`, then gather levels back down, `levels..2 * levels`.
    step: usize,
    /// The range this PC still sums (while scattering), the ranges before every level.
    from: usize,
    len: usize,
    held: Vec<(usize, usize)>,
    /// This PC's own rounded quarter of the level (scattering), and its packed share (gathering).
    own: Vec<f32>,
    mine: Vec<u8>,
    /// The partners of the step, the length of the message each sends, and what has come of it.
    wanted: Vec<(usize, usize, Option<Vec<u8>>)>,
}

/// A message of a scattered sum coming from a partner, its datagrams put together.
struct Arriving {
    seq: u32,
    step: u8,
    len: usize,
    bytes: Vec<u8>,
}

/// Several scattered sums in flight at once (PERF-322): the sum of `allreduce::sum_scattered`, with the same bits, each step of each sum sent as soon as the one before is in. A link carries two messages of
/// every sum (a level scattering and the same level gathering), whose order depends on timing, so every message starts with its sum's number in the pass and its step; the PCs ask their sums in one order and
/// so number them alike. Each pass starts at number 0, and a partner's messages are read only while a sum of this pass waits for one of its messages, so nothing of the next pass is read. Needs a transport that
/// hands over datagrams (`poll_datagram`), 4 or 16 PCs with the links of the groups of four, a wire that packs and whole blocks for every PC in every sum.
pub fn sum_shares_overlapped<E: Exchange>(
    me: usize,
    nodes: usize,
    wire: Wire,
    waiting: Waiting,
    link: &mut E,
    mut asked: impl Asking,
    mut answer: impl Answering,
) {
    let levels = (nodes.trailing_zeros() / 2) as usize;
    let partner = |level: usize, j: usize| me ^ ((j ^ ((me >> (2 * level)) & 3)) << (2 * level));
    let partners: Vec<usize> = (0..levels)
        .flat_map(|level| {
            (0..4)
                .filter(move |&j| j != (me >> (2 * level)) & 3)
                .map(move |j| me ^ ((j ^ ((me >> (2 * level)) & 3)) << (2 * level)))
        })
        .collect();
    let mut counts = Counts::default();
    let mut run = || -> Result<()> {
        let mut flying: VecDeque<(Share, bool)> = VecDeque::new();
        // messages that have come for a sum or a step not yet waiting for them: (sum, step, partner, bytes)
        let mut early: Vec<(u32, u8, usize, Vec<u8>)> = Vec::new();
        let mut arriving: Vec<Option<Arriving>> = (0..nodes).map(|_| None).collect();
        let (mut open, mut next) = (true, 0_u32);
        let (mut quiet, mut served) = (Instant::now(), Instant::now());
        let send = |link: &mut E, to: usize, seq: u32, step: usize, message: &[u8]| -> Result<()> {
            if message.len() > usize::from(u16::MAX) {
                return Err(EngineError::InvalidConfig(
                    "a message of a scattered sum in flight is too long",
                ));
            }
            let mut bytes = Vec::with_capacity(SHARE_HEAD + message.len());
            bytes.extend_from_slice(&seq.to_le_bytes());
            bytes.extend_from_slice(&[step as u8, 0]);
            bytes.extend_from_slice(&(message.len() as u16).to_le_bytes());
            bytes.extend_from_slice(message);
            link.send_piece(to, &bytes)
        };
        // starts the step `sum` is at: what it sends goes at once, and what it waits for is written down
        let start = |sum: &mut Share, link: &mut E| -> Result<()> {
            sum.wanted.clear();
            if sum.step < levels {
                let level = sum.step;
                let (from, quarter, place) = (sum.from, sum.len / 4, (me >> (2 * level)) & 3);
                let mut message = Vec::new();
                for j in 0..4 {
                    pack_message(
                        &mut sum.values[from + j * quarter..from + (j + 1) * quarter],
                        wire,
                        &mut message,
                    )?;
                    if j == place {
                        sum.own = sum.values[from + place * quarter..from + (place + 1) * quarter]
                            .to_vec();
                    } else {
                        send(link, partner(level, j), sum.seq, sum.step, &message)?;
                    }
                }
                let bytes = packed_bytes(quarter, wire);
                sum.wanted.extend(
                    (0..4)
                        .filter(|&j| j != place)
                        .map(|j| (partner(level, j), bytes, None)),
                );
            } else {
                let level = 2 * levels - 1 - sum.step;
                let place = (me >> (2 * level)) & 3;
                for j in (0..4).filter(|&j| j != place) {
                    send(link, partner(level, j), sum.seq, sum.step, &sum.mine)?;
                }
                let bytes = sum.mine.len();
                sum.wanted.extend(
                    (0..4)
                        .filter(|&j| j != place)
                        .map(|j| (partner(level, j), bytes, None)),
                );
            }
            Ok(())
        };
        // takes the step's messages, all there, into the sum; whether the sum is done
        let finish = |sum: &mut Share| -> Result<bool> {
            if sum.step < levels {
                let level = sum.step;
                let (from, quarter, place) = (sum.from, sum.len / 4, (me >> (2 * level)) & 3);
                let mut theirs = vec![0_f32; 3 * quarter];
                for ((_, _, message), into) in
                    sum.wanted.iter().zip(theirs.chunks_exact_mut(quarter))
                {
                    unpack_message(message.as_deref().expect("every message is in"), wire, into);
                }
                let own = &sum.own;
                // the four by their place in the group, added as a group of four adds them
                let at = |j: usize| -> &[f32] {
                    if j == place {
                        own
                    } else {
                        let k = if j < place { j } else { j - 1 };
                        &theirs[k * quarter..(k + 1) * quarter]
                    }
                };
                let (a, b, c, d) = (at(0), at(1), at(2), at(3));
                for ((((v, &a), &b), &c), &d) in sum.values
                    [from + place * quarter..from + (place + 1) * quarter]
                    .iter_mut()
                    .zip(a)
                    .zip(b)
                    .zip(c)
                    .zip(d)
                {
                    *v = (a + b) + (c + d);
                }
                sum.held.push((from, sum.len));
                (sum.from, sum.len) = (from + place * quarter, quarter);
                sum.step += 1;
                if sum.step == levels {
                    // this PC's share of the sum, rounded once, as every PC takes it
                    pack_message(
                        &mut sum.values[sum.from..sum.from + sum.len],
                        Wire::Q8,
                        &mut sum.mine,
                    )?;
                }
                return Ok(false);
            }
            let level = 2 * levels - 1 - sum.step;
            let (outer, whole) = sum.held[level];
            let (quarter, place) = (whole / 4, (me >> (2 * level)) & 3);
            let mut shares: [Vec<u8>; 4] = Default::default();
            for (j, (_, _, message)) in (0..4).filter(|&j| j != place).zip(sum.wanted.iter_mut()) {
                let message = message.take().expect("every message is in");
                unpack_message(
                    &message,
                    Wire::Q8,
                    &mut sum.values[outer + j * quarter..outer + (j + 1) * quarter],
                );
                shares[j] = message;
            }
            shares[place] = std::mem::take(&mut sum.mine);
            sum.mine = shares.concat();
            sum.step += 1;
            Ok(sum.step == 2 * levels)
        };
        // the messages of `sum`'s step that came before it waited for them
        let claim = |sum: &mut Share, early: &mut Vec<(u32, u8, usize, Vec<u8>)>| {
            for (from, len, got) in &mut sum.wanted {
                if let Some(at) = early.iter().position(|(seq, step, p, bytes)| {
                    *seq == sum.seq
                        && usize::from(*step) == sum.step
                        && p == from
                        && bytes.len() == *len
                }) {
                    *got = Some(early.swap_remove(at).3);
                }
            }
        };
        while open || !flying.is_empty() {
            // new sums send their first step at once; with nothing in flight the thread sleeps until one is asked for
            loop {
                let values = match asked.look() {
                    Ok(values) => values,
                    Err(TryRecvError::Empty) if !flying.is_empty() => break,
                    Err(TryRecvError::Empty) => {
                        link.end_pieces()?;
                        match next_asked(&mut asked) {
                            Ok(values) => values,
                            Err(_) => {
                                open = false;
                                break;
                            }
                        }
                    }
                    Err(TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                };
                if !scatter_applies(nodes, values.len()) || !packs(wire) {
                    return Err(EngineError::InvalidConfig(
                        "a scattered sum takes 4 or 16 nodes, a wire that packs and whole blocks for every node",
                    ));
                }
                let len = values.len();
                let mut sum = Share {
                    seq: next,
                    values,
                    step: 0,
                    from: 0,
                    len,
                    held: Vec::new(),
                    own: Vec::new(),
                    mine: Vec::new(),
                    wanted: Vec::new(),
                };
                next += 1;
                start(&mut sum, link)?;
                claim(&mut sum, &mut early);
                flying.push_back((sum, false));
                quiet = Instant::now();
            }
            // what has arrived from the partners a sum waits for: put together, kept until its sum takes it
            let mut moved = false;
            for &p in &partners {
                while flying.iter().any(|(sum, done)| {
                    !done
                        && sum
                            .wanted
                            .iter()
                            .any(|(from, _, got)| *from == p && got.is_none())
                }) {
                    let Some(datagram) = link.poll_datagram(p)? else {
                        break;
                    };
                    moved = true;
                    let piece = match arriving[p].take() {
                        None => {
                            if datagram.len() < SHARE_HEAD {
                                return Err(EngineError::InvalidConfig(
                                    "a message of a scattered sum without its head",
                                ));
                            }
                            let seq = u32::from_le_bytes([
                                datagram[0],
                                datagram[1],
                                datagram[2],
                                datagram[3],
                            ]);
                            let len = usize::from(u16::from_le_bytes([datagram[6], datagram[7]]));
                            Arriving {
                                seq,
                                step: datagram[4],
                                len,
                                bytes: datagram[SHARE_HEAD..].to_vec(),
                            }
                        }
                        Some(mut piece) => {
                            piece.bytes.extend_from_slice(&datagram);
                            piece
                        }
                    };
                    if piece.bytes.len() < piece.len {
                        arriving[p] = Some(piece);
                        continue;
                    }
                    if piece.bytes.len() > piece.len {
                        return Err(EngineError::InvalidConfig(
                            "a message of a scattered sum longer than it says",
                        ));
                    }
                    let waiting = flying.iter_mut().find(|(sum, _)| {
                        sum.seq == piece.seq && sum.step == usize::from(piece.step)
                    });
                    match waiting.and_then(|(sum, _)| {
                        sum.wanted
                            .iter_mut()
                            .find(|(from, _, got)| *from == p && got.is_none())
                    }) {
                        Some((_, len, got)) if *len == piece.len => *got = Some(piece.bytes),
                        Some(_) => {
                            return Err(EngineError::InvalidConfig(
                                "a message of a scattered sum of the wrong size",
                            ));
                        }
                        None => early.push((piece.seq, piece.step, p, piece.bytes)),
                    }
                }
            }
            // every sum whose step's messages are all in takes them and sends its next step, which may find messages already come
            for (sum, done) in &mut flying {
                while !*done && sum.wanted.iter().all(|(_, _, got)| got.is_some()) {
                    moved = true;
                    if finish(sum)? {
                        *done = true;
                        break;
                    }
                    start(sum, link)?;
                    claim(sum, &mut early);
                }
            }
            while flying.front().is_some_and(|(_, done)| *done) {
                let (sum, _) = flying.pop_front().expect("looked at");
                if !answer.give(Ok(sum.values)) {
                    return Ok(());
                }
            }
            counts.turns += 1;
            link.release_pieces()?;
            if served.elapsed() >= waiting.serve_every {
                link.poll_links()?;
                counts.looks += 1;
                served = Instant::now();
            }
            if moved {
                quiet = Instant::now();
            } else if !flying.is_empty() {
                let waited = quiet.elapsed();
                if waited > PATIENCE {
                    return Err(EngineError::InvalidConfig(
                        "nothing arrived for the scattered sums in flight",
                    ));
                }
                if waited > waiting.spin {
                    counts.yields += 1;
                    std::thread::yield_now();
                }
            }
        }
        link.end_pieces()
    };
    if let Err(e) = run() {
        let _ = answer.give(Err(e));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allreduce::butterfly_sum_wire;
    use crate::nemotron_ring::channel_links;
    use std::sync::mpsc::channel;

    /// Scattered sums in flight give each PC, in order, the bits of scattered sums made one at a time: 4 and 16 PCs, vectors of different lengths, several passes over the same links.
    #[test]
    fn scattered_sums_in_flight_give_the_bits_of_one_at_a_time() {
        use crate::allreduce::sum_scattered;
        for n in [4_usize, 16] {
            let vectors = |me: usize, pass: usize| -> Vec<Vec<f32>> {
                [n * 64, 2048, 2048 * 4, n * 64 * 3, 2048, 2048 * 2]
                    .iter()
                    .enumerate()
                    .map(|(k, &len)| {
                        (0..len)
                            .map(|i| {
                                ((i * 7 + me * 13 + k * 31 + pass * 5) % 101) as f32 * 0.37 - 18.
                                    + me as f32 * 1e-3
                            })
                            .collect()
                    })
                    .collect()
            };
            for wire in [
                Wire::Q8,
                Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
            ] {
                let run = |together: bool| -> Vec<Vec<Vec<u32>>> {
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = channel_links(n)
                            .into_iter()
                            .enumerate()
                            .map(|(me, mut link)| {
                                scope.spawn(move || {
                                    let mut out = Vec::new();
                                    for pass in 0..3 {
                                        let mut sums = vectors(me, pass);
                                        if together {
                                            let (ask, asked) = channel();
                                            let (answer, answered) = channel();
                                            sums.drain(..).for_each(|v| ask.send(v).unwrap());
                                            drop(ask);
                                            sum_shares_overlapped(
                                                me,
                                                n,
                                                wire,
                                                Waiting::default(),
                                                &mut link,
                                                asked,
                                                answer,
                                            );
                                            sums = answered.iter().map(Result::unwrap).collect();
                                        } else {
                                            sums.iter_mut().for_each(|v| {
                                                sum_scattered(me, n, v, &mut link, wire).unwrap()
                                            });
                                        }
                                        out.extend(sums.into_iter().map(|v| {
                                            v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                                        }));
                                    }
                                    out
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                };
                assert_eq!(run(true), run(false), "{n} nodes, {wire:?}");
            }
        }
    }

    /// Tables summed among a group, in flight with sums over the whole ring (PERF-332), give each PC, in order, the bits of `sum_among` and of the ring's sums made one at a time: groups of 2, 4 and 8 of rings of 4, 8
    /// and 16 (a group of 8 of 16 on groups of four takes a step of four and a step of two, both beside the ring's steps), a table's value filled by one PC of the group only.
    #[test]
    fn tables_among_a_group_in_flight_with_the_rings_sums_give_the_bits_of_one_at_a_time() {
        use crate::allreduce::sum_among;
        for (n, of) in [(4_usize, 2_usize), (8, 4), (16, 8), (16, 2), (16, 16)] {
            // table, table, partial, partial, partial, table, partial: lengths of their own
            let kinds = [
                (true, 96_usize),
                (true, 4096 * 3),
                (false, 2048),
                (false, 130),
                (false, 2048 * 4),
                (true, 17 * of),
                (false, 64),
            ];
            let vectors = |me: usize, pass: usize| -> Vec<Vec<f32>> {
                kinds
                    .iter()
                    .enumerate()
                    .map(|(k, &(table, len))| {
                        (0..len)
                            .map(|i| {
                                let value = ((i * 7 + me * 13 + k * 31 + pass * 5) % 101) as f32
                                    * 0.37
                                    - 18.
                                    + me as f32 * 1e-3;
                                let filled_by = (me / of) * of + (i % of);
                                if table && filled_by != me { 0. } else { value }
                            })
                            .collect()
                    })
                    .collect()
            };
            for radix in [2, 4] {
                for wire in [
                    Wire::F32,
                    Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
                ] {
                    let run = |together: bool| -> Vec<Vec<Vec<u32>>> {
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = channel_links(n)
                                .into_iter()
                                .enumerate()
                                .map(|(me, mut link)| {
                                    link.set_radix(radix);
                                    scope.spawn(move || {
                                        let mut out = Vec::new();
                                        for pass in 0..3 {
                                            let mut sums = vectors(me, pass);
                                            if together {
                                                let (ask, asked) = channel();
                                                let (answer, answered) = channel();
                                                sums.drain(..).for_each(|v| ask.send(v).unwrap());
                                                drop(ask);
                                                sum_overlapped_among(
                                                    me,
                                                    n,
                                                    wire,
                                                    radix,
                                                    Waiting::default(),
                                                    &mut link,
                                                    asked,
                                                    answer,
                                                    |k| kinds[k].0.then_some(of),
                                                );
                                                sums =
                                                    answered.iter().map(Result::unwrap).collect();
                                            } else {
                                                for (v, &(table, _)) in sums.iter_mut().zip(&kinds)
                                                {
                                                    if table {
                                                        sum_among(me, of, v, &mut link).unwrap();
                                                    } else {
                                                        butterfly_sum_wire(
                                                            me, n, v, &mut link, wire,
                                                        )
                                                        .unwrap();
                                                    }
                                                }
                                            }
                                            out.extend(sums.into_iter().map(|v| {
                                                v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                                            }));
                                        }
                                        out
                                    })
                                })
                                .collect();
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        })
                    };
                    assert_eq!(
                        run(true),
                        run(false),
                        "{n} nodes, groups of {of}, radix {radix}, {wire:?}"
                    );
                }
            }
        }
    }

    /// Several sums asked for at once give each PC, in order, the bits of the sums made one at a time: pairs and groups of four, every wire the ring sends, vectors of different lengths.
    #[test]
    fn sums_in_flight_give_the_bits_of_one_at_a_time() {
        for n in [2_usize, 4, 8, 16] {
            let vectors = |me: usize| -> Vec<Vec<f32>> {
                [64, 2048, 130, 2048, 1]
                    .iter()
                    .enumerate()
                    .map(|(k, &len)| {
                        (0..len)
                            .map(|i| {
                                ((i * 7 + me * 13 + k * 31) % 101) as f32 * 0.37 - 18.
                                    + me as f32 * 1e-3
                            })
                            .collect()
                    })
                    .collect()
            };
            for radix in [2, 4] {
                for wire in [
                    Wire::F32,
                    Wire::F16,
                    Wire::Q8,
                    Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
                ] {
                    let run = |together: bool, waiting: Waiting| -> Vec<Vec<Vec<u32>>> {
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = channel_links(n)
                                .into_iter()
                                .enumerate()
                                .map(|(me, mut link)| {
                                    link.set_radix(radix);
                                    scope.spawn(move || {
                                        let mut sums = vectors(me);
                                        if together {
                                            let (ask, asked) = channel();
                                            let (answer, answered) = channel();
                                            sums.drain(..).for_each(|v| ask.send(v).unwrap());
                                            drop(ask);
                                            sum_overlapped(
                                                me, n, wire, radix, waiting, &mut link, asked,
                                                answer,
                                            );
                                            sums = answered.iter().map(Result::unwrap).collect();
                                        } else {
                                            sums.iter_mut().for_each(|v| {
                                                butterfly_sum_wire(me, n, v, &mut link, wire)
                                                    .unwrap()
                                            });
                                        }
                                        sums.into_iter()
                                            .map(|v| v.into_iter().map(f32::to_bits).collect())
                                            .collect::<Vec<_>>()
                                    })
                                })
                                .collect();
                            handles.into_iter().map(|h| h.join().unwrap()).collect()
                        })
                    };
                    let alone = run(false, Waiting::default());
                    // every way of waiting gives the bits of the sums one at a time
                    for waiting in [
                        Waiting::default(),
                        Waiting::FIRST,
                        Waiting {
                            serve_every: Duration::ZERO,
                            spin: SPIN,
                        },
                        Waiting {
                            serve_every: SERVE_EVERY,
                            spin: Duration::ZERO,
                        },
                    ] {
                        assert_eq!(
                            run(true, waiting),
                            alone,
                            "{n} nodes, radix {radix}, {wire:?}, {waiting:?}"
                        );
                    }
                }
            }
        }
    }
}
