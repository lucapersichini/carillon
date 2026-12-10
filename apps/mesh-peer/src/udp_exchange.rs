//! The exchange of one node of a ring over the reliable authenticated UDP links to its butterfly partners (`udp_link`, `mesh_engine::allreduce::Exchange`): a vector goes as messages of at most `MAX_PAYLOAD` bytes, all sent
//! before any is received (a window of 8 messages holds a 6-row vector), as four bytes a value, for `Wire::F16` two (`mesh_engine::fp16`: the values are already FP16 values, packed with the F16C instructions) or, for
//! `Wire::Q8`, a byte a value and two of scale every 64 (`mesh_engine::q8`: the butterfly packs, the partner's message is unpacked when it is all here, as a datagram may cut a block).
//!
//! The BASE of the ring (ADR 0101): while the node waits for its partner's message it polls the socket, and at every poll that finds nothing it reads a few cache lines of the next layer's weights ahead
//! (`mesh_engine::read_ahead`), so that the memory, idle during the exchange, brings the next layer's weights into the caches. A node with no read-ahead set costs nothing extra.
use crate::udp_link::{
    ConnectedUdp, LinkLimit, LinkStats, MAX_PAYLOAD, Role, SessionKeys, UdpLink,
};
use mesh_engine::EngineError;
use mesh_engine::allreduce::{Exchange, Wire, packed_bytes, packs, unpack_message};
use mesh_engine::fp16::{pack_f16_into, unpack_f16_into};
use mesh_engine::q8::{unpack_q8_into, wire_bytes};
use mesh_engine::read_ahead::ReadAheadCursor;
use std::cell::RefCell;
use std::io;
use std::time::{Duration, Instant};

type Link = UdpLink<ConnectedUdp>;

/// Cache lines (64 bytes) of the read-ahead a node reads at a poll of the socket that found nothing: the smallest step measured was the best (PERF-197) and keeps the delay in noticing a message within a microsecond or two.
pub const READ_AHEAD_LINES_PER_POLL: usize = 64;

/// A message of at least this many bytes is cut into at least `DEFAULT_MIN_DATAGRAMS` datagrams (PERF-229): below it, one datagram is the cheapest (a step of 1,344 bytes costs 20 microseconds, 2,688 about 22).
pub const SPLIT_FROM: usize = 4096;
/// The fewest datagrams a message of `SPLIT_FROM` bytes or more is cut into, unless the node is told otherwise: 1, a message goes in datagrams of the largest payload (the way before PERF-229).
/// On the real ring (16 4 vCPU / 32 GiB (AMD EPYC 9R14) in a private network, PERF-229) 2 is better: a pass of one row (5,376 bytes a message) takes 1.5 to 1.6 ms less in two datagrams of 2,692 bytes than in one of 5,378 (-9 percent, in both prompts, the two runs of each
/// apart), two rows in two of 5,380 bytes -1.2 ms, five rows in four of 6,724 -1.2 ms; more datagrams than that are slower (4 for a row: +1.6 ms, 4 for two rows: +2.1, 5 for five rows: +2.9). The tokens do not depend on the cut.
/// It is a property of that network, set by the launcher like the largest payload (`--min-datagrams 2`) and NOT the default: it was measured in a private network only (2 to 6 percent of the datagrams sent again, 33 scenarios), the link recovers a
/// loss from its oldest unacknowledged datagram and drops the ones that arrive ahead, so more datagrams a message are more chances of a stall on a lossy network, and a LAN of ordinary PCs needs its own measurement.
pub const DEFAULT_MIN_DATAGRAMS: usize = 1;
/// A message that needs more datagrams than this at the largest payload is not cut into equal ones (the link's window is 8 unacknowledged datagrams and a message of 8 or more waits for a retransmission, PERF-228).
const MAX_EQUAL_DATAGRAMS: usize = 7;

/// The datagram payload of a ring on an ordinary network, and the node program's default: with the link's 33 bytes of header and tag it is an IP packet that an Ethernet of 1,500 carries whole, with no fragments.
pub const ETHERNET_PAYLOAD: usize = 1436;

/// The window and the acknowledgements of their own the links of a ring take for datagrams of `payload` bytes, unless told otherwise (the owner's decision of 2026-11-26). At an Ethernet's size (up to 1,472 bytes of
/// payload) 64 datagrams unacknowledged and an acknowledgement every 16 (PERF-242, 16 machines, an emulated 1 Gbit/s card with a switch: a prompt of 1,024 tokens in 11.0 s against 15.1, the generation after it unchanged,
/// the same tokens). A node that is late then gets more sent again (31 to 42 percent against 10 on an oversubscribed laptop). Above that size the links' own 8 and none: in a private network with datagrams of 8,192 bytes a window of 24
/// gave 4 percent only, and 64 of them would overflow the receiver's buffer.
pub fn default_window(payload: usize) -> (usize, usize) {
    if payload <= 1472 { (64, 16) } else { (8, 0) }
}

/// The largest message of the 8-bit wire that goes in parts (`set_pieces`): one and two rows of 2,688 values. A longer one goes whole, since its parts would fill the link's window of 8 unacknowledged datagrams.
pub const PIECES_MAX_BYTES: usize = 6144;
/// The most parts a message goes in.
pub const MAX_PIECES: usize = 4;
/// The largest message that goes by groups of four (`set_radix`): a step of a group sends it to three partners and then reads theirs, so it must fit the links' windows (3 datagrams of 8,192 bytes, 12 of an Ethernet's size);
/// a longer one (a prompt's pass), whose time is its bytes and not the steps' count, goes by the plain butterfly.
pub const RADIX_MAX_BYTES: usize = 16 * 1024;

/// The index distances of the partners a node of a ring of `nodes` has links to: 1, 2, 4, ... (the butterfly) and, with `radix` 4, the third member of each group of four (3, 12, ...). A node's port of a link is its place in
/// this list, so the butterfly's ports are the same with and without groups.
pub fn link_distances(nodes: usize, radix: usize) -> Vec<usize> {
    let bits = if nodes.is_power_of_two() {
        nodes.trailing_zeros()
    } else {
        0
    };
    let mut distances: Vec<usize> = (0..bits).map(|b| 1 << b).collect();
    if radix == 4 {
        distances.extend(
            (0..bits)
                .step_by(2)
                .filter(|b| b + 1 < bits)
                .map(|b| 3 << b),
        );
    }
    distances
}

/// The size of the datagrams a message of `len` bytes is cut into when `max_payload` is the largest datagram payload and the message goes in at least `min_datagrams` equal datagrams (the fewest that each fit `max_payload`, and
/// at least `min_datagrams`, for a message of `SPLIT_FROM` bytes or more; a smaller message, or `min_datagrams` 1, is cut into datagrams of `max_payload` as before). A multiple of 4, so that every datagram holds whole values
/// of either wire; the last one may be shorter. A link holds 8 unacknowledged datagrams and the acknowledgements ride on the next messages, so a message of 8 or more datagrams makes a swap wait for a retransmission (PERF-228):
/// `min_datagrams` stays small and `max_payload` is the private network's 8,192.
pub fn datagram_cut(len: usize, max_payload: usize, min_datagrams: usize) -> usize {
    if len < SPLIT_FROM || min_datagrams <= 1 {
        return max_payload;
    }
    let datagrams = len.div_ceil(max_payload).max(min_datagrams);
    if datagrams > MAX_EQUAL_DATAGRAMS {
        return max_payload; // a long message (a prompt's pass) is cut as before: full datagrams and a shorter last one
    }
    len.div_ceil(datagrams).next_multiple_of(4).min(max_payload)
}

/// How long one swap of the node took (`UdpExchange::record_steps`): with which partner, how many values it sent, and the microseconds from the call to the end of the partner's message.
#[derive(Clone, Copy, Debug)]
pub struct StepSample {
    pub partner: u16,
    pub values: u32,
    pub micros: f32,
}

/// A wait for a partner's message of `SLOW_WAIT` or more (PERF-259): which of the swaps counted since the last `take_slow_waits`, with whom, how long, and what the link to that partner sent again, was sent twice and
/// got ahead of a missing datagram (dropped) meanwhile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlowWait {
    pub swap: u32,
    pub partner: u16,
    pub millis: f32,
    pub retransmitted: u64,
    pub duplicates: u64,
    pub ahead: u64,
}

/// What counts as a long wait: far above a step of the exchange (tens of microseconds) and the longest retransmission timeout is 250 ms.
pub const SLOW_WAIT: Duration = Duration::from_millis(100);
/// The most long waits kept between two readings (the rest are only counted).
const MOST_SLOW_WAITS: usize = 32;

/// How the values of a swap go on the wire.
#[derive(Clone, Copy)]
enum Form<'a> {
    /// Four bytes a value.
    F32,
    /// Two bytes a value: the values are FP16 values (`Wire::F16`).
    F16,
    /// The 8-bit wire (`Wire::Q8`): the message the butterfly packed, the last `tail` values as FP16.
    Q8 { packed: &'a [u8], tail: usize },
    /// Bytes as they are (`Exchange::swap_packed`): what arrives is left in the exchange's `whole`.
    Bytes(&'a [u8]),
}

/// The links of one node to the PCs at index distance 1, 2, 4, ... of a power-of-two ring, and the buffers of its exchanges.
pub struct UdpExchange {
    links: Vec<Option<Link>>,
    bytes: Vec<u8>,
    got: Vec<u8>,
    /// The partner's message of the block wire, gathered from its datagrams.
    whole: Vec<u8>,
    failure: Option<io::Error>,
    read_ahead: Option<ReadAheadCursor>,
    /// The largest datagram payload a vector is cut into (`MAX_PAYLOAD` unless set): a network that loses IP fragments (a datagram above its MTU, 1,472 bytes of payload on an Ethernet of 1,500) needs it below the MTU.
    payload: usize,
    /// The fewest datagrams a message of `SPLIT_FROM` bytes or more is cut into (`datagram_cut`).
    min_datagrams: usize,
    /// The swaps' times while recording (`record_steps`).
    step_log: Option<Vec<StepSample>>,
    /// In how many parts a message of the 8-bit wire of up to `PIECES_MAX_BYTES` goes (`set_pieces`).
    pieces: usize,
    /// 2, the plain butterfly, or 4, groups of four (`set_radix`).
    radix: usize,
    /// Long sums halved (`set_halving`).
    halving: bool,
    /// Whether short sums may be in flight together (`set_overlapping`); on, and the node decides when (PERF-293).
    overlapping: bool,
    /// The delay of the emulated card (`set_link_delay`).
    link_delay: Duration,
    /// The swaps with one partner counted since the last reading of the long waits, those that were long (all of them counted), and the first of them.
    swaps: u32,
    slow_count: u32,
    slow: Vec<SlowWait>,
}

impl UdpExchange {
    /// A node of a ring of `nodes` PCs, with no link yet (`set_link`).
    pub fn new(nodes: usize) -> Self {
        Self {
            links: (0..nodes).map(|_| None).collect(),
            bytes: Vec::new(),
            got: Vec::new(),
            whole: Vec::new(),
            failure: None,
            read_ahead: None,
            payload: MAX_PAYLOAD,
            min_datagrams: DEFAULT_MIN_DATAGRAMS,
            step_log: None,
            pieces: 1,
            radix: 2,
            halving: false,
            overlapping: true,
            link_delay: Duration::ZERO,
            swaps: 0,
            slow_count: 0,
            slow: Vec::new(),
        }
    }

    /// 2 (the default): the butterfly swaps with one partner a step. 4: groups of four, three partners a step and half the steps, for messages of up to `RADIX_MAX_BYTES` (`mesh_engine::allreduce`); the node needs the links
    /// of `link_distances(nodes, 4)`. EVERY node of the ring must be told the same. On a rounding wire the bits differ from the plain butterfly's; the swaps of a group are not in the steps' log.
    pub fn set_radix(&mut self, radix: usize) -> io::Result<()> {
        if radix != 2 && radix != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a step of the butterfly joins 2 or 4 nodes",
            ));
        }
        self.radix = radix;
        Ok(())
    }

    /// Long sums (above `RADIX_MAX_BYTES`) halved on a ring of 8 or more (`mesh_engine::allreduce::butterfly_halved`: the butterfly's bits, about a third fewer bytes at 16 nodes, 7 steps instead of 4). Off unless asked; the
    /// same on every node.
    pub fn set_halving(&mut self, on: bool) {
        self.halving = on;
    }

    /// A latency added to the emulated card of the next `set_link_limit` (`LinkLimit::delayed`): for measurements.
    pub fn set_link_delay(&mut self, delay: Duration) {
        self.link_delay = delay;
    }

    /// Short sums (up to `RADIX_MAX_BYTES`) may be in flight together (`mesh_engine::overlapped`: the same bits, their waits overlap). On: whether a round's rows use it is the node's choice (`Qwen36Node::time_rounds`); the same on every node.
    /// For measurements: whether the datagrams of a message to a partner are handed to the system in one call (the default) or one each (`UdpLink::set_together`; PERF-288). The same datagrams arrive either way.
    pub fn set_send_together(&mut self, on: bool) {
        for link in self.links.iter_mut().flatten() {
            link.set_together(on);
        }
    }

    pub fn set_overlapping(&mut self, on: bool) {
        self.overlapping = on;
    }

    /// Since the last call: how many waits for a partner's message lasted `SLOW_WAIT` or more, and the first of them. The swaps start being counted again.
    pub fn take_slow_waits(&mut self) -> (u32, Vec<SlowWait>) {
        self.swaps = 0;
        (
            std::mem::take(&mut self.slow_count),
            std::mem::take(&mut self.slow),
        )
    }

    fn note_wait(&mut self, partner: usize, started: Instant, before: LinkStats) {
        let (swap, took) = (self.swaps, started.elapsed());
        self.swaps = self.swaps.wrapping_add(1);
        if took < SLOW_WAIT {
            return;
        }
        self.slow_count += 1;
        if self.slow.len() < MOST_SLOW_WAITS
            && let Some(link) = self.links[partner].as_ref()
        {
            let after = link.stats();
            self.slow.push(SlowWait {
                swap,
                partner: partner as u16,
                millis: took.as_secs_f32() * 1e3,
                retransmitted: after.retransmitted - before.retransmitted,
                duplicates: after.duplicates - before.duplicates,
                ahead: after.ahead - before.ahead,
            });
        }
    }

    fn stats_of(&self, partner: usize) -> LinkStats {
        self.links
            .get(partner)
            .and_then(Option::as_ref)
            .map_or_else(LinkStats::default, |l| l.stats())
    }

    /// The message of one step to every one of `partners`, then theirs, in order, into `received` (`values` a partner, `bytes` the message as it goes).
    fn group_io(
        &mut self,
        partners: &[usize],
        values: usize,
        wire: Wire,
        received: &mut [f32],
    ) -> io::Result<()> {
        let cut = datagram_cut(self.bytes.len(), self.payload, self.min_datagrams);
        for &partner in partners {
            let link = self
                .links
                .get_mut(partner)
                .and_then(Option::as_mut)
                .ok_or_else(|| io::Error::other("no link to that partner"))?;
            link.send_all(self.bytes.chunks(cut))?;
        }
        let mut whole = std::mem::take(&mut self.whole);
        whole.resize(self.bytes.len(), 0);
        let mut result = Ok(());
        for (&partner, recv) in partners.iter().zip(received.chunks_exact_mut(values)) {
            let (started, before) = (Instant::now(), self.stats_of(partner));
            result = self.recv_exact(partner, &mut whole);
            self.note_wait(partner, started, before);
            if result.is_err() {
                break;
            }
            let unpacking = crate::udp_link::profile::start();
            match wire {
                Wire::F16 => unpack_f16_into(&whole, recv),
                wire if packs(wire) => unpack_message(&whole, wire, recv),
                _ => {
                    for (value, word) in recv.iter_mut().zip(whole.as_chunks::<4>().0) {
                        *value = f32::from_le_bytes(*word);
                    }
                }
            }
            crate::udp_link::profile::end(unpacking, crate::udp_link::profile::UNPACK);
        }
        self.whole = whole;
        // a limited card's queue is empty before the node goes on to compute
        result.and_then(|()| {
            self.links
                .iter_mut()
                .flatten()
                .try_for_each(|link| link.drain())
        })
    }

    /// In how many parts the butterfly sends a message of the 8-bit wire of up to `PIECES_MAX_BYTES`, each part forwarded to the next step as soon as it is summed (`mesh_engine::allreduce`): 1, the default, whole; 2 to
    /// `MAX_PIECES`. The same bits either way. EVERY node of the ring must be told the same. The swaps of a message in parts are not in the steps' log.
    pub fn set_pieces(&mut self, pieces: usize) -> io::Result<()> {
        if !(1..=MAX_PIECES).contains(&pieces) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a message goes in 1 to 4 parts",
            ));
        }
        self.pieces = pieces;
        Ok(())
    }

    /// Waits for the next `out.len()` bytes of `partner`, servicing the other links and reading ahead while there is nothing.
    fn recv_exact(&mut self, partner: usize, out: &mut [u8]) -> io::Result<()> {
        let mut link = self.links[partner]
            .take()
            .ok_or_else(|| io::Error::other("no link to that partner"))?;
        let result = receive_into(
            &mut link,
            &mut self.links,
            &mut self.got,
            out,
            &mut self.read_ahead,
        );
        self.links[partner] = Some(link);
        result
    }

    fn failed(&mut self, e: io::Error) -> EngineError {
        self.failure = Some(e);
        EngineError::InvalidConfig("a link of the ring failed")
    }

    /// Starts (or, with `false`, stops) recording the time of every swap: the first swap after a layer's compute and the later ones of its butterfly are told apart by the partner (index distance 1, 2, 4 ...). Starting empties the log.
    pub fn record_steps(&mut self, on: bool) {
        self.step_log = on.then(|| Vec::with_capacity(60_000));
    }

    /// The swaps recorded since `record_steps(true)` (the log stays on and starts again empty).
    pub fn take_steps(&mut self) -> Vec<StepSample> {
        match self.step_log.as_mut() {
            Some(log) => std::mem::take(log),
            None => Vec::new(),
        }
    }

    /// Cuts every vector into datagrams of at most `bytes` of payload (a multiple of 4, 256 to `MAX_PAYLOAD`; the AEAD header and tag come on top). The partner need not do the same.
    pub fn set_datagram_payload(&mut self, bytes: usize) -> io::Result<()> {
        if !(256..=MAX_PAYLOAD).contains(&bytes) || !bytes.is_multiple_of(4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a datagram payload is a multiple of 4 bytes, 256 to MAX_PAYLOAD",
            ));
        }
        self.payload = bytes;
        Ok(())
    }

    /// The fewest datagrams a message of `SPLIT_FROM` bytes or more is cut into, 1 to 4 (1: as many as its size needs at the largest payload, the way before PERF-229).
    pub fn set_min_datagrams(&mut self, datagrams: usize) -> io::Result<()> {
        if !(1..=4).contains(&datagrams) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the fewest datagrams of a message is 1 to 4",
            ));
        }
        self.min_datagrams = datagrams;
        Ok(())
    }

    /// Busy polling on every link's socket (`UdpLink::set_busy_poll`): true when every link took it.
    pub fn set_busy_poll(&mut self, micros: u32) -> bool {
        let mut all = true;
        for link in self.links.iter_mut().flatten() {
            all &= link.set_busy_poll(micros);
        }
        all
    }

    /// An emulated network card for the whole node (`LinkLimit`): every link sends through ONE card of `mbps` megabits a second on an Ethernet of `mtu` bytes, with the store-and-forward of a switch when `switch`.
    /// `mbps` 0 takes the limit off. True when every link took it.
    pub fn set_link_limit(&mut self, mbps: u32, mtu: usize, switch: bool) -> io::Result<bool> {
        let delay = self.link_delay;
        let limit = if mbps == 0 {
            None
        } else {
            Some(LinkLimit::new(mbps, mtu, switch)?.delayed(delay))
        };
        let mut all = true;
        for link in self.links.iter_mut().flatten() {
            all &= link.set_limit(limit.clone());
        }
        Ok(all)
    }

    /// The window of every link (`UdpLink::set_window`).
    pub fn set_window(&mut self, window: usize) -> io::Result<()> {
        for link in self.links.iter_mut().flatten() {
            link.set_window(window)?;
        }
        Ok(())
    }

    /// The acknowledgements of their own of every link (`UdpLink::set_ack_every`).
    pub fn set_ack_every(&mut self, messages: usize) {
        for link in self.links.iter_mut().flatten() {
            link.set_ack_every(messages);
        }
    }

    /// The lowest timeout before a retransmission on every link (`UdpLink::set_rto_min`).
    pub fn set_rto_min(&mut self, minimum: Duration) {
        for link in self.links.iter_mut().flatten() {
            link.set_rto_min(minimum);
        }
    }

    /// What every link of the node has done so far, summed (messages sent and delivered, retransmitted, duplicates, acknowledgements alone ...): a scenario's share is the difference of two readings.
    pub fn link_totals(&self) -> LinkStats {
        let mut total = LinkStats::default();
        for s in self.links.iter().flatten().map(|l| l.stats()) {
            total.sent += s.sent;
            total.delivered += s.delivered;
            total.retransmitted += s.retransmitted;
            total.duplicates += s.duplicates;
            total.ahead += s.ahead;
            total.rejected += s.rejected;
            total.acks_alone += s.acks_alone;
        }
        total
    }

    /// The link to the PC at index `partner`.
    pub fn set_link(&mut self, partner: usize, link: Link) {
        self.links[partner] = Some(link);
    }

    /// How long a wait on any link may last without a message before it fails.
    pub fn set_give_up(&mut self, give_up: Duration) {
        for link in self.links.iter_mut().flatten() {
            link.set_give_up(give_up);
        }
    }

    /// The counters of every link of the node: (partner, sent, delivered, retransmitted).
    pub fn link_counters(&self) -> Vec<(usize, u64, u64, u64)> {
        self.links
            .iter()
            .enumerate()
            .filter_map(|(partner, l)| {
                l.as_ref().map(|l| {
                    let s = l.stats();
                    (partner, s.sent, s.delivered, s.retransmitted)
                })
            })
            .collect()
    }

    /// The read-ahead the node does itself while it waits for the next message (see the module's text); `None` for none. It is kept across the steps of a butterfly and handed back by `take_read_ahead`.
    pub fn set_read_ahead(&mut self, cursor: Option<ReadAheadCursor>) {
        self.read_ahead = cursor;
    }

    pub fn take_read_ahead(&mut self) -> Option<ReadAheadCursor> {
        self.read_ahead.take()
    }

    /// What a failed exchange says: the engine's error, the link's own error, and the counters of every link of the node (sent, delivered, retransmitted, duplicates, ahead, rejected, acknowledgements alone), to tell a
    /// lost datagram from a link that lost its state.
    pub fn describe_failure(&mut self, me: usize, e: EngineError) -> String {
        let stats: Vec<String> = self
            .links
            .iter()
            .flatten()
            .map(|l| format!("{:?}", l.stats()))
            .collect();
        format!(
            "node {me}: {e} ({:?}) links {stats:?}",
            self.failure.take().map(|f| f.to_string())
        )
    }

    /// `form`: how the values go (and how the partner's come back).
    fn swap_io(
        &mut self,
        partner: usize,
        send: &[f32],
        recv: &mut [f32],
        form: Form,
    ) -> io::Result<()> {
        self.bytes.clear();
        match form {
            Form::F32 => {
                for v in send {
                    self.bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            Form::F16 => {
                self.bytes.resize(2 * send.len(), 0);
                pack_f16_into(send, &mut self.bytes);
            }
            // the butterfly packed the message already (`Exchange::swap_q8`)
            Form::Q8 { packed, .. } => self.bytes.extend_from_slice(packed),
            Form::Bytes(bytes) => self.bytes.extend_from_slice(bytes),
        }
        let mut link = self.links[partner]
            .take()
            .ok_or_else(|| io::Error::other("no link to that partner"))?;
        let result = swap_over(
            &mut link,
            &mut self.links,
            &self.bytes,
            &mut self.got,
            &mut self.whole,
            recv,
            form,
            &mut self.read_ahead,
            self.payload,
            self.min_datagrams,
        )
        // a limited card's queue is empty before the node goes on to compute (nothing to wait for without a limit)
        .and_then(|()| link.drain());
        self.links[partner] = Some(link);
        result
    }

    fn swap_with(
        &mut self,
        partner: usize,
        send: &[f32],
        recv: &mut [f32],
        form: Form,
    ) -> mesh_engine::Result<()> {
        let (began, before) = (Instant::now(), self.stats_of(partner));
        let started = self.step_log.is_some().then_some(began);
        let result = self.swap_io(partner, send, recv, form);
        self.note_wait(partner, began, before);
        if let (Some(started), Some(log), Ok(())) = (started, self.step_log.as_mut(), &result) {
            log.push(StepSample {
                partner: partner as u16,
                values: send.len() as u32,
                micros: started.elapsed().as_secs_f32() * 1e6,
            });
        }
        result.map_err(|e| self.failed(e))
    }

    /// FAN-OUT step of the step-alone measurement (PERF-233): the same FP16 message to every node of `partners` at once, then the message of each of them (all of the same size), the way an all-to-all round would go with
    /// the links the ring has. The partners' messages are read into `recv` one after the other (the last one stays). Not part of the ring's butterfly.
    pub fn fan_f16(
        &mut self,
        partners: &[usize],
        send: &[f32],
        recv: &mut [f32],
    ) -> io::Result<()> {
        self.bytes.clear();
        self.bytes.resize(2 * send.len(), 0);
        pack_f16_into(send, &mut self.bytes);
        for &partner in partners {
            let link = self.links[partner]
                .as_mut()
                .ok_or_else(|| io::Error::other("no link to that partner"))?;
            link.send_all(self.bytes.chunks(datagram_cut(
                self.bytes.len(),
                self.payload,
                self.min_datagrams,
            )))?;
        }
        for &partner in partners {
            let mut link = self.links[partner]
                .take()
                .ok_or_else(|| io::Error::other("no link to that partner"))?;
            let mut at = 0;
            let mut result = Ok(());
            while at < self.bytes.len() {
                let mut serve = || -> io::Result<()> {
                    for other in self.links.iter_mut().flatten() {
                        other.service()?;
                    }
                    Ok(())
                };
                if let Err(e) = link.recv_serving_idle(&mut self.got, &mut serve, &mut || {}) {
                    result = Err(e);
                    break;
                }
                if !self.got.len().is_multiple_of(2) || at + self.got.len() > self.bytes.len() {
                    result = Err(io::Error::other(
                        "a message of the partner has the wrong size",
                    ));
                    break;
                }
                unpack_f16_into(&self.got, &mut recv[at / 2..at / 2 + self.got.len() / 2]);
                at += self.got.len();
            }
            self.links[partner] = Some(link);
            result?;
        }
        for link in self.links.iter_mut().flatten() {
            link.drain()?;
        }
        Ok(())
    }

    /// Acknowledges every link, then services them all until nothing is unacknowledged and a moment more, so that no node leaves another retransmitting.
    pub fn finish(&mut self) -> io::Result<()> {
        for link in self.links.iter_mut().flatten() {
            link.acknowledge()?;
        }
        let started = Instant::now();
        while self.links.iter().flatten().any(|l| l.unacknowledged() > 0) {
            for link in self.links.iter_mut().flatten() {
                link.service()?;
            }
            if started.elapsed() > Duration::from_secs(5) {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "a link was not acknowledged at the end",
                ));
            }
            std::thread::yield_now();
        }
        let until = Instant::now() + Duration::from_millis(40);
        while Instant::now() < until {
            for link in self.links.iter_mut().flatten() {
                link.service()?;
            }
            std::thread::yield_now();
        }
        Ok(())
    }
}

/// Receives the next `out.len()` bytes of `link` (one datagram or several). While there is nothing it services the other links, hands to the network what a limited card holds back for them (the parts of a message sent on one
/// link while the node waits on another) and steps the read-ahead.
fn receive_into(
    link: &mut Link,
    others: &mut [Option<Link>],
    got: &mut Vec<u8>,
    out: &mut [u8],
    read_ahead: &mut Option<ReadAheadCursor>,
) -> io::Result<()> {
    let others = RefCell::new(others);
    let mut held_back = Ok(());
    let mut at = 0;
    while at < out.len() {
        let mut serve = || -> io::Result<()> {
            for other in others.borrow_mut().iter_mut().flatten() {
                other.service()?;
            }
            Ok(())
        };
        link.recv_serving_idle(got, &mut serve, &mut || {
            for other in others.borrow_mut().iter_mut().flatten() {
                if let Err(e) = other.release_due() {
                    held_back = Err(e);
                }
            }
            if let Some(cursor) = read_ahead.as_mut() {
                cursor.step(READ_AHEAD_LINES_PER_POLL);
            }
        })?;
        let Some(room) = out.get_mut(at..at + got.len()) else {
            return Err(io::Error::other("a part of the partner has the wrong size"));
        };
        room.copy_from_slice(got);
        at += got.len();
    }
    held_back
}

/// Sends `bytes` over `link` in messages and receives the partner's, which has the same length, into `recv`; the node's other links are serviced while it waits, and its read-ahead (if any) is stepped at every poll
/// that found nothing.
#[allow(clippy::too_many_arguments)]
fn swap_over(
    link: &mut Link,
    others: &mut [Option<Link>],
    bytes: &[u8],
    got: &mut Vec<u8>,
    whole: &mut Vec<u8>,
    recv: &mut [f32],
    form: Form,
    read_ahead: &mut Option<ReadAheadCursor>,
    payload: usize,
    min_datagrams: usize,
) -> io::Result<()> {
    // the bytes of a value, 0 for the block wire (whose datagrams may cut a block: it is unpacked when the whole message is here)
    let width = match form {
        Form::F32 => 4,
        Form::F16 => 2,
        Form::Q8 { .. } | Form::Bytes(_) => 0,
    };
    whole.clear();
    link.send_all(bytes.chunks(datagram_cut(bytes.len(), payload, min_datagrams)))?;
    let mut at = 0;
    while at < bytes.len() {
        let mut serve = || -> io::Result<()> {
            for other in others.iter_mut().flatten() {
                other.service()?;
            }
            Ok(())
        };
        link.recv_serving_idle(got, &mut serve, &mut || {
            if let Some(cursor) = read_ahead.as_mut() {
                cursor.step(READ_AHEAD_LINES_PER_POLL);
            }
        })?;
        if (width != 0 && !got.len().is_multiple_of(width)) || at + got.len() > bytes.len() {
            return Err(io::Error::other(
                "a message of the partner has the wrong size",
            ));
        }
        match form {
            Form::F32 => {
                for (value, word) in recv[at / 4..].iter_mut().zip(got.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*word);
                }
            }
            Form::F16 => unpack_f16_into(got, &mut recv[at / 2..at / 2 + got.len() / 2]),
            Form::Q8 { .. } | Form::Bytes(_) => whole.extend_from_slice(got),
        }
        at += got.len();
    }
    if let Form::Q8 { tail, .. } = form {
        // the blocks of the vector, then the FP16 values of its tail (the norm scales of a Mamba-2 layer)
        let head = recv.len() - tail;
        let blocks = wire_bytes(head);
        unpack_q8_into(&whole[..blocks], &mut recv[..head]);
        unpack_f16_into(&whole[blocks..], &mut recv[head..]);
    }
    Ok(())
}

impl Exchange for UdpExchange {
    fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> mesh_engine::Result<()> {
        self.swap_with(partner, send, recv, Form::F32)
    }

    fn supports_read_ahead(&self) -> bool {
        true
    }

    fn set_read_ahead(&mut self, cursor: Option<ReadAheadCursor>) {
        UdpExchange::set_read_ahead(self, cursor);
    }

    fn take_read_ahead(&mut self) -> Option<ReadAheadCursor> {
        UdpExchange::take_read_ahead(self)
    }

    /// Two bytes a value: the butterfly of `Wire::F16` hands over values that are already FP16 values.
    fn swap_f16(
        &mut self,
        partner: usize,
        send: &[f32],
        recv: &mut [f32],
    ) -> mesh_engine::Result<()> {
        self.swap_with(partner, send, recv, Form::F16)
    }

    fn radix_for(&self, bytes: usize) -> usize {
        if bytes <= RADIX_MAX_BYTES {
            self.radix
        } else {
            2
        }
    }

    fn halves(&self, bytes: usize) -> bool {
        self.halving && bytes > RADIX_MAX_BYTES
    }

    fn overlaps(&self, bytes: usize) -> bool {
        self.overlapping && bytes <= RADIX_MAX_BYTES
    }

    /// A sum in flight sends a message a step on a link, cut by the datagrams' payload (`send_piece`): as many as fit the smallest window of the links.
    fn in_flight(&self, bytes: usize) -> usize {
        self.links
            .iter()
            .flatten()
            .map(|link| link.window())
            .min()
            .map_or(usize::MAX, |window| {
                window / bytes.div_ceil(self.payload).max(1)
            })
    }

    fn poll_piece(
        &mut self,
        partner: usize,
        bytes: &mut [u8],
        filled: &mut usize,
    ) -> mesh_engine::Result<bool> {
        let taken = (|| -> io::Result<()> {
            let link = self
                .links
                .get_mut(partner)
                .and_then(Option::as_mut)
                .ok_or_else(|| io::Error::other("no link to that partner"))?;
            while *filled < bytes.len() {
                let Some(datagram) = link.try_take()? else {
                    break;
                };
                let room = bytes
                    .get_mut(*filled..*filled + datagram.len())
                    .ok_or_else(|| {
                        io::Error::other("a message of the partner has the wrong size")
                    })?;
                room.copy_from_slice(&datagram);
                *filled += datagram.len();
            }
            Ok(())
        })();
        taken.map_err(|e| self.failed(e))?;
        Ok(*filled == bytes.len())
    }

    fn poll_datagram(&mut self, partner: usize) -> mesh_engine::Result<Option<Vec<u8>>> {
        let taken = (|| -> io::Result<Option<Vec<u8>>> {
            let link = self
                .links
                .get_mut(partner)
                .and_then(Option::as_mut)
                .ok_or_else(|| io::Error::other("no link to that partner"))?;
            link.try_take()
        })();
        taken.map_err(|e| self.failed(e))
    }

    fn poll_links(&mut self) -> mesh_engine::Result<()> {
        let polled = self
            .links
            .iter_mut()
            .flatten()
            .try_for_each(|link| link.service().and_then(|_| link.release_due()));
        polled.map_err(|e| self.failed(e))
    }

    fn release_pieces(&mut self) -> mesh_engine::Result<()> {
        let released = self
            .links
            .iter_mut()
            .flatten()
            .try_for_each(|link| link.release_due());
        released.map_err(|e| self.failed(e))
    }

    fn swap_group(
        &mut self,
        partners: &[usize],
        wire: Wire,
        packed: &[u8],
        send: &[f32],
        received: &mut [f32],
    ) -> mesh_engine::Result<()> {
        if send.is_empty()
            || received.len() != partners.len() * send.len()
            || (packs(wire) && packed.len() != packed_bytes(send.len(), wire))
        {
            return Err(EngineError::InvalidConfig(
                "a step of a group of the wrong size",
            ));
        }
        self.bytes.clear();
        match wire {
            wire if packs(wire) => self.bytes.extend_from_slice(packed),
            Wire::F16 => {
                self.bytes.resize(2 * send.len(), 0);
                pack_f16_into(send, &mut self.bytes);
            }
            _ => self.bytes.extend(send.iter().flat_map(|v| v.to_le_bytes())),
        }
        let result = self.group_io(partners, send.len(), wire, received);
        result.map_err(|e| self.failed(e))
    }

    fn pieces_for(&self, bytes: usize) -> usize {
        if bytes <= PIECES_MAX_BYTES {
            self.pieces
        } else {
            1
        }
    }

    fn send_piece(&mut self, partner: usize, bytes: &[u8]) -> mesh_engine::Result<()> {
        let payload = self.payload;
        let sent = match self.links.get_mut(partner).and_then(Option::as_mut) {
            Some(link) => link.send_all(bytes.chunks(payload)),
            None => Err(io::Error::other("no link to that partner")),
        };
        sent.map_err(|e| self.failed(e))
    }

    fn recv_piece(&mut self, partner: usize, bytes: &mut [u8]) -> mesh_engine::Result<()> {
        self.recv_exact(partner, bytes).map_err(|e| self.failed(e))
    }

    /// A limited card's queue is empty on every link before the node goes on to compute.
    fn end_pieces(&mut self) -> mesh_engine::Result<()> {
        let drained = self
            .links
            .iter_mut()
            .flatten()
            .try_for_each(|link| link.drain());
        drained.map_err(|e| self.failed(e))
    }

    fn swap_packed(
        &mut self,
        partner: usize,
        send: &[u8],
        recv: &mut [u8],
    ) -> mesh_engine::Result<()> {
        if send.is_empty() || send.len() != recv.len() {
            return Err(EngineError::InvalidConfig(
                "a swap of bytes is the same length both ways, and not empty",
            ));
        }
        self.swap_with(partner, &[], &mut [], Form::Bytes(send))?;
        recv.copy_from_slice(&self.whole);
        Ok(())
    }

    /// The 8-bit wire: the packed message goes as it is, the partner's is unpacked when it is all here (`mesh_engine::q8`).
    fn swap_q8(
        &mut self,
        partner: usize,
        packed: &[u8],
        tail: usize,
        send: &[f32],
        recv: &mut [f32],
    ) -> mesh_engine::Result<()> {
        let size = send
            .len()
            .checked_sub(tail)
            .map(|head| wire_bytes(head) + 2 * tail);
        if size != Some(packed.len()) || recv.len() != send.len() {
            return Err(EngineError::InvalidConfig(
                "a message of the 8-bit wire of the wrong size",
            ));
        }
        self.swap_with(partner, send, recv, Form::Q8 { packed, tail })
    }
}

/// The links of a butterfly of `nodes` PCs on the loopback (a test and benchmark helper): node `i` talks to `i ^ 1`, `i ^ 2`, `i ^ 4`, ... (and the third members of the groups of four, so that `set_radix(4)` works) with a
/// fixed shared secret.
pub fn loopback_mesh(nodes: usize) -> io::Result<Vec<UdpExchange>> {
    let mut exchanges: Vec<UdpExchange> = (0..nodes).map(|_| UdpExchange::new(nodes)).collect();
    let secret = [0x42_u8; 32];
    for step in link_distances(nodes, 4) {
        for i in 0..nodes {
            let j = i ^ step;
            if i < j {
                let a = std::net::UdpSocket::bind("127.0.0.1:0")?;
                let b = std::net::UdpSocket::bind("127.0.0.1:0")?;
                a.connect(b.local_addr()?)?;
                b.connect(a.local_addr()?)?;
                // links of one process over its own loopback: the two nodes' numbers keep their keys apart
                let keys = |role| {
                    SessionKeys::for_session(&secret, format!("loopback {i} {j}").as_bytes(), role)
                };
                exchanges[i].set_link(
                    j,
                    UdpLink::new(ConnectedUdp::new(a)?, keys(Role::Initiator)?),
                );
                exchanges[j].set_link(
                    i,
                    UdpLink::new(ConnectedUdp::new(b)?, keys(Role::Responder)?),
                );
            }
        }
    }
    Ok(exchanges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::allreduce::{
        butterfly_sum_wire, butterfly_sum_wire_group_norm, group_sum_reference_wire,
        tree_sum_reference_wire,
    };
    use mesh_engine::fp16::round_slice_to_f16;
    use mesh_engine::q8::pack_q8_into;
    /// The 4-bit integer wire.
    const INT4: Wire = Wire::Fine(mesh_engine::fine::Fine {
        kind: mesh_engine::fine::Kind::Int4,
        block: 16,
    });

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

    /// Datagrams cut small enough for a network that loses IP fragments (1,400 bytes of payload, 256 at the smallest) carry the same bits: a vector of 6 rows (more than 20 datagrams at 1,400) over 4 nodes.
    #[test]
    fn a_vector_cut_into_small_datagrams_sums_the_same() {
        const ROW: usize = 2688;
        for payload in [256_usize, 1400] {
            for w in [Wire::F32, Wire::F16, Wire::Q8, INT4] {
                let n = 4;
                let parts = shares(n, 6 * ROW);
                let want = tree_sum_reference_wire(&parts, w).unwrap();
                let mut exchanges = loopback_mesh(n).unwrap();
                for ex in exchanges.iter_mut() {
                    ex.set_datagram_payload(payload).unwrap();
                }
                let got: Vec<Vec<f32>> = std::thread::scope(|s| {
                    let handles: Vec<_> = exchanges
                        .iter_mut()
                        .zip(parts.iter())
                        .enumerate()
                        .map(|(me, (ex, part))| {
                            s.spawn(move || {
                                let mut v = part.clone();
                                butterfly_sum_wire(me, n, &mut v, ex, w).unwrap();
                                ex.finish().unwrap();
                                v
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for (me, v) in got.iter().enumerate() {
                    assert_eq!(bits(v), bits(&want), "{w:?} payload {payload} node {me}");
                }
            }
        }
        let mut ex = UdpExchange::new(2);
        assert!(ex.set_datagram_payload(255).is_err());
        assert!(ex.set_datagram_payload(1402).is_err());
        assert!(ex.set_datagram_payload(MAX_PAYLOAD + 4).is_err());
    }

    /// Groups of four over the links: every node gets the sum of the groups' order, on every wire, for messages in one datagram and in several, several exchanges in a row (a message longer than `RADIX_MAX_BYTES` goes by
    /// the plain butterfly, on the same links).
    #[test]
    fn groups_of_four_over_the_links_give_every_node_the_sum_of_their_order() {
        assert_eq!(link_distances(16, 2), [1, 2, 4, 8]);
        assert_eq!(link_distances(16, 4), [1, 2, 4, 8, 3, 12]);
        assert_eq!(link_distances(8, 4), [1, 2, 4, 3]);
        assert_eq!(link_distances(2, 4), [1]);
        // not 16: sixteen polling threads on a small PC starve the timing tests that run beside this one; the order of 16 is checked in `mesh_engine::allreduce`
        for n in [4, 8] {
            let mut exchanges = loopback_mesh(n).unwrap();
            for ex in exchanges.iter_mut() {
                ex.set_radix(4).unwrap();
                ex.set_datagram_payload(1436).unwrap();
            }
            // 2,048 values (a row of Qwen) in two datagrams, and a vector too long for a group
            let rounds: Vec<(Vec<Vec<f32>>, Wire)> = [
                (2048, Wire::Q8),
                (2048, Wire::F16),
                (2048, Wire::F32),
                (17, Wire::Q8),
                (3 * 8192, Wire::F32),
                (2048, INT4),
                (17, INT4),
            ]
            .into_iter()
            .map(|(len, w)| (shares(n, len), w))
            .collect();
            let got: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
                let handles: Vec<_> = exchanges
                    .iter_mut()
                    .enumerate()
                    .map(|(me, ex)| {
                        let rounds = &rounds;
                        s.spawn(move || {
                            let out = rounds
                                .iter()
                                .map(|(parts, w)| {
                                    let mut v = parts[me].clone();
                                    butterfly_sum_wire(me, n, &mut v, ex, *w).unwrap();
                                    v
                                })
                                .collect();
                            ex.finish().unwrap();
                            out
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (r, (parts, w)) in rounds.iter().enumerate() {
                let by_groups = parts[0].len() * 4 <= RADIX_MAX_BYTES || *w != Wire::F32;
                let want = if by_groups {
                    group_sum_reference_wire(parts, *w).unwrap()
                } else {
                    tree_sum_reference_wire(parts, *w).unwrap()
                };
                for (me, out) in got.iter().enumerate() {
                    assert_eq!(
                        bits(&out[r]),
                        bits(&want),
                        "{n} nodes, round {r}, node {me}"
                    );
                }
            }
        }
        assert!(UdpExchange::new(4).set_radix(3).is_err());
    }

    /// A partner that is late is on record, with how long it kept this node waiting; a swap that was not long is only counted.
    #[test]
    fn a_long_wait_is_kept_with_its_partner() {
        let mut exchanges = loopback_mesh(2).unwrap();
        let mut late = exchanges.pop().unwrap();
        let mut early = exchanges.pop().unwrap();
        let got = std::thread::scope(|s| {
            let other = s.spawn(move || {
                let mut v = vec![1_f32; 16];
                butterfly_sum_wire(1, 2, &mut v, &mut late, Wire::F32).unwrap();
                std::thread::sleep(SLOW_WAIT + Duration::from_millis(50));
                butterfly_sum_wire(1, 2, &mut v, &mut late, Wire::F32).unwrap();
                late.finish().unwrap();
            });
            let mut v = vec![2_f32; 16];
            butterfly_sum_wire(0, 2, &mut v, &mut early, Wire::F32).unwrap();
            butterfly_sum_wire(0, 2, &mut v, &mut early, Wire::F32).unwrap();
            let waits = early.take_slow_waits();
            early.finish().unwrap();
            other.join().unwrap();
            waits
        });
        // the first swap may itself be long on a loaded PC (the other thread starting); the second is long because of the sleep
        assert!(got.0 >= 1 && got.1.len() == got.0 as usize, "{got:?}");
        let last = got.1[got.1.len() - 1];
        assert!(
            last.swap == 1 && last.partner == 1 && last.millis >= 100.,
            "{got:?}"
        );
        assert_eq!(early.take_slow_waits(), (0, Vec::new()));
    }

    /// An emulated slower network card changes the time of the exchange and nothing else: 4 nodes on 100 Mbit/s (a switch too) sum the same bits as the tree, and the exchange takes longer than the card's time for its
    /// messages (one row, FP16: 5,376 bytes in 4 datagrams of 1,344, 462 microseconds a step at 100 Mbit/s, two steps).
    #[test]
    fn a_limited_card_sums_the_same_bits_and_takes_the_wire_time() {
        const ROW: usize = 2688;
        let n = 4;
        let parts = shares(n, ROW);
        let want = tree_sum_reference_wire(&parts, Wire::F16).unwrap();
        let mut exchanges = loopback_mesh(n).unwrap();
        for ex in exchanges.iter_mut() {
            ex.set_datagram_payload(1436).unwrap();
            ex.set_min_datagrams(2).unwrap();
            assert!(ex.set_link_limit(100, 1500, true).unwrap());
        }
        assert!(exchanges[0].set_link_limit(5, 1500, false).is_err());
        let started = Instant::now();
        let got: Vec<Vec<f32>> = std::thread::scope(|s| {
            let handles: Vec<_> = exchanges
                .iter_mut()
                .zip(parts.iter())
                .enumerate()
                .map(|(me, (ex, part))| {
                    s.spawn(move || {
                        let mut v = part.clone();
                        butterfly_sum_wire(me, n, &mut v, ex, Wire::F16).unwrap();
                        let took = started.elapsed();
                        ex.finish().unwrap();
                        (v, took)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    let (v, took) = h.join().unwrap();
                    assert!(took >= Duration::from_micros(2 * 462), "{took:?}");
                    v
                })
                .collect()
        });
        for (me, v) in got.iter().enumerate() {
            assert_eq!(bits(v), bits(&want), "node {me}");
        }
    }

    /// The butterfly over the authenticated UDP link sums like the balanced tree, bit for bit, on every node, on the 4-byte wire, on the 2-byte FP16 wire and on the 8-bit wire (against the reference that rounds the running sums), for one
    /// row and for six (two messages a swap), on 2, 4 and 8 nodes, and the links carry on to a second exchange (the next layer).
    #[test]
    fn the_butterfly_over_the_link_equals_the_tree_sum_on_every_node() {
        const ROW: usize = 2688;
        for w in [Wire::F32, Wire::F16, Wire::Q8, INT4] {
            for n in [2usize, 4, 8] {
                for rows in [1usize, 6] {
                    let parts = shares(n, rows * ROW);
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

    /// One swap of the 8-bit wire with a tail of FP16 values (the norm scales of a Mamba-2 layer), cut into datagrams that cut blocks in two: what arrives is what the packed bytes stand for, and only those bytes travelled.
    #[test]
    fn a_message_of_the_8_bit_wire_with_its_tail_arrives_whole() {
        const ROWS: usize = 3;
        let head = ROWS * 2688;
        let message = |part: &[f32]| {
            let mut values = part.to_vec();
            let mut packed = vec![0_u8; wire_bytes(head) + 2 * ROWS];
            let (blocks, tail) = packed.split_at_mut(wire_bytes(head));
            assert!(pack_q8_into(&values[..head], blocks));
            unpack_q8_into(blocks, &mut values[..head]);
            assert!(round_slice_to_f16(&mut values[head..]));
            pack_f16_into(&values[head..], tail);
            (packed, values)
        };
        let mut exchanges = loopback_mesh(2).unwrap();
        for ex in exchanges.iter_mut() {
            ex.set_datagram_payload(1000).unwrap(); // 1,000 is not a multiple of a block's 66 bytes
        }
        let parts = shares(2, head + ROWS);
        let sides = [message(&parts[0]), message(&parts[1])];
        let got: Vec<Vec<f32>> = std::thread::scope(|s| {
            let handles: Vec<_> = exchanges
                .iter_mut()
                .zip(sides.iter())
                .enumerate()
                .map(|(me, (ex, (packed, values)))| {
                    s.spawn(move || {
                        let mut recv = vec![0_f32; values.len()];
                        ex.swap_q8(me ^ 1, packed, ROWS, values, &mut recv).unwrap();
                        assert!(
                            ex.swap_q8(me ^ 1, &packed[1..], ROWS, values, &mut recv.clone())
                                .is_err(),
                            "a message of the wrong size is refused before it is sent"
                        );
                        ex.finish().unwrap();
                        recv
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(bits(&got[0]), bits(&sides[1].1));
        assert_eq!(bits(&got[1]), bits(&sides[0].1));
        // 8,322 bytes in 9 datagrams of 1,000 at most; the FP16 wire would have taken 17 (16,134 bytes)
        assert_eq!(exchanges[0].link_totals().delivered, 9);
    }

    /// Messages sent in parts over the real links give every node the bits of the whole messages: 2 to 16 nodes, one row (parts), two rows (parts) and five rows (too long: whole), the plain sum and the one with the group norm,
    /// in 2, 3 and 4 parts, with datagrams of an Ethernet's size; two layers in a row, so that nothing of the first is left in the links.
    #[test]
    fn a_message_in_parts_over_the_link_sums_like_the_whole_one() {
        const ROW: usize = 2688;
        for n in [2usize, 4, 8, 16] {
            for rows in [1usize, 2, 5] {
                let parts = shares(n, rows * ROW);
                let run = |pieces: usize| -> Vec<(Vec<f32>, Vec<f32>, u64)> {
                    let mut exchanges = loopback_mesh(n).unwrap();
                    for ex in exchanges.iter_mut() {
                        ex.set_datagram_payload(1436).unwrap();
                        ex.set_pieces(pieces).unwrap();
                    }
                    std::thread::scope(|s| {
                        let handles: Vec<_> = exchanges
                            .iter_mut()
                            .zip(parts.iter())
                            .enumerate()
                            .map(|(me, (ex, part))| {
                                s.spawn(move || {
                                    let rho: Vec<f32> =
                                        (0..rows).map(|r| 0.5 + (me + r) as f32 * 0.125).collect();
                                    let mut plain = part.clone();
                                    butterfly_sum_wire(me, n, &mut plain, ex, Wire::Q8).unwrap();
                                    let mut grouped = part.clone();
                                    butterfly_sum_wire_group_norm(
                                        me,
                                        n,
                                        &mut grouped,
                                        &rho,
                                        ex,
                                        Wire::Q8,
                                    )
                                    .unwrap();
                                    let delivered = ex.link_totals().delivered;
                                    ex.finish().unwrap();
                                    (plain, grouped, delivered)
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                };
                let whole = run(1);
                assert_eq!(
                    bits(&whole[0].0),
                    bits(&tree_sum_reference_wire(&parts, Wire::Q8).unwrap())
                );
                for pieces in [2, 3, 4] {
                    for (me, (a, b)) in whole.iter().zip(run(pieces)).enumerate() {
                        assert_eq!(
                            bits(&a.0),
                            bits(&b.0),
                            "{n} nodes, {rows} rows, {pieces} parts, node {me}: plain"
                        );
                        assert_eq!(
                            bits(&a.1),
                            bits(&b.1),
                            "{n} nodes, {rows} rows, {pieces} parts, node {me}: group norm"
                        );
                    }
                }
            }
        }
        let mut ex = UdpExchange::new(2);
        assert!(ex.set_pieces(0).is_err() && ex.set_pieces(5).is_err());
        assert_eq!(ex.pieces_for(2772), 1);
        ex.set_pieces(2).unwrap();
        assert_eq!(
            (
                ex.pieces_for(2774),
                ex.pieces_for(5548),
                ex.pieces_for(8322)
            ),
            (2, 2, 1)
        );
    }

    /// What sending in parts does to a layer's exchange (a measurement, run by hand: `cargo test --release -p mesh-peer --lib exchange_time_by_parts -- --ignored --nocapture`): nodes of a ring as threads on the loopback, one row on
    /// the 8-bit wire (2,772 bytes), datagrams of 1,436, whole against 2 parts under emulated cards, the two arms in turns (whole, parts, parts, whole) so that a drift of the machine falls on both.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn exchange_time_by_parts() {
        const ROW: usize = 2688;
        let cards: [(&str, u32, bool); 4] = [
            ("no card", 0, false),
            ("1 Gbit/s + switch", 1_000, true),
            ("100 Mbit/s", 100, false),
            ("100 Mbit/s + switch", 100, true),
        ];
        for n in [2usize, 4, 8] {
            let parts = shares(n, ROW);
            for (name, mbps, switch) in cards {
                let (warm, count) = (30_usize, 400_usize);
                let mut medians = [Vec::new(), Vec::new()];
                for pieces in [1_usize, 2, 2, 1] {
                    let mut exchanges = loopback_mesh(n).unwrap();
                    for ex in exchanges.iter_mut() {
                        ex.set_datagram_payload(1436).unwrap();
                        ex.set_pieces(pieces).unwrap();
                        ex.set_rto_min(Duration::from_millis(20));
                        assert!(ex.set_link_limit(mbps, 1500, switch).unwrap());
                    }
                    let mut times: Vec<f64> = std::thread::scope(|s| {
                        let handles: Vec<_> = exchanges
                            .iter_mut()
                            .zip(parts.iter())
                            .enumerate()
                            .map(|(me, (ex, part))| {
                                s.spawn(move || {
                                    let mut times = Vec::with_capacity(count);
                                    for i in 0..warm + count {
                                        let mut v = part.clone();
                                        let t = Instant::now();
                                        butterfly_sum_wire(me, n, &mut v, ex, Wire::Q8).unwrap();
                                        if i >= warm {
                                            times.push(t.elapsed().as_secs_f64() * 1e6);
                                        }
                                    }
                                    ex.finish().unwrap();
                                    times
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .flat_map(|h| h.join().unwrap())
                            .collect()
                    });
                    times.sort_by(f64::total_cmp);
                    medians[pieces - 1].push((times[times.len() / 2], times[times.len() / 10]));
                }
                println!(
                    "{n} nodes, {name:19}: whole p50 {:7.1} / {:7.1} us (p10 {:7.1} / {:7.1}) | 2 parts p50 {:7.1} / {:7.1} us (p10 {:7.1} / {:7.1})",
                    medians[0][0].0,
                    medians[0][1].0,
                    medians[0][0].1,
                    medians[0][1].1,
                    medians[1][0].0,
                    medians[1][1].0,
                    medians[1][0].1,
                    medians[1][1].1
                );
            }
        }
    }

    /// The defaults of the links: an Ethernet's datagrams take a wide window and acknowledgements of their own, larger ones the links' own; a datagram of the default payload fits an Ethernet's IP packet.
    #[test]
    fn the_window_follows_the_datagrams_size() {
        assert_eq!(default_window(ETHERNET_PAYLOAD), (64, 16));
        assert_eq!(default_window(1400), (64, 16));
        assert_eq!(default_window(1472), (64, 16));
        for larger in [1476, 4096, 8192, 60_000] {
            assert_eq!(default_window(larger), (8, 0), "{larger}");
        }
        // 20 bytes of IPv4, 8 of UDP, 17 of the link's header and 16 of its tag
        const { assert!(20 + 8 + 17 + ETHERNET_PAYLOAD + 16 <= 1500) };
        let mut ex = UdpExchange::new(2);
        ex.set_datagram_payload(ETHERNET_PAYLOAD).unwrap();
    }

    #[test]
    fn a_message_of_a_row_or_more_is_cut_in_equal_datagrams_and_a_small_one_goes_whole() {
        // the cuts PERF-229 measured best on the real ring: one row (5,378 bytes with the group norm's scale) in two, two rows in two, five rows in four
        assert_eq!(datagram_cut(5376, 8192, 2), 2688);
        assert_eq!(datagram_cut(5378, 8192, 2), 2692);
        assert_eq!(datagram_cut(10756, 8192, 2), 5380);
        assert_eq!(datagram_cut(26890, 8192, 2), 6724);
        // a message under 4,096 bytes, or with the fewest datagrams set to 1, is cut as before
        assert_eq!(datagram_cut(2000, 8192, 2), 8192);
        assert_eq!(datagram_cut(64, 8192, 2), 8192);
        assert_eq!(datagram_cut(5378, 8192, 1), 8192);
        // the prompt's pass (hundreds of rows) goes in datagrams of at most the largest payload
        assert_eq!(datagram_cut(1_612_800, 8192, 2), 8192);
        for len in [
            4096_usize, 4097, 5378, 8191, 8192, 8193, 10756, 16128, 21504, 26890, 60_000, 1_000_003,
        ] {
            for payload in [1400_usize, 4096, 8192, 60_000] {
                for min in 1..=4_usize {
                    let cut = datagram_cut(len, payload, min);
                    assert!(
                        cut.is_multiple_of(4) && cut <= payload && cut >= 4,
                        "{len} {payload} {min}: {cut}"
                    );
                    let datagrams = len.div_ceil(cut);
                    if len >= SPLIT_FROM
                        && min >= 2
                        && len.div_ceil(payload).max(min) <= MAX_EQUAL_DATAGRAMS
                    {
                        assert!(
                            datagrams >= min,
                            "{len} {payload} {min}: {datagrams} datagrams"
                        );
                    }
                    assert!(
                        datagrams <= len.div_ceil(payload).max(min),
                        "{len} {payload} {min}: {datagrams} datagrams"
                    );
                }
            }
        }
    }

    #[test]
    fn the_steps_log_has_every_swap_with_its_partner_and_size() {
        let mut mesh = loopback_mesh(2).unwrap();
        let (mut b, mut a) = (mesh.pop().unwrap(), mesh.pop().unwrap());
        a.record_steps(true);
        assert!(a.take_steps().is_empty());
        std::thread::scope(|scope| {
            let partner = scope.spawn(|| {
                let (send, mut recv) = (vec![0.5_f32; 2689], vec![0_f32; 2689]);
                for _ in 0..7 {
                    b.swap_f16(0, &send, &mut recv).unwrap();
                }
            });
            let (send, mut recv) = (vec![0.5_f32; 2689], vec![0_f32; 2689]);
            for _ in 0..7 {
                a.swap_f16(1, &send, &mut recv).unwrap();
            }
            partner.join().unwrap();
        });
        let log = a.take_steps();
        assert_eq!(log.len(), 7);
        assert!(
            log.iter()
                .all(|s| s.partner == 1 && s.values == 2689 && s.micros > 0.0)
        );
        assert!(a.take_steps().is_empty(), "the log starts again empty");
        a.record_steps(false);
        assert!(
            b.take_steps().is_empty(),
            "a node that does not record logs nothing"
        );
    }

    /// The fan-out step of the step-alone measurement (PERF-233): one message to two partners at once and theirs back, on a ring of 4 on the loopback; every node gets the message of its two partners.
    #[test]
    fn a_fan_out_step_sends_one_message_to_every_partner_and_reads_each_partners() {
        let mut mesh = loopback_mesh(4).unwrap();
        let sends: Vec<Vec<f32>> = (0..4).map(|n| vec![n as f32 + 1.0; 2689]).collect();
        let results: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = mesh
                .iter_mut()
                .enumerate()
                .map(|(me, node)| {
                    let send = sends[me].clone();
                    scope.spawn(move || {
                        let mut recv = vec![0_f32; 2689];
                        for _ in 0..5 {
                            node.fan_f16(&[me ^ 1, me ^ 2], &send, &mut recv).unwrap();
                        }
                        recv
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // the last partner read is the one at distance 2: node me holds the value of node me ^ 2
        for (me, got) in results.iter().enumerate() {
            assert!(got.iter().all(|&v| v == sends[me ^ 2][0]), "node {me}");
        }
    }

    /// A measurement, not a check (run by hand: `cargo test --release -p mesh-peer --lib step_time_by_datagrams -- --ignored --nocapture`): the time of one swap of two nodes on the loopback by the number of datagrams a message is
    /// cut into (datagrams of 2,688 bytes), against the link's window of 8 unacknowledged datagrams. The acknowledgements ride on the next messages, so a step needs room for its own datagrams AND the ones of the step
    /// before that the partner has not yet acknowledged: from 5 datagrams a message that is 10 in the window, and the sender has to wait for a retransmission's acknowledgement.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn step_time_by_datagrams_per_message() {
        const PAYLOAD: usize = 2688;
        let mut mesh = loopback_mesh(2).unwrap();
        let (mut b, mut a) = (mesh.pop().unwrap(), mesh.pop().unwrap());
        a.set_datagram_payload(PAYLOAD).unwrap();
        b.set_datagram_payload(PAYLOAD).unwrap();
        for datagrams in 1..=10_usize {
            let values = datagrams * PAYLOAD / 2;
            let (warm, count) = (50_usize, 3000_usize);
            let before = (a.link_totals(), b.link_totals());
            let mut times = Vec::with_capacity(count);
            std::thread::scope(|scope| {
                let partner = scope.spawn(|| {
                    let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                    for _ in 0..warm + count {
                        b.swap_f16(0, &send, &mut recv).unwrap(); // node 1 swaps with node 0
                    }
                });
                let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                for i in 0..warm + count {
                    let t = Instant::now();
                    a.swap_f16(1, &send, &mut recv).unwrap(); // node 0 swaps with node 1
                    if i >= warm {
                        times.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                partner.join().unwrap();
            });
            times.sort_by(f64::total_cmp);
            let after = (a.link_totals(), b.link_totals());
            println!(
                "{datagrams:2} datagrams a message ({:6} bytes): swap p50 {:7.1} us, p90 {:8.1} us, mean {:8.1} us; sent again {} of {} datagrams",
                values * 2,
                times[times.len() / 2],
                times[times.len() * 9 / 10],
                times.iter().sum::<f64>() / times.len() as f64,
                after.0.retransmitted - before.0.retransmitted + after.1.retransmitted
                    - before.1.retransmitted,
                after.0.sent - before.0.sent + after.1.sent - before.1.sent,
            );
        }
    }

    /// How fast a LONG message (a prompt's pass) moves, by the link's window (a measurement, run by hand: `cargo test --release -p mesh-peer --lib long_message_by_window -- --ignored --nocapture`): one swap of two nodes of the
    /// messages of 100 and 300 rows of the 8-bit wire (277,200 and 831,600 bytes), with datagrams of an Ethernet (1,436) or of the private network (8,192), under no card and under emulated 1 Gbit/s cards. Printed: the time of a swap, the
    /// megabytes a second in each direction, the datagrams sent again. The windows in turns (8, w, w, 8) so that a drift of the machine falls on both.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn long_message_by_window() {
        let mut mesh = loopback_mesh(2).unwrap();
        let (mut b, mut a) = (mesh.pop().unwrap(), mesh.pop().unwrap());
        for (payload, card, mbps, switch) in [
            (1436_usize, "no card", 0_u32, false),
            (1436, "1 Gbit/s", 1000, false),
            (1436, "1 Gbit/s + switch", 1000, true),
            (1436, "100 Mbit/s + switch", 100, true),
            (8192, "no card", 0, false),
        ] {
            for rows in [100_usize, 300] {
                let values = rows * 2772 / 2;
                let mut seen =
                    std::collections::BTreeMap::<(usize, usize), Vec<(f64, u64, u64)>>::new();
                // (window, acknowledgement alone every so many delivered datagrams; 0: never), each arm twice, the second time in the reverse order
                let big = payload > 4096;
                let arms: [(usize, usize); 4] = [
                    (8, 0),
                    (8, 3),
                    (if big { 12 } else { 32 }, 0),
                    (if big { 12 } else { 32 }, if big { 4 } else { 8 }),
                ];
                for (window, ack_every) in arms.into_iter().chain(arms.into_iter().rev()) {
                    for ex in [&mut a, &mut b] {
                        ex.set_datagram_payload(payload).unwrap();
                        ex.set_window(window).unwrap();
                        ex.set_ack_every(ack_every);
                        ex.set_rto_min(Duration::from_millis(3));
                        assert!(ex.set_link_limit(mbps, 1500, switch).unwrap());
                    }
                    let (warm, count) = (2_usize, if mbps == 100 { 4 } else { 12 });
                    let before = (a.link_totals(), b.link_totals());
                    let mut times = Vec::new();
                    std::thread::scope(|scope| {
                        let partner = scope.spawn(|| {
                            let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                            for _ in 0..warm + count {
                                b.swap_f16(0, &send, &mut recv).unwrap();
                            }
                        });
                        let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                        for i in 0..warm + count {
                            let t = Instant::now();
                            a.swap_f16(1, &send, &mut recv).unwrap();
                            if i >= warm {
                                times.push(t.elapsed().as_secs_f64());
                            }
                        }
                        partner.join().unwrap();
                    });
                    times.sort_by(f64::total_cmp);
                    let after = (a.link_totals(), b.link_totals());
                    let again = after.0.retransmitted - before.0.retransmitted
                        + after.1.retransmitted
                        - before.1.retransmitted;
                    let sent = after.0.sent - before.0.sent + after.1.sent - before.1.sent;
                    seen.entry((window, ack_every)).or_default().push((
                        times[times.len() / 2],
                        again,
                        sent,
                    ));
                }
                for ((window, ack_every), runs) in seen {
                    let ms: Vec<String> =
                        runs.iter().map(|r| format!("{:7.1}", r.0 * 1e3)).collect();
                    let speed = 2.0 * rows as f64 * 2772.0 / (runs[0].0 + runs[1].0) / 1e6;
                    println!(
                        "payload {payload:5}, {card:19}, {rows:3} rows, window {window:3}, ack every {ack_every}: swap p50 {} ms, {speed:6.1} MB/s each way; sent again {} and {} of {}",
                        ms.join(" / "),
                        runs[0].1,
                        runs[1].1,
                        runs[0].2
                    );
                }
            }
        }
    }

    /// What the emulated card does to the step of the exchange (a measurement for the 1 Gbit/s question, run by hand: `cargo test --release -p mesh-peer --lib step_time_under_a_limited_card -- --ignored --nocapture`): the swap of
    /// two nodes on the loopback for the messages of one and two rows, in FP16 (5,376 and 10,752 bytes) and as a row would be in 8 bits (2,688 bytes and a scale of 84 more), on an Ethernet MTU (datagrams of 1,436 bytes of payload,
    /// at least 2 a message), with no limit, at 10 and 1 Gbit/s with and without the switch's frame, and at 100 Mbit/s. The loopback's own step (about 30 microseconds here) is in every figure; the card adds its wire time.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn step_time_under_a_limited_card() {
        let cards: [(&str, u32, bool); 6] = [
            ("no card", 0, false),
            ("10 Gbit/s", 10_000, false),
            ("1 Gbit/s", 1_000, false),
            ("1 Gbit/s + switch", 1_000, true),
            ("100 Mbit/s", 100, false),
            ("2.5 Gbit/s", 2_500, false),
        ];
        let sizes: [(&str, usize); 4] = [
            ("1 row FP16", 5_376),
            ("1 row 8 bit", 2_772),
            ("2 rows FP16", 10_752),
            ("2 rows 8 bit", 5_544),
        ];
        let mut mesh = loopback_mesh(2).unwrap();
        let (mut b, mut a) = (mesh.pop().unwrap(), mesh.pop().unwrap());
        for ex in [&mut a, &mut b] {
            ex.set_datagram_payload(1436).unwrap();
            ex.set_min_datagrams(2).unwrap();
        }
        for (size_name, bytes) in sizes {
            for (card_name, mbps, switch) in cards {
                for ex in [&mut a, &mut b] {
                    assert!(ex.set_link_limit(mbps, 1500, switch).unwrap());
                }
                let values = bytes / 2;
                let (warm, count) = (50_usize, 1000_usize);
                let before = (a.link_totals(), b.link_totals());
                let mut times = Vec::with_capacity(count);
                std::thread::scope(|scope| {
                    let partner = scope.spawn(|| {
                        let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                        for _ in 0..warm + count {
                            b.swap_f16(0, &send, &mut recv).unwrap();
                        }
                    });
                    let (send, mut recv) = (vec![0.5_f32; values], vec![0_f32; values]);
                    for i in 0..warm + count {
                        let t = Instant::now();
                        a.swap_f16(1, &send, &mut recv).unwrap();
                        if i >= warm {
                            times.push(t.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    partner.join().unwrap();
                });
                times.sort_by(f64::total_cmp);
                let after = (a.link_totals(), b.link_totals());
                println!(
                    "{size_name:13} {bytes:6} bytes, {card_name:18}: swap p50 {:7.1} us, p90 {:8.1} us; sent again {} of {} datagrams",
                    times[times.len() / 2],
                    times[times.len() * 9 / 10],
                    after.0.retransmitted - before.0.retransmitted + after.1.retransmitted
                        - before.1.retransmitted,
                    after.0.sent - before.0.sent + after.1.sent - before.1.sent,
                );
            }
        }
    }
}
