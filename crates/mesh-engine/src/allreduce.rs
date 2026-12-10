//! The sum of the owners' partial results, without a hub: a butterfly (recursive doubling) all-reduce (ADR 0100, PERF-179, PERF-183).
//!
//! Every PC of a power-of-two ring holds a vector (the rows of a pass, `hidden` values each) that is its share of a layer's output. In step `s` a PC swaps its running sum with the PC whose index
//! differs from its own in bit `s` and adds the two; after `log2(n)` steps every PC holds the sum of all the shares. No PC serves the others: each sends and receives `log2(n)` messages (4 at 16 PCs)
//! where the hub of a star serves 15 lanes.
//!
//! Exactness. Both PCs of a swap add the same two vectors, and floating-point addition is commutative bit for bit, so the two get the same bits; by induction every PC ends with the same bits.
//! The order of the additions is the balanced tree over the indices, `((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))`, fixed by the ring and the same on every PC; it is NOT the order
//! `((x0 + x1) + x2) + x3 ...` of a hub that adds the lanes as they come, so a ring that moves from the star to the butterfly changes the last bits of its sums once (and is deterministic after).
//! `tree_sum_reference` is that order, written plainly, for the tests of whoever uses this.
//!
//! The wire. `Wire::F32` sends the running sum as it is, four bytes a value. `Wire::F16` (the ring's default from the owner's decision of 2026-11-20, ADR 0101 / PERF-193, to 2026-11-26: within 0.003 nats a token on a real hybrid MoE, less than
//! the rounding of the model's own BF16 run; checked on the real Nemotron 3 Nano in PERF-236) sends two bytes a value: before each swap a PC rounds its running sum to FP16, sends that, and adds the partner's rounded sum to ITS
//! OWN ROUNDED ONE, so that both PCs of a swap add the same two numbers and keep the same bits. The last sum is not sent and stays float32. A value of 65,520 or more would become infinity: the exchange fails loudly
//! (`EngineError::NonFinite`) instead of sending it. `tree_sum_reference_wire` is that order, written plainly.
//!
//! `Wire::Q8` (THE DEFAULT, the owner's decision of 2026-11-26) sends the running sum in the 8-bit blocks of `q8` (a byte a value and a FP16 scale every 64 values, 66 bytes for 64 against the FP16 wire's 128): before each swap a PC packs its running sum,
//! takes for ITS OWN the values those bytes stand for, hands both to the transport (`Exchange::swap_q8`) and adds the partner's, in the same order and with the same two-numbers rule; the norm scales of a Mamba-2 layer stay FP16 (two
//! bytes a row after the blocks). It is an approximation that passes the quality rule on the real Nemotron 3 Nano (PERF-236; +18 percent tokens a second at 1 Gbit/s with a switch, +6 with no emulated card, PERF-237); `tree_sum_reference_wire` is that order, written plainly.
//!
//! `Wire::Q6` and `Wire::Q4` are the same rounding with 31 and 7 levels instead of 127, for the quality check ONLY: no transport packs them, they travel as four bytes a value (nothing is saved).
//!
//! Parts (`Exchange::pieces_for`, 8-bit wire only, off unless the transport asks). A message may go in parts of whole blocks: a PC sends the first step's parts one after the other, and every part of a later step as soon as it has
//! summed that part, so a step waits for ONE part of the step before and not for the whole message. The numbers added and their order are the same, so the bits are the same. What it saves is wire time on a slow network
//! (about `(steps - 1)` times the smaller of a part's wire time and the latency of a step); on a fast one it saves nothing.
use crate::fp16::{pack_f16_into, round_slice_to_f16, unpack_f16_into};
use crate::q8::{
    BLOCK, LEVELS_4, LEVELS_6, pack_q8_into, round_slice_to_levels, unpack_q8_into, wire_bytes,
};
use crate::{EngineError, Result};
use std::ops::Range;

/// The format of the numbers on the wire of the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wire {
    /// Four bytes a value, the running sums as they are.
    F32,
    /// Two bytes a value: the running sum rounded to FP16 before every swap.
    F16,
    /// A byte a value and a FP16 scale every 64 values: the running sum rounded to `q8` blocks before every swap.
    Q8,
    /// `Q8` with 31 levels (6 bits): the quality check only, nothing packs it.
    Q6,
    /// `Q8` with 7 levels (4 bits): the quality check only, nothing packs it.
    Q4,
    /// A block format of 4 or 5 bits (`fine`): the quality check only, nothing packs it.
    Fine(crate::fine::Fine),
}

/// The wire the ring uses unless told otherwise: the 8-bit blocks, by the owner's decision of 2026-11-26 (PERF-236 quality, PERF-237 speed; ADR 0101). `Wire::F16`, the default before, stays: `--wire f16`, `HYBRID_WIRE=f16`.
pub const DEFAULT_WIRE: Wire = Wire::Q8;

/// How a PC swaps its running vector with the PC at index `partner`: send `send`, and fill `recv` (the same length) with what the partner sent in the same step. Both sides of a swap call it.
pub trait Exchange: Send {
    fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()>;

    /// The same swap for values that are already FP16 values (`fp16::round_to_f16` of something): a transport may send each as two bytes and widen what it receives. The default sends them as four, which is always
    /// correct and saves nothing.
    fn swap_f16(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
        self.swap(partner, send, recv)
    }

    /// The same swap on the 8-bit wire: `send` are the values that `packed` stands for (what unpacking it gives, to the bit) and `packed` is what the wire carries: the `q8` blocks of the first `send.len() - tail` values, then the last
    /// `tail` values as FP16 (two bytes each, little-endian: the norm scales of a Mamba-2 layer). A transport may send `packed` and unpack what it receives into `recv` the same way. The default sends `send` as four bytes a value,
    /// which is always correct and saves nothing.
    fn swap_q8(
        &mut self,
        partner: usize,
        packed: &[u8],
        tail: usize,
        send: &[f32],
        recv: &mut [f32],
    ) -> Result<()> {
        let _ = (packed, tail);
        self.swap(partner, send, recv)
    }

    /// Whether this exchange steps a read-ahead cursor while it waits for the partner (`set_read_ahead`): the adaptive read-ahead of the next layer's weights (ADR 0101, PERF-197). A transport that does not says false and the node
    /// makes no cursors for it.
    fn supports_read_ahead(&self) -> bool {
        false
    }

    /// The read-ahead the node does itself while it waits for the next message; `None` for none. It is kept across the steps of a butterfly and handed back by `take_read_ahead`.
    fn set_read_ahead(&mut self, _cursor: Option<crate::read_ahead::ReadAheadCursor>) {}

    fn take_read_ahead(&mut self) -> Option<crate::read_ahead::ReadAheadCursor> {
        None
    }

    /// How many PCs a step of the butterfly joins for a message of `bytes` bytes on the wire: 2 (the default), one partner a step, or 4, three partners a step (two bits of the index at once: half the steps, three messages each,
    /// see `butterfly_groups`). The answer must depend only on `bytes` and on settings that every PC of the ring shares: the PCs of a group must agree.
    fn radix_for(&self, bytes: usize) -> usize {
        let _ = bytes;
        2
    }

    /// A step of a group: the same vector to every PC of `partners` and the vector of each into `received` (`send.len()` values a partner, in the order of `partners`), on the wire `wire` (`packed`: what the 8-bit wire carries,
    /// as in `swap_q8`). The default swaps with one partner after the other; the PCs of a group list their partners by the same index distances, so at every turn they are in matched pairs and none waits in a circle.
    fn swap_group(
        &mut self,
        partners: &[usize],
        wire: Wire,
        packed: &[u8],
        send: &[f32],
        received: &mut [f32],
    ) -> Result<()> {
        let n = send.len();
        if n == 0 || received.len() != partners.len() * n {
            return Err(EngineError::InvalidConfig(
                "one vector of the step's size from every partner of a group",
            ));
        }
        for (&partner, recv) in partners.iter().zip(received.chunks_exact_mut(n)) {
            match wire {
                Wire::F16 => self.swap_f16(partner, send, recv)?,
                Wire::Q8 => self.swap_q8(partner, packed, 0, send, recv)?,
                Wire::F32 | Wire::Q6 | Wire::Q4 | Wire::Fine(_) => {
                    self.swap(partner, send, recv)?
                }
            }
        }
        Ok(())
    }

    /// Whether a message of `bytes` bytes may be one of several sums in flight (`overlapped`): `send_piece` takes it without waiting for the partner to read, and `poll_piece` receives without waiting. False by default.
    fn overlaps(&self, bytes: usize) -> bool {
        let _ = bytes;
        false
    }

    /// The most messages of `bytes` bytes each a link takes while none is acknowledged: with more of them sent, `send_piece` waits for the partner. A round longer than the draft head's (drafts copied from the
    /// sequence) keeps its rows' sums in flight within it. The same on every node. Unlimited unless the link says.
    fn in_flight(&self, bytes: usize) -> usize {
        let _ = bytes;
        usize::MAX
    }

    /// Whether every sum of a message of `bytes` bytes that can be cut among the nodes goes scattered (`sum_scattered`): for the quality check, which measures that rounding on every sum. False by default.
    fn scatters(&self, bytes: usize) -> bool {
        let _ = bytes;
        false
    }

    /// The next datagram `partner` sent, if one has arrived, without waiting: for messages that say what they are in their first bytes (`overlapped::sum_shares_overlapped`). Not taken by default.
    fn poll_datagram(&mut self, partner: usize) -> Result<Option<Vec<u8>>> {
        let _ = partner;
        Err(EngineError::InvalidConfig(
            "this transport does not hand over datagrams",
        ))
    }

    /// Takes in what has arrived of the next `bytes.len()` bytes of `partner`, into `bytes[*filled..]`, without waiting: true once they are all there.
    fn poll_piece(&mut self, partner: usize, bytes: &mut [u8], filled: &mut usize) -> Result<bool> {
        let _ = (partner, bytes, filled);
        Err(EngineError::InvalidConfig(
            "this transport does not receive without waiting",
        ))
    }

    /// A turn of every link's work without waiting (retransmissions, what an emulated card holds back). On real sockets it asks the system about every link, so a wait calls it only now and then.
    fn poll_links(&mut self) -> Result<()> {
        Ok(())
    }

    /// What an emulated card holds back for any link is handed over if its time has come; the system is not asked about anything. A wait calls it at every turn.
    fn release_pieces(&mut self) -> Result<()> {
        Ok(())
    }

    /// A swap of bytes as they are, both ways the same length: how `butterfly_halved` hands on pieces of the 8-bit wire that another PC rounded (rounding them again would not always give them back: a block's FP16 scale
    /// below the smallest normal number). A transport that answers true to `halves` has it.
    fn swap_packed(&mut self, partner: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
        let _ = (partner, send, recv);
        Err(EngineError::InvalidConfig(
            "this transport does not swap bytes",
        ))
    }

    /// Whether a message of `bytes` bytes on the wire is summed halved on a ring of 8 or more (`butterfly_halved`: the bits of the butterfly, fewer bytes, more steps). The answer must depend only on `bytes` and on settings
    /// that every PC of the ring shares. False by default.
    fn halves(&self, bytes: usize) -> bool {
        let _ = bytes;
        false
    }

    /// In how many parts a message of `bytes` bytes of the 8-bit wire goes to a partner: 1 (the default), whole, with `swap_q8`. With more, the butterfly sends and receives it with `send_piece` and `recv_piece` (see the
    /// module's text). The answer must depend only on `bytes` and on settings that every PC of the ring shares: the two sides of a step must agree.
    fn pieces_for(&self, bytes: usize) -> usize {
        let _ = bytes;
        1
    }

    /// Sends `bytes` to `partner` and waits for nothing from it.
    fn send_piece(&mut self, partner: usize, bytes: &[u8]) -> Result<()> {
        let _ = (partner, bytes);
        Err(EngineError::InvalidConfig(
            "this transport does not send a message in parts",
        ))
    }

    /// Waits for the next part `partner` sent: exactly `bytes.len()` bytes.
    fn recv_piece(&mut self, partner: usize, bytes: &mut [u8]) -> Result<()> {
        let _ = (partner, bytes);
        Err(EngineError::InvalidConfig(
            "this transport does not send a message in parts",
        ))
    }

    /// The end of a butterfly in parts: nothing sent is still held back.
    fn end_pieces(&mut self) -> Result<()> {
        Ok(())
    }
}

/// The values of each part of a vector of `len` values that goes in `pieces` parts: whole `q8` blocks, as equal as they can be (the first parts take the blocks left over); no more parts than blocks.
pub fn piece_ranges(len: usize, pieces: usize) -> Vec<Range<usize>> {
    let blocks = len.div_ceil(BLOCK);
    let pieces = pieces.clamp(1, blocks.max(1));
    let (each, over) = (blocks / pieces, blocks % pieces);
    let mut first = 0;
    (0..pieces)
        .map(|p| {
            let n = each + usize::from(p < over);
            let range = first * BLOCK..((first + n) * BLOCK).min(len);
            first += n;
            range
        })
        .collect()
}

/// The group's norm of a row from the scales of its two halves (`butterfly_sum_wire_group_norm`): the factor of the group and the inverse of each half's scale.
fn group_factor(rho_a: f32, rho_b: f32) -> Result<(f32, f32, f32)> {
    if !(rho_a > 0. && rho_a.is_finite() && rho_b > 0. && rho_b.is_finite()) {
        return Err(EngineError::NonFinite(
            "a norm scale of a group that is not a positive number",
        ));
    }
    let (inv_a, inv_b) = (1. / rho_a, 1. / rho_b);
    Ok((
        1. / ((inv_a * inv_a + inv_b * inv_b) * 0.5).sqrt(),
        inv_a,
        inv_b,
    ))
}

/// One part of a message of the 8-bit wire into `packed`: the blocks of `values`, which become what those bytes stand for, and the FP16 of `tail` (values that are FP16 values already).
fn pack_part(values: &mut [f32], tail: &[f32], packed: &mut Vec<u8>) -> Result<()> {
    packed.resize(wire_bytes(values.len()) + 2 * tail.len(), 0);
    let (front, back) = packed.split_at_mut(wire_bytes(values.len()));
    if !pack_q8_into(values, front) {
        return Err(outside_the_block_wire());
    }
    unpack_q8_into(front, values);
    pack_f16_into(tail, back);
    Ok(())
}

/// `butterfly_sum_wire` and `butterfly_sum_wire_group_norm` on the 8-bit wire with every message in `pieces` parts (see the module's text). `rho` is empty for the plain sum; else it has one norm scale a row, which travels as FP16
/// after the blocks of the FIRST part of the first step: the group's norm of every part needs the two PCs' scales.
fn butterfly_q8_parts<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    rho: &[f32],
    link: &mut E,
    pieces: usize,
) -> Result<()> {
    let ranges = piece_ranges(values.len(), pieces);
    let steps = nodes.trailing_zeros() as usize;
    // this PC's own norm scales as the wire carries them
    let mut own_rho = rho.to_vec();
    round_vector_f16(&mut own_rho)?;
    let mut their_rho = vec![0_f32; rho.len()];
    let mut factors = Vec::with_capacity(rho.len());
    let mut received = vec![0_f32; values.len()];
    let mut packed = Vec::new();
    // the first step's parts are all this PC's: none waits for anything
    for (p, range) in ranges.iter().enumerate() {
        let tail = if p == 0 { &own_rho[..] } else { &[] };
        pack_part(&mut values[range.clone()], tail, &mut packed)?;
        link.send_piece(me ^ 1, &packed)?;
    }
    for s in 0..steps {
        let partner = me ^ (1 << s);
        for (p, range) in ranges.iter().enumerate() {
            let tail = if s == 0 && p == 0 { rho.len() } else { 0 };
            let blocks = wire_bytes(range.len());
            packed.resize(blocks + 2 * tail, 0);
            link.recv_piece(partner, &mut packed)?;
            unpack_q8_into(&packed[..blocks], &mut received[range.clone()]);
            if tail > 0 {
                unpack_f16_into(&packed[blocks..], &mut their_rho);
                // the PC with the even index holds the first half of the group
                let (a, b) = if me & 1 == 0 {
                    (&own_rho, &their_rho)
                } else {
                    (&their_rho, &own_rho)
                };
                for (&rho_a, &rho_b) in a.iter().zip(b) {
                    factors.push(group_factor(rho_a, rho_b)?);
                }
            }
            if s == 0 && !rho.is_empty() {
                let hidden = values.len() / rho.len();
                for (r, &(group, inv_a, inv_b)) in factors
                    .iter()
                    .enumerate()
                    .take(range.end.div_ceil(hidden))
                    .skip(range.start / hidden)
                {
                    for i in (r * hidden).max(range.start)..((r + 1) * hidden).min(range.end) {
                        let (a, b) = if me & 1 == 0 {
                            (values[i], received[i])
                        } else {
                            (received[i], values[i])
                        };
                        values[i] = group * (a * inv_a + b * inv_b);
                    }
                }
            } else {
                for (v, r) in values[range.clone()]
                    .iter_mut()
                    .zip(&received[range.clone()])
                {
                    *v += *r;
                }
            }
            // this part is summed: it goes to the next step's partner at once
            if s + 1 < steps {
                pack_part(&mut values[range.clone()], &[], &mut packed)?;
                link.send_piece(me ^ (2 << s), &packed)?;
            }
        }
    }
    link.end_pieces()
}

/// Rounds a vector to FP16 in place; a value that would become infinity (or is not finite) is an error.
fn round_vector_f16(values: &mut [f32]) -> Result<()> {
    if round_slice_to_f16(values) {
        Ok(())
    } else {
        Err(EngineError::NonFinite(
            "an exchanged value outside the FP16 range",
        ))
    }
}

fn outside_the_block_wire() -> EngineError {
    EngineError::NonFinite("an exchanged value outside the block wire's range")
}

/// Whether `wire` sends packed messages of its own (the 8-bit blocks, the 4-bit integers): a message is rounded as it is packed, and a rounded piece is handed on as its bytes.
pub fn packs(wire: Wire) -> bool {
    match wire {
        Wire::Q8 => true,
        Wire::Fine(fine) => fine.packs(),
        _ => false,
    }
}

/// The message of `values` on a wire that `packs`, into `bytes`; `values` become what those bytes stand for.
pub(crate) fn pack_message(values: &mut [f32], wire: Wire, bytes: &mut Vec<u8>) -> Result<()> {
    match wire {
        Wire::Fine(fine) if fine.packs() => {
            bytes.resize(fine.wire_bytes(values.len()), 0);
            // the message and, in the same pass, the values it stands for
            if !fine.pack_round_into(values, bytes) {
                return Err(outside_the_block_wire());
            }
            Ok(())
        }
        _ => pack_message_q8(values, 0, bytes),
    }
}

/// The values of a packed message of a wire that `packs`.
pub fn unpack_message(bytes: &[u8], wire: Wire, values: &mut [f32]) {
    match wire {
        Wire::Fine(fine) if fine.packs() => fine.unpack_into(bytes, values),
        _ => unpack_q8_into(bytes, values),
    }
}

/// The bytes a packed message of `len` values takes.
pub fn packed_bytes(len: usize, wire: Wire) -> usize {
    message_bytes(len, wire)
}

/// What a vector becomes on `wire` before it is sent (nothing on the 4-byte wire).
pub(crate) fn round_for_wire(values: &mut [f32], wire: Wire) -> Result<()> {
    let levels = match wire {
        Wire::F32 => return Ok(()),
        Wire::F16 => return round_vector_f16(values),
        Wire::Q8 => crate::q8::LEVELS_8,
        Wire::Q6 => LEVELS_6,
        Wire::Q4 => LEVELS_4,
        Wire::Fine(fine) => {
            return if fine.round(values) {
                Ok(())
            } else {
                Err(outside_the_block_wire())
            };
        }
    };
    if round_slice_to_levels(values, levels) {
        Ok(())
    } else {
        Err(outside_the_block_wire())
    }
}

/// One step's message on the 8-bit wire: the blocks of `values[..values.len() - tail]` and the FP16 of the rest into `packed`, and `values` become what those bytes stand for.
pub(crate) fn pack_message_q8(values: &mut [f32], tail: usize, packed: &mut Vec<u8>) -> Result<()> {
    let head = values.len() - tail;
    let (blocks, last) = values.split_at_mut(head);
    packed.resize(wire_bytes(head) + 2 * tail, 0);
    let (front, back) = packed.split_at_mut(wire_bytes(head));
    if !pack_q8_into(blocks, front) {
        return Err(outside_the_block_wire());
    }
    unpack_q8_into(front, blocks);
    round_vector_f16(last)?;
    pack_f16_into(last, back);
    Ok(())
}

/// One step of the butterfly on `wire`: round the running sum (its own copy too), swap it with `partner`, leave the partner's in `received`. `tail` is the number of values at the end of `values` that the 8-bit wire carries as FP16.
fn swap_on_wire<E: Exchange>(
    link: &mut E,
    wire: Wire,
    partner: usize,
    values: &mut [f32],
    tail: usize,
    packed: &mut Vec<u8>,
    received: &mut [f32],
) -> Result<()> {
    match wire {
        Wire::F16 => {
            round_vector_f16(values)?;
            link.swap_f16(partner, values, received)
        }
        Wire::Q8 => {
            pack_message_q8(values, tail, packed)?;
            link.swap_q8(partner, packed, tail, values, received)
        }
        Wire::Fine(fine) if fine.packs() && tail == 0 => {
            pack_message(values, wire, packed)?;
            // a step of a group of one: a transport that packs sends the bytes, one inside a process the values they stand for
            link.swap_group(&[partner], wire, packed, values, received)
        }
        Wire::F32 | Wire::Q6 | Wire::Q4 | Wire::Fine(_) => {
            let head = values.len() - tail;
            let (blocks, last) = values.split_at_mut(head);
            round_for_wire(blocks, wire)?;
            if wire != Wire::F32 {
                round_vector_f16(last)?;
            }
            link.swap(partner, values, received)
        }
    }
}

/// Sums `values` in float32 among the `of` PCs of `me`'s group: those whose index differs from `me` in its lowest `log2(of)` bits (`of` a power of two). Pairs, or groups of four where the link takes them for a message of this
/// size (`radix_for`). Used where every value has one PC that is not zero, so the order of the additions changes nothing.
pub fn sum_among<E: Exchange>(
    me: usize,
    of: usize,
    values: &mut [f32],
    link: &mut E,
) -> Result<()> {
    if !of.is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "a group of a power-of-two number of nodes",
        ));
    }
    if of == 1 || values.is_empty() {
        return Ok(());
    }
    let n = values.len();
    let fours = link.radix_for(4 * n) == 4;
    let mut received = vec![0_f32; 3 * n];
    let mut step = 1;
    while step < of {
        if fours && of / step >= 4 {
            let partners = [me ^ step, me ^ (2 * step), me ^ (3 * step)];
            link.swap_group(&partners, Wire::F32, &[], values, &mut received)?;
            for part in received.chunks_exact(n) {
                for (v, r) in values.iter_mut().zip(part) {
                    *v += r;
                }
            }
            step <<= 2;
        } else {
            link.swap(me ^ step, values, &mut received[..n])?;
            for (v, r) in values.iter_mut().zip(&received[..n]) {
                *v += r;
            }
            step <<= 1;
        }
    }
    Ok(())
}

/// Every PC of a group gets every PC's block, in float32 as they are (PERF-333). The group: `count` PCs (a power of two) whose indices differ from `me` in the bits of `stride` (a power of two) up to
/// `stride * count / 2`; block `i` of the result is that of the PC whose index has `i` in those bits. Each has a block of the same length. Pairs, the blocks held doubling at every step: a PC sends and receives
/// `count - 1` blocks in all (a sum of vectors padded with zeros would send `count` times as many).
pub fn gather_among<E: Exchange>(
    me: usize,
    stride: usize,
    count: usize,
    block: &[f32],
    link: &mut E,
) -> Result<Vec<f32>> {
    if !stride.is_power_of_two() || !count.is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "a group of a power-of-two number of nodes, a power of two apart",
        ));
    }
    let n = block.len();
    let mine = me / stride % count;
    let mut all = vec![0_f32; n * count];
    all[mine * n..(mine + 1) * n].copy_from_slice(block);
    if n == 0 {
        return Ok(all);
    }
    let mut held = 1;
    while held < count {
        // this PC holds the run of `held` blocks around its own, its partner the run beside it
        let start = mine / held * held;
        let theirs = start ^ held;
        let send = all[start * n..(start + held) * n].to_vec();
        link.swap(
            me ^ (held * stride),
            &send,
            &mut all[theirs * n..(theirs + held) * n],
        )?;
        held *= 2;
    }
    Ok(all)
}

/// `butterfly_sum` on the wire `wire` says: `Wire::F32` is `butterfly_sum`; `Wire::F16` rounds the running sum to FP16 before every swap, `Wire::Q8` (and `Q6`, `Q4`) to blocks (see the module's text).
pub fn butterfly_sum_wire<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    link: &mut E,
    wire: Wire,
) -> Result<()> {
    if wire == Wire::F32 {
        return butterfly_sum(me, nodes, values, link);
    }
    if nodes == 0 || !nodes.is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes",
        ));
    }
    if me >= nodes {
        return Err(EngineError::InvalidConfig(
            "the node index is outside the ring",
        ));
    }
    if packs(wire)
        && link.scatters(message_bytes(values.len(), wire))
        && scatter_applies(nodes, values.len())
    {
        return sum_scattered(me, nodes, values, link, wire);
    }
    if nodes >= 4 && link.radix_for(message_bytes(values.len(), wire)) == 4 {
        return butterfly_groups(me, nodes, values, link, wire);
    }
    if halving_applies(nodes, values.len()) && link.halves(message_bytes(values.len(), wire)) {
        return butterfly_halved(me, nodes, values, link, wire);
    }
    if wire == Wire::Q8 && nodes > 1 {
        let pieces = link.pieces_for(wire_bytes(values.len()));
        if pieces > 1 && values.len() > BLOCK {
            return butterfly_q8_parts(me, nodes, values, &[], link, pieces);
        }
    }
    let mut received = vec![0_f32; values.len()];
    let mut packed = Vec::new();
    let mut step = 1;
    while step < nodes {
        swap_on_wire(link, wire, me ^ step, values, 0, &mut packed, &mut received)?;
        for (v, r) in values.iter_mut().zip(&received) {
            *v += *r;
        }
        step <<= 1;
    }
    Ok(())
}

/// The sum of the owners' partial outputs of a MAMBA-2 layer whose gated norm is over a group of heads that TWO owners share (the real model: groups of 512 values, 16 owners, ADR 0102). Owner `o` computed its half of the
/// group with the norm over ITS OWN values (`Mamba2Shard::step_scaled`): `values` is that output (`rows` rows of `hidden` values, `rho.len()` is `rows`), `rho` the scale of its norm for each row. The norm of the group is the scale
/// `R = 1 / sqrt((1 / rho_a^2 + 1 / rho_b^2) / 2)` of the two owners' mean squares, and as the output projection is linear, `R * (v_a / rho_a + v_b / rho_b)` is the group's output: the two owners of a group are the partners of
/// the FIRST butterfly step (indices `2g` and `2g + 1`), and put the group's norm right after it, so the layer needs no message and no work beyond the standard butterfly (the `rho` of each row travels with the vector, 2 bytes a
/// row on the FP16 wire). The other steps are the standard ones. Both owners of a pair use the same two rounded messages in the same order, so they keep the same bits. `nodes` is a power of two of at least 2.
pub fn butterfly_sum_wire_group_norm<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    rho: &[f32],
    link: &mut E,
    wire: Wire,
) -> Result<()> {
    if nodes < 2 || !nodes.is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "the butterfly of a group norm needs a power-of-two number of nodes, at least two",
        ));
    }
    if me >= nodes {
        return Err(EngineError::InvalidConfig(
            "the node index is outside the ring",
        ));
    }
    if rho.is_empty() || !values.len().is_multiple_of(rho.len()) {
        return Err(EngineError::InvalidConfig(
            "one norm scale a row of the layer's output",
        ));
    }
    let (rows, hidden) = (rho.len(), values.len() / rho.len());
    if wire == Wire::Q8 {
        let pieces = link.pieces_for(wire_bytes(values.len()) + 2 * rows);
        if pieces > 1 && values.len() > BLOCK {
            return butterfly_q8_parts(me, nodes, values, rho, link, pieces);
        }
    }
    // the first step: the partner's half of the group, with its norm scales
    let mut message = Vec::with_capacity(values.len() + rows);
    message.extend_from_slice(values);
    message.extend_from_slice(rho);
    let mut received = vec![0_f32; message.len()];
    let mut packed = Vec::new();
    // on a block wire the vector goes in blocks and the norm scales (a row each, positive, of a size that matters to the whole row) as FP16
    swap_on_wire(
        link,
        wire,
        me ^ 1,
        &mut message,
        rows,
        &mut packed,
        &mut received,
    )?;
    let (a, b) = if me & 1 == 0 {
        (&message, &received)
    } else {
        (&received, &message)
    };
    for r in 0..rows {
        let (group, inv_a, inv_b) = group_factor(a[values.len() + r], b[values.len() + r])?;
        for j in 0..hidden {
            let i = r * hidden + j;
            values[i] = group * (a[i] * inv_a + b[i] * inv_b);
        }
    }
    // the other steps are the butterfly's
    let mut received = vec![0_f32; values.len()];
    let mut step = 2;
    while step < nodes {
        swap_on_wire(link, wire, me ^ step, values, 0, &mut packed, &mut received)?;
        for (v, r) in values.iter_mut().zip(&received) {
            *v += *r;
        }
        step <<= 1;
    }
    Ok(())
}

/// Sums `values` over the `nodes` PCs of the ring: on return `values` holds the sum of every PC's vector, with the same bits on every PC. `nodes` must be a power of two (1 does nothing).
pub fn butterfly_sum<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    link: &mut E,
) -> Result<()> {
    if nodes == 0 || !nodes.is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes",
        ));
    }
    if me >= nodes {
        return Err(EngineError::InvalidConfig(
            "the node index is outside the ring",
        ));
    }
    if nodes >= 4 && link.radix_for(message_bytes(values.len(), Wire::F32)) == 4 {
        return butterfly_groups(me, nodes, values, link, Wire::F32);
    }
    if halving_applies(nodes, values.len()) && link.halves(message_bytes(values.len(), Wire::F32)) {
        return butterfly_halved(me, nodes, values, link, Wire::F32);
    }
    let mut received = vec![0_f32; values.len()];
    let mut step = 1;
    while step < nodes {
        link.swap(me ^ step, values, &mut received)?;
        for (v, r) in values.iter_mut().zip(&received) {
            *v += *r;
        }
        step <<= 1;
    }
    Ok(())
}

/// A swap of values that are rounded for `wire` already (not the 8-bit one), as they are.
fn swap_rounded<E: Exchange>(
    link: &mut E,
    wire: Wire,
    partner: usize,
    values: &[f32],
    received: &mut [f32],
) -> Result<()> {
    if wire == Wire::F16 {
        link.swap_f16(partner, values, received)
    } else {
        link.swap(partner, values, received)
    }
}

/// Whether `butterfly_halved` can cut a vector of `len` values for a ring of `nodes` and has something to save: 8 nodes or more (at 4 it sends as many bytes as the butterfly), whole blocks in every piece.
pub fn halving_applies(nodes: usize, len: usize) -> bool {
    nodes >= 8 && nodes.is_power_of_two() && len > 0 && len.is_multiple_of(nodes / 2 * BLOCK)
}

/// The butterfly's sum with fewer bytes on the wire, for a long message: the bits of `butterfly_sum_wire` on every wire, and the same additions. The PCs of each half of the ring (indices that differ below the top bit)
/// first sum the vector in pieces, each step keeping half of what it held and giving the partner the other half (reduce-scatter), then hand the pieces of their half's sum round (all-gather); the last step, between the
/// halves of the ring, is the butterfly's own with the whole vector. The additions of every value are the butterfly's, in its order, on the same rounded numbers: a block is rounded alone, so rounding a piece gives that
/// part of the rounded vector, and a rounded piece is handed on as it is (on the 8-bit wire as its bytes: `swap_packed`). At 16 PCs a PC sends 2.75 vectors in 7 steps instead of 4 in 4. `values.len()` must be a multiple
/// of `nodes / 2` blocks.
pub fn butterfly_halved<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    link: &mut E,
    wire: Wire,
) -> Result<()> {
    if nodes < 2 || !nodes.is_power_of_two() || me >= nodes {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes, and the node among them",
        ));
    }
    if !values.len().is_multiple_of(nodes / 2 * BLOCK) {
        return Err(EngineError::InvalidConfig(
            "a halved sum cuts the vector into whole blocks for every node of a half",
        ));
    }
    let top = nodes.trailing_zeros() - 1;
    let (mut packed, mut received) = (Vec::new(), Vec::new());
    // what of the vector this PC still sums
    let (mut from, mut to) = (0, values.len());
    for bit in 0..top {
        let mid = from + (to - from) / 2;
        let (keep, give) = if me & (1 << bit) == 0 {
            (from..mid, mid..to)
        } else {
            (mid..to, from..mid)
        };
        // the kept piece is rounded as the one given is: the butterfly rounds its whole running sum before a step
        round_for_wire(&mut values[keep.clone()], wire)?;
        received.resize(give.len(), 0.);
        swap_on_wire(
            link,
            wire,
            me ^ (1 << bit),
            &mut values[give],
            0,
            &mut packed,
            &mut received,
        )?;
        for (v, r) in values[keep.clone()].iter_mut().zip(&received) {
            *v += *r;
        }
        (from, to) = (keep.start, keep.end);
    }
    // The pieces of this half's sum, rounded once as the last step of the butterfly rounds it, to every PC of the half, then the whole of it to the PC across: handed on without being rounded again.
    // `held`: on the 8-bit wire the bytes that stand for `values[from..to]`.
    let mut held = Vec::new();
    if packs(wire) {
        pack_message(&mut values[from..to], wire, &mut held)?;
    } else {
        round_for_wire(&mut values[from..to], wire)?;
    }
    for bit in (0..top).rev() {
        let (width, lower) = (to - from, me & (1 << bit) == 0);
        let theirs = if lower {
            to..to + width
        } else {
            from - width..from
        };
        if packs(wire) {
            let mut got = vec![0_u8; held.len()];
            link.swap_packed(me ^ (1 << bit), &held, &mut got)?;
            unpack_message(&got, wire, &mut values[theirs.clone()]);
            if lower {
                held.extend_from_slice(&got);
            } else {
                got.extend_from_slice(&held);
                held = got;
            }
        } else {
            received.resize(width, 0.);
            swap_rounded(
                link,
                wire,
                me ^ (1 << bit),
                &values[from..to],
                &mut received,
            )?;
            values[theirs.clone()].copy_from_slice(&received);
        }
        (from, to) = (from.min(theirs.start), to.max(theirs.end));
    }
    received.resize(values.len(), 0.);
    if packs(wire) {
        let mut got = vec![0_u8; held.len()];
        link.swap_packed(me ^ (1 << top), &held, &mut got)?;
        unpack_message(&got, wire, &mut received);
    } else {
        swap_rounded(link, wire, me ^ (1 << top), values, &mut received)?;
    }
    for (v, r) in values.iter_mut().zip(&received) {
        *v += *r;
    }
    Ok(())
}

/// `swap_packed` for a transport inside one process that carries values: the bytes travel as the bits of 4-byte values, which nothing computes with.
pub(crate) fn swap_bytes_as_floats<E: Exchange>(
    link: &mut E,
    partner: usize,
    send: &[u8],
    recv: &mut [u8],
) -> Result<()> {
    if send.len() != recv.len() {
        return Err(EngineError::InvalidConfig(
            "a swap of bytes is the same length both ways",
        ));
    }
    let words: Vec<f32> = send
        .chunks(4)
        .map(|c| {
            f32::from_bits(
                c.iter()
                    .rev()
                    .fold(0, |word, &b| (word << 8) | u32::from(b)),
            )
        })
        .collect();
    let mut got = vec![0_f32; words.len()];
    link.swap(partner, &words, &mut got)?;
    for (out, word) in recv.chunks_mut(4).zip(&got) {
        out.copy_from_slice(&word.to_bits().to_le_bytes()[..out.len()]);
    }
    Ok(())
}

/// The bytes a vector of `len` values takes on `wire` (the coarse wires of the quality check travel as four).
pub(crate) fn message_bytes(len: usize, wire: Wire) -> usize {
    match wire {
        Wire::F16 => 2 * len,
        Wire::Q8 => wire_bytes(len),
        Wire::F32 | Wire::Q6 | Wire::Q4 => 4 * len,
        // the size the format would have on a wire (it is sent as four bytes a value)
        Wire::Fine(fine) => fine.wire_bytes(len),
    }
}

/// The butterfly with groups of four PCs a step (two bits of the index at once; one last step of two when the ring has an odd number of bits): every PC of a group rounds its running sum to the wire's format, sends it to the
/// others of the group and adds the group's vectors as the plain butterfly would, `(x0 + x1) + (x2 + x3)` by their place in the group, so every PC of a group keeps the same bits. Half the steps of the butterfly, three
/// messages each instead of one. On `Wire::F32` the bits are those of the plain butterfly; on a rounding wire a sum is rounded once a step of four instead of twice, so the bits differ from the plain butterfly's
/// (`group_sum_reference_wire` is this order, written plainly).
fn butterfly_groups<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    link: &mut E,
    wire: Wire,
) -> Result<()> {
    if !nodes.is_power_of_two() || me >= nodes {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes, and the node among them",
        ));
    }
    let n = values.len();
    if n == 0 {
        return Ok(());
    }
    let (mut own, mut received, mut packed) = (vec![0_f32; n], vec![0_f32; 3 * n], Vec::new());
    let bits = nodes.trailing_zeros();
    let mut first = 0;
    while first < bits {
        let width = (bits - first).min(2);
        let group = 1_usize << width;
        let mut partners = [0_usize; 3];
        for d in 1..group {
            partners[d - 1] = me ^ (d << first);
        }
        if packs(wire) {
            pack_message(values, wire, &mut packed)?;
        } else {
            round_for_wire(values, wire)?;
        }
        link.swap_group(
            &partners[..group - 1],
            wire,
            &packed,
            values,
            &mut received[..(group - 1) * n],
        )?;
        // the vectors by their place in the group: this PC's is its own bits there, the partner at distance d holds place `mine ^ d`
        let mine = (me >> first) & (group - 1);
        own.copy_from_slice(values);
        let place = |j: usize| -> &[f32] {
            if j == mine {
                &own
            } else {
                &received[((j ^ mine) - 1) * n..(j ^ mine) * n]
            }
        };
        if group == 4 {
            let (a, b, c, d) = (place(0), place(1), place(2), place(3));
            for ((((v, &a), &b), &c), &d) in values.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *v = (a + b) + (c + d);
            }
        } else {
            for ((v, &a), &b) in values.iter_mut().zip(place(0)).zip(place(1)) {
                *v = a + b;
            }
        }
        first += width;
    }
    Ok(())
}

/// Whether `sum_scattered` (or `overlapped::sum_shares_overlapped`) can cut a vector of `len` values for a ring of `nodes`: 4 or 16 PCs (two levels of groups of four at most), and a whole number of `q8` blocks
/// for every PC.
pub fn scatter_applies(nodes: usize, len: usize) -> bool {
    (nodes == 4 || nodes == 16) && len > 0 && len.is_multiple_of(nodes * BLOCK)
}

/// The sum with every PC adding only its own share and handing it round (PERF-316): in each level of groups of four a PC sends each partner the quarter of what it still sums that is the partner's, rounded
/// for `wire`, and adds the four versions of its own quarter as `butterfly_groups` adds a group (reduce-scatter); after the last level it holds the whole sum of its share, rounds it once on the 8-bit wire and
/// the shares go back level by level, handed on as their bytes (all-gather). At 16 PCs a PC sends 0.94 vectors on `wire` and 0.94 on the 8-bit wire in 4 steps instead of 6 vectors in 2. Every PC ends with the
/// same bits: those of the groups of four, rounded once more on the 8-bit wire. `wire` is one that packs its messages; `values.len()` a whole number of `q8` blocks a PC (`scatter_applies`). The links are those
/// of the groups of four.
pub fn sum_scattered<E: Exchange>(
    me: usize,
    nodes: usize,
    values: &mut [f32],
    link: &mut E,
    wire: Wire,
) -> Result<()> {
    if !scatter_applies(nodes, values.len()) || me >= nodes || !packs(wire) {
        return Err(EngineError::InvalidConfig(
            "a scattered sum takes 4 or 16 nodes, a wire that packs and whole blocks for every node",
        ));
    }
    let levels = (nodes.trailing_zeros() / 2) as usize;
    // the range of the vector this PC still sums, before every level
    let mut held = Vec::with_capacity(levels);
    let (mut from, mut len) = (0, values.len());
    let mut mine_bytes = Vec::new();
    for level in 0..levels {
        held.push((from, len));
        let quarter = len / 4;
        let place = (me >> (2 * level)) & 3;
        let partner = |j: usize| me ^ ((j ^ place) << (2 * level));
        let mut messages: [Vec<u8>; 4] = Default::default();
        for (j, message) in messages.iter_mut().enumerate() {
            pack_message(
                &mut values[from + j * quarter..from + (j + 1) * quarter],
                wire,
                message,
            )?;
        }
        for j in (0..4).filter(|&j| j != place) {
            link.send_piece(partner(j), &messages[j])?;
        }
        let own = values[from + place * quarter..from + (place + 1) * quarter].to_vec();
        let mut theirs = vec![0_f32; 3 * quarter];
        let mut got = vec![0_u8; messages[place].len()];
        for (j, into) in (0..4)
            .filter(|&j| j != place)
            .zip(theirs.chunks_exact_mut(quarter))
        {
            link.recv_piece(partner(j), &mut got)?;
            unpack_message(&got, wire, into);
        }
        link.end_pieces()?;
        // the four by their place in the group, added as a group of four adds them
        let at = |j: usize| -> &[f32] {
            if j == place {
                &own
            } else {
                let k = if j < place { j } else { j - 1 };
                &theirs[k * quarter..(k + 1) * quarter]
            }
        };
        let (a, b, c, d) = (at(0), at(1), at(2), at(3));
        for ((((v, &a), &b), &c), &d) in values
            [from + place * quarter..from + (place + 1) * quarter]
            .iter_mut()
            .zip(a)
            .zip(b)
            .zip(c)
            .zip(d)
        {
            *v = (a + b) + (c + d);
        }
        (from, len) = (from + place * quarter, quarter);
    }
    // this PC's share of the sum, rounded once, as every PC takes it
    pack_message(&mut values[from..from + len], Wire::Q8, &mut mine_bytes)?;
    for level in (0..levels).rev() {
        let (outer, whole) = held[level];
        let quarter = whole / 4;
        let place = (me >> (2 * level)) & 3;
        let partner = |j: usize| me ^ ((j ^ place) << (2 * level));
        for j in (0..4).filter(|&j| j != place) {
            link.send_piece(partner(j), &mine_bytes)?;
        }
        let mut shares: [Vec<u8>; 4] = Default::default();
        for j in (0..4).filter(|&j| j != place) {
            let mut got = vec![0_u8; mine_bytes.len()];
            link.recv_piece(partner(j), &mut got)?;
            unpack_message(
                &got,
                Wire::Q8,
                &mut values[outer + j * quarter..outer + (j + 1) * quarter],
            );
            shares[j] = got;
        }
        link.end_pieces()?;
        shares[place] = std::mem::take(&mut mine_bytes);
        mine_bytes = shares.concat();
    }
    Ok(())
}

/// The result of the butterfly with groups of four on every PC, written plainly: in every step each PC's running sum is rounded to the wire's format, and the (up to four) rounded sums of its group are added as
/// `(x0 + x1) + (x2 + x3)`. PC 0's vector is returned (every PC holds it). `parts` has a power-of-two length.
pub fn group_sum_reference_wire(parts: &[Vec<f32>], wire: Wire) -> Result<Vec<f32>> {
    if parts.is_empty() || !parts.len().is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes",
        ));
    }
    let mut level: Vec<Vec<f32>> = parts.to_vec();
    while level.len() > 1 {
        for part in &mut level {
            if packs(wire) {
                pack_message(part, wire, &mut Vec::new())?;
            } else {
                round_for_wire(part, wire)?;
            }
        }
        let group = level.len().min(4);
        level = level
            .chunks(group)
            .map(|c| {
                (0..c[0].len())
                    .map(|i| {
                        if group == 4 {
                            (c[0][i] + c[1][i]) + (c[2][i] + c[3][i])
                        } else {
                            c[0][i] + c[1][i]
                        }
                    })
                    .collect()
            })
            .collect();
    }
    Ok(level.pop().expect("one left"))
}

/// The order of the additions of `butterfly_sum`, written plainly: the sum of the lower half of the PCs plus the sum of the upper half, recursively. `parts` has a power-of-two length.
pub fn tree_sum_reference(parts: &[Vec<f32>]) -> Vec<f32> {
    if parts.len() == 1 {
        return parts[0].clone();
    }
    let (lower, upper) = parts.split_at(parts.len() / 2);
    let (a, b) = (tree_sum_reference(lower), tree_sum_reference(upper));
    a.iter().zip(&b).map(|(x, y)| x + y).collect()
}

/// The result of `butterfly_sum_wire` on every PC, written plainly: for `Wire::F16` (and the same for the block wires, with their blocks), in every step each PC's running sum is rounded to the wire's format and added to its partner's
/// rounded sum (the same two numbers on both sides, so the same bits); PC 0's vector is returned (every PC holds it). `Wire::F32` is `tree_sum_reference`. `parts` has a power-of-two length.
pub fn tree_sum_reference_wire(parts: &[Vec<f32>], wire: Wire) -> Result<Vec<f32>> {
    if wire == Wire::F32 {
        return Ok(tree_sum_reference(parts));
    }
    if parts.is_empty() || !parts.len().is_power_of_two() {
        return Err(EngineError::InvalidConfig(
            "the butterfly needs a power-of-two number of nodes",
        ));
    }
    let mut current: Vec<Vec<f32>> = parts.to_vec();
    let mut step = 1;
    while step < parts.len() {
        for v in &mut current {
            round_for_wire(v, wire)?;
        }
        current = (0..current.len())
            .map(|i| {
                current[i]
                    .iter()
                    .zip(&current[i ^ step])
                    .map(|(x, y)| x + y)
                    .collect()
            })
            .collect();
        step <<= 1;
    }
    Ok(current.swap_remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, channel};

    /// The links of one PC over in-memory channels: a sender to and a receiver from every other PC.
    struct Links {
        to: Vec<Option<Sender<Vec<f32>>>>,
        from: Vec<Option<Receiver<Vec<f32>>>>,
    }

    impl Exchange for Links {
        fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
            self.to[partner]
                .as_ref()
                .expect("a link to the partner")
                .send(send.to_vec())
                .expect("the partner is alive");
            let got = self.from[partner]
                .as_ref()
                .expect("a link from the partner")
                .recv()
                .expect("the partner sent");
            recv.copy_from_slice(&got);
            Ok(())
        }

        fn swap_packed(&mut self, partner: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
            swap_bytes_as_floats(self, partner, send, recv)
        }
    }

    fn mesh(n: usize) -> Vec<Links> {
        let mut nodes: Vec<Links> = (0..n)
            .map(|_| Links {
                to: (0..n).map(|_| None).collect(),
                from: (0..n).map(|_| None).collect(),
            })
            .collect();
        for a in 0..n {
            for b in 0..n {
                if a != b {
                    let (tx, rx) = channel();
                    nodes[a].to[b] = Some(tx);
                    nodes[b].from[a] = Some(rx);
                }
            }
        }
        nodes
    }

    /// Values with a wide range of magnitudes and both signs, so that the order of the additions shows in the last bits.
    fn shares(n: usize, len: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut state = seed;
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
                        let scale = (1_u32 << (next() % 12)) as f32;
                        mantissa * scale
                    })
                    .collect()
            })
            .collect()
    }

    fn run(n: usize, parts: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let handles: Vec<_> = mesh(n)
            .into_iter()
            .zip(parts.iter().cloned())
            .enumerate()
            .map(|(me, (mut link, mut values))| {
                std::thread::spawn(move || {
                    butterfly_sum(me, n, &mut values, &mut link).unwrap();
                    values
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The links of one PC with the butterfly in groups of four.
    struct Fours(Links);

    impl Exchange for Fours {
        fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
            self.0.swap(partner, send, recv)
        }

        fn radix_for(&self, _bytes: usize) -> usize {
            4
        }
    }

    /// The halved sum gives every PC the bits of the butterfly on every wire, at every ring size, for vectors of several rows and for one piece of one block.
    #[test]
    fn the_halved_sum_gives_the_butterflys_bits_on_every_wire() {
        for n in [2, 4, 8, 16, 32] {
            // `tiny` puts a block's FP16 scale below the smallest normal number, where rounding a rounded block again gives other values
            for (len, tiny) in [
                (n / 2 * crate::q8::BLOCK, 1.),
                (2048 * 3, 1.),
                (2048 * 8, 1.),
                (2048 * 3, 1e-6),
            ] {
                for wire in [
                    Wire::F32,
                    Wire::F16,
                    Wire::Q8,
                    Wire::Q6,
                    Wire::Q4,
                    Wire::Fine(crate::fine::Fine::parse("fp4-b32").unwrap()),
                    Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
                ] {
                    let parts: Vec<Vec<f32>> = shares(n, len, 7 + len as u64)
                        .into_iter()
                        .map(|part| part.into_iter().map(|v| v * tiny).collect())
                        .collect();
                    let run = |halved: bool| -> Vec<Vec<u32>> {
                        let handles: Vec<_> = mesh(n)
                            .into_iter()
                            .zip(parts.clone())
                            .enumerate()
                            .map(|(me, (mut link, mut values))| {
                                std::thread::spawn(move || {
                                    if halved {
                                        butterfly_halved(me, n, &mut values, &mut link, wire)
                                            .unwrap();
                                    } else {
                                        butterfly_sum_wire(me, n, &mut values, &mut link, wire)
                                            .unwrap();
                                    }
                                    bits(&values)
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    };
                    assert_eq!(run(true), run(false), "{n} nodes, {len} values, {wire:?}");
                }
            }
        }
        assert!(
            halving_applies(16, 2048)
                && halving_applies(8, 256)
                && !halving_applies(4, 2048)
                && !halving_applies(16, 2048 + 64)
                && !halving_applies(16, 0)
        );
    }

    /// A scattered sum gives every PC the bits of the groups of four rounded once more on the 8-bit wire (on the wires that pack their messages, rows of the real model's hidden size and short ones).
    #[test]
    fn a_scattered_sum_gives_every_pc_the_groups_bits_rounded_once_more() {
        use crate::nemotron_ring::channel_links;
        for n in [4, 16] {
            for len in [2048 * 4, 2048, n * BLOCK] {
                let parts = shares(n, len, 3);
                for wire in [
                    Wire::Q8,
                    Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
                ] {
                    let mut expected = group_sum_reference_wire(&parts, wire).unwrap();
                    pack_message(&mut expected, Wire::Q8, &mut Vec::new()).unwrap();
                    let expected = bits(&expected);
                    let handles: Vec<_> = channel_links(n)
                        .into_iter()
                        .zip(parts.iter().cloned())
                        .enumerate()
                        .map(|(me, (mut link, mut values))| {
                            std::thread::spawn(move || {
                                sum_scattered(me, n, &mut values, &mut link, wire).unwrap();
                                values
                            })
                        })
                        .collect();
                    for (me, out) in handles.into_iter().map(|h| h.join().unwrap()).enumerate() {
                        assert!(
                            bits(&out) == expected,
                            "{n} PCs, {len} values, {wire:?}, PC {me}"
                        );
                    }
                }
            }
        }
        assert!(
            !scatter_applies(8, 8 * BLOCK)
                && !scatter_applies(16, 2048 + 16)
                && !scatter_applies(2, 2 * BLOCK)
        );
    }

    #[test]
    fn groups_of_four_give_every_pc_the_same_bits_and_on_the_four_byte_wire_those_of_the_butterfly()
    {
        for n in [1, 2, 4, 8, 16, 32] {
            for seed in [1, 2] {
                // rows of the real model's hidden size, and a short tail of a block
                let parts = shares(n, 2048 * 2 + 17, seed);
                for wire in [
                    Wire::F32,
                    Wire::F16,
                    Wire::Q8,
                    Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap()),
                ] {
                    let expected = bits(&group_sum_reference_wire(&parts, wire).unwrap());
                    let handles: Vec<_> = mesh(n)
                        .into_iter()
                        .zip(parts.iter().cloned())
                        .enumerate()
                        .map(|(me, (link, mut values))| {
                            std::thread::spawn(move || {
                                butterfly_sum_wire(me, n, &mut values, &mut Fours(link), wire)
                                    .unwrap();
                                values
                            })
                        })
                        .collect();
                    let got: Vec<Vec<f32>> =
                        handles.into_iter().map(|h| h.join().unwrap()).collect();
                    // a ring of two has no group of four: it is the butterfly's single swap
                    let expected = if n < 4 && wire != Wire::F32 {
                        bits(&tree_sum_reference_wire(&parts, wire).unwrap())
                    } else {
                        expected
                    };
                    for (me, out) in got.iter().enumerate() {
                        assert_eq!(
                            bits(out),
                            expected,
                            "{n} PCs, seed {seed}, {wire:?}, PC {me}"
                        );
                    }
                    if wire == Wire::F32 {
                        assert_eq!(
                            expected,
                            bits(&tree_sum_reference(&parts)),
                            "{n} PCs: the plain butterfly's bits"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_pc_ends_with_the_same_bits_as_the_balanced_tree_sum() {
        for n in [1, 2, 4, 8, 16] {
            for seed in [1, 2, 3] {
                let parts = shares(n, 2688 * 3, seed);
                let expected = bits(&tree_sum_reference(&parts));
                for (me, out) in run(n, &parts).iter().enumerate() {
                    assert_eq!(bits(out), expected, "{n} PCs, seed {seed}, PC {me}");
                }
            }
        }
    }

    #[test]
    fn the_tree_order_is_not_the_order_of_a_hub_that_adds_the_lanes_as_they_come() {
        // The reason a ring that moves from the star to the butterfly changes the last bits of its sums once.
        let parts = shares(16, 2688, 9);
        let tree = tree_sum_reference(&parts);
        let sequential: Vec<f32> = (0..2688)
            .map(|i| parts.iter().fold(0_f32, |acc, p| acc + p[i]))
            .collect();
        assert_ne!(bits(&tree), bits(&sequential));
        // ... but they agree to rounding.
        let worst = tree
            .iter()
            .zip(&sequential)
            .map(|(a, b)| (a - b).abs())
            .fold(0_f32, f32::max);
        assert!(worst < 1e-2, "{worst}");
    }

    /// A PC's own work in a long sum of sixteen on the 4-bit wire (PERF-334), a transport that answers at once with what it was sent; the rounding by vector and a value at a time give the same bits. A measurement:
    /// `cargo test --release -p mesh-engine --lib time_a_halved_sum -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    fn time_a_halved_sum_s_own_work() {
        struct Mirror;
        impl Exchange for Mirror {
            fn swap(&mut self, _: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
                recv.copy_from_slice(send);
                Ok(())
            }
            fn halves(&self, bytes: usize) -> bool {
                bytes > 16 * 1024
            }
            fn swap_group(
                &mut self,
                partners: &[usize],
                wire: Wire,
                packed: &[u8],
                send: &[f32],
                received: &mut [f32],
            ) -> Result<()> {
                for part in received.chunks_exact_mut(send.len()).take(partners.len()) {
                    if packs(wire) {
                        unpack_message(packed, wire, part);
                    } else {
                        part.copy_from_slice(send);
                    }
                }
                Ok(())
            }
            fn swap_packed(&mut self, _: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
                recv.copy_from_slice(send);
                Ok(())
            }
        }
        let wire = Wire::Fine(crate::fine::Fine::parse("int4-b16").unwrap());
        for rows in [256_usize, 1024] {
            let values: Vec<f32> = (0..rows * 2048)
                .map(|i| ((i * 7919 % 2003) as f32 - 1001.) * 0.0004)
                .collect();
            let mut bits = Vec::new();
            for vector in [false, true, false, true, false, true] {
                crate::fine::set_vector_rounding(vector);
                let mut best = f64::MAX;
                let mut out = Vec::new();
                for _ in 0..5 {
                    let mut v = values.clone();
                    let began = std::time::Instant::now();
                    butterfly_sum_wire(0, 16, &mut v, &mut Mirror, wire).unwrap();
                    best = best.min(began.elapsed().as_secs_f64());
                    out = v;
                }
                bits.push(out.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                println!(
                    "{rows:>5} rows, 16 PCs, 4-bit wire, rounding {}: {:.2} ms of a PC's own work (best of 5)",
                    if vector { "by vector " } else { "by value  " },
                    best * 1e3
                );
            }
            assert!(
                bits.iter().all(|b| b == &bits[0]),
                "the same bits both ways"
            );
        }
        crate::fine::set_vector_rounding(true);
    }

    /// Every PC of a group gets every PC's block as it is: groups of 2, 4 and 8 of 16, one and several apart.
    #[test]
    fn the_blocks_of_a_group_are_gathered_by_every_one_of_it() {
        let n = 16;
        for (stride, count) in [(1_usize, 2_usize), (1, 8), (8, 2), (2, 4), (4, 1)] {
            let got: Vec<Vec<f32>> = std::thread::scope(|scope| {
                let handles: Vec<_> = crate::nemotron_ring::channel_links(n)
                    .into_iter()
                    .enumerate()
                    .map(|(me, mut link)| {
                        scope.spawn(move || {
                            gather_among(
                                me,
                                stride,
                                count,
                                &[me as f32, -0.5 * me as f32, 7.],
                                &mut link,
                            )
                            .unwrap()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (me, all) in got.iter().enumerate() {
                let want: Vec<f32> = (0..count)
                    .flat_map(|i| {
                        let node = (me - me / stride % count * stride + i * stride) as f32;
                        [node, -0.5 * node, 7.]
                    })
                    .collect();
                assert_eq!(all, &want, "node {me}, groups of {count} a {stride} apart");
            }
        }
    }

    #[test]
    fn a_ring_that_is_not_a_power_of_two_or_a_node_outside_it_is_refused() {
        struct Never;
        impl Exchange for Never {
            fn swap(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<()> {
                unreachable!("refused before any swap")
            }
        }
        let mut v = vec![1.0_f32; 4];
        assert!(butterfly_sum(0, 3, &mut v, &mut Never).is_err());
        assert!(butterfly_sum(0, 0, &mut v, &mut Never).is_err());
        assert!(butterfly_sum(4, 4, &mut v, &mut Never).is_err());
        // One PC: nothing to add, nothing sent.
        butterfly_sum(0, 1, &mut v, &mut Never).unwrap();
        assert_eq!(v, vec![1.0; 4]);
    }

    /// The links of one PC over channels that carry TWO BYTES a value: only `swap_f16` is allowed, and what travels is the 16 bits.
    struct Links16 {
        to: Vec<Option<Sender<Vec<u16>>>>,
        from: Vec<Option<Receiver<Vec<u16>>>>,
    }

    impl Exchange for Links16 {
        fn swap(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<()> {
            unreachable!("the FP16 wire never sends four bytes a value")
        }

        fn swap_f16(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
            let bits: Vec<u16> = send
                .iter()
                .map(|&v| crate::fp16::f32_to_f16_bits(v))
                .collect();
            self.to[partner].as_ref().unwrap().send(bits).unwrap();
            let got = self.from[partner].as_ref().unwrap().recv().unwrap();
            for (r, g) in recv.iter_mut().zip(got) {
                *r = crate::fp16::f16_bits_to_f32(g);
            }
            Ok(())
        }
    }

    fn mesh16(n: usize) -> Vec<Links16> {
        let mut nodes: Vec<Links16> = (0..n)
            .map(|_| Links16 {
                to: (0..n).map(|_| None).collect(),
                from: (0..n).map(|_| None).collect(),
            })
            .collect();
        for a in 0..n {
            for b in 0..n {
                if a != b {
                    let (tx, rx) = channel();
                    nodes[a].to[b] = Some(tx);
                    nodes[b].from[a] = Some(rx);
                }
            }
        }
        nodes
    }

    fn run16(n: usize, parts: &[Vec<f32>]) -> Vec<Result<Vec<f32>>> {
        let handles: Vec<_> = mesh16(n)
            .into_iter()
            .zip(parts.iter().cloned())
            .enumerate()
            .map(|(me, (mut link, mut values))| {
                std::thread::spawn(move || {
                    butterfly_sum_wire(me, n, &mut values, &mut link, Wire::F16).map(|()| values)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }

    #[test]
    fn the_fp16_wire_gives_every_pc_the_same_bits_as_the_reference_over_two_bytes_a_value() {
        for n in [1, 2, 4, 8, 16] {
            for seed in [1, 2, 3] {
                let parts = shares(n, 2688 * 3, seed);
                let expected = bits(&tree_sum_reference_wire(&parts, Wire::F16).unwrap());
                for (me, out) in run16(n, &parts).iter().enumerate() {
                    assert_eq!(
                        bits(out.as_ref().unwrap()),
                        expected,
                        "{n} PCs, seed {seed}, PC {me}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_transport_that_sends_four_bytes_gives_the_same_bits_with_the_default_swap_f16() {
        let parts = shares(8, 2688, 4);
        let expected = bits(&tree_sum_reference_wire(&parts, Wire::F16).unwrap());
        let handles: Vec<_> = mesh(8)
            .into_iter()
            .zip(parts.iter().cloned())
            .enumerate()
            .map(|(me, (mut link, mut values))| {
                std::thread::spawn(move || {
                    butterfly_sum_wire(me, 8, &mut values, &mut link, Wire::F16).unwrap();
                    values
                })
            })
            .collect();
        for h in handles {
            assert_eq!(bits(&h.join().unwrap()), expected);
        }
    }

    #[test]
    fn the_fp16_sum_is_a_rounded_sum_close_to_the_float32_one_and_not_the_same_bits() {
        let parts = shares(16, 2688, 6);
        let exact = tree_sum_reference(&parts);
        let rounded = tree_sum_reference_wire(&parts, Wire::F16).unwrap();
        assert_ne!(bits(&exact), bits(&rounded));
        // the error is a few roundings of 2^-11 of values that are at most the sum of the magnitudes
        let scale: Vec<f32> = (0..2688)
            .map(|i| parts.iter().map(|p| p[i].abs()).sum::<f32>())
            .collect();
        let worst = exact
            .iter()
            .zip(&rounded)
            .zip(&scale)
            .map(|((a, b), s)| (a - b).abs() / s.max(1e-6))
            .fold(0_f32, f32::max);
        assert!(worst < 4.0 * 4.9e-4, "{worst}");
        // float32 on the wire is the old butterfly
        assert_eq!(
            bits(&tree_sum_reference_wire(&parts, Wire::F32).unwrap()),
            bits(&exact)
        );
    }

    #[test]
    fn the_block_wires_give_every_pc_the_bits_of_the_reference_and_a_sum_near_the_exact_one() {
        // the error of a value of one block wire at most, as a share of the largest magnitude of its block
        for (wire, share) in [(Wire::Q8, 0.0049), (Wire::Q6, 0.0172), (Wire::Q4, 0.0725)] {
            for n in [2, 4, 8, 16] {
                let parts = shares(n, 2688 * 2, 5);
                let want = tree_sum_reference_wire(&parts, wire).unwrap();
                let handles: Vec<_> = mesh(n)
                    .into_iter()
                    .zip(parts.iter().cloned())
                    .enumerate()
                    .map(|(me, (mut link, mut values))| {
                        std::thread::spawn(move || {
                            butterfly_sum_wire(me, n, &mut values, &mut link, wire).unwrap();
                            values
                        })
                    })
                    .collect();
                for (me, h) in handles.into_iter().enumerate() {
                    assert_eq!(
                        bits(&h.join().unwrap()),
                        bits(&want),
                        "{wire:?}, {n} PCs, PC {me}"
                    );
                }
                // it is a rounded sum: not the exact one, and within the roundings of the 2n - 2 vectors that went into it
                let exact = tree_sum_reference(&parts);
                assert_ne!(bits(&want), bits(&exact));
                let magnitude = (0..exact.len())
                    .map(|i| parts.iter().map(|p| p[i].abs()).sum::<f32>())
                    .fold(0_f32, f32::max);
                let worst = want
                    .iter()
                    .zip(&exact)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0_f32, f32::max);
                assert!(
                    worst <= magnitude * share * (2 * n - 2) as f32,
                    "{wire:?}, {n} PCs: {worst} against {magnitude}"
                );
            }
        }
    }

    /// One message of the 8-bit wire over a channel: the bytes and nothing else (what a transport that packs does).
    struct Links8 {
        to: Vec<Option<Sender<Vec<u8>>>>,
        from: Vec<Option<Receiver<Vec<u8>>>>,
        sizes: Vec<(usize, usize)>,
    }

    impl Exchange for Links8 {
        fn swap(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<()> {
            unreachable!("the 8-bit wire hands its packed bytes to a transport that takes them")
        }

        fn swap_q8(
            &mut self,
            partner: usize,
            packed: &[u8],
            tail: usize,
            send: &[f32],
            recv: &mut [f32],
        ) -> Result<()> {
            let head = send.len() - tail;
            assert_eq!(packed.len(), wire_bytes(head) + 2 * tail);
            self.sizes.push((packed.len(), tail));
            self.to[partner]
                .as_ref()
                .unwrap()
                .send(packed.to_vec())
                .unwrap();
            let got = self.from[partner].as_ref().unwrap().recv().unwrap();
            assert_eq!(got.len(), packed.len());
            unpack_q8_into(&got[..wire_bytes(head)], &mut recv[..head]);
            crate::fp16::unpack_f16_into(&got[wire_bytes(head)..], &mut recv[head..]);
            Ok(())
        }
    }

    fn mesh8(n: usize) -> Vec<Links8> {
        let mut nodes: Vec<Links8> = (0..n)
            .map(|_| Links8 {
                to: (0..n).map(|_| None).collect(),
                from: (0..n).map(|_| None).collect(),
                sizes: Vec::new(),
            })
            .collect();
        for a in 0..n {
            for b in 0..n {
                if a != b {
                    let (tx, rx) = channel();
                    nodes[a].to[b] = Some(tx);
                    nodes[b].from[a] = Some(rx);
                }
            }
        }
        nodes
    }

    /// Every PC of a ring of `links.len()` sums its share on the 8-bit wire, with the group norm in the first step when `group`; what each PC ends with and its link.
    fn ring8<E: Exchange + Send>(
        links: Vec<E>,
        parts: &[Vec<f32>],
        rows: usize,
        group: bool,
    ) -> Vec<(Vec<f32>, E)> {
        let n = links.len();
        std::thread::scope(|scope| {
            let handles: Vec<_> = links
                .into_iter()
                .zip(parts.iter().cloned())
                .enumerate()
                .map(|(me, (mut link, mut values))| {
                    scope.spawn(move || {
                        if group {
                            let rho: Vec<f32> =
                                (0..rows).map(|r| 0.5 + (me + r) as f32 * 0.125).collect();
                            butterfly_sum_wire_group_norm(
                                me,
                                n,
                                &mut values,
                                &rho,
                                &mut link,
                                Wire::Q8,
                            )
                            .unwrap();
                        } else {
                            butterfly_sum_wire(me, n, &mut values, &mut link, Wire::Q8).unwrap();
                        }
                        (values, link)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    /// A transport that sends only the packed bytes ends with the bits of one that sends the values, in the plain butterfly and in the one that puts the group norm in its first step (the norm scales as FP16 after the blocks).
    #[test]
    fn the_packed_bytes_of_the_8_bit_wire_carry_all_a_partner_needs() {
        for n in [2, 4, 16] {
            for rows in [1, 3] {
                let parts = shares(n, 2688 * rows, 7);
                for group in [false, true] {
                    let values = ring8(mesh(n), &parts, rows, group);
                    let bytes = ring8(mesh8(n), &parts, rows, group);
                    let blocks = wire_bytes(2688 * rows);
                    for (me, ((a, _), (b, link))) in values.iter().zip(&bytes).enumerate() {
                        assert_eq!(
                            bits(a),
                            bits(b),
                            "{n} PCs, {rows} rows, group {group}, PC {me}"
                        );
                        assert_eq!(bits(a), bits(&values[0].0), "every PC holds the same bits");
                        // what went over the wire: the blocks, plus two bytes a row of norm scales in the first step of a group norm
                        assert_eq!(link.sizes.len(), n.trailing_zeros() as usize);
                        assert_eq!(
                            link.sizes[0],
                            if group {
                                (blocks + 2 * rows, rows)
                            } else {
                                (blocks, 0)
                            }
                        );
                        assert!(link.sizes[1..].iter().all(|&s| s == (blocks, 0)));
                    }
                    if !group {
                        assert_eq!(
                            bits(&bytes[0].0),
                            bits(&tree_sum_reference_wire(&parts, Wire::Q8).unwrap())
                        );
                    }
                }
            }
        }
    }

    /// A transport that sends the 8-bit wire's messages in `pieces` parts, over the channels of bytes: every part is one message of the channel, and the two sides must ask for the same sizes.
    struct LinksInParts {
        bytes: Links8,
        pieces: usize,
        parts_sent: usize,
        ended: usize,
    }

    impl Exchange for LinksInParts {
        fn swap(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<()> {
            unreachable!("a message in parts is never swapped whole")
        }
        fn pieces_for(&self, _: usize) -> usize {
            self.pieces
        }
        fn send_piece(&mut self, partner: usize, bytes: &[u8]) -> Result<()> {
            self.parts_sent += 1;
            self.bytes.to[partner]
                .as_ref()
                .unwrap()
                .send(bytes.to_vec())
                .unwrap();
            Ok(())
        }
        fn recv_piece(&mut self, partner: usize, bytes: &mut [u8]) -> Result<()> {
            let got = self.bytes.from[partner].as_ref().unwrap().recv().unwrap();
            bytes.copy_from_slice(&got);
            Ok(())
        }
        fn end_pieces(&mut self) -> Result<()> {
            self.ended += 1;
            Ok(())
        }
    }

    /// A message sent in parts, each part of a step forwarded as soon as it is summed, gives every PC the bits of the whole messages: the plain sum and the one with the group norm in its first step, 2 to 16 PCs, one to five rows
    /// (and a vector whose last block is not full), in 2, 3 and 4 parts.
    #[test]
    fn a_message_in_parts_gives_the_bits_of_the_whole_message() {
        for n in [2, 4, 8, 16] {
            for (len, rows) in [(2688, 1), (2 * 2688, 2), (5 * 2688, 5), (200, 1)] {
                let parts = shares(n, len, 11);
                for group in [false, true] {
                    let whole = ring8(mesh8(n), &parts, rows, group);
                    for pieces in [2, 3, 4] {
                        let links = mesh8(n)
                            .into_iter()
                            .map(|bytes| LinksInParts {
                                bytes,
                                pieces,
                                parts_sent: 0,
                                ended: 0,
                            })
                            .collect();
                        for (me, ((a, _), (b, link))) in whole
                            .iter()
                            .zip(ring8(links, &parts, rows, group))
                            .enumerate()
                        {
                            assert_eq!(
                                bits(a),
                                bits(&b),
                                "{n} PCs, {len} values, group {group}, {pieces} parts, PC {me}"
                            );
                            let in_each = piece_ranges(len, pieces).len();
                            assert_eq!(link.parts_sent, in_each * n.trailing_zeros() as usize);
                            assert_eq!(link.ended, 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_parts_of_a_vector_are_whole_blocks_that_cover_it_once() {
        assert_eq!(piece_ranges(2688, 2), vec![0..1344, 1344..2688]); // a row: 21 blocks and 21
        assert_eq!(piece_ranges(200, 2), vec![0..128, 128..200]);
        assert_eq!(piece_ranges(64, 4), vec![0..64]); // never more parts than blocks
        for len in [1, 63, 64, 65, 2688, 5376, 13_440] {
            for pieces in 1..=4 {
                let ranges = piece_ranges(len, pieces);
                assert_eq!(ranges.first().unwrap().start, 0);
                assert_eq!(ranges.last().unwrap().end, len);
                assert!(
                    ranges
                        .windows(2)
                        .all(|w| w[0].end == w[1].start && w[1].start % BLOCK == 0)
                );
                // the parts' bytes are the whole message's
                assert_eq!(
                    ranges.iter().map(|r| wire_bytes(r.len())).sum::<usize>(),
                    wire_bytes(len)
                );
            }
        }
    }

    #[test]
    fn a_value_the_q8_wire_cannot_carry_is_refused() {
        let mut v = vec![1_f32; 128];
        v[3] = f32::NAN;
        assert!(tree_sum_reference_wire(&[v.clone(), v.clone()], Wire::Q8).is_err());
        let big = vec![1e10_f32; 64];
        assert!(tree_sum_reference_wire(&[big.clone(), big], Wire::Q8).is_err());
    }

    #[test]
    fn a_value_the_fp16_wire_cannot_carry_is_refused_before_anything_is_sent() {
        struct Never;
        impl Exchange for Never {
            fn swap(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<()> {
                unreachable!("refused before any swap")
            }
        }
        for bad in [65520.0_f32, -70000.0, f32::INFINITY, f32::NAN] {
            let mut v = vec![1.0, bad, 3.0];
            assert!(matches!(
                butterfly_sum_wire(0, 2, &mut v, &mut Never, Wire::F16),
                Err(EngineError::NonFinite(_))
            ));
            assert!(tree_sum_reference_wire(&[v.clone(), v], Wire::F16).is_err());
        }
        // the largest FP16 value goes through the rounding unchanged
        let mut v = vec![65504.0_f32];
        struct Echo;
        impl Exchange for Echo {
            fn swap(&mut self, _: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
                recv.copy_from_slice(send);
                Ok(())
            }
        }
        butterfly_sum_wire(0, 2, &mut v, &mut Echo, Wire::F16).unwrap();
        assert_eq!(v, vec![131008.0]); // the last sum is not sent: it may exceed the FP16 range
        // a ring of one sends nothing and does not round
        let mut one = vec![0.123_456_79_f32];
        butterfly_sum_wire(0, 1, &mut one, &mut Never, Wire::F16).unwrap();
        assert_eq!(one, vec![0.123_456_79]);
        assert_eq!(DEFAULT_WIRE, Wire::Q8);
    }

    #[test]
    fn a_pass_of_several_rows_is_summed_row_by_row_the_same_way() {
        // Rows are laid out one after the other: a pass of 5 rows is one vector of 5 x hidden, and each row sums as if it were alone.
        let (n, hidden, rows) = (8, 96, 5);
        let parts = shares(n, hidden * rows, 5);
        let whole = run(n, &parts);
        for r in 0..rows {
            let one_row: Vec<Vec<f32>> = parts
                .iter()
                .map(|p| p[r * hidden..(r + 1) * hidden].to_vec())
                .collect();
            let alone = run(n, &one_row);
            for me in 0..n {
                assert_eq!(
                    bits(&whole[me][r * hidden..(r + 1) * hidden]),
                    bits(&alone[me]),
                    "row {r}, PC {me}"
                );
            }
        }
    }
}
