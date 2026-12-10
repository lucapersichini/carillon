//! The Qwen3.5/3.6 text model cut into the nodes of a ring (ADR 0103, step 3). Every node holds the embedding table, the norms and the routers whole, and of every matrix its share: its key heads with their value heads
//! (linear attention), its query heads with the key/value heads they read (full attention), the same neurons of every expert and of the shared one, its rows of the output head. At every layer each node computes its
//! partial output of the mixer from the stream all nodes hold, the butterfly sums the partials, and the same for the experts; nothing mixes heads before the output matrix, so the sum is the model's (up to the order of
//! the float additions). The output token is chosen over the split head.
//!
//! A node is built from whole layers (`push_layer`) or from its shares, as its file holds them (`from_shares`, `push_share`; the file is `mesh_model::qwen36`'s).

use super::{
    AttentionTally, Block, CacheKind, DraftHead, ExpertsOf, Kept, Layer, Mixer, Qwen36Config,
    Qwen36Layer, Qwen36MtpWeights, SPLIT_ATTENTION_AFTER, Snap, Words, copied, draft_config,
    norm_rows, share_config, share_of_draft_head, share_of_draft_head_split, share_of_layer,
    share_of_layer_split, split_attention_config,
};
use crate::allreduce::{
    Exchange, Wire, butterfly_sum, butterfly_sum_wire, gather_among, message_bytes, packs,
    scatter_applies, sum_among, sum_scattered,
};
use crate::choice::{Choice, RowChoice};
use crate::nemotron::{Matrix, check_len, widen};
use crate::nemotron_ring::{
    Conversation, Reply, RingSequence, channel_links, ring_argmax, ring_argmax_certain,
    ring_argmax_certain_rows, ring_choose,
};
use crate::overlapped::{
    Answering, InTurn, Waiting, next_asked, receive, sum_overlapped_among, sum_shares_overlapped,
};
use crate::q8::BLOCK;
use crate::read_ahead::{ReadAheadCursor, ReadAheadGate};
use crate::rowkernels::{part_zero_range, prefetch_detached};
use crate::{EngineError, Result};
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The most drafts each of two, and of three, conversations written together makes in a round unless told otherwise: on the ring of 16 two writers drafting two each wrote 37 percent more tokens a second than a token
/// each, three drafting one each 14 percent more (PERF-342, with lanes and the heads drafting together; before them 28 percent and nothing, PERF-340).
pub const DRAFTS_TOGETHER: (usize, usize) = (2, 1);
/// What a node with a draft head copies from the sequence unless told otherwise (`Qwen36Node::set_copy_drafts`): the tokens that must agree and the most drafts of a copied round. On the real ring of 16 one writer
/// rewriting a file wrote 28 to 32 percent faster, editing 17, and new text the same (PERF-344).
pub const COPY_DRAFTS: (usize, usize) = (6, 7);
/// The most rounds without copying after copied rounds that missed (`CopyBrake`, PERF-345).
const MOST_COPY_REST: u32 = 16;

/// The drafts a test puts in the place of a head's, by a conversation's positions and its token (`Qwen36Node::set_drafts_known`).
pub type DraftsKnown = Arc<std::collections::HashMap<(usize, u32), Vec<u32>>>;

/// A conversation's drafts of a round written with others: the drafts, the head's certainty about each, and whether the certainty decided how many.
type Drafted = (Vec<u32>, Vec<f32>, bool);

/// One node's share of the model and of one sequence.
pub struct Qwen36Node {
    cfg: Qwen36Config,
    /// The sizes of this node's share.
    local: Qwen36Config,
    me: usize,
    nodes: usize,
    /// The rows of the embedding table this node holds, from token `embed_first`: all of them, or its own (`split_embedding`).
    embed: Arc<[u16]>,
    embed_first: usize,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// This node's rows of the output head, `vocab_len * hidden`.
    head: Matrix,
    positions: usize,
    threads: usize,
    /// 0: the node's threads (`set_attention_threads`).
    attention_threads: usize,
    /// Whether the next weights are read into the caches while an exchange is waited for (on, where the link lets it).
    read_ahead: bool,
    /// The parts a long pass is read in (`set_read_parts`).
    read_parts: usize,
    gate: ReadAheadGate,
    times: Qwen36Times,
    /// The full attention's positions split among the nodes of a key/value head (`Qwen36NodeBuilder::split_attention`).
    attention_split: bool,
    /// The context from which a split attention reads each node's own positions (`set_attention_split_from`).
    split_from: usize,
    /// The node's share of the model's draft head (`add_draft_head`).
    draft: Option<Box<DraftHead>>,
    writing: Writing,
    /// Whether a conversation writes with the draft head (`set_drafting`); on unless turned off.
    drafting: bool,
    /// For measurements: the drafts every round makes instead of the ring's own choice (`set_forced_drafts`).
    forced_drafts: Option<usize>,
    /// The drafts the last `draft_round` had the model read.
    last_drafts: usize,
    /// For measurements: the most parts the rows of conversations written together are read in (`set_together_parts`); `None`: a row a part.
    together_parts: Option<usize>,
    /// Whether passes of several conversations' rows are computed by lanes (`set_lanes`, on: PERF-321).
    lanes: bool,
    /// The most drafts each of two, and of three, conversations written together makes in a round (`set_drafts_together`; `DRAFTS_TOGETHER`).
    drafts_together: (usize, usize),
    /// Whether the draft heads of conversations written together draft a step at a time all together (`set_heads_together`, on; PERF-342).
    heads_together: bool,
    /// For tests: drafts put in the place of the head's where conversations write together, by a conversation's positions and its token (`set_drafts_known`).
    drafts_known: Option<DraftsKnown>,
    /// Whether a long pass of one sequence is computed by lanes (`set_read_lanes`; off: the ring has not measured it).
    read_lanes: bool,
    /// Whether a part of several conversations' rows has its sums scattered (`set_scatter_together`, off).
    scatter_together: bool,
    /// For measurements: how long the thread of the sums in flight turns with nothing arrived before it gives the processor away (`set_overlap_spin`); `None`: its own default.
    overlap_spin: Option<u64>,
    /// Whether the draft head leaves the rows of conversations written together for later (`set_defer_drafting`, on).
    defer_drafting: bool,
    /// For measurements: whether, in a pass in parts with nothing past the split's length, every part waits for every part at a full attention, as until PERF-315 (`set_wait_at_full`, off).
    wait_at_full: bool,
    /// For measurements: the most parts the rows of every round are read in (`set_round_parts`); `None`: what `layout` holds.
    round_parts: Option<usize>,
    /// The parts the rows of a round with 1, 2 and 3 drafts (or a guess) are read in: a part a row, unless `time_rounds` chose otherwise.
    layout: [usize; MOST_DRAFTS],
    /// What a draft costs a round, in plain tokens' time: `DRAFT_COST`, or what `time_rounds` measured.
    draft_cost: f32,
    /// The tokens the node's sequence has read, one a position, where it writes with a draft head: what drafts are copied from.
    history: Vec<u32>,
    /// What a round copies instead of asking the head: (the tokens that must agree, the most drafts) (`set_copy_drafts`; `None`: nothing).
    copy_drafts: Option<(usize, usize)>,
    /// Whether copies that keep missing rest (`CopyBrake`; `set_copy_brake`).
    copy_brake: bool,
    /// The rounds that copied, the drafts they read and those taken (`take_copy_tally`).
    copy_tally: (u64, u64, u64),
    /// Every draft the model read since the node began, copied or made by the head, and those it took (`drafts_totals`): only counted, never reset.
    drafts_seen: (u64, u64),
    /// For measurements: whether the head's certainty about every draft is kept, with whether the model took it (`set_certainty`).
    certainty: bool,
    certainties: Vec<(u8, f32, bool)>,
    /// Buffers for the copies of the linear layers' states a round keeps to go back to (`qwen36::copied`): they are not made new for every row of every round.
    snap_pool: Vec<Vec<f32>>,
    /// The most rows of a long read the draft head reads (`set_draft_window`, `DRAFT_WINDOW`); 0: all of them.
    draft_window: usize,
    /// Whether the draft head's input matrix is computed in sixteenths among the nodes for rows read many at a time (`set_split_join`, on).
    split_join: bool,
    /// Whether rows the draft head only keeps, of a split attention, are read each by one node of those that keep its keys and values (`set_catch_up_by_owners`, on; PERF-333).
    by_owners: bool,
    /// Whether the drafts a round verifies are decided by the head's certainty about each (`set_gating`, on) or by how often drafts were right lately.
    gating: bool,
    /// Whether the rows of a round with 1, 2 and 3 drafts have their sums in flight together (what `time_rounds` chose), and, for measurements, whether they always do or never (`set_round_flight`).
    flight: [bool; MOST_DRAFTS],
    round_flight: Option<bool>,
    /// For measurements: the time of every call of a mixer or of the experts, by the part of the pass it computed (`set_part_times`).
    part_times: bool,
    part_calls: Vec<Vec<u32>>,
}

/// A draft head's input rows from the next tokens' embedding rows and the streams after the final norm (`hidden`), the same on every node. For many rows at a time (`SPLIT_JOIN_ROWS`, where `split_join`) each
/// node computes its sixteenth of the input matrix's outputs for all of them and the parts, which are disjoint, are put together by a sum on the exact wire (every value is one node's and zeros: the bits of the
/// whole matrix; a long message goes by halving); few rows are cheaper computed whole by every node.
fn head_input<E: Exchange>(
    draft: &DraftHead,
    local: &Qwen36Config,
    (embedded, hidden): (&[f32], &[f32]),
    (me, nodes, threads): (usize, usize, usize),
    split_join: bool,
    link: &mut E,
) -> Result<Vec<f32>> {
    let h = local.hidden;
    let rows = hidden.len() / h;
    match draft
        .join_part
        .clone()
        .filter(|_| split_join && nodes > 1 && rows >= SPLIT_JOIN_ROWS)
    {
        Some((first_unit, part)) => {
            let (joined, rows) = draft.joined(local, embedded, hidden)?;
            let width = h / nodes;
            let own = part.project_rows(2 * h, width, &joined, rows, threads)?;
            let mut whole = vec![0_f32; rows * h];
            for (r, row) in own.chunks_exact(width).enumerate() {
                whole[r * h + first_unit..r * h + first_unit + width].copy_from_slice(row);
            }
            butterfly_sum_wire(me, nodes, &mut whole, link, Wire::F32)?;
            Ok(whole)
        }
        None => draft.input(local, embedded, hidden, threads),
    }
}

/// Reads rows whose stream nobody reads into the keys and values of a draft head of a split attention (PERF-333). `first`: the positions the head holds before them. A row is read by the nodes that would keep it
/// beyond the split's length (position `p` by those of place `p % of`, one a group): they compute the input matrix, a run of their rows each, pass each other the results, and project the keys and values; below
/// the split's length these then go to every node of the group. The input matrix's results for a row, and a row's keys and values, are the same bits whoever computes them.
fn keep_by_owners<E: Exchange>(
    draft: &mut DraftHead,
    local: &Qwen36Config,
    (embedded, hidden): (&[f32], &[f32]),
    first: usize,
    (me, nodes, threads): (usize, usize, usize),
    link: &mut E,
) -> Result<()> {
    let h = local.hidden;
    let rows = hidden.len() / h;
    let (of, from) = draft
        .layer
        .split()
        .map(|split| (split.of, split.from))
        .ok_or(EngineError::InvalidConfig(
            "the head's attention is not split",
        ))?;
    let groups = nodes / of.of;
    let mine: Vec<usize> = (0..rows)
        .filter(|r| (first + r) % of.of == of.place)
        .collect();
    // the input matrix's results for them: a run of them computed whole by each group's node of this place
    let each = mine.len().div_ceil(groups);
    let own_from = (me / of.of * each).min(mine.len());
    let run = &mine[own_from..(own_from + each).min(mine.len())];
    let pick = |values: &[f32]| {
        run.iter()
            .flat_map(|&r| values[r * h..(r + 1) * h].iter().copied())
            .collect::<Vec<f32>>()
    };
    let mut block = if run.is_empty() {
        Vec::new()
    } else {
        draft.input(local, &pick(embedded), &pick(hidden), threads)?
    };
    block.resize(each * h, 0.);
    let mut joined = gather_among(me, of.of, groups, &block, link)?;
    joined.truncate(mine.len() * h);
    let x = norm_rows(&joined, &draft.layer.norm, local.eps, h);
    let places: Vec<usize> = mine.iter().map(|&r| first + r).collect();
    let made = draft.layer.keys_and_values(local, &x, &places, threads)?;
    let width = 2 * local.kv_heads * local.head_dim;
    // below the split's length every node of the group keeps every position
    let below = from.saturating_sub(first).min(rows);
    let own_below = mine.iter().take_while(|&&r| r < below).count();
    let mut whole = Vec::with_capacity(below * width);
    if below > 0 {
        let each = below.div_ceil(of.of);
        let mut block = made[..own_below * width].to_vec();
        block.resize(each * width, 0.);
        let gathered = gather_among(me, 1, of.of, &block, link)?;
        for r in 0..below {
            let place = (first + r) % of.of;
            // the first row of that place
            let start = (place + of.of - first % of.of) % of.of;
            let at = (place * each + (r - start) / of.of) * width;
            whole.extend_from_slice(&gathered[at..at + width]);
        }
    }
    draft
        .layer
        .keep_of_split(local, first, rows, &whole, &made[own_below * width..])
}

/// How long the calls of the mixers, or of the experts, took for one part of the passes (`Qwen36Node::take_part_times`), microseconds.
#[derive(Clone, Debug, PartialEq)]
pub struct PartTimes {
    /// The part of the pass the calls computed (0 the first rows); `None`: the passes read whole, not in parts.
    pub part: Option<usize>,
    /// Whether these are the experts' calls (else the mixers').
    pub experts: bool,
    pub calls: usize,
    pub mean: f32,
    pub p10: f32,
    pub p50: f32,
    pub p90: f32,
}

/// The slot of the passes not read in parts (the parts have slots 0 to `WHOLE_SLOT - 1`, the last one standing for the parts past it).
const WHOLE_SLOT: usize = 8;

/// Keeps how long a call took (`Qwen36Node::set_part_times`), by slot and kind; at most 100,000 a slot and kind.
fn record_call(calls: &mut Vec<Vec<u32>>, slot: usize, experts: bool, took: Duration) {
    let index = slot * 2 + usize::from(experts);
    if calls.len() <= index {
        calls.resize_with(index + 1, Vec::new);
    }
    if calls[index].len() < 100_000 {
        calls[index].push(took.as_micros().min(u128::from(u32::MAX)) as u32);
    }
}

/// What a ring's rounds took on its network when it timed them (`Qwen36Node::time_rounds`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundTimes {
    /// A token read alone, ms.
    pub plain_ms: f32,
    /// For rounds of 1, 2 and 3 drafts: the parts their rows are read in (the fastest way) and their time, ms, the head's drafting in it.
    pub parts: [usize; MOST_DRAFTS],
    pub round_ms: [f32; MOST_DRAFTS],
    /// What a draft costs a round, in plain tokens' time.
    pub draft_cost: f32,
    /// For rounds of 1, 2 and 3 drafts: whether the rows' sums go in flight together (only a part a row can).
    pub flight: [bool; MOST_DRAFTS],
}

/// Where a node's passes spent their time, summed since the last `take_times`. The parts do not add up to `total` (the stream's additions are left out).
#[derive(Clone, Copy, Debug, Default)]
pub struct Qwen36Times {
    pub passes: u64,
    /// The passes read in parts (`set_read_parts`).
    pub in_parts: u64,
    pub rows: u64,
    pub total: Duration,
    /// The embedding table's rows (and their exchange when it is split).
    pub embed: Duration,
    /// The layers' norms and mixers.
    pub mixer: Duration,
    /// The layers' norms, routers and experts.
    pub experts: Duration,
    /// The layers' two exchanges, the wait for the partners included; of a pass read in parts, only the waiting for a sum that was not there yet.
    pub exchange: Duration,
    /// Of the passes in parts: how long the thread of the exchanges was in the sums (their rounding and packing, the network, the wait for the partners) and how many it made: with `total` it says how much of a
    /// pass the sums fill, and against sums timed alone how much they waited for the partners (PERF-330). The sums in flight together count as one, from the first asked to the last given.
    pub summing: Duration,
    pub sums: u64,
    /// This node's rows of the head.
    pub head: Duration,
    /// The draft head's drafting in draft rounds: what it had not read, the drafts and the choice of each.
    pub draft: Duration,
    /// The choice of the token over the split head.
    pub argmax: Duration,
    /// After rows of several conversations: keeping each one's rows for its draft head (and the head reading them, where it does).
    pub kept: Duration,
}

/// The fewest rows of a part of a pass read in parts: its messages are then far above the ones that go by groups.
const PART_ROWS: usize = 32;

/// Starts reading `targets` ahead without waiting: the parts of the pool's workers are handed to them, the calling thread's comes back as a cursor the link steps while it waits (`crate::read_ahead`).
fn cursor(
    targets: Vec<(Words, usize, usize)>,
    threads: usize,
    gate: &ReadAheadGate,
) -> ReadAheadCursor {
    let live = gate.live_token();
    let ranges = targets
        .into_iter()
        .map(|(weights, cols, rows)| {
            prefetch_detached(&weights, cols, rows, threads, &live);
            let range = part_zero_range(cols, rows, threads);
            (weights, range)
        })
        .collect();
    ReadAheadCursor::new(ranges, live)
}

/// The most buffers the pool of copies keeps (a round of the head's drafts for one conversation uses 180); and where drafts are copied: a round of `MOST_COPIED`, 2 for each of 30 linear layers a row, and some
/// over.
const SNAP_POOL_MOST: usize = 300;
const SNAP_POOL_MOST_COPYING: usize = 1000;
/// The drafts the head makes in a round at most.
const MOST_DRAFTS: usize = 3;
/// The most drafts a round copies from the sequence (`Qwen36Node::set_copy_drafts`).
const MOST_COPIED: usize = 15;
/// How far back from the end of the sequence a place seen before is compared: among the places that agree on more tokens the one agreeing on the most, counted to this many.
const COPY_LOOK_BACK: usize = 64;
/// What a draft costs a round, in plain tokens' time, until the ring measures its own (`time_rounds`): on the ring of 16 at an emulated 1 Gbit/s a round with 1, 2 and 3 drafts took 36.3, 52.0 and 68.8 ms
/// against 21.6 for a token alone (PERF-285).
const DRAFT_COST: f32 = 0.72;
/// Rounds without drafts after which one is drafted anyway, so that the chance of a draft is looked at again.
const DRAFT_PROBE: u32 = 16;
/// The chance a draft is taken to have before any was judged (PERF-282: 0.88 measured on the real weights).
const FIRST_CHANCE: f32 = 0.85;
/// The rows the draft head reads at once when it falls this far behind (a long prompt).
const DRAFT_FEED_ROWS: usize = 128;
/// The most rows of a long read (a prompt, in chunks of this many rows or more) the draft head reads: the last ones. Reading every position of a prompt made reading about 8 to 10 percent slower with the head (PERF-284,
/// PERF-298), and its attention over a long context is paid again at every draft; the drafts are verified, so the tokens do not change, only how often a draft is right. On the real ring (PERF-298) a window of 2,048 took
/// the head's cost off the reading but drafts were right far less often on a 16,000-token prompt that repeats a text of 4,000 (1.81 tokens a round against 3.97: the head cannot copy what is beyond its window), and
/// the same as with all of it on 4,000 tokens of a source file; so the default is the context below which the full attention is not split (8,192, `SPLIT_ATTENTION_AFTER`): nothing changes up to there
/// and the head's cost is bounded beyond. NOT measured at 8,192.
const DRAFT_WINDOW: usize = 8192;
/// The most rows a conversation keeps for its draft head while it writes beside others (PERF-315): the head reads them when the conversation writes alone again (about 0.3 s once on the ring of 16, derived), and
/// each row kept is 8 KB.
const ROWS_WAITING_TOGETHER: usize = 1024;
/// The rows of a piece of a text read beside conversations that write (`Qwen36Conversations::serve_step`): the writers wait while a piece is read, about a quarter of a second at the reading speed of the ring of 16 on
/// long passes (derived, NOT measured on the ring).
pub const READ_PIECE: usize = 32;
/// The least rows of a piece read while no conversation writes: a turn that comes meanwhile waits for one piece.
const READ_PIECE_ALONE: usize = 256;
/// The most the writing and the reading of turns served together may fall behind each other, seconds (`Qwen36Conversations::read_due`).
const MOST_BEHIND: f64 = 1.;
/// The rows from which the draft head's input matrix is computed in sixteenths among the nodes and put together by a sum (PERF-300): one row costs the whole matrix 0.5 ms and the sum about 0.1 ms and a fixed 0.5 to 1
/// ms, so a few rows are better computed whole by every node.
const SPLIT_JOIN_ROWS: usize = 8;
/// The head's certainty about a draft (its share of the softmax over the vocabulary) is put in one of these buckets, by these edges, to tell how often a draft of that certainty is taken (PERF-292).
const CERTAINTY_EDGES: [f32; 7] = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99];
/// How often a draft was taken by bucket of certainty, on the real weights, 616 drafts of the chat, code and prose texts at an emulated 1 Gbit/s (PERF-292): (taken, judged) of each bucket, the start of what a node learns.
const CERTAINTY_PRIOR: [(f32, f32); 8] = [
    (17., 56.),
    (27., 42.),
    (47., 61.),
    (26., 32.),
    (53., 55.),
    (38., 40.),
    (90., 91.),
    (239., 239.),
];
/// A bucket's counts are worth at most this many judged drafts at the start (the prior is not taken for more), and each new draft judged fades the bucket's counts by `CERTAINTY_FADE`.
const CERTAINTY_PRIOR_WEIGHT: f32 = 12.;
const CERTAINTY_FADE: f32 = 0.98;
/// A draft the certainty refuses is verified anyway once in this many, so that its bucket is still judged.
const GATE_PROBE: u32 = 16;
/// The most rounds skipped, without the head, after rounds in which no draft was worth verifying.
const MOST_SKIPPED: u32 = 8;

fn certainty_bucket(certain: f32) -> usize {
    CERTAINTY_EDGES
        .iter()
        .take_while(|&&edge| certain >= edge)
        .count()
}

/// The drafts worth making when each is right with `chance` given the ones before it: the number with the most tokens for the time, a round of `k` drafts giving `1 + chance + ... + chance^k` tokens in the time of
/// `1 + cost * k` plain ones.
fn drafts_for(chance: f32, cost: f32) -> usize {
    let value =
        |k: usize| (0..=k).map(|j| chance.powi(j as i32)).sum::<f32>() / (1. + cost * k as f32);
    (0..=MOST_DRAFTS).fold(0, |best, k| if value(k) > value(best) { k } else { best })
}

/// What to draft after `last`, the token to read after `history`, by copying: of the earlier places where `history` and `last` end as they end now on `matching` tokens or more (compared to `COPY_LOOK_BACK`), the one
/// that agrees on the most, the latest of equals; the tokens of `history` that followed it, at most `want`, none from the first of `stop` on. Empty where there is no such place.
fn copied_from(history: &[u32], last: u32, matching: usize, want: usize, stop: &[u32]) -> Vec<u32> {
    let len = history.len();
    let at = |i: usize| if i < len { history[i] } else { last };
    // the length agreed on and where the place ends (the first token after it); only a longer agreement than `best.0` moves it
    let mut best = (matching.max(1) - 1, None);
    for end in (1..=len).rev() {
        if history[end - 1] != last || end <= best.0 || at(end - 1 - best.0) != at(len - best.0) {
            continue;
        }
        let mut agreed = 1;
        while agreed < COPY_LOOK_BACK && agreed < end && at(end - 1 - agreed) == at(len - agreed) {
            agreed += 1;
        }
        if agreed > best.0 {
            best = (agreed, Some(end));
            if agreed >= COPY_LOOK_BACK {
                break;
            }
        }
    }
    best.1.map_or_else(Vec::new, |end| {
        history[end..]
            .iter()
            .copied()
            .take(want)
            .take_while(|t| !stop.contains(t))
            .collect()
    })
}

/// A brake on copies that keep missing (PERF-345): after a copied round of which fewer than half the drafts were taken, no copying for 1 round, then 2, 4, 8 and `MOST_COPY_REST` while it goes on missing; a copied
/// round that pays ends it. A copied round of many drafts that are not the text costs more than a round of the head and gives one token. It follows from the tokens alone: the same on every node.
#[derive(Clone, Copy, Default)]
struct CopyBrake {
    /// Rounds still without copying.
    rest: u32,
    /// The length of the last rest; 0 once a copied round paid.
    last: u32,
}

impl CopyBrake {
    /// Whether the round that begins may copy; counts it.
    fn round(&mut self) -> bool {
        let may = self.rest == 0;
        self.rest = self.rest.saturating_sub(1);
        may
    }

    /// What a copied round of `drafts` drafts gave: `taken` of them were the text.
    fn copied(&mut self, drafts: usize, taken: usize) {
        if 2 * taken < drafts {
            self.last = (2 * self.last).clamp(1, MOST_COPY_REST);
            self.rest = self.last;
        } else {
            self.last = 0;
        }
    }
}

/// Which rows of a pass of the draft head have their stream given back (`Qwen36Node::draft_pass`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    All,
    Last,
    Nothing,
}

/// What a node with a draft head keeps for writing with it: what the head has still to read, and how well it has drafted. The same on every node, as it follows from the tokens alone.
#[derive(Clone)]
struct Writing {
    /// The stream after the final norm of the sequence's last position, whose next token is not read yet.
    tail: Vec<f32>,
    /// The rows the head has not read: each position's next token and its stream after the final norm.
    next: Vec<u32>,
    hidden: Vec<f32>,
    /// Whether the rows last read were a long read's chunk: the head then waits (the window decides which of the rows it reads) until it drafts or the next rows are few.
    burst: bool,
    /// How likely a draft has been right lately.
    chance: f32,
    /// Rounds without drafts since the last one that made some.
    idle: u32,
    /// How often a draft was taken, by bucket of the head's certainty about it: (taken, judged) with the weight they fade to.
    table: [(f32, f32); CERTAINTY_EDGES.len() + 1],
    /// Rounds in a row in which no draft was worth verifying, and the rounds still to be left without the head because of them.
    refused_rounds: u32,
    skip: u32,
    /// Whether rounds copied their drafts since the head's last round: its next one reads those rows too.
    behind: bool,
    /// The brake on copies that keep missing.
    brake: CopyBrake,
    /// Drafts the certainty refused, counted to the next one verified anyway.
    refused: u32,
    /// How long a token alone took lately (ms, node 0's reading is the one that counts), and what a draft cost a round lately in plain tokens' time, as this node saw them.
    plain_ms: f32,
    cost_seen: f32,
    /// What a draft costs a round, in plain tokens' time, as node 0 saw it and gave it to every node (0: not yet; `draft_cost` stands).
    cost_live: f32,
    /// How the sequence chooses its next token (`Qwen36Node::set_choice`): a setting of the request, kept through going back.
    choice: Choice,
}

impl Writing {
    fn new() -> Writing {
        let table = std::array::from_fn(|b| {
            let (taken, judged) = CERTAINTY_PRIOR[b];
            let scale = (CERTAINTY_PRIOR_WEIGHT / judged).min(1.);
            (taken * scale, judged * scale)
        });
        Writing {
            tail: Vec::new(),
            next: Vec::new(),
            hidden: Vec::new(),
            burst: false,
            chance: FIRST_CHANCE,
            idle: 0,
            table,
            refused_rounds: 0,
            skip: 0,
            behind: false,
            brake: CopyBrake::default(),
            refused: 0,
            plain_ms: 0.,
            cost_seen: 0.,
            cost_live: 0.,
            choice: Choice::GREEDY,
        }
    }

    /// How likely a draft of this certainty is to be taken, as the node has seen.
    fn chance_of(&self, certain: f32) -> f32 {
        let (taken, judged) = self.table[certainty_bucket(certain)];
        taken / judged.max(1e-3)
    }

    /// A draft of this certainty was judged.
    fn learned(&mut self, certain: f32, taken: bool) {
        let entry = &mut self.table[certainty_bucket(certain)];
        *entry = (
            entry.0 * CERTAINTY_FADE + f32::from(u8::from(taken)),
            entry.1 * CERTAINTY_FADE + 1.,
        );
    }

    /// A token alone took `ms`.
    fn plain_seen(&mut self, ms: f32) {
        self.plain_ms = if self.plain_ms > 0. {
            0.8 * self.plain_ms + 0.2 * ms
        } else {
            ms
        };
    }

    /// A round with `drafts` drafts verified (and made) took `ms`: what a draft cost it, in plain tokens' time, as far as a token alone is known to take.
    fn round_seen(&mut self, ms: f32, drafts: usize) {
        if self.plain_ms > 0. && drafts > 0 {
            let cost = ((ms - self.plain_ms) / (drafts as f32 * self.plain_ms)).clamp(0.2, 2.);
            self.cost_seen = if self.cost_seen > 0. {
                0.85 * self.cost_seen + 0.15 * cost
            } else {
                cost
            };
        }
    }

    /// Whether a draft is worth verifying when it is taken with `chance` (the product of the chances of the drafts before it and its own: it only counts if they were taken) and a draft costs `cost` plain tokens: a
    /// verified row costs the time of `cost` tokens and gives a token when taken. A draft refused is verified anyway once in `GATE_PROBE`.
    fn worth(&mut self, chance: f32, cost: f32) -> bool {
        if chance >= cost {
            return true;
        }
        self.refused += 1;
        if self.refused >= GATE_PROBE {
            self.refused = 0;
            return true;
        }
        false
    }

    fn judged(&mut self, right: bool) {
        self.chance = self.chance * 0.9 + if right { 0.1 } else { 0. };
    }
}

/// Where a node's sequence is, to go back to: the linear attention's states and last convolution inputs, and the lengths of the full attention's caches (which only grow after the point).
#[derive(Clone)]
pub struct Qwen36Saved {
    linear: Vec<Snap>,
    full: Vec<(usize, usize)>,
    positions: usize,
    /// The draft head's positions and what it had still to read.
    draft: Option<(usize, Writing)>,
}

/// A node built a layer at a time, so that no more than one layer of the checkpoint is held beside the shares.
pub struct Qwen36NodeBuilder {
    node: Qwen36Node,
}

impl Qwen36NodeBuilder {
    /// Node `me` of `nodes` (a power of two): `embed` and `head` are the whole tables (`vocab * hidden` BF16 words), `norm` the final norm's weight.
    pub fn new(
        cfg: Qwen36Config,
        embed: Arc<[u16]>,
        norm: Vec<f32>,
        head: &[u16],
        me: usize,
        nodes: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        check_len(cfg.vocab * cfg.hidden, embed.len())?;
        check_len(cfg.vocab * cfg.hidden, head.len())?;
        if !nodes.is_power_of_two() || me >= nodes {
            return Err(EngineError::InvalidConfig(
                "the butterfly needs a power-of-two number of nodes",
            ));
        }
        let rows = cfg.vocab / nodes * cfg.hidden;
        let head = &head[me * rows..(me + 1) * rows];
        Self::from_shares(cfg, embed, norm, head, me, nodes)
    }

    /// The same node from what its file holds: `embed` is the whole table or only this node's rows of it (then every pass has one more exchange), `head_rows` this node's rows of the head.
    pub fn from_shares(
        cfg: Qwen36Config,
        embed: Arc<[u16]>,
        norm: Vec<f32>,
        head_rows: &[u16],
        me: usize,
        nodes: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        if !nodes.is_power_of_two() || me >= nodes {
            return Err(EngineError::InvalidConfig(
                "the butterfly needs a power-of-two number of nodes",
            ));
        }
        let local = share_config(&cfg, me, nodes)?;
        let h = cfg.hidden;
        let rows = cfg.vocab / nodes;
        check_len(h, norm.len())?;
        check_len(rows * h, head_rows.len())?;
        let embed_first = if embed.len() == cfg.vocab * h {
            0
        } else {
            check_len(rows * h, embed.len())?;
            me * rows
        };
        let head = Matrix::Words(Words::from(head_rows));
        Ok(Self {
            node: Qwen36Node {
                cfg,
                local,
                me,
                nodes,
                embed,
                embed_first,
                layers: Vec::new(),
                norm,
                head,
                positions: 0,
                threads: 1,
                attention_threads: 0,
                read_ahead: true,
                read_parts: 1,
                gate: ReadAheadGate::new(),
                times: Qwen36Times::default(),
                attention_split: false,
                split_from: SPLIT_ATTENTION_AFTER,
                draft: None,
                writing: Writing::new(),
                drafting: true,
                forced_drafts: None,
                last_drafts: 0,
                together_parts: None,
                lanes: true,
                drafts_together: DRAFTS_TOGETHER,
                heads_together: true,
                drafts_known: None,
                read_lanes: false,
                scatter_together: false,
                overlap_spin: None,
                defer_drafting: true,
                wait_at_full: false,
                round_parts: None,
                layout: [usize::MAX; MOST_DRAFTS],
                draft_cost: DRAFT_COST,
                history: Vec::new(),
                copy_drafts: Some(COPY_DRAFTS),
                copy_brake: true,
                copy_tally: (0, 0, 0),
                drafts_seen: (0, 0),
                certainty: false,
                certainties: Vec::new(),
                snap_pool: Vec::new(),
                draft_window: DRAFT_WINDOW,
                split_join: true,
                by_owners: true,
                gating: true,
                flight: [false; MOST_DRAFTS],
                round_flight: None,
                part_times: false,
                part_calls: Vec::new(),
            },
        })
    }

    /// The full attention's positions split among the nodes that read the same key/value head (`AttentionSplit`; before the first layer): from `set_attention_split_from` positions on, each keeps and reads one position
    /// in `of` and computes every head of the group over its own; below, the attention is the whole one, to the bit. Beyond, the same stream up to the order of the float additions, not to the bit; every node of the ring
    /// must be built the same way. The shares pushed afterwards are `share_of_layer_split`'s.
    pub fn split_attention(mut self) -> Result<Self> {
        if !self.node.layers.is_empty() {
            return Err(EngineError::InvalidConfig(
                "the attention is split before the first layer is built",
            ));
        }
        split_attention_config(&self.node.cfg, self.node.me, self.node.nodes)?;
        self.node.attention_split = true;
        Ok(self)
    }

    /// Takes the node's share of the next layer.
    pub fn push_layer(&mut self, weights: &Qwen36Layer) -> Result<()> {
        let node = &self.node;
        let cut = if node.attention_split {
            share_of_layer_split
        } else {
            share_of_layer
        };
        let share = cut(&node.cfg, node.layers.len(), weights, node.me, node.nodes)?;
        self.push_share(&share)
    }

    /// Takes the next layer already cut to this node's share (`share_of_layer`; of a split attention, `share_of_layer_split`).
    pub fn push_share(&mut self, share: &Qwen36Layer) -> Result<()> {
        let node = &mut self.node;
        let index = node.layers.len();
        let layer = if node.attention_split && node.cfg.blocks.get(index) == Some(&Block::Full) {
            Layer::build_split(
                &node.local,
                index,
                share,
                split_attention_config(&node.cfg, node.me, node.nodes)?.1,
            )?
        } else {
            Layer::build(&node.local, index, share)?
        };
        node.layers.push(layer);
        Ok(())
    }

    pub fn finish(self) -> Result<Qwen36Node> {
        check_len(self.node.cfg.blocks.len(), self.node.layers.len())?;
        Ok(self.node)
    }
}

impl Qwen36Node {
    /// The sizes of the whole model.
    pub fn config(&self) -> &Qwen36Config {
        &self.cfg
    }

    /// This node's place in the ring: (me, nodes).
    pub fn place(&self) -> (usize, usize) {
        (self.me, self.nodes)
    }

    pub fn positions(&self) -> usize {
        self.positions
    }

    /// The first token of this node's rows of the head, and how many.
    pub fn vocab_slice(&self) -> (usize, usize) {
        let len = self.cfg.vocab / self.nodes;
        (self.me * len, len)
    }

    /// Whether this node was built to split the full attention's positions among the nodes of a key/value head.
    pub fn attention_split(&self) -> bool {
        self.attention_split
    }

    /// The context from which a split attention reads each node's own positions (`SPLIT_ATTENTION_AFTER` unless told; 0: from the start).
    pub fn attention_split_from(&self) -> usize {
        self.split_from
    }

    /// Sets that context length: only on an empty sequence, and the same on every node (the nodes exchange their parts' scales from there on).
    pub fn set_attention_split_from(&mut self, positions: usize) -> Result<()> {
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "the length the attention splits from changes only on an empty sequence",
            ));
        }
        if !self.attention_split {
            return Err(EngineError::InvalidConfig(
                "this node was not built to split the attention",
            ));
        }
        self.split_from = positions;
        for layer in self
            .layers
            .iter_mut()
            .chain(self.draft.as_mut().map(|d| &mut d.layer))
        {
            if let Some(split) = layer.split_mut() {
                split.from = positions;
            }
        }
        Ok(())
    }

    /// The threads the projections use (the same bits at any number).
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    /// The threads one query head's attention is shared among over a long context (a node with one query head, as a node of a ring of 16): 0, the default, the node's threads; 1, none. The same bits at any number.
    pub fn set_attention_threads(&mut self, threads: usize) {
        self.attention_threads = threads;
    }

    /// How the full attention keeps its keys and values (`CacheKind`; float32 unless told). Another kind than float32 gives other bits: BF16's quality is inside the project's rule on short texts, the 8-bit one's has
    /// not been measured. Only on an empty sequence (after `reset`), and the same on every node.
    pub fn set_cache_kind(&mut self, kind: CacheKind) -> Result<()> {
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "the attention's cache changes its kind only on an empty sequence",
            ));
        }
        let hd = self.cfg.head_dim;
        for layer in self
            .layers
            .iter_mut()
            .chain(self.draft.as_mut().map(|d| &mut d.layer))
        {
            if let Mixer::Full {
                keys,
                values,
                split,
                ..
            } = &mut layer.mixer
            {
                for kept in [keys, values].into_iter().chain(
                    split
                        .iter_mut()
                        .flat_map(|split| [&mut split.keys, &mut split.values]),
                ) {
                    *kept = Kept::empty(kind, hd);
                }
            }
        }
        Ok(())
    }

    /// Lets a split attention leave out, of each head over a node's own positions, its smallest weights that together are at most `share` of the head's weight there; the values of positions no head keeps are not
    /// read (0, the default: nothing is left out). Other bits; its effect on quality has not been measured. Only on a split attention and an empty sequence, and the same on every node.
    pub fn set_attention_skip(&mut self, share: f32) -> Result<()> {
        if !self.attention_split {
            return Err(EngineError::InvalidConfig(
                "only a split attention leaves weights out",
            ));
        }
        if !(0. ..1.).contains(&share) {
            return Err(EngineError::InvalidConfig(
                "the share left out is from 0 to under 1",
            ));
        }
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "what the attention leaves out changes only on an empty sequence",
            ));
        }
        for layer in self
            .layers
            .iter_mut()
            .chain(self.draft.as_mut().map(|d| &mut d.layer))
        {
            if let Some(split) = layer.split_mut() {
                split.skip = share;
            }
        }
        Ok(())
    }

    /// What a split attention left out since the sequence began, over its layers.
    pub fn attention_tally(&self) -> AttentionTally {
        let mut all = AttentionTally::default();
        self.layers
            .iter()
            .filter_map(Layer::split)
            .for_each(|split| all.add(&split.tally));
        all
    }

    /// Reading the next weights ahead during the exchanges (on by default; the stream is the same bits either way).
    pub fn set_read_ahead(&mut self, on: bool) {
        self.read_ahead = on;
    }

    /// Reads a long pass in `parts` parts (1, the default: not; at most 8): each part's exchange runs, in a thread of its own, while the next part computes, so a pass takes about the longer of its computing and its
    /// exchanging instead of their sum. The same bits: the parts go through every layer in their order, and a message is cut between rows, which a block of the 8-bit wire never crosses. A pass shorter than
    /// `parts * 32` rows, one whose parts' messages would be summed otherwise than the whole's, and a ring of one are read whole. Nothing is read ahead meanwhile.
    pub fn set_read_parts(&mut self, parts: usize) {
        self.read_parts = parts.clamp(1, 8);
    }

    /// Whether a long pass read in parts (`set_read_parts`, two or more) is computed by lanes (PERF-329): as many threads as the node computes with, each taking whole parts of its own through every layer, one
    /// thread alone on each matrix, a part's mixer of a layer after the part before it has been through it. The pass is cut in twice as many parts as lanes, so that each lane computes one part while the other's
    /// sum travels; not for a pass that reaches a split's length, nor one whose parts would be summed otherwise than the whole on a rounding wire (it is then read as without lanes). The same bits. Off unless set:
    /// the ring has not measured it. Nodes need not agree on it: each asks its sums in the same order either way, but their parts must be the same, so set it the same on every node.
    pub fn set_read_lanes(&mut self, on: bool) {
        self.read_lanes = on;
    }

    /// The parts a pass of `rows` is read in: `read_parts` (or twice the lanes, `set_read_lanes`) when the pass is long enough and cutting it changes no bit, else fewer, down to 1.
    fn parts_of<E: Exchange>(&self, rows: usize, link: &E, wire: Wire) -> usize {
        let h = self.cfg.hidden;
        if self.nodes < 2 {
            return 1;
        }
        // on a rounding wire: whole blocks in every row, and the parts' messages summed the way the whole's is (`radix_for`: groups round once a step of four)
        let same = |parts: usize| {
            wire == Wire::F32
                || (h.is_multiple_of(BLOCK)
                    && link.radix_for(message_bytes(rows / parts * h, wire))
                        == link.radix_for(message_bytes(rows * h, wire)))
        };
        if self.read_lanes
            && self.read_parts >= 2
            && self.threads >= 2
            && self.positions + rows <= self.split_from
        {
            let parts = (2 * self.threads).max(self.read_parts);
            if rows / parts >= PART_ROWS && same(parts) {
                return parts;
            }
        }
        let parts = self.read_parts.min(rows / PART_ROWS);
        if parts < 2 {
            return 1;
        }
        if same(parts) { parts } else { 1 }
    }

    /// The layers over `stream` (the rows of the sequence from `positions`) in `parts` parts: for every stage (a layer's mixer, then its experts) each part computes and hands its partial sum to the thread that does
    /// the exchanges, after taking back the sum of its stage before. The sums are asked for and come back in one order, the same on every node.
    /// `between`: per row but the last, every linear layer's history and state as the row leaves them (before the next row's), to go back to.
    /// `users`: the rows are of different conversations, one each (as many parts as rows): row `p` is the next of `users[p]`, whose state each layer works on and whose positions it counts from.
    #[allow(clippy::too_many_arguments)]
    fn layers_in_parts<E: Exchange>(
        &mut self,
        stream: &mut [f32],
        parts: usize,
        link: &mut E,
        wire: Wire,
        mut between: Option<&mut Vec<Vec<Snap>>>,
        flight: bool,
        mut users: Option<&mut [&mut Qwen36Sequence]>,
        of_row: &[usize],
    ) -> Result<()> {
        let h = self.cfg.hidden;
        let rows = stream.len() / h;
        // with `users`: whose row `r` is (`of_row`, or `users[r]`'s where it says nothing), and how many rows of the same conversation come before it
        let who = |r: usize| of_row.get(r).copied().unwrap_or(r);
        let behind: Vec<usize> = if users.is_some() {
            (0..rows)
                .map(|r| (0..r).filter(|&q| who(q) == who(r)).count())
                .collect()
        } else {
            Vec::new()
        };
        // several rows of one conversation go a part each (each grows its state), and no lanes (they would take them at once)
        let one_each = (0..rows).all(|r| who(r) == r);
        if users.is_some() && !one_each && parts != rows {
            return Err(EngineError::InvalidConfig(
                "rows of one conversation go a part each",
            ));
        }
        let (each, over) = (rows / parts, rows % parts);
        let bounds: Vec<(usize, usize)> = (0..parts)
            .map(|p| {
                let from = p * each + p.min(over);
                (from, from + each + usize::from(p < over))
            })
            .collect();
        let (me, nodes, first, threads) = (self.me, self.nodes, self.positions, self.threads);
        let attention_threads = if self.attention_threads == 0 {
            threads
        } else {
            self.attention_threads
        };
        // short messages of parts (a guess's rows) may be in flight together: the waits of their sums overlap (`overlapped`)
        let bytes = message_bytes(each * h, wire);
        // what a split attention computes at once, part by part: a part's rows, or one row of a conversation (rows of different conversations may share a part): (the rows, the position of the first)
        let units: Vec<Vec<(usize, usize, usize)>> = bounds
            .iter()
            .map(|&(from, to)| match users.as_deref() {
                Some(users) => (from..to)
                    .map(|r| (r, r + 1, users[who(r)].positions + behind[r]))
                    .collect(),
                None => vec![(from, to, first + from)],
            })
            .collect();
        // the units that reach beyond the split's length have a table to sum in every split layer
        let beyond = units
            .iter()
            .flatten()
            .filter(|&&(from, to, start)| start + (to - from) > self.split_from)
            .count();
        let splits: Vec<Option<usize>> = self
            .layers
            .iter()
            .map(|layer| {
                layer
                    .split()
                    .map(|split| split.of.of)
                    .filter(|_| beyond > 0)
            })
            .collect();
        // parts of several conversations' rows may have their sums scattered (`set_scatter_together`): in flight together where every part's sum can be cut among the nodes and none reaches a split's length (PERF-322),
        // else, parts of two rows or more, one after the other in the thread of the exchanges (one sum at a time, a row's alone would only wait longer)
        let scatter = self.scatter_together && users.is_some() && packs(wire);
        let shares = scatter
            && parts > 1
            && beyond == 0
            && bounds.iter().all(|&(from, to)| {
                scatter_applies(nodes, (to - from) * h)
                    && link.radix_for(message_bytes((to - from) * h, wire)) == 4
            });
        let one_by_one = scatter && !shares && each >= 2;
        // beyond a split's length too since PERF-332: the tables travel with the partials (`sum_overlapped_among`), where the link has them in flight as well
        let tables = splits
            .iter()
            .flatten()
            .all(|&of| of.is_power_of_two() && of >= 2);
        let together = !shares
            && !one_by_one
            && flight
            && over == 0
            && parts > 1
            && nodes > 1
            && link.overlaps(bytes)
            && tables;
        // what the thread of the exchanges does with the messages, in the order they come: a split attention's mixer stage sends its parts' tables first (summed among the group), then their partials
        let jobs: Vec<Option<usize>> = (0..2 * splits.len())
            .flat_map(|stage| {
                let table = splits[stage / 2].filter(|_| stage % 2 == 0);
                table
                    .into_iter()
                    .flat_map(|of| vec![Some(of); beyond])
                    .chain(vec![None; parts])
            })
            .collect();
        let radix = link.radix_for(bytes);
        let waiting = self
            .overlap_spin
            .map_or_else(Waiting::default, |micros| Waiting {
                spin: Duration::from_micros(micros),
                ..Waiting::default()
            });
        let wait_at_full = self.wait_at_full;
        // rows of several conversations may be computed by lanes, a thread each with whole conversations of its own (`set_lanes`): only where nothing reaches a split's length (no table to sum, and each layer works
        // on each conversation's own state without moving it into the node)
        let conversations = users.as_deref().map_or(0, |users| users.len());
        let lanes = if self.lanes
            && users.is_some()
            && parts >= 2
            && threads >= 2
            && beyond == 0
            && !self.part_times
        {
            threads.min(if one_each { parts } else { conversations })
        } else {
            1
        };
        // a long pass of the node's own sequence by lanes (`set_read_lanes`): each lane needs two parts, one to compute while the other's sum travels
        let reading = if self.read_lanes
            && users.is_none()
            && between.is_none()
            && parts >= 4
            && threads >= 2
            && beyond == 0
            && !self.part_times
        {
            threads.min(parts / 2)
        } else {
            1
        };
        let lanes = lanes.max(reading);
        // by lanes of conversations: whose lane each conversation is, and each part's. One row a conversation: the parts in turn, as they always went (PERF-320); several rows of one (drafts): the conversations
        // with the most rows first, each to the lane with the fewest so far
        let lane_of: Vec<usize> = if lanes <= 1 || users.is_none() {
            Vec::new()
        } else if one_each {
            let mut of = vec![0; conversations];
            for (p, &(from, to)) in bounds.iter().enumerate() {
                of[from..to].iter_mut().for_each(|lane| *lane = p % lanes);
            }
            of
        } else {
            let held: Vec<usize> = (0..conversations)
                .map(|u| (0..rows).filter(|&r| who(r) == u).count())
                .collect();
            let mut order: Vec<usize> = (0..conversations).collect();
            order.sort_by_key(|&u| std::cmp::Reverse(held[u]));
            let (mut of, mut load) = (vec![0; conversations], vec![0_usize; lanes]);
            for u in order {
                let lane = (0..lanes)
                    .min_by_key(|&l| load[l])
                    .expect("two lanes or more");
                (of[u], load[lane]) = (lane, load[lane] + held[u]);
            }
            of
        };
        let lane_of_part: Vec<usize> = if lane_of.is_empty() {
            Vec::new()
        } else {
            bounds.iter().map(|&(from, _)| lane_of[who(from)]).collect()
        };
        // by lanes each takes a run of the parts, and the sums of a lane's stage are asked for together with the stage before of the lane after it: lane `l` goes `l` stages behind the first, so that a layer's mixer
        // has been through a lane's parts before the next lane comes to it, and no lane waits for another's layer
        let order: Option<Arc<[usize]>> = if reading > 1 {
            let stages = 2 * self.layers.len();
            Some(
                (0..stages + reading - 1)
                    .flat_map(|tick| {
                        (0..reading)
                            .filter(move |&l| tick >= l && tick - l < stages)
                            .flat_map(move |l| {
                                std::iter::repeat_n(l, lane_parts(parts, reading, l).len())
                            })
                    })
                    .collect::<Vec<_>>()
                    .into(),
            )
        } else {
            // every stage's sums in the parts' order, each from its part's lane
            (!lane_of_part.is_empty()).then(|| {
                (0..2 * self.layers.len())
                    .flat_map(|_| lane_of_part.iter().copied())
                    .collect::<Vec<_>>()
                    .into()
            })
        };
        // what the thread of the exchanges spends in the sums (nanoseconds) and how many it makes
        let (summing, summed_count) = (AtomicU64::new(0), AtomicU64::new(0));
        let (summing_at, count_at) = (&summing, &summed_count);
        let (local, layers, times) = (&self.local, &mut self.layers, &mut self.times);
        let (timing, part_calls, pool) =
            (self.part_times, &mut self.part_calls, &mut self.snap_pool);
        let outcome = std::thread::scope(|scope| {
            let (mut asks, asked): (Vec<_>, Vec<_>) = (0..lanes)
                .map(|_| std::sync::mpsc::channel::<Vec<f32>>())
                .unzip();
            let (answer, mut answers): (Vec<_>, Vec<_>) = (0..lanes)
                .map(|_| std::sync::mpsc::channel::<Result<Vec<f32>>>())
                .unzip();
            // the thread of the exchanges takes the sums, and gives them back, in the one order of every stage's parts, whichever lane asked
            let (mut asked, mut answer) = match &order {
                Some(order) => (
                    InTurn::ordered(asked, order.clone()),
                    InTurn::ordered(answer, order.clone()),
                ),
                None => (InTurn::new(asked, parts), InTurn::new(answer, parts)),
            };
            scope.spawn(move || {
                crate::cores::apply(crate::cores::EXCHANGE);
                let counted = |began: Instant| {
                    summing_at.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
                    count_at.fetch_add(1, Relaxed);
                };
                if shares {
                    let began = Instant::now();
                    sum_shares_overlapped(me, nodes, wire, waiting, link, asked, answer);
                    crate::cores::note(crate::cores::EXCHANGE, began);
                    counted(began);
                    return;
                }
                if together {
                    let began = Instant::now();
                    sum_overlapped_among(
                        me,
                        nodes,
                        wire,
                        radix,
                        waiting,
                        link,
                        asked,
                        answer,
                        |k| jobs.get(k).copied().flatten(),
                    );
                    crate::cores::note(crate::cores::EXCHANGE, began);
                    counted(began);
                    return;
                }
                for job in jobs {
                    let Ok(mut partial) = next_asked(&mut asked) else {
                        break;
                    };
                    let began = Instant::now();
                    let done = match job {
                        Some(of) => sum_among(me, of, &mut partial, link),
                        // two rows or more, on the links of the groups of four
                        None if one_by_one
                            && partial.len() >= 2 * h
                            && scatter_applies(nodes, partial.len())
                            && link.radix_for(message_bytes(partial.len(), wire)) == 4 =>
                        {
                            sum_scattered(me, nodes, &mut partial, link, wire)
                        }
                        None => butterfly_sum_wire(me, nodes, &mut partial, link, wire),
                    };
                    crate::cores::note(crate::cores::EXCHANGE, began);
                    counted(began);
                    let summed = done.map(|()| partial);
                    let failed = summed.is_err();
                    if !answer.give(summed) || failed {
                        break;
                    }
                }
            });
            if reading > 1 {
                let apart: Vec<ReadLayer> = layers.iter_mut().map(ReadLayer::of).collect();
                let mut rest_stream: &mut [f32] = stream;
                let mut theirs: Vec<Vec<(usize, usize, &mut [f32])>> =
                    (0..lanes).map(|_| Vec::new()).collect();
                for (p, &(from, to)) in bounds.iter().enumerate() {
                    let (own, after) =
                        std::mem::take(&mut rest_stream).split_at_mut((to - from) * h);
                    rest_stream = after;
                    let lane = (0..lanes)
                        .find(|&l| lane_parts(parts, lanes, l).contains(&p))
                        .expect("a lane of every part");
                    theirs[lane].push((p, first + from, own));
                }
                let aborted = std::sync::atomic::AtomicBool::new(false);
                let (apart, aborted): (&[ReadLayer], &std::sync::atomic::AtomicBool) =
                    (&apart, &aborted);
                // the lanes in a scope of their own, within what they borrow
                let done = std::thread::scope(|lanes_scope| {
                    let mut theirs = theirs
                        .into_iter()
                        .zip(asks.drain(..).zip(answers.drain(..)));
                    let (first_parts, (first_ask, first_answered)) = theirs.next().expect("a lane");
                    let others: Vec<_> = theirs
                        .enumerate()
                        .map(|(at, (mine, (ask, answered)))| {
                            lanes_scope.spawn(move || {
                                crate::cores::apply(at + 1);
                                run_read_lane(apart, local, mine, aborted, ask, answered)
                            })
                        })
                        .collect();
                    let mut done = vec![run_read_lane(
                        apart,
                        local,
                        first_parts,
                        aborted,
                        first_ask,
                        first_answered,
                    )];
                    done.extend(others.into_iter().map(|lane| {
                        lane.join()
                            .unwrap_or(Err(EngineError::InvalidConfig("a lane of a pass panicked")))
                    }));
                    done
                });
                for lane in done {
                    let lane = lane?;
                    times.mixer += lane.mixer / lanes as u32;
                    times.experts += lane.experts / lanes as u32;
                    times.exchange += lane.exchange / lanes as u32;
                }
                return Ok(());
            }
            if lanes > 1 {
                let shared: &[Layer] = layers;
                let mut rest_stream: &mut [f32] = stream;
                // each lane's conversations, and where among them each conversation is
                let mut theirs: Vec<Vec<&mut Qwen36Sequence>> =
                    (0..lanes).map(|_| Vec::new()).collect();
                let mut at = vec![0; conversations];
                for (u, held) in users
                    .take()
                    .expect("rows of conversations")
                    .iter_mut()
                    .enumerate()
                {
                    (at[u], theirs[lane_of[u]]) = (
                        theirs[lane_of[u]].len(),
                        std::mem::take(&mut theirs[lane_of[u]]),
                    );
                    theirs[lane_of[u]].push(&mut **held);
                }
                // where what the linear layers hold after a row is kept: for a row followed by another of its conversation
                let mut keeps: Vec<Option<&mut Vec<Snap>>> = match between.as_deref_mut() {
                    Some(between) => between
                        .iter_mut()
                        .enumerate()
                        .map(|(r, kept)| (of_row.get(r + 1) == Some(&who(r))).then_some(kept))
                        .collect(),
                    None => Vec::new(),
                };
                keeps.resize_with(rows, || None);
                let mut work: Vec<Vec<LanePart>> = (0..lanes).map(|_| Vec::new()).collect();
                for (p, &(from, to)) in bounds.iter().enumerate() {
                    let (own, after) =
                        std::mem::take(&mut rest_stream).split_at_mut((to - from) * h);
                    rest_stream = after;
                    let keep = if to - from == 1 {
                        keeps[from].take()
                    } else {
                        None
                    };
                    work[lane_of_part[p]].push(LanePart {
                        stream: own,
                        whose: (from..to).map(|r| at[who(r)]).collect(),
                        units: units[p].clone(),
                        keep,
                    });
                }
                // the copies' buffers: the node's pool shared among the lanes, each of them buffers of every size, so that no lane makes new ones while another keeps its own idle (the pool grew with every pass)
                let mut spare = std::mem::take(pool);
                spare.sort_by_key(Vec::capacity);
                let mut pools: Vec<Vec<Vec<f32>>> = (0..lanes).map(|_| Vec::new()).collect();
                spare
                    .into_iter()
                    .enumerate()
                    .for_each(|(i, buffer)| pools[i % lanes].push(buffer));
                let done = std::thread::scope(|lanes_scope| {
                    let mut each = theirs
                        .into_iter()
                        .zip(work)
                        .zip(pools.iter_mut())
                        .zip(asks.drain(..).zip(answers.drain(..)));
                    let (((first_held, first_work), first_pool), (first_ask, first_answered)) =
                        each.next().expect("a lane");
                    let others: Vec<_> = each
                        .enumerate()
                        .map(|(at, (((held, work), pool), (ask, answered)))| {
                            lanes_scope.spawn(move || {
                                crate::cores::apply(at + 1);
                                run_lane(shared, local, held, work, pool, ask, answered)
                            })
                        })
                        .collect();
                    let mut done = vec![run_lane(
                        shared,
                        local,
                        first_held,
                        first_work,
                        first_pool,
                        first_ask,
                        first_answered,
                    )];
                    done.extend(others.into_iter().map(|lane| {
                        lane.join()
                            .unwrap_or(Err(EngineError::InvalidConfig("a lane of a pass panicked")))
                    }));
                    done
                });
                pools.into_iter().for_each(|spare| pool.extend(spare));
                // the lanes ran side by side: their times are averaged, so that they add up to the pass as one thread's would
                for lane in done {
                    let lane = lane?;
                    times.mixer += lane.mixer / lanes as u32;
                    times.experts += lane.experts / lanes as u32;
                    times.exchange += lane.exchange / lanes as u32;
                }
                return Ok(());
            }
            let (ask, answered) = (asks.pop().expect("a lane"), answers.pop().expect("a lane"));
            // why the thread of the exchanges ended
            let gone =
                || {
                    answered.try_iter().find_map(|sum| sum.err()).unwrap_or(
                        EngineError::InvalidConfig("the thread of the exchanges is gone"),
                    )
                };
            // adds the oldest sum asked for to the stream of its part
            let add = |stream: &mut [f32], times: &mut Qwen36Times| -> Result<()> {
                let t = Instant::now();
                let summed = receive(&answered).map_err(|_| {
                    EngineError::InvalidConfig("the thread of the exchanges is gone")
                })??;
                times.exchange += t.elapsed();
                for (s, x) in stream.iter_mut().zip(&summed) {
                    *s += x;
                }
                Ok(())
            };
            for stage in 0..2 * layers.len() {
                let layer = &mut layers[stage / 2];
                if stage % 2 == 0
                    && (splits[stage / 2].is_some() || (wait_at_full && layer.split().is_some()))
                {
                    // every part reads its attention and asks for the tables' sums, then every part finishes with them
                    let mut halves = Vec::with_capacity(bounds.len());
                    for (&(from, to), units) in bounds.iter().zip(&units) {
                        if stage > 0 {
                            add(&mut stream[from * h..to * h], times)?;
                        }
                        let mut of_part = Vec::with_capacity(units.len());
                        for &(a, b, start) in units {
                            let t = Instant::now();
                            let x = norm_rows(&stream[a * h..b * h], &layer.norm, local.eps, h);
                            let half = of_user(&mut users, who(a), stage / 2, layer, |layer| {
                                layer.attend_own(
                                    local,
                                    &x,
                                    b - a,
                                    start,
                                    threads,
                                    attention_threads,
                                )
                            });
                            let mut half = half?;
                            times.mixer += t.elapsed();
                            if half.rows > 0 && ask.send(std::mem::take(&mut half.table)).is_err() {
                                return Err(gone());
                            }
                            of_part.push((a, half));
                        }
                        halves.push(of_part);
                    }
                    for of_part in halves {
                        let mut mixed = Vec::new();
                        for (a, mut half) in of_part {
                            if half.rows > 0 {
                                let t = Instant::now();
                                half.table = receive(&answered).map_err(|_| {
                                    EngineError::InvalidConfig(
                                        "the thread of the exchanges is gone",
                                    )
                                })??;
                                times.exchange += t.elapsed();
                            }
                            let t = Instant::now();
                            let one = of_user(&mut users, who(a), stage / 2, layer, |layer| {
                                layer.finish_attention(local, half, threads)
                            })?;
                            times.mixer += t.elapsed();
                            if mixed.is_empty() {
                                mixed = one;
                            } else {
                                mixed.extend_from_slice(&one);
                            }
                        }
                        if ask.send(mixed).is_err() {
                            return Err(gone());
                        }
                    }
                    continue;
                }
                for (p, &(from, to)) in bounds.iter().enumerate() {
                    let own = &mut stream[from * h..to * h];
                    if stage > 0 {
                        add(own, times)?;
                    }
                    let t = Instant::now();
                    let partial = if stage % 2 == 0 && layer.split().is_some() {
                        // a split attention none of whose rows reaches its length has no table to sum: each part goes through both halves and asks for its sum at once, instead of every part waiting for
                        // every part's sum of the stage before (PERF-315)
                        let x = norm_rows(own, &layer.norm, local.eps, h);
                        let mixed = match users.as_deref_mut() {
                            // rows of several conversations in the part: the layer's matrices on all of them together (PERF-316)
                            Some(users) if to - from > 1 => layer.mix_users_full(
                                local,
                                &x,
                                caches_of(
                                    users[from..to].iter_mut().map(|held| &mut **held),
                                    stage / 2,
                                    &units[p],
                                ),
                                threads,
                            )?,
                            _ => {
                                let mut mixed = Vec::with_capacity(x.len());
                                for &(a, b, start) in &units[p] {
                                    let rows = &x[(a - from) * h..(b - from) * h];
                                    let half =
                                        of_user(&mut users, who(a), stage / 2, layer, |layer| {
                                            layer.attend_own(
                                                local,
                                                rows,
                                                b - a,
                                                start,
                                                threads,
                                                attention_threads,
                                            )
                                        })?;
                                    mixed.extend(of_user(
                                        &mut users,
                                        who(a),
                                        stage / 2,
                                        layer,
                                        |layer| layer.finish_attention(local, half, threads),
                                    )?);
                                }
                                mixed
                            }
                        };
                        let took = t.elapsed();
                        times.mixer += took;
                        if timing {
                            record_call(part_calls, p.min(WHOLE_SLOT - 1), false, took);
                        }
                        mixed
                    } else if stage % 2 == 0 {
                        let x = norm_rows(own, &layer.norm, local.eps, h);
                        let keep = between.as_deref_mut().map_or(&mut [][..], |between| {
                            let last = between.len();
                            &mut between[from.min(last)..to.min(last)]
                        });
                        let mixed = match users.as_deref_mut() {
                            None => layer.mix_keeping(
                                local,
                                &x,
                                to - from,
                                first + from,
                                threads,
                                attention_threads,
                                keep,
                                pool,
                            )?,
                            // rows of different conversations in a part: a linear layer's matrices on all of them together
                            Some(users) if to - from > 1 && layer.is_linear() => {
                                let states = users[from..to]
                                    .iter_mut()
                                    .map(|held| match &mut held.layers[stage / 2] {
                                        SequenceLayer::Linear { history, state } => {
                                            (history, state)
                                        }
                                        SequenceLayer::Full { .. } => {
                                            unreachable!("a linear layer's state fits it")
                                        }
                                    })
                                    .collect();
                                layer.mix_users(local, &x, states, threads, pool)?
                            }
                            // a full attention of several conversations' rows: its matrices on all of them together, each reading its own cache (PERF-316)
                            Some(users) if to - from > 1 => layer.mix_users_full(
                                local,
                                &x,
                                caches_of(
                                    users[from..to].iter_mut().map(|held| &mut **held),
                                    stage / 2,
                                    &units[p],
                                ),
                                threads,
                            )?,
                            Some(_) => {
                                let mut mixed = Vec::with_capacity(x.len());
                                for r in from..to {
                                    let row = &x[(r - from) * h..(r - from + 1) * h];
                                    let position = units[p][r - from].2;
                                    // a row followed by another of its conversation may be gone back to: what it leaves is kept
                                    let after = if of_row.get(r + 1) == Some(&who(r)) {
                                        keep.get_mut(r - from..r - from + 1)
                                    } else {
                                        None
                                    };
                                    let after = after.unwrap_or_default();
                                    mixed.extend(of_user(
                                        &mut users,
                                        who(r),
                                        stage / 2,
                                        layer,
                                        |layer| {
                                            layer.mix_keeping(
                                                local,
                                                row,
                                                1,
                                                position,
                                                threads,
                                                attention_threads,
                                                after,
                                                pool,
                                            )
                                        },
                                    )?);
                                }
                                mixed
                            }
                        };
                        let took = t.elapsed();
                        times.mixer += took;
                        if timing {
                            record_call(part_calls, p.min(WHOLE_SLOT - 1), false, took);
                        }
                        mixed
                    } else {
                        let x = norm_rows(own, &layer.experts_norm, local.eps, h);
                        let (partial, _, _) =
                            layer.experts_partial(local, &x, to - from, threads)?;
                        let took = t.elapsed();
                        times.experts += took;
                        if timing {
                            record_call(part_calls, p.min(WHOLE_SLOT - 1), true, took);
                        }
                        partial
                    };
                    if ask.send(partial).is_err() {
                        return Err(gone());
                    }
                }
            }
            for &(from, to) in &bounds {
                add(&mut stream[from * h..to * h], times)?;
            }
            drop(ask);
            Ok(())
        });
        self.times.summing += Duration::from_nanos(summing.into_inner());
        self.times.sums += summed_count.into_inner();
        outcome
    }

    /// The embedding rows of `ids`, the same on every node: a node that holds only its rows of the table sends them and the others add zeros.
    fn embedded<E: Exchange>(&self, ids: &[u32], link: &mut E) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let held = self.embed.len() / h;
        let mut stream = vec![0_f32; ids.len() * h];
        for (out, &t) in stream.chunks_exact_mut(h).zip(ids) {
            // the rows this node holds: the others stay zero and are filled by the sum
            if let Some(at) = (t as usize)
                .checked_sub(self.embed_first)
                .filter(|&at| at < held)
            {
                for (o, &w) in out.iter_mut().zip(&self.embed[at * h..(at + 1) * h]) {
                    *o = widen(w);
                }
            }
        }
        if held < self.cfg.vocab {
            butterfly_sum(self.me, self.nodes, &mut stream, link)?;
        }
        Ok(stream)
    }

    /// The times of the passes since the last call.
    pub fn take_times(&mut self) -> Qwen36Times {
        std::mem::take(&mut self.times)
    }

    /// This node keeping only its rows of the embedding table (a sixteenth on sixteen nodes): at every pass the node that has a token's row sends it to the others, one more exchange of `rows * hidden` 4-byte values, and
    /// the stream is the same bits.
    pub fn split_embedding(mut self) -> Self {
        let (first, len) = self.vocab_slice();
        let h = self.cfg.hidden;
        if self.embed.len() == len * h {
            return self;
        }
        self.embed = Arc::from(&self.embed[first * h..(first + len) * h]);
        self.embed_first = first;
        self
    }

    /// The bytes of the embedding table this node holds.
    pub fn embedding_bytes(&self) -> usize {
        self.embed.len() * 2
    }

    /// The bytes of this node's weights in each layer (the embedding table and the head's rows apart).
    pub fn layer_bytes(&self) -> Vec<usize> {
        self.layers.iter().map(Layer::weight_bytes).collect()
    }

    /// This node with the parts asked for on the integer kernel (an approximation: its quality on this model has not been measured).
    pub fn with_integer_stack(mut self, parts: crate::hybrid_owner::IntParts) -> Result<Self> {
        let local = self.local.clone();
        for layer in &mut self.layers {
            layer.convert_to_integers(&local, parts)?;
        }
        if let Some(draft) = &mut self.draft {
            draft
                .layer
                .convert_to_integers(&draft_config(&local), parts)?;
        }
        Ok(self)
    }

    /// Further parts at 7 bits, each its own quality question: this node's rows of the head, the router, the experts' down projections.
    pub fn with_more_integers(mut self, head: bool, router: bool, down: bool) -> Result<Self> {
        let local = self.local.clone();
        for layer in &mut self.layers {
            layer.more_integers(&local, router, down)?;
        }
        if let Some(draft) = &mut self.draft {
            draft
                .layer
                .more_integers(&draft_config(&local), router, down)?;
        }
        if head {
            let rows = self.vocab_slice().1;
            self.head.convert_to_int(rows, self.cfg.hidden, 7)?;
        }
        Ok(self)
    }

    pub fn reset(&mut self) {
        self.positions = 0;
        self.layers.iter_mut().for_each(Layer::reset);
        if let Some(draft) = &mut self.draft {
            draft.reset();
        }
        let choice = self.writing.choice;
        self.writing = Writing::new();
        self.writing.choice = choice;
        self.history.clear();
    }

    /// How the sequence at work chooses its next tokens from now on (`crate::choice`; greedy unless set): a setting of the request, kept through going back and starting over. The same on every node.
    pub fn set_choice(&mut self, choice: Choice) {
        self.writing.choice = choice;
    }

    /// How the sequence at work chooses its next tokens.
    pub fn choice(&self) -> Choice {
        self.writing.choice
    }

    /// The choices of the rows of a pass of the sequence at work that began after `start` positions: row `r` chooses the token at position `start + r + 1`.
    fn row_choices(&self, start: usize, rows: usize) -> Vec<RowChoice> {
        let choice = self.writing.choice;
        (0..rows)
            .map(|r| RowChoice {
                choice,
                position: (start + r + 1) as u64,
            })
            .collect()
    }

    /// Takes this node's share of the model's draft head from the whole head's weights (`load_qwen36_mtp`), as the node's layers are: split where the attention is, on the integer kernel only if `with_integer_stack`
    /// comes after. Only on an empty sequence.
    pub fn add_draft_head(&mut self, w: &Qwen36MtpWeights) -> Result<()> {
        let share = if self.attention_split {
            share_of_draft_head_split(&self.cfg, w, self.me, self.nodes)?
        } else {
            share_of_draft_head(&self.cfg, w, self.me, self.nodes)?
        };
        self.add_draft_share(&share)
    }

    /// `add_draft_head` from a share already cut to this node (`share_of_draft_head`; of a split attention, `share_of_draft_head_split`): what a node's file holds.
    pub fn add_draft_share(&mut self, share: &Qwen36MtpWeights) -> Result<()> {
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "the draft head is added to an empty sequence",
            ));
        }
        let cfg = draft_config(&self.local);
        let head = if self.attention_split {
            let split = split_attention_config(&self.cfg, self.me, self.nodes)?.1;
            DraftHead::with_layer(
                &cfg,
                share,
                Layer::build_split(&cfg, 0, &share.layer, split)?,
            )?
        } else {
            DraftHead::build(&self.local, share)?
        };
        let mut head = head;
        // this node's sixteenth of the input matrix's output units (rows of the matrix), for the rows read many at a time (`SPLIT_JOIN_ROWS`)
        let (h, nodes) = (self.cfg.hidden, self.nodes);
        if nodes > 1 && h % nodes == 0 {
            let width = h / nodes;
            let first_unit = self.me * width;
            head.join_part = Some((
                first_unit,
                Matrix::Words(
                    share.join[first_unit * 2 * h..(first_unit + width) * 2 * h]
                        .to_vec()
                        .into(),
                ),
            ));
        }
        self.draft = Some(Box::new(head));
        self.writing = Writing::new();
        // its cache as the layers' are, and split from where theirs is
        let kind = self.layers.iter().find_map(|layer| match &layer.mixer {
            Mixer::Full { keys, .. } => Some(keys.kind()),
            Mixer::Linear { .. } => None,
        });
        let (from, hd) = (self.split_from, self.cfg.head_dim);
        if let Some(draft) = &mut self.draft {
            if let (
                Some(kind),
                Mixer::Full {
                    keys,
                    values,
                    split,
                    ..
                },
            ) = (kind, &mut draft.layer.mixer)
            {
                for kept in [keys, values].into_iter().chain(
                    split
                        .iter_mut()
                        .flat_map(|split| [&mut split.keys, &mut split.values]),
                ) {
                    *kept = Kept::empty(kind, hd);
                }
            }
            if let Some(split) = draft.layer.split_mut() {
                split.from = from;
            }
        }
        Ok(())
    }

    pub fn has_draft_head(&self) -> bool {
        self.draft.is_some()
    }

    /// Whether the node writes with the draft head, when it has one (on unless turned off): the same on every node, and only on an empty sequence. Off, the head reads nothing and costs only its memory.
    pub fn set_drafting(&mut self, on: bool) -> Result<()> {
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "drafting is turned on or off on an empty sequence",
            ));
        }
        self.drafting = on;
        Ok(())
    }

    /// For measurements: every `draft_round` drafts this many tokens (at most `MOST_DRAFTS`) instead of the number its recent drafts make worth it; `None`: the ring chooses. The same on every node.
    #[doc(hidden)]
    pub fn set_forced_drafts(&mut self, drafts: Option<usize>) {
        self.forced_drafts = drafts;
    }

    /// For measurements: the rows of every round with drafts or a guess are read in at most `parts` parts, or, with `None`, as the node chooses (the same tokens and state; the same on every node).
    #[doc(hidden)]
    pub fn set_round_parts(&mut self, parts: Option<usize>) {
        self.round_parts = parts.map(|p| p.max(1));
    }

    /// The parts the rows of a round are read in: what `time_rounds` chose for as many rows, a part a row without it (the parts overlap computing with the other parts' sums; in one, a message of every sum carries all
    /// the rows and nothing overlaps: which is faster depends on the network, PERF-285, PERF-289). One a row also where a message of several rows would be summed another way than a lone row's (other bits).
    fn parts_of_round<E: Exchange>(&self, rows: usize, link: &E, wire: Wire) -> usize {
        let h = self.cfg.hidden;
        let same = wire == Wire::F32
            || (h.is_multiple_of(BLOCK)
                && link.radix_for(message_bytes(rows * h, wire))
                    == link.radix_for(message_bytes(h, wire)));
        // a round of more rows than the head ever drafts (copies, `set_copy_drafts`) goes a part a row: the ring timed none of its length
        let chosen = if rows > MOST_DRAFTS + 1 {
            rows
        } else {
            self.layout[rows.saturating_sub(2).min(MOST_DRAFTS - 1)]
        };
        let wanted = self.round_parts.unwrap_or(chosen);
        if same { wanted.min(rows).max(1) } else { rows }
    }

    /// Whether the sums of a round's rows go in flight together: what `time_rounds` chose for as many rows, or what `set_round_flight` says.
    fn flight_of_round(&self, rows: usize) -> bool {
        self.round_flight
            .unwrap_or(self.flight[rows.saturating_sub(2).min(MOST_DRAFTS - 1)])
    }

    /// For measurements: the sums of the rows of every round are always in flight together (`Some(true)`), never (`Some(false)`) or as the node chose (`None`): the same tokens and state, the same on every node. The link
    /// must allow it (`Exchange::overlaps`) and the rows go a part a row.
    #[doc(hidden)]
    pub fn set_round_flight(&mut self, flight: Option<bool>) {
        self.round_flight = flight;
    }

    /// Whether the drafts a round verifies are decided by the head's certainty about each (the default) or by how often drafts were right lately (`drafts_for`). A round with forced drafts is neither.
    pub fn set_gating(&mut self, on: bool) {
        self.gating = on;
    }

    /// What the node now takes its rounds' rows apart into (for 1, 2 and 3 drafts) and what it takes a draft to cost.
    pub fn round_choice(&self) -> ([usize; MOST_DRAFTS], f32) {
        (
            std::array::from_fn(|k| self.layout[k].min(k + 2)),
            self.draft_cost,
        )
    }

    /// Whether the node has the sums of the rows of a round with 1, 2 and 3 drafts in flight together.
    pub fn round_flights(&self) -> [bool; MOST_DRAFTS] {
        self.flight
    }

    /// The ring times, on its own network and the wire it will write on, a token alone and rounds of 1, 2 and 3 drafts read in each way (a part a row, a part a row with the sums in flight together where the link
    /// allows it, one message, and two parts for 4 rows), in turn, `rounds` times; of each it takes the time a quarter of the readings stay under (what else the PC does only adds time). For as many drafts it keeps a part
    /// a row unless another way takes a tenth less, then puts the sums in flight if that takes a twentieth less again, and takes a draft to cost what the rounds say (the head's drafting in them). The choice is node 0's,
    /// given to every node, so that all read alike.
    /// Every node calls it at once, on an empty sequence, which it leaves empty. `None` where there is nothing to choose: a ring of one, or no draft head to draft with. No token depends on the choice.
    pub fn time_rounds<E: Exchange>(
        &mut self,
        link: &mut E,
        wire: Wire,
        rounds: usize,
    ) -> Result<Option<RoundTimes>> {
        if self.nodes < 2 || !self.drafts() {
            return Ok(None);
        }
        if self.positions != 0 {
            return Err(EngineError::InvalidConfig(
                "rounds are timed on an empty sequence",
            ));
        }
        let (forced, parts, flighted) = (self.forced_drafts, self.round_parts, self.round_flight);
        let may_fly = link.overlaps(message_bytes(self.cfg.hidden, wire));
        let ways: Vec<(usize, usize, bool)> = (1..=MOST_DRAFTS)
            .flat_map(|k| {
                let mut ways = if k + 1 == 4 {
                    vec![(k, 4, false), (k, 2, false), (k, 1, false)]
                } else {
                    vec![(k, k + 1, false), (k, 1, false)]
                };
                if may_fly {
                    ways.push((k, k + 1, true));
                }
                ways
            })
            .collect();
        let prompt: Vec<u32> = (0..16)
            .map(|i| (i * 7 + 1) % self.cfg.vocab as u32)
            .collect();
        let mut token = self.next_token_after(&prompt, link, wire)?;
        let (mut alone, mut took) = (Vec::new(), vec![Vec::new(); ways.len()]);
        // the first reading warms and does not count
        for round in 0..=rounds.max(1) {
            let started = Instant::now();
            token = self.next_token_after(&[token], link, wire)?;
            if round > 0 {
                alone.push(started.elapsed().as_secs_f32() * 1e3);
            }
            for (way, &(drafts, parts, flight)) in ways.iter().enumerate() {
                (self.forced_drafts, self.round_parts, self.round_flight) =
                    (Some(drafts), Some(parts), Some(flight));
                let started = Instant::now();
                let written = self.draft_round(token, usize::MAX, &[], link, wire)?;
                let elapsed = started.elapsed().as_secs_f32() * 1e3;
                token = match written.and_then(|tokens| tokens.last().copied()) {
                    Some(last) => last,
                    None => return Err(EngineError::InvalidConfig("a timed round did not draft")),
                };
                if round > 0 {
                    took[way].push(elapsed);
                }
            }
        }
        let low = |times: &mut Vec<f32>| {
            times.sort_by(f32::total_cmp);
            times[times.len() / 4]
        };
        let plain = low(&mut alone);
        // for 1, 2 and 3 drafts a part a row (the first of its ways), unless another takes a tenth less
        let mut best = [(0_usize, f32::INFINITY); MOST_DRAFTS];
        let mut rows_ms = [f32::INFINITY; MOST_DRAFTS];
        let mut flying_ms = [f32::INFINITY; MOST_DRAFTS];
        for (&(drafts, parts, flight), times) in ways.iter().zip(&mut took) {
            let (k, ms) = (drafts - 1, low(times));
            if flight {
                flying_ms[k] = ms;
            } else if parts == drafts + 1 {
                (best[k], rows_ms[k]) = ((parts, ms), ms);
            } else if ms < 0.9 * rows_ms[k] && ms < best[k].1 {
                best[k] = (parts, ms);
            }
        }
        // the sums of a part a row in flight together, where that takes a twentieth less than the best way in turn
        let mut flights = [false; MOST_DRAFTS];
        for k in 0..MOST_DRAFTS {
            if flying_ms[k] < 0.95 * best[k].1 {
                (flights[k], best[k]) = (true, (k + 2, flying_ms[k]));
            }
        }
        let mut costs: Vec<f32> = best
            .iter()
            .enumerate()
            .map(|(i, &(_, ms))| {
                ((ms - plain) / ((i + 1) as f32 * plain.max(1e-3))).clamp(0.2, 1.5)
            })
            .collect();
        costs.sort_by(f32::total_cmp);
        let cost = costs[costs.len() / 2];
        // node 0's numbers, the others add zeros
        let mut agreed: Vec<f32> = best
            .iter()
            .map(|b| b.0 as f32)
            .chain(best.iter().map(|b| b.1))
            .chain([plain, cost])
            .chain(flights.iter().map(|&f| f32::from(u8::from(f))))
            .collect();
        if self.me != 0 {
            agreed.fill(0.);
        }
        butterfly_sum(self.me, self.nodes, &mut agreed, link)?;
        let times = RoundTimes {
            parts: std::array::from_fn(|k| agreed[k] as usize),
            round_ms: std::array::from_fn(|k| agreed[MOST_DRAFTS + k]),
            plain_ms: agreed[2 * MOST_DRAFTS],
            draft_cost: agreed[2 * MOST_DRAFTS + 1],
            flight: std::array::from_fn(|k| agreed[2 * MOST_DRAFTS + 2 + k] > 0.5),
        };
        self.reset();
        let _ = self.take_times();
        (self.forced_drafts, self.round_parts, self.round_flight) = (forced, parts, flighted);
        (self.layout, self.draft_cost, self.flight) = (times.parts, times.draft_cost, times.flight);
        Ok(Some(times))
    }

    /// The drafts the last `draft_round` that wrote had the model read.
    pub fn last_drafts(&self) -> usize {
        self.last_drafts
    }

    /// Whether the draft head reads along and drafts.
    pub fn drafts(&self) -> bool {
        self.draft.is_some() && self.drafting
    }

    /// `Some((matching, most))`: in a round of one conversation (`draft_round`) where the last `matching` tokens or more, the token to read included, were seen before in the sequence, at most `most` (at most
    /// `MOST_COPIED`) of the tokens that followed there are drafted, and the draft head makes none: it reads those rows when it next drafts. Of several such places the one that agrees on the most tokens is taken,
    /// the latest of equals. The model reads and checks the drafts as any other: the same tokens and state. Rounds of more than `MOST_DRAFTS` copies only where their rows' sums go in flight (the link holds them,
    /// not `set_round_flight(Some(false))`; no longer than the link takes without an acknowledgement, `Exchange::in_flight`; a ring of one reads them one after the other). `matching` at most `COPY_LOOK_BACK`.
    /// ON by default, `Some(COPY_DRAFTS)` (PERF-345; measured on the ring in PERF-344); `None` turns it off. After a copied round of which fewer than half the drafts were taken no round copies for a while
    /// (`CopyBrake`). Needs the draft head; the same on every node; conversations written together do not copy.
    pub fn set_copy_drafts(&mut self, copy: Option<(usize, usize)>) {
        self.copy_drafts = copy
            .map(|(matching, most)| (matching.clamp(1, COPY_LOOK_BACK), most.min(MOST_COPIED)))
            .filter(|&(_, most)| most > 0);
    }

    /// For measurements: `false` copies after copied rounds that missed as after any other (no `CopyBrake`); the same tokens. The same on every node.
    #[doc(hidden)]
    pub fn set_copy_brake(&mut self, on: bool) {
        self.copy_brake = on;
    }

    /// For tests: the buffers the node keeps for the next rounds' copies of the linear layers' states.
    #[doc(hidden)]
    pub fn pooled_copies(&self) -> usize {
        self.snap_pool.len()
    }

    /// The rounds that copied their drafts since the last call: (rounds, drafts read, drafts taken).
    pub fn take_copy_tally(&mut self) -> (u64, u64, u64) {
        std::mem::take(&mut self.copy_tally)
    }

    /// What the node has read of drafts since it began: (drafts the model read, drafts it took). Rounds of one conversation and of several written together count alike, copied drafts too. The same on every node
    /// (they read the same rounds); for the node's status.
    pub fn drafts_totals(&self) -> (u64, u64) {
        self.drafts_seen
    }

    /// For tests: the tokens the node's sequence has read, as it keeps them to copy drafts from (with a draft head).
    #[doc(hidden)]
    pub fn copy_history(&self) -> &[u32] {
        &self.history
    }

    /// For tests: the draft head reads all it has not, then drafts from the sequence's last position as if `token` followed it, and forgets that row. The same on two nodes that read the same, by whatever rounds.
    #[doc(hidden)]
    pub fn draft_probe<E: Exchange>(
        &mut self,
        token: u32,
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        if !self.writing.next.is_empty() {
            let (next, hidden) = (
                std::mem::take(&mut self.writing.next),
                std::mem::take(&mut self.writing.hidden),
            );
            self.draft_rows(&next, &hidden, link, wire)?;
        }
        let read = self.draft_positions();
        if self.writing.tail.is_empty() || read + 1 != self.positions {
            return Err(EngineError::InvalidConfig(
                "the draft head is not where the sequence is",
            ));
        }
        let tail = self.writing.tail.clone();
        let row = self.draft_rows(&[token], &tail, link, wire)?;
        self.draft_back(read)?;
        Ok(row)
    }

    /// For measurements: keeps the head's certainty about every draft (its share of the softmax over the whole vocabulary) and whether the model took it, from now on (`take_certainties`); the same on every node. It costs
    /// an exponential a logit of the node's share at every draft; the tokens are the same. Turning it on or off forgets what was kept.
    pub fn set_certainty(&mut self, on: bool) {
        self.certainty = on;
        self.certainties.clear();
    }

    /// The drafts judged since the last call, in order: (the draft's place in its round, 0 first, the head's certainty about it, whether the model took it). A draft after one the model did not take is not judged.
    pub fn take_certainties(&mut self) -> Vec<(u8, f32, bool)> {
        std::mem::take(&mut self.certainties)
    }

    /// For measurements: keeps how long every call of a mixer or of the experts took, by the part of the pass it computed (not for the attention split among a group of nodes). Turning it on or off forgets what was kept.
    pub fn set_part_times(&mut self, on: bool) {
        self.part_times = on;
        self.part_calls.clear();
    }

    /// What `set_part_times` kept since the last call, by part and kind; empty slots are left out.
    pub fn take_part_times(&mut self) -> Vec<PartTimes> {
        let calls = std::mem::take(&mut self.part_calls);
        let mut out = Vec::new();
        for (index, mut times) in calls.into_iter().enumerate() {
            if times.is_empty() {
                continue;
            }
            times.sort_unstable();
            let at = |q: f32| times[((times.len() - 1) as f32 * q).round() as usize] as f32;
            out.push(PartTimes {
                part: (index / 2 < WHOLE_SLOT).then_some(index / 2),
                experts: index % 2 == 1,
                calls: times.len(),
                mean: times.iter().map(|&t| t as f32).sum::<f32>() / times.len() as f32,
                p10: at(0.1),
                p50: at(0.5),
                p90: at(0.9),
            });
        }
        out
    }

    /// Whether the draft head's input matrix, for the rows it reads at least `SPLIT_JOIN_ROWS` at a time, is computed in sixteenths among the nodes and put together by one sum of the parts on the exact wire (PERF-300; on
    /// unless turned off: the same bits, and the same on every node). A ring of one computes it whole.
    pub fn set_split_join(&mut self, on: bool) {
        self.split_join = on;
    }

    /// Whether rows whose stream nobody reads (a long read's, waiting for the head) are read, where the head's attention is split, by their owners (PERF-333; on): each node reads its sixteenth of them whole through
    /// the input matrix and projects their keys and values, and only those travel among the group. Beyond the split's length no node needs another's. The same keys and values, bit for bit, as read by every node
    /// from the input matrix's parts summed over the ring; the same on every node.
    pub fn set_catch_up_by_owners(&mut self, on: bool) {
        self.by_owners = on;
    }

    /// The positions this node's draft head has read or skipped.
    pub fn draft_positions(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.positions)
    }

    /// The positions the draft head holds keys and values of (what it reads its drafts over): all it has read unless a long read made it skip some (`set_draft_window`).
    pub fn draft_held(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.held())
    }

    /// The most rows of a long read the draft head reads, the last ones (`Some(0)`: all of them, as before the window; `None`: `DRAFT_WINDOW`). The drafts are verified, so the tokens are the same at any window; the
    /// same on every node. A read in chunks of at least `window.min(DRAFT_FEED_ROWS)` rows is a long read: the head waits for its rows, skips the ones before the last `window` and reads those when it drafts.
    pub fn set_draft_window(&mut self, rows: Option<usize>) {
        self.draft_window = rows.unwrap_or(DRAFT_WINDOW);
    }

    /// Forgets what the draft head read from `positions` on (drafts the model did not take).
    pub fn draft_back(&mut self, positions: usize) -> Result<()> {
        let cfg = draft_config(&self.local);
        self.draft
            .as_deref_mut()
            .ok_or(EngineError::InvalidConfig("this node has no draft head"))?
            .back(&cfg, positions)
    }

    /// The draft head over rows, at its positions from `draft_positions` on: row `i` is the NEXT token after a position and the model's stream there after its final norm (`hidden_after`). Gives the head's stream
    /// after its norm, the same on every node; its logits' largest (`token_of`) drafts the token after that row's next one. Two sums, as a layer's.
    pub fn draft_rows<E: Exchange>(
        &mut self,
        next: &[u32],
        hidden: &[f32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        self.draft_pass(next, hidden, link, wire, Output::All)
    }

    /// `draft_rows`, giving the head's stream of the rows asked for only (`Output`): the others are read for their keys and values alone (PERF-299), which is all a row's later use of the head needs of them. The same keys and
    /// values, and the same stream for the last row, as with all of them; the sums of the others' attention and experts are not made.
    fn draft_pass<E: Exchange>(
        &mut self,
        next: &[u32],
        hidden: &[f32],
        link: &mut E,
        wire: Wire,
        give: Output,
    ) -> Result<Vec<f32>> {
        let (h, rows) = (self.cfg.hidden, next.len());
        if next.is_empty() || next.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(EngineError::InvalidConfig(
                "no token to read, or one beyond the vocabulary",
            ));
        }
        if hidden.len() != rows * h {
            return Err(EngineError::InvalidConfig("a hidden row for every token"));
        }
        let embedded = self.embedded(next, link)?;
        let (me, nodes, threads, split_join) = (self.me, self.nodes, self.threads, self.split_join);
        let attention_threads = if self.attention_threads == 0 {
            threads
        } else {
            self.attention_threads
        };
        let local = draft_config(&self.local);
        let draft = self
            .draft
            .as_deref_mut()
            .ok_or(EngineError::InvalidConfig("this node has no draft head"))?;
        // the rows whose stream nobody reads need their keys and values only (below)
        let unread = match give {
            Output::All => 0,
            Output::Last => rows - 1,
            Output::Nothing => rows,
        };
        // of a split attention each of them is read by a node that keeps it, and only keys and values travel (PERF-333)
        let owned = if self.by_owners
            && nodes > 1
            && unread >= SPLIT_JOIN_ROWS
            && draft.layer.split().is_some()
        {
            unread
        } else {
            0
        };
        let (all, first) = (rows, draft.held());
        if owned > 0 {
            keep_by_owners(
                draft,
                &local,
                (&embedded[..owned * h], &hidden[..owned * h]),
                first,
                (me, nodes, threads),
                link,
            )?;
            if owned == all {
                draft.positions += all;
                return Ok(Vec::new());
            }
        }
        // from here on the rows after those, a pass of their own
        let (embedded, hidden) = (&embedded[owned * h..], &hidden[owned * h..]);
        let (rows, first) = (all - owned, first + owned);
        let stream = head_input(
            draft,
            &local,
            (embedded, hidden),
            (me, nodes, threads),
            split_join,
            link,
        )?;
        let x = norm_rows(&stream, &draft.layer.norm, local.eps, h);
        // the unread rows not read by their owners need their keys and values only too (a layer of a split attention beyond its length is not done so here)
        let skipped = unread - owned;
        let skipped = if skipped > 0
            && draft
                .layer
                .append_cache(&local, &x[..skipped * h], skipped, first, threads)?
        {
            skipped
        } else {
            0
        };
        if skipped == rows {
            draft.positions += all;
            return Ok(Vec::new());
        }
        let (rows, first) = (rows - skipped, first + skipped);
        let mut stream = stream[skipped * h..].to_vec();
        let x = if skipped > 0 {
            norm_rows(&stream, &draft.layer.norm, local.eps, h)
        } else {
            x
        };
        let mut mixed = match draft.layer.split().map(|split| split.of.of) {
            None => draft
                .layer
                .mix(&local, &x, rows, first, threads, attention_threads)?,
            Some(of) => {
                let mut own =
                    draft
                        .layer
                        .attend_own(&local, &x, rows, first, threads, attention_threads)?;
                if own.rows > 0 {
                    sum_among(me, of, &mut own.table, link)?;
                }
                draft.layer.finish_attention(&local, own, threads)?
            }
        };
        butterfly_sum_wire(me, nodes, &mut mixed, link, wire)?;
        for (s, m) in stream.iter_mut().zip(&mixed) {
            *s += m;
        }
        let x = norm_rows(&stream, &draft.layer.experts_norm, local.eps, h);
        let (mut partial, _, _) = draft.layer.experts_partial(&local, &x, rows, threads)?;
        butterfly_sum_wire(me, nodes, &mut partial, link, wire)?;
        for (s, p) in stream.iter_mut().zip(&partial) {
            *s += p;
        }
        draft.positions += all;
        Ok(norm_rows(&stream, &draft.norm, local.eps, h))
    }

    /// `token_of` that also gives how sure the head is of it (`ring_argmax_certain`), and node 0's `extra` (the others' is not used) to every node.
    fn token_and_certainty<E: Exchange>(
        &mut self,
        normed: &[f32],
        extra: f32,
        link: &mut E,
    ) -> Result<(u32, f32, f32)> {
        let h = self.cfg.hidden;
        if normed.len() != h {
            return Err(EngineError::InvalidConfig("one row of the hidden size"));
        }
        let slice = self
            .head
            .project_rows(h, self.vocab_slice().1, normed, 1, self.threads)?;
        ring_argmax_certain(
            &slice,
            self.vocab_slice(),
            (self.me, self.nodes),
            if self.me == 0 { extra } else { 0. },
            link,
        )
    }

    /// The token whose logit is largest for one row of a stream after a final norm (the model's or the draft head's), the same on every node.
    pub fn token_of<E: Exchange>(&mut self, normed: &[f32], link: &mut E) -> Result<u32> {
        let h = self.cfg.hidden;
        if normed.len() != h {
            return Err(EngineError::InvalidConfig("one row of the hidden size"));
        }
        let slice = self
            .head
            .project_rows(h, self.vocab_slice().1, normed, 1, self.threads)?;
        Ok(ring_argmax(&slice, 1, self.vocab_slice(), (self.me, self.nodes), link)?[0])
    }

    /// Reads `ids` and gives the stream after the final norm of every row, the same on every node (what the draft head takes).
    pub fn hidden_after<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        let out = self.pass(ids, link, wire, None, None, None)?;
        self.note(ids, &out);
        Ok(out)
    }

    /// Keeps what the draft head has still to read of the rows `ids` just read, whose streams after the final norm are `rows`.
    fn note(&mut self, ids: &[u32], rows: &[f32]) {
        if !self.drafts() || ids.is_empty() {
            return;
        }
        let (h, window) = (self.cfg.hidden, self.draft_window);
        self.history.extend_from_slice(ids);
        let writing = &mut self.writing;
        if !writing.tail.is_empty() {
            writing.next.push(ids[0]);
            writing.hidden.append(&mut writing.tail);
        }
        for (i, &next) in ids.iter().enumerate().skip(1) {
            writing.next.push(next);
            writing.hidden.extend_from_slice(&rows[(i - 1) * h..i * h]);
        }
        writing.tail = rows[(ids.len() - 1) * h..ids.len() * h].to_vec();
        writing.burst = window > 0 && ids.len() >= window.min(DRAFT_FEED_ROWS);
        // the head reads the last `window` rows it has not read
        if window > 0 {
            self.keep_waiting(window);
        }
    }

    /// Of the rows the draft head has not read keeps the last `most`: the ones before are skipped, and what the head held goes with them (its cache would have a gap).
    fn keep_waiting(&mut self, most: usize) {
        let h = self.cfg.hidden;
        let excess = self.writing.next.len().saturating_sub(most);
        if excess == 0 {
            return;
        }
        self.writing.next.drain(..excess);
        self.writing.hidden.drain(..excess * h);
        let cfg = draft_config(&self.local);
        if let Some(draft) = self.draft.as_deref_mut() {
            draft.skip(&cfg, excess);
        }
    }

    /// The draft head reads what it has not, once that is long (a prompt read): the rows it holds stay few. After a long read's chunk it waits instead (`set_draft_window`): which of the rows it reads is not known
    /// until the read is over.
    fn keep_up<E: Exchange>(&mut self, link: &mut E, wire: Wire) -> Result<()> {
        if self.writing.burst {
            return Ok(());
        }
        if self.writing.next.len() >= DRAFT_FEED_ROWS {
            let (next, hidden) = (
                std::mem::take(&mut self.writing.next),
                std::mem::take(&mut self.writing.hidden),
            );
            self.draft_pass(&next, &hidden, link, wire, Output::Nothing)?;
        }
        Ok(())
    }

    /// The stream after the final norm for `ids`, the next tokens of the sequence. `seen`: the stream after every layer (the same on every node); `given`: after every layer the stream is replaced by this one.
    /// `between`: the rows are a round's, to be gone back from (`next_after_drafts`): what every linear layer holds after each row but the last is kept in it (as `layers_in_parts` says).
    fn pass<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
        given: Option<&[Vec<f32>]>,
        mut seen: Option<&mut Vec<Vec<f32>>>,
        mut between: Option<&mut Vec<Vec<Snap>>>,
    ) -> Result<Vec<f32>> {
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return Err(EngineError::InvalidConfig(
                "no token to read, or one beyond the vocabulary",
            ));
        }
        let (h, rows) = (self.cfg.hidden, ids.len());
        let began = Instant::now();
        let mut stream = self.embedded(ids, link)?;
        self.times.embed += began.elapsed();
        let (first, threads) = (self.positions, self.threads);
        let attention_threads = if self.attention_threads == 0 {
            threads
        } else {
            self.attention_threads
        };
        let reading = self.read_ahead && self.nodes > 1 && link.supports_read_ahead();
        let parts = match between {
            Some(_) => self.parts_of_round(rows, link, wire),
            None if given.is_none() && seen.is_none() => self.parts_of(rows, link, wire),
            None => 1,
        };
        if parts > 1 {
            // the sums of a round's rows go in flight together where the ring found that faster (only rows of a round, whose messages are short), and always for a longer round than it timed (copies)
            let flight = between.is_some()
                && (self.flight_of_round(rows)
                    || (rows > MOST_DRAFTS + 1 && self.round_flight.is_none()));
            self.layers_in_parts(
                &mut stream,
                parts,
                link,
                wire,
                between.as_deref_mut(),
                flight,
                None,
                &[],
            )?;
            self.times.in_parts += 1;
        }
        // the layers one after the other, unless the parts have been through them
        for index in 0..if parts > 1 { 0 } else { self.layers.len() } {
            // the next layer's mixer, to read while this layer's experts are exchanged
            let next = if reading {
                self.layers
                    .get(index + 1)
                    .map(|layer| layer.mixer_geometry(&self.local))
            } else {
                None
            };
            let (local, layer, times) = (&self.local, &mut self.layers[index], &mut self.times);
            let (timing, part_calls, pool) =
                (self.part_times, &mut self.part_calls, &mut self.snap_pool);

            let t = Instant::now();
            let x = norm_rows(&stream, &layer.norm, local.eps, h);
            let mut mixed = match layer.split().map(|split| split.of.of) {
                None => {
                    let keep = between
                        .as_deref_mut()
                        .map_or(&mut [][..], |between| &mut between[..]);
                    let mixed = layer.mix_keeping(
                        local,
                        &x,
                        rows,
                        first,
                        threads,
                        attention_threads,
                        keep,
                        pool,
                    )?;
                    let took = t.elapsed();
                    times.mixer += took;
                    if timing {
                        record_call(part_calls, WHOLE_SLOT, false, took);
                    }
                    mixed
                }
                // beyond the split's length the scales of the nodes' parts of the attention are summed among the group before the output matrix
                Some(of) => {
                    let mut own =
                        layer.attend_own(local, &x, rows, first, threads, attention_threads)?;
                    times.mixer += t.elapsed();
                    if own.rows > 0 {
                        let t = Instant::now();
                        sum_among(self.me, of, &mut own.table, link)?;
                        times.exchange += t.elapsed();
                    }
                    let t = Instant::now();
                    let mixed = layer.finish_attention(local, own, threads)?;
                    times.mixer += t.elapsed();
                    mixed
                }
            };
            // while the mixer's partials are exchanged: this layer's router and shared expert
            if reading {
                link.set_read_ahead(Some(cursor(
                    layer.experts_geometry(local),
                    threads,
                    &self.gate,
                )));
            }
            let t = Instant::now();
            let summed = butterfly_sum_wire(self.me, self.nodes, &mut mixed, link, wire);
            times.exchange += t.elapsed();
            if reading {
                drop(link.take_read_ahead());
                self.gate.cancel();
            }
            summed?;
            for (s, m) in stream.iter_mut().zip(&mixed) {
                *s += m;
            }

            let t = Instant::now();
            let x = norm_rows(&stream, &layer.experts_norm, local.eps, h);
            let (mut partial, _, _) = layer.experts_partial(local, &x, rows, threads)?;
            let took = t.elapsed();
            times.experts += took;
            if timing {
                record_call(part_calls, WHOLE_SLOT, true, took);
            }
            if let Some(next) = next {
                link.set_read_ahead(Some(cursor(next, threads, &self.gate)));
            }
            let t = Instant::now();
            let summed = butterfly_sum_wire(self.me, self.nodes, &mut partial, link, wire);
            times.exchange += t.elapsed();
            if reading {
                drop(link.take_read_ahead());
                self.gate.cancel();
            }
            summed?;
            for (s, p) in stream.iter_mut().zip(&partial) {
                *s += p;
            }
            if let Some(seen) = seen.as_deref_mut() {
                seen.push(stream.clone());
            }
            if let Some(given) = given {
                stream.copy_from_slice(&given[index]);
            }
        }
        self.positions += rows;
        let out = norm_rows(&stream, &self.norm, self.local.eps, h);
        self.times.passes += 1;
        self.times.rows += rows as u64;
        self.times.total += began.elapsed();
        Ok(out)
    }

    /// Reads `ids` and computes no logits.
    pub fn forward_read<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<()> {
        let out = self.pass(ids, link, wire, None, None, None)?;
        self.note(ids, &out);
        self.keep_up(link, wire)
    }

    /// This node's part of the logits of every row (`rows * vocab_slice().1`).
    pub fn forward<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        let out = self.pass(ids, link, wire, None, None, None)?;
        self.note(ids, &out);
        self.keep_up(link, wire)?;
        let t = Instant::now();
        let logits = self.head.project_rows(
            self.cfg.hidden,
            self.vocab_slice().1,
            &out,
            ids.len(),
            self.threads,
        );
        self.times.head += t.elapsed();
        self.times.total += t.elapsed();
        logits
    }

    /// For the comparison with the model in one process: every layer is fed the given stream instead of what the ring made before it (`given[l]`: the stream after layer `l`), and `seen` gets the ring's own stream
    /// after every layer, so that each layer is compared on the same input.
    pub fn read_given<E: Exchange>(
        &mut self,
        ids: &[u32],
        given: &[Vec<f32>],
        seen: &mut Vec<Vec<f32>>,
        link: &mut E,
        wire: Wire,
    ) -> Result<()> {
        if given.len() != self.layers.len()
            || given.iter().any(|g| g.len() != ids.len() * self.cfg.hidden)
        {
            return Err(EngineError::InvalidConfig(
                "one stream a layer, of the rows read",
            ));
        }
        self.pass(ids, link, wire, Some(given), Some(seen), None)
            .map(drop)
    }

    /// The greedy token after the last row of `ids`.
    pub fn next_token_after<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<u32> {
        let began = Instant::now();
        let token = self.read_and_choose(ids, link, wire)?;
        if ids.len() == 1 && self.drafts() {
            self.writing.plain_seen(began.elapsed().as_secs_f32() * 1e3);
        }
        Ok(token)
    }

    /// Reads `ids`, a piece of a text read in pieces (`Qwen36Conversations::serve_step`), as `forward_read` does; with `head_waits` the draft head reads nothing now and keeps its window of the last rows, as after a
    /// pass of a long read.
    pub fn read_piece<E: Exchange>(
        &mut self,
        ids: &[u32],
        head_waits: bool,
        link: &mut E,
        wire: Wire,
    ) -> Result<()> {
        let out = self.pass(ids, link, wire, None, None, None)?;
        self.note(ids, &out);
        self.writing.burst |= head_waits && self.draft_window > 0;
        self.keep_up(link, wire)
    }

    /// The rows of the next piece of a read of `total` rows that has read `at` of them, `target` or a few more, and the rows of the pass those would be in were the text read at once (passes of `pass_rows`, as a
    /// conversation reads). A piece never goes past that pass, and its sums go the way that pass's go, as do the sums of what is left of the pass (a short message is summed in groups of four and a long one not, and
    /// the two round differently on a rounding wire): read in pieces, every row gets the bits of the read made at once.
    #[allow(clippy::too_many_arguments)]
    fn next_piece<E: Exchange>(
        &self,
        total: usize,
        at: usize,
        pass_rows: usize,
        target: usize,
        link: &E,
        wire: Wire,
    ) -> (usize, usize) {
        let h = self.cfg.hidden;
        let start = at / pass_rows * pass_rows;
        let whole = pass_rows.min(total - start);
        let left = start + whole - at;
        if wire != Wire::F32 && self.nodes > 1 && !h.is_multiple_of(BLOCK) {
            // rows share rounding blocks: cutting the pass would change bits
            return (left, whole);
        }
        let way = |rows: usize| {
            let bytes = message_bytes(rows * h, wire);
            (wire != Wire::F32 && self.nodes > 1)
                .then(|| (link.radix_for(bytes), link.scatters(bytes)))
        };
        let mut rows = target.clamp(1, left);
        while rows < left && (way(rows) != way(whole) || way(left - rows) != way(whole)) {
            rows += 1;
        }
        (rows, whole)
    }

    fn read_and_choose<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<u32> {
        self.read_and_choose_after(ids, false, link, wire)
    }

    /// `read_and_choose`; `head_waits` as `read_piece` takes it.
    fn read_and_choose_after<E: Exchange>(
        &mut self,
        ids: &[u32],
        head_waits: bool,
        link: &mut E,
        wire: Wire,
    ) -> Result<u32> {
        // the token chosen is at the position after the last of `ids`
        let row = self.row_choices(self.positions + ids.len() - 1, 1);
        let out = self.pass(ids, link, wire, None, None, None)?;
        self.note(ids, &out);
        self.writing.burst |= head_waits && self.draft_window > 0;
        self.keep_up(link, wire)?;
        let h = self.cfg.hidden;
        let t = Instant::now();
        let slice = self.head.project_rows(
            h,
            self.vocab_slice().1,
            &out[(ids.len() - 1) * h..],
            1,
            self.threads,
        )?;
        let head = t.elapsed();
        let token = ring_choose(
            &slice,
            1,
            self.vocab_slice(),
            (self.me, self.nodes),
            &row,
            link,
        )?[0];
        self.times.head += head;
        self.times.argmax += t.elapsed() - head;
        self.times.total += t.elapsed();
        Ok(token)
    }

    /// The tokens that follow each row of `rows` (streams after the final norm), each chosen as `choices` say, the same on every node.
    fn tokens_of<E: Exchange>(
        &mut self,
        rows: &[f32],
        choices: &[RowChoice],
        link: &mut E,
    ) -> Result<Vec<u32>> {
        let (h, t) = (self.cfg.hidden, Instant::now());
        let n = rows.len() / h;
        let slice = self
            .head
            .project_rows(h, self.vocab_slice().1, rows, n, self.threads)?;
        let head = t.elapsed();
        let tokens = ring_choose(
            &slice,
            n,
            self.vocab_slice(),
            (self.me, self.nodes),
            choices,
            link,
        )?;
        self.times.head += head;
        self.times.argmax += t.elapsed() - head;
        self.times.total += t.elapsed();
        Ok(tokens)
    }

    /// Reads `token` and, in the same pass, `drafts` of the tokens that follow it, and takes back what was not so: gives the token that follows `token` and, as long as the tokens are the drafts, one more per draft; the
    /// positions read are `token` and the drafts confirmed. Also gives the stream after the final norm of every position kept. The same tokens and state as reading them one at a time: every row sees the ones before it
    /// at every layer, and one message of every sum carries all the rows, rounded as each would be alone: the network is crossed as for one token (PERF-284: summed row by row it was crossed once a row). A ring of one
    /// reads them one after the other.
    pub fn next_after_drafts<E: Exchange>(
        &mut self,
        token: u32,
        drafts: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h = self.cfg.hidden;
        let ids: Vec<u32> = std::iter::once(token)
            .chain(drafts.iter().copied())
            .collect();
        if self.nodes < 2 || drafts.is_empty() {
            let (mut tokens, mut rows) = (Vec::new(), Vec::new());
            for (i, &input) in ids.iter().enumerate() {
                let row = self.row_choices(self.positions, 1);
                let out = self.pass(&[input], link, wire, None, None, None)?;
                self.note(&[input], &out);
                let next = self.tokens_of(&out, &row, link)?[0];
                tokens.push(next);
                rows.extend(out);
                if drafts.get(i) != Some(&next) {
                    break;
                }
            }
            self.keep_up(link, wire)?;
            return Ok((tokens, rows));
        }
        let start = self.positions;
        let before: Vec<(usize, usize)> = self
            .layers
            .iter()
            .filter_map(|layer| {
                if let Mixer::Full { keys, values, .. } = &layer.mixer {
                    Some((keys.len(), values.len()))
                } else {
                    None
                }
            })
            .collect();
        // per row but the last, every linear layer's history and state as the row leaves them
        let mut between = vec![Vec::new(); drafts.len()];
        let out = self.pass(&ids, link, wire, None, None, Some(&mut between))?;
        let rows = self.row_choices(start, ids.len());
        let predicted = self.tokens_of(&out, &rows, link)?;
        let right = drafts
            .iter()
            .zip(&predicted)
            .take_while(|(draft, token)| draft == token)
            .count();
        let kept = right + 1;
        if kept < ids.len() {
            let states = std::mem::take(&mut between[kept - 1]);
            self.take_back(start, ids.len(), kept, &before, states);
        }
        self.pool_copies(between);
        let rows = out[..kept * h].to_vec();
        self.note(&ids[..kept], &rows);
        self.keep_up(link, wire)?;
        Ok((predicted[..kept].to_vec(), rows))
    }

    /// Takes back the rows a round read beyond the first `kept` of its `read`, on the sequence the node holds: `start` the positions before them, `before` what the full layers' caches held then, `states` what the
    /// linear layers held after row `kept - 1`.
    fn take_back(
        &mut self,
        start: usize,
        read: usize,
        kept: usize,
        before: &[(usize, usize)],
        states: Vec<Snap>,
    ) {
        let hd = self.cfg.head_dim;
        let (mut states, mut before) = (states.into_iter(), before.iter().copied());
        for layer in &mut self.layers {
            // a split attention's caches by the position gone back to, the others by what the rows added
            if layer.split().is_some() {
                before.next().expect("one a full layer");
                layer.shrink_split(start + kept, hd);
                continue;
            }
            match &mut layer.mixer {
                Mixer::Linear { history, state, .. } => {
                    let (h, s) = states.next().expect("one a linear layer");
                    self.snap_pool.push(std::mem::replace(history, h));
                    // the state the round ended with goes back to the pool if nothing else holds it
                    if let Ok(buffer) = Arc::try_unwrap(std::mem::replace(state, s)) {
                        self.snap_pool.push(buffer);
                    }
                }
                Mixer::Full { keys, values, .. } => {
                    let (k, v) = before.next().expect("one a full layer");
                    keys.truncate(k + (keys.len() - k) / read * kept);
                    values.truncate(v + (values.len() - v) / read * kept);
                }
            }
        }
        self.positions = start + kept;
    }

    /// Every copy of the linear layers' states a round made and did not use goes back to the pool.
    fn pool_copies(&mut self, between: Vec<Vec<Snap>>) {
        let mut spare = std::mem::take(&mut self.snap_pool);
        for row in between {
            for (history, state) in row {
                spare.push(history);
                if let Ok(buffer) = Arc::try_unwrap(state) {
                    spare.push(buffer);
                }
            }
        }
        spare.truncate(if self.copy_drafts.is_some() {
            SNAP_POOL_MOST_COPYING
        } else {
            SNAP_POOL_MOST
        });
        self.snap_pool = spare;
    }

    /// `next_after_drafts` with one draft: the token after `token` and, when that is `guess`, also the token after `guess` (both read).
    pub fn next_after_guess<E: Exchange>(
        &mut self,
        token: u32,
        guess: u32,
        link: &mut E,
        wire: Wire,
    ) -> Result<(u32, Option<u32>)> {
        let (tokens, _) = self.next_after_drafts(token, &[guess], link, wire)?;
        Ok((tokens[0], tokens.get(1).copied()))
    }

    /// One round of writing with the draft head: `token` is the token that follows the sequence, not read yet. The head drafts the tokens after it, as many as its recent drafts make worth it (none, or `MOST_DRAFTS`
    /// at most, and fewer than `most`; never a token of `stop`), and the model reads `token` and the drafts and says what follows (`next_after_drafts`). Gives the tokens written, at least the one after `token`;
    /// `token` and all of them but the last are read. `None` without a head, with drafting off, where no more than one token may be written, or when drafting is not worth it now: the caller then reads `token` alone.
    pub fn draft_round<E: Exchange>(
        &mut self,
        token: u32,
        most: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Option<Vec<u32>>> {
        // where the end of the sequence was seen before, what followed there is drafted, and the head rests (`set_copy_drafts`); not for a while after copies that missed
        let may_copy = self.writing.brake.round();
        if let Some(copied) = may_copy
            .then(|| self.copies_wanted(token, most, stop, link, wire))
            .flatten()
        {
            let (tokens, _) = self.next_after_drafts(token, &copied, link, wire)?;
            if self.copy_brake {
                self.writing.brake.copied(copied.len(), tokens.len() - 1);
            }
            self.last_drafts = copied.len();
            let tally = &mut self.copy_tally;
            *tally = (
                tally.0 + 1,
                tally.1 + copied.len() as u64,
                tally.2 + tokens.len() as u64 - 1,
            );
            self.drafts_seen = (
                self.drafts_seen.0 + copied.len() as u64,
                self.drafts_seen.1 + tokens.len() as u64 - 1,
            );
            // a rest of the head counts rounds of writing, copied ones too
            self.writing.skip = self.writing.skip.saturating_sub(1);
            self.writing.behind = true;
            return Ok(Some(tokens));
        }
        let Some((k, gated)) = self.drafts_wanted(most) else {
            return Ok(None);
        };
        let round_began = Instant::now();
        let (drafts, sure) = self.make_drafts(token, k, gated, true, stop, link, wire)?;
        let (tokens, _) = self.next_after_drafts(token, &drafts, link, wire)?;
        // a round in which the head first read copied rows says nothing of what a draft costs
        if !std::mem::take(&mut self.writing.behind) {
            self.writing
                .round_seen(round_began.elapsed().as_secs_f32() * 1e3, drafts.len());
        }
        self.judge_drafts(&sure, drafts.len(), tokens.len() - 1, gated);
        Ok(Some(tokens))
    }

    /// The drafts a round copies from the sequence instead of asking the head (`set_copy_drafts`), where `most` tokens may be written; `None` where it copies none: off, no round now (as `drafts_wanted`), drafts
    /// forced for a measurement, the end of the sequence not seen before, or fewer tokens followed it there than the head would have drafted.
    fn copies_wanted<E: Exchange>(
        &self,
        token: u32,
        most: usize,
        stop: &[u32],
        link: &E,
        wire: Wire,
    ) -> Option<Vec<u32>> {
        let (matching, copies) = self.copy_drafts?;
        if !self.drafts()
            || most < 2
            || self.writing.tail.is_empty()
            || self.forced_drafts.is_some()
        {
            return None;
        }
        // a round of more rows than the head ever drafts goes a part a row with the sums in flight (one after the other they would cross the network that many times), and of no more rows than a link takes
        // while none of their messages is acknowledged
        let bytes = message_bytes(self.cfg.hidden, wire);
        let longest = if self.nodes < 2 {
            MOST_COPIED
        } else if self.round_flight != Some(false) && link.overlaps(bytes) {
            MOST_COPIED
                .min(link.in_flight(bytes).saturating_sub(1))
                .max(MOST_DRAFTS)
        } else {
            MOST_DRAFTS
        };
        let want = copies.min(most - 1).min(longest);
        let drafts = copied_from(&self.history, token, matching, want, stop);
        (drafts.len() >= want.min(MOST_DRAFTS) && !drafts.is_empty()).then_some(drafts)
    }

    /// How many drafts a round may make now where `most` tokens may be written, and whether the head's certainty about each decides how many are verified; `None` where no round with the head is made now (no
    /// head, drafting off, one token only, nothing to draft from, or a round left without it).
    fn drafts_wanted(&mut self, most: usize) -> Option<(usize, bool)> {
        if !self.drafts() || most < 2 || self.writing.tail.is_empty() {
            return None;
        }
        let gated = self.gating && self.forced_drafts.is_none();
        let chosen = match self.forced_drafts {
            Some(forced) => forced.min(MOST_DRAFTS),
            // as many as the head's certainty allows, after rounds in which none was worth it the head rests a few rounds
            None if gated => {
                if self.writing.skip > 0 {
                    self.writing.skip -= 1;
                    return None;
                }
                MOST_DRAFTS
            }
            None => drafts_for(self.writing.chance, self.draft_cost),
        };
        let mut k = chosen.min(most - 1);
        if k == 0 {
            self.writing.idle += 1;
            if self.forced_drafts.is_some() || self.writing.idle < DRAFT_PROBE {
                return None;
            }
            k = 1;
        }
        self.writing.idle = 0;
        Some((k, gated))
    }

    /// The head reads what it has not and drafts up to `k` tokens after `token`, the token after the sequence's last position, not read yet, never one of `stop`: the drafts and, where asked, its certainty about
    /// each; what it read of them it forgets. `giving`: node 0 tells every node what it sees a draft cost (a round written alone).
    #[allow(clippy::too_many_arguments)]
    fn make_drafts<E: Exchange>(
        &mut self,
        token: u32,
        k: usize,
        gated: bool,
        giving: bool,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        // the head reads what it has not, and the sequence's last position with `token` as its next
        let began = Instant::now();
        let writing = &mut self.writing;
        writing.next.push(token);
        writing.hidden.append(&mut writing.tail);
        let (next, hidden) = (
            std::mem::take(&mut writing.next),
            std::mem::take(&mut writing.hidden),
        );
        let out = self.draft_pass(&next, &hidden, link, wire, Output::Last)?;
        let mut state = out[out.len() - self.cfg.hidden..].to_vec();
        let real = self.draft_positions();
        let mut drafts = Vec::with_capacity(k);
        let mut sure = Vec::new();
        // the chance that the drafts so far are all taken
        let mut chance = 1.;
        loop {
            // node 0 gives what it sees a draft cost to every node with the certainty of the first draft
            let given = if giving && drafts.is_empty() {
                self.writing.cost_seen
            } else {
                0.
            };
            let (drafted, certain) = if self.certainty || gated {
                let (token, certain, given) = self.token_and_certainty(&state, given, link)?;
                if giving && drafts.is_empty() && given > 0. {
                    self.writing.cost_live = given;
                }
                (token, certain)
            } else {
                (self.token_of(&state, link)?, 1.)
            };
            if stop.contains(&drafted) {
                break;
            }
            // a draft the head is not sure enough of is not verified, and none after it is drafted
            if gated {
                chance *= self.writing.chance_of(certain);
                let cost = if self.writing.cost_live > 0. {
                    self.writing.cost_live
                } else {
                    self.draft_cost
                };
                if !self.writing.worth(chance, cost) {
                    break;
                }
            }
            drafts.push(drafted);
            sure.push(certain);
            if drafts.len() == k {
                break;
            }
            state = self.draft_rows(&[drafted], &state, link, wire)?;
        }
        // what the head read of the drafts is forgotten: it reads those positions again from what the model finds there
        self.draft_back(real)?;
        self.times.draft += began.elapsed();
        self.last_drafts = drafts.len();
        if gated {
            // rounds in which no draft was worth verifying make the head rest the next ones (more of them the more there were in a row)
            if drafts.is_empty() {
                self.writing.refused_rounds += 1;
                self.writing.skip = self.writing.refused_rounds.min(MOST_SKIPPED);
            } else {
                self.writing.refused_rounds = 0;
            }
        }
        Ok((drafts, sure))
    }

    /// What the model said of a round's `drafts` drafts, of which it took the first `right`.
    fn judge_drafts(&mut self, sure: &[f32], drafts: usize, right: usize, gated: bool) {
        self.drafts_seen = (
            self.drafts_seen.0 + drafts as u64,
            self.drafts_seen.1 + right as u64,
        );
        // the drafts the model judged: every one up to the first it did not take
        for (i, &certain) in sure.iter().enumerate().take(right + 1) {
            if self.certainty {
                self.certainties.push((i as u8, certain, i < right));
            }
            if gated {
                self.writing.learned(certain, i < right);
            }
        }
        (0..right).for_each(|_| self.writing.judged(true));
        if right < drafts {
            self.writing.judged(false);
        }
    }

    /// One round of several conversations written together: for each, the tokens it writes, at least the one that follows its `token`. Where two or three write and `set_drafts_together` allows, each first drafts
    /// with its own draft head (one after the other); one pass then reads for each its token and its drafts, a row a part, a conversation's rows one after the other on its state, and what its drafts got wrong is
    /// taken back. Each conversation writes, to the bit, what it writes alone. Else a token each (`next_tokens_together`). The same on every node.
    pub fn write_round_together<E: Exchange>(
        &mut self,
        writers: &mut [Writer<'_>],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<Vec<u32>>> {
        if writers.is_empty()
            || writers
                .iter()
                .any(|w| w.token as usize >= self.cfg.vocab || w.most == 0)
        {
            return Err(EngineError::InvalidConfig(
                "a conversation, a token to read and at least one to write for each",
            ));
        }
        if writers.iter().any(|w| !self.fits(w.held)) {
            return Err(EngineError::InvalidConfig("a sequence of another node"));
        }
        let most = match writers.len() {
            2 => self.drafts_together.0,
            3 => self.drafts_together.1,
            _ => 0,
        };
        // a drafted pass's rows go a part each with their sums in flight: one after the other, as many rows as the writers and their drafts would cross the network that many times (PERF-342)
        if most == 0
            || self.nodes < 2
            || !self.drafts()
            || !link.overlaps(message_bytes(self.cfg.hidden, wire))
        {
            let mut users: Vec<(&mut Qwen36Sequence, u32)> = writers
                .iter_mut()
                .map(|w| (&mut *w.held, w.token))
                .collect();
            return Ok(self
                .next_tokens_together(&mut users, link, wire)?
                .into_iter()
                .map(|t| vec![t])
                .collect());
        }
        let (h, window) = (self.cfg.hidden, self.draft_window);
        let (began, total) = (Instant::now(), self.times.total);
        // each conversation's head drafts on its own caches: all of them a step at a time together, or one after the other
        let together = if self.heads_together {
            self.drafts_with_heads_together(writers, most, link, wire)?
        } else {
            None
        };
        let made = match together {
            Some(made) => made,
            None => {
                let mut made = Vec::with_capacity(writers.len());
                for w in writers.iter_mut() {
                    self.swap_sequence(w.held)?;
                    let drafted =
                        self.drafts_of_writer(w.token, w.most.min(most + 1), w.stop, link, wire);
                    self.swap_sequence(w.held)?;
                    made.push(drafted?);
                }
                made
            }
        };
        let ids: Vec<u32> = writers
            .iter()
            .zip(&made)
            .flat_map(|(w, (drafts, ..))| std::iter::once(w.token).chain(drafts.iter().copied()))
            .collect();
        let of_row: Vec<usize> = made
            .iter()
            .enumerate()
            .flat_map(|(u, (drafts, ..))| std::iter::repeat_n(u, 1 + drafts.len()))
            .collect();
        let rows = ids.len();
        let drafted = rows > writers.len();
        let parts = if drafted {
            rows
        } else {
            self.parts_together(rows, link, wire)
        };
        let mut between = drafted.then(|| vec![Vec::new(); rows]);
        // where each sequence stands before the pass
        let before: Vec<(usize, Vec<(usize, usize)>)> = writers
            .iter()
            .map(|w| (w.held.positions, w.held.full_lengths()))
            .collect();
        let out = {
            let mut held: Vec<&mut Qwen36Sequence> =
                writers.iter_mut().map(|w| &mut *w.held).collect();
            self.together_pass(
                &mut held,
                &ids,
                &of_row,
                parts,
                drafted,
                between.as_mut(),
                link,
                wire,
            )?
        };
        for (w, (drafts, ..)) in writers.iter_mut().zip(&made) {
            w.held.positions += 1 + drafts.len();
        }
        // each conversation's rows choose as it does, at its own positions
        let choices: Vec<RowChoice> = writers
            .iter()
            .zip(&made)
            .zip(&before)
            .flat_map(|((w, (drafts, ..)), (start, _))| {
                (0..1 + drafts.len()).map(move |r| RowChoice {
                    choice: w.held.writing.choice,
                    position: (start + r + 1) as u64,
                })
            })
            .collect();
        let predicted = self.tokens_of(&out, &choices, link)?;
        let keeping = Instant::now();
        let (mut at, mut wrote) = (0, Vec::with_capacity(writers.len()));
        for (u, (w, (drafts, sure, gated))) in writers.iter_mut().zip(made).enumerate() {
            let read = 1 + drafts.len();
            let right = drafts
                .iter()
                .zip(&predicted[at..at + read])
                .take_while(|(draft, token)| draft == token)
                .count();
            let kept = right + 1;
            let states = if kept < read {
                between
                    .as_mut()
                    .map(|between| std::mem::take(&mut between[at + kept - 1]))
            } else {
                None
            };
            self.swap_sequence(w.held)?;
            if let Some(states) = states {
                let (start, full) = &before[u];
                self.take_back(*start, read, kept, full, states);
            }
            self.note(&ids[at..at + kept], &out[at * h..(at + kept) * h]);
            // the head reads what waits when it drafts next: read now it would hold the others back (as `next_tokens_together`)
            let waited = if self.defer_drafting && window > 0 {
                self.keep_waiting(window.min(ROWS_WAITING_TOGETHER));
                Ok(())
            } else {
                self.keep_up(link, wire)
            };
            if !drafts.is_empty() {
                self.judge_drafts(&sure, drafts.len(), right, gated);
            }
            self.swap_sequence(w.held)?;
            waited?;
            wrote.push(predicted[at..at + kept].to_vec());
            at += read;
        }
        if let Some(between) = between {
            self.pool_copies(between);
        }
        self.times.kept += keeping.elapsed();
        self.times.total = total + began.elapsed();
        Ok(wrote)
    }

    /// `drafts_of_writer` for all the writers at once (PERF-342): each head first reads, on its own, the keys and values of the rows it waits with; then every step of drafting is one pass of the heads still
    /// drafting, a row each: one sum of their attention, one of their experts and one choice of tokens for all of them. The drafts are those the heads make one after the other (the same rows, rounded alike).
    /// `None`, with nothing done, where a head's attention would pass the split's length, or where the rows together would be summed otherwise than one alone.
    fn drafts_with_heads_together<E: Exchange>(
        &mut self,
        writers: &mut [Writer<'_>],
        cap: usize,
        link: &mut E,
        wire: Wire,
    ) -> Result<Option<Vec<Drafted>>> {
        let Some(head) = self.draft.as_deref() else {
            return Ok(None);
        };
        let (h, me, nodes, threads, split_join) = (
            self.cfg.hidden,
            self.me,
            self.nodes,
            self.threads,
            self.split_join,
        );
        // the most rows a head still reads before it drafts: all that wait where it has no window
        let waits = if self.draft_window > 0 {
            self.draft_window.min(ROWS_WAITING_TOGETHER)
        } else {
            usize::MAX
        };
        if let Some(from) = head.layer.split().map(|split| split.from)
            && writers.iter().any(|w| {
                w.held.draft.as_ref().is_none_or(|(positions, base, _)| {
                    positions - base + w.held.writing.next.len().min(waits) + 1 + cap > from
                })
            })
        {
            return Ok(None);
        }
        // on a rounding wire the rows of one message must be rounded where a row alone is: whole blocks, and the same steps of the butterfly
        let (alone, all) = (
            message_bytes(h, wire),
            message_bytes(writers.len() * h, wire),
        );
        let scattered = |bytes: usize, len: usize| {
            packs(wire) && link.scatters(bytes) && scatter_applies(nodes, len)
        };
        if wire != Wire::F32
            && (!h.is_multiple_of(BLOCK)
                || link.radix_for(all) != link.radix_for(alone)
                || scattered(all, writers.len() * h) != scattered(alone, h))
        {
            return Ok(None);
        }
        let local = draft_config(&self.local);
        let began = Instant::now();
        let mut made: Vec<Drafted> = writers
            .iter()
            .map(|_| (Vec::new(), Vec::new(), false))
            .collect();
        // the writers whose heads draft: (writer, the most drafts, whether the certainty decides, the chance that the drafts so far are all taken, the head's positions once it has read what waited)
        let mut drafting: Vec<(usize, usize, bool, f32, usize)> = Vec::new();
        let (mut next, mut hidden, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        for (u, w) in writers.iter_mut().enumerate() {
            self.swap_sequence(w.held)?;
            if self.draft_window > 0 {
                self.keep_waiting(self.draft_window.min(ROWS_WAITING_TOGETHER));
            }
            let wanted = self.drafts_wanted(w.most.min(cap + 1));
            let mut caught_up = Ok(Vec::new());
            if let Some((k, gated)) = wanted {
                // many rows waiting (a long read's) the head reads first as one alone does: by their owners where its attention is split (PERF-333)
                if self.writing.next.len() >= SPLIT_JOIN_ROWS {
                    let (rows, states) = (
                        std::mem::take(&mut self.writing.next),
                        std::mem::take(&mut self.writing.hidden),
                    );
                    caught_up = self.draft_pass(&rows, &states, link, wire, Output::Nothing);
                }
                let writing = &mut self.writing;
                writing.next.push(w.token);
                writing.hidden.append(&mut writing.tail);
                counts.push(writing.next.len());
                next.append(&mut writing.next);
                hidden.append(&mut writing.hidden);
                made[u].2 = gated;
                drafting.push((u, k, gated, 1., 0));
            }
            self.swap_sequence(w.held)?;
            caught_up?;
        }
        if drafting.is_empty() {
            return Ok(Some(made));
        }
        // the heads' input rows, of all of them; then each head reads what it waited with, but the token's row, for its keys and values
        let embedded = self.embedded(&next, link)?;
        let input = head_input(
            self.draft.as_deref().expect("a head"),
            &local,
            (&embedded, &hidden),
            (me, nodes, threads),
            split_join,
            link,
        )?;
        let x = norm_rows(
            &input,
            &self.draft.as_deref().expect("a head").layer.norm,
            local.eps,
            h,
        );
        let (mut stream, mut rows, mut at) = (Vec::new(), Vec::new(), 0);
        for (one, &count) in drafting.iter_mut().zip(&counts) {
            let w = &mut writers[one.0];
            if count > 1 {
                self.swap_sequence(w.held)?;
                let draft = self.draft.as_deref_mut().expect("a head");
                let first = draft.held();
                let read = draft.layer.append_cache(
                    &local,
                    &x[at * h..(at + count - 1) * h],
                    count - 1,
                    first,
                    threads,
                );
                if matches!(read, Ok(true)) {
                    draft.positions += count - 1;
                }
                self.swap_sequence(w.held)?;
                if !read? {
                    return Err(EngineError::InvalidConfig("a head's rows beyond its split"));
                }
            }
            rows.extend_from_slice(&x[(at + count - 1) * h..(at + count) * h]);
            stream.extend_from_slice(&input[(at + count - 1) * h..(at + count) * h]);
            one.4 = w.held.draft.as_ref().expect("a head").0 + 1;
            at += count;
        }
        // the places in `drafting` of the heads still drafting
        let mut going: Vec<usize> = (0..drafting.len()).collect();
        while !going.is_empty() {
            let draft = self.draft.as_deref().expect("a head");
            let mut mixed = {
                let whose: Vec<usize> = going.iter().map(|&g| drafting[g].0).collect();
                let caches: Vec<(&mut Kept, &mut Kept, usize)> = writers
                    .iter_mut()
                    .enumerate()
                    .filter(|(u, _)| whose.contains(u))
                    .map(|(_, w)| match w.held.draft.as_mut().expect("a head") {
                        (positions, base, SequenceLayer::Full { keys, values, .. }) => {
                            (keys, values, *positions - *base)
                        }
                        _ => unreachable!("a head is a full attention"),
                    })
                    .collect();
                draft.layer.mix_users_full(&local, &rows, caches, threads)?
            };
            butterfly_sum_wire(me, nodes, &mut mixed, link, wire)?;
            stream.iter_mut().zip(&mixed).for_each(|(s, m)| *s += m);
            let x = norm_rows(&stream, &draft.layer.experts_norm, local.eps, h);
            let (mut partial, _, _) =
                draft
                    .layer
                    .experts_partial(&local, &x, going.len(), threads)?;
            butterfly_sum_wire(me, nodes, &mut partial, link, wire)?;
            stream.iter_mut().zip(&partial).for_each(|(s, p)| *s += p);
            let out = norm_rows(&stream, &draft.norm, local.eps, h);
            for &g in &going {
                writers[drafting[g].0]
                    .held
                    .draft
                    .as_mut()
                    .expect("a head")
                    .0 += 1;
            }
            let slice =
                self.head
                    .project_rows(h, self.vocab_slice().1, &out, going.len(), threads)?;
            let chosen = ring_argmax_certain_rows(
                &slice,
                going.len(),
                self.vocab_slice(),
                (me, nodes),
                link,
            )?;
            let (mut still, mut tokens, mut states) = (Vec::new(), Vec::new(), Vec::new());
            for (row, (&g, (token, certain))) in going.iter().zip(chosen).enumerate() {
                let (u, k, gated, chance, _) = &mut drafting[g];
                let w = &mut writers[*u];
                if w.stop.contains(&token) {
                    continue;
                }
                let certain = if self.certainty || *gated {
                    certain
                } else {
                    1.
                };
                if *gated {
                    *chance *= w.held.writing.chance_of(certain);
                    let cost = if w.held.writing.cost_live > 0. {
                        w.held.writing.cost_live
                    } else {
                        self.draft_cost
                    };
                    if !w.held.writing.worth(*chance, cost) {
                        continue;
                    }
                }
                made[*u].0.push(token);
                made[*u].1.push(certain);
                if made[*u].0.len() < *k {
                    still.push(g);
                    tokens.push(token);
                    states.extend_from_slice(&out[row * h..(row + 1) * h]);
                }
            }
            going = still;
            if !going.is_empty() {
                let embedded = self.embedded(&tokens, link)?;
                stream = head_input(
                    self.draft.as_deref().expect("a head"),
                    &local,
                    (&embedded, &states),
                    (me, nodes, threads),
                    split_join,
                    link,
                )?;
                rows = norm_rows(
                    &stream,
                    &self.draft.as_deref().expect("a head").layer.norm,
                    local.eps,
                    h,
                );
            }
        }
        // as one at a time: what the heads read of the drafts is forgotten, and rounds with none worth verifying make a head rest
        for &(u, _, gated, _, real) in &drafting {
            let position = writers[u].held.positions;
            self.swap_sequence(writers[u].held)?;
            let back = self.draft_back(real);
            if gated {
                if made[u].0.is_empty() {
                    self.writing.refused_rounds += 1;
                    self.writing.skip = self.writing.refused_rounds.min(MOST_SKIPPED);
                } else {
                    self.writing.refused_rounds = 0;
                }
            }
            self.last_drafts = made[u].0.len();
            self.swap_sequence(writers[u].held)?;
            back?;
            let (token, stop) = (writers[u].token, writers[u].stop);
            if let Some(known) = self
                .drafts_known
                .as_ref()
                .and_then(|known| known.get(&(position, token)))
            {
                let count = made[u].0.len();
                made[u].0 = known
                    .iter()
                    .copied()
                    .take_while(|t| !stop.contains(t))
                    .take(count)
                    .collect();
                let count = made[u].0.len();
                made[u].1.truncate(count);
            }
        }
        self.times.draft += began.elapsed();
        Ok(Some(made))
    }

    /// The drafts of one of the conversations written together, whose sequence the node holds: as many as it may (`most` tokens at most), after its head has read what waits (no more than it keeps beside others).
    #[allow(clippy::type_complexity)]
    fn drafts_of_writer<E: Exchange>(
        &mut self,
        token: u32,
        most: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Drafted> {
        if self.draft_window > 0 {
            self.keep_waiting(self.draft_window.min(ROWS_WAITING_TOGETHER));
        }
        let Some((k, gated)) = self.drafts_wanted(most) else {
            return Ok((Vec::new(), Vec::new(), false));
        };
        let position = self.positions;
        let (mut drafts, sure) = self.make_drafts(token, k, gated, false, stop, link, wire)?;
        if let Some(known) = self
            .drafts_known
            .as_ref()
            .and_then(|known| known.get(&(position, token)))
        {
            let made = drafts.len();
            drafts = known
                .iter()
                .copied()
                .take_while(|t| !stop.contains(t))
                .take(made)
                .collect();
        }
        let sure = sure.into_iter().take(drafts.len()).collect();
        Ok((drafts, sure, gated))
    }

    /// The layers over `ids`, rows of the conversations `held` (`of_row`: whose each is; empty, the `r`-th's), in `parts` parts: the streams after the final norm. Their positions are not moved. `drafted`: some
    /// conversation has rows of drafts: the parts' sums go in flight together unless a measurement says otherwise (`set_round_flight`); else as the ring chose for as many rows.
    #[allow(clippy::too_many_arguments)]
    fn together_pass<E: Exchange>(
        &mut self,
        held: &mut [&mut Qwen36Sequence],
        ids: &[u32],
        of_row: &[usize],
        parts: usize,
        drafted: bool,
        between: Option<&mut Vec<Vec<Snap>>>,
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<f32>> {
        let (h, rows) = (self.cfg.hidden, ids.len());
        let began = Instant::now();
        let mut stream = self.embedded(ids, link)?;
        self.times.embed += began.elapsed();
        let flight = parts > 1
            && self.nodes > 1
            && if drafted {
                self.round_flight.unwrap_or(true)
            } else {
                self.flight_of_round(parts)
            };
        self.layers_in_parts(
            &mut stream,
            parts,
            link,
            wire,
            between,
            flight,
            Some(held),
            of_row,
        )?;
        self.times.passes += 1;
        self.times.in_parts += 1;
        self.times.rows += rows as u64;
        Ok(norm_rows(&stream, &self.norm, self.local.eps, h))
    }

    /// One token read for each of several conversations in one pass, and for each the token that follows (the same on every node): row `p` is the next token of `users[p]`, a sequence held aside (not the node's own).
    /// The rows go a part each, as a round's rows do: every layer computes one conversation's row on that conversation's state and sends its sum, which travels while the others' rows are computed (in flight
    /// together where the ring found that faster and no attention is split beyond its length). Each conversation gets, to the bit, what reading its token alone gives, and its draft head keeps what it has to read,
    /// as after a token alone.
    pub fn next_tokens_together<E: Exchange>(
        &mut self,
        users: &mut [(&mut Qwen36Sequence, u32)],
        link: &mut E,
        wire: Wire,
    ) -> Result<Vec<u32>> {
        if users.is_empty() || users.iter().any(|(_, t)| *t as usize >= self.cfg.vocab) {
            return Err(EngineError::InvalidConfig(
                "a conversation and a token to read for each",
            ));
        }
        if users.iter().any(|(held, _)| !self.fits(held)) {
            return Err(EngineError::InvalidConfig("a sequence of another node"));
        }
        let (h, rows) = (self.cfg.hidden, users.len());
        let parts = self.parts_together(rows, link, wire);
        // the pass's total is its time from here: the choice of the tokens (`tokens_of`) counts itself in the total too, and is not counted twice
        let (began, total) = (Instant::now(), self.times.total);
        let ids: Vec<u32> = users.iter().map(|(_, t)| *t).collect();
        // each conversation's token is chosen as it chooses, at the position after the one read
        let choices: Vec<RowChoice> = users
            .iter()
            .map(|(held, _)| RowChoice {
                choice: held.writing.choice,
                position: (held.positions + 1) as u64,
            })
            .collect();
        let out = {
            let mut held: Vec<&mut Qwen36Sequence> =
                users.iter_mut().map(|(held, _)| &mut **held).collect();
            let out = self.together_pass(&mut held, &ids, &[], parts, false, None, link, wire)?;
            held.iter_mut().for_each(|held| held.positions += 1);
            out
        };
        let tokens = self.tokens_of(&out, &choices, link)?;
        let keeping = Instant::now();
        // while several write the draft head drafts for none of them: it reads nothing now, and each keeps only its last rows for the head to read once it writes alone (PERF-315; read now, 128 rows at a time and
        // a conversation after the other, they slowed everyone's writing)
        let later = rows > 1 && self.defer_drafting && self.draft_window > 0;
        for (p, (held, id)) in users.iter_mut().enumerate() {
            self.swap_sequence(held)?;
            self.note(&[*id], &out[p * h..(p + 1) * h]);
            let kept = if later {
                self.keep_waiting(self.draft_window.min(ROWS_WAITING_TOGETHER));
                Ok(())
            } else {
                self.keep_up(link, wire)
            };
            self.swap_sequence(held)?;
            kept?;
        }
        self.times.kept += keeping.elapsed();
        self.times.total = total + began.elapsed();
        Ok(tokens)
    }

    /// The parts `rows` rows of conversations written together are read in: a row a part unless set otherwise; never so few that a part's message would be summed otherwise than a row's alone on a rounding
    /// wire (groups of four round once a step), which would change the bits.
    fn parts_together<E: Exchange>(&self, rows: usize, link: &E, wire: Wire) -> usize {
        let h = self.cfg.hidden;
        let mut parts = self.together_parts.unwrap_or(rows).clamp(1, rows.max(1));
        while parts < rows
            && wire != Wire::F32
            && self.nodes > 1
            && (!h.is_multiple_of(BLOCK)
                || link.radix_for(message_bytes(rows.div_ceil(parts) * h, wire))
                    != link.radix_for(message_bytes(h, wire)))
        {
            parts += 1;
        }
        parts
    }

    /// For measurements: `true` makes every part of a pass in parts wait for every part at a full attention even when no row is past the split's length, as until PERF-315. The same bits either way.
    pub fn set_wait_at_full(&mut self, on: bool) {
        self.wait_at_full = on;
    }

    /// Whether the sums of the parts of conversations written together are scattered (`mesh_engine::allreduce::sum_scattered`: each node adds its own share and hands it round, about a third of the bytes of the
    /// groups of four for long messages, about half for a row's, in twice the steps). With two parts or more the sums are in flight together (`mesh_engine::overlapped::sum_shares_overlapped`, PERF-322); one
    /// part's sums, of two rows or more, one after the other. Off unless set. It rounds each sum once more (8-bit), so the rows are not the bits of rows in groups of four,
    /// and a conversation may write other tokens beside others than alone; the quality of that is NOT measured. On 4 or 16 nodes with groups of four and a wire that packs; the same on every node.
    pub fn set_scatter_together(&mut self, on: bool) {
        self.scatter_together = on;
    }

    /// Whether passes of several conversations' rows are computed by lanes (PERF-320): as many threads as the node computes with, each taking whole parts of its own through every layer, instead of all the
    /// threads sharing each part's matrices one part after another. The same tokens and state; only for rows none of which reaches a split's length; ON (on the ring of 16, PERF-321: 8 users 17 percent faster, 16 users 26, 2 and 4 the same). Nodes need not agree on it (each
    /// asks its sums in the same order either way).
    pub fn set_lanes(&mut self, on: bool) {
        self.lanes = on;
    }

    /// While two or three conversations write together, each may draft with its own draft head in the same round (`write_round_together`): at most `two` drafts each when two write and `three` when three do (0: a
    /// token each, as with more writers); the same tokens either way, more of them a round where drafts are right. `DRAFTS_TOGETHER`, (2, 1), unless set (measured on the ring of 16, PERF-342). The same on every node.
    pub fn set_drafts_together(&mut self, two: usize, three: usize) {
        self.drafts_together = (two.min(MOST_DRAFTS), three.min(MOST_DRAFTS));
    }

    /// Whether the draft heads of conversations written together make each step of drafting in one pass of a row each (one sum of the head's attention, one of its experts and one choice for all of them; PERF-342)
    /// instead of one conversation's drafts after the others'; the same drafts and tokens. On unless turned off. Where a head's attention would pass the split's length, one after the other. The same on every node.
    pub fn set_heads_together(&mut self, on: bool) {
        self.heads_together = on;
    }

    /// For tests: where a conversation written together with others drafts, and `known` holds its positions and token, those tokens are verified instead of the head's (as many as the head made): a way to have
    /// drafts that are right. The same on every node.
    #[doc(hidden)]
    pub fn set_drafts_known(&mut self, known: Option<DraftsKnown>) {
        self.drafts_known = known;
    }

    /// For measurements: how long the thread of the sums in flight of a pass in parts turns with nothing arrived before it gives the processor away between its turns (`mesh_engine::overlapped::Waiting`),
    /// microseconds; `None`: 300.
    pub fn set_overlap_spin(&mut self, micros: Option<u64>) {
        self.overlap_spin = micros;
    }

    /// For measurements: the mixers' 6-bit matrices keep their codes packed in 6 bits as well (about 70 MB more a node at the real widths), which the products read while `mesh_engine::intmat::set_packed` is on,
    /// with the same bits. How many matrices do.
    pub fn pack_mixers(&mut self) -> usize {
        self.layers.iter_mut().map(Layer::pack_mixer).sum()
    }

    /// For measurements: whether, while several conversations write together, the draft head leaves their rows for later (the default) or reads them as they come, as until PERF-315. The same tokens either way; the
    /// same on every node.
    pub fn set_defer_drafting(&mut self, on: bool) {
        self.defer_drafting = on;
    }

    /// For measurements: the most parts the rows of conversations written together are read in (`None`: a row a part); rows in one part share the reading of the weights. The same tokens either way; the same on
    /// every node.
    pub fn set_together_parts(&mut self, parts: Option<usize>) {
        self.together_parts = parts;
    }

    /// The state of a sequence at its start, as this node holds one.
    pub fn empty_sequence(&self) -> Qwen36Sequence {
        let hd = self.cfg.head_dim;
        Qwen36Sequence {
            positions: 0,
            layers: self
                .layers
                .iter()
                .map(|layer| SequenceLayer::empty(layer, hd))
                .collect(),
            draft: self
                .draft
                .as_ref()
                .map(|head| (0, 0, SequenceLayer::empty(&head.layer, hd))),
            writing: Writing::new(),
            history: Vec::new(),
        }
    }

    /// Whether `held` is a sequence of a node like this one.
    fn fits(&self, held: &Qwen36Sequence) -> bool {
        held.layers.len() == self.layers.len()
            && held
                .layers
                .iter()
                .zip(&self.layers)
                .all(|(held, layer)| held.fits(layer))
            && match (&held.draft, &self.draft) {
                (Some((_, _, held)), Some(head)) => held.fits(&head.layer),
                (None, None) => true,
                _ => false,
            }
    }

    /// Puts `other` to work in place of the node's sequence and leaves the node's in `other`: nothing is read and nothing copied. `other` must be of a node like this one (`empty_sequence`, or one taken out of it);
    /// if it is not, nothing changes.
    pub fn swap_sequence(&mut self, other: &mut Qwen36Sequence) -> Result<()> {
        if !self.fits(other) {
            return Err(EngineError::InvalidConfig("a sequence of another node"));
        }
        for (held, layer) in other.layers.iter_mut().zip(&mut self.layers) {
            held.swap(layer);
        }
        if let (Some((positions, base, held)), Some(head)) =
            (other.draft.as_mut(), self.draft.as_deref_mut())
        {
            std::mem::swap(positions, &mut head.positions);
            std::mem::swap(base, &mut head.base);
            held.swap(&mut head.layer);
        }
        std::mem::swap(&mut other.positions, &mut self.positions);
        std::mem::swap(&mut other.writing, &mut self.writing);
        std::mem::swap(&mut other.history, &mut self.history);
        Ok(())
    }

    /// This node's sequence as it is now.
    pub fn snapshot(&self) -> Qwen36Saved {
        let (mut linear, mut full) = (Vec::new(), Vec::new());
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Linear { history, state, .. } => {
                    linear.push((history.clone(), Arc::clone(state)))
                }
                Mixer::Full { keys, values, .. } => full.push((keys.len(), values.len())),
            }
        }
        Qwen36Saved {
            linear,
            full,
            positions: self.positions,
            draft: self
                .draft
                .as_ref()
                .filter(|_| self.drafting)
                .map(|draft| (draft.positions, self.writing.clone())),
        }
    }

    /// Takes the node back to a point it was at. The point must be of this node's sequence and not ahead of it; nothing after a failed call has changed.
    pub fn restore(&mut self, to: &Qwen36Saved) -> Result<()> {
        let now = self.snapshot();
        let fits = to.positions <= now.positions
            && to.linear.len() == now.linear.len()
            && to.full.len() == now.full.len()
            && to
                .linear
                .iter()
                .zip(&now.linear)
                .all(|(a, b)| a.0.len() == b.0.len() && a.1.len() == b.1.len())
            && to
                .full
                .iter()
                .zip(&now.full)
                .all(|(a, b)| a.0 <= b.0 && a.1 <= b.1)
            && match (&to.draft, &now.draft) {
                (Some((a, _)), Some((b, _))) => a <= b,
                (None, None) => true,
                _ => false,
            };
        if !fits {
            return Err(EngineError::InvalidConfig(
                "a saved point that is not of this sequence, or ahead of it",
            ));
        }
        let (mut linear, mut full) = (to.linear.iter(), to.full.iter());
        let hd = self.cfg.head_dim;
        for layer in &mut self.layers {
            if layer.split().is_some() {
                full.next().expect("counted");
                layer.shrink_split(to.positions, hd);
                continue;
            }
            match &mut layer.mixer {
                Mixer::Linear { history, state, .. } => {
                    let saved = linear.next().expect("counted");
                    history.copy_from_slice(&saved.0);
                    *state = Arc::clone(&saved.1);
                }
                Mixer::Full { keys, values, .. } => {
                    let saved = full.next().expect("counted");
                    keys.truncate(saved.0);
                    values.truncate(saved.1);
                }
            }
        }
        self.positions = to.positions;
        // the sequence up to the point is what it was then
        self.history.truncate(to.positions);
        if let Some((read, writing)) = &to.draft {
            self.draft_back(*read)?;
            let choice = self.writing.choice;
            self.writing = writing.clone();
            self.writing.choice = choice;
        }
        Ok(())
    }
}

/// The parts lane `l` of `lanes` takes of `parts` of a long pass (`set_read_lanes`): a run of them, in their order.
fn lane_parts(parts: usize, lanes: usize, l: usize) -> std::ops::Range<usize> {
    l * parts / lanes..(l + 1) * parts / lanes
}

/// A layer as the lanes of a long pass share it (`set_read_lanes`): its experts' weights, read by any lane at any time, and its mixer, which grows the sequence's state and so takes the parts in their order, one
/// at a time; `turn` says which part's it is.
struct ReadLayer<'a> {
    norm: &'a [f32],
    experts_norm: &'a [f32],
    experts: ExpertsOf<'a>,
    mixer: Mutex<(usize, &'a mut Mixer)>,
    turned: Condvar,
}

impl<'a> ReadLayer<'a> {
    fn of(layer: &'a mut Layer) -> ReadLayer<'a> {
        let apart = layer.apart();
        ReadLayer {
            norm: apart.norm,
            experts_norm: apart.experts_norm,
            experts: apart.experts,
            mixer: Mutex::new((0, apart.mixer)),
            turned: Condvar::new(),
        }
    }
}

/// Wakes the lanes that wait for their turn when a lane ends before its parts are through (an error, a panic), so that none waits forever.
struct Abort<'b, 'a> {
    layers: &'b [ReadLayer<'a>],
    aborted: &'b std::sync::atomic::AtomicBool,
    done: bool,
}

impl Drop for Abort<'_, '_> {
    fn drop(&mut self) {
        if !self.done {
            self.aborted
                .store(true, std::sync::atomic::Ordering::SeqCst);
            for layer in self.layers {
                // a lock a panicking lane held is poisoned: the waiters see the flag either way
                drop(layer.mixer.lock());
                layer.turned.notify_all();
            }
        }
    }
}

/// One lane of a long pass of the node's own sequence (PERF-329): every stage of every layer for its parts, `(number, position of the first row, rows of the stream)` in their order, on this thread alone; a part's
/// mixer of a layer waits until the part before it has been through it (the state and the caches grow in the rows' order), its sum asked through `ask` and taken back from `answered` before the part's next stage.
fn run_read_lane(
    layers: &[ReadLayer],
    cfg: &Qwen36Config,
    mut mine: Vec<(usize, usize, &mut [f32])>,
    aborted: &std::sync::atomic::AtomicBool,
    ask: Sender<Vec<f32>>,
    answered: Receiver<Result<Vec<f32>>>,
) -> Result<Qwen36Times> {
    let h = cfg.hidden;
    let mut times = Qwen36Times::default();
    let gone = || EngineError::InvalidConfig("the thread of the exchanges is gone");
    let mut abort = Abort {
        layers,
        aborted,
        done: false,
    };
    let add = |stream: &mut [f32], times: &mut Qwen36Times| -> Result<()> {
        let t = Instant::now();
        let summed = receive(&answered).map_err(|_| gone())??;
        times.exchange += t.elapsed();
        stream.iter_mut().zip(&summed).for_each(|(s, x)| *s += x);
        Ok(())
    };
    let mut pool = Vec::new();
    for stage in 0..2 * layers.len() {
        let layer = &layers[stage / 2];
        for (part, position, stream) in &mut mine {
            if stage > 0 {
                add(stream, &mut times)?;
            }
            let rows = stream.len() / h;
            let partial = if stage % 2 == 0 {
                let t = Instant::now();
                let x = norm_rows(stream, layer.norm, cfg.eps, h);
                times.mixer += t.elapsed();
                let poisoned = || EngineError::InvalidConfig("a lane of the pass ended early");
                let mut turn = layer.mixer.lock().map_err(|_| poisoned())?;
                while turn.0 != *part {
                    if aborted.load(std::sync::atomic::Ordering::SeqCst) {
                        return Err(poisoned());
                    }
                    turn = layer.turned.wait(turn).map_err(|_| poisoned())?;
                }
                let t = Instant::now();
                let mixed =
                    turn.1
                        .mix_keeping(cfg, &x, rows, *position, 1, 1, &mut [], &mut pool)?;
                times.mixer += t.elapsed();
                turn.0 += 1;
                drop(turn);
                layer.turned.notify_all();
                mixed
            } else {
                let t = Instant::now();
                let x = norm_rows(stream, layer.experts_norm, cfg.eps, h);
                let (partial, _, _) = layer.experts.experts_partial(cfg, &x, rows, 1)?;
                times.experts += t.elapsed();
                partial
            };
            ask.send(partial).map_err(|_| gone())?;
        }
    }
    for (_, _, stream) in &mut mine {
        add(stream, &mut times)?;
    }
    abort.done = true;
    Ok(times)
}

/// A part of a pass that a lane computes: its rows of the stream, whose each is among the lane's conversations (in increasing order), each row's units (`layers_in_parts`), and, for a part of one row that may be
/// gone back to, where what the linear layers hold after it is kept.
struct LanePart<'a> {
    stream: &'a mut [f32],
    whose: Vec<usize>,
    units: Vec<(usize, usize, usize)>,
    keep: Option<&'a mut Vec<Snap>>,
}

/// One lane of a pass of several conversations' rows (PERF-320): every stage of every layer for its parts, one after the other, on this thread alone; each part's sum asked through `ask` and taken back from
/// `answered` before the part's next stage. Rows of one conversation are all in one lane and go in their order. The layers are read only: each conversation's state and caches are its own. How long it
/// computed and waited.
fn run_lane(
    layers: &[Layer],
    cfg: &Qwen36Config,
    mut held: Vec<&mut Qwen36Sequence>,
    mut mine: Vec<LanePart>,
    pool: &mut Vec<Vec<f32>>,
    ask: Sender<Vec<f32>>,
    answered: Receiver<Result<Vec<f32>>>,
) -> Result<Qwen36Times> {
    let h = cfg.hidden;
    let mut times = Qwen36Times::default();
    let gone = || EngineError::InvalidConfig("the thread of the exchanges is gone");
    let add = |stream: &mut [f32], times: &mut Qwen36Times| -> Result<()> {
        let t = Instant::now();
        let summed = receive(&answered).map_err(|_| gone())??;
        times.exchange += t.elapsed();
        stream.iter_mut().zip(&summed).for_each(|(s, x)| *s += x);
        Ok(())
    };
    for stage in 0..2 * layers.len() {
        let (layer, index) = (&layers[stage / 2], stage / 2);
        for part in &mut mine {
            if stage > 0 {
                add(part.stream, &mut times)?;
            }
            let t = Instant::now();
            let rows = part.whose.len();
            let partial = if stage % 2 == 0 {
                let x = norm_rows(part.stream, &layer.norm, cfg.eps, h);
                let whose = &part.whose;
                let theirs = held
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| whose.contains(i))
                    .map(|(_, held)| &mut **held);
                let mixed = if layer.is_linear() {
                    let states = theirs
                        .map(|held| match &mut held.layers[index] {
                            SequenceLayer::Linear { history, state } => (history, state),
                            SequenceLayer::Full { .. } => {
                                unreachable!("a linear layer's state fits it")
                            }
                        })
                        .collect();
                    let mixed = layer.mix_users(cfg, &x, states, 1, pool)?;
                    if let Some(keep) = part.keep.as_deref_mut()
                        && let SequenceLayer::Linear { history, state } =
                            &held[whose[0]].layers[index]
                    {
                        keep.push((copied(history, pool), Arc::clone(state)));
                    }
                    mixed
                } else {
                    layer.mix_users_full(cfg, &x, caches_of(theirs, index, &part.units), 1)?
                };
                times.mixer += t.elapsed();
                mixed
            } else {
                let x = norm_rows(part.stream, &layer.experts_norm, cfg.eps, h);
                let (partial, _, _) = layer.experts_partial(cfg, &x, rows, 1)?;
                times.experts += t.elapsed();
                partial
            };
            ask.send(partial).map_err(|_| gone())?;
        }
    }
    for part in &mut mine {
        add(part.stream, &mut times)?;
    }
    Ok(times)
}

/// The caches of layer `index`, a full attention, of the conversations of a part's rows, each with its row's position (`units`: one a row).
fn caches_of<'a>(
    users: impl Iterator<Item = &'a mut Qwen36Sequence>,
    index: usize,
    units: &[(usize, usize, usize)],
) -> Vec<(&'a mut Kept, &'a mut Kept, usize)> {
    users
        .zip(units)
        .map(|(held, &(_, _, position))| match &mut held.layers[index] {
            SequenceLayer::Full { keys, values, .. } => (keys, values, position),
            SequenceLayer::Linear { .. } => unreachable!("a full layer's caches fit it"),
        })
        .collect()
}

/// `f` on `layer` with the state of the conversation of row `p` in it (its layer `index`), put back before returning whatever `f` gives; without conversations, on the node's own sequence.
fn of_user<T>(
    users: &mut Option<&mut [&mut Qwen36Sequence]>,
    p: usize,
    index: usize,
    layer: &mut Layer,
    f: impl FnOnce(&mut Layer) -> T,
) -> T {
    match users.as_deref_mut() {
        None => f(layer),
        Some(users) => {
            users[p].layers[index].swap(layer);
            let out = f(layer);
            users[p].layers[index].swap(layer);
            out
        }
    }
}

/// What a node holds of one sequence, taken out of it so that the node can work on another (`Qwen36Node::swap_sequence`): the linear layers' states and last convolution inputs, the full attention's caches (a split
/// attention's own positions and what leaving out did), the draft head's caches, and what the head had still to read. Moving it in and out copies nothing. It belongs to the node (or an equal one) it came from.
pub struct Qwen36Sequence {
    positions: usize,
    layers: Vec<SequenceLayer>,
    /// The draft head's positions, the first it holds and its caches.
    draft: Option<(usize, usize, SequenceLayer)>,
    writing: Writing,
    /// The tokens read (`Qwen36Node::history`).
    history: Vec<u32>,
}

impl Qwen36Sequence {
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// How this sequence chooses its next tokens once at work (`Qwen36Node::set_choice`).
    pub fn set_choice(&mut self, choice: Choice) {
        self.writing.choice = choice;
    }

    /// The lengths of every full layer's keys and values, as `Qwen36Node::take_back` takes them.
    fn full_lengths(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .filter_map(|layer| {
                if let SequenceLayer::Full { keys, values, .. } = layer {
                    Some((keys.len(), values.len()))
                } else {
                    None
                }
            })
            .collect()
    }
}

/// A conversation that writes beside others for a round (`Qwen36Node::write_round_together`).
pub struct Writer<'a> {
    /// Its sequence, held aside from the node.
    pub held: &'a mut Qwen36Sequence,
    /// The token it wrote and has not read.
    pub token: u32,
    /// The most tokens it may write now, at least 1.
    pub most: usize,
    /// The tokens that end its turn.
    pub stop: &'a [u32],
}

#[allow(clippy::large_enum_variant)]
enum SequenceLayer {
    Linear {
        history: Vec<f32>,
        state: Arc<Vec<f32>>,
    },
    Full {
        keys: Kept,
        values: Kept,
        split: Option<(Kept, Kept, AttentionTally)>,
    },
}

impl SequenceLayer {
    /// The state of a layer at the start of a sequence.
    fn empty(layer: &Layer, hd: usize) -> SequenceLayer {
        match &layer.mixer {
            Mixer::Linear { history, state, .. } => SequenceLayer::Linear {
                history: vec![0.; history.len()],
                state: Arc::new(vec![0.; state.len()]),
            },
            Mixer::Full { keys, split, .. } => {
                let kind = keys.kind();
                SequenceLayer::Full {
                    keys: Kept::empty(kind, hd),
                    values: Kept::empty(kind, hd),
                    split: split.as_ref().map(|s| {
                        (
                            Kept::empty(s.keys.kind(), hd),
                            Kept::empty(s.values.kind(), hd),
                            AttentionTally::default(),
                        )
                    }),
                }
            }
        }
    }

    /// Whether it is the state of a layer like `layer`.
    fn fits(&self, layer: &Layer) -> bool {
        match (&layer.mixer, self) {
            (
                Mixer::Linear { history, state, .. },
                SequenceLayer::Linear {
                    history: h,
                    state: s,
                },
            ) => h.len() == history.len() && s.len() == state.len(),
            (
                Mixer::Full { keys, split, .. },
                SequenceLayer::Full {
                    keys: k,
                    split: own,
                    ..
                },
            ) => k.kind() == keys.kind() && own.is_some() == split.is_some(),
            _ => false,
        }
    }

    /// Changes places with what `layer` holds of its sequence.
    fn swap(&mut self, layer: &mut Layer) {
        match (&mut layer.mixer, self) {
            (
                Mixer::Linear { history, state, .. },
                SequenceLayer::Linear {
                    history: h,
                    state: s,
                },
            ) => {
                std::mem::swap(history, h);
                std::mem::swap(state, s);
            }
            (
                Mixer::Full {
                    keys,
                    values,
                    split,
                    ..
                },
                SequenceLayer::Full {
                    keys: k,
                    values: v,
                    split: own,
                },
            ) => {
                std::mem::swap(keys, k);
                std::mem::swap(values, v);
                if let (Some(split), Some((k, v, tally))) = (split.as_mut(), own.as_mut()) {
                    std::mem::swap(&mut split.keys, k);
                    std::mem::swap(&mut split.values, v);
                    std::mem::swap(&mut split.tally, tally);
                }
            }
            _ => unreachable!("fits was asked first"),
        }
    }
}

/// A turn served beside others (`Qwen36Conversations::take_up`).
struct Served {
    which: usize,
    /// The most tokens it writes, and how many it has written.
    most: usize,
    written: usize,
    stop: Vec<u32>,
    /// What it has still to read, if anything: the token written and not read before it, if there was one, and the text added; and how much of it is read.
    reading: Option<(Vec<u32>, usize)>,
}

/// Several conversations on a ring, one at work and the others held aside: each keeps what it read, so changing from one to another reads nothing again and copies nothing. A conversation is written a turn at a
/// time (`talk`), several write together (`write_together`), or turns are served together as they come, a long text read in pieces while the others write (`take_up`, `serve_step`). Every node of a ring does the
/// same calls in the same order.
pub struct Qwen36Conversations {
    at_work: usize,
    talk: Conversation<Qwen36Node>,
    aside: std::collections::BTreeMap<usize, (Qwen36Sequence, Conversation<Qwen36Node>)>,
    pass_rows: usize,
    guessing: bool,
    most: usize,
    /// The turns being served, in the order taken up. While there are some every conversation is aside, the one at work too; the node holds a sequence of none and `talk` is a conversation of none.
    turns: Vec<Served>,
    /// The rows of a piece of a text read beside conversations that write (`set_read_piece`).
    piece: usize,
    /// How much longer the turns served have lately written than read, seconds, as this node saw it (`read_due`).
    ahead: f64,
}

impl Qwen36Conversations {
    /// At conversation 0, on a node at the start of a sequence; at most `most` conversations (at least 1) are held at once.
    pub fn new(pass_rows: usize, guessing: bool, most: usize) -> Qwen36Conversations {
        let mut talk = Conversation::new(pass_rows);
        talk.set_guessing(guessing);
        Qwen36Conversations {
            at_work: 0,
            talk,
            aside: std::collections::BTreeMap::new(),
            pass_rows: pass_rows.max(1),
            guessing,
            most: most.max(1),
            turns: Vec::new(),
            piece: READ_PIECE,
            ahead: 0.,
        }
    }

    /// A new conversation of this node, as `new` makes the first.
    fn new_talk(&self) -> Conversation<Qwen36Node> {
        let mut talk = Conversation::new(self.pass_rows);
        talk.set_guessing(self.guessing);
        talk
    }

    /// The number of the conversation at work.
    pub fn at_work(&self) -> usize {
        self.at_work
    }

    /// The conversation at work, with which every call on the node goes.
    pub fn talk(&mut self) -> &mut Conversation<Qwen36Node> {
        &mut self.talk
    }

    /// The conversation at work, to look at.
    pub fn current(&self) -> &Conversation<Qwen36Node> {
        &self.talk
    }

    /// The numbers of all the conversations held, in order.
    pub fn held(&self) -> Vec<usize> {
        let mut held: Vec<usize> = self
            .aside
            .keys()
            .copied()
            .chain(self.turns.is_empty().then_some(self.at_work))
            .collect();
        held.sort_unstable();
        held
    }

    /// Why `switch(to)` would be refused, if it would.
    pub fn refuses_switch(&self, to: usize) -> Option<String> {
        if !self.turns.is_empty() {
            return Some("turns are being served".into());
        }
        (to != self.at_work && !self.aside.contains_key(&to) && self.aside.len() + 1 >= self.most)
            .then(|| {
                format!(
                    "the node holds {} conversations at most: close one first",
                    self.most
                )
            })
    }

    /// Why `close(which)` would be refused, if it would.
    pub fn refuses_close(&self, which: usize) -> Option<String> {
        if !self.turns.is_empty() {
            return Some("turns are being served".into());
        }
        if which == self.at_work {
            Some("the conversation at work is not closed: change to another first".into())
        } else {
            (!self.aside.contains_key(&which)).then(|| "no conversation of that number".into())
        }
    }

    /// Puts the node to work on conversation `to`, a new and empty one if there is none of that number; the one it was on is held aside.
    pub fn switch(&mut self, node: &mut Qwen36Node, to: usize) -> Result<()> {
        if !self.turns.is_empty() {
            return Err(EngineError::InvalidConfig(
                "turns are being served: no conversation is put to work meanwhile",
            ));
        }
        if to == self.at_work {
            return Ok(());
        }
        if self.refuses_switch(to).is_some() {
            return Err(EngineError::InvalidConfig("too many conversations held"));
        }
        let (mut sequence, talk) = match self.aside.remove(&to) {
            Some(held) => held,
            None => (node.empty_sequence(), self.new_talk()),
        };
        node.swap_sequence(&mut sequence)?;
        let before = std::mem::replace(&mut self.talk, talk);
        self.aside.insert(self.at_work, (sequence, before));
        self.at_work = to;
        Ok(())
    }

    /// Writes on, together, the conversations `which` (distinct, held, each with a token written and not yet read, as after a reply, and each with the most tokens it may write now): a pass reads that token of
    /// every one of them and gives each its next (`Qwen36Node::next_tokens_together`), until each has written its most (at least 1) or one of `stop`. The last one left writes on alone, as a reply does (with the draft head when there is one). Each
    /// token goes to `token` with its conversation's number; each conversation writes the tokens it writes alone. The conversation at work stays at work. Every node of a ring does the same call.
    #[allow(clippy::too_many_arguments)]
    pub fn write_together<E: Exchange>(
        &mut self,
        node: &mut Qwen36Node,
        which: &[(usize, usize)],
        stop: &[u32],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(usize, u32),
    ) -> Result<Vec<Reply>> {
        if which.is_empty()
            || (1..which.len()).any(|i| which[..i].iter().any(|w| w.0 == which[i].0))
            || which
                .iter()
                .any(|&(k, most)| most == 0 || self.refuses_writing(k).is_some())
        {
            return Err(EngineError::InvalidConfig(
                "conversations to write together are distinct, held, and have a token written and not yet read",
            ));
        }
        // the one at work is taken out of the node as the others are held, and put back at the end
        let mut mine = node.empty_sequence();
        node.swap_sequence(&mut mine)?;
        let outcome = self.write_taken(node, &mut mine, which, stop, link, wire, token);
        node.swap_sequence(&mut mine)?;
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn write_taken<E: Exchange>(
        &mut self,
        node: &mut Qwen36Node,
        mine: &mut Qwen36Sequence,
        which: &[(usize, usize)],
        stop: &[u32],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(usize, u32),
    ) -> Result<Vec<Reply>> {
        let at_work = self.at_work;
        // every conversation's sequence and talk, out of the map while they write
        let mut taken: Vec<(
            usize,
            Option<Qwen36Sequence>,
            Option<Conversation<Qwen36Node>>,
        )> = which
            .iter()
            .map(|&(k, _)| {
                if k == at_work {
                    (k, None, None)
                } else {
                    let (sequence, talk) = self.aside.remove(&k).expect("asked");
                    (k, Some(sequence), Some(talk))
                }
            })
            .collect();
        let mut replies = vec![
            Reply {
                tokens: 0,
                stopped: false
            };
            taken.len()
        ];
        let mut writing: Vec<usize> = (0..taken.len()).collect();
        let mut result = Ok(());
        while result.is_ok() && writing.len() > 1 {
            let mut next: Vec<Writer> = Vec::with_capacity(writing.len());
            let mut own = Some(&mut *mine);
            for (i, (_, sequence, talk)) in taken.iter_mut().enumerate() {
                if !writing.contains(&i) {
                    continue;
                }
                let pending = talk
                    .as_ref()
                    .map_or_else(|| self.talk.pending(), |talk| talk.pending())
                    .expect("asked");
                let held = match sequence {
                    Some(sequence) => sequence,
                    None => own.take().expect("one is at work"),
                };
                next.push(Writer {
                    held,
                    token: pending,
                    most: which[i].1 - replies[i].tokens,
                    stop,
                });
            }
            let round = node.write_round_together(&mut next, link, wire);
            drop(next);
            match round {
                Err(why) => result = Err(why),
                Ok(round) => {
                    let mut round = round.into_iter();
                    writing.retain(|&i| {
                        let (k, _, talk) = &mut taken[i];
                        for written in round.next().expect("one a conversation") {
                            talk.as_mut().unwrap_or(&mut self.talk).wrote(written);
                            token(*k, written);
                            replies[i].tokens += 1;
                            replies[i].stopped = stop.contains(&written);
                        }
                        !replies[i].stopped && replies[i].tokens < which[i].1
                    });
                }
            }
        }
        // the last one writes on alone
        if let (Ok(()), [i]) = (&result, writing.as_slice()) {
            let i = *i;
            let (k, sequence, talk) = &mut taken[i];
            let sequence = match sequence {
                Some(sequence) => sequence,
                None => &mut *mine,
            };
            let k = *k;
            node.swap_sequence(sequence)?;
            let talk = talk.as_mut().unwrap_or(&mut self.talk);
            let done = talk.reply(
                node,
                &[],
                which[i].1 - replies[i].tokens,
                stop,
                link,
                wire,
                &mut |t| token(k, t),
            );
            node.swap_sequence(sequence)?;
            match done {
                Ok(done) => {
                    replies[i] = Reply {
                        tokens: replies[i].tokens + done.tokens,
                        stopped: done.stopped,
                    }
                }
                Err(why) => result = Err(why),
            }
        }
        for (k, sequence, talk) in taken {
            if let (Some(sequence), Some(talk)) = (sequence, talk) {
                self.aside.insert(k, (sequence, talk));
            }
        }
        result.map(|()| replies)
    }

    /// How many turns are being served (`take_up`).
    pub fn serving(&self) -> usize {
        self.turns.len()
    }

    /// Whether a turn of conversation `which` is being served.
    pub fn is_served(&self, which: usize) -> bool {
        self.turns.iter().any(|turn| turn.which == which)
    }

    /// The rows of a piece of a text read beside conversations that write (`READ_PIECE` unless set): longer pieces read faster and hold the writers back longer. The same tokens either way; the same on every node.
    pub fn set_read_piece(&mut self, rows: usize) {
        self.piece = rows.max(1);
    }

    /// Why `take_up` of a turn of conversation `which` that adds `added` tokens and writes at most `most` would be refused, if it would.
    pub fn refuses_turn(
        &self,
        node: &Qwen36Node,
        which: usize,
        added: usize,
        most: usize,
    ) -> Option<String> {
        if most == 0 {
            return Some("a turn writes at least one token".into());
        }
        if self.is_served(which) {
            return Some(format!("a turn of conversation {which} is being served"));
        }
        match self.state_of(node, which) {
            None if self.room() == 0 => {
                Some("the node holds no more conversations: close one first".into())
            }
            None | Some((_, false)) if added == 0 => {
                Some(format!("conversation {which} has nothing to write on from"))
            }
            _ => None,
        }
    }

    /// Takes up a turn of conversation `which` (held, or a new one) beside the turns being served: it reads `ids` and then writes at most `most` tokens, ending after the first of `stop`, each chosen as `choice` says.
    /// Nothing is read or written before the next `serve_step`. While turns are served no conversation is switched to, closed or written otherwise. The same on every node.
    pub fn take_up(
        &mut self,
        node: &mut Qwen36Node,
        which: usize,
        ids: &[u32],
        most: usize,
        stop: &[u32],
        choice: Choice,
    ) -> Result<()> {
        if self.refuses_turn(node, which, ids.len(), most).is_some()
            || ids.iter().any(|&t| t as usize >= node.config().vocab)
        {
            return Err(EngineError::InvalidConfig("a turn that cannot be taken up"));
        }
        if self.turns.is_empty() {
            // the conversation at work goes aside with the others
            let mut mine = node.empty_sequence();
            node.swap_sequence(&mut mine)?;
            let nobody = self.new_talk();
            let talk = std::mem::replace(&mut self.talk, nobody);
            self.aside.insert(self.at_work, (mine, talk));
            self.ahead = 0.;
        }
        let new =
            (!self.aside.contains_key(&which)).then(|| (node.empty_sequence(), self.new_talk()));
        if let Some(new) = new {
            self.aside.insert(which, new);
        }
        let (sequence, talk) = self.aside.get_mut(&which).expect("held");
        sequence.writing.choice = choice;
        let reading = (!ids.is_empty()).then(|| (talk.take(ids), 0));
        self.turns.push(Served {
            which,
            most,
            written: 0,
            stop: stop.to_vec(),
            reading,
        });
        Ok(())
    }

    /// Whether this node would read a piece at the next step: a text waits to be read and either none writes or the writing has lately had no less of the time than the reading (about half each). Nodes see their own
    /// times, so the ring takes one node's answer (the first's) and hands it to all (`Command::Step`).
    pub fn read_due(&self) -> bool {
        let reads = self.turns.iter().any(|turn| turn.reading.is_some());
        reads && (self.turns.iter().all(|turn| turn.reading.is_some()) || self.ahead >= 0.)
    }

    /// One step of the turns served: those that write read their last token and write on (one alone with the draft head, a round; several together, a token each in one pass, `Qwen36Node::next_tokens_together`),
    /// and with `read`, or when none writes, the text with the least left to read has its next piece read (`set_read_piece`); a turn whose text is read writes its first token and writes with the others from the
    /// next step. Each conversation writes the tokens it writes alone. Each token goes to `token` with its conversation's number; the turns that ended, with what they wrote. The same call on every node.
    pub fn serve_step<E: Exchange>(
        &mut self,
        node: &mut Qwen36Node,
        read: bool,
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(usize, u32),
    ) -> Result<Vec<(usize, Reply)>> {
        let writers: Vec<usize> = (0..self.turns.len())
            .filter(|&i| self.turns[i].reading.is_none())
            .collect();
        let reads = writers.len() < self.turns.len();
        let began = Instant::now();
        self.write_step(node, &writers, link, wire, token)?;
        let wrote_for = began.elapsed();
        let began = Instant::now();
        let read_now = reads && (read || writers.is_empty());
        if read_now {
            self.read_step(node, !writers.is_empty(), link, wire, token)?;
        }
        // the share of the time between writing and reading, while both are under way
        self.ahead = if reads && !writers.is_empty() {
            (self.ahead + wrote_for.as_secs_f64()
                - if read_now {
                    began.elapsed().as_secs_f64()
                } else {
                    0.
                })
            .clamp(-MOST_BEHIND, MOST_BEHIND)
        } else {
            0.
        };
        let mut ended = Vec::new();
        let aside = &self.aside;
        self.turns.retain(|turn| {
            if turn.reading.is_some() || turn.written == 0 {
                return true;
            }
            let stopped = aside[&turn.which]
                .1
                .pending()
                .is_some_and(|last| turn.stop.contains(&last));
            let over = stopped || turn.written >= turn.most;
            if over {
                ended.push((
                    turn.which,
                    Reply {
                        tokens: turn.written,
                        stopped,
                    },
                ));
            }
            !over
        });
        if self.turns.is_empty() && !ended.is_empty() {
            let (mut mine, talk) = self
                .aside
                .remove(&self.at_work)
                .expect("aside while turns are served");
            node.swap_sequence(&mut mine)?;
            self.talk = talk;
        }
        Ok(ended)
    }

    /// The writing of a step: the turns `writers`, none of which has anything left to read.
    fn write_step<E: Exchange>(
        &mut self,
        node: &mut Qwen36Node,
        writers: &[usize],
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(usize, u32),
    ) -> Result<()> {
        match *writers {
            [] => Ok(()),
            [i] => {
                let turn = &mut self.turns[i];
                let (sequence, talk) = self.aside.get_mut(&turn.which).expect("held");
                node.swap_sequence(sequence)?;
                let which = turn.which;
                let done = talk.write_on(
                    node,
                    turn.most - turn.written,
                    &turn.stop,
                    link,
                    wire,
                    &mut |t| token(which, t),
                );
                node.swap_sequence(sequence)?;
                turn.written += done?.tokens;
                Ok(())
            }
            _ => {
                // the sequences and talks of the writers, out of the map while the node writes them, in the order of the turns
                let mut taken: Vec<(usize, Qwen36Sequence, Conversation<Qwen36Node>)> = writers
                    .iter()
                    .map(|&i| {
                        let (sequence, talk) =
                            self.aside.remove(&self.turns[i].which).expect("held");
                        (i, sequence, talk)
                    })
                    .collect();
                let turns = &self.turns;
                let mut users: Vec<Writer> = taken
                    .iter_mut()
                    .map(|(i, sequence, talk)| Writer {
                        held: sequence,
                        token: talk.pending().expect("it has written"),
                        most: turns[*i].most - turns[*i].written,
                        stop: &turns[*i].stop,
                    })
                    .collect();
                let wrote = node.write_round_together(&mut users, link, wire);
                drop(users);
                let mut rounds = wrote.as_ref().ok().map(|round| round.iter());
                for (i, sequence, mut talk) in taken {
                    let turn = &mut self.turns[i];
                    for &next in rounds
                        .as_mut()
                        .and_then(Iterator::next)
                        .map_or(&[][..], Vec::as_slice)
                    {
                        talk.wrote(next);
                        turn.written += 1;
                        token(turn.which, next);
                    }
                    self.aside.insert(turn.which, (sequence, talk));
                }
                wrote.map(drop)
            }
        }
    }

    /// The reading of a step: a piece of the text with the least left to read (the first taken up among equals), so that a short one does not wait for a long one; `beside`: other turns are writing.
    fn read_step<E: Exchange>(
        &mut self,
        node: &mut Qwen36Node,
        beside: bool,
        link: &mut E,
        wire: Wire,
        token: &mut dyn FnMut(usize, u32),
    ) -> Result<()> {
        let Some(i) = (0..self.turns.len())
            .filter(|&i| self.turns[i].reading.is_some())
            .min_by_key(|&i| {
                self.turns[i]
                    .reading
                    .as_ref()
                    .map(|(all, at)| all.len() - at)
            })
        else {
            return Ok(());
        };
        let target = if beside {
            self.piece
        } else {
            self.piece.max(READ_PIECE_ALONE)
        };
        let turn = &mut self.turns[i];
        let (all, at) = turn.reading.as_mut().expect("it reads");
        let (rows, pass) = node.next_piece(all.len(), *at, self.pass_rows, target, link, wire);
        let last = *at + rows == all.len();
        // the draft head waits until the text is read, and beside others until this conversation writes alone: read now it would hold them back; at the end of a text read alone, as after the read made at once
        let head_waits = beside || !last || pass >= node.draft_window.min(DRAFT_FEED_ROWS);
        let (sequence, talk) = self.aside.get_mut(&turn.which).expect("held");
        node.swap_sequence(sequence)?;
        let piece = &all[*at..*at + rows];
        let done = if last {
            node.read_and_choose_after(piece, head_waits, link, wire)
                .map(Some)
        } else {
            node.read_piece(piece, head_waits, link, wire)
                .map(|()| None)
        };
        node.swap_sequence(sequence)?;
        let first = done?;
        talk.was_read(piece);
        *at += rows;
        if let Some(first) = first {
            talk.wrote(first);
            turn.reading = None;
            turn.written = 1;
            token(turn.which, first);
        }
        Ok(())
    }

    /// The positions conversation `which` has read and whether it has a token written and not read, if it is held; `node` the one at work.
    pub fn state_of(&self, node: &Qwen36Node, which: usize) -> Option<(usize, bool)> {
        if which == self.at_work && self.turns.is_empty() {
            Some((node.positions(), self.talk.pending().is_some()))
        } else {
            self.aside
                .get(&which)
                .map(|(sequence, talk)| (sequence.positions, talk.pending().is_some()))
        }
    }

    /// How many more conversations may be started.
    pub fn room(&self) -> usize {
        self.most
            .saturating_sub(self.aside.len() + usize::from(self.turns.is_empty()))
    }

    /// Why `which` cannot be among conversations written together, if it cannot.
    pub fn refuses_writing(&self, which: usize) -> Option<String> {
        if !self.turns.is_empty() {
            return Some("turns are being served".into());
        }
        let pending = if which == self.at_work {
            Some(self.talk.pending())
        } else {
            self.aside.get(&which).map(|(_, talk)| talk.pending())
        };
        match pending {
            None => Some(format!("no conversation {which}")),
            Some(None) => Some(format!(
                "conversation {which} has nothing written to go on from"
            )),
            Some(Some(_)) => None,
        }
    }

    /// Forgets a conversation held aside.
    pub fn close(&mut self, which: usize) -> Result<()> {
        if self.refuses_close(which).is_some() {
            return Err(EngineError::InvalidConfig(
                "no conversation held aside of that number",
            ));
        }
        self.aside.remove(&which);
        Ok(())
    }
}

/// A sequence read back from storage, checked against the node it was read for, not yet in place (`Qwen36Node::load_talk`).
pub struct Qwen36Stored {
    positions: usize,
    pending: Option<u32>,
    read: Vec<u32>,
    layers: Vec<StoredLayer>,
    draft: Option<StoredDraft>,
}

/// What a saved sequence holds of the draft head: its positions, its caches and what it had still to read.
struct StoredDraft {
    positions: usize,
    layer: StoredLayer,
    writing: Writing,
}

impl Qwen36Stored {
    pub fn positions(&self) -> usize {
        self.positions
    }
}

#[allow(clippy::large_enum_variant)]
enum StoredLayer {
    Linear(Vec<f32>, Vec<f32>),
    /// The keys and values; of a split attention, this node's own positions' too.
    Full(Kept, Kept, Option<(Kept, Kept)>),
}

const STORED: &[u8; 8] = b"QWENTLK1";

fn refused(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_string())
}

/// A cache of a full attention: its kind, then its keys and its values.
fn write_cache(out: &mut dyn Write, keys: &Kept, values: &Kept) -> io::Result<()> {
    match (keys, values) {
        (Kept::F32(keys), Kept::F32(values)) => {
            out.write_all(&[1])?;
            write_floats(out, keys)?;
            write_floats(out, values)
        }
        (Kept::Bf16(keys), Kept::Bf16(values)) => {
            out.write_all(&[2])?;
            for kept in [keys, values] {
                write_array(out, 2, kept.len(), |b, i| {
                    b.extend_from_slice(&kept[i].to_le_bytes())
                })?;
            }
            Ok(())
        }
        (Kept::Int8(keys), Kept::Int8(values)) => {
            out.write_all(&[3])?;
            for kept in [keys, values] {
                write_array(out, 1, kept.len(), |b, i| b.push(kept.data[i] as u8))?;
                write_floats(out, &kept.scale)?;
            }
            Ok(())
        }
        _ => Err(refused("a cache of two kinds")),
    }
}

fn read_kind(input: &mut dyn Read) -> io::Result<u8> {
    let mut kind = [0; 1];
    input.read_exact(&mut kind)?;
    Ok(kind[0])
}

/// What `write_cache` wrote, of the kind and the length expected; `hd`: the values of one head's key or value.
fn read_cache(
    input: &mut dyn Read,
    kind: CacheKind,
    hd: usize,
    len: usize,
) -> io::Result<(Kept, Kept)> {
    let expected = match kind {
        CacheKind::F32 => 1,
        CacheKind::Bf16 => 2,
        CacheKind::Int8 => 3,
    };
    if read_kind(input)? != expected {
        return Err(refused("saved with another kind of layer or cache"));
    }
    let one = |input: &mut dyn Read| -> io::Result<Kept> {
        Ok(match kind {
            CacheKind::F32 => Kept::F32(read_floats(input, len)?),
            CacheKind::Bf16 => Kept::Bf16(
                read_array(input, 2, len)?
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
            CacheKind::Int8 => {
                let data = read_array(input, 1, len)?
                    .into_iter()
                    .map(|b| b as i8)
                    .collect();
                Kept::Int8(super::attention::Bytes::from_parts(
                    hd,
                    data,
                    read_floats(input, len / hd)?,
                ))
            }
        })
    };
    Ok((one(input)?, one(input)?))
}

fn write_array(
    out: &mut dyn Write,
    bytes_each: usize,
    len: usize,
    mut put: impl FnMut(&mut Vec<u8>, usize),
) -> io::Result<()> {
    out.write_all(&(len as u64).to_le_bytes())?;
    let mut buffer = Vec::with_capacity(bytes_each << 16);
    for at in 0..len {
        put(&mut buffer, at);
        if buffer.len() >= bytes_each << 16 {
            out.write_all(&buffer)?;
            buffer.clear();
        }
    }
    out.write_all(&buffer)
}

fn write_floats(out: &mut dyn Write, values: &[f32]) -> io::Result<()> {
    write_array(out, 4, values.len(), |b, i| {
        b.extend_from_slice(&values[i].to_le_bytes())
    })
}

fn read_u64(input: &mut dyn Read) -> io::Result<u64> {
    let mut b = [0; 8];
    input.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// The bytes of an array of `each`-byte values that must have `len` of them.
fn read_array(input: &mut dyn Read, each: usize, len: usize) -> io::Result<Vec<u8>> {
    if read_u64(input)? != len as u64 {
        return Err(refused("a saved sequence of another size"));
    }
    let mut bytes = vec![
        0;
        len.checked_mul(each)
            .ok_or_else(|| refused("a saved sequence too large"))?
    ];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_floats(input: &mut dyn Read, len: usize) -> io::Result<Vec<f32>> {
    Ok(read_array(input, 4, len)?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl Qwen36Node {
    /// A fingerprint of what a saved sequence depends on: this node's sizes and place, the model's norms, and `settings` (what the caller says changes the bits: the integer parts, the wire, the groups).
    fn identity(&self, settings: &str) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        eat(format!("{:?}|{}/{}|{settings}", self.cfg, self.me, self.nodes).as_bytes());
        if self.attention_split {
            eat(format!("|split attention from {}", self.split_from).as_bytes());
        }
        if self.drafts() {
            eat(b"|draft head");
        }
        if let Some(skip) = self
            .layers
            .iter()
            .filter_map(Layer::split)
            .map(|split| split.skip)
            .find(|&skip| skip > 0.)
        {
            eat(format!("|leaving out {skip}").as_bytes());
        }
        let norms = self
            .layers
            .iter()
            .flat_map(|layer| [&layer.norm, &layer.experts_norm])
            .chain([&self.norm]);
        for norm in norms {
            norm.iter().for_each(|v| eat(&v.to_bits().to_le_bytes()));
        }
        hash
    }

    /// Writes what `talk` has read to `out`: this node's share of the sequence (the linear layers' states, the full attention's keys and values) and the tokens. The saved points are not written. The bytes hold the
    /// conversation, as readable as its text.
    pub fn save_talk(
        &self,
        talk: &Conversation<Qwen36Node>,
        settings: &str,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let (pending, read) = talk.kept();
        if read.len() != self.positions {
            return Err(refused(
                "the conversation and the node are not at the same point",
            ));
        }
        out.write_all(STORED)?;
        out.write_all(&self.identity(settings).to_le_bytes())?;
        out.write_all(&(self.positions as u64).to_le_bytes())?;
        out.write_all(&pending.unwrap_or(u32::MAX).to_le_bytes())?;
        write_array(out, 4, read.len(), |b, i| {
            b.extend_from_slice(&read[i].to_le_bytes())
        })?;
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Linear { history, state, .. } => {
                    out.write_all(&[0])?;
                    write_floats(out, history)?;
                    write_floats(out, state)?;
                }
                Mixer::Full {
                    keys,
                    values,
                    split,
                    ..
                } => {
                    write_cache(out, keys, values)?;
                    if let Some(split) = split {
                        write_cache(out, &split.keys, &split.values)?;
                    }
                }
            }
        }
        if let Some(draft) = self.draft.as_ref().filter(|_| self.drafting)
            && let Mixer::Full {
                keys,
                values,
                split,
                ..
            } = &draft.layer.mixer
        {
            // the positions the head holds, numbered from the first it holds (a load numbers them so)
            out.write_all(&(draft.held() as u64).to_le_bytes())?;
            write_cache(out, keys, values)?;
            if let Some(split) = split {
                write_cache(out, &split.keys, &split.values)?;
            }
            let writing = &self.writing;
            out.write_all(&(writing.next.len() as u64).to_le_bytes())?;
            write_array(out, 4, writing.next.len(), |b, i| {
                b.extend_from_slice(&writing.next[i].to_le_bytes())
            })?;
            write_floats(out, &writing.hidden)?;
            out.write_all(&(writing.tail.len() as u64).to_le_bytes())?;
            write_floats(out, &writing.tail)?;
        }
        Ok(())
    }

    /// Reads what `save_talk` wrote for this node, with the same `settings`, to the end of `input`; nothing of the node changes.
    pub fn read_talk(&self, settings: &str, input: &mut dyn Read) -> io::Result<Qwen36Stored> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if &magic != STORED {
            return Err(refused("not a saved conversation"));
        }
        if read_u64(input)? != self.identity(settings) {
            return Err(refused("saved by another model, node or settings"));
        }
        let positions = usize::try_from(read_u64(input)?)
            .ok()
            .filter(|&p| p <= 1 << 24)
            .ok_or_else(|| refused("a saved sequence too long"))?;
        let mut pending = [0; 4];
        input.read_exact(&mut pending)?;
        let pending = Some(u32::from_le_bytes(pending)).filter(|&t| t != u32::MAX);
        let read: Vec<u32> = read_array(input, 4, positions)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if read
            .iter()
            .chain(pending.iter())
            .any(|&t| t as usize >= self.cfg.vocab)
        {
            return Err(refused("a token beyond the vocabulary"));
        }
        let (per_position, hd) = (
            self.local.kv_heads * self.local.head_dim,
            self.local.head_dim,
        );
        // a full attention's caches of `held` positions: of a split attention, the whole cache stops at its length, and this node's own positions follow
        let full = |input: &mut dyn Read, layer: &Layer, held: usize| -> io::Result<StoredLayer> {
            let Mixer::Full { keys, .. } = &layer.mixer else {
                return Err(refused("saved with another kind of layer or cache"));
            };
            let (kind, split) = (keys.kind(), layer.split());
            let whole = split.map_or(held, |split| held.min(split.from)) * per_position;
            let (keys, values) = read_cache(input, kind, hd, whole)?;
            let own = match split {
                Some(split) => Some(read_cache(
                    input,
                    kind,
                    hd,
                    if held > split.from {
                        split.of.kept_of(held) * per_position
                    } else {
                        0
                    },
                )?),
                None => None,
            };
            Ok(StoredLayer::Full(keys, values, own))
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            layers.push(match &layer.mixer {
                Mixer::Linear { history, state, .. } => {
                    if read_kind(input)? != 0 {
                        return Err(refused("saved with another kind of layer or cache"));
                    }
                    StoredLayer::Linear(
                        read_floats(input, history.len())?,
                        read_floats(input, state.len())?,
                    )
                }
                Mixer::Full { .. } => full(input, layer, positions)?,
            });
        }
        let draft = match self.draft.as_ref().filter(|_| self.drafting) {
            None => None,
            Some(head) => {
                let h = self.cfg.hidden;
                let held = usize::try_from(read_u64(input)?)
                    .ok()
                    .filter(|&p| p <= positions)
                    .ok_or_else(|| refused("a draft head ahead of its sequence"))?;
                let layer = full(input, &head.layer, held)?;
                let rows = usize::try_from(read_u64(input)?)
                    .ok()
                    .filter(|&n| held + n <= positions)
                    .ok_or_else(|| refused("a draft head ahead of its sequence"))?;
                let next: Vec<u32> = read_array(input, 4, rows)?
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                if next.iter().any(|&t| t as usize >= self.cfg.vocab) {
                    return Err(refused("a token beyond the vocabulary"));
                }
                let hidden = read_floats(input, rows * h)?;
                let tail = usize::try_from(read_u64(input)?)
                    .ok()
                    .filter(|&n| n == 0 || n == h)
                    .ok_or_else(|| refused("a draft head ahead of its sequence"))?;
                let tail = read_floats(input, tail)?;
                Some(StoredDraft {
                    positions: held,
                    layer,
                    writing: Writing {
                        tail,
                        next,
                        hidden,
                        ..Writing::new()
                    },
                })
            }
        };
        if input.read(&mut [0])? != 0 {
            return Err(refused("more bytes than a saved conversation has"));
        }
        Ok(Qwen36Stored {
            positions,
            pending,
            read,
            layers,
            draft,
        })
    }

    /// Puts a read-back sequence in place of the node's and of `talk`'s (whose saved points are forgotten).
    pub fn load_talk(&mut self, talk: &mut Conversation<Qwen36Node>, stored: Qwen36Stored) {
        for (layer, kept) in self.layers.iter_mut().zip(stored.layers) {
            match (&mut layer.mixer, kept) {
                (Mixer::Linear { history, state, .. }, StoredLayer::Linear(h, s)) => {
                    *history = h;
                    *state = Arc::new(s);
                }
                (
                    Mixer::Full {
                        keys,
                        values,
                        split,
                        ..
                    },
                    StoredLayer::Full(k, v, own),
                ) => {
                    *keys = k;
                    *values = v;
                    if let (Some(split), Some((k, v))) = (split, own) {
                        split.keys = k;
                        split.values = v;
                    }
                }
                _ => unreachable!("read_talk checked every layer's kind"),
            }
        }
        if let (Some(head), Some(stored)) = (&mut self.draft, stored.draft) {
            if let (
                Mixer::Full {
                    keys,
                    values,
                    split,
                    ..
                },
                StoredLayer::Full(k, v, own),
            ) = (&mut head.layer.mixer, stored.layer)
            {
                *keys = k;
                *values = v;
                if let (Some(split), Some((k, v))) = (split, own) {
                    split.keys = k;
                    split.values = v;
                }
            }
            head.positions = stored.positions;
            head.base = 0;
            let choice = self.writing.choice;
            self.writing = stored.writing;
            self.writing.choice = choice;
        }
        self.positions = stored.positions;
        self.history = if self.drafts() {
            stored.read.clone()
        } else {
            Vec::new()
        };
        talk.put(stored.pending, stored.read);
    }
}

impl RingSequence for Qwen36Node {
    type Saved = Qwen36Saved;
    fn read_tokens<E: Exchange>(&mut self, ids: &[u32], link: &mut E, wire: Wire) -> Result<()> {
        self.forward_read(ids, link, wire)
    }
    fn token_after_all<E: Exchange>(
        &mut self,
        ids: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<u32> {
        self.next_token_after(ids, link, wire)
    }
    fn token_after_one<E: Exchange>(&mut self, id: u32, link: &mut E, wire: Wire) -> Result<u32> {
        self.next_token_after(&[id], link, wire)
    }
    fn token_after_guess<E: Exchange>(
        &mut self,
        id: u32,
        guess: u32,
        link: &mut E,
        wire: Wire,
    ) -> Result<(u32, Option<u32>)> {
        self.next_after_guess(id, guess, link, wire)
    }
    fn tokens_after_drafts<E: Exchange>(
        &mut self,
        id: u32,
        most: usize,
        stop: &[u32],
        link: &mut E,
        wire: Wire,
    ) -> Result<Option<Vec<u32>>> {
        self.draft_round(id, most, stop, link, wire)
    }
    fn save_point(&mut self) -> Qwen36Saved {
        self.snapshot()
    }
    fn go_back(&mut self, to: &Qwen36Saved) -> Result<()> {
        self.restore(to)
    }
    fn start_over(&mut self) {
        self.reset();
    }
}

/// One pass of `ids` through a ring of `nodes` run as threads of this process over channels: the logits of every row, the nodes' parts put together (`ids.len() * vocab` values, a row's logits in token order).
pub fn forward_in_threads(nodes: &mut [Qwen36Node], ids: &[u32], wire: Wire) -> Result<Vec<f32>> {
    forward_in_threads_by(nodes, ids, wire, 2)
}

/// `forward_in_threads` with the sums of 2 (the butterfly) or of 4 (groups of four, `ChannelLinks::set_radix`).
pub fn forward_in_threads_by(
    nodes: &mut [Qwen36Node],
    ids: &[u32],
    wire: Wire,
    radix: usize,
) -> Result<Vec<f32>> {
    forward_in_threads_with(nodes, ids, wire, radix, false)
}

/// `forward_in_threads_by`, with every sum that can be scattered (`ChannelLinks::set_scatter`) when `scatter`.
pub fn forward_in_threads_with(
    nodes: &mut [Qwen36Node],
    ids: &[u32],
    wire: Wire,
    radix: usize,
    scatter: bool,
) -> Result<Vec<f32>> {
    let n = nodes.len();
    let vocab = nodes.first().map_or(0, |n| n.cfg.vocab);
    let parts: Vec<Result<Vec<f32>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                link.set_radix(radix);
                link.set_scatter(scatter);
                scope.spawn(move || node.forward(ids, &mut link, wire))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    });
    let mut logits = vec![0_f32; ids.len() * vocab];
    for (node, part) in nodes.iter().zip(parts) {
        let part = part?;
        let (first, len) = node.vocab_slice();
        for r in 0..ids.len() {
            logits[r * vocab + first..r * vocab + first + len]
                .copy_from_slice(&part[r * len..(r + 1) * len]);
        }
    }
    Ok(logits)
}

#[cfg(test)]
mod copy_tests {
    use super::{CopyBrake, MOST_COPY_REST, copied_from};

    #[test]
    fn copies_that_keep_missing_rest_longer_and_one_that_pays_ends_the_rest() {
        let mut brake = CopyBrake::default();
        // how many rounds go without copying before one may again
        let rested = |brake: &mut CopyBrake| {
            let mut rounds = 0;
            while !brake.round() {
                rounds += 1;
            }
            rounds
        };
        assert!(brake.round(), "nothing missed yet");
        let mut waits = Vec::new();
        for _ in 0..8 {
            brake.copied(7, 3);
            waits.push(rested(&mut brake));
        }
        assert_eq!(waits, [1, 2, 4, 8, 16, 16, 16, 16]);
        assert_eq!(MOST_COPY_REST, 16);
        // half the drafts or more pay: no rest, and the next miss starts at 1 again
        for (drafts, taken) in [(7, 4), (7, 7), (3, 2), (1, 1), (8, 4)] {
            brake.copied(drafts, taken);
            assert!(brake.round(), "{taken} of {drafts} pay");
        }
        for (drafts, taken) in [(3, 1), (1, 0)] {
            brake.copied(7, 7);
            brake.copied(drafts, taken);
            assert_eq!(rested(&mut brake), 1, "{taken} of {drafts} miss");
        }
    }

    #[test]
    fn the_tokens_that_followed_the_longest_latest_place_are_copied() {
        let history = [1, 2, 3, 4, 5, 1, 2, 3];
        // the end, 1 2 3 4, was seen at the start: what followed it there, from the history only
        assert_eq!(copied_from(&history, 4, 3, 7, &[]), vec![5, 1, 2, 3]);
        assert_eq!(copied_from(&history, 4, 4, 2, &[]), vec![5, 1]);
        // not agreeing on enough tokens: nothing
        assert_eq!(copied_from(&history, 4, 5, 7, &[]), Vec::<u32>::new());
        // a stop is never drafted, nor what follows it
        assert_eq!(copied_from(&history, 4, 3, 7, &[2]), vec![5, 1]);
        assert_eq!(copied_from(&history, 4, 3, 7, &[5]), Vec::<u32>::new());
        // the place that agrees on more tokens wins over a later one that agrees on fewer
        let history = [7, 8, 9, 100, 101, 9, 200, 201, 7, 8];
        assert_eq!(copied_from(&history, 9, 1, 2, &[]), vec![100, 101]);
        // of places that agree on as many, the latest
        let history = [8, 9, 100, 101, 8, 9, 200, 201, 8];
        assert_eq!(copied_from(&history, 9, 2, 2, &[]), vec![200, 201]);
        // a token seen nowhere before, an empty sequence, and a place that is the end of the history (nothing there followed it)
        assert_eq!(copied_from(&history, 55, 1, 3, &[]), Vec::<u32>::new());
        assert_eq!(copied_from(&[], 9, 1, 3, &[]), Vec::<u32>::new());
        assert_eq!(copied_from(&[3, 9], 9, 1, 3, &[]), Vec::<u32>::new());
        assert_eq!(copied_from(&[9, 4, 5], 9, 0, 9, &[]), vec![4, 5]);
    }

    /// Against every place tried in turn, on random sequences of few tokens (many repeats), of lengths and agreements around the limit of the comparison.
    #[test]
    fn copies_agree_with_every_place_tried_in_turn() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |of: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % of
        };
        for round in 0..3000 {
            let (vocab, len) = (
                1 + next(4),
                next(if round % 10 == 0 { 400 } else { 40 }) as usize,
            );
            let history: Vec<u32> = (0..len).map(|_| next(vocab) as u32).collect();
            let (last, matching, want) = (
                next(vocab) as u32,
                1 + next(8) as usize,
                1 + next(15) as usize,
            );
            let whole: Vec<u32> = history.iter().copied().chain([last]).collect();
            let agreed = |end: usize| {
                (0..end)
                    .take(super::COPY_LOOK_BACK)
                    .take_while(|&k| whole[end - 1 - k] == whole[len - k])
                    .count()
            };
            let place = (1..=len)
                .filter(|&end| agreed(end) >= matching)
                .max_by_key(|&end| (agreed(end), end));
            let expected: Vec<u32> = place.map_or_else(Vec::new, |end| {
                history[end..].iter().copied().take(want).collect()
            });
            assert_eq!(
                copied_from(&history, last, matching, want, &[]),
                expected,
                "{history:?} then {last}, {matching} to agree, {want} wanted"
            );
        }
    }
}

#[cfg(test)]
mod save_tests {
    use super::*;

    /// A cache of `len` arbitrary numbers, keys and values.
    fn made(kind: CacheKind, hd: usize, len: usize, seed: &mut u64) -> (Kept, Kept) {
        let mut next = move || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let mut one = || match kind {
            CacheKind::F32 => Kept::F32(
                (0..len)
                    .map(|_| (next() % 2000) as f32 / 997. - 1.)
                    .collect(),
            ),
            CacheKind::Bf16 => Kept::Bf16((0..len).map(|_| next() as u16).collect()),
            CacheKind::Int8 => {
                let data = (0..len).map(|_| next() as i8).collect();
                let scale = (0..len / hd)
                    .map(|_| (next() % 1000) as f32 / 1000.)
                    .collect();
                Kept::Int8(super::super::attention::Bytes::from_parts(hd, data, scale))
            }
        };
        (one(), one())
    }

    /// The file read past the system's memory of it, as after a restart: its bytes and the time.
    #[cfg(windows)]
    fn from_disk(path: &std::path::Path) -> (u64, Duration) {
        use std::os::windows::fs::OpenOptionsExt;
        const NO_BUFFERING: u32 = 0x2000_0000;
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(NO_BUFFERING)
            .open(path)
            .unwrap();
        // the buffer and every read a whole number of 4 KB, as unbuffered reads ask
        let mut space = vec![0_u8; (1 << 22) + 4096];
        let at = space.as_ptr().align_offset(4096);
        let chunk = &mut space[at..at + (1 << 22)];
        let (started, mut total) = (Instant::now(), 0_u64);
        loop {
            let n = file.read(chunk).unwrap();
            total += n as u64;
            if n < chunk.len() {
                return (total, started.elapsed());
            }
        }
    }

    /// A measurement (PERF-273), not a check: how long one node takes to write the full attention's caches of a long conversation to its disk and to read them back, with `write_cache` and `read_cache` as `save_talk` and
    /// `read_talk` do. The ten full layers' sizes of Qwen3.6-35B-A3B on a ring of 16, filled with arbitrary numbers; the linear layers' states (a few MB) and the tokens are left out. `MESH_SAVE_DIR`: the folder written in;
    /// `MESH_SAVE_POSITIONS` (262144), `MESH_SAVE_TRIES` (3).
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_saved_caches() {
        let dir = std::path::PathBuf::from(
            std::env::var("MESH_SAVE_DIR").expect("MESH_SAVE_DIR: the folder to write in"),
        );
        let number = |name: &str, or: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(or)
        };
        let (positions, tries) = (
            number("MESH_SAVE_POSITIONS", 262_144),
            number("MESH_SAVE_TRIES", 3),
        );
        // a node's one key/value head of 256 values; of a split attention, eight nodes to a head
        let (layers, hd, holders) = (10, 256, 8);
        let cases = [
            ("int8, split", CacheKind::Int8, true),
            ("bf16, split", CacheKind::Bf16, true),
            ("f32, split", CacheKind::F32, true),
            ("int8, not split", CacheKind::Int8, false),
        ];
        for (name, kind, split) in cases {
            let whole_len = if split {
                positions.min(SPLIT_ATTENTION_AFTER)
            } else {
                positions
            } * hd;
            let own_len = if split && positions > SPLIT_ATTENTION_AFTER {
                positions.div_ceil(holders) * hd
            } else {
                0
            };
            let mut seed = 0x2545_f491_4f6c_dd1d;
            let whole = made(kind, hd, whole_len, &mut seed);
            let own = made(kind, hd, own_len, &mut seed);
            let write_all = |out: &mut dyn Write| {
                for _ in 0..layers {
                    write_cache(out, &whole.0, &whole.1).unwrap();
                    if split {
                        write_cache(out, &own.0, &own.1).unwrap();
                    }
                }
            };
            for attempt in 0..tries {
                let path = dir.join("save-timing.talk");
                // what the bytes cost the processor alone, written nowhere
                let started = Instant::now();
                write_all(&mut io::sink());
                let made_only = started.elapsed();
                let started = Instant::now();
                let mut out = io::BufWriter::new(std::fs::File::create(&path).unwrap());
                write_all(&mut out);
                let file = out.into_inner().map_err(|e| e.into_error()).unwrap();
                let written = started.elapsed();
                file.sync_all().unwrap();
                let synced = started.elapsed();
                drop(file);
                let bytes = std::fs::metadata(&path).unwrap().len();
                #[cfg(windows)]
                let disk = {
                    let (read, time) = from_disk(&path);
                    assert_eq!(read, bytes);
                    format!("{:.2} s", time.as_secs_f64())
                };
                #[cfg(not(windows))]
                let disk = "not measured".to_string();
                let started = Instant::now();
                let mut input = io::BufReader::new(std::fs::File::open(&path).unwrap());
                let mut kept = Vec::new();
                for _ in 0..layers {
                    kept.push(read_cache(&mut input, kind, hd, whole_len).unwrap());
                    if split {
                        kept.push(read_cache(&mut input, kind, hd, own_len).unwrap());
                    }
                }
                let taken_back = started.elapsed();
                assert_eq!(
                    kept.last().unwrap().0.len(),
                    if split { own_len } else { whole_len }
                );
                std::fs::remove_file(&path).unwrap();
                println!(
                    "{name}, {positions} positions, try {attempt}: {:.0} MB; made into bytes in {:.2} s; written to a file in {:.2} s, on the disk after {:.2} s; read from the disk in {disk}; read from memory into the caches in {:.2} s",
                    bytes as f64 / 1e6,
                    made_only.as_secs_f64(),
                    written.as_secs_f64(),
                    synced.as_secs_f64(),
                    taken_back.as_secs_f64()
                );
            }
        }
    }
}

#[cfg(test)]
mod draft_choice_tests {
    use super::*;

    #[test]
    fn the_drafts_made_follow_how_often_they_are_right() {
        let chosen = |chance| drafts_for(chance, DRAFT_COST);
        assert_eq!(
            [0.0, 0.5, 0.7, 0.8, 0.88, 0.95].map(chosen),
            [0, 0, 0, 1, 1, 3]
        );
        // a draft that costs little is worth more of them, one that costs as much as a token none
        assert_eq!((drafts_for(0.88, 0.3), drafts_for(0.88, 1.0)), (3, 0));
        let mut writing = Writing::new();
        (0..40).for_each(|_| writing.judged(false));
        assert_eq!(drafts_for(writing.chance, DRAFT_COST), 0);
        (0..40).for_each(|_| writing.judged(true));
        assert!(
            drafts_for(writing.chance, DRAFT_COST) >= 2,
            "{}",
            writing.chance
        );
    }
}

#[cfg(test)]
mod gating_tests {
    use super::*;

    /// The buckets of certainty are cut by the edges, from the least sure to the most.
    #[test]
    fn a_certainty_falls_in_the_bucket_its_edges_say() {
        let buckets: Vec<usize> = [
            0., 0.29, 0.3, 0.49, 0.5, 0.79, 0.8, 0.89, 0.9, 0.94, 0.95, 0.98, 0.99, 1.,
        ]
        .iter()
        .map(|&c| certainty_bucket(c))
        .collect();
        assert_eq!(buckets, [0, 0, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7]);
    }

    /// A node starts from what the real weights gave (the least sure drafts taken a third of the time, the surest always), a draft is verified when it is taken at least as often as it costs, a refused one is verified once in
    /// `GATE_PROBE` so that its bucket is still judged, and what is judged moves the bucket's chance.
    #[test]
    fn a_draft_is_verified_by_how_often_drafts_of_its_certainty_are_taken() {
        let mut writing = Writing::new();
        assert!(
            writing.chance_of(0.1) < 0.4 && writing.chance_of(0.999) > 0.99,
            "{} {}",
            writing.chance_of(0.1),
            writing.chance_of(0.999)
        );
        let chance = |writing: &Writing, certain: f32| writing.chance_of(certain);
        assert!(
            writing.worth(chance(&writing, 0.999), 0.72)
                && writing.worth(chance(&writing, 0.85), 0.72)
        );
        // a draft only counts if the ones before it are taken: two of 0.85 are worth less than 0.72 together, one of 0.85 is not
        let two = chance(&writing, 0.85) * chance(&writing, 0.85);
        assert!(two < chance(&writing, 0.85) && !writing.worth(two, 0.95));
        // a draft of 0.1 costs more than it gives at 0.54: refused, but once in GATE_PROBE verified anyway
        writing.refused = 0;
        let verified: Vec<bool> = (0..2 * GATE_PROBE)
            .map(|_| {
                let own = writing.chance_of(0.1);
                writing.worth(own, 0.54)
            })
            .collect();
        assert_eq!(verified.iter().filter(|&&v| v).count(), 2);
        assert!(verified[GATE_PROBE as usize - 1] && !verified[0]);
        // judged taken again and again, the bucket's chance rises past the cost and the draft is verified without a probe
        for _ in 0..200 {
            writing.learned(0.1, true);
        }
        let own = writing.chance_of(0.1);
        assert!(own > 0.9 && writing.worth(own, 0.54));
        // and judged not taken, a sure bucket falls
        for _ in 0..200 {
            writing.learned(0.999, false);
        }
        assert!(writing.chance_of(0.999) < 0.1);
    }

    /// What a draft costs, as the rounds show: a token alone and a round with drafts timed, the cost of a draft is what the round took more than a token alone, by drafts, in tokens' time, held between 0.2 and 2.
    #[test]
    fn a_draft_costs_what_the_rounds_show() {
        let mut writing = Writing::new();
        // nothing known of a token alone: no cost
        writing.round_seen(50., 2);
        assert_eq!(writing.cost_seen, 0.);
        writing.plain_seen(20.);
        // 2 drafts, a round of 56 ms: (56 - 20) / (2 x 20) = 0.9
        writing.round_seen(56., 2);
        assert!(
            (writing.cost_seen - 0.9).abs() < 1e-5,
            "{}",
            writing.cost_seen
        );
        // the cost follows what comes after, slowly; a round with no draft says nothing
        writing.round_seen(40., 0);
        assert!((writing.cost_seen - 0.9).abs() < 1e-5);
        for _ in 0..60 {
            writing.round_seen(32., 1);
        }
        assert!(
            (writing.cost_seen - 0.6).abs() < 0.01,
            "{}",
            writing.cost_seen
        );
        writing.round_seen(10_000., 1);
        assert!(writing.cost_seen <= 0.85 * 0.6 + 0.15 * 2. + 1e-4);
    }
}
