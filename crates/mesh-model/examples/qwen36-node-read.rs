//! Development-only (PERF-301): the wall time of ONE node reading a prompt (the timers' version of this program is in docs/benchmarks/qwen36-reading-profile): where ONE node's time goes when a prompt is read, alone on the machine: node 0's share of a ring of sixteen of the stand-in checkpoint (the real widths), its exchange replaced by one that
//! answers every swap with zeros (so no other node is needed, the sums are the node's own partials and the values stay as large as a stream's): the amount of computing is a node's, the numbers are not the ring's. Prints the passes' times per repetition.
//!
//!     cargo run --release -p mesh-model --example qwen36-node-profile -- CHECKPOINT_DIR [--tokens 2048] [--threads 2] [--reps 3]
use mesh_engine::allreduce::{Exchange, Wire, packs};
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::qwen36::CacheKind;
use mesh_engine::qwen36::ring::{Qwen36Node, Writer};
use mesh_model::qwen36::{load_qwen36_mtp, load_qwen36_nodes_with};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const NODES: usize = 16;
const PASS_ROWS: usize = 1024;

/// An exchange whose partners all answer with zeros.
struct Silent;

impl Exchange for Silent {
    fn swap(
        &mut self,
        _partner: usize,
        _send: &[f32],
        recv: &mut [f32],
    ) -> mesh_engine::Result<()> {
        recv.fill(0.);
        Ok(())
    }
    // sums may be in flight, as on the ring: users writing together draft only where they may (PERF-342)
    fn overlaps(&self, _bytes: usize) -> bool {
        true
    }
    fn send_piece(&mut self, _partner: usize, _bytes: &[u8]) -> mesh_engine::Result<()> {
        Ok(())
    }
    fn poll_piece(
        &mut self,
        _partner: usize,
        bytes: &mut [u8],
        filled: &mut usize,
    ) -> mesh_engine::Result<bool> {
        bytes[*filled..].fill(0);
        *filled = bytes.len();
        Ok(true)
    }
    fn recv_piece(&mut self, _partner: usize, bytes: &mut [u8]) -> mesh_engine::Result<()> {
        bytes.fill(0);
        Ok(())
    }
}

/// The ring's network as a model beside one node's real computing (`--net LAT_US`, PERF-342), NOT a measurement of a network: every message leaves through one card of 1 Gbit/s (80 bytes of headers each) and arrives
/// LAT_US after it left; the partners answer zeros and are taken to send when this node does. Groups of four, sums in flight.
struct Modelled {
    lat: Duration,
    card: Instant,
    coming: HashMap<usize, VecDeque<(Instant, usize)>>,
    sent: u64,
}

impl Modelled {
    fn new(lat_us: u64) -> Self {
        Modelled {
            lat: Duration::from_micros(lat_us),
            card: Instant::now(),
            coming: HashMap::new(),
            sent: 0,
        }
    }
    /// A message of `bytes` bytes leaving now, or once the card is free: when it arrives.
    fn leave(&mut self, bytes: usize) -> Instant {
        let start = self.card.max(Instant::now());
        self.card = start + Duration::from_secs_f64((bytes + 80) as f64 * 8e-9);
        self.sent += bytes as u64;
        self.card + self.lat
    }
    fn until(at: Instant) {
        while Instant::now() < at {
            std::hint::spin_loop();
        }
    }
}

impl Exchange for Modelled {
    fn swap(&mut self, _partner: usize, send: &[f32], recv: &mut [f32]) -> mesh_engine::Result<()> {
        let at = self.leave(send.len() * 4);
        Self::until(at);
        recv.fill(0.);
        Ok(())
    }
    fn swap_group(
        &mut self,
        partners: &[usize],
        wire: Wire,
        packed: &[u8],
        send: &[f32],
        received: &mut [f32],
    ) -> mesh_engine::Result<()> {
        let bytes = if packs(wire) {
            packed.len()
        } else {
            send.len() * 4
        };
        let mut at = Instant::now();
        for _ in partners {
            at = self.leave(bytes);
        }
        Self::until(at);
        received.fill(0.);
        Ok(())
    }
    fn radix_for(&self, _bytes: usize) -> usize {
        4
    }
    fn overlaps(&self, _bytes: usize) -> bool {
        true
    }
    fn send_piece(&mut self, partner: usize, bytes: &[u8]) -> mesh_engine::Result<()> {
        let at = self.leave(bytes.len());
        self.coming
            .entry(partner)
            .or_default()
            .push_back((at, bytes.len()));
        Ok(())
    }
    fn poll_piece(
        &mut self,
        partner: usize,
        bytes: &mut [u8],
        filled: &mut usize,
    ) -> mesh_engine::Result<bool> {
        let Some(queue) = self.coming.get_mut(&partner) else {
            return Ok(false);
        };
        match queue.front() {
            Some(&(at, len)) if at <= Instant::now() => {
                assert_eq!(len, bytes.len(), "the model pairs a step's messages");
                bytes.fill(0);
                *filled = bytes.len();
                queue.pop_front();
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    fn recv_piece(&mut self, partner: usize, bytes: &mut [u8]) -> mesh_engine::Result<()> {
        let mut filled = 0;
        while !self.poll_piece(partner, bytes, &mut filled)? {
            std::hint::spin_loop();
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut it = std::env::args().skip(1);
    let checkpoint = PathBuf::from(it.next().ok_or("CHECKPOINT_DIR")?);
    let (mut tokens, mut threads, mut reps) = (2048_usize, 2_usize, 3_usize);
    // the wire the sums are made on: `--wire int4` rounds every sum to the 4-bit blocks the ring sends (the exchange itself answers zeros), else exact 4-byte values
    let wire = if std::env::args().any(|a| a == "--wire-int4") {
        mesh_engine::wire_choice::INT4
    } else {
        Wire::F32
    };
    // `--sweep`: instead of reading, passes of 1, 2, 4, ... rows after a context of 64 tokens, the time a row (what the rows of several users in one pass would cost a node to compute)
    let sweep = std::env::args().any(|a| a == "--sweep");
    // `--users`: instead of reading, 2 to 16 conversations written together (`next_tokens_together`), their rows a part each, in two parts and in one, a row a part and in two parts also computed by lanes
    // (PERF-320), in turn: the computing and the whole pass a row
    let users = std::env::args().any(|a| a == "--users");
    // `--kernels`: every repetition reads twice, the integer kernel reading the codes at every pass (as before PERF-328) and unpacking its blocks signed (the same bits), in turn, the order turned each repetition
    let kernels = std::env::args().any(|a| a == "--kernels");
    // `--lanes`: every repetition reads twice, the passes in two parts as the node program has them and by lanes (PERF-329; the same bits), in turn, the order turned each repetition
    let lanes = std::env::args().any(|a| a == "--lanes");
    // `--drafted K`: 2 and 3 conversations writing together (`write_round_together`), each drafting K tokens of its own head a round (forced), against a token each; the drafted rounds without lanes, with the heads
    // one after the other and as the program makes them (lanes, heads a step at a time together), in turn (PERF-341, PERF-342). `--net LAT_US` writes on the modelled network. Needs a checkpoint with a draft head.
    // `--long`: one conversation writing, on the modelled network (`--net`, 130 us unless told): rounds of 0 to 15 drafts that are all taken, as drafts copied from the sequence (PERF-343), against a round of three
    // head drafts, and the same round after the head fell behind by copied rows. Rows a part each, sums in flight. Needs a checkpoint with a draft head.
    let long = std::env::args().any(|a| a == "--long");
    let net = std::env::args()
        .skip_while(|a| a != "--net")
        .nth(1)
        .map(|v| v.parse::<u64>())
        .transpose()?;
    let drafted = std::env::args()
        .skip_while(|a| a != "--drafted")
        .nth(1)
        .and_then(|v| v.parse::<usize>().ok());
    while let Some(flag) = it.next() {
        if flag == "--drafted" {
            it.next();
            continue;
        }
        if flag == "--wire-int4"
            || flag == "--sweep"
            || flag == "--users"
            || flag == "--kernels"
            || flag == "--lanes"
            || flag == "--long"
        {
            continue;
        }
        if flag == "--context" || flag == "--net" {
            it.next();
            continue;
        }
        let value: usize = it.next().ok_or("a flag needs a value")?.parse()?;
        match flag.as_str() {
            "--tokens" => tokens = value,
            "--threads" => threads = value,
            "--reps" => reps = value,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let mut node: Qwen36Node = load_qwen36_nodes_with(&checkpoint, NODES, &[0], true)?
        .pop()
        .ok_or("no node")?;
    if drafted.is_some() || long {
        node.add_draft_head(
            &load_qwen36_mtp(&checkpoint)?.ok_or("the checkpoint has no draft head")?,
        )?;
    }
    node = node
        .with_integer_stack(IntParts::BASE)?
        .with_more_integers(true, true, true)?;
    node.set_cache_kind(CacheKind::Int8)?;
    node.set_threads(threads);
    let mut state = 0x9e37_79b9_u64;
    let prompt: Vec<u32> = (0..tokens)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 4096) as u32
        })
        .collect();
    if let Some(drafts) = drafted {
        const ROUNDS: usize = 24;
        for count in [2_usize, 3] {
            node.reset();
            let mut held: Vec<_> = (0..count).map(|_| node.empty_sequence()).collect();
            for (k, sequence) in held.iter_mut().enumerate() {
                node.swap_sequence(sequence)?;
                node.forward_read(&prompt[k * 16..k * 16 + 16], &mut Silent, wire)?;
                node.swap_sequence(sequence)?;
            }
            // (name, drafts each, lanes, the heads a step at a time together)
            let ways = [
                ("a token each", 0, true, true),
                ("drafting, no lanes", drafts, false, true),
                ("drafting, heads in turn", drafts, true, false),
                ("drafting", drafts, true, true),
            ];
            let mut seen: Vec<Vec<[f64; 5]>> = ways.iter().map(|_| Vec::new()).collect();
            for rep in 0..reps {
                for i in 0..ways.len() {
                    let at = (rep + i) % ways.len();
                    let (_, each, lanes, heads) = ways[at];
                    node.set_drafts_together(each, each);
                    node.set_forced_drafts((each > 0).then_some(each));
                    node.set_lanes(lanes);
                    node.set_heads_together(heads);
                    let _ = node.take_times();
                    let mut modelled = net.map(Modelled::new);
                    let began = Instant::now();
                    for round in 0..ROUNDS {
                        let mut writers: Vec<Writer> = held
                            .iter_mut()
                            .enumerate()
                            .map(|(k, sequence)| Writer {
                                held: sequence,
                                token: prompt[(round * count + k) % prompt.len()],
                                most: 64,
                                stop: &[],
                            })
                            .collect();
                        match modelled.as_mut() {
                            Some(link) => node.write_round_together(&mut writers, link, wire)?,
                            None => node.write_round_together(&mut writers, &mut Silent, wire)?,
                        };
                    }
                    let wall = began.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64;
                    let t = node.take_times();
                    let a_round = |d: Duration| d.as_secs_f64() * 1e3 / ROUNDS as f64;
                    seen[at].push([
                        wall,
                        a_round(t.mixer) + a_round(t.experts),
                        a_round(t.draft),
                        t.rows as f64 / ROUNDS as f64,
                        modelled.map_or(0., |m| m.sent as f64 / 1e3 / ROUNDS as f64),
                    ]);
                }
            }
            for ((name, ..), mut runs) in ways.iter().zip(seen) {
                runs.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let ([wall, layers, head, rows, kb], middle) = (runs[0], runs[runs.len() / 2]);
                let sent = if net.is_some() {
                    format!(", {kb:.0} KB sent")
                } else {
                    String::new()
                };
                println!(
                    "{count} conversations, {name:23}: a round {wall:6.2} ms (middle {:6.2}): layers {layers:6.2} ({:.2} a row of {rows:.1}), draft heads {head:5.2} (middle {:5.2}){sent}",
                    middle[0],
                    layers / rows,
                    middle[2]
                );
            }
        }
        return Ok(());
    }
    if long {
        return long_rounds(
            &mut node,
            &prompt,
            std::env::args()
                .skip_while(|a| a != "--context")
                .nth(1)
                .and_then(|v| v.parse().ok())
                .unwrap_or(64),
            net.unwrap_or(130),
            wire,
            reps,
        );
    }
    if users {
        const STEPS: usize = 24;
        for count in [2_usize, 4, 8, 16] {
            node.reset();
            let mut held: Vec<_> = (0..count).map(|_| node.empty_sequence()).collect();
            for (k, sequence) in held.iter_mut().enumerate() {
                node.swap_sequence(sequence)?;
                node.forward_read(&prompt[k * 16..k * 16 + 16], &mut Silent, wire)?;
                node.swap_sequence(sequence)?;
            }
            let mut ways = vec![
                (count, false),
                (count, true),
                (2, false),
                (2, true),
                (1, false),
            ];
            ways.dedup();
            let mut best = vec![(f64::MAX, 0., 0., f64::MAX); ways.len()];
            for rep in 0..reps {
                // the order of the ways turns, so that a drifting machine favours none
                for i in 0..ways.len() {
                    let at = (rep + i) % ways.len();
                    node.set_together_parts(Some(ways[at].0));
                    node.set_lanes(ways[at].1);
                    let _ = node.take_times();
                    for step in 0..STEPS {
                        let mut rows: Vec<_> = held
                            .iter_mut()
                            .enumerate()
                            .map(|(k, sequence)| {
                                (sequence, prompt[(step * count + k) % prompt.len()])
                            })
                            .collect();
                        node.next_tokens_together(&mut rows, &mut Silent, wire)?;
                    }
                    let t = node.take_times();
                    let a_row =
                        |d: std::time::Duration| d.as_secs_f64() * 1e3 / (STEPS * count) as f64;
                    let this = (
                        a_row(t.mixer) + a_row(t.experts),
                        a_row(t.mixer),
                        a_row(t.experts),
                        a_row(t.total),
                    );
                    if this.3 < best[at].3 {
                        best[at] = this;
                    }
                }
            }
            for ((parts, lanes), (all, mixer, experts, total)) in ways.iter().zip(best) {
                println!(
                    "{count:>2} conversations in {parts:>2} part(s){}: the pass {total:.3} ms a row; computing {all:.3} (mixer {mixer:.3}, experts {experts:.3})",
                    if *lanes { ", by lanes" } else { "          " }
                );
            }
        }
        return Ok(());
    }
    if sweep {
        // `--context N`: the context the passes follow (64 unless told); beyond a split attention's length the rows of a pass read the node's positions together
        let context = std::env::args()
            .skip_while(|a| a != "--context")
            .nth(1)
            .and_then(|v| v.parse().ok())
            .unwrap_or(64_usize);
        let total = tokens.min(512).min(prompt.len().saturating_sub(context));
        let most = if context > 4096 { 4 } else { 512 };
        for rows in [1_usize, 2, 4, 8, 16, 32, 128, 512]
            .into_iter()
            .filter(|&r| r <= most)
        {
            let mut best: Option<(f64, f64, f64, f64)> = None;
            for _ in 0..reps {
                node.reset();
                for chunk in prompt[..context].chunks(PASS_ROWS) {
                    node.forward_read(chunk, &mut Silent, wire)?;
                }
                let _ = node.take_times();
                for chunk in prompt[context..context + total].chunks(rows) {
                    node.forward_read(chunk, &mut Silent, wire)?;
                }
                let t = node.take_times();
                let a_row = |d: std::time::Duration| d.as_secs_f64() * 1e3 / total as f64;
                let this = (
                    a_row(t.total),
                    a_row(t.mixer),
                    a_row(t.experts),
                    a_row(t.exchange),
                );
                if best.is_none_or(|b| this.0 < b.0) {
                    best = Some(this);
                }
            }
            if let Some((all, mixer, experts, exchange)) = best {
                println!(
                    "passes of {rows:>3} row(s): {all:.3} ms a row; mixer {mixer:.3}, experts {experts:.3}, sums' work {exchange:.3}"
                );
            }
        }
        return Ok(());
    }
    let mut times = [Vec::new(), Vec::new()];
    for rep in 0..reps {
        let ways: &[bool] = if !kernels && !lanes {
            &[true]
        } else if rep % 2 == 0 {
            &[false, true]
        } else {
            &[true, false]
        };
        for &new in ways {
            if lanes {
                node.set_read_parts(2);
                node.set_read_lanes(new);
            } else {
                mesh_engine::intmat::set_signed(new);
            }
            node.reset();
            let _ = node.take_times();
            let began = Instant::now();
            for chunk in prompt.chunks(PASS_ROWS) {
                node.forward_read(chunk, &mut Silent, wire)?;
            }
            let wall = began.elapsed().as_secs_f64();
            let t = node.take_times();
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let way = if lanes {
                if new { ", by lanes" } else { ", in two parts" }
            } else if !kernels {
                ""
            } else if new {
                ", blocks signed"
            } else {
                ", codes"
            };
            println!(
                "rep {rep}{way}: {tokens} tokens in {wall:.2} s alone; mixer {:.0} ms, experts {:.0} ms, exchange {:.0} ms, total {:.0} ms",
                ms(t.mixer),
                ms(t.experts),
                ms(t.exchange),
                ms(t.total)
            );
            times[usize::from(new)].push(wall);
        }
    }
    if kernels || lanes {
        for (way, mut all) in if lanes {
            ["in two parts", "by lanes"]
        } else {
            ["codes", "blocks signed"]
        }
        .iter()
        .zip(times)
        {
            all.sort_by(f64::total_cmp);
            println!(
                "{way}: best {:.2} s, middle {:.2} s",
                all[0],
                all[all.len() / 2]
            );
        }
    }
    Ok(())
}

/// `--long`: what the model writes alone is the continuation every round below is given as drafts, so that all of them are taken.
fn long_rounds(
    node: &mut Qwen36Node,
    prompt: &[u32],
    context: usize,
    lat_us: u64,
    wire: Wire,
    reps: usize,
) -> Result<()> {
    const WRITTEN: usize = 240;
    let mut link = Modelled::new(lat_us);
    node.set_round_flight(Some(true));
    let from_context = |node: &mut Qwen36Node, link: &mut Modelled| -> Result<()> {
        node.reset();
        for chunk in prompt[..context].chunks(PASS_ROWS) {
            node.forward_read(chunk, link, wire)?;
        }
        Ok(())
    };
    node.reset();
    node.set_drafting(false)?;
    from_context(node, &mut link)?;
    let mut said = vec![prompt[context]];
    while said.len() < 1024 {
        let (next, _) = node.next_after_drafts(said[said.len() - 1], &[], &mut link, wire)?;
        said.push(next[0]);
    }
    const COPIED: [usize; 7] = [0, 1, 3, 5, 7, 11, 15];
    // rows of copied rounds the head has not read when it next drafts (0: the round follows one of its own)
    const BEHIND: [usize; 4] = [0, 8, 16, 48];
    let mut copied = [(); 7].map(|_| Vec::new());
    let mut head = [(); 4].map(|_| Vec::new());
    for rep in 0..reps {
        for step in 0..COPIED.len() {
            let at = (rep + step) % COPIED.len();
            let drafts = COPIED[at];
            // the head reads nothing meanwhile: its part is measured below
            node.reset();
            node.set_drafting(false)?;
            from_context(node, &mut link)?;
            let (mut i, mut rounds, sent) = (0, 0, link.sent);
            let _ = node.take_times();
            let began = Instant::now();
            while i + drafts < WRITTEN {
                let (next, _) =
                    node.next_after_drafts(said[i], &said[i + 1..i + 1 + drafts], &mut link, wire)?;
                assert_eq!(
                    next[..],
                    said[i + 1..i + 2 + drafts],
                    "the continuation, drafted, is taken whole"
                );
                i += drafts + 1;
                rounds += 1;
            }
            let wall = began.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            let t = node.take_times();
            let a_round = |d: Duration| d.as_secs_f64() * 1e3 / rounds as f64;
            copied[at].push([
                wall,
                a_round(t.mixer) + a_round(t.experts),
                (link.sent - sent) as f64 / 1e3 / rounds as f64,
            ]);
        }
        for step in 0..BEHIND.len() {
            let at = (rep + step) % BEHIND.len();
            let behind = BEHIND[at];
            node.reset();
            node.set_drafting(true)?;
            node.set_forced_drafts(Some(3));
            from_context(node, &mut link)?;
            // the first round reads the context's rows the head has not: not timed
            let (mut i, mut times) = (0, Vec::new());
            for round in 0..13 {
                let mut owed = 0;
                while owed < behind {
                    let (next, _) =
                        node.next_after_drafts(said[i], &said[i + 1..i + 8], &mut link, wire)?;
                    i += next.len();
                    owed += next.len();
                }
                let began = Instant::now();
                let next = node
                    .draft_round(said[i], 64, &[], &mut link, wire)?
                    .ok_or("a forced round was not made")?;
                let took = began.elapsed().as_secs_f64() * 1e3;
                assert_eq!(
                    next[..],
                    said[i + 1..i + 1 + next.len()],
                    "drafts change no token"
                );
                i += next.len();
                if round > 0 {
                    times.push(took);
                }
            }
            node.set_forced_drafts(None);
            times.sort_by(f64::total_cmp);
            head[at].push(times[times.len() / 2]);
        }
    }
    println!(
        "one conversation after {context} tokens, modelled card 1 Gbit/s and {lat_us} us, {reps} repetition(s), ms a round: best (middle)"
    );
    for (drafts, mut runs) in COPIED.iter().zip(copied) {
        runs.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let ([wall, layers, kb], middle) = (runs[0], runs[runs.len() / 2]);
        println!(
            "{drafts:>2} drafts, all taken, no head: {wall:7.2} ({:7.2}); layers {layers:6.2}; {:5.2} a token written; {kb:.0} KB sent",
            middle[0],
            wall / (drafts + 1) as f64
        );
    }
    for (behind, mut runs) in BEHIND.iter().zip(head) {
        runs.sort_by(f64::total_cmp);
        println!(
            "a round of 3 head drafts, the head {behind:>2} copied rows behind: {:7.2} ({:7.2})",
            runs[0],
            runs[runs.len() / 2]
        );
    }
    Ok(())
}
