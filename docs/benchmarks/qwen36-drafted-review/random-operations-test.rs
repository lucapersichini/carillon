//! The review's random test (PERF-342; not part of the workspace: copy it into crates/mesh-model/tests and run with REVIEW_SEEDS=12): random operations on several conversations of one ring (written together with drafts, served as turns beside long reads, written alone, saved points gone back to, saved and loaded),
//! each conversation's tokens compared with the same operations made on it alone with drafting off.
use mesh_engine::allreduce::Wire;
use mesh_engine::nemotron_ring::{Conversation, channel_links};
use mesh_engine::qwen36::CacheKind;
use mesh_engine::qwen36::ring::{Qwen36Conversations, Qwen36Node};
use mesh_model::qwen36::load_qwen36_nodes_with;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const INT4: Wire = Wire::Fine(mesh_engine::fine::Fine { kind: mesh_engine::fine::Kind::Int4, block: 16 });
const CONVS: usize = 4;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen36-tiny")
}

fn on_ring<T: Send>(nodes: &mut [Qwen36Node], f: impl Fn(&mut Qwen36Node, &mut mesh_engine::nemotron_ring::ChannelLinks) -> T + Sync) -> Vec<T> {
    let n = nodes.len();
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = nodes.iter_mut().zip(channel_links(n)).map(|(node, mut link)| scope.spawn(move || f(node, &mut link))).collect();
        handles.into_iter().map(|h| h.join().expect("a node of the ring panicked")).collect()
    })
}

#[derive(Clone, Copy)]
struct Setup {
    nodes: usize,
    split: Option<usize>,
    wire: Wire,
    int8: bool,
    threads: usize,
    flight: bool,
    forced: Option<usize>,
    window: Option<usize>,
    lanes: bool,
}

fn build(s: Setup) -> Vec<Qwen36Node> {
    let weights = mesh_model::qwen36::load_qwen36_mtp(&fixture()).unwrap().expect("a draft head");
    let mut nodes = load_qwen36_nodes_with(&fixture(), s.nodes, &(0..s.nodes).collect::<Vec<_>>(), s.split.is_some()).unwrap();
    for node in &mut nodes {
        if let Some(from) = s.split {
            node.set_attention_split_from(from).unwrap();
        }
        if s.int8 {
            node.set_cache_kind(CacheKind::Int8).unwrap();
        }
        node.add_draft_head(&weights).unwrap();
    }
    nodes
}

fn wired(s: Setup, node: &mut Qwen36Node, link: &mut mesh_engine::nemotron_ring::ChannelLinks) {
    if s.wire == INT4 {
        link.set_radix(4);
        link.set_radix_up_to(6 * 40);
    }
    node.set_threads(s.threads);
}

#[derive(Clone, Debug)]
enum Op {
    Reply { k: usize, ids: Vec<u32>, most: usize, stop: Vec<u32> },
    Together { which: Vec<(usize, usize)>, stop: Vec<u32> },
    Serve { turns: Vec<(usize, Vec<u32>, usize, Vec<u32>)>, seed: u64 },
    Mark { k: usize },
    Back { k: usize },
    SaveLoad { k: usize },
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n.max(1)
    }
    fn ids(&mut self, n: usize) -> Vec<u32> {
        // few distinct tokens, so that texts repeat and stops come
        (0..n).map(|_| self.next(40) as u32).collect()
    }
}

fn script(seed: u64, length: usize) -> Vec<Op> {
    let mut r = Rng(seed);
    let mut marked = [false; CONVS];
    let mut ops: Vec<Op> = (0..CONVS).map(|k| { let n = 6 + r.next(30); Op::Reply { k, ids: r.ids(n), most: 1 + r.next(3), stop: vec![] } }).collect();
    let stops = |r: &mut Rng| -> Vec<u32> { if r.next(3) == 0 { (0..6).map(|_| r.next(128) as u32).collect() } else { vec![] } };
    while ops.len() < length {
        match r.next(10) {
            0..=3 => {
                let count = if r.next(3) == 0 { 3 } else { 2 };
                let first = r.next(CONVS);
                let which = (0..count).map(|i| ((first + i) % CONVS, 1 + r.next(14))).collect();
                ops.push(Op::Together { which, stop: stops(&mut r) });
            }
            4..=5 => {
                let count = 1 + r.next(4);
                let first = r.next(CONVS);
                let turns = (0..count).map(|i| {
                    let n = match r.next(4) { 0 => 0, 1 => 40 + r.next(60), _ => 1 + r.next(6) };
                    ((first + i) % CONVS, r.ids(n), 1 + r.next(12), stops(&mut r))
                }).collect();
                ops.push(Op::Serve { turns, seed: r.next(1 << 20) as u64 });
            }
            6 => {
                let k = r.next(CONVS);
                let n = r.next(8);
                ops.push(Op::Reply { k, ids: r.ids(n), most: 1 + r.next(6), stop: stops(&mut r) });
            }
            7 => {
                let k = r.next(CONVS);
                marked[k] = true;
                ops.push(Op::Mark { k });
            }
            8 => {
                let k = r.next(CONVS);
                if marked[k] {
                    ops.push(Op::Back { k });
                }
            }
            _ => {
                let k = r.next(CONVS);
                marked[k] = false;
                ops.push(Op::SaveLoad { k });
            }
        }
    }
    ops
}

/// Each conversation's operations alone, drafting off: (the tokens written, the whole text at each written token for the known drafts).
fn alone(s: Setup, ops: &[Op], k: usize) -> (Vec<u32>, HashMap<(usize, u32), Vec<u32>>) {
    let mine: Vec<Op> = ops.iter().filter_map(|op| match op {
        Op::Reply { k: j, .. } | Op::Mark { k: j } | Op::Back { k: j } if *j == k => Some(op.clone()),
        Op::Together { which, stop } => which.iter().find(|w| w.0 == k).map(|w| Op::Reply { k, ids: vec![], most: w.1, stop: stop.clone() }),
        Op::Serve { turns, .. } => turns.iter().find(|t| t.0 == k).map(|t| Op::Reply { k, ids: t.1.clone(), most: t.2, stop: t.3.clone() }),
        _ => None,
    }).collect();
    let got = on_ring(&mut build(s), |node, link| {
        wired(s, node, link);
        node.set_drafting(false).unwrap();
        let mut talk = Conversation::<Qwen36Node>::new(16);
        let (mut out, mut text, mut known) = (Vec::new(), Vec::new(), HashMap::new());
        let mut marks: Vec<usize> = Vec::new();
        let mut saved_text = Vec::new();
        for op in &mine {
            match op {
                Op::Reply { ids, most, stop, .. } => {
                    if ids.is_empty() && talk.pending().is_none() {
                        continue;
                    }
                    text.extend_from_slice(ids);
                    let from = text.len();
                    let mut new = Vec::new();
                    talk.reply(node, ids, *most, stop, link, s.wire, &mut |t| new.push(t)).unwrap();
                    out.extend_from_slice(&new);
                    text.extend_from_slice(&new);
                    for i in from..text.len() {
                        let next: Vec<u32> = text[i + 1..text.len().min(i + 4)].to_vec();
                        known.insert((i, text[i]), next);
                    }
                }
                Op::Mark { .. } => {
                    marks = vec![talk.mark(node)];
                    saved_text = text.clone();
                }
                Op::Back { .. } => {
                    talk.back(node, marks[0]).unwrap();
                    text = saved_text.clone();
                }
                _ => {}
            }
        }
        (out, known)
    });
    got.into_iter().next().unwrap()
}

fn together(s: Setup, ops: &[Op], known: Arc<HashMap<(usize, u32), Vec<u32>>>) -> (Vec<Vec<u32>>, usize, usize) {
    let got = on_ring(&mut build(s), |node, link| {
        wired(s, node, link);
        node.set_forced_drafts(s.forced);
        node.set_gating(false);
        node.set_round_flight(Some(s.flight));
        node.set_draft_window(s.window);
        node.set_lanes(s.lanes);
        node.set_drafts_together(3, 3);
        node.set_drafts_known(Some(known.clone()));
        node.set_certainty(true);
        let mut held = Qwen36Conversations::new(16, false, CONVS + 1);
        held.set_read_piece(5);
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); CONVS];
        let mut marks: Vec<usize> = vec![0; CONVS];
        for op in ops {
            match op {
                Op::Reply { k, ids, most, stop } => {
                    held.switch(node, *k).unwrap();
                    if ids.is_empty() && held.talk().pending().is_none() {
                        continue;
                    }
                    held.talk().reply(node, ids, *most, stop, link, s.wire, &mut |t| out[*k].push(t)).unwrap();
                }
                Op::Together { which, stop } => {
                    if which.iter().any(|w| held.refuses_writing(w.0).is_some()) {
                        // not all have a token pending: each that has writes alone, as the reference does
                        for &(k, most) in which {
                            held.switch(node, k).unwrap();
                            if held.talk().pending().is_some() {
                                held.talk().reply(node, &[], most, stop, link, s.wire, &mut |t| out[k].push(t)).unwrap();
                            }
                        }
                        continue;
                    }
                    held.write_together(node, which, stop, link, s.wire, &mut |k, t| out[k].push(t)).unwrap();
                }
                Op::Serve { turns, seed } => {
                    let mut later = Vec::new();
                    for (n, (k, ids, most, stop)) in turns.iter().enumerate() {
                        let pending = held.state_of(node, *k).is_some_and(|s| s.1);
                        if ids.is_empty() && !pending {
                            continue;
                        }
                        if n >= 2 && seed % 2 == 0 {
                            later.push((*k, ids.clone(), *most, stop.clone()));
                        } else {
                            held.take_up(node, *k, ids, *most, stop).unwrap();
                        }
                    }
                    let mut step = 0_u64;
                    while held.serving() > 0 || !later.is_empty() {
                        if step == 1 + seed % 3 || held.serving() == 0 {
                            for (k, ids, most, stop) in later.drain(..) {
                                held.take_up(node, k, &ids, most, &stop).unwrap();
                            }
                        }
                        if held.serving() > 0 {
                            held.serve_step(node, (seed >> (step % 16)) & 1 == 1, link, s.wire, &mut |k, t| out[k].push(t)).unwrap();
                        }
                        step += 1;
                        assert!(step < 2000, "the turns end");
                    }
                }
                Op::Mark { k } => {
                    held.switch(node, *k).unwrap();
                    marks[*k] = held.talk().mark(node);
                }
                Op::Back { k } => {
                    held.switch(node, *k).unwrap();
                    held.talk().back(node, marks[*k]).unwrap();
                }
                Op::SaveLoad { k } => {
                    held.switch(node, *k).unwrap();
                    let mut bytes = Vec::new();
                    node.save_talk(held.talk(), "review", &mut bytes).unwrap();
                    node.reset();
                    held.talk().reset(node);
                    let stored = node.read_talk("review", &mut &bytes[..]).unwrap();
                    node.load_talk(held.talk(), stored);
                }
            }
        }
        let judged = node.take_certainties();
        (out, judged.len(), judged.iter().filter(|j| j.2).count())
    });
    assert!(got.iter().all(|g| g == &got[0]), "the nodes disagree");
    got.into_iter().next().unwrap()
}

#[test]
fn random_operations_with_drafts_together_write_what_each_writes_alone() {
    let setups = [
        Setup { nodes: 2, split: None, wire: Wire::F32, int8: false, threads: 2, flight: false, forced: Some(3), window: None, lanes: true },
        Setup { nodes: 4, split: None, wire: INT4, int8: false, threads: 2, flight: true, forced: None, window: Some(12), lanes: true },
        Setup { nodes: 4, split: Some(40), wire: INT4, int8: false, threads: 2, flight: true, forced: Some(2), window: None, lanes: true },
        Setup { nodes: 4, split: Some(70), wire: INT4, int8: true, threads: 3, flight: true, forced: None, window: Some(48), lanes: true },
        Setup { nodes: 4, split: None, wire: INT4, int8: true, threads: 2, flight: true, forced: Some(2), window: Some(20), lanes: true },
        Setup { nodes: 8, split: Some(24), wire: Wire::F32, int8: true, threads: 1, flight: false, forced: Some(1), window: Some(9), lanes: false },
        // PERF-342: no window (every waiting row read before drafting), heads below and beyond the split
        Setup { nodes: 4, split: Some(60), wire: INT4, int8: false, threads: 2, flight: true, forced: Some(2), window: Some(0), lanes: true },
        Setup { nodes: 8, split: Some(300), wire: INT4, int8: true, threads: 2, flight: true, forced: None, window: Some(0), lanes: true },
    ];
    let seeds: u64 = std::env::var("REVIEW_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let (mut drafts, mut taken, mut tokens) = (0, 0, 0);
    for (n, &s) in setups.iter().enumerate() {
        for seed in 0..seeds {
            let ops = script(seed * 97 + n as u64 * 13 + 5, 36);
            let mut known = HashMap::new();
            let want: Vec<Vec<u32>> = (0..CONVS).map(|k| {
                let (out, more) = alone(s, &ops, k);
                known.extend(more);
                out
            }).collect();
            // one known draft in seven is spoiled
            let mut spoil = Rng(seed + 1);
            let mut keys: Vec<(usize, u32)> = known.keys().copied().collect();
            keys.sort_unstable();
            for key in keys {
                let next: &mut Vec<u32> = known.get_mut(&key).unwrap();
                if !next.is_empty() && spoil.next(7) == 0 {
                    let at = spoil.next(next.len());
                    next[at] = (next[at] + 1) % 128;
                }
            }
            let (got, d, t) = together(s, &ops, Arc::new(known));
            (drafts, taken) = (drafts + d, taken + t);
            for k in 0..CONVS {
                tokens += want[k].len();
                let at = got[k].iter().zip(&want[k]).position(|(a, b)| a != b);
                assert!(got[k] == want[k], "setup {n}, seed {seed}, conversation {k}: differs at {at:?} ({} against {} tokens)\n{ops:?}", got[k].len(), want[k].len());
            }
            println!("setup {n} seed {seed}: ok ({} ops, drafts judged {d}, taken {t})", ops.len());
        }
    }
    println!("in all {tokens} tokens, drafts judged {drafts}, taken {taken}");
}
