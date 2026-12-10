//! The Qwen3.5/3.6 text model cut into the nodes of a ring (`mesh_engine::qwen36::ring`) against the same model in one process (itself checked against the reference's code, `qwen36_tiny.rs`), on the tiny checkpoint:
//! rings of 1, 2, 4 and 8 nodes as threads of this process, passes cut in pieces, a conversation with saved points (ADR 0103, step 3). The 4-byte wire.
use mesh_engine::allreduce::Wire;
use mesh_engine::choice::Choice;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::{Conversation, channel_links, lookup_guess};
use mesh_engine::qwen36::ring::{Qwen36Node, forward_in_threads, forward_in_threads_by};
use mesh_engine::qwen36::{CacheKind, Qwen36Model, Qwen36Trace};
use mesh_model::nemotron::SafetensorsDir;
use mesh_model::qwen36::{
    join_qwen36_bundles, load_qwen36_bundle, load_qwen36_bundles, load_qwen36_model,
    load_qwen36_nodes_with, load_qwen36_ring, qwen36_node_files, write_qwen36_bundles,
    write_qwen36_bundles_with,
};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen36-tiny")
}

fn model() -> Qwen36Model {
    load_qwen36_model(&fixture()).expect("the tiny checkpoint loads")
}

fn ring(n: usize) -> Vec<Qwen36Node> {
    load_qwen36_ring(&fixture(), n).expect("the ring's nodes are built")
}

/// The ring with the full attention's positions split among the nodes of a key/value head from that context length on, or not split.
fn ring_of(n: usize, split: Option<usize>) -> Vec<Qwen36Node> {
    let mut nodes =
        load_qwen36_nodes_with(&fixture(), n, &(0..n).collect::<Vec<_>>(), split.is_some())
            .expect("the ring's nodes are built");
    if let Some(from) = split {
        nodes
            .iter_mut()
            .for_each(|node| node.set_attention_split_from(from).unwrap());
    }
    nodes
}

fn ids() -> Vec<u32> {
    let reference = SafetensorsDir::open_file(&fixture().join("reference.safetensors")).unwrap();
    reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect()
}

const VOCAB: usize = 128;

/// The 4-bit integer wire.
const INT4: Wire = Wire::Fine(mesh_engine::fine::Fine {
    kind: mesh_engine::fine::Kind::Int4,
    block: 16,
});

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
}

fn argmax(v: &[f32]) -> u32 {
    (0..v.len()).fold(0, |best, i| if v[i] > v[best] { i } else { best }) as u32
}

/// Every node of a ring runs `f` on its share, linked to the others by channels; the nodes' results in their order.
fn on_ring<T: Send>(
    nodes: &mut [Qwen36Node],
    f: impl Fn(&mut Qwen36Node, &mut mesh_engine::nemotron_ring::ChannelLinks) -> T + Sync,
) -> Vec<T> {
    let n = nodes.len();
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| scope.spawn(move || f(node, &mut link)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    })
}

/// The split itself: on the same input every layer of a ring gives what the layer in one process gives, apart from the order the shares' partial outputs are added in.
#[test]
fn every_layer_of_a_ring_gives_on_the_same_input_what_one_process_gives() {
    let ids = ids();
    let mut trace = Qwen36Trace::default();
    model().forward(&ids, Some(&mut trace)).unwrap();
    for n in [2, 4, 8] {
        let seen = on_ring(&mut ring(n), |node, link| {
            let mut seen = Vec::new();
            node.read_given(&ids, &trace.blocks, &mut seen, link, Wire::F32)
                .unwrap();
            seen
        });
        assert!(
            seen.iter().all(|s| s == &seen[0]),
            "{n} nodes hold different streams"
        );
        let gaps: Vec<f32> = seen[0]
            .iter()
            .zip(&trace.blocks)
            .map(|(a, b)| worst(a, b))
            .collect();
        println!(
            "{n} nodes, per layer on the same input: {}",
            gaps.iter()
                .map(|g| format!("{g:.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        assert!(gaps.iter().all(|&g| g < 2e-5), "{n} nodes: {gaps:?}");
    }
}

#[test]
fn a_ring_of_any_size_gives_the_logits_of_the_model_in_one_process() {
    let ids = ids();
    let want = model().forward(&ids, None).unwrap();
    for n in [1, 2, 4, 8] {
        let mut nodes = ring(n);
        let got = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
        // a ring adds the shares' partial outputs in another order, and this tiny model amplifies the rounding from layer to layer (the layer by layer test above is the one that finds a fault in the split)
        let whole = worst(&got, &want);
        let other_tokens = got
            .chunks(VOCAB)
            .zip(want.chunks(VOCAB))
            .filter(|(a, b)| argmax(a) != argmax(b))
            .count();
        println!("{n} nodes: logits differ by {whole:.1e}; {other_tokens} other top tokens");
        if n == 1 {
            assert!(
                got == want,
                "a ring of one node is the model in one process, bit for bit"
            );
        }
        assert!(
            whole < 2e-3 && other_tokens == 0,
            "{n} nodes: {whole} {other_tokens}"
        );
    }
}

#[test]
fn a_ring_whose_nodes_hold_only_their_rows_of_the_embedding_gives_the_same_bits() {
    let ids = ids();
    for n in [2, 4, 8] {
        let want = forward_in_threads(&mut ring(n), &ids, Wire::F32).unwrap();
        let mut nodes: Vec<Qwen36Node> = ring(n)
            .into_iter()
            .map(Qwen36Node::split_embedding)
            .collect();
        assert!(
            nodes
                .iter()
                .all(|node| node.embedding_bytes() == VOCAB / n * 64 * 2)
        );
        assert!(
            forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap() == want,
            "{n} nodes"
        );
    }
}

#[test]
fn nodes_read_from_their_files_give_the_bits_of_the_ring_built_from_the_checkpoint() {
    let ids = ids();
    let want = forward_in_threads(&mut ring(4), &ids, Wire::F32).unwrap();
    for split in [false, true] {
        let out = std::env::temp_dir().join(format!(
            "mesh-qwen36-bundles-{}-{split}",
            std::process::id()
        ));
        let mut layers = 0;
        let cfg = write_qwen36_bundles(&fixture(), 4, &out, split, |_| layers += 1).unwrap();
        assert_eq!(layers, cfg.blocks.len());
        let mut nodes: Vec<Qwen36Node> = (0..4)
            .map(|me| load_qwen36_bundle(&out.join(format!("node-{me:02}-of-04.bundle"))).unwrap())
            .collect();
        assert!(
            nodes
                .iter()
                .enumerate()
                .all(|(me, node)| node.place() == (me, 4)
                    && node.embedding_bytes() == VOCAB / if split { 4 } else { 1 } * 64 * 2)
        );
        assert!(
            forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap() == want,
            "split embedding: {split}"
        );
        // a file cut short, or with something after its end, is refused
        let path = out.join("node-00-of-04.bundle");
        let mut bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 100]).unwrap();
        assert!(load_qwen36_bundle(&path).is_err());
        bytes.push(0);
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_qwen36_bundle(&path).is_err());
        std::fs::remove_dir_all(&out).unwrap();
    }
}

#[test]
fn a_sequence_cut_into_passes_gives_the_same_bits() {
    let ids = ids();
    let want = forward_in_threads(&mut ring(4), &ids, Wire::F32).unwrap();
    let mut nodes = ring(4);
    let mut got = Vec::new();
    for piece in [&ids[..1], &ids[1..8], &ids[8..64], &ids[64..65], &ids[65..]] {
        got.extend(forward_in_threads(&mut nodes, piece, Wire::F32).unwrap());
    }
    assert!(got == want);
    assert!(nodes.iter().all(|n| n.positions() == ids.len()));
}

#[test]
fn a_conversation_reads_only_what_is_added_and_goes_back_to_saved_points() {
    let ids = ids();
    let (start, more) = ids.split_at(40);
    let more = &more[..12];
    for n in [1, 4] {
        let written = on_ring(&mut ring(n), |node, link| {
            let write = |talk: &mut Conversation<Qwen36Node>,
                         node: &mut Qwen36Node,
                         link: &mut _,
                         text: &[u32],
                         tokens: usize| {
                let mut out = Vec::new();
                talk.reply(node, text, tokens, &[], link, Wire::F32, &mut |t| {
                    out.push(t)
                })
                .unwrap();
                out
            };
            let mut talk = Conversation::<Qwen36Node>::new(16);
            let at_once = write(&mut talk, node, link, &ids[..52], 6);
            talk.reset(node);
            talk.read(node, start, link, Wire::F32).unwrap();
            let point = talk.mark(node);
            let in_turns = write(&mut talk, node, link, more, 6);
            // something else from the saved point, then the same again from it
            talk.back(node, point).unwrap();
            let other = write(&mut talk, node, link, &ids[70..79], 5);
            talk.back(node, point).unwrap();
            let again = write(&mut talk, node, link, more, 6);
            // writing on is writing longer
            talk.back(node, point).unwrap();
            let mut tail = write(&mut talk, node, link, &ids[70..79], 3);
            tail.extend(write(&mut talk, node, link, &[], 2));
            (at_once, in_turns, other, again, tail)
        });
        let (at_once, in_turns, other, again, tail) = &written[0];
        assert!(
            written.iter().all(|w| w == &written[0]),
            "{n} nodes disagree"
        );
        assert_eq!(in_turns, at_once, "{n} nodes: read in two turns");
        assert_eq!(again, at_once, "{n} nodes: from the saved point");
        assert_eq!(tail, other, "{n} nodes: writing on");
        // the same words in one process
        let mut m = model();
        assert_eq!(
            at_once,
            &m.generate_greedy(&ids[..52], 6).unwrap(),
            "{n} nodes against one process"
        );
        println!("{n} nodes: wrote {at_once:?}, and {other:?} on the other branch");
    }
}

#[test]
fn what_cannot_be_split_or_gone_back_to_is_refused() {
    // 8 key heads and 8 query heads: not for 16 nodes, nor for a ring that is not a power of two
    assert!(load_qwen36_ring(&fixture(), 16).is_err());
    assert!(load_qwen36_ring(&fixture(), 3).is_err());
    let ids = ids();
    let mut nodes = ring(1);
    let early = nodes[0].snapshot();
    forward_in_threads(&mut nodes, &ids[..10], Wire::F32).unwrap();
    let later = nodes[0].snapshot();
    nodes[0].restore(&early).unwrap();
    assert_eq!(nodes[0].positions(), 0);
    assert!(
        nodes[0].restore(&later).is_err(),
        "a point ahead of the sequence"
    );
}

/// The integer shortcut (the Nano's product split) on a ring computes what it computes in one process: the codes are made from the same rows and the same groups of 32. HOW GOOD the approximation is cannot be told from
/// this tiny random model (each layer's update is off by 12 to 24 percent and its answers change); it is a question for the real weights.
#[test]
fn the_integer_stack_approximates_the_model_and_a_ring_computes_the_same_approximation() {
    let ids = ids();
    let exact = model().forward(&ids, None).unwrap();
    let integer = model()
        .with_integer_stack(IntParts::BASE)
        .unwrap()
        .forward(&ids, None)
        .unwrap();
    let top = |logits: &[f32], other: &[f32]| {
        logits
            .chunks(VOCAB)
            .zip(other.chunks(VOCAB))
            .filter(|(a, b)| argmax(a) == argmax(b))
            .count()
    };
    println!(
        "integers against exact: logits differ by {:.2e}; the same top token at {} of {} positions",
        worst(&integer, &exact),
        top(&integer, &exact),
        ids.len()
    );
    assert!(integer != exact, "the integer parts changed nothing");
    assert_eq!(
        integer,
        model()
            .with_integer_stack(IntParts::BASE)
            .unwrap()
            .forward(&ids, None)
            .unwrap(),
        "the same bits again"
    );
    // 8 nodes would leave 16 columns to a node in the output matrices, which the integer kernel does not take (the real widths leave 256)
    for n in [1, 2, 4] {
        let mut nodes: Vec<Qwen36Node> = ring(n)
            .into_iter()
            .map(|node| node.with_integer_stack(IntParts::BASE).unwrap())
            .collect();
        let got = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
        let gap = worst(&got, &integer);
        println!(
            "{n} nodes with integers against one process with integers: {gap:.1e}, {} other top tokens",
            ids.len() - top(&got, &integer)
        );
        if n == 1 {
            assert!(got == integer, "one node is one process, bit for bit");
        }
        assert!(
            gap < 2e-2 && top(&got, &integer) >= ids.len() - 2,
            "{n} nodes: {gap}"
        );
    }
}

/// The ring's 8-bit wire (a byte a value and a scale every 64, the Nano's product wire) carries Qwen's partial sums too; the nodes still agree. How much it costs in quality is for the real weights.
#[test]
fn the_8_bit_wire_carries_the_ring_and_every_node_holds_the_same_stream() {
    let ids = ids();
    let want = forward_in_threads(&mut ring(4), &ids, Wire::F32).unwrap();
    let got = forward_in_threads(&mut ring(4), &ids, Wire::Q8).unwrap();
    let same = got
        .chunks(VOCAB)
        .zip(want.chunks(VOCAB))
        .filter(|(a, b)| argmax(a) == argmax(b))
        .count();
    println!(
        "8-bit wire against 4-byte, 4 nodes: logits differ by {:.2e}, same top token at {same} of {}",
        worst(&got, &want),
        ids.len()
    );
    assert!(
        got != want,
        "the wire did not change anything: it did not run"
    );
    let written = on_ring(&mut ring(4), |node, link| {
        let mut talk = Conversation::<Qwen36Node>::new(16);
        let mut out = Vec::new();
        talk.reply(node, &ids[..30], 8, &[], link, Wire::Q8, &mut |t| {
            out.push(t)
        })
        .unwrap();
        out
    });
    assert!(
        written.iter().all(|w| w == &written[0]),
        "the nodes wrote different tokens: {written:?}"
    );
}

/// The full attention keeping its positions in BF16 or in 8-bit integers: another approximation (close on the tiny model's layers, its quality on the real weights is for a measurement), the same on every node, the
/// same bits however the sequence is cut into passes, and back at float32's bits after the kind is put back. The kind changes only on an empty sequence.
#[test]
fn a_cache_in_bf16_or_int8_is_the_same_on_every_node_and_however_the_sequence_is_cut() {
    let ids = ids();
    for kind in [CacheKind::Bf16, CacheKind::Int8] {
        for split in [None, Some(0), Some(50)] {
            let mut nodes = ring_of(4, split);
            let exact = forward_in_threads(&mut ring_of(4, split), &ids, Wire::F32).unwrap();
            for node in &mut nodes {
                node.set_cache_kind(kind).unwrap();
            }
            let compact = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
            let same = compact
                .chunks(VOCAB)
                .zip(exact.chunks(VOCAB))
                .filter(|(a, b)| argmax(a) == argmax(b))
                .count();
            println!(
                "{kind:?} cache against float32, 4 nodes, split {split:?}: logits differ by {:.2e}, same top token at {same} of {}",
                worst(&compact, &exact),
                ids.len()
            );
            assert!(
                compact != exact,
                "{kind:?}: the cache did not change anything: it did not run"
            );
            assert!(
                nodes[0].set_cache_kind(CacheKind::F32).is_err(),
                "a sequence is not empty"
            );
            nodes.iter_mut().for_each(Qwen36Node::reset);
            let mut cut = Vec::new();
            for piece in [
                &ids[..1],
                &ids[1..40],
                &ids[40..41],
                &ids[41..49],
                &ids[49..51],
                &ids[51..],
            ] {
                cut.extend(forward_in_threads(&mut nodes, piece, Wire::F32).unwrap());
            }
            assert!(cut == compact, "{kind:?}, split {split:?}: cut into passes");
            for node in &mut nodes {
                node.reset();
                node.set_cache_kind(CacheKind::F32).unwrap();
            }
            assert!(
                forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap() == exact,
                "float32 again"
            );
        }
    }
}

/// A split attention that may leave weights out: with nothing to leave out, the same bits; with a share, other bits that stay the same however the sequence is cut and on every node, fewer weights kept, and the same
/// tally on every node's layers. Refused without a split and on a sequence that is not empty.
#[test]
fn a_split_attention_that_leaves_weights_out_is_deterministic_and_counts_them() {
    let ids = ids();
    assert!(ring(4)[0].set_attention_skip(0.1).is_err(), "no split");
    for kind in [CacheKind::F32, CacheKind::Int8] {
        let build = |share: f32| {
            let mut nodes = ring_of(4, Some(0));
            for node in &mut nodes {
                node.set_cache_kind(kind).unwrap();
                node.set_attention_skip(share).unwrap();
            }
            nodes
        };
        let kept = forward_in_threads(&mut build(0.), &ids, Wire::F32).unwrap();
        let mut plain = ring_of(4, Some(0));
        plain
            .iter_mut()
            .for_each(|node| node.set_cache_kind(kind).unwrap());
        assert!(
            forward_in_threads(&mut plain, &ids, Wire::F32).unwrap() == kept,
            "{kind:?}: a share of zero changes nothing"
        );
        // a large share, so that the tiny model's short sequences lose something
        let mut nodes = build(0.5);
        let left = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
        assert!(left != kept, "{kind:?}: nothing was left out");
        assert!(
            nodes[0].set_attention_skip(0.).is_err(),
            "a sequence is not empty"
        );
        let tally = nodes[0].attention_tally();
        assert!(
            tally.weights > 0 && tally.kept < tally.weights && tally.read <= tally.groups,
            "{kind:?}: {tally:?}"
        );
        println!(
            "{kind:?}, up to half of each head's weight left out: {} of {} weights kept, {} of {} groups read, logits differ by {:.2e}",
            tally.kept,
            tally.weights,
            tally.read,
            tally.groups,
            worst(&left, &kept)
        );
        nodes.iter_mut().for_each(Qwen36Node::reset);
        assert_eq!(
            nodes[0].attention_tally().weights,
            0,
            "a new sequence counts anew"
        );
        let mut cut = Vec::new();
        for piece in [&ids[..1], &ids[1..40], &ids[40..41], &ids[41..]] {
            cut.extend(forward_in_threads(&mut nodes, piece, Wire::F32).unwrap());
        }
        assert!(cut == left, "{kind:?}: cut into passes");
    }
}

/// The sums in groups of four: on the 4-byte wire the butterfly's bits, on the 8-bit one other bits (rounded once a group step), the same on every node.
#[test]
fn groups_of_four_in_threads_give_the_butterflys_bits_on_the_4_byte_wire() {
    let ids = ids();
    for n in [4, 8] {
        let butterfly = forward_in_threads(&mut ring(n), &ids, Wire::F32).unwrap();
        assert!(
            forward_in_threads_by(&mut ring(n), &ids, Wire::F32, 4).unwrap() == butterfly,
            "{n} nodes, f32"
        );
        let rounded = forward_in_threads(&mut ring(n), &ids, Wire::Q8).unwrap();
        let by_groups = forward_in_threads_by(&mut ring(n), &ids, Wire::Q8, 4).unwrap();
        assert!(by_groups != rounded, "{n} nodes: the groups did not run");
        assert!(
            forward_in_threads_by(&mut ring(n), &ids, Wire::Q8, 4).unwrap() == by_groups,
            "{n} nodes: the same again"
        );
    }
}

/// A long pass read in parts, each part's exchange overlapping the next part's computing, and long sums halved: the bits of the pass read whole by the butterfly, on both wires, with the integer kernel and with a BF16
/// cache too, and the same state for what follows.
#[test]
fn a_long_pass_read_in_parts_or_halved_gives_the_bits_of_the_pass_read_whole() {
    let ids: Vec<u32> = ids().into_iter().cycle().take(200).collect();
    let (long, next) = ids.split_at(190);
    // split from the start, from a length inside the long pass, and from one only the second pass reaches
    use CacheKind::{Bf16, F32, Int8};
    for (n, integers, cache, split) in [
        (2, false, F32, None),
        (4, true, F32, None),
        (4, false, Bf16, None),
        (8, false, F32, None),
        (4, true, F32, Some(0)),
        (4, false, Bf16, Some(77)),
        (8, false, F32, Some(64)),
        (4, true, F32, Some(193)),
        (4, true, Int8, None),
        (4, false, Int8, Some(77)),
        (8, false, Int8, Some(0)),
    ] {
        for wire in [Wire::F32, Wire::Q8, INT4] {
            let run = |parts: usize, halved: bool, lanes: bool| {
                let mut nodes: Vec<Qwen36Node> = ring_of(n, split)
                    .into_iter()
                    .map(|node| {
                        if integers {
                            node.with_integer_stack(IntParts::BASE).unwrap()
                        } else {
                            node
                        }
                    })
                    .collect();
                for node in &mut nodes {
                    node.set_read_parts(parts);
                    node.set_cache_kind(cache).unwrap();
                    if lanes {
                        node.set_threads(2);
                        node.set_read_lanes(true);
                    }
                }
                on_ring(&mut nodes, |node, link| {
                    link.set_halving(halved);
                    let read = node.forward(long, link, wire).unwrap();
                    let in_parts = node.take_times().in_parts;
                    assert_eq!(
                        in_parts,
                        u64::from(parts > 1),
                        "a pass of 190 rows goes in {parts} parts"
                    );
                    let after = node.forward(next, link, wire).unwrap();
                    assert_eq!(node.take_times().in_parts, 0, "10 rows are read whole");
                    (read, after)
                })
            };
            let whole = run(1, false, false);
            // by lanes (PERF-329) a pass of 190 rows goes in four parts, two a lane, unless it passes a split's length
            for (parts, halved, lanes) in [
                (2, false, false),
                (3, true, false),
                (5, false, false),
                (1, true, false),
                (2, false, true),
                (2, true, true),
                (5, false, true),
            ] {
                assert!(
                    run(parts, halved, lanes) == whole,
                    "{n} nodes, integers {integers}, {cache:?} cache, split {split:?}, {wire:?}, {parts} parts, halved {halved}, lanes {lanes}"
                );
            }
        }
    }
}

/// A long text read by lanes (PERF-329), pass after pass, then written on with the draft head: the same tokens and, without drafts, the same saved state, on a 4-bit wire, a split attention never reached and the
/// 8-bit cache; the lanes ran (their pass is in parts).
#[test]
fn a_conversation_read_by_lanes_writes_the_same_tokens_and_keeps_the_same_state() {
    let long: Vec<u32> = ids().into_iter().cycle().take(420).collect();
    for (nodes, split, drafting) in [(2, None, false), (4, None, true), (4, Some(1000), false)] {
        let run = |lanes: bool| {
            let mut ring = drafting_ring(nodes, split);
            on_ring(&mut ring, |node, link| {
                node.set_drafting(drafting).unwrap();
                node.set_cache_kind(mesh_engine::qwen36::CacheKind::Int8)
                    .unwrap();
                node.set_threads(2);
                node.set_read_parts(2);
                node.set_read_lanes(lanes);
                let mut talk = Conversation::<Qwen36Node>::new(200);
                let mut tokens = Vec::new();
                talk.reply(node, &long, 9, &[], link, INT4, &mut |t| tokens.push(t))
                    .unwrap();
                talk.reply(node, &long[..150], 5, &[], link, INT4, &mut |t| {
                    tokens.push(t)
                })
                .unwrap();
                let parts = node.take_times().in_parts;
                assert!(parts >= 2, "the long passes go in parts: {parts}");
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                (tokens, saved)
            })
        };
        let (plain, by_lanes) = (run(false), run(true));
        assert_eq!(
            plain[0].0, by_lanes[0].0,
            "{nodes} nodes, split {split:?}, drafting {drafting}"
        );
        if !drafting {
            for (node, (a, b)) in plain.iter().zip(&by_lanes).enumerate() {
                assert!(
                    a.1 == b.1,
                    "{nodes} nodes, split {split:?}: node {node} would not save what it saves without lanes"
                );
            }
        }
    }
}

/// A token read together with a guess of the next, right or wrong, gives the tokens of one at a time and leaves the same state: on both wires, with groups of four, with the integer kernel and a BF16 cache.
#[test]
fn a_guess_of_the_next_token_changes_no_token_and_no_state_right_or_wrong() {
    let ids = ids();
    let (prompt, more) = (&ids[..40], &ids[40..46]);
    // the guesses go from 39 to 46 positions: split from the start, from a length among them, and just after the prompt
    use CacheKind::{Bf16, F32, Int8};
    for (n, integers, cache, radix, split) in [
        (2, false, F32, 2, None),
        (4, true, F32, 4, None),
        (4, false, Bf16, 4, None),
        (8, false, F32, 4, None),
        (4, true, F32, 4, Some(0)),
        (8, false, Bf16, 4, Some(43)),
        (4, false, F32, 4, Some(40)),
        (4, false, Int8, 4, None),
        (4, true, Int8, 4, Some(43)),
    ] {
        for wire in [Wire::F32, Wire::Q8, INT4] {
            let build = || {
                let mut nodes: Vec<Qwen36Node> = ring_of(n, split)
                    .into_iter()
                    .map(|node| {
                        if integers {
                            node.with_integer_stack(IntParts::BASE).unwrap()
                        } else {
                            node
                        }
                    })
                    .collect();
                for node in &mut nodes {
                    node.set_cache_kind(cache).unwrap();
                }
                nodes
            };
            let run = |guesses: bool, together: bool| {
                on_ring(&mut build(), |node, link| {
                    link.set_radix(radix);
                    link.set_overlapping(together);
                    node.forward_read(&prompt[..39], link, wire).unwrap();
                    let mut written =
                        vec![node.next_token_after(&prompt[39..], link, wire).unwrap()];
                    let mut step = 0;
                    while written.len() < 12 {
                        let last = written[written.len() - 1];
                        if guesses && written.len() < 11 {
                            // every other guess wrong; the right one is found by reading the token and going back
                            let right = step % 2 == 0;
                            let before = node.snapshot();
                            let true_next = node.next_token_after(&[last], link, wire).unwrap();
                            node.restore(&before).unwrap();
                            let guess = if right {
                                true_next
                            } else {
                                (true_next + 1) % VOCAB as u32
                            };
                            let (next, after) =
                                node.next_after_guess(last, guess, link, wire).unwrap();
                            assert_eq!(next, true_next, "step {step}");
                            assert_eq!(after.is_some(), right, "step {step}");
                            written.push(next);
                            written.extend(after);
                            step += 1;
                        } else {
                            written.push(node.next_token_after(&[last], link, wire).unwrap());
                        }
                    }
                    let positions = node.positions();
                    (written, positions, node.forward(more, link, wire).unwrap())
                })
            };
            let plain = run(false, false);
            // the guessed rounds' sums one after the other, and in flight together (`overlapped`)
            for together in [false, true] {
                assert!(
                    run(true, together) == plain,
                    "{n} nodes, integers {integers}, {cache:?} cache, groups of {radix}, {wire:?}, in flight together {together}"
                );
            }
        }
    }
}

/// A conversation that guesses writes what one that does not writes, through saved points too; and the guesses come from what was read.
#[test]
fn a_conversation_that_guesses_writes_the_same_tokens() {
    assert_eq!(lookup_guess(&[1, 2, 3, 4, 1, 2], 3), Some(4));
    assert_eq!(lookup_guess(&[5, 9, 7], 9), Some(7), "the last token alone");
    assert_eq!(lookup_guess(&[1, 2], 3), None);
    assert_eq!(lookup_guess(&[], 3), None);
    let ids = ids();
    for wire in [Wire::F32, Wire::Q8, INT4] {
        let run = |guess: bool| {
            on_ring(&mut ring(4), |node, link| {
                let mut talk = Conversation::<Qwen36Node>::new(16);
                talk.set_guessing(guess);
                let mut out = Vec::new();
                talk.reply(node, &ids[..20], 24, &[], link, wire, &mut |t| out.push(t))
                    .unwrap();
                let mark = talk.mark(node);
                talk.reply(node, &ids[20..24], 17, &[], link, wire, &mut |t| {
                    out.push(t)
                })
                .unwrap();
                talk.back(node, mark).unwrap();
                talk.reply(node, &ids[24..30], 9, &[out[3]], link, wire, &mut |t| {
                    out.push(t)
                })
                .unwrap();
                talk.reply(node, &[], 5, &[], link, wire, &mut |t| out.push(t))
                    .unwrap();
                (out, node.positions(), talk.guesses())
            })
        };
        let (plain, guessed) = (run(false), run(true));
        println!(
            "{wire:?}: {} guesses, {} right",
            guessed[0].2.0, guessed[0].2.1
        );
        assert!(
            guessed[0].2.0 > 0 && plain[0].2 == (0, 0),
            "{wire:?}: no guess was made"
        );
        assert!(
            guessed
                .iter()
                .zip(&plain)
                .all(|(g, p)| g.0 == p.0 && g.1 == p.1),
            "{wire:?}"
        );
    }
}

/// What a ring has read, saved by every node and loaded into nodes built afresh, goes on exactly as it would have: with float32 and BF16 caches, with the integer kernel. A file of another node, of other settings,
/// cut short or with a byte more is refused.
#[test]
fn a_saved_conversation_loaded_into_new_nodes_goes_on_with_the_same_tokens() {
    let ids = ids();
    // the conversation is saved at 34 positions and goes on to 44: split from the start, below the save, and after it
    use CacheKind::{Bf16, F32, Int8};
    for (cache, integers, split) in [
        (F32, false, None),
        (Bf16, false, None),
        (F32, true, None),
        (F32, false, Some(0)),
        (Bf16, true, Some(20)),
        (F32, true, Some(37)),
        (Int8, false, None),
        (Int8, true, Some(20)),
    ] {
        let build = || {
            let mut nodes: Vec<Qwen36Node> = ring_of(4, split)
                .into_iter()
                .map(|node| {
                    if integers {
                        node.with_integer_stack(IntParts::BASE).unwrap()
                    } else {
                        node
                    }
                })
                .collect();
            for node in &mut nodes {
                node.set_cache_kind(cache).unwrap();
            }
            nodes
        };
        let first = on_ring(&mut build(), |node, link| {
            let mut talk = Conversation::<Qwen36Node>::new(16);
            let mut out = Vec::new();
            talk.reply(node, &ids[..30], 4, &[], link, Wire::Q8, &mut |t| {
                out.push(t)
            })
            .unwrap();
            let mut saved = Vec::new();
            node.save_talk(&talk, "these settings", &mut saved).unwrap();
            talk.reply(node, &ids[30..40], 6, &[], link, Wire::Q8, &mut |t| {
                out.push(t)
            })
            .unwrap();
            (saved, out, node.positions())
        });
        let saved: Vec<&Vec<u8>> = first.iter().map(|f| &f.0).collect();
        let again = on_ring(&mut build(), |node, link| {
            let me = node.place().0;
            let mut talk = Conversation::<Qwen36Node>::new(16);
            // somewhere else first
            talk.read(node, &ids[40..], link, Wire::Q8).unwrap();
            let mine = saved[me];
            let mut longer = mine.clone();
            longer.push(0);
            for (settings, bytes) in [
                ("other settings", &mine[..]),
                ("these settings", &saved[(me + 1) % 4][..]),
                ("these settings", &mine[..mine.len() - 1]),
                ("these settings", &longer[..]),
                ("these settings", &b"QWENTLK0"[..]),
            ] {
                assert!(
                    node.read_talk(settings, &mut &bytes[..]).is_err(),
                    "node {me}: {settings}, {} bytes",
                    bytes.len()
                );
            }
            let stored = node.read_talk("these settings", &mut &mine[..]).unwrap();
            node.load_talk(&mut talk, stored);
            let mut out = Vec::new();
            talk.reply(node, &ids[30..40], 6, &[], link, Wire::Q8, &mut |t| {
                out.push(t)
            })
            .unwrap();
            (out, node.positions())
        });
        for (f, a) in first.iter().zip(&again) {
            assert_eq!(
                (&f.1[4..], f.2),
                (&a.0[..], a.1),
                "{cache:?} cache, integers {integers}, split {split:?}"
            );
        }
    }
}

/// The positions split among the nodes of a key/value head: on the same input every layer still gives what one process gives; every node holds the same stream; the tokens are the plain ring's; a sequence cut into
/// passes keeps its bits; a node's file of a split attention gives the bits of the node built from the checkpoint.
#[test]
fn a_split_attention_gives_what_the_whole_attention_gives() {
    let ids = ids();
    let mut trace = Qwen36Trace::default();
    model().forward(&ids, Some(&mut trace)).unwrap();
    let want = model().forward(&ids, None).unwrap();
    for n in [4, 8] {
        let seen = on_ring(&mut ring_of(n, Some(0)), |node, link| {
            let mut seen = Vec::new();
            node.read_given(&ids, &trace.blocks, &mut seen, link, Wire::F32)
                .unwrap();
            seen
        });
        assert!(
            seen.iter().all(|s| s == &seen[0]),
            "{n} nodes hold different streams"
        );
        let gaps: Vec<f32> = seen[0]
            .iter()
            .zip(&trace.blocks)
            .map(|(a, b)| worst(a, b))
            .collect();
        assert!(gaps.iter().all(|&g| g < 2e-5), "{n} nodes, split: {gaps:?}");

        let whole = forward_in_threads(&mut ring_of(n, Some(0)), &ids, Wire::F32).unwrap();
        let other_tokens = whole
            .chunks(VOCAB)
            .zip(want.chunks(VOCAB))
            .filter(|(a, b)| argmax(a) != argmax(b))
            .count();
        println!(
            "{n} nodes, split: logits differ from one process by {:.1e}; {other_tokens} other top tokens",
            worst(&whole, &want)
        );
        assert!(worst(&whole, &want) < 2e-3 && other_tokens == 0);

        let mut nodes = ring_of(n, Some(0));
        let mut pieces = Vec::new();
        for piece in [&ids[..1], &ids[1..8], &ids[8..64], &ids[64..65], &ids[65..]] {
            pieces.extend(forward_in_threads(&mut nodes, piece, Wire::F32).unwrap());
        }
        assert!(pieces == whole, "{n} nodes: a sequence cut into passes");

        let out =
            std::env::temp_dir().join(format!("mesh-qwen36-split-{}-{n}", std::process::id()));
        write_qwen36_bundles_with(&fixture(), n, &out, false, true, |_| {}).unwrap();
        let mut read: Vec<Qwen36Node> = (0..n)
            .map(|me| {
                load_qwen36_bundle(&out.join(format!("node-{me:02}-of-{n:02}.bundle"))).unwrap()
            })
            .collect();
        assert!(read.iter().all(Qwen36Node::attention_split));
        read.iter_mut()
            .for_each(|node| node.set_attention_split_from(0).unwrap());
        assert!(
            forward_in_threads(&mut read, &ids, Wire::F32).unwrap() == whole,
            "{n} nodes: from their files"
        );
        std::fs::remove_dir_all(&out).unwrap();
    }
    // below the length the attention splits from, the ring is the whole attention's to the bit; a sequence that crosses it keeps its bits however it is cut
    for (n, integers) in [(4, true), (8, false)] {
        let build = |split: Option<usize>| {
            ring_of(n, split)
                .into_iter()
                .map(|node| {
                    if integers {
                        node.with_integer_stack(IntParts::BASE).unwrap()
                    } else {
                        node
                    }
                })
                .collect::<Vec<_>>()
        };
        let plain = forward_in_threads(&mut build(None), &ids, Wire::F32).unwrap();
        let crossing = forward_in_threads(&mut build(Some(50)), &ids, Wire::F32).unwrap();
        assert!(
            crossing[..50 * VOCAB] == plain[..50 * VOCAB],
            "{n} nodes: the rows below the length"
        );
        assert!(
            crossing[50 * VOCAB..] != plain[50 * VOCAB..],
            "{n} nodes: the split changes the order of the additions"
        );
        let mut nodes = build(Some(50));
        let mut pieces = Vec::new();
        for piece in [&ids[..49], &ids[49..51], &ids[51..]] {
            pieces.extend(forward_in_threads(&mut nodes, piece, Wire::F32).unwrap());
        }
        assert!(
            pieces == crossing,
            "{n} nodes, integers {integers}: cut around the length"
        );
        // going back below the length and reading again gives the same bits
        let again = on_ring(&mut build(Some(50)), |node, link| {
            node.forward_read(&ids[..40], link, Wire::F32).unwrap();
            let point = node.snapshot();
            let first = node.forward(&ids[40..90], link, Wire::F32).unwrap();
            node.restore(&point).unwrap();
            (first, node.forward(&ids[40..90], link, Wire::F32).unwrap())
        });
        assert!(
            again.iter().all(|(a, b)| a == b),
            "{n} nodes: after going back"
        );
    }
    // a ring with one node for every key/value head has nothing to split the positions among
    assert!(load_qwen36_nodes_with(&fixture(), 2, &[0, 1], true).is_err());
}

/// The draft head on a ring: on the reference's hidden states every node holds the same stream, within the model's tolerance of the reference's, for rings of 2, 4 and 8 nodes, with the attention whole, split from the
/// start or from the middle, and the same drafts as one process makes, forgotten and made again.
#[test]
fn a_ring_drafts_with_the_draft_head_as_the_reference_does() {
    let theirs = SafetensorsDir::open_file(&fixture().join("mtp_reference.safetensors")).unwrap();
    let reference = SafetensorsDir::open_file(&fixture().join("reference.safetensors")).unwrap();
    let weights = mesh_model::qwen36::load_qwen36_mtp(&fixture())
        .unwrap()
        .expect("a draft head");
    let ids = ids();
    let n = ids.len();
    let h = model().config().hidden;
    let hidden = reference.f32s("final", n * h).unwrap();
    let want = theirs.f32s("ref_mtp.out", (n - 1) * h).unwrap();
    let first = theirs.i32s("ref_mtp.first").unwrap()[0] as u32;
    let chain: Vec<u32> = theirs
        .i32s("ref_mtp.chain")
        .unwrap()
        .iter()
        .map(|&t| t as u32)
        .collect();
    for (nodes, split) in [(2, None), (4, Some(0)), (4, Some(37)), (8, None)] {
        let mut ring: Vec<Qwen36Node> = match split {
            None => ring(nodes),
            Some(from) => ring_of(nodes, Some(from)),
        };
        ring.iter_mut()
            .for_each(|node| node.add_draft_head(&weights).unwrap());
        let got = on_ring(&mut ring, |node, link| {
            let mut out = Vec::new();
            for (from, to) in [(0, 1), (1, 30), (30, n - 1)] {
                out.extend(
                    node.draft_rows(
                        &ids[1 + from..1 + to],
                        &hidden[from * h..to * h],
                        link,
                        Wire::F32,
                    )
                    .unwrap(),
                );
            }
            let mut rounds = Vec::new();
            for _ in 0..2 {
                let (mut token, mut state) = (first, hidden[(n - 1) * h..].to_vec());
                let mut drafted = Vec::new();
                for _ in 0..chain.len() {
                    state = node.draft_rows(&[token], &state, link, Wire::F32).unwrap();
                    token = node.token_of(&state, link).unwrap();
                    drafted.push(token);
                }
                node.draft_back(n - 1).unwrap();
                rounds.push(drafted);
            }
            (out, rounds)
        });
        for (out, rounds) in &got {
            assert!(
                out.iter()
                    .map(|v| v.to_bits())
                    .eq(got[0].0.iter().map(|v| v.to_bits())),
                "{nodes} nodes: not the same stream on every node"
            );
            let gap = worst(out, &want);
            assert!(
                gap < 1e-4,
                "{nodes} nodes, split {split:?}: the head differs from the reference by {gap}"
            );
            assert!(
                rounds.iter().all(|r| r == &chain),
                "{nodes} nodes, split {split:?}: drafted {rounds:?}, not {chain:?}"
            );
        }
    }
}

/// The ring with the draft head of the tiny checkpoint (random weights: its drafts are seldom right, so most are taken back).
fn drafting_ring(n: usize, split: Option<usize>) -> Vec<Qwen36Node> {
    let weights = mesh_model::qwen36::load_qwen36_mtp(&fixture())
        .unwrap()
        .expect("a draft head");
    let mut nodes = ring_of(n, split);
    nodes
        .iter_mut()
        .for_each(|node| node.add_draft_head(&weights).unwrap());
    nodes
}

/// Tokens written greedily one at a time, `count` of them after `prompt`.
fn plain(nodes: &mut [Qwen36Node], prompt: &[u32], count: usize) -> Vec<u32> {
    on_ring(nodes, |node, link| {
        node.reset();
        let mut tokens = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
        while tokens.len() < count {
            let last = tokens[tokens.len() - 1];
            tokens.push(node.next_token_after(&[last], link, Wire::F32).unwrap());
        }
        tokens
    })
    .swap_remove(0)
}

/// Several drafts read in one round: right ones kept, wrong ones taken back, and the sequence and the draft head are after each round where reading one token at a time leaves them.
#[test]
fn several_drafts_read_in_one_round_give_the_tokens_of_one_at_a_time() {
    let ids = ids();
    let prompt = &ids[..30];
    for (nodes, split) in [
        (1, None),
        (2, None),
        (4, None),
        (4, Some(0)),
        (4, Some(33)),
        (8, Some(31)),
    ] {
        let want = plain(&mut drafting_ring(nodes, split), prompt, 24);
        // the drafts of a round: how many to give and which of them to spoil
        let rounds: [(usize, Option<usize>); 8] = [
            (3, None),
            (2, Some(0)),
            (3, Some(1)),
            (1, None),
            (3, Some(2)),
            (0, None),
            (2, None),
            (1, Some(0)),
        ];
        let mut ring = drafting_ring(nodes, split);
        let got = on_ring(&mut ring, |node, link| {
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            for &(count, spoiled) in rounds.iter().cycle() {
                if written.len() >= want.len() - 4 {
                    break;
                }
                let at = written.len();
                let mut drafts = want[at..at + count].to_vec();
                if let Some(i) = spoiled {
                    drafts[i] = (drafts[i] + 1) % VOCAB as u32;
                }
                let (tokens, rows) = node
                    .next_after_drafts(written[at - 1], &drafts, link, Wire::F32)
                    .unwrap();
                let right = spoiled.unwrap_or(count);
                assert_eq!(
                    tokens.len(),
                    right + 1,
                    "{} drafts, {spoiled:?} spoiled",
                    count
                );
                assert_eq!(rows.len(), tokens.len() * node.config().hidden);
                written.extend(tokens);
                assert_eq!(node.positions(), prompt.len() + written.len() - 1);
            }
            // where the two rings stand: the next token and the head's next draft
            let probe = node
                .draft_probe(written[written.len() - 1], link, Wire::F32)
                .unwrap();
            let next = node
                .next_token_after(&[written[written.len() - 1]], link, Wire::F32)
                .unwrap();
            (
                written,
                next,
                probe.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            )
        });
        let (written, next, probe) = &got[0];
        assert_eq!(
            written[..],
            want[..written.len()],
            "{nodes} nodes, split {split:?}"
        );
        assert_eq!(
            *next,
            want[written.len()],
            "{nodes} nodes, split {split:?}: the token after the rounds"
        );
        // the head after those rounds holds what it holds after reading the same tokens one at a time
        let read: Vec<u32> = prompt
            .iter()
            .chain(&written[..written.len() - 1])
            .copied()
            .collect();
        let mut ring = drafting_ring(nodes, split);
        let straight = on_ring(&mut ring, |node, link| {
            for id in &read {
                node.forward_read(&[*id], link, Wire::F32).unwrap();
            }
            node.draft_probe(written[written.len() - 1], link, Wire::F32)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>()
        });
        assert_eq!(
            *probe, straight[0],
            "{nodes} nodes, split {split:?}: the draft head after the rounds"
        );
    }
}

/// Tokens drawn as `choice` says, one at a time, `count` of them after `prompt`: every node's.
fn drawn(nodes: &mut [Qwen36Node], prompt: &[u32], count: usize, choice: Choice) -> Vec<Vec<u32>> {
    on_ring(nodes, |node, link| {
        node.reset();
        node.set_choice(choice);
        let mut tokens = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
        while tokens.len() < count {
            let last = tokens[tokens.len() - 1];
            tokens.push(node.next_token_after(&[last], link, Wire::F32).unwrap());
        }
        tokens
    })
}

/// Tokens drawn (`mesh_engine::choice`) rather than the likeliest: every node draws the same; drafts read in one round, the right ones kept and the wrong ones taken back, give the tokens drawn one at a time; the
/// same seed draws the same tokens again, another seed and greedy choice other ones.
#[test]
fn drawn_tokens_are_the_same_with_drafts_and_on_every_node() {
    let ids = ids();
    let prompt = &ids[..30];
    let choice = Choice::draw(1.0, 20, 0.95, 2026).unwrap();
    for (nodes, split) in [
        (1, None),
        (2, None),
        (4, None),
        (4, Some(33)),
        (8, Some(31)),
    ] {
        let every = drawn(&mut drafting_ring(nodes, split), prompt, 24, choice);
        assert!(
            every.iter().all(|t| t == &every[0]),
            "{nodes} nodes, split {split:?}: the nodes draw otherwise"
        );
        let want = every[0].clone();
        assert_eq!(
            drawn(&mut drafting_ring(nodes, split), prompt, 24, choice)[0],
            want,
            "{nodes} nodes: the same seed, the same tokens"
        );
        let other = drawn(
            &mut drafting_ring(nodes, split),
            prompt,
            24,
            Choice {
                seed: 2027,
                ..choice
            },
        )[0]
        .clone();
        let greedy = plain(&mut drafting_ring(nodes, split), prompt, 24);
        assert!(
            want.iter().zip(&other).filter(|(a, b)| a != b).count() > 4,
            "{nodes} nodes: another seed draws {other:?}, as {want:?}"
        );
        assert!(
            want.iter().zip(&greedy).filter(|(a, b)| a != b).count() > 4,
            "{nodes} nodes: drawn {want:?}, greedy {greedy:?}"
        );
        // rounds of drafts: how many to give and which of them to spoil, as for greedy choice
        let rounds: [(usize, Option<usize>); 8] = [
            (3, None),
            (2, Some(0)),
            (3, Some(1)),
            (1, None),
            (3, Some(2)),
            (0, None),
            (2, None),
            (1, Some(0)),
        ];
        let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            node.set_choice(choice);
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            for &(count, spoiled) in rounds.iter().cycle() {
                if written.len() >= want.len() - 4 {
                    break;
                }
                let at = written.len();
                let mut drafts = want[at..at + count].to_vec();
                if let Some(i) = spoiled {
                    drafts[i] = (drafts[i] + 1) % VOCAB as u32;
                }
                let (tokens, _) = node
                    .next_after_drafts(written[at - 1], &drafts, link, Wire::F32)
                    .unwrap();
                assert_eq!(
                    tokens.len(),
                    spoiled.unwrap_or(count) + 1,
                    "{nodes} nodes: {count} drafts, {spoiled:?} spoiled"
                );
                written.extend(tokens);
            }
            let next = node
                .next_token_after(&[written[written.len() - 1]], link, Wire::F32)
                .unwrap();
            (written, next)
        });
        assert!(
            got.iter().all(|g| g == &got[0]),
            "{nodes} nodes disagree with drafts"
        );
        let (written, next) = &got[0];
        assert_eq!(
            written[..],
            want[..written.len()],
            "{nodes} nodes, split {split:?}: drafted rounds"
        );
        assert_eq!(
            *next,
            want[written.len()],
            "{nodes} nodes, split {split:?}: the token after the rounds"
        );
    }
}

/// Turns served together, each choosing its tokens its own way (drawn with one seed or another, or greedy), with drafts and the wire that rounds: each conversation writes what it writes alone with the same choice.
#[test]
fn turns_that_draw_write_what_each_writes_alone() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let prompts = [
        ids[..30].to_vec(),
        ids[50..80].to_vec(),
        ids[12..20].to_vec(),
    ];
    let choices = [
        Choice::draw(1.0, 20, 0.95, 11).unwrap(),
        Choice::GREEDY,
        Choice::draw(0.6, 20, 0.95, 12).unwrap(),
    ];
    for (nodes, split, wire) in [(2, None, Wire::F32), (4, None, INT4), (4, Some(36), INT4)] {
        let wired = |link: &mut mesh_engine::nemotron_ring::ChannelLinks| {
            if wire == INT4 {
                link.set_radix(4);
                link.set_radix_up_to(6 * 40);
            }
        };
        let alone = |k: usize| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_forced_drafts(Some(2));
                node.set_gating(false);
                node.set_choice(choices[k]);
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = Vec::new();
                talk.reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                    tokens.push(t)
                })
                .unwrap();
                talk.reply(node, &[], 20, &[], link, wire, &mut |t| tokens.push(t))
                    .unwrap();
                tokens
            })
            .swap_remove(0)
        };
        let each: Vec<Vec<u32>> = (0..3).map(alone).collect();
        let served = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            wired(link);
            node.set_forced_drafts(Some(2));
            node.set_gating(false);
            node.set_drafts_together(3, 2);
            let mut held = Qwen36Conversations::new(16, false, 4);
            let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 3];
            for k in 0..3 {
                held.switch(node, k).unwrap();
                node.set_choice(choices[k]);
                held.talk()
                    .reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                        tokens[k].push(t)
                    })
                    .unwrap();
            }
            for (k, &choice) in choices.iter().enumerate() {
                held.take_up(node, k, &[], 20, &[], choice).unwrap();
            }
            let mut step = 0;
            while held.serving() > 0 {
                held.serve_step(node, false, link, wire, &mut |k, t| tokens[k].push(t))
                    .unwrap();
                step += 1;
                assert!(step < 400, "the turns end");
            }
            tokens
        });
        assert!(
            served.iter().all(|s| s == &served[0]),
            "{nodes} nodes disagree"
        );
        for k in 0..3 {
            assert_eq!(
                served[0][k], each[k],
                "{nodes} nodes, split {split:?}, {wire:?}: conversation {k} ({:?})",
                choices[k]
            );
        }
    }
}

/// A conversation that writes with the draft head writes what it writes without, through saved points, a save and a load.
#[test]
fn a_conversation_with_the_draft_head_writes_the_same_tokens() {
    let ids = ids();
    let (start, more) = ids.split_at(40);
    let more = &more[..12];
    for (nodes, split) in [(1, None), (4, None), (4, Some(44))] {
        let run = |drafting: bool| {
            let mut ring = drafting_ring(nodes, split);
            on_ring(&mut ring, |node, link| {
                node.set_drafting(drafting).unwrap();
                let write = |talk: &mut Conversation<Qwen36Node>,
                             node: &mut Qwen36Node,
                             link: &mut _,
                             text: &[u32],
                             tokens: usize| {
                    let mut out = Vec::new();
                    talk.reply(node, text, tokens, &[], link, Wire::F32, &mut |t| {
                        out.push(t)
                    })
                    .unwrap();
                    out
                };
                let mut talk = Conversation::<Qwen36Node>::new(16);
                talk.read(node, start, link, Wire::F32).unwrap();
                let point = talk.mark(node);
                let mut log = vec![write(&mut talk, node, link, more, 20)];
                talk.back(node, point).unwrap();
                log.push(write(&mut talk, node, link, &ids[70..79], 9));
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                log.push(write(&mut talk, node, link, &[], 12));
                // taken back and written again from the save
                let stored = node.read_talk("settings", &mut &saved[..]).unwrap();
                node.load_talk(&mut talk, stored);
                log.push(write(&mut talk, node, link, &[], 12));
                log
            })
            .swap_remove(0)
        };
        let (with, without) = (run(true), run(false));
        assert_eq!(with, without, "{nodes} nodes, split {split:?}");
        assert_eq!(
            with[2], with[3],
            "{nodes} nodes: written again from the save"
        );
    }
}

/// Several conversations held on a ring and written in turns (`Qwen36Conversations`) write, each, the tokens they write alone on a new ring: with the draft head, a split attention past its length, a saved point
/// gone back to after the others wrote, a new conversation started and closed in between, and the wire that rounds. With the drafts decided by how often they were right (not by timing), what each conversation
/// would save at the end (its states, caches, the draft head's and what the head had still to read) is, to the byte, what it saves alone.
#[test]
fn conversations_held_in_turns_write_what_each_writes_alone() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    // (conversation, what it does): read and write, mark, back
    enum Turn {
        Write(Vec<u32>, usize),
        Mark,
        Back(usize),
    }
    let first = vec![
        Turn::Write(ids[..30].to_vec(), 10),
        Turn::Write(ids[40..46].to_vec(), 9),
        Turn::Write(Vec::new(), 7),
    ];
    let second = vec![
        Turn::Write(ids[50..80].to_vec(), 8),
        Turn::Mark,
        Turn::Write(ids[12..20].to_vec(), 6),
        Turn::Back(0),
        Turn::Write(ids[12..20].to_vec(), 6),
    ];
    // the order the turns go round in
    let order = [0_usize, 1, 1, 0, 1, 1, 1, 0];
    for (nodes, split, wire, gating) in [
        (1, None, Wire::F32, false),
        (4, None, INT4, false),
        (4, Some(44), Wire::F32, false),
        (4, Some(44), Wire::F32, true),
    ] {
        let play = |node: &mut Qwen36Node,
                    link: &mut mesh_engine::nemotron_ring::ChannelLinks,
                    talk: &mut Conversation<Qwen36Node>,
                    turn: &Turn|
         -> Vec<u32> {
            let mut out = Vec::new();
            match turn {
                Turn::Write(text, tokens) => {
                    talk.reply(node, text, *tokens, &[], link, wire, &mut |t| out.push(t))
                        .unwrap();
                }
                Turn::Mark => out.push(talk.mark(node) as u32),
                Turn::Back(mark) => talk.back(node, *mark).unwrap(),
            }
            out
        };
        let alone = |turns: &[Turn]| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_gating(gating);
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let wrote = turns
                    .iter()
                    .map(|turn| play(node, link, &mut talk, turn))
                    .collect::<Vec<_>>();
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                (wrote, saved)
            })
        };
        let (first_alone, second_alone) = (alone(&first), alone(&second));
        let together = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            node.set_gating(gating);
            let mut held = Qwen36Conversations::new(16, false, 3);
            let (mut a, mut b, mut next) = (Vec::new(), Vec::new(), [0_usize; 2]);
            for (step, &which) in order.iter().enumerate() {
                held.switch(node, which).unwrap();
                let turns = [&first, &second][which];
                let wrote = play(node, link, held.talk(), &turns[next[which]]);
                next[which] += 1;
                if which == 0 {
                    a.push(wrote)
                } else {
                    b.push(wrote)
                }
                // a third conversation between two turns: it writes, and is forgotten
                if step == 2 {
                    held.switch(node, 7).unwrap();
                    assert_eq!(node.positions(), 0, "a new conversation starts empty");
                    let mut other = Vec::new();
                    held.talk()
                        .reply(node, &ids[..20], 5, &[], link, wire, &mut |t| other.push(t))
                        .unwrap();
                    assert!(
                        held.refuses_switch(8).is_some() && held.switch(node, 8).is_err(),
                        "three are held at most"
                    );
                    assert!(
                        held.close(7).is_err(),
                        "the conversation at work is not closed"
                    );
                    held.switch(node, which).unwrap();
                    assert_eq!(held.held(), vec![0, 1, 7]);
                    held.close(7).unwrap();
                    assert_eq!(held.held(), vec![0, 1]);
                }
            }
            assert_eq!(next, [first.len(), second.len()], "every turn was played");
            let saved = [0, 1].map(|which| {
                held.switch(node, which).unwrap();
                let mut saved = Vec::new();
                node.save_talk(held.current(), "settings", &mut saved)
                    .unwrap();
                saved
            });
            (a, b, saved)
        });
        assert!(
            together
                .iter()
                .all(|t| (&t.0, &t.1) == (&together[0].0, &together[0].1)),
            "{nodes} nodes disagree"
        );
        assert_eq!(
            together[0].0, first_alone[0].0,
            "{nodes} nodes, split {split:?}: the first conversation"
        );
        assert_eq!(
            together[0].1, second_alone[0].0,
            "{nodes} nodes, split {split:?}: the second conversation"
        );
        if !gating {
            for (node, together) in together.iter().enumerate() {
                assert!(
                    together.2[0] == first_alone[node].1 && together.2[1] == second_alone[node].1,
                    "{nodes} nodes, split {split:?}: node {node} would not save what each conversation saves alone"
                );
            }
        }
        println!(
            "{nodes} nodes, split {split:?}: wrote {:?} and {:?}",
            together[0].0, together[0].1
        );
    }
}

/// Turns SERVED together (`Qwen36Conversations::take_up`, `serve_step`): two conversations write; a long text and a short one join while they do, each read in pieces beside the writing; later one more turn is
/// served on its own. Whatever the steps that read, each conversation writes the tokens it writes alone, and (drafts off) saves at the end, to the byte, what it saves alone: with a split attention past its length,
/// and on the 4-bit wire where short messages go by groups of four and long ones by the butterfly, which round differently (pieces of 3 rows asked for: they must be read so that no sum changes its way).
#[test]
fn turns_served_together_write_what_each_writes_alone() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let long: Vec<u32> = ids
        .iter()
        .rev()
        .chain(ids.iter())
        .copied()
        .cycle()
        .take(121)
        .collect();
    let (first, second, short, more) = (
        ids[..30].to_vec(),
        ids[50..80].to_vec(),
        ids[12..20].to_vec(),
        ids[40..46].to_vec(),
    );
    for (nodes, split, wire, drafting) in [
        (1, None, Wire::F32, false),
        (4, None, INT4, false),
        (4, Some(36), INT4, false),
        (2, None, Wire::F32, true),
        (4, Some(36), INT4, true),
    ] {
        let wired = |link: &mut mesh_engine::nemotron_ring::ChannelLinks| {
            if wire == INT4 {
                link.set_radix(4);
                // six rows: a row of 64 values is four blocks of 16, each 8 bytes of codes and 2 of scale
                link.set_radix_up_to(6 * 40);
            }
        };
        // what each writes alone: its turns one after the other on a new ring, each read in passes of at most 16 rows
        let alone = |turns: &[(&[u32], usize, &[u32])]| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_drafting(drafting).unwrap();
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = Vec::new();
                for &(text, most, stop) in turns {
                    talk.reply(node, text, most, stop, link, wire, &mut |t| tokens.push(t))
                        .unwrap();
                }
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                (tokens, saved)
            })
        };
        // a stop the short text's turn reaches before its most
        let stop = [alone(&[(&short, 5, &[])])[0].0[2]];
        let each = [
            alone(&[(&first, 1, &[]), (&[], 11, &[]), (&more, 7, &[])]),
            alone(&[(&second, 1, &[]), (&[], 14, &[])]),
            alone(&[(&long, 6, &[])]),
            alone(&[(&short, 5, &stop)]),
        ];
        for pattern in 0..3 {
            let reads = |step: usize| match pattern {
                0 => !step.is_multiple_of(3),
                1 => true,
                _ => false,
            };
            let served = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_drafting(drafting).unwrap();
                let mut held = Qwen36Conversations::new(16, false, 4);
                held.set_read_piece(3);
                let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 4];
                for (k, prompt) in [(1, &second), (0, &first)] {
                    held.switch(node, k).unwrap();
                    held.talk()
                        .reply(node, prompt, 1, &[], link, wire, &mut |t| tokens[k].push(t))
                        .unwrap();
                }
                held.take_up(node, 0, &[], 11, &[], Choice::GREEDY).unwrap();
                held.take_up(node, 1, &[], 14, &[], Choice::GREEDY).unwrap();
                assert!(
                    held.switch(node, 1).is_err()
                        && held.close(1).is_err()
                        && held
                            .write_together(node, &[(1, 2)], &[], link, wire, &mut |_, _| ())
                            .is_err(),
                    "nothing else while turns are served"
                );
                assert!(
                    held.take_up(node, 1, &[], 3, &[], Choice::GREEDY).is_err()
                        && held.take_up(node, 2, &[], 3, &[], Choice::GREEDY).is_err()
                        && held
                            .take_up(node, 2, &long, 0, &[], Choice::GREEDY)
                            .is_err(),
                    "served already, nothing to write on from, or nothing to write"
                );
                // the tokens the second wrote while the long text was read, and the order the turns ended in
                let (mut beside, mut ended, mut step) = (0, Vec::new(), 0);
                while held.serving() > 0 {
                    if step == 2 {
                        held.take_up(node, 2, &long, 6, &[], Choice::GREEDY)
                            .unwrap();
                    }
                    if step == 3 {
                        held.take_up(node, 3, &short, 5, &stop, Choice::GREEDY)
                            .unwrap();
                        assert!(
                            held.take_up(node, 9, &short, 5, &[], Choice::GREEDY)
                                .is_err(),
                            "four are held at most"
                        );
                    }
                    let unread = tokens[2].is_empty();
                    let before = tokens[1].len();
                    let over = held
                        .serve_step(node, reads(step), link, wire, &mut |k, t| tokens[k].push(t))
                        .unwrap();
                    if step >= 2 && unread {
                        beside += tokens[1].len() - before;
                    }
                    ended.extend(over);
                    step += 1;
                    assert!(step < 400, "the turns end");
                }
                assert_eq!(held.at_work(), 0, "the conversation at work is back");
                assert_eq!(held.held(), vec![0, 1, 2, 3]);
                // a turn served with nothing beside it
                held.take_up(node, 0, &more, 7, &[], Choice::GREEDY)
                    .unwrap();
                while held.serving() > 0 {
                    ended.extend(
                        held.serve_step(node, reads(step), link, wire, &mut |k, t| {
                            tokens[k].push(t)
                        })
                        .unwrap(),
                    );
                    step += 1;
                    assert!(step < 800, "the turn ends");
                }
                let saved: Vec<Vec<u8>> = (0..4)
                    .map(|k| {
                        held.switch(node, k).unwrap();
                        let mut saved = Vec::new();
                        node.save_talk(held.current(), "settings", &mut saved)
                            .unwrap();
                        saved
                    })
                    .collect();
                (tokens, saved, ended, beside)
            });
            assert!(
                served
                    .iter()
                    .all(|s| s.0 == served[0].0 && s.2 == served[0].2),
                "{nodes} nodes disagree"
            );
            for (k, alone) in each.iter().enumerate() {
                assert_eq!(
                    served[0].0[k], alone[0].0,
                    "{nodes} nodes, split {split:?}, drafting {drafting}, pattern {pattern}: conversation {k}"
                );
                if !drafting {
                    for (node, served) in served.iter().enumerate() {
                        assert!(
                            served.1[k] == alone[node].1,
                            "{nodes} nodes, split {split:?}, pattern {pattern}: node {node} would not save what conversation {k} saves alone"
                        );
                    }
                }
            }
            let short_turn = served[0]
                .2
                .iter()
                .find(|(k, _)| *k == 3)
                .expect("the short turn ended")
                .1;
            assert!(
                short_turn.stopped
                    && short_turn.tokens == each[3][0].0.len()
                    && short_turn.tokens < 5,
                "{short_turn:?}"
            );
            // the second conversation goes on writing while the long text is read, when the steps read
            if pattern < 2 {
                assert!(
                    served[0].3 >= 3,
                    "pattern {pattern}: {} tokens beside the long read",
                    served[0].3
                );
            }
            println!(
                "{nodes} nodes, split {split:?}, drafting {drafting}, pattern {pattern}: ends {:?}, beside {}",
                served[0]
                    .2
                    .iter()
                    .map(|(k, r)| (*k, r.tokens))
                    .collect::<Vec<_>>(),
                served[0].3
            );
        }
    }
}

/// Several conversations written TOGETHER, one row each in one pass (`Qwen36Conversations::write_together`), write the tokens each writes alone: with the 4-byte and the 4-bit wires, a split attention past its
/// length, a stop reached by one before the others, a second round without the conversation at work, and (drafts off) each saves at the end, to the byte, what it saves alone; with drafts on, the last one left
/// writes with the draft head and the tokens are the same.
#[test]
fn conversations_written_together_write_what_each_writes_alone() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let prompts = [
        ids[..30].to_vec(),
        ids[50..80].to_vec(),
        ids[12..20].to_vec(),
    ];
    for (nodes, split, wire, drafting) in [
        (1, None, Wire::F32, false),
        (4, None, INT4, false),
        (4, Some(36), Wire::F32, false),
        (2, None, Wire::F32, true),
        (4, Some(36), INT4, true),
    ] {
        let write = |node: &mut Qwen36Node,
                     link: &mut mesh_engine::nemotron_ring::ChannelLinks,
                     talk: &mut Conversation<Qwen36Node>,
                     text: &[u32],
                     tokens: usize,
                     stop: &[u32]|
         -> Vec<u32> {
            let mut out = Vec::new();
            talk.reply(node, text, tokens, stop, link, wire, &mut |t| out.push(t))
                .unwrap();
            out
        };
        // what each conversation writes alone: the first token after its prompt, then up to 11 more, then up to 5 more (the second round: conversations 1 and 2)
        let alone = |k: usize, stop: &[u32]| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_drafting(drafting).unwrap();
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = write(node, link, &mut talk, &prompts[k], 1, &[]);
                tokens.extend(write(node, link, &mut talk, &[], 11, stop));
                if k > 0 {
                    tokens.extend(write(node, link, &mut talk, &[], 5, &[]));
                }
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                (tokens, saved)
            })
        };
        // a stop that the third conversation reaches early
        let early = alone(2, &[])[0].0[4];
        let stop = [early];
        let each: Vec<_> = (0..3).map(|k| alone(k, &stop)).collect();
        // the rows in a part each, all in one part (the matrices on all of them together) and in two parts; and computed by lanes (PERF-320), a thread each with parts of its own
        for (grouped, lanes) in [
            (None, false),
            (Some(1), false),
            (Some(2), false),
            (None, true),
            (Some(2), true),
        ] {
            let together = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_drafting(drafting).unwrap();
                node.set_together_parts(grouped);
                node.set_threads(2);
                node.set_lanes(lanes);
                let mut held = Qwen36Conversations::new(16, false, 4);
                let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 3];
                for k in [1, 2, 0] {
                    held.switch(node, k).unwrap();
                    tokens[k] = write(node, link, held.talk(), &prompts[k], 1, &[]);
                }
                assert!(
                    held.refuses_writing(3).is_some()
                        && held
                            .write_together(
                                node,
                                &[(0, 4), (0, 4)],
                                &[],
                                link,
                                wire,
                                &mut |_, _| ()
                            )
                            .is_err(),
                    "unknown or twice"
                );
                let replies = held
                    .write_together(
                        node,
                        &[(0, 11), (1, 11), (2, 11)],
                        &stop,
                        link,
                        wire,
                        &mut |k, t| tokens[k].push(t),
                    )
                    .unwrap();
                assert!(
                    replies[2].stopped && replies[2].tokens < 11,
                    "the third stops early: {replies:?}"
                );
                assert_eq!(held.at_work(), 0);
                held.write_together(node, &[(1, 5), (2, 5)], &[], link, wire, &mut |k, t| {
                    tokens[k].push(t)
                })
                .unwrap();
                let saved: Vec<Vec<u8>> = (0..3)
                    .map(|k| {
                        held.switch(node, k).unwrap();
                        let mut saved = Vec::new();
                        node.save_talk(held.current(), "settings", &mut saved)
                            .unwrap();
                        saved
                    })
                    .collect();
                (tokens, saved)
            });
            assert!(
                together.iter().all(|t| t.0 == together[0].0),
                "{nodes} nodes disagree"
            );
            #[allow(clippy::needless_range_loop)]
            for k in 0..3 {
                assert_eq!(
                    together[0].0[k], each[k][0].0,
                    "{nodes} nodes, split {split:?}, drafting {drafting}, grouped {grouped:?}: conversation {k}"
                );
                if !drafting {
                    for (node, together) in together.iter().enumerate() {
                        assert!(
                            together.1[k] == each[k][node].1,
                            "{nodes} nodes, split {split:?}, grouped {grouped:?}: node {node} would not save what conversation {k} saves alone"
                        );
                    }
                }
            }
            println!(
                "{nodes} nodes, split {split:?}, drafting {drafting}, grouped {grouped:?}: {:?}",
                together[0].0
            );
        }
    }
}

/// Two or three conversations written together while each drafts with its own draft head (`set_drafts_together`): each writes the tokens it writes alone, every node the same, whether the drafts are right or
/// taken back, with stops and the most a turn may write, a split attention from a length passed in the rounds, the 4-bit wire, sums in flight; written together and served as turns beside a long read. The
/// rounds must have read drafts, taken some and refused some (else the test shows nothing).
#[test]
fn conversations_that_draft_while_they_write_together_write_what_each_writes_alone() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let prompts = [
        ids[..30].to_vec(),
        ids[50..80].to_vec(),
        ids[12..20].to_vec(),
    ];
    let (mut drafted, mut taken, mut refused, mut with_known) =
        (0_usize, 0_usize, 0_usize, 0_usize);
    for (nodes, split, wire, forced, flight) in [
        (2, None, Wire::F32, Some(2), false),
        (4, None, INT4, Some(2), true),
        (4, Some(36), INT4, Some(3), true),
        (4, Some(36), Wire::F32, Some(1), false),
        (4, None, INT4, None, false),
        (4, Some(200), INT4, Some(2), true),
    ] {
        let wired = |link: &mut mesh_engine::nemotron_ring::ChannelLinks| {
            if wire == INT4 {
                link.set_radix(4);
                link.set_radix_up_to(6 * 40);
            }
        };
        let alone = |k: usize, most: usize, stop: &[u32]| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_forced_drafts(forced);
                node.set_gating(false);
                node.set_round_flight(Some(flight));
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = Vec::new();
                talk.reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                    tokens.push(t)
                })
                .unwrap();
                talk.reply(node, &[], most, stop, link, wire, &mut |t| tokens.push(t))
                    .unwrap();
                tokens
            })
        };
        // and what it writes when it writes on alone afterwards: the state it was left in
        let on = |k: usize, stop: &[u32]| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_forced_drafts(forced);
                node.set_gating(false);
                node.set_round_flight(Some(flight));
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = Vec::new();
                talk.reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                    tokens.push(t)
                })
                .unwrap();
                talk.reply(node, &[], 20, stop, link, wire, &mut |_| ())
                    .unwrap();
                tokens.clear();
                talk.reply(node, &[], 8, &[], link, wire, &mut |t| tokens.push(t))
                    .unwrap();
                tokens
            })
        };
        let early = alone(2, 20, &[])[0][6];
        let stop = [early];
        let each: Vec<_> = (0..3).map(|k| alone(k, 20, &stop)[0].clone()).collect();
        let after: Vec<_> = (0..3).map(|k| on(k, &stop)[0].clone()).collect();
        // known drafts: after each conversation's token the ones it writes next, every third time with the second one wrong
        let known: std::collections::HashMap<(usize, u32), Vec<u32>> = (0..3)
            .flat_map(|k| {
                let tokens = &each[k];
                let read = prompts[k].len();
                (0..tokens.len()).map(move |i| {
                    let mut next: Vec<u32> = tokens[i + 1..tokens.len().min(i + 4)].to_vec();
                    if i % 3 == 2 && next.len() > 1 {
                        next[1] = (next[1] + 1) % 64;
                    }
                    ((read + i, tokens[i]), next)
                })
            })
            .collect();
        let known = std::sync::Arc::new(known);
        // threads: with two, a pass of conversations that draft is computed by lanes of conversations (where nothing passes a split's length)
        for (writers, hinted, threads) in [
            (2_usize, false, 1),
            (3, false, 2),
            (2, true, 2),
            (3, true, 1),
            (3, true, 3),
        ] {
            if hinted && forced.is_none() {
                continue;
            }
            // the writers' heads drafting a step at a time together (PERF-342) or one after the other
            let written = |heads: bool| {
                on_ring(&mut drafting_ring(nodes, split), |node, link| {
                    wired(link);
                    node.set_forced_drafts(forced);
                    node.set_gating(false);
                    node.set_round_flight(Some(flight));
                    node.set_threads(threads);
                    node.set_heads_together(heads);
                    node.set_drafts_together(3, 2);
                    node.set_drafts_known(hinted.then(|| known.clone()));
                    node.set_certainty(true);
                    let mut held = Qwen36Conversations::new(16, false, 4);
                    let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 3];
                    for k in [2, 1, 0] {
                        held.switch(node, k).unwrap();
                        held.talk()
                            .reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                                tokens[k].push(t)
                            })
                            .unwrap();
                    }
                    let which: Vec<(usize, usize)> = (3 - writers..3).map(|k| (k, 20)).collect();
                    held.write_together(node, &which, &stop, link, wire, &mut |k, t| {
                        tokens[k].push(t)
                    })
                    .unwrap();
                    let judged = node.take_certainties();
                    let counted = node.drafts_totals();
                    let went_on: Vec<Vec<u32>> = (3 - writers..3)
                        .map(|k| {
                            held.switch(node, k).unwrap();
                            let mut more = Vec::new();
                            held.talk()
                                .reply(node, &[], 8, &[], link, wire, &mut |t| more.push(t))
                                .unwrap();
                            more
                        })
                        .collect();
                    (tokens, judged, went_on, counted)
                })
            };
            let together = written(true);
            let in_turn = written(false);
            // the same drafts, with the same certainty, either way
            for (node, (a, b)) in together.iter().zip(&in_turn).enumerate() {
                assert!(
                    a.0 == b.0 && a.1 == b.1 && a.2 == b.2,
                    "{nodes} nodes, split {split:?}, forced {forced:?}, {writers} writers, known {hinted}: node {node}: heads together draft otherwise than one after the other: {:?} against {:?}",
                    a.1,
                    b.1
                );
            }
            assert!(
                together.iter().all(|t| t.0 == together[0].0),
                "{nodes} nodes disagree"
            );
            for (k, alone) in each.iter().enumerate().skip(3 - writers) {
                assert_eq!(
                    &together[0].0[k], alone,
                    "{nodes} nodes, split {split:?}, forced {forced:?}, flight {flight}, {writers} writers, known {hinted}: conversation {k}"
                );
            }
            for (more, alone) in together[0].2.iter().zip(&after[3 - writers..]) {
                assert_eq!(
                    more, alone,
                    "{nodes} nodes, split {split:?}, forced {forced:?}, {writers} writers, known {hinted}, {threads} threads: written on afterwards"
                );
            }
            // what the node counts for its status (`drafts_totals`) holds every draft that was judged, on every node alike
            let counted = together[0].3;
            assert!(
                together.iter().all(|t| t.3 == counted),
                "{nodes} nodes count the drafts otherwise"
            );
            assert!(
                counted.0 as usize >= together[0].1.len()
                    && counted.1 as usize >= together[0].1.iter().filter(|j| j.2).count()
                    && counted.1 <= counted.0,
                "{nodes} nodes, forced {forced:?}, {writers} writers: counted {counted:?} against {} judged",
                together[0].1.len()
            );
            if hinted {
                with_known += together[0].1.iter().filter(|j| j.2).count();
            }
            drafted += together[0].1.len();
            taken += together[0].1.iter().filter(|j| j.2).count();
            refused += together[0].1.iter().filter(|j| !j.2).count();
            // served as turns, a long text read in pieces beside them, a turn of its own most of tokens
            let long: Vec<u32> = ids
                .iter()
                .rev()
                .chain(ids.iter())
                .copied()
                .cycle()
                .take(61)
                .collect();
            let long_alone = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                let mut talk = Conversation::<Qwen36Node>::new(16);
                let mut tokens = Vec::new();
                talk.reply(node, &long, 4, &[], link, wire, &mut |t| tokens.push(t))
                    .unwrap();
                tokens
            });
            let served = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                wired(link);
                node.set_forced_drafts(forced);
                node.set_gating(false);
                node.set_round_flight(Some(flight));
                node.set_threads(threads);
                node.set_drafts_together(3, 2);
                node.set_drafts_known(hinted.then(|| known.clone()));
                let mut held = Qwen36Conversations::new(16, false, 4);
                held.set_read_piece(3);
                let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); 4];
                for k in [0, 1] {
                    held.switch(node, k).unwrap();
                    held.talk()
                        .reply(node, &prompts[k], 1, &[], link, wire, &mut |t| {
                            tokens[k].push(t)
                        })
                        .unwrap();
                }
                held.take_up(node, 0, &[], 13, &stop, Choice::GREEDY)
                    .unwrap();
                held.take_up(node, 1, &[], 20, &stop, Choice::GREEDY)
                    .unwrap();
                let mut step = 0;
                while held.serving() > 0 {
                    if step == 2 {
                        held.take_up(node, 3, &long, 4, &[], Choice::GREEDY)
                            .unwrap();
                    }
                    held.serve_step(node, step % 2 == 0, link, wire, &mut |k, t| {
                        tokens[k].push(t)
                    })
                    .unwrap();
                    step += 1;
                    assert!(step < 400, "the turns end");
                }
                tokens
            });
            assert!(
                served.iter().all(|s| s == &served[0]),
                "{nodes} nodes disagree"
            );
            let most = |k: usize, most: usize| &each[k][..each[k].len().min(most + 1)];
            assert_eq!(
                served[0][0],
                most(0, 13),
                "{nodes} nodes, split {split:?}, forced {forced:?}: served, conversation 0"
            );
            assert_eq!(
                served[0][1],
                most(1, 20),
                "{nodes} nodes, split {split:?}, forced {forced:?}: served, conversation 1"
            );
            assert_eq!(
                served[0][3], long_alone[0],
                "{nodes} nodes, split {split:?}, forced {forced:?}: the long text"
            );
        }
    }
    println!(
        "drafts read by conversations written together: {drafted}, taken {taken} ({with_known} where drafts were known), refused {refused}"
    );
    assert!(
        with_known > 40 && refused > 0,
        "the rounds took {taken} drafts ({with_known} known) and refused {refused}"
    );
}

/// Parts of several conversations' rows with their sums scattered (`set_scatter_together`, PERF-316), in one part one sum after the other and in two parts in flight together (PERF-322): every node writes the
/// same tokens, lanes or not the same tokens and bytes, and the scattered way is the one taken (it rounds once more, so a conversation then holds other bytes than with the sums in groups of four).
#[test]
fn conversations_written_together_with_scattered_sums_agree_on_every_node() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let prompts = [
        ids[..30].to_vec(),
        ids[50..80].to_vec(),
        ids[12..20].to_vec(),
        ids[40..52].to_vec(),
        ids[3..17].to_vec(),
        ids[60..71].to_vec(),
        ids[25..41].to_vec(),
        ids[44..53].to_vec(),
    ];
    // a part of four rows of the tiny model is the least a ring of four can cut (whole blocks of the 8-bit wire for every node)
    for (split, wire, users, parts) in [
        (None, INT4, 4_usize, 1_usize),
        (Some(36), Wire::Q8, 4, 1),
        (None, INT4, 8, 2),
        (None, Wire::Q8, 8, 2),
    ] {
        #[allow(clippy::type_complexity)]
        let run = |scatter: bool, lanes: bool| -> Vec<(Vec<Vec<u32>>, Vec<Vec<u8>>)> {
            let mut nodes = drafting_ring(4, split);
            std::thread::scope(|scope| {
                let handles: Vec<_> = nodes
                    .iter_mut()
                    .zip(channel_links(4))
                    .map(|(node, mut link)| {
                        let prompts = &prompts;
                        scope.spawn(move || {
                            link.set_radix(4);
                            node.set_drafting(false).unwrap();
                            node.set_together_parts(Some(parts));
                            node.set_scatter_together(scatter);
                            node.set_threads(2);
                            node.set_lanes(lanes);
                            let mut held = Qwen36Conversations::new(16, false, users);
                            let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); users];
                            for k in 0..users {
                                held.switch(node, k).unwrap();
                                held.talk()
                                    .reply(node, &prompts[k], 1, &[], &mut link, wire, &mut |t| {
                                        tokens[k].push(t)
                                    })
                                    .unwrap();
                            }
                            let which: Vec<(usize, usize)> = (0..users).map(|k| (k, 9)).collect();
                            held.write_together(node, &which, &[], &mut link, wire, &mut |k, t| {
                                tokens[k].push(t)
                            })
                            .unwrap();
                            let saved = (0..users)
                                .map(|k| {
                                    held.switch(node, k).unwrap();
                                    let mut saved = Vec::new();
                                    node.save_talk(held.current(), "settings", &mut saved)
                                        .unwrap();
                                    saved
                                })
                                .collect();
                            (tokens, saved)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a node of the ring panicked"))
                    .collect()
            })
        };
        let (plain, scattered, one_thread) = (run(false, true), run(true, true), run(true, false));
        assert!(
            scattered.iter().all(|node| node.0 == scattered[0].0),
            "split {split:?}, {wire:?}, {users} in {parts}: the nodes disagree"
        );
        assert!(scattered[0].0.iter().all(|t| t.len() == 10));
        assert!(
            scattered[0].1 != plain[0].1,
            "split {split:?}, {wire:?}, {users} in {parts}: the sums were not scattered"
        );
        for (node, other) in scattered.iter().zip(&one_thread) {
            assert!(
                node.0 == other.0 && node.1 == other.1,
                "split {split:?}, {wire:?}, {users} in {parts}: lanes changed what scattered sums write"
            );
        }
        println!(
            "split {split:?}, {wire:?}, {users} in {parts}: scattered {:?} against {:?}",
            scattered[0].0, plain[0].0
        );
    }
}

/// The draft head that reads only the last rows of a long read (`set_draft_window`) writes the tokens it writes reading all of it: through a saved point from before what it skipped, a save and a load. It skips the
/// older rows of the read (it holds none of them) and holds far fewer positions than the sequence after writing on.
#[test]
fn a_draft_head_that_reads_a_window_of_a_long_read_writes_the_same_tokens() {
    let ids = ids();
    let (start, more) = ids.split_at(40);
    let more = &more[..12];
    for (nodes, split) in [(1, None), (4, None), (4, Some(44))] {
        let run = |window: Option<usize>| {
            let mut ring = drafting_ring(nodes, split);
            on_ring(&mut ring, |node, link| {
                node.set_draft_window(window);
                let write = |talk: &mut Conversation<Qwen36Node>,
                             node: &mut Qwen36Node,
                             link: &mut _,
                             text: &[u32],
                             tokens: usize| {
                    let mut out = Vec::new();
                    talk.reply(node, text, tokens, &[], link, Wire::F32, &mut |t| {
                        out.push(t)
                    })
                    .unwrap();
                    out
                };
                let mut talk = Conversation::<Qwen36Node>::new(16);
                // few rows: the head waits for them, skips none
                talk.read(node, &start[..6], link, Wire::F32).unwrap();
                let early = talk.mark(node);
                talk.read(node, &start[6..], link, Wire::F32).unwrap();
                let skipped = (node.draft_positions(), node.draft_held());
                let mut log = vec![write(&mut talk, node, link, more, 20)];
                let held = (node.draft_held(), node.positions());
                // back to before what the head skipped, and on again
                talk.back(node, early).unwrap();
                log.push(write(&mut talk, node, link, &start[6..], 15));
                let mut saved = Vec::new();
                node.save_talk(&talk, "settings", &mut saved).unwrap();
                log.push(write(&mut talk, node, link, &[], 12));
                let stored = node.read_talk("settings", &mut &saved[..]).unwrap();
                node.load_talk(&mut talk, stored);
                log.push(write(&mut talk, node, link, &[], 12));
                (log, skipped, held)
            })
            .swap_remove(0)
        };
        let (whole, kept, whole_held) = run(Some(0));
        let (windowed, skipped, held) = run(Some(8));
        assert_eq!(windowed, whole, "{nodes} nodes, split {split:?}");
        assert_eq!(
            windowed[2], windowed[3],
            "{nodes} nodes: written again from the save"
        );
        // whole: nothing skipped, so the head holds what it was given; a window: rows skipped, none held until it drafts
        assert_eq!(
            kept.0, 0,
            "{nodes} nodes: a head that reads all skips nothing"
        );
        assert!(
            skipped.0 > 20 && skipped.1 == 0,
            "{nodes} nodes: {skipped:?}"
        );
        assert!(
            held.0 + 20 < held.1 && held.0 < whole_held.0,
            "{nodes} nodes: held {held:?} against {whole_held:?}"
        );
    }
}

/// The draft head that reads the rows it will not draft from for their keys and values alone (PERF-299: no attention, no experts, no sums for them) is, to the bit, the head that read their whole streams: what it drafts
/// from the last row is the same, with the waiting rows read 150 at a time by `keep_up` or all together as `draft_probe` reads them, in rings of 1 and 4 and with a split attention (a layer past its length is read whole).
#[test]
fn the_draft_head_read_for_its_keys_and_values_alone_is_the_head_read_whole() {
    let ids = ids();
    let long: Vec<u32> = ids.iter().cycle().take(300).copied().collect();
    for (nodes, split) in [(1, None), (4, None), (4, Some(100))] {
        let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            node.set_draft_window(Some(0));
            // the whole streams: `hidden_after` leaves the rows waiting and `draft_probe` reads them all through the head
            node.reset();
            node.hidden_after(&long, link, Wire::F32).unwrap();
            let whole = node.draft_probe(5, link, Wire::F32).unwrap();
            // keys and values only: the rows are read 150 at a time as they wait, the last ones when the head drafts
            node.reset();
            for chunk in long.chunks(50) {
                node.forward_read(chunk, link, Wire::F32).unwrap();
            }
            assert!(
                node.draft_positions() >= 150,
                "the head read the waiting rows as they piled up"
            );
            let alone = node.draft_probe(5, link, Wire::F32).unwrap();
            (
                whole.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                alone.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            )
        });
        let (whole, alone) = &got[0];
        assert_eq!(
            whole, alone,
            "{nodes} nodes, split {split:?}: the head read for its keys and values alone drafts differently"
        );
    }
}

/// The draft head's input matrix computed in parts among the nodes for the rows it reads many at a time (PERF-300), the parts put together by a sum on the exact wire, gives, to the bit, what the head computing it whole
/// gives: what it drafts from the last row after reading 200 rows at once is the same, on rings of 2, 4 and 8.
#[test]
fn the_draft_head_s_input_matrix_computed_in_parts_gives_the_matrix_computed_whole() {
    let ids = ids();
    let long: Vec<u32> = ids.iter().cycle().take(200).copied().collect();
    for nodes in [2, 4, 8] {
        let got = on_ring(&mut drafting_ring(nodes, None), |node, link| {
            node.set_draft_window(Some(0));
            let mut probes = Vec::new();
            for split in [false, true] {
                node.set_split_join(split);
                node.reset();
                node.hidden_after(&long, link, Wire::F32).unwrap();
                probes.push(
                    node.draft_probe(5, link, Wire::F32)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<u32>>(),
                );
            }
            probes
        });
        for (me, probes) in got.iter().enumerate() {
            assert_eq!(
                probes[0], probes[1],
                "{nodes} nodes, node {me}: the input matrix in parts is not the matrix whole"
            );
        }
        assert!(
            got.iter().all(|p| p[1] == got[0][1]),
            "{nodes} nodes: not the same stream on every node"
        );
    }
}

/// Rows the draft head only keeps, of a split attention, read each by a node that keeps it (PERF-333), leave the head with the keys and values it has when every node reads them through the input matrix's parts: the
/// drafts, the tokens and the head's next stream are the same bits, with the rows below the split's length, straddling it and beyond it, read while the prompt goes by (a window of all of them) or when the head
/// first drafts (a window of 64), then again after a second long read; on rings of 4 and 8, the whole cache and the integer stack with the 8-bit cache.
#[test]
fn rows_the_draft_head_only_keeps_read_by_their_owners_leave_it_the_same_keys_and_values() {
    let ids = ids();
    let long: Vec<u32> = ids.iter().cycle().take(150).copied().collect();
    let more: Vec<u32> = ids.iter().rev().cycle().take(90).copied().collect();
    for (nodes, split, integers) in [
        (4, 0, false),
        (4, 37, false),
        (4, 1000, false),
        (4, 200, true),
        (4, 50, true),
        (8, 31, false),
        (8, 185, false),
    ] {
        for window in [0, 64] {
            let mut ring = drafting_ring(nodes, Some(split));
            if integers {
                // the layers on the integer kernel before the head is added (the tiny head is too narrow for it), and the 8-bit cache
                let weights = mesh_model::qwen36::load_qwen36_mtp(&fixture())
                    .unwrap()
                    .expect("a draft head");
                ring = ring_of(nodes, Some(split))
                    .into_iter()
                    .map(|node| {
                        let mut node = node.with_integer_stack(IntParts::BASE).unwrap();
                        node.add_draft_head(&weights).unwrap();
                        node.set_cache_kind(CacheKind::Int8).unwrap();
                        node
                    })
                    .collect();
            }
            let got = on_ring(&mut ring, |node, link| {
                node.set_draft_window(Some(window));
                node.set_forced_drafts(Some(2));
                let mut ways = Vec::new();
                for owners in [false, true] {
                    node.set_catch_up_by_owners(owners);
                    node.reset();
                    let (mut tokens, mut probes) = (Vec::new(), Vec::new());
                    for read in [&long, &more] {
                        let mut last = node.next_token_after(read, link, Wire::F32).unwrap();
                        tokens.push(last);
                        for _ in 0..2 {
                            let round = node
                                .draft_round(last, 8, &[], link, Wire::F32)
                                .unwrap()
                                .expect("a round");
                            last = round[round.len() - 1];
                            tokens.extend(round);
                        }
                        probes.push(
                            node.draft_probe(last, link, Wire::F32)
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<u32>>(),
                        );
                        tokens.push(node.next_token_after(&[last], link, Wire::F32).unwrap());
                    }
                    ways.push((tokens, probes, node.draft_held()));
                }
                ways
            });
            for (me, ways) in got.iter().enumerate() {
                assert_eq!(
                    ways[0], ways[1],
                    "{nodes} nodes, node {me}, split {split}, window {window}, integers {integers}"
                );
            }
            assert!(
                got.iter().all(|ways| ways == &got[0]),
                "{nodes} nodes, split {split}, window {window}: not the same on every node"
            );
        }
    }
}

/// A pass of many rows through the linear layers, each value head of a node on a thread for all the rows (PERF-301, two threads), gives, to the bit, the streams of one row at a time and leaves the layers' states and
/// histories as they are after the rows one at a time (the five tokens read after it are the same too), on rings of 1, 2 and 4.
#[test]
fn a_pass_of_many_rows_through_the_linear_layers_by_value_head_gives_the_bits_of_a_row_at_a_time() {
    let ids = ids();
    let (prompt, after) = (&ids[..40], &ids[40..45]);
    for nodes in [1, 2, 4] {
        let got = on_ring(&mut ring(nodes), |node, link| {
            node.set_threads(2);
            let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            node.reset();
            let mut together = bits(&node.hidden_after(prompt, link, Wire::F32).unwrap());
            for &id in after {
                together.extend(bits(&node.hidden_after(&[id], link, Wire::F32).unwrap()));
            }
            node.reset();
            let mut alone = Vec::new();
            for &id in prompt.iter().chain(after) {
                alone.extend(bits(&node.hidden_after(&[id], link, Wire::F32).unwrap()));
            }
            (together, alone)
        });
        for (me, (together, alone)) in got.iter().enumerate() {
            assert_eq!(together, alone, "{nodes} nodes, node {me}");
        }
    }
}

/// A round's rows travel in one message of every sum (or in parts): every token and every row's stream are, to the bit, those of one row at a time, on the rounding wires too, by pairs and by groups of four.
#[test]
fn a_round_in_one_message_gives_the_bits_of_one_row_at_a_time_on_the_rounding_wires() {
    let ids = ids();
    let prompt = &ids[..30];
    for (nodes, split, radix) in [
        (2, None, 2),
        (4, None, 4),
        (4, Some(33), 4),
        (8, Some(31), 4),
    ] {
        for wire in [Wire::Q8, INT4] {
            // one row a round: the tokens and, per position read, the stream after the final norm
            let single = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                link.set_radix(radix);
                node.reset();
                let (mut tokens, mut streams) = (
                    vec![node.next_token_after(prompt, link, wire).unwrap()],
                    Vec::new(),
                );
                while tokens.len() < 20 {
                    let (next, stream) = node
                        .next_after_drafts(tokens[tokens.len() - 1], &[], link, wire)
                        .unwrap();
                    tokens.extend(next);
                    streams.extend(stream.iter().map(|v| v.to_bits()));
                }
                (tokens, streams)
            })
            .swap_remove(0);
            for parts in [1, 2, 4] {
                let rounds: [(usize, Option<usize>); 6] = [
                    (3, None),
                    (2, Some(0)),
                    (3, Some(1)),
                    (1, None),
                    (3, Some(2)),
                    (2, None),
                ];
                let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                    link.set_radix(radix);
                    node.reset();
                    node.set_round_parts(Some(parts));
                    let want = &single.0;
                    let (mut tokens, mut streams) = (
                        vec![node.next_token_after(prompt, link, wire).unwrap()],
                        Vec::new(),
                    );
                    for &(count, spoiled) in rounds.iter().cycle() {
                        let at = tokens.len();
                        if at + count >= want.len() {
                            break;
                        }
                        let mut drafts = want[at..at + count].to_vec();
                        if let Some(i) = spoiled {
                            drafts[i] = (drafts[i] + 1) % VOCAB as u32;
                        }
                        let (next, stream) = node
                            .next_after_drafts(tokens[at - 1], &drafts, link, wire)
                            .unwrap();
                        tokens.extend(next);
                        streams.extend(stream.iter().map(|v| v.to_bits()));
                    }
                    (tokens, streams)
                });
                let (tokens, streams) = &got[0];
                assert!(tokens.len() > 10);
                assert_eq!(
                    tokens[..],
                    single.0[..tokens.len()],
                    "{nodes} nodes, split {split:?}, radix {radix}, {wire:?}, {parts} parts: tokens"
                );
                assert!(
                    streams[..] == single.1[..streams.len()],
                    "{nodes} nodes, split {split:?}, radix {radix}, {wire:?}, {parts} parts: the streams' bits"
                );
            }
        }
    }
}

/// A ring times its rounds at its start: every node keeps the same choice, the sequence is left empty, and what it writes then is what it writes without drafts, however it chose.
#[test]
fn a_ring_that_timed_its_rounds_writes_the_same_tokens() {
    let ids = ids();
    let prompt = &ids[..30];
    for (nodes, split) in [(2, None), (4, None), (4, Some(33))] {
        let want = plain(&mut drafting_ring(nodes, split), prompt, 24);
        let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            let times = node
                .time_rounds(link, Wire::F32, 3)
                .unwrap()
                .expect("a ring with a draft head has something to choose");
            assert_eq!(node.positions(), 0);
            assert_eq!(node.draft_positions(), 0);
            assert!(
                times
                    .parts
                    .iter()
                    .enumerate()
                    .all(|(k, &p)| p == 1 || p == k + 2 || (k == 2 && p == 2)),
                "{times:?}"
            );
            assert!(
                times.plain_ms > 0.
                    && times.round_ms.iter().all(|&ms| ms > 0.)
                    && (0.2..=1.5).contains(&times.draft_cost),
                "{times:?}"
            );
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            while written.len() < want.len() {
                let (last, most) = (written[written.len() - 1], want.len() - written.len());
                match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                    Some(tokens) => written.extend(tokens),
                    None => written.push(node.next_token_after(&[last], link, Wire::F32).unwrap()),
                }
            }
            (
                written,
                node.round_choice().0,
                node.round_choice().1.to_bits(),
            )
        });
        assert!(
            got.iter().all(|g| (g.1, g.2) == (got[0].1, got[0].2)),
            "{nodes} nodes chose differently"
        );
        assert_eq!(got[0].0, want, "{nodes} nodes, split {split:?}");
    }
    // a ring of one has nothing to choose
    let alone = on_ring(&mut drafting_ring(1, None), |node, link| {
        node.time_rounds(link, Wire::F32, 3).unwrap()
    });
    assert_eq!(alone[0], None);
}

/// For measurements the drafts of every round can be set: each round then reads that many, never past the tokens asked for, and the tokens stay those of one at a time.
#[test]
fn rounds_with_a_set_number_of_drafts_write_the_same_tokens() {
    let ids = ids();
    let prompt = &ids[..30];
    let want = plain(&mut drafting_ring(4, None), prompt, 24);
    for set in 0..=3 {
        let got = on_ring(&mut drafting_ring(4, None), |node, link| {
            node.reset();
            node.set_forced_drafts(Some(set));
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            while written.len() < want.len() {
                let (last, most) = (written[written.len() - 1], want.len() - written.len());
                match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                    Some(tokens) => {
                        assert_eq!(node.last_drafts(), set.min(most - 1));
                        written.extend(tokens);
                    }
                    None => {
                        assert!(
                            set == 0 || most < 2,
                            "{set} drafts, {most} to write: no round"
                        );
                        written.push(node.next_token_after(&[last], link, Wire::F32).unwrap());
                    }
                }
            }
            written
        });
        assert_eq!(got[0], want, "{set} drafts a round");
    }
}

/// Drafts copied from the sequence (`set_copy_drafts`) change no token and no state: written with copies of many lengths, with the head's drafts where there is nothing to copy, the tokens are those of one at a time,
/// the node's tokens to copy from are the ones it read, and the draft head after them holds what it holds after reading them one at a time. On rings of 1 to 8 nodes, a split attention past its length, and the 4-bit
/// wire. Over the cases, rounds copied both drafts the model took and drafts it did not.
#[test]
fn drafts_copied_from_the_sequence_change_no_token_and_no_state() {
    let ids = ids();
    // a prompt that says part of itself again, so that there is something to copy at once
    let prompt: Vec<u32> = ids[..20]
        .iter()
        .chain(&ids[4..14])
        .chain(&ids[..8])
        .copied()
        .collect();
    let (mut taken_of_all, mut refused_of_all, mut longest) = (0, 0, 0);
    for (nodes, split, wire) in [
        (1, None, Wire::F32),
        (2, None, Wire::F32),
        (4, None, INT4),
        (4, Some(0), Wire::F32),
        (4, Some(50), INT4),
        (8, Some(45), Wire::F32),
    ] {
        let want = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            let mut tokens = vec![node.next_token_after(&prompt, link, wire).unwrap()];
            while tokens.len() < 90 {
                let last = tokens[tokens.len() - 1];
                tokens.push(node.next_token_after(&[last], link, wire).unwrap());
            }
            tokens
        })
        .swap_remove(0);
        for copy in [(1, 15), (1, 3), (2, 7), (4, 2), (6, 7)] {
            let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_copy_drafts(Some(copy));
                let mut written = vec![node.next_token_after(&prompt, link, wire).unwrap()];
                let mut longest = 0;
                while written.len() < want.len() {
                    let (last, most) = (written[written.len() - 1], want.len() - written.len());
                    let copied = node.take_copy_tally();
                    assert_eq!(copied.0, 0, "taken after every round");
                    match node.draft_round(last, most, &[], link, wire).unwrap() {
                        Some(tokens) => {
                            assert!(tokens.len() <= most);
                            written.extend(tokens);
                        }
                        None => written.push(node.next_token_after(&[last], link, wire).unwrap()),
                    }
                    let round = node.take_copy_tally();
                    if round.0 > 0 {
                        assert!(
                            round.1 as usize == node.last_drafts()
                                && round.1 <= copy.1 as u64
                                && round.2 <= round.1,
                            "{round:?}"
                        );
                        longest = longest.max(node.last_drafts());
                    }
                    let read: Vec<u32> = prompt
                        .iter()
                        .chain(&written[..written.len() - 1])
                        .copied()
                        .collect();
                    assert_eq!(
                        node.copy_history(),
                        &read[..],
                        "the tokens to copy from are the ones read"
                    );
                    assert_eq!(node.positions(), read.len());
                }
                let probe = node
                    .draft_probe(written[written.len() - 1], link, wire)
                    .unwrap();
                let next = node
                    .next_token_after(&[written[written.len() - 1]], link, wire)
                    .unwrap();
                (
                    written,
                    next,
                    probe.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                    longest,
                )
            });
            // the tally was taken round by round: count over the run again
            let tally = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_copy_drafts(Some(copy));
                let mut written = vec![node.next_token_after(&prompt, link, wire).unwrap()];
                while written.len() < want.len() {
                    let (last, most) = (written[written.len() - 1], want.len() - written.len());
                    match node.draft_round(last, most, &[], link, wire).unwrap() {
                        Some(tokens) => written.extend(tokens),
                        None => written.push(node.next_token_after(&[last], link, wire).unwrap()),
                    }
                }
                node.take_copy_tally()
            })
            .swap_remove(0);
            assert!(
                got.iter()
                    .all(|g| (&g.0, g.1, &g.2) == (&got[0].0, got[0].1, &got[0].2)),
                "{nodes} nodes disagree, copy {copy:?}"
            );
            let (written, next, probe, long) = &got[0];
            assert_eq!(
                written[..],
                want[..written.len()],
                "{nodes} nodes, split {split:?}, copy {copy:?}"
            );
            let read: Vec<u32> = prompt
                .iter()
                .chain(&written[..written.len() - 1])
                .copied()
                .collect();
            let straight = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                for id in &read {
                    node.forward_read(&[*id], link, wire).unwrap();
                }
                let probe = node
                    .draft_probe(written[written.len() - 1], link, wire)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u32>>();
                (
                    node.next_token_after(&[written[written.len() - 1]], link, wire)
                        .unwrap(),
                    probe,
                )
            });
            assert_eq!(
                (*next, probe),
                (straight[0].0, &straight[0].1),
                "{nodes} nodes, split {split:?}, copy {copy:?}: the state after the rounds"
            );
            println!(
                "{nodes} nodes, split {split:?}, copy {copy:?}: {} rounds copied {} drafts, {} taken; longest {long}",
                tally.0, tally.1, tally.2
            );
            (taken_of_all, refused_of_all, longest) = (
                taken_of_all + tally.2,
                refused_of_all + (tally.1 - tally.2),
                longest.max(*long),
            );
        }
    }
    assert!(
        taken_of_all > 0 && refused_of_all > 0 && longest > 3,
        "{taken_of_all} copied drafts taken, {refused_of_all} not, longest round {longest}"
    );
}

/// A node never told otherwise copies where 6 tokens agree, 7 drafts at most (`COPY_DRAFTS`, PERF-345); told `None`, nothing.
#[test]
fn a_node_copies_unless_told_not_to() {
    let ids = ids();
    // the first 12 tokens again at the end: with the 13th read next, the sequence ends as it did near its start
    let prompt: Vec<u32> = ids[..20].iter().chain(&ids[..12]).copied().collect();
    for off in [false, true] {
        let (rounds, drafts, _) = on_ring(&mut drafting_ring(4, None), |node, link| {
            if off {
                node.set_copy_drafts(None);
            }
            node.next_token_after(&prompt, link, INT4).unwrap();
            node.draft_round(ids[12], 20, &[], link, INT4).unwrap();
            node.take_copy_tally()
        })
        .swap_remove(0);
        assert_eq!(
            (rounds, drafts),
            if off { (0, 0) } else { (1, 7) },
            "off: {off}"
        );
    }
}

/// The brake off (`set_copy_brake(false)`, for measurements) changes no token and no state: where copies miss, it only copies in more rounds.
#[test]
fn the_brake_on_copies_changes_no_token_and_off_it_copies_more_where_copies_miss() {
    let ids = ids();
    // a prompt that says parts of itself again, which the stand-in goes on from otherwise: copies that miss
    let prompt: Vec<u32> = ids[..20]
        .iter()
        .chain(&ids[4..14])
        .chain(&ids[..8])
        .copied()
        .collect();
    let run = |brake: bool| {
        on_ring(&mut drafting_ring(4, None), |node, link| {
            node.set_copy_drafts(Some((1, 7)));
            node.set_copy_brake(brake);
            let mut written = vec![node.next_token_after(&prompt, link, INT4).unwrap()];
            while written.len() < 90 {
                let (last, left) = (written[written.len() - 1], 90 - written.len());
                match node.draft_round(last, left, &[], link, INT4).unwrap() {
                    Some(tokens) => written.extend(tokens),
                    None => written.push(node.next_token_after(&[last], link, INT4).unwrap()),
                }
            }
            (written, node.take_copy_tally())
        })
        .swap_remove(0)
    };
    let ((with, braked), (without, free)) = (run(true), run(false));
    assert_eq!(with, without);
    println!("copied rounds, drafts, taken: with the brake {braked:?}, without {free:?}");
    assert!(
        braked.0 > 0 && free.0 > braked.0,
        "with {braked:?}, without {free:?}"
    );
}

/// What a node says of its drafts for the administration screen (`drafts_totals`, roadmap R4.2): every draft the model read since the node began, copied or made by the head, and those it took. Counting changes no
/// token; the same numbers on every node; the copied rounds' own tally is part of them.
#[test]
fn a_node_counts_the_drafts_the_model_read_and_took() {
    let ids = ids();
    let prompt: Vec<u32> = ids[..20]
        .iter()
        .chain(&ids[4..14])
        .chain(&ids[..8])
        .copied()
        .collect();
    let (mut taken_of_all, mut asked_of_all) = (0, 0);
    // (the stand-in's drafts are seldom right: of these runs the 4 nodes with the split attention take some of the copied ones)
    let cases = [
        (1, None, Wire::F32, Some((1, 15))),
        (4, Some(50), INT4, Some((1, 15))),
        (4, Some(50), INT4, Some((1, 3))),
        (4, Some(50), INT4, None),
        (2, None, Wire::F32, None),
    ];
    for (nodes, split, wire, copy) in cases {
        let run = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            node.set_copy_drafts(copy);
            assert_eq!(
                node.drafts_totals(),
                (0, 0),
                "nothing read before the first round"
            );
            let mut written = vec![node.next_token_after(&prompt, link, wire).unwrap()];
            let (mut rounds, mut drafted_tokens) = (0_u64, 0_u64);
            while written.len() < 90 {
                let (last, left) = (written[written.len() - 1], 90 - written.len());
                match node.draft_round(last, left, &[], link, wire).unwrap() {
                    Some(tokens) => {
                        rounds += 1;
                        drafted_tokens += tokens.len() as u64 - 1;
                        written.extend(tokens);
                    }
                    None => written.push(node.next_token_after(&[last], link, wire).unwrap()),
                }
            }
            (
                written,
                node.drafts_totals(),
                node.take_copy_tally(),
                rounds,
                drafted_tokens,
            )
        });
        let (written, (asked, taken), copied, rounds, drafted_tokens) = run[0].clone();
        assert!(
            run.iter().all(|r| r.1 == (asked, taken) && r.0 == written),
            "{nodes} nodes disagree on the drafts counted"
        );
        // the tokens written beyond the first of each round are the drafts the model took, and every one of them was read
        assert_eq!(taken, drafted_tokens, "{nodes} nodes, copy {copy:?}");
        assert!(
            rounds > 0 && asked >= taken,
            "{nodes} nodes, copy {copy:?}: {asked} read, {taken} taken in {rounds} rounds"
        );
        assert!(
            asked >= copied.1 && taken >= copied.2,
            "the copied rounds are part of the count: {copied:?} of {asked}, {taken}"
        );
        if copy.is_none() {
            assert_eq!(copied, (0, 0, 0));
        }
        println!(
            "{nodes} nodes, split {split:?}, copy {copy:?}: {asked} drafts read, {taken} taken in {rounds} rounds (copied: {copied:?})"
        );
        (taken_of_all, asked_of_all) = (taken_of_all + taken, asked_of_all + asked);
    }
    assert!(
        taken_of_all > 0 && asked_of_all > taken_of_all,
        "{asked_of_all} drafts read over the cases, {taken_of_all} taken"
    );
}

/// Rounds of as many drafts as are ever copied, taken in part: right ones kept, the rest taken back from the middle of a long round, whose rows go a part each with their sums in flight where the nodes are two or
/// more; the tokens and the state are those of one at a time.
#[test]
fn long_rounds_of_drafts_taken_in_part_give_the_tokens_of_one_at_a_time() {
    let ids = ids();
    let prompt = &ids[..30];
    for (nodes, split, wire) in [
        (1, None, Wire::F32),
        (2, None, INT4),
        (4, None, Wire::F32),
        (4, Some(0), INT4),
        (4, Some(40), Wire::F32),
        (8, Some(38), INT4),
    ] {
        let want = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            let mut tokens = vec![node.next_token_after(prompt, link, wire).unwrap()];
            while tokens.len() < 80 {
                let last = tokens[tokens.len() - 1];
                tokens.push(node.next_token_after(&[last], link, wire).unwrap());
            }
            tokens
        })
        .swap_remove(0);
        let rounds: [(usize, Option<usize>); 6] = [
            (7, Some(5)),
            (15, None),
            (9, Some(0)),
            (15, Some(11)),
            (5, Some(4)),
            (4, None),
        ];
        let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            let mut written = vec![node.next_token_after(prompt, link, wire).unwrap()];
            for &(count, spoiled) in &rounds {
                let at = written.len();
                let mut drafts = want[at..at + count].to_vec();
                if let Some(i) = spoiled {
                    drafts[i] = (drafts[i] + 1) % VOCAB as u32;
                }
                let (tokens, _) = node
                    .next_after_drafts(written[at - 1], &drafts, link, wire)
                    .unwrap();
                assert_eq!(
                    tokens.len(),
                    spoiled.unwrap_or(count) + 1,
                    "{count} drafts, {spoiled:?} spoiled"
                );
                written.extend(tokens);
                assert_eq!(node.positions(), prompt.len() + written.len() - 1);
                assert_eq!(node.copy_history().len(), node.positions());
            }
            let probe = node
                .draft_probe(written[written.len() - 1], link, wire)
                .unwrap();
            (
                written,
                probe.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
            )
        });
        let (written, probe) = &got[0];
        assert_eq!(
            written[..],
            want[..written.len()],
            "{nodes} nodes, split {split:?}"
        );
        let read: Vec<u32> = prompt
            .iter()
            .chain(&written[..written.len() - 1])
            .copied()
            .collect();
        let straight = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            for id in &read {
                node.forward_read(&[*id], link, wire).unwrap();
            }
            node.draft_probe(written[written.len() - 1], link, wire)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>()
        });
        assert_eq!(
            *probe, straight[0],
            "{nodes} nodes, split {split:?}: the draft head after the rounds"
        );
    }
}

/// A copied round longer than the head ever drafts is made only where its rows' sums go in flight, and no longer than the link takes without an acknowledgement (`Exchange::in_flight`): on a link that cannot
/// hold sums in flight, or told to send them one after the other, at most the head's number of drafts; the same tokens whichever.
#[test]
fn copied_rounds_are_no_longer_than_the_link_lets_their_sums_go() {
    let ids = ids();
    let prompt: Vec<u32> = ids[..20]
        .iter()
        .chain(&ids[4..14])
        .chain(&ids[..8])
        .copied()
        .collect();
    for (nodes, wire) in [(2, Wire::F32), (4, INT4)] {
        let want = on_ring(&mut drafting_ring(nodes, None), |node, link| {
            let mut tokens = vec![node.next_token_after(&prompt, link, wire).unwrap()];
            while tokens.len() < 90 {
                let last = tokens[tokens.len() - 1];
                tokens.push(node.next_token_after(&[last], link, wire).unwrap());
            }
            tokens
        })
        .swap_remove(0);
        // (sums in flight on the link, what the node is told of them, the messages the link takes, the longest copied round's drafts)
        for (overlap, flight, takes, longest) in [
            (true, None, usize::MAX, 15),
            (true, None, 9, 8),
            (true, None, 2, 3),
            (false, None, usize::MAX, 3),
            (true, Some(false), usize::MAX, 3),
        ] {
            let got = on_ring(&mut drafting_ring(nodes, None), |node, link| {
                link.set_overlapping(overlap);
                link.set_in_flight(takes);
                node.set_round_flight(flight);
                node.set_copy_drafts(Some((1, 15)));
                let mut written = vec![node.next_token_after(&prompt, link, wire).unwrap()];
                let mut seen = 0;
                while written.len() < want.len() {
                    let (last, left) = (written[written.len() - 1], want.len() - written.len());
                    match node.draft_round(last, left, &[], link, wire).unwrap() {
                        Some(tokens) => {
                            if node.take_copy_tally().0 > 0 {
                                seen = seen.max(node.last_drafts());
                            }
                            written.extend(tokens);
                        }
                        None => written.push(node.next_token_after(&[last], link, wire).unwrap()),
                    }
                }
                (written, seen)
            });
            let (written, seen) = &got[0];
            assert_eq!(
                written[..],
                want[..written.len()],
                "{nodes} nodes, {overlap} {flight:?} {takes}"
            );
            assert_eq!(
                *seen, longest,
                "{nodes} nodes, sums in flight {overlap}, told {flight:?}, the link takes {takes}"
            );
        }
    }
}

/// The buffers a node keeps for its rounds' copies of the linear layers' states stop growing, also where several writers' drafted passes are computed by lanes, which share them out (PERF-343: one lane took all of
/// them and the others made new ones at every pass, up to the pool's cap).
#[test]
fn the_buffers_kept_for_rounds_do_not_grow_with_them() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    let prompts = [&ids[..20], &ids[30..50], &ids[60..80]];
    for writers in [2_usize, 3] {
        let kept = on_ring(&mut drafting_ring(2, None), |node, link| {
            node.set_forced_drafts(Some(2));
            node.set_gating(false);
            node.set_threads(2);
            node.set_drafts_together(2, 2);
            let mut held = Qwen36Conversations::new(16, false, 3);
            for (k, prompt) in prompts.iter().enumerate() {
                held.switch(node, k).unwrap();
                held.talk()
                    .reply(node, prompt, 1, &[], link, Wire::F32, &mut |_| ())
                    .unwrap();
            }
            let which: Vec<(usize, usize)> = (0..writers).map(|k| (k, 20)).collect();
            (0..6)
                .map(|_| {
                    held.write_together(node, &which, &[], link, Wire::F32, &mut |_, _| ())
                        .unwrap();
                    node.pooled_copies()
                })
                .collect::<Vec<_>>()
        })
        .swap_remove(0);
        println!("{writers} writers: buffers kept after each of 6 turns of 20 tokens: {kept:?}");
        assert!(
            kept[5] > 0 && kept[5] <= kept[1],
            "{writers} writers: {kept:?}"
        );
    }
}

/// Copied drafts through what a conversation does: a saved point gone back to, a save and a load into the same nodes, and conversations held in turns. The tokens are those written without copies, and after every
/// turn the node keeps to copy from exactly the tokens its conversation read.
#[test]
fn conversations_that_copy_keep_their_own_tokens_to_copy_from_and_write_the_same() {
    use mesh_engine::qwen36::ring::Qwen36Conversations;
    let ids = ids();
    for (nodes, split, wire) in [
        (1, None, Wire::F32),
        (4, None, INT4),
        (4, Some(44), Wire::F32),
    ] {
        let run = |copy: Option<(usize, usize)>| {
            on_ring(&mut drafting_ring(nodes, split), |node, link| {
                node.set_copy_drafts(copy);
                node.set_gating(false);
                let mut held = Qwen36Conversations::new(16, false, 3);
                // what each of two conversations has read, and the token written and not read, as the test follows it
                let mut followed: [(Vec<u32>, Option<u32>); 2] = Default::default();
                let mut log = Vec::new();
                let mut turn = |held: &mut Qwen36Conversations,
                                node: &mut Qwen36Node,
                                link: &mut _,
                                followed: &mut (Vec<u32>, Option<u32>),
                                text: &[u32],
                                tokens: usize| {
                    let mut out = Vec::new();
                    held.talk()
                        .reply(node, text, tokens, &[], link, wire, &mut |t| out.push(t))
                        .unwrap();
                    followed.0.extend(followed.1.take());
                    followed.0.extend_from_slice(text);
                    followed.0.extend_from_slice(&out[..out.len() - 1]);
                    followed.1 = out.last().copied();
                    assert_eq!(
                        node.copy_history(),
                        &followed.0[..],
                        "the tokens to copy from"
                    );
                    log.push(out);
                };
                held.switch(node, 0).unwrap();
                turn(&mut held, node, link, &mut followed[0], &ids[..24], 12);
                held.switch(node, 1).unwrap();
                turn(&mut held, node, link, &mut followed[1], &ids[50..70], 10);
                let point = (held.talk().mark(node), followed[1].clone());
                turn(&mut held, node, link, &mut followed[1], &ids[3..19], 14);
                held.switch(node, 0).unwrap();
                assert_eq!(
                    node.copy_history(),
                    &followed[0].0[..],
                    "back to the first conversation"
                );
                turn(&mut held, node, link, &mut followed[0], &ids[2..14], 11);
                held.switch(node, 1).unwrap();
                held.talk().back(node, point.0).unwrap();
                followed[1] = point.1.clone();
                assert_eq!(
                    node.copy_history(),
                    &followed[1].0[..],
                    "gone back to the saved point"
                );
                turn(&mut held, node, link, &mut followed[1], &ids[55..66], 12);
                let mut saved = Vec::new();
                node.save_talk(held.current(), "settings", &mut saved)
                    .unwrap();
                let at_save = followed[1].clone();
                turn(&mut held, node, link, &mut followed[1], &[], 9);
                // loaded over what the conversation went on to, from the save
                let stored = node.read_talk("settings", &mut &saved[..]).unwrap();
                node.load_talk(held.talk(), stored);
                followed[1] = at_save;
                assert_eq!(node.copy_history(), &followed[1].0[..], "loaded");
                turn(&mut held, node, link, &mut followed[1], &[], 9);
                (log, node.take_copy_tally())
            })
            .swap_remove(0)
        };
        let without = run(None);
        assert_eq!(without.1, (0, 0, 0));
        for copy in [(1, 15), (1, 3)] {
            let with = run(Some(copy));
            assert_eq!(
                with.0, without.0,
                "{nodes} nodes, split {split:?}, copy {copy:?}"
            );
            assert!(
                with.1.0 > 0,
                "{nodes} nodes, copy {copy:?}: no round copied"
            );
            println!(
                "{nodes} nodes, split {split:?}, copy {copy:?}: {:?} rounds, drafts, taken",
                with.1
            );
        }
    }
}

/// For measurements the head's certainty about each draft can be kept with whether the model took it, and the time of every call of the mixers and the experts by part: the tokens stay those of one at a time, every node keeps
/// the same certainties, and the times are kept for the parts a round is read in.
#[test]
fn the_certainty_of_the_head_and_the_time_of_the_parts_are_kept_and_change_no_token() {
    let ids = ids();
    let prompt = &ids[..30];
    for nodes in [2, 4] {
        let want = plain(&mut drafting_ring(nodes, None), prompt, 24);
        let got = on_ring(&mut drafting_ring(nodes, None), |node, link| {
            node.reset();
            node.set_forced_drafts(Some(3));
            node.set_certainty(true);
            node.set_part_times(true);
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            while written.len() < want.len() {
                let (last, most) = (written[written.len() - 1], want.len() - written.len());
                match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                    Some(tokens) => written.extend(tokens),
                    None => written.push(node.next_token_after(&[last], link, Wire::F32).unwrap()),
                }
            }
            (written, node.take_certainties(), node.take_part_times())
        });
        let bits = |c: &[(u8, f32, bool)]| {
            c.iter()
                .map(|&(place, certain, taken)| (place, certain.to_bits(), taken))
                .collect::<Vec<_>>()
        };
        for (written, certainties, times) in &got {
            assert_eq!(written, &want, "{nodes} nodes");
            assert!(!certainties.is_empty(), "{nodes} nodes kept no certainty");
            assert!(
                certainties
                    .iter()
                    .all(|&(place, certain, _)| place < 3 && certain > 0. && certain <= 1.),
                "{certainties:?}"
            );
            assert_eq!(
                bits(certainties),
                bits(&got[0].1),
                "{nodes} nodes: the certainties differ between nodes"
            );
            // in a round the drafts are judged in order and the last one judged is the only one not taken
            let rounds: Vec<&[(u8, f32, bool)]> = certainties
                .split_inclusive(|&(place, _, _)| place == 0)
                .collect();
            assert!(!rounds.is_empty());
            for part in [Some(0), Some(1)] {
                for experts in [false, true] {
                    let kept = times
                        .iter()
                        .find(|t| t.part == part && t.experts == experts)
                        .unwrap_or_else(|| {
                            panic!(
                                "{nodes} nodes: no calls kept for part {part:?}, experts {experts}"
                            )
                        });
                    assert!(
                        kept.calls > 0 && kept.p10 <= kept.p50 && kept.p50 <= kept.p90,
                        "{kept:?}"
                    );
                }
            }
            assert!(
                times.iter().any(|t| t.part.is_none()),
                "the passes read whole are kept too"
            );
        }
        // off again: nothing kept
        let off = on_ring(&mut drafting_ring(nodes, None), |node, link| {
            node.reset();
            node.set_forced_drafts(Some(3));
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            while written.len() < want.len() {
                let (last, most) = (written[written.len() - 1], want.len() - written.len());
                match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                    Some(tokens) => written.extend(tokens),
                    None => written.push(node.next_token_after(&[last], link, Wire::F32).unwrap()),
                }
            }
            (node.take_certainties().len(), node.take_part_times().len())
        });
        assert!(off.iter().all(|&kept| kept == (0, 0)), "{off:?}");
    }
}

/// The sums of a round's rows in flight together give the tokens of one at a time, forced either way, as the node chose, and after the ring timed its rounds with that allowed; every node chooses alike.
#[test]
fn rounds_with_their_sums_in_flight_write_the_same_tokens() {
    let ids = ids();
    let prompt = &ids[..30];
    // without a split, and with an attention split from the start, from inside the rounds (they straddle it) and from before them (PERF-332: its tables travel with the partials), on both wires
    for (nodes, split, wire) in [
        (2, None, Wire::F32),
        (4, None, Wire::F32),
        (4, Some(0), Wire::F32),
        (4, Some(36), Wire::F32),
        (8, Some(31), Wire::F32),
        (4, Some(36), INT4),
        (8, Some(0), INT4),
    ] {
        let want = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            if wire == INT4 {
                link.set_radix(4);
            }
            node.reset();
            let mut tokens = vec![node.next_token_after(prompt, link, wire).unwrap()];
            while tokens.len() < 24 {
                let last = tokens[tokens.len() - 1];
                tokens.push(node.next_token_after(&[last], link, wire).unwrap());
            }
            tokens
        })
        .swap_remove(0);
        for flight in [Some(true), Some(false), None] {
            let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
                link.set_overlapping(true);
                if wire == INT4 {
                    link.set_radix(4);
                }
                node.reset();
                node.set_forced_drafts(Some(3));
                node.set_round_flight(flight);
                let mut written = vec![node.next_token_after(prompt, link, wire).unwrap()];
                while written.len() < want.len() {
                    let (last, most) = (written[written.len() - 1], want.len() - written.len());
                    match node.draft_round(last, most, &[], link, wire).unwrap() {
                        Some(tokens) => written.extend(tokens),
                        None => written.push(node.next_token_after(&[last], link, wire).unwrap()),
                    }
                }
                (written, node.take_times().in_parts)
            });
            assert!(
                got.iter().all(|g| g.0 == want),
                "{nodes} nodes, split {split:?}, {wire:?}, flight {flight:?}"
            );
            assert!(
                got[0].1 > 0,
                "{nodes} nodes, split {split:?}: the rounds went in parts"
            );
        }
        if wire == INT4 {
            continue;
        }
        let got = on_ring(&mut drafting_ring(nodes, split), |node, link| {
            link.set_overlapping(true);
            let times = node
                .time_rounds(link, Wire::F32, 3)
                .unwrap()
                .expect("a ring with a draft head has something to choose");
            assert_eq!(node.round_flights(), times.flight);
            // a way in flight is only a part a row
            assert!(
                times
                    .flight
                    .iter()
                    .zip(&times.parts)
                    .enumerate()
                    .all(|(k, (&flies, &parts))| !flies || parts == k + 2),
                "{times:?}"
            );
            let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
            while written.len() < want.len() {
                let (last, most) = (written[written.len() - 1], want.len() - written.len());
                match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                    Some(tokens) => written.extend(tokens),
                    None => written.push(node.next_token_after(&[last], link, Wire::F32).unwrap()),
                }
            }
            (written, times.flight)
        });
        assert!(
            got.iter().all(|g| g.1 == got[0].1),
            "{nodes} nodes chose differently"
        );
        assert_eq!(
            got[0].0, want,
            "{nodes} nodes timed with the sums allowed in flight"
        );
    }
}

/// The drafts a round verifies decided by the head's certainty change no token, every node verifies the same drafts, and the certainties kept are the same on every node, with the gate on and off.
#[test]
fn drafts_decided_by_the_head_s_certainty_write_the_same_tokens_on_every_node() {
    let ids = ids();
    let prompt = &ids[..30];
    for nodes in [2, 4] {
        let want = plain(&mut drafting_ring(nodes, None), prompt, 40);
        for gate in [true, false] {
            let got = on_ring(&mut drafting_ring(nodes, None), |node, link| {
                node.reset();
                node.set_gating(gate);
                node.set_certainty(true);
                let mut written = vec![node.next_token_after(prompt, link, Wire::F32).unwrap()];
                let mut drafted = Vec::new();
                while written.len() < want.len() {
                    let (last, most) = (written[written.len() - 1], want.len() - written.len());
                    match node.draft_round(last, most, &[], link, Wire::F32).unwrap() {
                        Some(tokens) => {
                            drafted.push(node.last_drafts());
                            written.extend(tokens);
                        }
                        None => {
                            written.push(node.next_token_after(&[last], link, Wire::F32).unwrap())
                        }
                    }
                }
                (
                    written,
                    drafted,
                    node.take_certainties()
                        .iter()
                        .map(|&(place, certain, taken)| (place, certain.to_bits(), taken))
                        .collect::<Vec<_>>(),
                )
            });
            for (written, drafted, certainties) in &got {
                assert_eq!(written, &want, "{nodes} nodes, gate {gate}");
                assert_eq!(
                    drafted, &got[0].1,
                    "{nodes} nodes, gate {gate}: the drafts verified differ between nodes"
                );
                assert_eq!(
                    certainties, &got[0].2,
                    "{nodes} nodes, gate {gate}: the certainties differ between nodes"
                );
            }
        }
    }
}

/// Node files of a checkpoint with a draft head hold each node's share of it, and the nodes read from them draft as the ring built from the checkpoint does.
#[test]
fn node_files_carry_the_draft_head() {
    let ids = ids();
    for (nodes, split) in [(4, false), (4, true)] {
        let dir = std::env::temp_dir().join(format!(
            "qwen36-draft-files-{nodes}-{split}-{}",
            std::process::id()
        ));
        write_qwen36_bundles_with(&fixture(), nodes, &dir, false, split, |_| {}).unwrap();
        let mut read: Vec<Qwen36Node> = (0..nodes)
            .map(|me| {
                load_qwen36_bundle(&dir.join(format!("node-{me:02}-of-{nodes:02}.bundle"))).unwrap()
            })
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            read.iter().all(Qwen36Node::has_draft_head),
            "{nodes} nodes, split {split}"
        );
        let mut built = drafting_ring(nodes, split.then_some(8192));
        let probe = |ring: &mut Vec<Qwen36Node>| {
            on_ring(ring, |node, link| {
                node.forward_read(&ids[..40], link, Wire::F32).unwrap();
                node.draft_probe(ids[40], link, Wire::F32)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<u32>>()
            })
        };
        assert_eq!(
            probe(&mut read),
            probe(&mut built),
            "{nodes} nodes, split {split}: the head read from the files"
        );
    }
}

/// The files of a finer ring make up the nodes of a coarser one: the same bytes as the files written for that ring from the checkpoint (the embedding table whole or split, the full attention whole or split, the draft
/// head with them), and nodes that read them give the bits of nodes that read their own files.
#[test]
fn the_files_of_a_finer_ring_make_up_the_nodes_of_a_coarser_one() {
    let base = std::env::temp_dir().join(format!("qwen36-joined-files-{}", std::process::id()));
    let name = |me: usize, nodes: usize| format!("node-{me:02}-of-{nodes:02}.bundle");
    for split_embedding in [false, true] {
        for (finer, finer_split) in [(8, true), (8, false), (4, true), (4, false)] {
            let from = base.join(format!("{finer}-{finer_split}-{split_embedding}"));
            write_qwen36_bundles_with(
                &fixture(),
                finer,
                &from,
                split_embedding,
                finer_split,
                |_| {},
            )
            .unwrap();
            for nodes in [4, 2, 1].into_iter().filter(|&n| n < finer) {
                // this model's ring of 4 splits the full attention, its rings of 2 and 1 do not
                let split = finer_split && nodes == 4;
                let direct = base.join(format!("direct-{nodes}-{split}-{split_embedding}"));
                write_qwen36_bundles_with(
                    &fixture(),
                    nodes,
                    &direct,
                    split_embedding,
                    split,
                    |_| {},
                )
                .unwrap();
                for me in 0..nodes {
                    let parts = qwen36_node_files(&from, me, nodes).unwrap();
                    assert_eq!(parts.len(), finer / nodes);
                    let joined = base.join("joined.bundle");
                    join_qwen36_bundles(&parts, me, nodes, &joined).unwrap();
                    let same = std::fs::read(&joined).unwrap()
                        == std::fs::read(direct.join(name(me, nodes))).unwrap();
                    assert!(
                        same,
                        "node {me} of {nodes} from the files of {finer} (attention split {finer_split}, embedding split {split_embedding})"
                    );
                }
                // a folder that holds the ring's own file gives that one
                assert_eq!(
                    qwen36_node_files(&direct, 0, nodes).unwrap(),
                    [direct.join(name(0, nodes))]
                );
            }
        }
    }
    // nodes of a ring of 2 and of 4 read straight from the files of 8
    let from = base.join("8-true-true");
    let ids = ids();
    for nodes in [4, 2] {
        let direct = base.join(format!("direct-{nodes}-{}-true", nodes == 4));
        let mut own: Vec<Qwen36Node> = (0..nodes)
            .map(|me| load_qwen36_bundle(&direct.join(name(me, nodes))).unwrap())
            .collect();
        let mut made: Vec<Qwen36Node> = (0..nodes)
            .map(|me| {
                load_qwen36_bundles(&qwen36_node_files(&from, me, nodes).unwrap(), me, nodes)
                    .unwrap()
            })
            .collect();
        assert!(
            made.iter()
                .enumerate()
                .all(|(me, node)| node.place() == (me, nodes) && node.has_draft_head())
        );
        assert!(
            forward_in_threads(&mut made, &ids, Wire::F32).unwrap()
                == forward_in_threads(&mut own, &ids, Wire::F32).unwrap(),
            "{nodes} nodes"
        );
    }
    // refused: the files out of order, one missing, and one whose copy of what every file holds whole differs
    let parts = qwen36_node_files(&from, 0, 4).unwrap();
    assert!(load_qwen36_bundles(&[parts[1].clone(), parts[0].clone()], 0, 4).is_err());
    assert!(load_qwen36_bundles(&parts[..1], 0, 4).is_err());
    let mut bytes = std::fs::read(&parts[1]).unwrap();
    let header = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let embedding =
        u64::from_le_bytes(bytes[12 + header..20 + header].try_into().unwrap()) as usize;
    bytes[20 + header + 2 * embedding + 8] ^= 1;
    std::fs::write(&parts[1], &bytes).unwrap();
    assert!(load_qwen36_bundles(&parts, 0, 4).is_err());
    std::fs::remove_file(&parts[1]).unwrap();
    assert!(qwen36_node_files(&from, 0, 4).is_err());
    std::fs::remove_dir_all(&base).unwrap();
}
