//! The REAL Nemotron-H model cut into the nodes of a ring (`mesh_engine::nemotron_ring`) against the same model in one process (`NemotronModel`, itself checked against the model's own code): a ring of 1, 2 and 4 nodes
//! (the tiny checkpoint's 2 groups of Mamba-2 heads: whole groups to a node up to 2 nodes, half a group a node at 4) gives the same logits and the same greedy tokens, a sequence cut in passes gives the same logits as
//! the whole, and the integer stack of a ring approximates the model the way the model's own integer stack does.
use mesh_engine::allreduce::Wire;
use mesh_engine::choice::Choice;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron::LayerWeights;
use mesh_engine::nemotron::{NemotronModel, NemotronWeights};
use mesh_engine::nemotron_ring::{
    BundleWriters, ChannelLinks, Command, Conversation, RingBuilder, RingNode, channel_links,
    forward_in_threads, generate_in_threads, generate_mtp_in_threads,
    generate_speculative_in_threads, read_bundle, share_command,
};
use mesh_model::nemotron::{SafetensorsDir, load_nemotron};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/nemotron-tiny")
}

fn weights() -> (mesh_engine::nemotron::NemotronConfig, NemotronWeights) {
    load_nemotron(&fixture()).expect("the tiny checkpoint loads")
}

fn model() -> NemotronModel {
    let (cfg, w) = weights();
    NemotronModel::new(cfg, w).expect("the tiny model is built")
}

fn ring(n: usize) -> Vec<RingNode> {
    let (cfg, w) = weights();
    let which: Vec<usize> = (0..n).collect();
    let mut builder = RingBuilder::new(cfg, w.embed, w.norm_f, &w.head, n, &which).unwrap();
    for layer in w.layers {
        builder.push_layer(layer).unwrap();
    }
    builder.finish().unwrap()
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

/// The largest difference of two logit vectors against the largest logit.
fn gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0_f32, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
        / top
}

#[test]
fn a_ring_of_any_size_gives_the_logits_of_the_model_in_one_process() {
    let ids = ids();
    let want = model().forward(&ids, None).unwrap();
    for n in [1, 2, 4] {
        let mut nodes = ring(n);
        let got = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
        let g = gap(&got, &want);
        println!("{n} nodes, FP32 wire: logits differ by {g:.2e} of the largest");
        assert!(g < 1e-4, "{n} nodes: {g}");
        // the half-group norm (4 nodes) and the whole-group one (2) are the model's; the FP16 wire rounds every exchange
        let mut nodes = ring(n);
        let got16 = forward_in_threads(&mut nodes, &ids, Wire::F16).unwrap();
        let g16 = gap(&got16, &want);
        println!("{n} nodes, FP16 wire: logits differ by {g16:.2e} of the largest");
        assert!(g16 < 5e-2, "{n} nodes, FP16: {g16}");
    }
}

#[test]
fn a_sequence_cut_into_passes_gives_the_same_logits() {
    let ids = ids();
    let mut whole = ring(4);
    let all = forward_in_threads(&mut whole, &ids, Wire::F32).unwrap();
    let vocab = 128;
    let mut cut = ring(4);
    let mut got = Vec::new();
    let mut at = 0;
    for len in [1, 5, 1, 1, 9, ids.len()] {
        let end = (at + len).min(ids.len());
        if end == at {
            break;
        }
        got.extend(forward_in_threads(&mut cut, &ids[at..end], Wire::F32).unwrap());
        at = end;
    }
    assert_eq!(got.len(), ids.len() * vocab);
    let g = gap(&got, &all);
    println!("cut in passes: {g:.2e}");
    assert!(g < 1e-4, "{g}");
}

#[test]
fn the_ring_continues_a_sequence_with_the_same_tokens_as_the_model() {
    let ids = ids();
    let prompt = &ids[..6];
    let want = model().generate_greedy(prompt, 12).unwrap();
    for n in [1, 2, 4] {
        let mut nodes = ring(n);
        let got = generate_in_threads(&mut nodes, prompt, 12, Wire::F32).unwrap();
        assert_eq!(got, want, "{n} nodes");
    }
}

#[test]
fn the_integer_stack_of_a_ring_approximates_the_model_as_the_models_own_does() {
    let ids = ids();
    let want = model().forward(&ids, None).unwrap();
    let parts = IntParts::BASE;
    let own = model()
        .with_integer_stack(parts)
        .unwrap()
        .forward(&ids, None)
        .unwrap();
    // 2 nodes: the attention's output projection has 32 columns a node, a whole group of 32
    let mut nodes: Vec<RingNode> = ring(2)
        .into_iter()
        .map(|n| n.with_integer_stack(parts).unwrap())
        .collect();
    assert_eq!(nodes[0].integer_parts(), parts);
    let got = forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap();
    let to_own = gap(&got, &own);
    let to_bf16 = gap(&got, &want);
    let own_to_bf16 = gap(&own, &want);
    println!(
        "integer ring vs the integer model {to_own:.2e}, vs BF16 {to_bf16:.2e} (the integer model vs BF16 {own_to_bf16:.2e})"
    );
    // the two integer stacks quantise the same slices the same way: they differ by float rounding and the rounding of the 8-bit inputs of the sliced sums,
    // far less than either differs from BF16
    assert!(
        to_own < 0.5 * own_to_bf16.max(1e-3),
        "{to_own} {own_to_bf16}"
    );
    assert!(to_bf16 > 0.0);
}

/// The experts of a layer shared among two, three and four threads (the shared one and each distinct routed one a task, the outputs added in the order of the experts) give the bits of the experts one after the other, for a pass of
/// several rows (several distinct experts) and of one, on the integer stack.
#[test]
fn the_experts_of_a_layer_on_several_threads_give_the_bits_of_one_thread() {
    let all = ids();
    let parts = IntParts::BASE;
    for ids in [all.clone(), all[..1].to_vec()] {
        let run = |parallel: usize| {
            let mut nodes: Vec<RingNode> = ring(2)
                .into_iter()
                .map(|n| n.with_integer_stack(parts).unwrap())
                .collect();
            nodes
                .iter_mut()
                .for_each(|n| n.set_expert_parallel(parallel));
            forward_in_threads(&mut nodes, &ids, Wire::F32).unwrap()
        };
        let one = run(1);
        for parallel in [2, 3, 4] {
            let got = run(parallel);
            assert!(
                one.iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{parallel} threads, {} rows",
                ids.len()
            );
        }
    }
}

/// The nodes run one after the other in this thread, their partials of a layer summed plainly (a half group's two partials put together with the group's norm first): the stream after every block against the model's own
/// trace, so that a defect shows at the layer it is in.
#[test]
fn a_ring_follows_the_models_stream_block_by_block() {
    use mesh_engine::nemotron::Trace;
    use mesh_engine::nemotron_ring::Reduce;
    let ids = ids();
    let (rows, h) = (ids.len(), 64);
    let mut trace = Trace::default();
    model().forward(&ids, Some(&mut trace)).unwrap();
    for n in [2, 4] {
        let mut nodes = ring(n);
        let mut x = nodes[0].embed(&ids).unwrap();
        for li in 0..nodes[0].layer_count() {
            let mut parts = Vec::new();
            let mut rhos = Vec::new();
            let mut kind = Reduce::Plain;
            for node in nodes.iter_mut() {
                let (mut out, mut rho) = (vec![0_f32; rows * h], vec![0_f32; rows]);
                kind = node.layer(li, &x, rows, &mut out, &mut rho).unwrap();
                parts.push(out);
                rhos.push(rho);
            }
            let sum: Vec<f32> = match kind {
                Reduce::Plain => (0..rows * h)
                    .map(|i| parts.iter().map(|p| p[i]).sum())
                    .collect(),
                Reduce::GroupNorm => {
                    // the pairs (2g, 2g + 1) put the group's norm together, then the pairs add up
                    let mut total = vec![0_f32; rows * h];
                    for g in 0..n / 2 {
                        let (a, b) = (&parts[2 * g], &parts[2 * g + 1]);
                        for r in 0..rows {
                            let (ra, rb) = (rhos[2 * g][r], rhos[2 * g + 1][r]);
                            let (ia, ib) = (1. / ra, 1. / rb);
                            let group = 1. / ((ia * ia + ib * ib) * 0.5).sqrt();
                            for j in 0..h {
                                total[r * h + j] += group * (a[r * h + j] * ia + b[r * h + j] * ib);
                            }
                        }
                    }
                    total
                }
            };
            for (v, s) in x.iter_mut().zip(&sum) {
                *v += s;
            }
            let g = gap(&x, &trace.blocks[li]);
            println!(
                "{n} nodes, block {li} ({}): {g:.2e} of the largest",
                nodes[0].letter(li)
            );
            assert!(g < 1e-4, "{n} nodes, block {li}: {g}");
        }
    }
}

/// Guesses change the passes, never the tokens: the ring is given the true continuation with a guess spoiled here and there (every number of accepted guesses from none to all happens), the wrong rows are taken back
/// (the Mamba-2 states from their checkpoints, the attention caches cut), and the tokens are those of plain greedy decoding, on 1, 2 and 4 nodes, with the wire in FP32 and with the integer stack.
#[test]
fn guesses_that_are_right_and_wrong_give_the_tokens_of_plain_greedy_decoding() {
    let ids = ids();
    let prompt = &ids[..6];
    let total = 24;
    let oracle = model().generate_greedy(prompt, total + 8).unwrap();
    let mut accepted_counts = std::collections::BTreeSet::new();
    for n in [1, 2, 4] {
        for stack in [false, true] {
            if stack && n == 4 {
                continue; // the attention's 16-wide output projection of a node holds one head: not an integer matrix
            }
            let build = || -> Vec<RingNode> {
                let nodes = ring(n);
                if stack {
                    nodes
                        .into_iter()
                        .map(|x| x.with_integer_stack(IntParts::BASE).unwrap())
                        .collect()
                } else {
                    nodes
                }
            };
            let mut plain = build();
            let want = generate_in_threads(&mut plain, prompt, total, Wire::F32).unwrap();
            // the guesses: after the context, the oracle's next tokens (the integer stack has its own continuation: guesses are read from the plain ring's tokens instead), one of them spoiled by the step
            let truth = want.clone();
            let plan = move |step: usize, context: &[u32]| -> Vec<u32> {
                let done = context.len() - 6; // tokens generated so far (the prompt is 6)
                let k = 1 + step % 5;
                let mut guess: Vec<u32> = (done..done + k)
                    .filter_map(|i| truth.get(i).copied())
                    .collect();
                if let Some(bad) = (step % (k + 1) < guess.len()).then_some(step % (k + 1)) {
                    guess[bad] = (guess[bad] + 1) % 128;
                }
                guess
            };
            let mut guessing = build();
            let (got, passes) =
                generate_speculative_in_threads(&mut guessing, prompt, total, Wire::F32, &plan)
                    .unwrap();
            assert_eq!(got, want, "{n} nodes, integer stack {stack}");
            assert!(
                passes < total,
                "{n} nodes: guesses that are right save passes ({passes} of {total})"
            );
            accepted_counts.insert(passes);
        }
    }
    assert!(!accepted_counts.is_empty());
    let _ = oracle;
}

/// A node refuses to take back rows it did not keep, and more rows than the pass had.
#[test]
fn a_rollback_needs_the_node_set_speculative_and_a_valid_count() {
    use mesh_engine::nemotron_ring::channel_links;
    let mut nodes = ring(1);
    let mut link = channel_links(1).remove(0);
    let node = &mut nodes[0];
    node.forward(&[1, 2, 3], &mut link, Wire::F32).unwrap();
    assert!(
        node.rollback(2).is_err(),
        "a pass of several rows without the node set speculative"
    );
    node.reset();
    node.set_speculative(true);
    node.forward(&[1, 2, 3], &mut link, Wire::F32).unwrap();
    assert!(node.rollback(0).is_err() && node.rollback(4).is_err());
    node.rollback(2).unwrap();
    assert_eq!(node.positions(), 2);
}

/// The bundles of every node of a ring, written in one pass over the layers and read back, make the nodes the checkpoint makes: the same bits for the logits, on 1, 2 and 4 nodes, in BF16 and on the integer stack put on the
/// loaded share; a bundle that is cut short or is not one is refused.
#[test]
fn a_node_read_from_its_bundle_is_the_node_the_checkpoint_makes() {
    for n in [1, 2, 4] {
        let (cfg, w) = weights();
        let h = cfg.hidden;
        let mut bundles = BundleWriters::new(
            cfg.clone(),
            &w.embed,
            &w.norm_f,
            &w.head,
            vec![Vec::<u8>::new(); n],
        )
        .unwrap();
        for (i, layer) in w.layers.iter().enumerate() {
            match layer {
                LayerWeights::Moe(m) => {
                    let mut moe = bundles
                        .begin_moe(m.norm.clone(), m.router.clone(), m.router_bias.clone())
                        .unwrap();
                    for e in &m.experts {
                        moe.add_expert(e).unwrap();
                    }
                    moe.set_shared(&m.shared).unwrap();
                    bundles.finish_moe(moe).unwrap();
                }
                other => bundles
                    .push_layer(other)
                    .unwrap_or_else(|e| panic!("layer {i}: {e}")),
            }
        }
        let files = bundles.finish().unwrap();
        assert_eq!(files.len(), n);
        let mut from_bundles: Vec<RingNode> = files
            .iter()
            .map(|f| read_bundle(&mut &f[..]).unwrap())
            .collect();
        let mut from_checkpoint = ring(n);
        let ids = ids();
        let (a, b) = (
            forward_in_threads(&mut from_bundles, &ids, Wire::F16).unwrap(),
            forward_in_threads(&mut from_checkpoint, &ids, Wire::F16).unwrap(),
        );
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{n} nodes: the bundles' logits differ from the checkpoint's"
        );
        if n <= 2 {
            let mut a: Vec<RingNode> = files
                .iter()
                .map(|f| {
                    read_bundle(&mut &f[..])
                        .unwrap()
                        .with_integer_stack(IntParts::BASE)
                        .unwrap()
                })
                .collect();
            let mut b: Vec<RingNode> = ring(n)
                .into_iter()
                .map(|x| x.with_integer_stack(IntParts::BASE).unwrap())
                .collect();
            let (x, y) = (
                forward_in_threads(&mut a, &ids, Wire::F16).unwrap(),
                forward_in_threads(&mut b, &ids, Wire::F16).unwrap(),
            );
            assert!(
                x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{n} nodes, integer stack"
            );
        }
        assert!(files[0].len() > 8);
        let cut = &files[0][..files[0].len() - 5];
        assert!(read_bundle(&mut &cut[..]).is_err(), "a bundle cut short");
        assert!(read_bundle(&mut &b"not a bundle at all"[..]).is_err());
        let _ = h;
    }
}

// ---- the draft layer (Nemotron 3.5 Lightning's MTP) on the ring: a node's columns of `eh_proj`, its heads, its slice of every expert; random weights of the tiny model's sizes

fn noise(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn bf16s(values: Vec<f32>) -> Vec<u16> {
    values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
}

fn random_mtp(
    cfg: &mesh_engine::nemotron::NemotronConfig,
    seed: u64,
) -> mesh_engine::nemotron::MtpWeights {
    use mesh_engine::nemotron::{AttentionWeights, ExpertWeights, MoeWeights, MtpWeights};
    let h = cfg.hidden;
    let (q, kv) = (
        cfg.attention_heads * cfg.attention_head_dim,
        cfg.kv_heads * cfg.attention_head_dim,
    );
    let ones = |n: usize, s: u64| {
        noise(n, s, 0.2)
            .iter()
            .map(|v| v + 1.)
            .collect::<Vec<f32>>()
    };
    let expert = |width: usize, s: u64| ExpertWeights {
        up: bf16s(noise(width * h, s, 0.3)),
        down: bf16s(noise(h * width, s + 1, 0.3)),
    };
    MtpWeights {
        eh_proj: bf16s(noise(h * 2 * h, seed, 0.2)),
        enorm: ones(h, seed + 1),
        hnorm: ones(h, seed + 2),
        attention: AttentionWeights {
            norm: ones(h, seed + 3),
            wq: bf16s(noise(q * h, seed + 4, 0.3)),
            wk: bf16s(noise(kv * h, seed + 5, 0.3)),
            wv: bf16s(noise(kv * h, seed + 6, 0.3)),
            wo: bf16s(noise(h * q, seed + 7, 0.3)),
        },
        moe: MoeWeights {
            norm: ones(h, seed + 8),
            router: noise(cfg.experts * h, seed + 9, 0.5),
            router_bias: noise(cfg.experts, seed + 10, 0.1),
            experts: (0..cfg.experts)
                .map(|e| expert(cfg.moe_width, seed + 20 + 2 * e as u64))
                .collect(),
            shared: expert(cfg.shared_width, seed + 11),
        },
        final_norm: ones(h, seed + 12),
    }
}

fn ring_with_mtp(n: usize, mtp: &mesh_engine::nemotron::MtpWeights) -> Vec<RingNode> {
    let (cfg, w) = weights();
    let which: Vec<usize> = (0..n).collect();
    let mut builder = RingBuilder::new(cfg, w.embed, w.norm_f, &w.head, n, &which).unwrap();
    for layer in w.layers {
        builder.push_layer(layer).unwrap();
    }
    builder.set_mtp(mtp).unwrap();
    builder.finish().unwrap()
}

/// `f` on every node of the ring at once, each on its own thread over channels; the results in the order of the nodes.
fn run_ring<T: Send>(
    nodes: &mut [RingNode],
    f: impl Fn(&mut RingNode, &mut ChannelLinks) -> T + Sync,
) -> Vec<T> {
    let n = nodes.len();
    std::thread::scope(|scope| {
        let f = &f;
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

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// The draft layer cut over 1, 2 and 4 nodes drafts the tokens the draft layer in one process drafts, with its output row to float32 rounding, its cache the length of the rows it was given; a chain's rows are not kept.
#[test]
fn the_draft_layer_over_a_ring_gives_what_the_draft_layer_in_one_process_gives() {
    let (cfg, _) = weights();
    let mtp = random_mtp(&cfg, 7);
    let mut single = model();
    single.set_mtp(mtp.clone()).unwrap();
    let (ids, h, vocab) = (ids(), cfg.hidden, cfg.vocab);
    let prompt = &ids[..8];
    let (_, hidden) = single.forward_with_hidden(prompt).unwrap();
    let committed: Vec<u32> = prompt[1..].iter().copied().chain([ids[8]]).collect();
    let rows = committed.len();
    let (logits, out) = single.mtp_rows(&committed, &hidden, true).unwrap();
    let want_token = argmax(&logits[(rows - 1) * vocab..]);
    let want_out = out[(rows - 1) * h..].to_vec();
    let (l2, _) = single.mtp_rows(&[want_token], &want_out, false).unwrap();
    let want_second = argmax(&l2);
    for n in [1, 2, 4] {
        let mut nodes = ring_with_mtp(n, &mtp);
        assert!(nodes.iter().all(|x| x.has_mtp()));
        let results = run_ring(&mut nodes, |node, link| {
            let (token, out) = node
                .mtp_pass(&committed, &hidden, link, Wire::F32, true)
                .unwrap();
            let kept = node.mtp_positions();
            let (second, _) = node
                .mtp_pass(&[token], &out, link, Wire::F32, false)
                .unwrap();
            (token, out, second, kept, node.mtp_positions())
        });
        for (token, out, second, kept, after) in &results {
            assert_eq!(*token, want_token, "{n} nodes: the first draft");
            let g = gap(out, &want_out);
            println!("{n} nodes: the draft layer's output row differs by {g:.2e} of the largest");
            assert!(g < 1e-4, "{n} nodes: {g}");
            assert_eq!(
                *second, want_second,
                "{n} nodes: the second draft of the chain"
            );
            assert_eq!(
                (*kept, *after),
                (rows, rows),
                "{n} nodes: the cache holds the rows given, and not the chain's"
            );
        }
    }
}

/// A ring that drafts with the draft layer continues with the tokens of plain greedy decoding, whatever the drafts are (the weights here are random, so almost every draft is wrong): 1, 2 and 4 nodes, depth 1 to 3, in BF16
/// and on the integer stack; the drafts are counted.
#[test]
fn a_ring_that_drafts_with_its_draft_layer_continues_as_plain_greedy_decoding_does() {
    let (cfg, _) = weights();
    let mtp = random_mtp(&cfg, 7);
    let ids = ids();
    let prompt = &ids[..6];
    let total = 24;
    for n in [1, 2, 4] {
        for stack in [false, true] {
            if stack && n == 4 {
                continue; // the attention's 16-wide output projection of a node holds one head: not an integer matrix
            }
            let build = |with_mtp: bool| -> Vec<RingNode> {
                let nodes = if with_mtp {
                    ring_with_mtp(n, &mtp)
                } else {
                    ring(n)
                };
                if stack {
                    nodes
                        .into_iter()
                        .map(|x| x.with_integer_stack(IntParts::BASE).unwrap())
                        .collect()
                } else {
                    nodes
                }
            };
            let mut plain = build(false);
            let want = generate_in_threads(&mut plain, prompt, total, Wire::F32).unwrap();
            for depth in [1, 2, 3] {
                let mut nodes = build(true);
                let (got, passes, drafted, accepted) =
                    generate_mtp_in_threads(&mut nodes, prompt, total, Wire::F32, depth).unwrap();
                println!(
                    "{n} nodes, integer {stack}, depth {depth}: {passes} passes, {drafted} drafted, {accepted} accepted"
                );
                assert_eq!(got, want, "{n} nodes, integer {stack}, depth {depth}");
                assert!(drafted > 0 && accepted <= drafted && passes <= total);
                assert!(nodes.iter().all(|x| x.mtp_positions() > 0));
            }
        }
    }
}

/// A bundle carries the draft layer's share when the checkpoint has one: the nodes read from the bundles draft the bits the nodes made from the checkpoint draft; a bundle without a draft layer is a node without one.
#[test]
fn the_draft_layers_share_goes_into_the_bundle_and_comes_back_whole() {
    let (cfg, _) = weights();
    let mtp = random_mtp(&cfg, 11);
    let (h, ids) = (cfg.hidden, ids());
    for n in [1, 2, 4] {
        let (cfg, w) = weights();
        let mut bundles = BundleWriters::new(
            cfg.clone(),
            &w.embed,
            &w.norm_f,
            &w.head,
            vec![Vec::<u8>::new(); n],
        )
        .unwrap();
        for layer in w.layers.iter() {
            match layer {
                LayerWeights::Moe(m) => {
                    let mut moe = bundles
                        .begin_moe(m.norm.clone(), m.router.clone(), m.router_bias.clone())
                        .unwrap();
                    for e in &m.experts {
                        moe.add_expert(e).unwrap();
                    }
                    moe.set_shared(&m.shared).unwrap();
                    bundles.finish_moe(moe).unwrap();
                }
                other => bundles.push_layer(other).unwrap(),
            }
        }
        bundles.push_mtp(&mtp).unwrap();
        let files = bundles.finish().unwrap();
        let mut from_bundles: Vec<RingNode> = files
            .iter()
            .map(|f| read_bundle(&mut &f[..]).unwrap())
            .collect();
        assert!(from_bundles.iter().all(|x| x.has_mtp()));
        let mut from_checkpoint = ring_with_mtp(n, &mtp);
        let hidden = noise(5 * h, 3, 1.0);
        let tokens: Vec<u32> = ids[..5].to_vec();
        let run = |nodes: &mut Vec<RingNode>| {
            run_ring(nodes, |node, link| {
                node.mtp_pass(&tokens, &hidden, link, Wire::F16, true)
                    .unwrap()
            })
        };
        let (a, b) = (run(&mut from_bundles), run(&mut from_checkpoint));
        for ((ta, oa), (tb, ob)) in a.iter().zip(&b) {
            assert_eq!(ta, tb, "{n} nodes");
            assert!(
                oa.iter().zip(ob).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{n} nodes: the draft layer's output differs between the bundle and the checkpoint"
            );
        }
        // the bundle with a draft layer cut short is refused, and without it the nodes have none
        let cut = &files[0][..files[0].len() - 7];
        assert!(
            read_bundle(&mut &cut[..]).is_err(),
            "a bundle with a draft layer cut short"
        );
        let mut plain = BundleWriters::new(
            cfg.clone(),
            &w.embed,
            &w.norm_f,
            &w.head,
            vec![Vec::<u8>::new(); n],
        )
        .unwrap();
        for layer in w.layers.iter() {
            match layer {
                LayerWeights::Moe(m) => {
                    let mut moe = plain
                        .begin_moe(m.norm.clone(), m.router.clone(), m.router_bias.clone())
                        .unwrap();
                    for e in &m.experts {
                        moe.add_expert(e).unwrap();
                    }
                    moe.set_shared(&m.shared).unwrap();
                    plain.finish_moe(moe).unwrap();
                }
                other => plain.push_layer(other).unwrap(),
            }
        }
        let files = plain.finish().unwrap();
        assert!(
            files
                .iter()
                .all(|f| !read_bundle(&mut &f[..]).unwrap().has_mtp())
        );
    }
}

/// The draft layer's cache follows what the verification keeps: steps whose guesses are accepted whole, in part and not at all (the guesses are the model's own next tokens, one of them spoiled on every second step) leave the ring's
/// draft layer drafting, after every step, the tokens the draft layer in one process drafts when it is given the rows of the same positions with the hidden states of the whole sequence.
#[test]
fn the_draft_layers_cache_follows_the_rows_the_verification_keeps() {
    let (cfg, _) = weights();
    let mtp = random_mtp(&cfg, 13);
    let mut single = model();
    single.set_mtp(mtp.clone()).unwrap();
    let (ids, h, vocab) = (ids(), cfg.hidden, cfg.vocab);
    let prompt = &ids[..6];
    let (total, depth) = (30, 3);
    let truth = single.generate_greedy(prompt, total + 8).unwrap();
    let truth = &truth;
    for n in [1, 2, 4] {
        let mut nodes = ring_with_mtp(n, &mtp);
        let results = run_ring(&mut nodes, |node, link| {
            node.reset();
            node.set_speculative(false);
            let first = node
                .next_token_after(prompt, link, Wire::F32, None)
                .unwrap();
            node.set_speculative(true);
            let mut committed: Vec<u32> = prompt[1..].to_vec();
            committed.push(first);
            let mut record = vec![node.mtp_draft(&committed, link, Wire::F32, depth).unwrap()];
            let mut news: Vec<Vec<u32>> = Vec::new();
            let (mut seq, mut step) = (vec![first], 0_usize);
            while seq.len() < total {
                let last = *seq.last().unwrap();
                let k = 1 + step % 3;
                let mut guess: Vec<u32> = truth[seq.len()..seq.len() + k].to_vec();
                if step % 2 == 1 {
                    guess[k - 1] = (guess[k - 1] + 1) % 128;
                }
                let (new, _) = node
                    .speculative_step(last, &guess, link, Wire::F32, None)
                    .unwrap();
                record.push(node.mtp_draft(&new, link, Wire::F32, depth).unwrap());
                seq.extend_from_slice(&new);
                news.push(new);
                step += 1;
            }
            (seq, news, record)
        });
        let (seq, news, record) = results[0].clone();
        assert!(
            results.iter().all(|r| r.0 == seq && r.2 == record),
            "{n} nodes: the nodes disagree"
        );
        assert_eq!(
            seq[..],
            truth[..seq.len()],
            "{n} nodes: the tokens are the greedy ones"
        );
        assert!(
            news.iter().any(|x| x.len() == 1) && news.iter().any(|x| x.len() > 1),
            "{n} nodes: steps that keep one row and several"
        );
        // the draft layer in one process, given the same rows
        let mut full: Vec<u32> = prompt.to_vec();
        full.extend_from_slice(&seq);
        single.reset();
        let (_, hidden) = single.forward_with_hidden(&full[..full.len() - 1]).unwrap();
        single.mtp_truncate(0);
        let chain = |single: &mut NemotronModel,
                     tokens: &[u32],
                     rows: std::ops::Range<usize>|
         -> Vec<u32> {
            let (logits, out) = single
                .mtp_rows(tokens, &hidden[rows.start * h..rows.end * h], true)
                .unwrap();
            let last = tokens.len() - 1;
            let mut token = argmax(&logits[last * vocab..(last + 1) * vocab]);
            let mut row = out[last * h..(last + 1) * h].to_vec();
            let mut drafts = vec![token];
            for _ in 1..depth {
                let (l, o) = single.mtp_rows(&[token], &row, false).unwrap();
                token = argmax(&l);
                row = o;
                drafts.push(token);
            }
            drafts
        };
        let mut committed: Vec<u32> = prompt[1..].to_vec();
        committed.push(seq[0]);
        let mut want = vec![chain(&mut single, &committed, 0..prompt.len())];
        let mut generated = 1; // tokens generated so far (the first came with the prefill)
        for new in &news {
            let pos0 = prompt.len() + generated - 1;
            want.push(chain(&mut single, new, pos0..pos0 + new.len()));
            generated += new.len();
        }
        assert_eq!(record, want, "{n} nodes: the drafts after every step");
        assert!(
            want.iter()
                .any(|d| d.iter().collect::<std::collections::BTreeSet<_>>().len() > 1),
            "{n} nodes: the drafts are not all one token"
        );
    }
}

/// `work` on every node of the ring at once, each with its link and a new conversation: what each returns (every node of a ring does the same calls).
fn on_every_node<T: Send>(
    nodes: &mut [RingNode],
    pass_rows: usize,
    work: impl Fn(&mut RingNode, &mut Conversation, &mut ChannelLinks) -> T + Sync,
) -> Vec<T> {
    let n = nodes.len();
    std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                let work = &work;
                scope.spawn(move || {
                    node.reset();
                    work(node, &mut Conversation::new(pass_rows), &mut link)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect()
    })
}

fn reply(
    node: &mut RingNode,
    talk: &mut Conversation,
    link: &mut ChannelLinks,
    wire: Wire,
    ids: &[u32],
    max_new: usize,
) -> Vec<u32> {
    let mut out = Vec::new();
    let done = talk
        .reply(node, ids, max_new, &[], link, wire, &mut |t| out.push(t))
        .unwrap();
    assert_eq!(done.tokens, out.len());
    out
}

/// The ring sizes, wires and stacks a conversation is tried on.
fn conversation_rings() -> Vec<(usize, Wire, Option<IntParts>)> {
    vec![
        (1, Wire::F32, None),
        (4, Wire::F32, None),
        (2, Wire::Q8, Some(IntParts::BASE)),
    ]
}

fn ring_of(n: usize, parts: Option<IntParts>) -> Vec<RingNode> {
    ring(n)
        .into_iter()
        .map(|node| match parts {
            Some(p) => node.with_integer_stack(p).unwrap(),
            None => node,
        })
        .collect()
}

/// Text added to a conversation a turn at a time, read in short passes or long, gives the tokens of the whole text read at once; writing on after a turn is the same as writing longer; every node holds the same tokens.
#[test]
fn a_conversation_reads_what_is_added_and_writes_what_the_whole_text_would() {
    let ids = ids();
    let whole: Vec<u32> = ids[..11].to_vec();
    let (first, second) = whole.split_at(6);
    for (n, wire, parts) in conversation_rings() {
        let mut nodes = ring_of(n, parts);
        let at_once = on_every_node(&mut nodes, 900, |node, talk, link| {
            reply(node, talk, link, wire, &whole, 8)
        });
        assert!(
            at_once.windows(2).all(|w| w[0] == w[1]),
            "{n} nodes: the nodes differ"
        );
        if parts.is_none() {
            assert_eq!(
                at_once[0],
                model().generate_greedy(&whole, 8).unwrap(),
                "{n} nodes: not the model's tokens"
            );
        }
        for pass_rows in [1, 4, 900] {
            let in_turns = on_every_node(&mut nodes, pass_rows, |node, talk, link| {
                talk.read(node, first, link, wire).unwrap();
                reply(node, talk, link, wire, second, 8)
            });
            assert_eq!(
                in_turns[0], at_once[0],
                "{n} nodes, passes of {pass_rows}: read in two turns"
            );
        }
        let longer = on_every_node(&mut nodes, 900, |node, talk, link| {
            let mut out = reply(node, talk, link, wire, &whole, 5);
            assert_eq!(talk.pending(), out.last().copied());
            out.extend(reply(node, talk, link, wire, &[], 3));
            out
        });
        assert_eq!(longer[0], at_once[0], "{n} nodes: writing on after a turn");
        // a stop token ends the turn
        let stop = at_once[0][2];
        let stopped = on_every_node(&mut nodes, 900, |node, talk, link| {
            let mut out = Vec::new();
            assert!(
                talk.reply(node, &whole, 8, &[stop], link, wire, &mut |t| out.push(t))
                    .unwrap()
                    .stopped
            );
            out
        });
        let end = at_once[0].iter().position(|&t| t == stop).unwrap() + 1;
        assert_eq!(stopped[0], at_once[0][..end], "{n} nodes: the stop token");
    }
}

/// A saved point of a conversation gives, after going back to it, what the conversation would have given from there: the saved start reused, a try undone; the points saved after it are forgotten.
#[test]
fn a_conversation_goes_back_to_a_saved_point_without_reading_again() {
    let ids = ids();
    let (start, one, other) = (&ids[..7], &ids[7..11], &ids[11..14]);
    for (n, wire, parts) in conversation_rings() {
        let mut nodes = ring_of(n, parts);
        let fresh = on_every_node(&mut nodes, 3, |node, talk, link| {
            talk.read(node, start, link, wire).unwrap();
            reply(node, talk, link, wire, other, 5)
        });
        let results = on_every_node(&mut nodes, 3, |node, talk, link| {
            talk.read(node, start, link, wire).unwrap();
            let after_start = talk.mark(node);
            let positions = node.positions();
            let first = reply(node, talk, link, wire, one, 5);
            // a point saved with a token not yet read
            let with_pending = talk.mark(node);
            let on = reply(node, talk, link, wire, one, 4);
            talk.back(node, with_pending).unwrap();
            assert_eq!(
                reply(node, talk, link, wire, one, 4),
                on,
                "the same after going back to a point with a token not yet read"
            );
            talk.back(node, after_start).unwrap();
            assert_eq!(node.positions(), positions);
            assert_eq!(talk.marks(), 1, "the points saved after it are forgotten");
            assert!(talk.back(node, with_pending).is_err());
            let second = reply(node, talk, link, wire, other, 5);
            talk.back(node, after_start).unwrap();
            let again = reply(node, talk, link, wire, one, 5);
            (first, second, again)
        });
        let (first, second, again) = &results[0];
        assert_eq!(
            second, &fresh[0],
            "{n} nodes: another turn from the saved start is a fresh conversation's"
        );
        assert_eq!(again, first, "{n} nodes: the first turn again");
        // the check means something: another text gives other tokens, and the continuation is not one token over and over
        assert_ne!(first, second, "{n} nodes");
        assert!(
            first
                .iter()
                .chain(second)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                > 2,
            "{n} nodes: {first:?} {second:?}"
        );
        assert!(
            results.windows(2).all(|w| w[0] == w[1]),
            "{n} nodes: the nodes differ"
        );
    }
}

/// A point that is ahead of the sequence is refused and changes nothing.
#[test]
fn a_saved_point_ahead_of_the_sequence_is_refused() {
    let mut nodes = ring(1);
    let node = &mut nodes[0];
    let mut link = channel_links(1).pop().unwrap();
    node.forward(&ids()[..5], &mut link, Wire::F32).unwrap();
    let later = node.snapshot();
    assert_eq!(later.positions(), 5);
    assert!(later.bytes() > 0);
    node.reset();
    node.forward(&ids()[..2], &mut link, Wire::F32).unwrap();
    assert!(node.restore(&later).is_err());
    assert_eq!(node.positions(), 2);
}

/// The first node's commands reach every node over the ring's links, whole.
#[test]
fn every_node_gets_the_first_nodes_command() {
    let commands = [
        Command::Idle,
        Command::Read {
            ids: (0..300).collect(),
        },
        Command::Reply {
            ids: vec![131_071, 0, 7],
            max_new: 2048,
            stop: vec![11, 2],
            choice: Choice::GREEDY,
        },
        Command::Reply {
            ids: Vec::new(),
            max_new: 1,
            stop: Vec::new(),
            choice: Choice::draw(1.0, 20, 0.95, u64::MAX).unwrap(),
        },
        Command::Turn {
            conversation: 5,
            ids: vec![9, 8, 7],
            max_new: 400,
            stop: vec![3],
            choice: Choice::draw(0.6, 64, 1.0, 0x1234_5678_9abc).unwrap(),
        },
        Command::Turn {
            conversation: 0,
            ids: Vec::new(),
            max_new: 1,
            stop: Vec::new(),
            choice: Choice::GREEDY,
        },
        Command::Step { read: true },
        Command::Step { read: false },
        Command::Mark,
        Command::Back { mark: 3 },
        Command::Reset,
        Command::Quit,
    ];
    for n in [1, 2, 4, 8] {
        for command in &commands {
            let got: Vec<Command> = std::thread::scope(|scope| {
                let handles: Vec<_> = channel_links(n)
                    .into_iter()
                    .enumerate()
                    .map(|(me, mut link)| {
                        scope.spawn(move || {
                            share_command(me, n, (me == 0).then_some(command), &mut link).unwrap()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert!(got.iter().all(|c| c == command), "{n} nodes, {command:?}");
        }
    }
    let mut link = channel_links(1).pop().unwrap();
    assert!(share_command(0, 1, None, &mut link).is_err());
}
