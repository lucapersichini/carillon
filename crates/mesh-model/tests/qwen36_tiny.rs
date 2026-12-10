//! The Rust Qwen3.5/3.6 text model against the outputs of transformers' own code on a TINY RANDOM checkpoint in the published layout (`docs/benchmarks/qwen36-tiny-reference.py`, float32 on a CPU; ADR 0103, step 2):
//! the stream after the embedding, after the mixer of every layer, after every layer and after the final norm, the experts every row took and their weights, the logits and a greedy continuation. The model is also read
//! in pieces, which must give the same bits.
use mesh_engine::qwen36::{Qwen36Model, Qwen36Trace};
use mesh_model::nemotron::SafetensorsDir;
use mesh_model::qwen36::{load_qwen36_model, qwen36_config};
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/qwen36-tiny")
}

fn model() -> Qwen36Model {
    load_qwen36_model(&fixture()).expect("the tiny checkpoint loads")
}

fn reference() -> SafetensorsDir {
    SafetensorsDir::open_file(&fixture().join("reference.safetensors")).unwrap()
}

fn ids(reference: &SafetensorsDir) -> Vec<u32> {
    reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
}

/// The gaps of a pass from the reference: per layer the mixer's output and the stream after the layer, then the final norm and the logits. The experts every row took must be the reference's, in its order.
fn gaps(
    reference: &SafetensorsDir,
    m: &Qwen36Model,
    trace: &Qwen36Trace,
    logits: &[f32],
    rows: usize,
) -> Vec<(String, f32)> {
    let (h, vocab, k, layers) = (
        m.config().hidden,
        m.config().vocab,
        m.config().top_k,
        m.config().blocks.len(),
    );
    assert!(
        worst(&trace.embeddings, &reference.f32s("emb", rows * h).unwrap()) == 0.0,
        "embeddings"
    );
    let mut out = Vec::new();
    for i in 0..layers {
        out.push((
            format!("layer {i} ({:?}) mixer", m.config().blocks[i]),
            worst(
                &trace.mixers[i],
                &reference.f32s(&format!("mix.{i}"), rows * h).unwrap(),
            ),
        ));
        out.push((
            format!("layer {i} after"),
            worst(
                &trace.blocks[i],
                &reference.f32s(&format!("h.{i}"), rows * h).unwrap(),
            ),
        ));
        let routes: Vec<u32> = reference
            .i32s(&format!("route.{i}"))
            .unwrap()
            .iter()
            .map(|&e| e as u32)
            .collect();
        assert_eq!(trace.routes[i], routes, "the experts of layer {i}");
        out.push((
            format!("layer {i} experts' weights"),
            worst(
                &trace.route_weights[i],
                &reference
                    .f32s(&format!("route_weight.{i}"), rows * k)
                    .unwrap(),
            ),
        ));
    }
    out.push((
        "final norm".into(),
        worst(
            &trace.final_norm,
            &reference.f32s("final", rows * h).unwrap(),
        ),
    ));
    out.push((
        "logits".into(),
        worst(logits, &reference.f32s("logits", rows * vocab).unwrap()),
    ));
    out
}

#[test]
fn every_layer_gives_on_the_references_input_what_the_references_code_gives() {
    let reference = reference();
    let ids = ids(&reference);
    let mut m = model();
    let (h, rows, layers) = (m.config().hidden, ids.len(), m.config().blocks.len());
    let given: Vec<Vec<f32>> = (0..layers)
        .map(|i| reference.f32s(&format!("h.{i}"), rows * h).unwrap())
        .collect();
    let mut trace = Qwen36Trace::default();
    let logits = m.forward_given(&ids, &given, &mut trace).unwrap();
    assert_eq!(m.positions(), rows);
    let gaps = gaps(&reference, &m, &trace, &logits, rows);
    println!(
        "on the reference's inputs: {}",
        gaps.iter()
            .map(|(w, g)| format!("{w} {g:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (what, gap) in &gaps {
        assert!(*gap < 1e-4, "{what} differs from the reference by {gap}");
    }
}

/// The whole model, each layer on what ours made before it: ADR 0103's check of step 2 (the logits within 2e-3 of the reference's at every position, the same experts everywhere). The tiny random model amplifies the
/// rounding of float32 from layer to layer (the reference's own two ways of reading differ by up to 1.3e-3 inside it): the streams between the layers are only held to 1e-2, and the layer by layer comparison above
/// is the one that finds a fault.
#[test]
fn the_whole_model_stays_with_the_reference() {
    let reference = reference();
    let ids = ids(&reference);
    let mut m = model();
    let mut trace = Qwen36Trace::default();
    let logits = m.forward(&ids, Some(&mut trace)).unwrap();
    assert_eq!(m.positions(), ids.len());
    let gaps = gaps(&reference, &m, &trace, &logits, ids.len());
    println!(
        "each layer on our own: {}",
        gaps.iter()
            .map(|(w, g)| format!("{w} {g:.1e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (what, gap) in &gaps {
        let bound = if what == "logits" { 2e-3 } else { 1e-2 };
        assert!(*gap < bound, "{what} differs from the reference by {gap}");
    }
}

#[test]
fn reading_in_pieces_gives_the_bits_of_the_whole_read() {
    let reference = reference();
    let ids = ids(&reference);
    let mut m = model();
    let vocab = m.config().vocab;
    let whole = m.forward(&ids, None).unwrap();

    // pieces of 1, 7, 56 and then one token at a time, and on four threads (the projections and the experts then run on the pool: the same bits)
    for threads in [1, 4] {
        m.set_threads(threads);
        m.reset();
        let mut pieces = Vec::new();
        let mut at = 0;
        for size in [1, 7, 56].into_iter().chain(std::iter::repeat(1)) {
            if at == ids.len() {
                break;
            }
            let to = (at + size).min(ids.len());
            pieces.extend(m.forward(&ids[at..to], None).unwrap());
            at = to;
        }
        assert!(pieces == whole, "{threads} threads: pieces give other bits");
    }
    // and close to the reference's own cached read of the same positions
    let cached = reference
        .f32s("cached_logits", (ids.len() - 64) * vocab)
        .unwrap();
    let gap = worst(&whole[64 * vocab..], &cached);
    println!("against the reference's cached read: {gap:.1e}");
    assert!(gap < 2e-3, "{gap}");
}

#[test]
fn the_greedy_continuation_is_the_references() {
    let reference = reference();
    let want: Vec<u32> = reference
        .i32s("greedy")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let mut m = model();
    assert_eq!(
        m.generate_greedy(&ids(&reference), want.len()).unwrap(),
        want
    );
    // the same sequence again, from the start
    assert_eq!(
        m.generate_greedy(&ids(&reference), want.len()).unwrap(),
        want
    );
}

#[test]
fn what_is_not_computed_is_refused() {
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture().join("config.json")).unwrap()).unwrap();
    assert!(qwen36_config(&config).is_ok());
    for (key, value) in [
        ("attention_bias", serde_json::json!(true)),
        ("hidden_act", serde_json::json!("relu2")),
        ("layer_types", serde_json::json!(["mamba"])),
        ("num_hidden_layers", serde_json::json!(3)),
    ] {
        let mut changed = config.clone();
        changed["text_config"][key] = value;
        assert!(qwen36_config(&changed).is_err(), "{key}");
    }
    let mut m = model();
    assert!(m.forward(&[], None).is_err());
    assert!(m.forward(&[100_000], None).is_err());
}

/// The model's draft head against what its own code gives (`qwen36-tiny-mtp-reference.py`, PERF-280), fed the reference's hidden states so that only the head is compared: every position of the sequence at once and in
/// pieces (the same bits), then four tokens drafted one after the other, and the same drafts again after the head forgot them.
#[test]
fn the_draft_head_gives_what_the_references_code_gives() {
    let reference = reference();
    let theirs = SafetensorsDir::open_file(&fixture().join("mtp_reference.safetensors")).unwrap();
    let ids = ids(&reference);
    let weights = mesh_model::qwen36::load_qwen36_mtp(&fixture())
        .unwrap()
        .expect("the tiny checkpoint has a draft head");
    let mut m = model().with_draft_head(&weights).unwrap();
    let (h, vocab, n) = (m.config().hidden, m.config().vocab, ids.len());
    let hidden = reference.f32s("final", n * h).unwrap();

    let at_once = m.draft_rows(&ids[1..], &hidden[..(n - 1) * h]).unwrap();
    assert_eq!(m.draft_positions(), n - 1);
    let out = worst(&at_once, &theirs.f32s("ref_mtp.out", (n - 1) * h).unwrap());
    let logits = worst(
        &m.logits_of(&at_once).unwrap(),
        &theirs.f32s("ref_mtp.logits", (n - 1) * vocab).unwrap(),
    );
    println!("the draft head: stream {out:.1e}, logits {logits:.1e}");
    assert!(
        out < 1e-4,
        "the head's stream differs from the reference by {out}"
    );
    assert!(
        logits < 2e-3,
        "the head's logits differ from the reference by {logits}"
    );
    m.draft_back(0).unwrap();
    let mut pieces = Vec::new();
    for (from, to) in [(0, 1), (1, 4), (4, n - 1)] {
        pieces.extend(
            m.draft_rows(&ids[1 + from..1 + to], &hidden[from * h..to * h])
                .unwrap(),
        );
    }
    assert!(
        pieces
            .iter()
            .map(|v| v.to_bits())
            .eq(at_once.iter().map(|v| v.to_bits())),
        "the rows read in pieces give other bits"
    );

    let first = theirs.i32s("ref_mtp.first").unwrap()[0] as u32;
    let chain: Vec<u32> = theirs
        .i32s("ref_mtp.chain")
        .unwrap()
        .iter()
        .map(|&t| t as u32)
        .collect();
    let want = theirs
        .f32s("ref_mtp.chain_logits", chain.len() * vocab)
        .unwrap();
    for round in 0..2 {
        let (mut token, mut state) = (first, hidden[(n - 1) * h..].to_vec());
        for (step, &drafted) in chain.iter().enumerate() {
            state = m.draft_rows(&[token], &state).unwrap();
            let logits = m.logits_of(&state).unwrap();
            let gap = worst(&logits, &want[step * vocab..(step + 1) * vocab]);
            assert!(
                gap < 2e-3,
                "round {round}, draft {step}: the logits differ by {gap}"
            );
            let best =
                (0..vocab).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
            assert_eq!(best as u32, drafted, "round {round}, draft {step}");
            token = drafted;
        }
        // the drafts forgotten: the head is where the sequence's rows left it, and drafts the same again
        m.draft_back(n - 1).unwrap();
        assert_eq!(m.draft_positions(), n - 1);
    }
}
