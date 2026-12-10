//! The Rust Qwen3.5/3.6 text model on two layers of the REAL Qwen3.6-35B-A3B weights (layer 0, gated delta-net, and layer 3, full attention, as layers 0 and 1 of a folder) against the outputs of transformers' own code
//! on the same numbers (`docs/benchmarks/qwen36-real-layers-reference.py`; roadmap R6). The experts the prompt never reaches are zero in the folder, which cannot matter: no position is routed to them (checked by the
//! reference script on the whole read and on the cached read).
//!
//! The folder is not in the repository (about 3.4 GB; most of it zeros). Set `MESH_QWEN36_REAL_LAYERS` to it; without it every test here returns at once.
//! Bounds, written before the first run: a layer on the reference's own input within 1e-4 of the tensor's largest value (at least 1), the experts every row took the same; the whole model 1e-3 on the streams and 2e-3
//! on the logits, relative the same way.
use mesh_engine::qwen36::{Qwen36Model, Qwen36Trace};
use mesh_model::nemotron::SafetensorsDir;
use mesh_model::qwen36::load_qwen36_model;
use std::path::PathBuf;

fn folder() -> Option<PathBuf> {
    std::env::var_os("MESH_QWEN36_REAL_LAYERS").map(PathBuf::from)
}

struct Setup {
    reference: SafetensorsDir,
    ids: Vec<u32>,
    model: Qwen36Model,
}

fn setup() -> Option<Setup> {
    let dir = folder()?;
    let reference = SafetensorsDir::open_file(&dir.join("reference.safetensors")).unwrap();
    let ids = reference
        .i32s("ids")
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect();
    let model = load_qwen36_model(&dir).expect("the folder with the real layers loads");
    Some(Setup {
        reference,
        ids,
        model,
    })
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
}

fn scale(a: &[f32]) -> f32 {
    a.iter().fold(1_f32, |m, x| m.max(x.abs()))
}

/// (what, gap, the reference tensor's largest value or 1)
fn gaps(s: &Setup, trace: &Qwen36Trace, logits: &[f32]) -> Vec<(String, f32, f32)> {
    let (h, vocab, k, layers, rows) = (
        s.model.config().hidden,
        s.model.config().vocab,
        s.model.config().top_k,
        s.model.config().blocks.len(),
        s.ids.len(),
    );
    let mut out = Vec::new();
    let mut one = |what: String, ours: &[f32], theirs: Vec<f32>| {
        out.push((what, worst(ours, &theirs), scale(&theirs)))
    };
    one(
        "embeddings".into(),
        &trace.embeddings,
        s.reference.f32s("emb", rows * h).unwrap(),
    );
    for i in 0..layers {
        one(
            format!("layer {i} ({:?}) mixer", s.model.config().blocks[i]),
            &trace.mixers[i],
            s.reference.f32s(&format!("mix.{i}"), rows * h).unwrap(),
        );
        one(
            format!("layer {i} after"),
            &trace.blocks[i],
            s.reference.f32s(&format!("h.{i}"), rows * h).unwrap(),
        );
        let routes: Vec<u32> = s
            .reference
            .i32s(&format!("route.{i}"))
            .unwrap()
            .iter()
            .map(|&e| e as u32)
            .collect();
        assert_eq!(trace.routes[i], routes, "the experts of layer {i}");
        one(
            format!("layer {i} experts' weights"),
            &trace.route_weights[i],
            s.reference
                .f32s(&format!("route_weight.{i}"), rows * k)
                .unwrap(),
        );
    }
    one(
        "final norm".into(),
        &trace.final_norm,
        s.reference.f32s("final", rows * h).unwrap(),
    );
    one(
        "logits".into(),
        logits,
        s.reference.f32s("logits", rows * vocab).unwrap(),
    );
    out
}

fn show(title: &str, gaps: &[(String, f32, f32)]) {
    println!("{title}");
    for (what, gap, scale) in gaps {
        println!(
            "  {what:<44} gap {gap:.2e}  largest value {scale:>9.2}  relative {:.2e}",
            gap / scale
        );
    }
}

#[test]
fn every_real_layer_gives_on_the_references_input_what_the_references_code_gives() {
    let Some(mut s) = setup() else {
        println!("MESH_QWEN36_REAL_LAYERS is not set: skipped");
        return;
    };
    let (h, rows, layers) = (
        s.model.config().hidden,
        s.ids.len(),
        s.model.config().blocks.len(),
    );
    let given: Vec<Vec<f32>> = (0..layers)
        .map(|i| s.reference.f32s(&format!("h.{i}"), rows * h).unwrap())
        .collect();
    let mut trace = Qwen36Trace::default();
    let logits = s.model.forward_given(&s.ids, &given, &mut trace).unwrap();
    let g = gaps(&s, &trace, &logits);
    show("each real layer on the reference's own input:", &g);
    for (what, gap, scale) in &g {
        let bound = if what == "logits" { 2e-3 } else { 1e-4 };
        assert!(
            gap / scale < bound,
            "{what} differs from the reference by {gap} (largest value {scale})"
        );
    }
}

#[test]
fn the_two_real_layers_together_stay_with_the_reference() {
    let Some(mut s) = setup() else {
        println!("MESH_QWEN36_REAL_LAYERS is not set: skipped");
        return;
    };
    let mut trace = Qwen36Trace::default();
    let logits = s.model.forward(&s.ids, Some(&mut trace)).unwrap();
    let g = gaps(&s, &trace, &logits);
    show("each real layer on our own stream:", &g);
    for (what, gap, scale) in &g {
        let bound = if what == "logits" { 2e-3 } else { 1e-3 };
        assert!(
            gap / scale < bound,
            "{what} differs from the reference by {gap} (largest value {scale})"
        );
    }
}

#[test]
fn reading_the_real_layers_in_pieces_gives_the_bits_of_the_whole_read() {
    let Some(mut s) = setup() else {
        println!("MESH_QWEN36_REAL_LAYERS is not set: skipped");
        return;
    };
    let vocab = s.model.config().vocab;
    let whole = s.model.forward(&s.ids, None).unwrap();
    let n = s.ids.len();
    for threads in [1, 4] {
        s.model.set_threads(threads);
        s.model.reset();
        let mut pieces = Vec::new();
        let mut at = 0;
        for size in [1, 7, 4].into_iter().chain(std::iter::repeat(1)) {
            if at == n {
                break;
            }
            let to = (at + size).min(n);
            pieces.extend(s.model.forward(&s.ids[at..to], None).unwrap());
            at = to;
        }
        assert!(pieces == whole, "{threads} threads: pieces give other bits");
    }
    let prefill = s.reference.i32s("prefill").unwrap()[0] as usize;
    let cached = s
        .reference
        .f32s("cached_logits", (n - prefill) * vocab)
        .unwrap();
    let gap = worst(&whole[prefill * vocab..], &cached);
    let top = scale(&cached);
    println!(
        "against the reference's cached read of positions {prefill}..{n}: gap {gap:.2e} (largest logit {top:.2}), relative {:.2e}",
        gap / top
    );
    assert!(gap / top < 2e-3, "{gap}");
}
