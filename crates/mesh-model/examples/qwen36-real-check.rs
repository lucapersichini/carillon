//! The Rust Qwen3.5/3.6 text model on a WHOLE checkpoint of the real layout (all 40 layers of Qwen3.6-35B-A3B, or a small checkpoint in the same layout) against the outputs of transformers' own code on the same numbers,
//! streamed one layer at a time (`docs/benchmarks/qwen36-streamed-reference.py`; roadmap R6). The four checks of `crates/mesh-model/tests/qwen36_real_layers.rs` with the same bounds (written for the two-layer check,
//! before its first run, and not changed for the forty layers), as a program for the cloud node, where a cargo test cannot run:
//!
//!   given    every layer on the reference's own input: the stream, the mixer and the experts' weights within 1e-4 of the tensor's largest value (at least 1), the experts every row took the same, the logits within 2e-3;
//!   chain    the whole model on its own stream: 1e-3 on the streams, 2e-3 on the logits, relative the same way; a layer where an expert is taken that the reference did not take is counted and told (a near tie in the router
//!            can do that after forty layers), and does not fail the check by itself;
//!   pieces   the prompt read in pieces (1, 7, 4, then one at a time) gives the bits of the whole read, with 1 and with 4 threads;
//!   cached   the logits of the last tokens of that read against the reference's own cached read (the first `prefill` tokens at once, then one at a time): 2e-3.
//!
//! `cargo run --release -p mesh-model --example qwen36-real-check -- CHECKPOINT_DIR --reference REFERENCE.safetensors [--threads N] [--out FILE]`
//!
//! Every check is printed as one JSON object after `RESULT ` (`real_check`: the name; `ok`; the worst relative gap and where; the table of the layers), and `--out FILE` writes them as a JSON array. The exit status is 0
//! when every check is ok. Memory: the whole model in BF16, about 70 GB for the real one.
use mesh_engine::qwen36::{Qwen36Model, Qwen36Trace};
use mesh_model::nemotron::SafetensorsDir;
use mesh_model::qwen36::load_qwen36_model;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const BOUND_LAYER: f32 = 1e-4;
const BOUND_CHAIN: f32 = 1e-3;
const BOUND_LOGITS: f32 = 2e-3;

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()))
}

fn scale(a: &[f32]) -> f32 {
    a.iter().fold(1_f32, |m, x| m.max(x.abs()))
}

fn relative(ours: &[f32], theirs: &[f32]) -> f32 {
    worst(ours, theirs) / scale(theirs)
}

struct Setup {
    reference: SafetensorsDir,
    ids: Vec<u32>,
    model: Qwen36Model,
}

/// What a trace and its logits differ in from the reference: (what, relative gap) in order, the layers' experts that differ (layer, rows), and the table of the layers for the report.
#[allow(clippy::type_complexity)]
fn compare(
    s: &Setup,
    trace: &Qwen36Trace,
    logits: &[f32],
) -> Result<(Vec<(String, f32)>, Vec<(usize, usize)>, Vec<Value>)> {
    let (h, vocab, k, layers, rows) = (
        s.model.config().hidden,
        s.model.config().vocab,
        s.model.config().top_k,
        s.model.config().blocks.len(),
        s.ids.len(),
    );
    let mut gaps = vec![(
        "embeddings".to_string(),
        relative(&trace.embeddings, &s.reference.f32s("emb", rows * h)?),
    )];
    let (mut different, mut table) = (Vec::new(), Vec::new());
    for i in 0..layers {
        let mixer = relative(
            &trace.mixers[i],
            &s.reference.f32s(&format!("mix.{i}"), rows * h)?,
        );
        let after = relative(
            &trace.blocks[i],
            &s.reference.f32s(&format!("h.{i}"), rows * h)?,
        );
        let weights = relative(
            &trace.route_weights[i],
            &s.reference.f32s(&format!("route_weight.{i}"), rows * k)?,
        );
        let theirs: Vec<u32> = s
            .reference
            .i32s(&format!("route.{i}"))?
            .iter()
            .map(|&e| e as u32)
            .collect();
        let rows_different = trace.routes[i]
            .chunks(k)
            .zip(theirs.chunks(k))
            .filter(|(a, b)| a != b)
            .count();
        if rows_different > 0 {
            different.push((i, rows_different));
        }
        gaps.push((format!("layer {i} mixer"), mixer));
        gaps.push((format!("layer {i} after"), after));
        gaps.push((format!("layer {i} experts' weights"), weights));
        table.push(json!({"layer": i, "kind": format!("{:?}", s.model.config().blocks[i]), "mixer": mixer, "after": after, "weights": weights, "rows_with_other_experts": rows_different}));
    }
    gaps.push((
        "final norm".into(),
        relative(&trace.final_norm, &s.reference.f32s("final", rows * h)?),
    ));
    gaps.push((
        "logits".into(),
        relative(logits, &s.reference.f32s("logits", rows * vocab)?),
    ));
    Ok((gaps, different, table))
}

fn largest(gaps: &[(String, f32)], logits: bool) -> (String, f32) {
    gaps.iter()
        .filter(|(what, _)| (what == "logits") == logits)
        .fold((String::new(), 0_f32), |m, (what, gap)| {
            if *gap >= m.1 { (what.clone(), *gap) } else { m }
        })
}

fn emit(results: &mut Vec<Value>, value: Value) {
    println!("RESULT {value}");
    results.push(value);
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut dir: Option<PathBuf> = None;
    let (mut reference, mut threads, mut out): (Option<PathBuf>, usize, Option<PathBuf>) =
        (None, 4, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reference" => reference = args.next().map(PathBuf::from),
            "--threads" => threads = args.next().ok_or("--threads needs a number")?.parse()?,
            "--out" => out = args.next().map(PathBuf::from),
            other if dir.is_none() && !other.starts_with("--") => dir = Some(PathBuf::from(other)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let dir = dir.ok_or("usage: qwen36-real-check CHECKPOINT_DIR --reference REFERENCE.safetensors [--threads N] [--out FILE]")?;
    let reference = SafetensorsDir::open_file(&reference.ok_or("--reference is needed")?)?;
    let ids: Vec<u32> = reference.i32s("ids")?.iter().map(|&i| i as u32).collect();
    let started = Instant::now();
    let mut model = load_qwen36_model(&dir)?;
    model.set_threads(threads);
    println!(
        "the model of {} layers is loaded in {:.0} s; {} tokens read; {} threads",
        model.config().blocks.len(),
        started.elapsed().as_secs_f64(),
        ids.len(),
        threads
    );
    let mut s = Setup {
        reference,
        ids,
        model,
    };
    let (h, rows, layers, vocab) = (
        s.model.config().hidden,
        s.ids.len(),
        s.model.config().blocks.len(),
        s.model.config().vocab,
    );
    let mut results = Vec::new();

    // 1. every layer on the reference's own input
    let t0 = Instant::now();
    let given: Vec<Vec<f32>> = (0..layers)
        .map(|i| s.reference.f32s(&format!("h.{i}"), rows * h))
        .collect::<std::result::Result<_, _>>()?;
    let mut trace = Qwen36Trace::default();
    let logits = s.model.forward_given(&s.ids, &given, &mut trace)?;
    let (gaps, different, table) = compare(&s, &trace, &logits)?;
    let (what, gap) = largest(&gaps, false);
    let (_, logit_gap) = largest(&gaps, true);
    emit(
        &mut results,
        json!({"real_check": "given", "ok": gap < BOUND_LAYER && logit_gap < BOUND_LOGITS && different.is_empty(), "bound": BOUND_LAYER, "logits_bound": BOUND_LOGITS, "worst_relative": gap, "worst_at": what,
        "logits_relative": logit_gap, "layers_with_other_experts": different, "layers": table, "seconds": t0.elapsed().as_secs_f64()}),
    );

    // 2. the whole model on its own stream
    let t0 = Instant::now();
    s.model.reset();
    let mut trace = Qwen36Trace::default();
    let logits = s.model.forward(&s.ids, Some(&mut trace))?;
    let (gaps, different, table) = compare(&s, &trace, &logits)?;
    let (what, gap) = largest(&gaps, false);
    let (_, logit_gap) = largest(&gaps, true);
    emit(
        &mut results,
        json!({"real_check": "chain", "ok": gap < BOUND_CHAIN && logit_gap < BOUND_LOGITS, "bound": BOUND_CHAIN, "logits_bound": BOUND_LOGITS, "worst_relative": gap, "worst_at": what,
        "logits_relative": logit_gap, "layers_with_other_experts": different, "layers": table, "seconds": t0.elapsed().as_secs_f64()}),
    );

    // 3. the same bits in pieces, with 1 and with 4 threads
    let t0 = Instant::now();
    let whole = logits;
    let n = s.ids.len();
    let mut same = Vec::new();
    for t in [1, 4] {
        s.model.set_threads(t);
        s.model.reset();
        let (mut pieces, mut at) = (Vec::new(), 0);
        for size in [1, 7, 4].into_iter().chain(std::iter::repeat(1)) {
            if at == n {
                break;
            }
            let to = (at + size).min(n);
            pieces.extend(s.model.forward(&s.ids[at..to], None)?);
            at = to;
        }
        same.push(json!({"threads": t, "same_bits": pieces == whole}));
    }
    emit(
        &mut results,
        json!({"real_check": "pieces", "ok": same.iter().all(|v| v["same_bits"] == true), "runs": same, "seconds": t0.elapsed().as_secs_f64()}),
    );

    // 4. the cached read of the reference
    let prefill = s.reference.i32s("prefill")?[0] as usize;
    let cached = s.reference.f32s("cached_logits", (n - prefill) * vocab)?;
    let gap = relative(&whole[prefill * vocab..], &cached);
    emit(
        &mut results,
        json!({"real_check": "cached", "ok": gap < BOUND_LOGITS, "bound": BOUND_LOGITS, "prefill": prefill, "logits_relative": gap, "largest_logit": scale(&cached)}),
    );

    let ok = results.iter().all(|r| r["ok"] == true);
    println!(
        "{} of {} checks ok; {:.0} s in all",
        results.iter().filter(|r| r["ok"] == true).count(),
        results.len(),
        started.elapsed().as_secs_f64()
    );
    if let Some(path) = out {
        std::fs::write(path, serde_json::to_vec_pretty(&results)?)?;
    }
    if ok {
        Ok(())
    } else {
        Err("a check is not ok".into())
    }
}
