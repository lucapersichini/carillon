//! The Rust Nemotron-H model on a REAL checkpoint (or the tiny one), against the float32 reference of the model's own code, and the quality of the integer stack with the engine's own kernels.
//!
//! `cargo run --release -p mesh-model --example nemotron-check -- MODEL_DIR [--reference REF.safetensors] [--texts TEXTS.safetensors] [--threads N] [--tokens N] [--chain STEPS]...`
//!
//! 1. The model is built layer by layer from the directory (`load_nemotron_model`: the raw weights of one layer at a time beside the model).
//! 2. With `--reference` (`ids`, `emb`, `h.N`, `final`, `logits`, `route.N`, as `docs/benchmarks/nemotron-tiny-reference.py` and `nemotron-real-reference.py` write them): one forward pass over `ids`, and for the stream after
//!    every block, the final norm and the logits, the largest difference from the reference, the reference's own largest value and the ratio; the experts every MoE layer chose, and the top token of every position.
//! 3. With `--texts` (`text.0`, `text.1`, ... as I32 token lists; without it, the reference's `ids` is the one text): the first `--tokens` (default 256) tokens of each text through the BF16 model, then through the model taken
//!    to the integer stack along each `--chain`: a comma-separated list of steps applied one after the other (cumulatively); a step is parts joined by `+`: `routed` (the routed experts' up projection at 4 bits), `shared` (the shared
//!    expert's), `mambaB` (the Mamba-2 projections at B bits, 4 to 7), `attentionB` (the attention's four projections at B bits). The default chain is `routed,shared,attention4,mamba6`. Every chain after the first starts from a model
//!    read again from the directory (one model in memory at a time). For each step, against the BF16 model on the same tokens: the mean difference of the negative log likelihood of the next token in nats (the quality rule of ADR 0097:
//!    at most +0.03 and the 95 percent interval's upper end under +0.05), its standard error, the mean KL(base || variant) and the share of positions where the top token is the same.
//!
//! 4. With `--pairs screen` (or `--pairs "A,B;C"`: sets of layers separated by `;`, each layer `l` running with the layer `l + 1` on the SAME input, PERF-231): the BF16 model on the texts is the base, the model is taken to the
//!    integer stack of the base (`IntParts::BASE`, the product), and the same report is made for the stack alone and for every set; `screen` is every adjacent pair on its own, then the best 1, 2, 3, ... of them side by side
//!    (the lowest cost first, never two that overlap), up to 14. The chains are not run then.
//!
//! Every line of the report is also printed as one JSON object after `RESULT `, for the kit that collects it.
use mesh_engine::hybrid_owner::IntParts;
use mesh_model::nemotron::{SafetensorsDir, load_nemotron_model};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// With `--out FILE`, the JSON objects of the pair report and of the chains' report (the `RESULT` lines of `--pairs` and `--chain`) as one JSON array, rewritten after every line so that a run cut short leaves what it had.
static OUT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
static RECORDED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn record(json: String) {
    println!("RESULT {json}");
    let mut all = RECORDED.lock().unwrap_or_else(|e| e.into_inner());
    all.push(json);
    if let Some(path) = OUT.get() {
        let _ = std::fs::write(path, format!("[{}]", all.join(",")));
    }
}

fn log_sum_exp(row: &[f32]) -> f64 {
    let top = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    top + row
        .iter()
        .map(|&x| (f64::from(x) - top).exp())
        .sum::<f64>()
        .ln()
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in row.iter().enumerate() {
        if *x > row[best] {
            best = i;
        }
    }
    best
}

fn gap(a: &[f32], b: &[f32]) -> (f32, f32) {
    let worst = a
        .iter()
        .zip(b)
        .fold(0_f32, |m, (x, y)| m.max((x - y).abs()));
    (worst, b.iter().fold(0_f32, |m, v| m.max(v.abs())))
}

struct Args {
    model: PathBuf,
    reference: Option<PathBuf>,
    texts: Option<PathBuf>,
    threads: usize,
    tokens: usize,
    chains: Vec<String>,
    pairs: Option<String>,
    out: Option<PathBuf>,
}

fn args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let model = PathBuf::from(it.next().ok_or(
        "usage: nemotron-check MODEL_DIR [--reference F] [--texts F] [--threads N] [--tokens N] [--chain STEPS]...",
    )?);
    let (mut reference, mut texts, mut threads, mut tokens, mut chains) =
        (None, None, 4, 256, Vec::new());
    let (mut pairs, mut out) = (None, None);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or("a flag needs a value")?;
        match flag.as_str() {
            "--reference" => reference = Some(PathBuf::from(value)),
            "--texts" => texts = Some(PathBuf::from(value)),
            "--threads" => threads = value.parse()?,
            "--tokens" => tokens = value.parse()?,
            "--chain" => chains.push(value),
            "--pairs" => pairs = Some(value),
            "--out" => out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    Ok(Args {
        model,
        reference,
        texts,
        threads,
        tokens,
        chains,
        pairs,
        out,
    })
}

fn main() -> Result<()> {
    let a = args()?;
    if let Some(path) = &a.out {
        let _ = OUT.set(path.clone());
    }
    let started = Instant::now();
    let (cfg, mut model) = load_nemotron_model(&a.model, |i| {
        if i % 8 == 7 {
            eprintln!(
                "layer {} read, {:.0} s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    })?;
    model.set_threads(a.threads);
    let (h, vocab) = (cfg.hidden, cfg.vocab);
    println!(
        "model built in {:.0} s: {} layers, hidden {h}, vocabulary {vocab}, {} threads",
        started.elapsed().as_secs_f64(),
        cfg.pattern.len(),
        a.threads
    );

    let reference = a
        .reference
        .as_deref()
        .map(SafetensorsDir::open_file)
        .transpose()?;
    if let Some(reference) = &reference {
        check_against_reference(&mut model, reference, h, vocab, cfg.top_k)?;
    }

    let texts: Vec<Vec<u32>> = match (&a.texts, &reference) {
        (Some(path), _) => read_texts(path)?,
        (None, Some(reference)) => vec![reference.i32s("ids")?.iter().map(|&i| i as u32).collect()],
        _ => Vec::new(),
    };
    if !texts.is_empty() {
        let chains = if a.chains.is_empty() {
            vec!["routed,shared,attention4,mamba6".to_string()]
        } else {
            a.chains.clone()
        };
        if let Some(spec) = &a.pairs {
            pair_quality(model, &texts, a.tokens, vocab, spec)?;
        } else {
            quality(model, &a.model, a.threads, &texts, a.tokens, vocab, &chains)?;
        }
    }
    println!("done in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn read_texts(path: &Path) -> Result<Vec<Vec<u32>>> {
    let file = SafetensorsDir::open_file(path)?;
    let mut texts = Vec::new();
    while file.contains(&format!("text.{}", texts.len())) {
        let name = format!("text.{}", texts.len());
        texts.push(file.i32s(&name)?.iter().map(|&i| i as u32).collect());
    }
    if texts.is_empty() {
        return Err("the texts file has no text.0".into());
    }
    Ok(texts)
}

fn check_against_reference(
    model: &mut mesh_engine::nemotron::NemotronModel,
    reference: &SafetensorsDir,
    h: usize,
    vocab: usize,
    top_k: usize,
) -> Result<()> {
    let ids: Vec<u32> = reference.i32s("ids")?.iter().map(|&i| i as u32).collect();
    let rows = ids.len();
    let started = Instant::now();
    let mut trace = mesh_engine::nemotron::Trace::default();
    model.reset();
    let logits = model.forward(&ids, Some(&mut trace))?;
    println!(
        "forward over {rows} tokens in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let mut worst_rel = 0_f32;
    let mut json = Vec::new();
    let mut line = |name: String, ours: &[f32], want: &[f32]| {
        let (diff, top) = gap(ours, want);
        let rel = if top > 0. { diff / top } else { diff };
        worst_rel = worst_rel.max(rel);
        println!(
            "  {name:<8} largest difference {diff:.3e}  reference largest value {top:.3e}  ratio {rel:.2e}"
        );
        json.push(format!(
            "{{\"{name}\":{{\"diff\":{diff:e},\"top\":{top:e}}}}}"
        ));
    };
    line(
        "emb".into(),
        &trace.embeddings,
        &reference.f32s("emb", rows * h)?,
    );
    for (i, block) in trace.blocks.iter().enumerate() {
        line(
            format!("h.{i}"),
            block,
            &reference.f32s(&format!("h.{i}"), rows * h)?,
        );
    }
    line(
        "final".into(),
        &trace.final_norm,
        &reference.f32s("final", rows * h)?,
    );
    line(
        "logits".into(),
        &logits,
        &reference.f32s("logits", rows * vocab)?,
    );
    let want = reference.f32s("logits", rows * vocab)?;
    let same = (0..rows)
        .filter(|&r| {
            argmax(&logits[r * vocab..(r + 1) * vocab]) == argmax(&want[r * vocab..(r + 1) * vocab])
        })
        .count();
    println!("  top token the same at {same} of {rows} positions");
    let mut route_rows = (0, 0);
    for (layer, chosen) in &trace.routes {
        let want = reference.i32s(&format!("route.{layer}"))?;
        for r in 0..rows {
            let mut a: Vec<i32> = chosen[r * top_k..(r + 1) * top_k]
                .iter()
                .map(|&e| e as i32)
                .collect();
            let mut b = want[r * top_k..(r + 1) * top_k].to_vec();
            a.sort_unstable();
            b.sort_unstable();
            route_rows.1 += 1;
            route_rows.0 += usize::from(a == b);
        }
    }
    println!(
        "  experts chosen the same in {} of {} (layer, position) pairs",
        route_rows.0, route_rows.1
    );
    println!("  largest ratio of a difference to the reference's largest value: {worst_rel:.2e}");
    println!(
        "RESULT {{\"reference_check\":{{\"tokens\":{rows},\"worst_ratio\":{worst_rel:e},\"top_same\":{same},\"routes_same\":{},\"routes_total\":{},\"lines\":[{}]}}}}",
        route_rows.0,
        route_rows.1,
        json.join(",")
    );
    Ok(())
}

/// Negative log likelihood of the token that follows each position (`ids[r + 1]` after row `r`), nats.
fn nll(logits: &[f32], ids: &[u32], vocab: usize) -> Vec<f64> {
    (0..ids.len() - 1)
        .map(|r| {
            let row = &logits[r * vocab..(r + 1) * vocab];
            log_sum_exp(row) - f64::from(row[ids[r + 1] as usize])
        })
        .collect()
}

/// One step of a chain: parts joined by `+` (`routed`, `shared`, `mamba4` to `mamba7`, `attention4` to `attention7`).
fn parse_step(step: &str) -> Result<IntParts> {
    let bits = |part: &str, name: &str| -> Result<u8> {
        let digit = part.strip_prefix(name).and_then(|d| d.parse::<u8>().ok());
        digit
            .filter(|b| (4..=7).contains(b))
            .ok_or_else(|| format!("{part}: the bits are 4 to 7").into())
    };
    let mut parts = IntParts::default();
    for part in step.split('+') {
        match part {
            "routed" => parts.routed = true,
            "shared" => parts.shared = true,
            p if p.starts_with("mamba") => {
                parts.mamba = true;
                parts.mamba_bits = bits(p, "mamba")?;
            }
            p if p.starts_with("attention") => {
                parts.attention = true;
                parts.attention_bits = bits(p, "attention")?;
            }
            other => return Err(format!("unknown part {other}").into()),
        }
    }
    Ok(parts)
}

/// The difference of the negative log likelihood against the base on text `t` (mean, standard error of the mean), the mean KL(base || variant) and the share of positions with the same top token.
fn compare(base: &[f32], got: &[f32], ids: &[u32], vocab: usize) -> (f64, f64, f64, f64) {
    let (nb, nv) = (nll(base, ids, vocab), nll(got, ids, vocab));
    let diffs: Vec<f64> = nb.iter().zip(&nv).map(|(b, v)| v - b).collect();
    let n = diffs.len() as f64;
    let mean = diffs.iter().sum::<f64>() / n;
    let se = (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.).max(1.)).sqrt()
        / n.sqrt();
    let rows = ids.len() - 1;
    let (mut kl, mut same) = (0_f64, 0_usize);
    for r in 0..rows {
        let (pb, pv) = (
            &base[r * vocab..(r + 1) * vocab],
            &got[r * vocab..(r + 1) * vocab],
        );
        let (lb, lv) = (log_sum_exp(pb), log_sum_exp(pv));
        kl += pb
            .iter()
            .zip(pv)
            .map(|(&b, &v)| {
                let lpb = f64::from(b) - lb;
                lpb.exp() * (lpb - (f64::from(v) - lv))
            })
            .sum::<f64>();
        same += usize::from(argmax(pb) == argmax(pv));
    }
    (mean, se, kl / rows as f64, same as f64 / rows as f64)
}

/// PERF-231: what running pairs of adjacent layers on the same input costs in quality, on top of the integer stack of the base, against the BF16 model (see the file's text, item 4).
fn pair_quality(
    mut model: mesh_engine::nemotron::NemotronModel,
    texts: &[Vec<u32>],
    tokens: usize,
    vocab: usize,
    spec: &str,
) -> Result<()> {
    let texts: Vec<&[u32]> = texts.iter().map(|t| &t[..t.len().min(tokens)]).collect();
    let started = Instant::now();
    let mut base = Vec::new();
    for ids in &texts {
        model.reset();
        base.push(model.forward(ids, None)?);
    }
    println!(
        "BF16 model over {} texts in {:.0} s",
        texts.len(),
        started.elapsed().as_secs_f64()
    );
    let mut model = model.with_integer_stack(IntParts::BASE)?;
    let layers = model.config().pattern.len();
    let run = |model: &mut mesh_engine::nemotron::NemotronModel,
               label: &str,
               set: &[usize]|
     -> Result<f64> {
        let started = Instant::now();
        model.set_parallel_pairs(set)?;
        let mut worst = f64::NEG_INFINITY;
        for (t, ids) in texts.iter().enumerate() {
            model.reset();
            let got = model.forward(ids, None)?;
            let (mean, se, kl, same) = compare(&base[t], &got, ids, vocab);
            let verdict = if mean <= 0.03 && mean + 1.96 * se < 0.05 {
                "inside"
            } else {
                "OUTSIDE"
            };
            println!(
                "{label:<40} {t:>5} {mean:>+10.4} {se:>10.4} {kl:>12.5} {:>9.1}% {verdict:>9}",
                100. * same
            );
            record(format!(
                "{{\"pairs\":{{\"label\":\"{label}\",\"set\":{set:?},\"text\":{t},\"tokens\":{},\"mean_nats\":{mean:e},\"se\":{se:e},\"kl\":{kl:e},\"top_same\":{same:e},\"verdict\":\"{verdict}\"}}}}",
                ids.len()
            ));
            worst = worst.max(mean + 1.96 * se);
        }
        println!("  ({label}: {:.0} s)", started.elapsed().as_secs_f64());
        Ok(worst)
    };
    println!(
        "{:<40} {:>5} {:>10} {:>10} {:>12} {:>10} {:>9}",
        "integer stack + pairs", "text", "nats", "+-1 SE", "KL(base||v)", "top same", "verdict"
    );
    run(&mut model, "stack alone", &[])?;
    if spec == "screen" {
        // every adjacent pair on its own, then the cheapest ones together
        let mut cost: Vec<(usize, f64)> = Vec::new();
        for l in 0..layers - 1 {
            cost.push((l, run(&mut model, &format!("pair {l}"), &[l])?));
        }
        cost.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut chosen: Vec<usize> = Vec::new();
        for &(l, _) in &cost {
            if chosen.iter().all(|&c| c + 1 < l || l + 1 < c) {
                chosen.push(l);
                if chosen.len() > 14 {
                    break;
                }
                let mut set = chosen.clone();
                set.sort_unstable();
                run(&mut model, &format!("best {} together", chosen.len()), &set)?;
            }
        }
    } else {
        for set in spec.split(';') {
            let layers: Vec<usize> = set
                .split(',')
                .map(|x| x.trim().parse())
                .collect::<std::result::Result<_, _>>()?;
            run(&mut model, &format!("pairs {set}"), &layers)?;
        }
    }
    Ok(())
}

fn quality(
    model: mesh_engine::nemotron::NemotronModel,
    dir: &Path,
    threads: usize,
    texts: &[Vec<u32>],
    tokens: usize,
    vocab: usize,
    chains: &[String],
) -> Result<()> {
    // refuse a chain that does not parse before any hour of compute is spent
    for chain in chains {
        for step in chain.split(',') {
            parse_step(step)?;
        }
    }
    let texts: Vec<&[u32]> = texts.iter().map(|t| &t[..t.len().min(tokens)]).collect();
    let mut current = Some(model);
    let started = Instant::now();
    let mut base = Vec::new();
    for ids in &texts {
        let m = current.as_mut().ok_or("no model")?;
        m.reset();
        base.push(m.forward(ids, None)?);
    }
    println!(
        "BF16 model over {} texts in {:.0} s",
        texts.len(),
        started.elapsed().as_secs_f64()
    );
    println!(
        "{:<34} {:>5} {:>10} {:>10} {:>12} {:>10} {:>9}",
        "chain: step", "text", "nats", "+-1 SE", "KL(base||v)", "top same", "verdict"
    );
    for (c, chain) in chains.iter().enumerate() {
        if c > 0 {
            // the earlier model is dropped before the next is read: two would not fit in the node's memory
            drop(current.take());
            let (_, mut fresh) = load_nemotron_model(dir, |_| {})?;
            fresh.set_threads(threads);
            current = Some(fresh);
        }
        for step in chain.split(',') {
            let started = Instant::now();
            let mut m = current.take().ok_or("no model")?;
            m = m.with_integer_stack(parse_step(step)?)?;
            current = Some(m);
            let name = format!("{c}: {step}");
            for (t, ids) in texts.iter().enumerate() {
                let m = current.as_mut().ok_or("no model")?;
                m.reset();
                let got = m.forward(ids, None)?;
                let (nb, nv) = (nll(&base[t], ids, vocab), nll(&got, ids, vocab));
                let diffs: Vec<f64> = nb.iter().zip(&nv).map(|(b, v)| v - b).collect();
                let n = diffs.len() as f64;
                let mean = diffs.iter().sum::<f64>() / n;
                let se = (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.).max(1.))
                    .sqrt()
                    / n.sqrt();
                let rows = ids.len() - 1;
                let (mut kl, mut same) = (0_f64, 0_usize);
                for r in 0..rows {
                    let (pb, pv) = (
                        &base[t][r * vocab..(r + 1) * vocab],
                        &got[r * vocab..(r + 1) * vocab],
                    );
                    let (lb, lv) = (log_sum_exp(pb), log_sum_exp(pv));
                    kl += pb
                        .iter()
                        .zip(pv)
                        .map(|(&b, &v)| {
                            let lpb = f64::from(b) - lb;
                            lpb.exp() * (lpb - (f64::from(v) - lv))
                        })
                        .sum::<f64>();
                    same += usize::from(argmax(pb) == argmax(pv));
                }
                let (kl, same) = (kl / rows as f64, same as f64 / rows as f64);
                let verdict = if mean <= 0.03 && mean + 1.96 * se < 0.05 {
                    "inside"
                } else {
                    "OUTSIDE"
                };
                println!(
                    "{name:<34} {t:>5} {mean:>+10.4} {se:>10.4} {kl:>12.5} {:>9.1}% {verdict:>9}",
                    100. * same
                );
                record(format!(
                    "{{\"quality\":{{\"variant\":\"{name}\",\"chain\":{c},\"step\":\"{step}\",\"text\":{t},\"tokens\":{},\"mean_nats\":{mean:e},\"se\":{se:e},\"kl\":{kl:e},\"top_same\":{same:e},\"verdict\":\"{verdict}\"}}}}",
                    ids.len()
                ));
            }
            println!("  ({name}: {:.0} s)", started.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
