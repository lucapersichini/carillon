//! The quality of the ring's WIRE on the real model (2026-11-26): the 16 bundles of the product (the integer stack of the base, each node's sixteenth of every layer) run as THREADS of one process over channels, exactly the
//! arithmetic of the 16-node ring (every layer's partials summed over the nodes by the butterfly, the running sum rounded to the wire's format before every swap), once on the 4-byte wire (the reference: the same ring with no
//! rounding of the messages), once on the FP16 wire (the ring's default, ADR 0101: its check on the real Nemotron was still to do), once on the 8-bit wire (`Wire::Q8`: a byte a value and an FP16 scale every 64 values) and, when asked, on the same blocks with 31 and 7 levels (`q6`, `q4`).
//!
//! `cargo run --release -p mesh-model --example nemotron-wire-check -- BUNDLES_DIR [--nodes 16] [--texts TEXTS.safetensors] [--tokens N] [--wires f32,f16,q8,q6,q4] [--threads DENSE,EXPERTS] [--int base|none] [--out FILE]`
//!
//! `BUNDLES_DIR` holds `node-NN-of-16.bundle` (the files `nemotron-ring-bundle` writes: BF16 shares; each node is taken to the integer stack of the base, the product, after it is read, unless `--int none`: the first cloud run of
//! 2026-11-25 forgot it and measured the wires on the BF16 shares). The texts are the pairs kit's (`text.0`, `text.1`, ... as I32 token lists). The first wire of `--wires` is the base (it must be `f32`).
//! For each text and each other wire, against the base on the same tokens: the mean difference of the negative log likelihood of the next token in nats (a PAIRED difference: the same positions, so its standard error is the
//! error of the wire's rounding alone), its standard error, the mean KL(base || wire) and the share of positions where the top token is the same. What the wire adds to the integer stack is this difference; the stack's own
//! cost against the BF16 model (`nemotron-check --pairs`, PERF-235: +0.0025 and +0.0163 on the Nano) comes on top of it, and the quality rule of ADR 0097 (at most +0.03 in all, the interval's upper end under +0.05) is for the
//! sum. Every line is also printed as a JSON object after `RESULT `, and with `--out FILE` written as a JSON array after every line.
//!
//! Memory: the 16 bundles are in memory at once (74.6 GB for the Nano's) and a pass keeps the logits of every row of two wires (rows x vocabulary x 4 bytes each): a node of 128 GiB.
use mesh_engine::allreduce::Wire;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::{RingNode, forward_in_threads};
use mesh_model::nemotron::{SafetensorsDir, load_ring_bundle};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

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

/// Negative log likelihood of the token that follows each position (`ids[r + 1]` after row `r`), nats.
fn nll(logits: &[f32], ids: &[u32], vocab: usize) -> Vec<f64> {
    (0..ids.len() - 1)
        .map(|r| {
            let row = &logits[r * vocab..(r + 1) * vocab];
            log_sum_exp(row) - f64::from(row[ids[r + 1] as usize])
        })
        .collect()
}

/// The paired difference of the negative log likelihood against the base (mean, standard error of the mean), the mean KL(base || variant) and the share of positions with the same top token.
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

fn parse_wire(name: &str) -> Result<Wire> {
    match name {
        "f32" => Ok(Wire::F32),
        "f16" => Ok(Wire::F16),
        "q8" => Ok(Wire::Q8),
        "q6" => Ok(Wire::Q6),
        "q4" => Ok(Wire::Q4),
        other => Err(format!("the wire is f32, f16, q8, q6 or q4, not {other}").into()),
    }
}

struct Args {
    bundles: PathBuf,
    nodes: usize,
    texts: PathBuf,
    tokens: usize,
    wires: Vec<(String, Wire)>,
    threads: (usize, usize),
    integer: bool,
}

fn args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let bundles = PathBuf::from(it.next().ok_or("usage: nemotron-wire-check BUNDLES_DIR --texts TEXTS.safetensors [--nodes 16] [--tokens N] [--wires f32,f16,q8,q6,q4] [--threads D,E] [--out FILE]")?);
    let (mut nodes, mut texts, mut tokens, mut threads, mut integer) =
        (16_usize, None, 256_usize, (1_usize, 1_usize), true);
    let mut wires = vec!["f32".to_string(), "f16".to_string(), "q8".to_string()];
    while let Some(flag) = it.next() {
        let value = it.next().ok_or("a flag needs a value")?;
        match flag.as_str() {
            "--nodes" => nodes = value.parse()?,
            "--texts" => texts = Some(PathBuf::from(value)),
            "--tokens" => tokens = value.parse()?,
            "--wires" => wires = value.split(',').map(str::to_string).collect(),
            "--threads" => {
                let (d, e) = value.split_once(',').ok_or("--threads is DENSE,EXPERTS")?;
                threads = (d.parse()?, e.parse()?);
            }
            "--int" => {
                integer = match value.as_str() {
                    "base" => true,
                    "none" => false,
                    other => return Err(format!("--int is base or none, not {other}").into()),
                };
            }
            "--out" => {
                let _ = OUT.set(PathBuf::from(value));
            }
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let wires = wires
        .into_iter()
        .map(|w| parse_wire(&w).map(|p| (w, p)))
        .collect::<Result<Vec<_>>>()?;
    if wires.first().map(|w| w.1) != Some(Wire::F32) || wires.len() < 2 {
        return Err("--wires starts with f32 (the base) and names at least one more".into());
    }
    if !nodes.is_power_of_two() || nodes == 0 {
        return Err("the ring is a power-of-two number of nodes".into());
    }
    Ok(Args {
        bundles,
        nodes,
        texts: texts.ok_or("--texts is needed")?,
        tokens,
        wires,
        threads,
        integer,
    })
}

fn main() -> Result<()> {
    let a = args()?;
    let started = Instant::now();
    let mut nodes: Vec<RingNode> = Vec::with_capacity(a.nodes);
    for i in 0..a.nodes {
        let path = a
            .bundles
            .join(format!("node-{i:02}-of-{:02}.bundle", a.nodes));
        let (_, node) = load_ring_bundle(&path)?;
        if node.me() != i || node.nodes() != a.nodes {
            return Err(format!(
                "{} is node {} of {}, not node {i} of {}",
                path.display(),
                node.me(),
                node.nodes(),
                a.nodes
            )
            .into());
        }
        let mut node = if a.integer {
            node.with_integer_stack(IntParts::BASE)?
        } else {
            node
        };
        node.set_threads(a.threads.0, a.threads.1);
        nodes.push(node);
        if i % 4 == 3 {
            eprintln!(
                "bundle {} read, {:.0} s",
                i + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }
    let (cfg, parts) = (nodes[0].config().clone(), nodes[0].integer_parts());
    println!(
        "{} nodes read in {:.0} s: {} layers, hidden {}, vocabulary {}, integer stack {parts:?}",
        a.nodes,
        started.elapsed().as_secs_f64(),
        cfg.pattern.len(),
        cfg.hidden,
        cfg.vocab
    );
    let texts = read_texts(&a.texts)?;
    println!(
        "{:<8} {:>5} {:>10} {:>10} {:>12} {:>10} {:>9}",
        "wire", "text", "nats", "+-1 SE", "KL(f32||w)", "top same", "on its own"
    );
    for (t, text) in texts.iter().enumerate() {
        let ids = &text[..text.len().min(a.tokens)];
        let mut base: Vec<f32> = Vec::new();
        for (name, wire) in &a.wires {
            let began = Instant::now();
            for node in nodes.iter_mut() {
                node.reset();
            }
            let logits = forward_in_threads(&mut nodes, ids, *wire)?;
            let seconds = began.elapsed().as_secs_f64();
            if *wire == Wire::F32 {
                println!(
                    "{name:<8} {t:>5} (the base, {} positions, {seconds:.0} s)",
                    ids.len()
                );
                base = logits;
                continue;
            }
            let (mean, se, kl, same) = compare(&base, &logits, ids, cfg.vocab);
            let verdict = if mean <= 0.03 && mean + 1.96 * se < 0.05 {
                "inside"
            } else {
                "OUTSIDE"
            };
            println!(
                "{name:<8} {t:>5} {mean:>+10.4} {se:>10.4} {kl:>12.5} {:>9.1}% {verdict:>9}   ({seconds:.0} s)",
                100. * same
            );
            record(format!(
                "{{\"wire\":{{\"wire\":\"{name}\",\"text\":{t},\"tokens\":{},\"mean_nats\":{mean:e},\"se\":{se:e},\"kl\":{kl:e},\"top_same\":{same:e},\"on_its_own\":\"{verdict}\"}}}}",
                ids.len()
            ));
        }
    }
    println!("done in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}
