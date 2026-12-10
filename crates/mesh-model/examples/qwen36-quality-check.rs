//! The QUALITY of Qwen3.6's shortcuts on the real weights (ADR 0103, step 6): a ring of sixteen nodes run as THREADS of one process over channels, exactly the arithmetic of the 16-node ring (every layer's partials summed
//! over the nodes, the running sum rounded to the wire's format before every swap), once EXACT (BF16 shares, 4-byte wire: the reference) and once for every variant asked (the integer kernel's parts, the further 7-bit
//! parts, the wire, the exchange in groups of four, the BF16 attention cache), on the same texts.
//!
//! `cargo run --release -p mesh-model --example qwen36-quality-check -- CHECKPOINT_DIR --texts TEXTS.safetensors [--nodes 16] [--tokens N] [--threads N] [--variant NAME=INT/MORE/WIRE[/r4][/cache-bf16|/cache-int8][/split-N][/skip-S][/draft-K]]... [--out FILE]`
//!
//! INT: `none`, `base` or the mask of `IntParts::from_mask` (1 experts, 2 linear attention, 4 shared expert, 8 full attention), with `@B` for the mixers' bits (4 to 7; 6 unless told); MORE: `none`, `all` or
//! `head+router+down`; WIRE: `f32`, `f16`, `q8`, or a block format of 4 or 5 bits that nothing sends, emulated here only (`fp4-bN`, `fp5-bN`, `int4-bN`, N values a scale: `mesh_engine::fine`); `/r4`: every sum in groups of four (as `--radix 4` sums a decoding token's; a longer message the node program sends by the butterfly); `/shares`: every sum scattered (each node adds its own share and hands it round, rounded once more in 8 bits: how several users' rows are summed with `set_scatter_together`; PERF-322; with a wire that packs); `/cache-bf16` or `/cache-int8`: the full attention's keys and values in BF16 or in 8-bit integers (PERF-270); `/split-N`: the full attention's positions split among the nodes of a key/value head from N positions on (PERF-268; 0: from the start); `/skip-S` (with a split): each head may leave out its smallest weights on a node's positions, together at most the share S of its weight there (PERF-270), and the line over all texts says what was kept and what share of the positions' values was read. Without `--variant`: the 8-bit wire alone, the integer kernel alone, and everything the node program has on by default. The texts are `text.0`, `text.1`, ... as I32
//! token lists.
//!
//! `/draft-K` (1 to 8; PERF-281) also measures how often the model's own DRAFT HEAD (`mtp.*`) is right: for every text the variant's ring reads the first 256 tokens (all but one of a shorter text), writes 128 tokens greedily,
//! and before each one the head drafts the K tokens that follow it; a line a text and one over all say how many drafts in a row were right and the tokens a verification would give with 1 to K drafts (the leading right
//! ones and one more). When any variant drafts, the exact ring drafts too, as the reference.
//!
//! For each variant and text, against the exact ring on the same positions: the mean difference of the negative log likelihood of the next token in nats (paired, so its standard error is the shortcut's own), the mean
//! KL(exact || variant), the share of positions with the same top token; then the same over all the texts together, with the verdict of the project's rule (ADR 0097: at most +0.03 nats, the 95% interval's upper end
//! under +0.05). The exact ring's own negative log likelihood is printed too: on real text a faithful model's is a few nats at most, a broken one's about ln(vocabulary), 12.4. Every line is also printed as JSON after
//! `RESULT `; `--out FILE` writes them as a JSON array after every line.
//!
//! Memory: one ring of sixteen shares at a time (about 70 GB in BF16; each node keeps only its rows of the embedding table) and the exact logits of every text (positions x vocabulary x 4 bytes): a node of 128 GiB.
//! The integer variants leave the memory in far more separate areas than Linux's default limit of a process (`vm.max_map_count`, 65,530) allows: at the real widths raise it first (the cloud job does; a first run without
//! it failed with "Out of memory" while the memory was free).
use mesh_engine::allreduce::Wire;
use mesh_engine::fine::Fine;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::{ChannelLinks, channel_links};
use mesh_engine::qwen36::Qwen36MtpWeights;
use mesh_engine::qwen36::ring::{Qwen36Node, forward_in_threads, forward_in_threads_with};
use mesh_engine::qwen36::{AttentionTally, CacheKind};
use mesh_model::nemotron::SafetensorsDir;
use mesh_model::qwen36::{load_qwen36_mtp, load_qwen36_nodes_with};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Clone)]
struct Variant {
    name: String,
    parts: Option<IntParts>,
    /// head, router, down at 7 bits.
    more: (bool, bool, bool),
    wire: Wire,
    radix: usize,
    /// Every sum scattered (`/shares`).
    shares: bool,
    cache: CacheKind,
    /// The context from which the attention's positions are split among the nodes of a key/value head.
    split_from: Option<usize>,
    /// The share of a head's weight a split attention may leave out (0: nothing).
    leave_out: f32,
    /// The tokens the draft head drafts before every one written (0: the head is not measured).
    draft: usize,
}

/// The tokens of a text read before the writing, and the tokens written, when the draft head is measured.
const DRAFT_PROMPT: usize = 256;
const DRAFT_WRITTEN: usize = 128;

fn parse_parts(value: &str) -> Result<Option<IntParts>> {
    let (mask, bits) = match value.split_once('@') {
        Some((mask, bits)) => (mask, bits.parse::<u8>()?),
        None => (value, 6),
    };
    if !(4..=7).contains(&bits) {
        return Err("the mixers' bits are 4 to 7".into());
    }
    let parts = match mask {
        "none" => return Ok(None),
        "base" => IntParts::BASE,
        mask => IntParts::from_mask(mask.parse()?),
    };
    Ok(Some(parts.with_mamba_bits(bits).with_attention_bits(bits)))
}

fn parse_more(value: &str) -> Result<(bool, bool, bool)> {
    let mut more = (false, false, false);
    for part in value.split('+') {
        match part {
            "none" => {}
            "all" => more = (true, true, true),
            "head" => more.0 = true,
            "router" => more.1 = true,
            "down" => more.2 = true,
            other => {
                return Err(format!(
                    "the further parts are head, router, down, all or none, not {other}"
                )
                .into());
            }
        }
    }
    Ok(more)
}

fn parse_wire(value: &str) -> Result<Wire> {
    match value {
        "f32" => Ok(Wire::F32),
        "f16" => Ok(Wire::F16),
        "q8" => Ok(Wire::Q8),
        other => Fine::parse(other).map(Wire::Fine).ok_or_else(|| {
            format!("the wire is f32, f16, q8, fp4-bN, fp5-bN or int4-bN, not {other}").into()
        }),
    }
}

fn parse_variant(value: &str) -> Result<Variant> {
    let (name, rest) = value
        .split_once('=')
        .ok_or("--variant is NAME=INT/MORE/WIRE")?;
    let mut parts = rest.split('/');
    let (Some(int), Some(more), Some(wire)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(
            "--variant is NAME=INT/MORE/WIRE[/r4][/cache-bf16|/cache-int8][/split-N][/skip-S]"
                .into(),
        );
    };
    let (mut radix, mut cache, mut split_from, mut leave_out, mut draft, mut shares) =
        (2, CacheKind::F32, None, 0_f32, 0, false);
    for option in parts {
        match option {
            "r4" => radix = 4,
            "shares" => shares = true,
            "cache-bf16" => cache = CacheKind::Bf16,
            "cache-int8" => cache = CacheKind::Int8,
            other => {
                if let Some(drafts) = other
                    .strip_prefix("draft-")
                    .and_then(|n| n.parse().ok())
                    .filter(|n| (1..=8).contains(n))
                {
                    draft = drafts;
                } else if let Some(from) = other.strip_prefix("split-").and_then(|n| n.parse().ok())
                {
                    split_from = Some(from);
                } else if let Some(share) = other
                    .strip_prefix("skip-")
                    .and_then(|s| s.parse::<f32>().ok())
                    .filter(|s| (0. ..1.).contains(s))
                {
                    leave_out = share;
                } else {
                    return Err(format!("after the wire a variant takes r4, shares, cache-bf16, cache-int8, split-N, skip-S and draft-K, not {other}").into());
                }
            }
        }
    }
    if leave_out > 0. && split_from.is_none() {
        return Err("skip-S needs split-N".into());
    }
    Ok(Variant {
        name: name.to_string(),
        parts: parse_parts(int)?,
        more: parse_more(more)?,
        wire: parse_wire(wire)?,
        radix,
        shares,
        cache,
        split_from,
        leave_out,
        draft,
    })
}

struct Args {
    checkpoint: PathBuf,
    texts: PathBuf,
    nodes: usize,
    tokens: usize,
    threads: usize,
    variants: Vec<Variant>,
    out: Option<PathBuf>,
}

fn args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let checkpoint = PathBuf::from(it.next().ok_or("usage: qwen36-quality-check CHECKPOINT_DIR --texts TEXTS.safetensors [--nodes 16] [--tokens N] [--threads N] [--variant NAME=INT/MORE/WIRE]... [--out FILE]")?);
    let (mut texts, mut nodes, mut tokens, mut threads, mut variants, mut out) =
        (None, 16_usize, 384_usize, 1_usize, Vec::new(), None);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--texts" => texts = Some(PathBuf::from(value)),
            "--nodes" => nodes = value.parse()?,
            "--tokens" => tokens = value.parse()?,
            "--threads" => threads = value.parse()?,
            "--variant" => variants.push(parse_variant(&value)?),
            "--out" => out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    if variants.is_empty() {
        for v in [
            "wire-q8=none/none/q8",
            "integers=base/all/f32",
            "program-default=base/all/q8",
        ] {
            variants.push(parse_variant(v)?);
        }
    }
    if !nodes.is_power_of_two() || tokens < 2 {
        return Err(
            "the ring is a power-of-two number of nodes and a text has at least two tokens".into(),
        );
    }
    Ok(Args {
        checkpoint,
        texts: texts.ok_or("--texts is needed")?,
        nodes,
        tokens,
        threads,
        variants,
        out,
    })
}

fn read_texts(path: &Path, tokens: usize) -> Result<Vec<Vec<u32>>> {
    let file = SafetensorsDir::open_file(path)?;
    let mut texts = Vec::new();
    while file.contains(&format!("text.{}", texts.len())) {
        let mut ids: Vec<u32> = file
            .i32s(&format!("text.{}", texts.len()))?
            .iter()
            .map(|&i| u32::try_from(i).map_err(|_| "a negative token id"))
            .collect::<std::result::Result<_, _>>()?;
        ids.truncate(tokens);
        if ids.len() < 2 {
            return Err("a text of fewer than two tokens".into());
        }
        texts.push(ids);
    }
    if texts.is_empty() {
        return Err("the texts file has no text.0".into());
    }
    Ok(texts)
}

/// The ring of a variant (`None`: exact), built from the checkpoint, with the draft head when `head` is given.
fn ring(
    a: &Args,
    variant: Option<&Variant>,
    head: Option<&Qwen36MtpWeights>,
) -> Result<Vec<Qwen36Node>> {
    let started = Instant::now();
    let split = variant.and_then(|v| v.split_from);
    let nodes = load_qwen36_nodes_with(
        &a.checkpoint,
        a.nodes,
        &(0..a.nodes).collect::<Vec<_>>(),
        split.is_some(),
    )?;
    // each node's conversion on a thread of its own
    let nodes = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .into_iter()
            .map(|node| {
                scope.spawn(move || -> mesh_engine::Result<Qwen36Node> {
                    let mut node = node.split_embedding();
                    // before the integer kernels, which then take the head too
                    if let Some(head) = head {
                        node.add_draft_head(head)?;
                    }
                    if let Some(v) = variant {
                        if let Some(parts) = v.parts {
                            node = node.with_integer_stack(parts)?;
                        }
                        if v.more != (false, false, false) {
                            node = node.with_more_integers(v.more.0, v.more.1, v.more.2)?;
                        }
                        node.set_cache_kind(v.cache)?;
                        if let Some(from) = v.split_from {
                            node.set_attention_split_from(from)?;
                            node.set_attention_skip(v.leave_out)?;
                        }
                    }
                    node.set_threads(a.threads);
                    Ok(node)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node could not be converted"))
            .collect::<mesh_engine::Result<Vec<_>>>()
    })?;
    eprintln!(
        "a ring of {} built in {:.0} s",
        a.nodes,
        started.elapsed().as_secs_f64()
    );
    Ok(nodes)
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
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

/// Per position that has a next token: its negative log likelihood, nats.
fn nll(logits: &[f32], ids: &[u32], vocab: usize) -> Vec<f64> {
    (0..ids.len() - 1)
        .map(|r| {
            log_sum_exp(&logits[r * vocab..(r + 1) * vocab])
                - f64::from(logits[r * vocab + ids[r + 1] as usize])
        })
        .collect()
}

/// Per position: KL(exact || variant) and whether the top token is the same.
fn distances(exact: &[f32], got: &[f32], rows: usize, vocab: usize) -> Vec<(f64, bool)> {
    (0..rows)
        .map(|r| {
            let (p, q) = (
                &exact[r * vocab..(r + 1) * vocab],
                &got[r * vocab..(r + 1) * vocab],
            );
            let (lp, lq) = (log_sum_exp(p), log_sum_exp(q));
            let kl = p
                .iter()
                .zip(q)
                .map(|(&p, &q)| {
                    (f64::from(p) - lp).exp() * ((f64::from(p) - lp) - (f64::from(q) - lq))
                })
                .sum::<f64>();
            (kl, argmax(p) == argmax(q))
        })
        .collect()
}

/// Every node of the ring runs `f` at once, over channels, sums of `radix`; node 0's answer.
fn together<T: Send>(
    nodes: &mut [Qwen36Node],
    (radix, shares): (usize, bool),
    f: impl Fn(&mut Qwen36Node, &mut ChannelLinks) -> mesh_engine::Result<T> + Sync,
) -> Result<T> {
    let n = nodes.len();
    let f = &f;
    let mut got = std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter_mut()
            .zip(channel_links(n))
            .map(|(node, mut link)| {
                link.set_radix(radix);
                link.set_scatter(shares);
                scope.spawn(move || f(node, &mut link))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a node of the ring panicked"))
            .collect::<mesh_engine::Result<Vec<_>>>()
    })?;
    Ok(got.swap_remove(0))
}

/// The ring reads `prompt` and writes `written` tokens greedily, and before every one the draft head drafts the `k` tokens after it. Gives, for each written token, how many of its drafts in a row were what the ring
/// then wrote (as far as it wrote).
fn drafted(
    nodes: &mut [Qwen36Node],
    prompt: &[u32],
    written: usize,
    k: usize,
    wire: Wire,
    ways: (usize, bool),
) -> Result<Vec<usize>> {
    nodes.iter_mut().for_each(Qwen36Node::reset);
    let (tokens, drafts) = together(nodes, ways, |node, link| {
        let h = node.config().hidden;
        let rows = node.hidden_after(prompt, link, wire)?;
        // the head's keys and values of every position whose next token is known
        if prompt.len() > 1 {
            node.draft_rows(&prompt[1..], &rows[..(prompt.len() - 1) * h], link, wire)?;
        }
        let mut hidden = rows[(prompt.len() - 1) * h..].to_vec();
        let mut token = node.token_of(&hidden, link)?;
        let (mut tokens, mut drafts) = (vec![token], Vec::with_capacity(written));
        for _ in 0..written {
            // this position's row is real and stays; the ones after it are drafts and are forgotten
            let kept = node.draft_positions() + 1;
            let mut state = node.draft_rows(&[token], &hidden, link, wire)?;
            let mut these = vec![node.token_of(&state, link)?];
            while these.len() < k {
                state = node.draft_rows(&[these[these.len() - 1]], &state, link, wire)?;
                these.push(node.token_of(&state, link)?);
            }
            node.draft_back(kept)?;
            drafts.push(these);
            hidden = node.hidden_after(&[token], link, wire)?;
            token = node.token_of(&hidden, link)?;
            tokens.push(token);
        }
        Ok((tokens, drafts))
    })?;
    // drafts[i] follow tokens[i]
    Ok(drafts
        .iter()
        .enumerate()
        .map(|(i, these)| {
            these
                .iter()
                .zip(&tokens[i + 1..])
                .take_while(|(a, b)| a == b)
                .count()
        })
        .collect())
}

/// The tokens a verification of `k` drafts gives on average: from each token where one starts, the leading right drafts (at most `k`) and one more; the next starts after them.
fn per_verification(right: &[usize], k: usize) -> (usize, usize) {
    let (mut at, mut verifications, mut tokens) = (0, 0, 0);
    while at < right.len() {
        let got = right[at].min(k) + 1;
        verifications += 1;
        tokens += got;
        at += got;
    }
    (tokens, verifications)
}

/// The draft head on every text with the ring as it is: a line a text and one over all.
#[allow(clippy::too_many_arguments)]
fn draft_lines(
    nodes: &mut [Qwen36Node],
    name: &str,
    texts: &[Vec<u32>],
    k: usize,
    wire: Wire,
    ways: (usize, bool),
    out: &Option<PathBuf>,
    records: &mut Vec<String>,
) -> Result<()> {
    let (mut in_a_row, mut verified, mut positions) = (vec![0_usize; k + 1], vec![(0, 0); k], 0);
    for (t, ids) in texts.iter().enumerate() {
        let began = Instant::now();
        let prompt = &ids[..DRAFT_PROMPT.min(ids.len() - 1)];
        let right = drafted(nodes, prompt, DRAFT_WRITTEN, k, wire, ways)?;
        let first = right.iter().filter(|&&r| r >= 1).count();
        for &r in &right {
            in_a_row[r.min(k)] += 1;
        }
        for (drafts, sum) in verified.iter_mut().enumerate() {
            let (tokens, verifications) = per_verification(&right, drafts + 1);
            *sum = (sum.0 + tokens, sum.1 + verifications);
        }
        positions += right.len();
        record(
            out,
            records,
            format!(
                "{{\"draft\":{{\"variant\":\"{name}\",\"text\":{t},\"written\":{},\"first_right\":{:e},\"seconds\":{:.0}}}}}",
                right.len(),
                first as f64 / right.len() as f64,
                began.elapsed().as_secs_f64()
            ),
        )?;
    }
    let each: Vec<String> = verified
        .iter()
        .enumerate()
        .map(|(d, &(tokens, verifications))| {
            format!(
                "\"{}\":{:e}",
                d + 1,
                tokens as f64 / verifications.max(1) as f64
            )
        })
        .collect();
    // how many of the positions had exactly 0, 1, ..., k (or more) drafts right in a row
    let rows: Vec<String> = in_a_row.iter().map(usize::to_string).collect();
    record(
        out,
        records,
        format!(
            "{{\"draft_all\":{{\"variant\":\"{name}\",\"drafts\":{k},\"written\":{positions},\"right_in_a_row\":[{}],\"tokens_a_verification\":{{{}}}}}}}",
            rows.join(","),
            each.join(",")
        ),
    )
}

/// Mean and standard error of the mean.
fn mean_se(values: &[f64]) -> (f64, f64) {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let se = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.).max(1.)).sqrt()
        / n.sqrt();
    (mean, se)
}

fn record(out: &Option<PathBuf>, all: &mut Vec<String>, json: String) -> Result<()> {
    println!("RESULT {json}");
    all.push(json);
    if let Some(path) = out {
        std::fs::write(path, format!("[{}]", all.join(",")))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let a = args()?;
    let texts = read_texts(&a.texts, a.tokens)?;
    let mut records = Vec::new();
    // the head is read once; the exact ring drafts too when any variant does
    let drafts = a.variants.iter().map(|v| v.draft).max().unwrap_or(0);
    let head = if drafts > 0 {
        Some(load_qwen36_mtp(&a.checkpoint)?.ok_or("the checkpoint has no draft head (mtp.*)")?)
    } else {
        None
    };
    let mut nodes = ring(&a, None, head.as_ref())?;
    let vocab = nodes[0].config().vocab;
    if texts.iter().flatten().any(|&t| t as usize >= vocab) {
        return Err("a text has a token beyond the vocabulary".into());
    }
    let mut exact = Vec::with_capacity(texts.len());
    for (t, ids) in texts.iter().enumerate() {
        let began = Instant::now();
        nodes.iter_mut().for_each(Qwen36Node::reset);
        let logits = forward_in_threads(&mut nodes, ids, Wire::F32)?;
        let own = nll(&logits, ids, vocab);
        let (mean, _) = mean_se(&own);
        record(
            &a.out,
            &mut records,
            format!(
                "{{\"exact\":{{\"text\":{t},\"tokens\":{},\"nll\":{mean:e},\"seconds\":{:.0}}}}}",
                ids.len(),
                began.elapsed().as_secs_f64()
            ),
        )?;
        exact.push((logits, own));
    }
    if drafts > 0 {
        draft_lines(
            &mut nodes,
            "exact",
            &texts,
            drafts,
            Wire::F32,
            (2, false),
            &a.out,
            &mut records,
        )?;
    }
    drop(nodes);
    for v in &a.variants {
        let mut nodes = ring(&a, Some(v), if v.draft > 0 { head.as_ref() } else { None })?;
        let (mut diffs, mut kls, mut same, mut positions) = (Vec::new(), 0_f64, 0_usize, 0_usize);
        let mut left = AttentionTally::default();
        for (t, (ids, (base, own))) in texts.iter().zip(&exact).enumerate() {
            let began = Instant::now();
            nodes.iter_mut().for_each(Qwen36Node::reset);
            let logits = forward_in_threads_with(&mut nodes, ids, v.wire, v.radix, v.shares)?;
            nodes
                .iter()
                .for_each(|node| left.add(&node.attention_tally()));
            let these: Vec<f64> = nll(&logits, ids, vocab)
                .iter()
                .zip(own)
                .map(|(got, base)| got - base)
                .collect();
            let far = distances(base, &logits, ids.len() - 1, vocab);
            let (mean, se) = mean_se(&these);
            let kl = far.iter().map(|f| f.0).sum::<f64>() / far.len() as f64;
            let top = far.iter().filter(|f| f.1).count();
            record(
                &a.out,
                &mut records,
                format!(
                    "{{\"text\":{{\"variant\":\"{}\",\"text\":{t},\"tokens\":{},\"mean_nats\":{mean:e},\"se\":{se:e},\"kl\":{kl:e},\"top_same\":{:e},\"seconds\":{:.0}}}}}",
                    v.name,
                    ids.len(),
                    top as f64 / far.len() as f64,
                    began.elapsed().as_secs_f64()
                ),
            )?;
            kls += kl * far.len() as f64;
            same += top;
            positions += far.len();
            diffs.extend(these);
        }
        let (mean, se) = mean_se(&diffs);
        let verdict = if mean <= 0.03 && mean + 1.96 * se < 0.05 {
            "inside"
        } else {
            "OUTSIDE"
        };
        // what a split attention left out, over every node's layers and every text
        let kept = if left.weights > 0 {
            format!(
                ",\"weights_kept\":{:e},\"values_read\":{:e}",
                left.kept as f64 / left.weights as f64,
                left.read as f64 / left.groups.max(1) as f64
            )
        } else {
            String::new()
        };
        record(
            &a.out,
            &mut records,
            format!(
                "{{\"all\":{{\"variant\":\"{}\",\"positions\":{positions},\"mean_nats\":{mean:e},\"se\":{se:e},\"kl\":{:e},\"top_same\":{:e},\"rule\":\"{verdict}\"{kept}}}}}",
                v.name,
                kls / positions as f64,
                same as f64 / positions as f64
            ),
        )?;
        if v.draft > 0 {
            draft_lines(
                &mut nodes,
                &v.name,
                &texts,
                v.draft,
                v.wire,
                (v.radix, v.shares),
                &a.out,
                &mut records,
            )?;
        }
    }
    Ok(())
}
