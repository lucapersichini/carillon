//! How often the draft layer of Nemotron 3.5 Lightning (its MTP) guesses the model's own next tokens: `cargo run --release -p mesh-model --example nemotron-mtp-acceptance -- MODEL_DIR PROMPTS.json [--depth 4] [--threads 4] [--int base] [--out result.json]`.
//! PROMPTS.json is a list of `{"name", "prompt": [token ids], "tokens": N}`, or `{"name", "text": "...", "prompt_tokens": P, "tokens": N}` (the text goes through the checkpoint's own `tokenizer.json`, cut to its first P tokens). For each prompt the model continues greedily by N tokens (the continuation is the truth); the whole sequence goes through the trunk once, keeping the final hidden state of every
//! position; the draft layer then runs along it as it would in a generation: at position `t` it takes the next token (`ids[t + 1]`) and the hidden state of `t` and drafts the token after it; a chain of `depth` drafts takes each draft and the
//! draft layer's own output as the next input (the chain's rows are not kept in the layer's cache). A draft is right when it equals the model's own token at that place; the chain is accepted as far as every draft before it is right.
//! The result per prompt and over all: the number of positions where the first draft is right, where the first two are, and so on, the conditional chance of each depth, and the mean number of tokens a verification step would give (1 + the accepted drafts).
use mesh_model::nemotron::load_nemotron_model;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

/// The ids of a prompt: its `prompt` list, or its `text` through the checkpoint's `tokenizer.json` (verified by the cloud kit's own download check) cut to `prompt_tokens`.
fn prompt_ids(
    dir: &Path,
    item: &serde_json::Value,
    tokenizer: &mut Option<Tokenizer>,
    vocab: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error + Send + Sync>> {
    let ids: Vec<u32> = if let Some(list) = item["prompt"].as_array() {
        list.iter()
            .filter_map(|v| v.as_u64().map(|v| v as u32))
            .collect()
    } else {
        let text = item["text"]
            .as_str()
            .ok_or("a prompt needs ids (`prompt`) or `text`")?;
        if tokenizer.is_none() {
            // (the library's own TextTokenizer refuses sources above 16 MiB; the tokenizer.json of the Nemotron models is 17 MB)
            *tokenizer = Some(Tokenizer::from_file(dir.join("tokenizer.json"))?);
        }
        let mut ids = tokenizer
            .as_ref()
            .ok_or("no tokenizer")?
            .encode(text, true)?
            .get_ids()
            .to_vec();
        if let Some(cut) = item["prompt_tokens"].as_u64() {
            if ids.len() < cut as usize {
                return Err(format!("the text has {} tokens, {cut} asked", ids.len()).into());
            }
            ids.truncate(cut as usize);
        }
        ids
    };
    if ids.is_empty() || ids.iter().any(|&i| i as usize >= vocab) {
        return Err("a prompt is empty or has an id outside the vocabulary".into());
    }
    Ok(ids)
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

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let prompts_file = args.next().ok_or("PROMPTS.json")?;
    let (mut depth, mut threads, mut int, mut out) = (4_usize, 4_usize, false, None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--depth" => depth = value.parse()?,
            "--threads" => threads = value.parse()?,
            "--int" => int = value == "base",
            "--out" => out = Some(PathBuf::from(value)),
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let prompts: serde_json::Value = serde_json::from_slice(&std::fs::read(&prompts_file)?)?;
    // the prompts' ids come first, before the long read of the model: a bad prompt or tokenizer costs seconds, not the load
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let vocab = config["vocab_size"]
        .as_u64()
        .ok_or("config.json has no vocab_size")? as usize;
    let mut tokenizer = None;
    let mut resolved = Vec::new();
    for item in prompts.as_array().ok_or("the prompts are a JSON list")? {
        let name = item["name"]
            .as_str()
            .ok_or("a prompt needs a name")?
            .to_string();
        let ids = prompt_ids(&dir, item, &mut tokenizer, vocab)?;
        let tokens = item["tokens"].as_u64().ok_or("a prompt needs tokens")? as usize;
        println!("prompt {name}: {} tokens, {tokens} to continue", ids.len());
        resolved.push((name, ids, tokens));
    }
    let t0 = Instant::now();
    let (cfg, mut model) = load_nemotron_model(&dir, |i| {
        if i % 10 == 9 {
            println!("layer {} read, {:.0} s", i + 1, t0.elapsed().as_secs_f64());
        }
    })?;
    if !model.has_mtp() {
        return Err("this checkpoint has no draft layer (mtp.layers.*)".into());
    }
    model.set_threads(threads);
    if int {
        model = model.with_integer_stack(mesh_engine::hybrid_owner::IntParts::BASE)?;
    }
    println!(
        "model with its draft layer ready in {:.0} s",
        t0.elapsed().as_secs_f64()
    );
    let h = cfg.hidden;
    let mut results = Vec::new();
    // over all prompts: total_chain[j] = the positions where the first j + 1 drafts were all right, total_positions = the positions counted
    let (mut total_positions, mut total_chain) = (0_usize, vec![0_usize; depth]);
    if cfg.vocab != vocab {
        return Err(
            "the vocabulary of the configuration is not the one the prompts were made for".into(),
        );
    }
    for (name, prompt, tokens) in resolved {
        let t = Instant::now();
        let continuation = model.generate_greedy(&prompt, tokens)?;
        let mut ids = prompt.clone();
        ids.extend_from_slice(&continuation);
        println!(
            "{name}: continued by {} tokens in {:.0} s",
            continuation.len(),
            t.elapsed().as_secs_f64()
        );
        // the trunk over the whole sequence once: the hidden state of every position
        model.reset();
        let (_logits, hidden) = model.forward_with_hidden(&ids)?;
        // the draft layer: the prompt's rows go into its cache first (the next token and the hidden state of each position before the last of the prompt)
        let (n, p) = (ids.len(), prompt.len());
        model.mtp_truncate(0);
        if p > 1 {
            model.mtp_rows(&ids[1..p], &hidden[..(p - 1) * h], true)?;
        }
        let mut chain = vec![0_usize; depth];
        let mut positions = 0_usize;
        for pos in (p - 1)..n {
            if pos + 1 + depth >= n {
                break;
            }
            // the row of this position goes into the cache (it is what a verified position does)
            let (logits, mut row_out) = model.mtp_rows(
                &ids[pos + 1..pos + 2],
                &hidden[pos * h..(pos + 1) * h],
                true,
            )?;
            let mut draft = argmax(&logits);
            let mut alive = true;
            positions += 1;
            for j in 0..depth {
                // the draft of step j is the token at ids[pos + 2 + j]
                if alive && draft == ids[pos + 2 + j] {
                    chain[j] += 1;
                } else {
                    alive = false;
                }
                if j + 1 < depth {
                    let (l, o) = model.mtp_rows(&[draft], &row_out, false)?;
                    draft = argmax(&l);
                    row_out = o;
                }
            }
        }
        total_positions += positions;
        for j in 0..depth {
            total_chain[j] += chain[j];
        }
        let share = |j: usize| {
            if positions > 0 {
                chain[j] as f64 / positions as f64
            } else {
                0.
            }
        };
        let mean_len = 1. + (0..depth).map(share).sum::<f64>();
        println!(
            "{name}: {positions} positions, chain accepted to depth 1..{depth}: {chain:?}, mean tokens a verification {mean_len:.2}"
        );
        results.push(serde_json::json!({
            "name": name, "prompt_tokens": p, "continuation_tokens": continuation.len(), "positions": positions, "chain": chain,
            "mean_tokens_a_step": mean_len, "seconds": t.elapsed().as_secs_f64(),
        }));
        model.reset();
    }
    let all_share = |j: usize| {
        if total_positions > 0 {
            total_chain[j] as f64 / total_positions as f64
        } else {
            0.
        }
    };
    let summary = serde_json::json!({
        "depth": depth, "integer_stack": int, "positions": total_positions, "chain": total_chain,
        "conditional": (0..depth).map(|j| if j == 0 { all_share(0) } else if total_chain[j - 1] > 0 { total_chain[j] as f64 / total_chain[j - 1] as f64 } else { 0. }).collect::<Vec<_>>(),
        "mean_tokens_a_step": 1. + (0..depth).map(all_share).sum::<f64>(), "prompts": results,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if let Some(path) = out {
        std::fs::write(path, serde_json::to_vec_pretty(&summary)?)?;
    }
    Ok(())
}
