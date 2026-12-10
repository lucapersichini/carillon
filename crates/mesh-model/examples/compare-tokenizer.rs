//! Python/Rust binding parity, not an independent tokenization algorithm oracle.
use mesh_model::{Result, TextTokenizer, TokenizerLimits};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: compare-tokenizer ORACLE_DIRECTORY".into());
    }
    let root = Path::new(&args[0]);
    let mut bytes = Vec::new();
    File::open(root.join("oracle.json"))?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("oracle byte limit".into());
    }
    let oracle: Value = serde_json::from_slice(&bytes)?;
    if oracle["schema"] != "tokenizer-parity-v1"
        || oracle["revision"] != "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
        || oracle["source_sha256"]
            != "a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40"
    {
        return Err("pinned tokenizer reference mismatch".into());
    }
    let hex = oracle["source_sha256"].as_str().ok_or("missing hash")?;
    let mut digest = [0; 32];
    for (i, b) in digest.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)?;
    }
    let start = Instant::now();
    let tokenizer = TextTokenizer::open(
        &root.join("tokenizer.json"),
        digest,
        TokenizerLimits {
            max_input_bytes: 65536,
            max_tokens: 4096,
            max_decoded_bytes: 262144,
            model_vocabulary_size: 50304,
        },
    )?;
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    if tokenizer.registered_tokens() != 50280 {
        return Err("registered vocabulary mismatch".into());
    }
    let cases = oracle["cases"].as_array().ok_or("missing cases")?;
    if cases.len() != 28 {
        return Err("expected bounded parity corpus".into());
    }
    let mut encode_ms = 0.;
    let mut decode_ms = 0.;
    let mut checked_ids = 0;
    for c in cases {
        let text = c["text"].as_str().ok_or("missing text")?;
        let add = c["add_special_tokens"]
            .as_bool()
            .ok_or("missing token policy")?;
        let start = Instant::now();
        let actual = tokenizer.encode(text, add)?;
        encode_ms += start.elapsed().as_secs_f64() * 1000.;
        let expected = c["ids"]
            .as_array()
            .ok_or("missing reference IDs")?
            .iter()
            .map(|i| Ok(u32::try_from(i.as_u64().ok_or("invalid ID")?)?))
            .collect::<Result<Vec<_>>>()?;
        if actual != expected {
            return Err("tokenizer ID parity mismatch".into());
        }
        checked_ids += actual.len();
        for (skip, field) in [(false, "decoded"), (true, "decoded_skip_special")] {
            let start = Instant::now();
            let decoded = tokenizer.decode(&actual, skip)?;
            decode_ms += start.elapsed().as_secs_f64() * 1000.;
            if Some(decoded.as_str()) != c[field].as_str() {
                return Err("decode parity mismatch".into());
            }
        }
    }
    for id in [50280, 50303, 50304, u32::MAX] {
        if tokenizer.decode(&[id], false).is_ok() {
            return Err("unregistered ID accepted".into());
        }
    }
    if tokenizer.encode(&"x".repeat(65537), false).is_ok() {
        return Err("input byte limit not enforced".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"tokenizer-parity-check-v1",
        "scope":"same pinned tokenizers version, Python/Rust binding parity; not generation",
        "initialization_ms":initialization_ms,"encode_ms":encode_ms,"decode_ms":decode_ms,
        "encode_cases":cases.len(),"decode_cases":cases.len()*2,"checked_ids":checked_ids,
        "registered_tokens":tokenizer.registered_tokens(),"model_vocabulary":50304,
        "invalid_ids_rejected":4,"oversized_input_rejected":true,"bpe_cache_entries":0,"rss_measured":false}))?
    );
    Ok(())
}
