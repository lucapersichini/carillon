//! Development-only (ADR 0098 step 5): the `tokenizer.json` of Qwen3-30B-A3B (11 MB, pinned by its digest) through the native `TextTokenizer`, against the ids
//! that the Python `tokenizers` library gives for the same texts (`benchmarks/qwen3-tokenizer-check.py`). Binding parity, not an independent algorithm.
//! `compare-qwen3-tokenizer DIRECTORY` (holding tokenizer.json and reference.json).
use mesh_model::{Result, TextTokenizer, TokenizerLimits};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn main() -> Result<()> {
    let directory = std::env::args()
        .nth(1)
        .ok_or("usage: compare-qwen3-tokenizer DIRECTORY")?;
    let root = Path::new(&directory);
    let reference: Value = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    let bytes = fs::read(root.join("tokenizer.json"))?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    // The digest the loader pins for this model.
    if hex != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
        || reference["tokenizer_sha256"] != hex.as_str()
    {
        return Err("not the pinned tokenizer of Qwen3-30B-A3B".into());
    }
    let tokenizer = TextTokenizer::from_bytes(
        &bytes,
        digest,
        TokenizerLimits {
            max_input_bytes: 512,
            max_tokens: 64,
            max_decoded_bytes: 4096,
            model_vocabulary_size: 151936,
        },
    )?;
    let (mut equal, mut round_trip) = (0, 0);
    let cases = reference["cases"].as_array().ok_or("cases")?;
    for case in cases {
        let text = case["text"].as_str().ok_or("text")?;
        let want: Vec<u32> = case["ids"]
            .as_array()
            .ok_or("ids")?
            .iter()
            .map(|v| Ok(u32::try_from(v.as_u64().ok_or("id")?)?))
            .collect::<Result<_>>()?;
        let got = tokenizer.encode(text, false)?;
        equal += usize::from(got == want);
        round_trip += usize::from(tokenizer.decode(&got, true)? == text);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "registered_tokens": tokenizer.registered_tokens(), "cases": cases.len(), "ids_equal": equal, "decoded_back_to_the_text": round_trip,
        }))?
    );
    Ok(())
}
