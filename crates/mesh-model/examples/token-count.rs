//! Development-only (ADR 0100, long prompts): how many tokens the pinned `tokenizer.json` of Qwen3-30B-A3B gives for each text file, to size the long prompts of the cloud kit
//! (`cloud-pilot/full_checkpoint/resident_job.py`, `long_prompt_text`) without a model.
//! `token-count DIRECTORY FILE...` (DIRECTORY holds tokenizer.json). Prints one line `tokens bytes file` for each.
use mesh_model::{Result, TextTokenizer, TokenizerLimits};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (directory, files) = args
        .split_first()
        .ok_or("usage: token-count DIRECTORY FILE...")?;
    let bytes = fs::read(Path::new(directory).join("tokenizer.json"))?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if hex != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" {
        return Err("not the pinned tokenizer of Qwen3-30B-A3B".into());
    }
    let tokenizer = TextTokenizer::from_bytes(
        &bytes,
        digest,
        TokenizerLimits {
            max_input_bytes: 65536,
            max_tokens: 4096,
            max_decoded_bytes: 262144,
            model_vocabulary_size: 151936,
        },
    )?;
    for file in files {
        let text = fs::read_to_string(file)?;
        let tokens = tokenizer.encode(&text, false)?.len();
        println!("{tokens} {} {file}", text.len());
    }
    Ok(())
}
