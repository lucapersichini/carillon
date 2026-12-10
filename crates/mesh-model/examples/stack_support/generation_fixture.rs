//! Shared, pinned development fixture; decoded weights owned exactly once per open.
use super::bundles::{MIB, hash, ids, load_layer, names};
use mesh_engine::{OutputHead, RmsNorm};
use mesh_model::{Checkpoint, DecoderStack, Result, TextTokenizer, TokenizerLimits};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};
pub(super) struct Fixture {
    pub(super) oracle: Value,
    pub(super) tokenizer: TextTokenizer,
    pub(super) stack: DecoderStack,
    pub(super) head: OutputHead,
    pub(super) initialization_ms: f64,
    pub(super) dense_bytes: usize,
}
pub(super) fn compare_logits(actual: &[f32], reference: &Value) -> Result<Value> {
    let expected = reference.as_array().ok_or("missing reference logits")?;
    if actual.len() != 50304 || expected.len() != actual.len() {
        return Err("full vocabulary shape mismatch".into());
    }
    let mut max = 0_f64;
    let mut component_violations = 0;
    for (a, b) in actual.iter().zip(expected) {
        let b = b.as_f64().ok_or("invalid reference logit")?;
        let error = (f64::from(*a) - b).abs();
        max = max.max(error);
        if error > 2e-5 + 2e-4 * b.abs() {
            component_violations += 1;
        }
        if !a.is_finite() || !b.is_finite() || error > 1e-4 + 2e-4 * b.abs() {
            return Err(format!("full-depth logit mismatch: {error}").into());
        }
    }
    Ok(
        json!({"values":actual.len(),"max_abs_error":max,"absolute_tolerance":1e-4,
        "relative_tolerance":2e-4,"original_component_tolerance_violations":component_violations}),
    )
}

impl Fixture {
    pub(super) fn open(root: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(root.join("generation.json"))?
            .take((8 * MIB + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 8 * MIB {
            return Err("generation oracle byte limit".into());
        }
        let oracle: Value = serde_json::from_slice(&bytes)?;
        drop(bytes);
        if oracle["schema"] != "full-generation-v1"
            || oracle["model"] != "allenai/OLMoE-1B-7B-0924"
            || oracle["revision"] != "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
            || oracle["prompt"] != "The"
            || oracle["prompt_tokens"] != json!([510])
            || oracle["tokenizer_sha256"]
                != "a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40"
        {
            return Err("unsupported generation fixture".into());
        }
        let layers = oracle["layers"].as_array().ok_or("missing layers")?;
        let steps = oracle["steps"].as_array().ok_or("missing steps")?;
        if layers.len() != 16 || steps.len() != 2 {
            return Err("requires sixteen layers and two steps".into());
        }
        let start = Instant::now();
        let tokenizer = TextTokenizer::open(
            &root.join("tokenizer.json"),
            hash(&oracle["tokenizer_sha256"])?,
            TokenizerLimits {
                max_input_bytes: 64,
                max_tokens: 1,
                max_decoded_bytes: 256,
                model_vocabulary_size: 50304,
            },
        )?;
        if tokenizer.encode("The", false)? != ids(&oracle["prompt_tokens"])? {
            return Err("native prompt tokenization mismatch".into());
        }
        // Fixed validated architecture permits aggregate dense-payload preflight.
        let dense_bytes = 16_usize * (4 * 2048 * 2048 * 4 + 4 * 2048 * 4 + 64 * 2048 * 4)
            + 50304 * 2048 * 4
            + 2048 * 4
            + 2048 * 4;
        if dense_bytes > 2 * 1024 * MIB {
            return Err("aggregate dense-weight payload budget".into());
        }
        let loaded = layers
            .iter()
            .enumerate()
            .map(|(i, l)| load_layer(root, l, i))
            .collect::<Result<Vec<_>>>()?;
        let desc = &oracle["head"];
        if desc["file"] != "output.safetensors" {
            return Err("noncanonical head source".into());
        }
        let source = Checkpoint::open(
            &root.join("output.safetensors"),
            hash(&desc["sha256"])?,
            224 * MIB,
        )?;
        let selected = names(desc, 2)?;
        let norm = RmsNorm::new(source.vector(selected[0], 8192)?, 1e-5)?;
        let weights = source
            .matrices(&[selected[1]], 512 * MIB)?
            .pop()
            .ok_or("missing head matrix")?;
        if weights.rows() != 50304 || weights.cols() != 2048 {
            return Err("head shape mismatch".into());
        }
        let head = OutputHead::new(norm, weights)?;
        drop(source);
        let initialization_ms = start.elapsed().as_secs_f64() * 1000.;

        let stack = DecoderStack::new(loaded)?;
        Ok(Self {
            oracle,
            tokenizer,
            stack,
            head,
            initialization_ms,
            dense_bytes,
        })
    }
}
