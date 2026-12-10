//! Development-only: a tiny Qwen3 mixture-of-experts checkpoint in the layout Qwen publishes (one safetensors file, BF16, one tensor a matrix
//! of every expert) through the engine, against the logits of every position and the experts each token chose in each layer, as the Hugging
//! Face `transformers` implementation gave them (`benchmarks/qwen3-tiny-oracle.py`, ADR 0098 step 2). The whole model: embedding, layers
//! (grouped attention with a head of its own width, norms per head, routing with the selected weights normalized), head. Prefill of the
//! whole sequence, then the same tokens one at a time through a cached session.
use mesh_engine::{
    AttentionConfig, CausalAttention, OutputHead, RmsNorm, Tensor,
    gated::{GatedExpert, RoutingNormalization},
    gather_embeddings,
};
use mesh_model::{Checkpoint, DecoderLayer, DecoderStack, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const BUDGET: usize = 64 * 1024 * 1024;

fn number(config: &Value, key: &str) -> Result<usize> {
    Ok(usize::try_from(
        config[key]
            .as_u64()
            .ok_or_else(|| format!("config: missing {key}"))?,
    )?)
}

fn main() -> Result<()> {
    let directory = std::env::args()
        .nth(1)
        .ok_or("usage: compare-qwen3-tiny DIRECTORY")?;
    let root = Path::new(&directory);
    let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let reference: Value = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    if config["model_type"] != "qwen3_moe" || reference["schema"] != "qwen3-tiny-oracle-v1" {
        return Err("not a Qwen3 MoE checkpoint with its oracle".into());
    }
    let (hidden, layers, heads, kv_heads, experts, top_k, vocabulary) = (
        number(&config, "hidden_size")?,
        number(&config, "num_hidden_layers")?,
        number(&config, "num_attention_heads")?,
        number(&config, "num_key_value_heads")?,
        // `num_experts` in the published config, `num_local_experts` in what newer libraries write.
        number(&config, "num_experts").or_else(|_| number(&config, "num_local_experts"))?,
        number(&config, "num_experts_per_tok")?,
        number(&config, "vocab_size")?,
    );
    let max_positions = number(&config, "max_position_embeddings")?;
    // `rope_theta` at the top of the file (the published config) or under `rope_parameters` (newer libraries).
    let theta = config["rope_theta"]
        .as_f64()
        .or_else(|| config["rope_parameters"]["rope_theta"].as_f64())
        .ok_or("config: missing rope_theta")? as f32;
    let epsilon = config["rms_norm_eps"]
        .as_f64()
        .ok_or("config: missing rms_norm_eps")? as f32;
    let normalization = match config["norm_topk_prob"].as_bool() {
        Some(true) => RoutingNormalization::SelectedSoftmax,
        Some(false) => RoutingNormalization::FullSoftmax,
        None => return Err("config: missing norm_topk_prob".into()),
    };
    if config["tie_word_embeddings"] != false
        || config["attention_bias"] == true
        || config["decoder_sparse_step"] != 1
        || config["mlp_only_layers"]
            .as_array()
            .is_none_or(|l| !l.is_empty())
        || config["use_sliding_window"] == true
    {
        return Err("a layout this adapter does not cover".into());
    }

    let path = root.join("model.safetensors");
    let digest: [u8; 32] = Sha256::digest(fs::read(&path)?).into();
    if digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        != reference["model_sha256"].as_str().ok_or("missing digest")?
    {
        return Err("the oracle was made from another file".into());
    }
    let file = Checkpoint::open(&path, digest, 256 * 1024 * 1024)?;
    let matrix = |name: &str| -> Result<Tensor> {
        file.matrices(&[name], BUDGET)?
            .pop()
            .ok_or_else(|| "missing matrix".into())
    };
    let norm =
        |name: &str| -> Result<RmsNorm> { Ok(RmsNorm::new(file.vector(name, BUDGET)?, epsilon)?) };

    let mut stack_layers = Vec::new();
    let mut bank: Vec<Vec<GatedExpert>> = Vec::new();
    for layer in 0..layers {
        let p = format!("model.layers.{layer}.");
        let projections = file.matrices(
            &["q", "k", "v", "o"]
                .map(|k| format!("{p}self_attn.{k}_proj.weight"))
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            BUDGET,
        )?;
        let attention = CausalAttention::new(
            AttentionConfig {
                query_heads: heads,
                kv_heads,
                rope_theta: theta,
                max_positions,
            },
            projections.try_into().map_err(|_| "projection count")?,
            Some(norm(&format!("{p}self_attn.q_norm.weight"))?),
            Some(norm(&format!("{p}self_attn.k_norm.weight"))?),
        )?;
        let router = matrix(&format!("{p}mlp.gate.weight"))?;
        if (router.rows(), router.cols()) != (experts, hidden) {
            return Err("router shape".into());
        }
        stack_layers.push(DecoderLayer::new(
            attention,
            norm(&format!("{p}input_layernorm.weight"))?,
            norm(&format!("{p}post_attention_layernorm.weight"))?,
            router,
            top_k,
            normalization,
        )?);
        bank.push(
            (0..experts)
                .map(|e| {
                    let q = format!("{p}mlp.experts.{e}.");
                    Ok(GatedExpert::new(
                        matrix(&format!("{q}gate_proj.weight"))?,
                        matrix(&format!("{q}up_proj.weight"))?,
                        matrix(&format!("{q}down_proj.weight"))?,
                    )?)
                })
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let stack = DecoderStack::new(stack_layers)?;
    let table = matrix("model.embed_tokens.weight")?;
    let head = OutputHead::new(norm("model.norm.weight")?, matrix("lm_head.weight")?)?;
    if (table.rows(), table.cols(), head.vocabulary_size()) != (vocabulary, hidden, vocabulary) {
        return Err("embedding or head shape".into());
    }

    let tokens: Vec<u32> = reference["tokens"]
        .as_array()
        .ok_or("missing tokens")?
        .iter()
        .map(|t| Ok(u32::try_from(t.as_u64().ok_or("token")?)?))
        .collect::<Result<_>>()?;
    let ids: Vec<u32> = (0..vocabulary as u32).collect();
    let input = gather_embeddings(&table, &ids, &tokens, BUDGET)?;

    // Whole-sequence prefill; the experts each token reached, in the order the layer asked for them.
    let mut asked: Vec<Vec<usize>> = vec![Vec::new(); layers];
    let hidden_rows = stack.forward(&input, BUDGET, |layer, id, x| {
        asked[layer].push(id);
        Ok(bank[layer][id].execute(x, BUDGET)?)
    })?;
    let logits = head.forward(&hidden_rows, BUDGET)?;
    // The same tokens one at a time through a cached session.
    let mut session = stack.session(tokens.len(), BUDGET)?;
    let mut stepped = Vec::new();
    for t in 0..tokens.len() {
        let row = Tensor::new(
            1,
            hidden,
            input.data()[t * hidden..(t + 1) * hidden].to_vec(),
        )?;
        let out = session.append(&row, BUDGET, |layer, id, x| {
            Ok(bank[layer][id].execute(x, BUDGET)?)
        })?;
        stepped.extend_from_slice(head.forward(&out, BUDGET)?.data());
    }

    let expected: Vec<Vec<f64>> = reference["logits"]
        .as_array()
        .ok_or("missing logits")?
        .iter()
        .map(|r| {
            r.as_array()
                .ok_or("row")?
                .iter()
                .map(|v| v.as_f64().ok_or("value".into()))
                .collect::<std::result::Result<_, Box<dyn std::error::Error + Send + Sync>>>()
        })
        .collect::<std::result::Result<_, _>>()?;
    if expected.len() != tokens.len() || expected.iter().any(|r| r.len() != vocabulary) {
        return Err("reference logits shape".into());
    }
    let (mut max_error, mut worst, mut top_agree, mut top_total, mut narrow) =
        (0_f64, (0, 0), 0, 0, 0);
    let mut stepped_gap = 0_f64;
    for (t, row) in expected.iter().enumerate() {
        let ours = &logits.data()[t * vocabulary..(t + 1) * vocabulary];
        for (v, (a, b)) in ours.iter().zip(row).enumerate() {
            let e = (f64::from(*a) - b).abs();
            if e > max_error {
                max_error = e;
                worst = (t, v);
            }
            stepped_gap =
                stepped_gap.max((f64::from(stepped[t * vocabulary + v]) - f64::from(*a)).abs());
        }
        let argmax = |it: &mut dyn Iterator<Item = f64>| -> (usize, f64, f64) {
            let (mut best, mut first, mut second) = (0, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (i, x) in it.enumerate() {
                if x > first {
                    second = first;
                    first = x;
                    best = i;
                } else if x > second {
                    second = x;
                }
            }
            (best, first, second)
        };
        let (reference_top, first, second) = argmax(&mut row.iter().copied());
        let (our_top, _, _) = argmax(&mut ours.iter().map(|x| f64::from(*x)));
        // A position whose two best logits are closer than 1e-3 is not scored (ADR 0098), only counted.
        if first - second < 1e-3 {
            narrow += 1;
        } else {
            top_total += 1;
            top_agree += usize::from(reference_top == our_top);
        }
    }
    // The experts: layer by layer, token by token (a token's `top_k` asks follow one another, in ascending order).
    let routes = reference["routes"].as_array().ok_or("missing routes")?;
    let (mut routes_equal, mut routes_total) = (0, 0);
    for (layer, ids) in asked.iter().enumerate() {
        let want = routes[layer].as_array().ok_or("route rows")?;
        for (t, chunk) in ids.chunks(top_k).enumerate() {
            let mut ours = chunk.to_vec();
            ours.sort_unstable();
            let theirs: Vec<usize> = want[t]
                .as_array()
                .ok_or("route")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(u64::MAX) as usize)
                .collect();
            routes_total += 1;
            routes_equal += usize::from(ours == theirs);
        }
    }
    let summary = json!({
        "positions": tokens.len(), "vocabulary": vocabulary, "layers": layers, "experts": experts, "top_k": top_k,
        "max_abs_logit_error": max_error, "at_position_and_entry": [worst.0, worst.1],
        "cached_steps_against_prefill_max_abs": stepped_gap,
        "top_choice_agrees": top_agree, "top_choice_scored": top_total, "positions_with_a_gap_under_1e-3": narrow,
        "routes_equal": routes_equal, "routes_total": routes_total,
        "torch": reference["torch"], "transformers": reference["transformers"],
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
