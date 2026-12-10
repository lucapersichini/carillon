//! Development-only: layer 0 of the real Qwen3-30B-A3B (the tensors `benchmarks/qwen3-layer-oracle.py` read from Hugging Face by byte range:
//! the attention matrices, the norms and the router of the layer, and the experts that its router chose for the tokens of one real sentence)
//! through the engine's `DecoderLayer`, against the output of the `transformers` layer on the same tensors and the experts it chose
//! (ADR 0098 step 3). F32 reference kernels; the 4/5 copy is not involved.
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm,
    gated::{GatedExpert, RoutingNormalization},
};
use mesh_model::{Checkpoint, DecoderLayer, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

const BUDGET: usize = 256 * 1024 * 1024;
const LAYER: &str = "model.layers.0.";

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
        .ok_or("usage: compare-qwen3-layer DIRECTORY")?;
    let root = Path::new(&directory);
    let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let reference: Value = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    if reference["schema"] != "qwen3-layer-oracle-v1"
        || reference["model"] != "Qwen/Qwen3-30B-A3B"
        || reference["revision"] != "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
        || config["model_type"] != "qwen3_moe"
        || config["tie_word_embeddings"] != false
        || config["attention_bias"] == true
        || config["decoder_sparse_step"] != 1
        || config["mlp_only_layers"]
            .as_array()
            .is_none_or(|l| !l.is_empty())
    {
        return Err("not the layer oracle of the pinned Qwen3-30B-A3B".into());
    }
    let (hidden, heads, kv_heads, experts, top_k) = (
        number(&config, "hidden_size")?,
        number(&config, "num_attention_heads")?,
        number(&config, "num_key_value_heads")?,
        number(&config, "num_experts")?,
        number(&config, "num_experts_per_tok")?,
    );
    let theta = config["rope_theta"].as_f64().ok_or("config: rope_theta")? as f32;
    let epsilon = config["rms_norm_eps"]
        .as_f64()
        .ok_or("config: rms_norm_eps")? as f32;
    let normalization = match config["norm_topk_prob"].as_bool() {
        Some(true) => RoutingNormalization::SelectedSoftmax,
        Some(false) => RoutingNormalization::FullSoftmax,
        None => return Err("config: norm_topk_prob".into()),
    };

    // Every file is the one the oracle wrote: its digest is in the reference.
    let digest_of = |name: &str| -> Result<[u8; 32]> {
        let bytes = fs::read(root.join(name))?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        if reference["files"][name].as_str() != Some(hex.as_str()) {
            return Err(format!("{name}: not the file the oracle wrote").into());
        }
        Ok(digest)
    };
    let open = |name: &str| -> Result<Checkpoint> {
        Checkpoint::open(&root.join(name), digest_of(name)?, 256 * 1024 * 1024)
    };

    let attention_file = open("attention.safetensors")?;
    let vector = |name: &str| -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            attention_file.vector(&format!("{LAYER}{name}"), BUDGET)?,
            epsilon,
        )?)
    };
    let projections = attention_file.matrices(
        &["q", "k", "v", "o"]
            .map(|k| format!("{LAYER}self_attn.{k}_proj.weight"))
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        BUDGET,
    )?;
    let max_positions = number(&config, "max_position_embeddings")?;
    let attention = CausalAttention::new(
        AttentionConfig {
            query_heads: heads,
            kv_heads,
            rope_theta: theta,
            max_positions,
        },
        projections.try_into().map_err(|_| "projection count")?,
        Some(vector("self_attn.q_norm.weight")?),
        Some(vector("self_attn.k_norm.weight")?),
    )?;
    let router = attention_file
        .matrices(&[&format!("{LAYER}mlp.gate.weight")], BUDGET)?
        .pop()
        .ok_or("router")?;
    if (router.rows(), router.cols()) != (experts, hidden) {
        return Err("router shape".into());
    }
    let layer = DecoderLayer::new(
        attention,
        vector("input_layernorm.weight")?,
        vector("post_attention_layernorm.weight")?,
        router,
        top_k,
        normalization,
    )?;

    let mut bank: BTreeMap<usize, GatedExpert> = BTreeMap::new();
    for id in reference["experts"].as_array().ok_or("experts")? {
        let id = usize::try_from(id.as_u64().ok_or("expert id")?)?;
        let file = open(&format!("expert-{id}.safetensors"))?;
        let name = |k: &str| format!("{LAYER}mlp.experts.{id}.{k}_proj.weight");
        let mut w = file.matrices(
            &[name("gate"), name("up"), name("down")]
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            BUDGET,
        )?;
        let down = w.pop().ok_or("down")?;
        let up = w.pop().ok_or("up")?;
        let gate = w.pop().ok_or("gate")?;
        bank.insert(id, GatedExpert::new(gate, up, down)?);
    }
    let input = open("embeddings.safetensors")?
        .matrices(&["selected_rows"], BUDGET)?
        .pop()
        .ok_or("embeddings")?;
    let tokens = reference["tokens"].as_array().ok_or("tokens")?.len();
    if (input.rows(), input.cols()) != (tokens, hidden) {
        return Err("embedding rows".into());
    }

    let mut asked = Vec::new();
    let output = layer.forward(&input, BUDGET, |id, x| {
        asked.push(id);
        match bank.get(&id) {
            Some(expert) => Ok(expert.execute(x, 16 * 1024 * 1024)?),
            None => {
                Err(format!("the router chose expert {id}, which the oracle did not read").into())
            }
        }
    })?;

    let expected = reference["output"].as_array().ok_or("output")?;
    let scale = reference["max_abs_output"]
        .as_f64()
        .ok_or("max_abs_output")?;
    let (mut max_error, mut worst, mut finite) = (0_f64, (0, 0), true);
    for (t, row) in expected.iter().enumerate() {
        let row = row.as_array().ok_or("row")?;
        if row.len() != hidden {
            return Err("reference row width".into());
        }
        for (i, want) in row.iter().enumerate() {
            let got = f64::from(output.data()[t * hidden + i]);
            finite &= got.is_finite();
            let error = (got - want.as_f64().ok_or("value")?).abs();
            if error > max_error {
                max_error = error;
                worst = (t, i);
            }
        }
    }
    let routes = reference["routes"].as_array().ok_or("routes")?;
    let mut equal = 0;
    for (t, chunk) in asked.chunks(top_k).enumerate() {
        let mut ours = chunk.to_vec();
        ours.sort_unstable();
        let theirs: Vec<usize> = routes[t]
            .as_array()
            .ok_or("route")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(u64::MAX) as usize)
            .collect();
        equal += usize::from(ours == theirs);
    }
    let summary = json!({
        "tokens": tokens, "experts_read": bank.len(), "hidden": hidden,
        "max_abs_difference": max_error, "at_token_and_coordinate": [worst.0, worst.1],
        "max_abs_reference_output": scale, "difference_over_largest_value": max_error / scale,
        "all_finite": finite, "routes_equal": equal, "routes_total": tokens,
        "gap_between_8th_and_9th_probability_min": reference["gap_between_8th_and_9th_probability_min"],
        "torch": reference["torch"], "transformers": reference["transformers"],
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
