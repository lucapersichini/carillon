//! Development-only (ADR 0098): what low-bit copies of the attention matrices cost in precision, against the same for the experts, on layer 0 of the real
//! Qwen3-30B-A3B (the tensors `benchmarks/qwen3-layer-oracle.py` read from Hugging Face by byte range: `compare-qwen3-layer`'s files).
//!
//! The weights are the real ones; the input is the embedding of 12 tokens of a real sentence. The layer's output is computed with the exact weights, then with the four
//! attention matrices replaced, one matrix at a time or all, by the weights a low-bit copy stands for (read back as F32), and with the experts at `4/5` (the copy of ADR 0097,
//! the plain fit); each against the exact output. The error is measured on what the layer adds to the residual stream (`output - input`), which is the part the weights decide.
//! One layer and 12 tokens: a signal of which matrices are the delicate ones, not a score of the model.
//!
//!     cargo run --release -p mesh-model --example qwen3-layer-lowbit -- DIRECTORY
use mesh_engine::{
    AttentionConfig, CausalAttention, RmsNorm, Tensor, add_residual,
    bf16::{
        Bf16Kernel,
        select::{LowBitExpert, LowBitFit, LowBitMatrix, LowBitSetting},
    },
    gated::{GatedExpert, RoutingNormalization},
};
use mesh_model::{Checkpoint, DecoderLayer, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

const BUDGET: usize = 256 * 1024 * 1024;
const LAYER: &str = "model.layers.0.";

fn number(config: &Value, key: &str) -> Result<usize> {
    Ok(usize::try_from(
        config[key]
            .as_u64()
            .ok_or_else(|| format!("config: missing {key}"))?,
    )?)
}
/// The BF16 words of a tensor that was widened from BF16 (the top 16 bits of each f32).
fn words(t: &Tensor) -> Vec<u16> {
    t.data()
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect()
}
fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / v.len() as f64).sqrt()
}
fn relative_weight_error(t: &Tensor, bits: u8) -> f64 {
    let copy = LowBitMatrix::from_words(bits, LowBitFit::Largest, t.rows(), t.cols(), &words(t))
        .expect("a low-bit copy");
    let back = copy.dequantized();
    let diff: Vec<f32> = t.data().iter().zip(&back).map(|(a, b)| a - b).collect();
    rms(&diff) / rms(t.data())
}

fn main() -> Result<()> {
    let directory = std::env::args()
        .nth(1)
        .ok_or("usage: qwen3-layer-lowbit DIRECTORY")?;
    let root = Path::new(&directory);
    let config: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let reference: Value = serde_json::from_slice(&fs::read(root.join("reference.json"))?)?;
    if reference["schema"] != "qwen3-layer-oracle-v1" || reference["model"] != "Qwen/Qwen3-30B-A3B"
    {
        return Err("not the layer oracle of the pinned Qwen3-30B-A3B".into());
    }
    let (_hidden, heads, kv_heads, experts, top_k) = (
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
        _ => RoutingNormalization::FullSoftmax,
    };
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
    let projections: Vec<Tensor> = attention_file.matrices(
        &["q", "k", "v", "o"]
            .map(|k| format!("{LAYER}self_attn.{k}_proj.weight"))
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        BUDGET,
    )?;
    let router = attention_file
        .matrices(&[&format!("{LAYER}mlp.gate.weight")], BUDGET)?
        .pop()
        .ok_or("router")?;
    let max_positions = number(&config, "max_position_embeddings")?;
    let attention_with = |weights: [Tensor; 4]| -> Result<CausalAttention> {
        Ok(CausalAttention::new(
            AttentionConfig {
                query_heads: heads,
                kv_heads,
                rope_theta: theta,
                max_positions,
            },
            weights,
            Some(vector("self_attn.q_norm.weight")?),
            Some(vector("self_attn.k_norm.weight")?),
        )?)
    };
    let layer_with = |weights: [Tensor; 4]| -> Result<DecoderLayer> {
        let attention = attention_with(weights)?;
        DecoderLayer::new(
            attention,
            vector("input_layernorm.weight")?,
            vector("post_attention_layernorm.weight")?,
            router.clone(),
            top_k,
            normalization,
        )
    };

    // The experts that the router chose for the 12 tokens: exact (F32 of the BF16 words) and as the 4/5 copy.
    let mut exact: BTreeMap<usize, GatedExpert> = BTreeMap::new();
    let mut copies: BTreeMap<usize, Arc<LowBitExpert>> = BTreeMap::new();
    let mut weight_errors = [(0f64, 0usize); 3]; // gate and up at 4 bits, down at 5 bits, and the mean over the experts read
    let setting = LowBitSetting::parse("4/5")?;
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
        weight_errors[0].0 += relative_weight_error(&gate, 4);
        weight_errors[1].0 += relative_weight_error(&up, 4);
        weight_errors[2].0 += relative_weight_error(&down, 5);
        for e in &mut weight_errors {
            e.1 += 1;
        }
        copies.insert(
            id,
            Arc::new(LowBitExpert::from_words_with(
                setting,
                gate.cols(),
                gate.rows(),
                &words(&gate),
                &words(&up),
                &words(&down),
            )?),
        );
        exact.insert(id, GatedExpert::new(gate, up, down)?);
    }
    let input = open("embeddings.safetensors")?
        .matrices(&["selected_rows"], BUDGET)?
        .pop()
        .ok_or("embeddings")?;

    let run = |layer: &DecoderLayer, low: bool| -> Result<Vec<f32>> {
        let output = layer.forward(&input, BUDGET, |id, x| {
            if low {
                let c = copies.get(&id).ok_or("an expert the oracle did not read")?;
                Ok(c.execute_threads(x, Bf16Kernel::Auto, 1)?)
            } else {
                let e = exact.get(&id).ok_or("an expert the oracle did not read")?;
                Ok(e.execute(x, 16 * 1024 * 1024)?)
            }
        })?;
        Ok(output.data().to_vec())
    };
    let base_layer = layer_with(projections.clone().try_into().map_err(|_| "count")?)?;
    let base = run(&base_layer, false)?;
    let added: Vec<f32> = base.iter().zip(input.data()).map(|(o, i)| o - i).collect();
    let scale = rms(&added);
    let error = |out: &[f32]| -> f64 {
        let diff: Vec<f32> = out.iter().zip(&base).map(|(a, b)| a - b).collect();
        rms(&diff) / scale
    };

    println!(
        "layer 0 of Qwen3-30B-A3B, 12 tokens; rms of what the layer adds to the residual stream: {scale:.5}"
    );
    println!(
        "\nrelative error of the weights themselves (rms of the difference over rms of the weights):\n  experts read ({} of them): gate 4 bits {:.4}, up 4 bits {:.4}, down 5 bits {:.4}",
        weight_errors[0].1,
        weight_errors[0].0 / weight_errors[0].1 as f64,
        weight_errors[1].0 / weight_errors[1].1 as f64,
        weight_errors[2].0 / weight_errors[2].1 as f64
    );
    for (index, name) in ["q", "k", "v", "o"].iter().enumerate() {
        println!(
            "  attention {name} ({}x{}): 3 bits {:.4}, 4 bits {:.4}, 5 bits {:.4}",
            projections[index].rows(),
            projections[index].cols(),
            relative_weight_error(&projections[index], 3),
            relative_weight_error(&projections[index], 4),
            relative_weight_error(&projections[index], 5)
        );
    }

    // The attention weights replaced by what a low-bit copy stands for.
    let replaced = |bits: [Option<u8>; 4]| -> Result<[Tensor; 4]> {
        let mut w: Vec<Tensor> = Vec::new();
        for (i, t) in projections.iter().enumerate() {
            w.push(match bits[i] {
                None => t.clone(),
                Some(b) => {
                    let copy = LowBitMatrix::from_words(
                        b,
                        LowBitFit::Largest,
                        t.rows(),
                        t.cols(),
                        &words(t),
                    )?;
                    Tensor::new(t.rows(), t.cols(), copy.dequantized())?
                }
            });
        }
        Ok(w.try_into().map_err(|_| "count")?)
    };
    // The attention branch on its own, and the experts the router then chooses for each token.
    let input_norm = vector("input_layernorm.weight")?;
    let post_norm = vector("post_attention_layernorm.weight")?;
    let normed = input_norm.apply(&input, BUDGET)?;
    let exact_attention = attention_with(projections.clone().try_into().map_err(|_| "count")?)?
        .forward(&normed, 0, BUDGET)?;
    let routes_of = |attention: &Tensor| -> Result<Vec<Vec<usize>>> {
        let h = add_residual(&input, attention, BUDGET)?;
        let n = post_norm.apply(&h, BUDGET)?;
        let (rows, cols) = (router.rows(), router.cols());
        let mut routes = Vec::new();
        for t in 0..n.rows() {
            let x = &n.data()[t * cols..(t + 1) * cols];
            let mut logits: Vec<(f32, usize)> = (0..rows)
                .map(|e| {
                    (
                        router.data()[e * cols..(e + 1) * cols]
                            .iter()
                            .zip(x)
                            .map(|(a, b)| a * b)
                            .sum::<f32>(),
                        e,
                    )
                })
                .collect();
            logits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            let mut chosen: Vec<usize> = logits[..top_k].iter().map(|l| l.1).collect();
            chosen.sort_unstable();
            routes.push(chosen);
        }
        Ok(routes)
    };
    let exact_routes = routes_of(&exact_attention)?;
    println!(
        "\nthe attention branch (what the attention adds to the stream), and the router's choice of experts after it:"
    );
    println!(
        "  {:<44} {:>14} {:>16} {:>14}",
        "attention weights", "branch error", "same 8 experts", "common of 8"
    );
    let attention_scale = rms(exact_attention.data());
    let cases: [(&str, [Option<u8>; 4]); 12] = [
        ("q at 4 bits only", [Some(4), None, None, None]),
        ("k at 4 bits only", [None, Some(4), None, None]),
        ("v at 4 bits only", [None, None, Some(4), None]),
        ("o at 5 bits only", [None, None, None, Some(5)]),
        (
            "q,k,v at 4 and o at 5 (the 4/5 setting)",
            [Some(4), Some(4), Some(4), Some(5)],
        ),
        ("all four at 4 bits", [Some(4); 4]),
        ("all four at 5 bits", [Some(5); 4]),
        ("all four at 3 bits", [Some(3); 4]),
        (
            "q,k,v at 5 and o at 5 (same as all at 5)",
            [Some(5), Some(5), Some(5), Some(5)],
        ),
        (
            "q,k at 4 and v,o at 5",
            [Some(4), Some(4), Some(5), Some(5)],
        ),
        (
            "q,k at 3 and v,o at 5",
            [Some(3), Some(3), Some(5), Some(5)],
        ),
        ("q,k at 3 only", [Some(3), Some(3), None, None]),
    ];
    let mut full_layer: Vec<(String, Option<f64>)> = Vec::new();
    for (label, bits) in cases {
        let w = replaced(bits)?;
        let attention = attention_with(w.clone())?.forward(&normed, 0, BUDGET)?;
        let diff: Vec<f32> = attention
            .data()
            .iter()
            .zip(exact_attention.data())
            .map(|(a, b)| a - b)
            .collect();
        let routes = routes_of(&attention)?;
        let same = routes
            .iter()
            .zip(&exact_routes)
            .filter(|(a, b)| a == b)
            .count();
        let common: usize = routes
            .iter()
            .zip(&exact_routes)
            .map(|(a, b)| a.iter().filter(|e| b.contains(e)).count())
            .sum();
        println!(
            "  {label:<44} {:>14.5} {:>13}/{} {:>11.2}",
            rms(&diff) / attention_scale,
            same,
            routes.len(),
            common as f64 / routes.len() as f64
        );
        // The whole layer, where the router chose only experts that the oracle read.
        let layer = layer_with(w)?;
        let value = match run(&layer, false) {
            Ok(out) => Some(error(&out)),
            Err(_) => None,
        };
        full_layer.push((label.to_string(), value));
    }
    println!(
        "\nerror of the whole layer's output against the exact layer, over the rms of what the layer adds (smaller is better); `-` where the router chose an expert the oracle did not read:"
    );
    println!(
        "  {:<60} {:.5}",
        "experts at 4/5, attention exact",
        error(&run(&base_layer, true)?)
    );
    for (label, value) in &full_layer {
        match value {
            Some(v) => println!(
                "  {:<60} {v:.5}",
                format!("attention {label}, experts exact")
            ),
            None => println!("  {:<60} -", format!("attention {label}, experts exact")),
        }
    }
    let _ = experts;
    Ok(())
}
