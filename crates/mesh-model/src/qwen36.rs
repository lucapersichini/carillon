//! The weights of a Qwen3.5 / Qwen3.6 mixture-of-experts checkpoint (a directory of `*.safetensors` files and its `config.json`) read into the engine's text model (ADR 0103). Both layouts of the names are read: the published
//! multimodal one (`model.language_model.layers.N...`) and the text-only one (`model.layers.N...`). The vision tower and the multi-token-prediction layer are not read. Matrices are read as BF16 words, the small tensors as
//! float32, as in `nemotron.rs`.

use crate::nemotron::SafetensorsDir;
use mesh_engine::qwen36::ring::{Qwen36Node, Qwen36NodeBuilder};
use mesh_engine::qwen36::{
    Block, ExpertsWeights, FullWeights, LinearWeights, MixerWeights, Qwen36Config, Qwen36Layer,
    Qwen36Model, Qwen36MtpWeights, Qwen36Weights, join_shares_of_draft_head, join_shares_of_layer,
    share_config, share_of_draft_head, share_of_draft_head_split, share_of_layer,
    share_of_layer_split, split_attention_config, splits_attention,
};
use serde_json::Value;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn number(config: &Value, key: &str) -> Result<usize> {
    config[key]
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| format!("config.json has no number {key}").into())
}

/// The sizes of the text model from its `config.json` (the multimodal one, with its `text_config`, or the text one), refusing what this reader does not compute.
pub fn qwen36_config(config: &Value) -> Result<Qwen36Config> {
    let text = if config["model_type"] == "qwen3_5_moe" {
        &config["text_config"]
    } else {
        config
    };
    if text["model_type"] != "qwen3_5_moe_text" {
        return Err("config.json is not of a Qwen3.5 mixture-of-experts text model".into());
    }
    if text["hidden_act"] != "silu"
        || text["attention_bias"] == Value::Bool(true)
        || text["tie_word_embeddings"] == Value::Bool(true)
        || config["tie_word_embeddings"] == Value::Bool(true)
    {
        return Err("config.json: another activation, an attention bias or a tied output head is not implemented".into());
    }
    let blocks = text["layer_types"]
        .as_array()
        .ok_or("config.json has no layer_types")?
        .iter()
        .map(|t| match t.as_str() {
            Some("linear_attention") => Ok(Block::Linear),
            Some("full_attention") => Ok(Block::Full),
            _ => Err("config.json: an unknown kind of layer".into()),
        })
        .collect::<Result<Vec<_>>>()?;
    if blocks.len() != number(text, "num_hidden_layers")? {
        return Err("config.json: layer_types and num_hidden_layers differ".into());
    }
    let rope = &text["rope_parameters"];
    let theta = rope["rope_theta"]
        .as_f64()
        .ok_or("config.json has no rope_theta")?;
    let factor = rope["partial_rotary_factor"]
        .as_f64()
        .or_else(|| text["partial_rotary_factor"].as_f64())
        .ok_or("config.json has no partial_rotary_factor")?;
    let head_dim = number(text, "head_dim")?;
    Ok(Qwen36Config {
        vocab: number(text, "vocab_size")?,
        hidden: number(text, "hidden_size")?,
        blocks,
        heads: number(text, "num_attention_heads")?,
        kv_heads: number(text, "num_key_value_heads")?,
        head_dim,
        rotary_dim: (head_dim as f64 * factor) as usize,
        rope_theta: theta as f32,
        key_heads: number(text, "linear_num_key_heads")?,
        value_heads: number(text, "linear_num_value_heads")?,
        key_dim: number(text, "linear_key_head_dim")?,
        value_dim: number(text, "linear_value_head_dim")?,
        conv_kernel: number(text, "linear_conv_kernel_dim")?,
        experts: number(text, "num_experts")?,
        top_k: number(text, "num_experts_per_tok")?,
        width: number(text, "moe_intermediate_size")?,
        shared_width: number(text, "shared_expert_intermediate_size")?,
        eps: text["rms_norm_eps"]
            .as_f64()
            .ok_or("config.json has no rms_norm_eps")? as f32,
    })
}

fn load_layer(
    ckpt: &SafetensorsDir,
    cfg: &Qwen36Config,
    prefix: &str,
    i: usize,
) -> Result<Qwen36Layer> {
    let h = cfg.hidden;
    let at = |name: &str| format!("{prefix}layers.{i}.{name}");
    let mixer = match cfg.blocks[i] {
        Block::Linear => {
            let (channels, values, heads) =
                (cfg.conv_channels(), cfg.value_width(), cfg.value_heads);
            MixerWeights::Linear(LinearWeights {
                in_qkv: ckpt.bf16s(&at("linear_attn.in_proj_qkv.weight"), channels * h)?,
                in_z: ckpt.bf16s(&at("linear_attn.in_proj_z.weight"), values * h)?,
                in_a: ckpt.bf16s(&at("linear_attn.in_proj_a.weight"), heads * h)?,
                in_b: ckpt.bf16s(&at("linear_attn.in_proj_b.weight"), heads * h)?,
                conv: ckpt.f32s(&at("linear_attn.conv1d.weight"), channels * cfg.conv_kernel)?,
                a_log: ckpt.f32s(&at("linear_attn.A_log"), heads)?,
                dt_bias: ckpt.f32s(&at("linear_attn.dt_bias"), heads)?,
                out_norm: ckpt.f32s(&at("linear_attn.norm.weight"), cfg.value_dim)?,
                out: ckpt.bf16s(&at("linear_attn.out_proj.weight"), h * values)?,
            })
        }
        Block::Full => {
            let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
            MixerWeights::Full(FullWeights {
                q: ckpt.bf16s(&at("self_attn.q_proj.weight"), 2 * q * h)?,
                k: ckpt.bf16s(&at("self_attn.k_proj.weight"), kv * h)?,
                v: ckpt.bf16s(&at("self_attn.v_proj.weight"), kv * h)?,
                o: ckpt.bf16s(&at("self_attn.o_proj.weight"), h * q)?,
                q_norm: ckpt.f32s(&at("self_attn.q_norm.weight"), cfg.head_dim)?,
                k_norm: ckpt.f32s(&at("self_attn.k_norm.weight"), cfg.head_dim)?,
            })
        }
    };
    let (e, w, s) = (cfg.experts, cfg.width, cfg.shared_width);
    Ok(Qwen36Layer {
        norm: ckpt.f32s(&at("input_layernorm.weight"), h)?,
        mixer,
        experts_norm: ckpt.f32s(&at("post_attention_layernorm.weight"), h)?,
        experts: ExpertsWeights {
            router: ckpt.bf16s(&at("mlp.gate.weight"), e * h)?,
            gate_up: ckpt.bf16s(&at("mlp.experts.gate_up_proj"), e * 2 * w * h)?,
            down: ckpt.bf16s(&at("mlp.experts.down_proj"), e * h * w)?,
            shared_gate: ckpt.bf16s(&at("mlp.shared_expert.gate_proj.weight"), s * h)?,
            shared_up: ckpt.bf16s(&at("mlp.shared_expert.up_proj.weight"), s * h)?,
            shared_down: ckpt.bf16s(&at("mlp.shared_expert.down_proj.weight"), h * s)?,
            shared_scalar: ckpt.f32s(&at("mlp.shared_expert_gate.weight"), h)?,
        },
    })
}

/// The weights of the draft head of the checkpoint in `dir` (`mtp.*`; PERF-280), or `None` when it has none.
pub fn load_qwen36_mtp(dir: &Path) -> Result<Option<Qwen36MtpWeights>> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = qwen36_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    if !ckpt.contains("mtp.fc.weight") {
        return Ok(None);
    }
    let h = cfg.hidden;
    // the head's layer, in the names of a layer of the model
    let one = Qwen36Config {
        blocks: vec![Block::Full],
        ..cfg
    };
    Ok(Some(Qwen36MtpWeights {
        embedding_norm: ckpt.f32s("mtp.pre_fc_norm_embedding.weight", h)?,
        hidden_norm: ckpt.f32s("mtp.pre_fc_norm_hidden.weight", h)?,
        join: ckpt.bf16s("mtp.fc.weight", 2 * h * h)?,
        layer: load_layer(&ckpt, &one, "mtp.", 0)?,
        norm: ckpt.f32s("mtp.norm.weight", h)?,
    }))
}

/// The config and every weight of the text model of `dir`.
pub fn load_qwen36(dir: &Path) -> Result<(Qwen36Config, Qwen36Weights)> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = qwen36_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    let prefix = if ckpt.contains("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };
    let words = cfg.vocab * cfg.hidden;
    let weights = Qwen36Weights {
        embed: ckpt.bf16s(&format!("{prefix}embed_tokens.weight"), words)?,
        layers: (0..cfg.blocks.len())
            .map(|i| load_layer(&ckpt, &cfg, prefix, i))
            .collect::<Result<_>>()?,
        norm: ckpt.f32s(&format!("{prefix}norm.weight"), cfg.hidden)?,
        head: ckpt.bf16s("lm_head.weight", words)?,
    };
    Ok((cfg, weights))
}

/// The text model of `dir`, ready to read tokens.
pub fn load_qwen36_model(dir: &Path) -> Result<Qwen36Model> {
    let (cfg, weights) = load_qwen36(dir)?;
    Ok(Qwen36Model::new(cfg, weights)?)
}

/// What every node of a ring needs whole: the embedding table, the final norm's weight and the output head.
struct Tables {
    cfg: Qwen36Config,
    ckpt: SafetensorsDir,
    prefix: &'static str,
    embed: Vec<u16>,
    norm: Vec<f32>,
    head: Vec<u16>,
}

fn tables(dir: &Path) -> Result<Tables> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = qwen36_config(&config)?;
    cfg.validate()?;
    let ckpt = SafetensorsDir::open(dir)?;
    let prefix = if ckpt.contains("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    };
    let words = cfg.vocab * cfg.hidden;
    let embed = ckpt.bf16s(&format!("{prefix}embed_tokens.weight"), words)?;
    let norm = ckpt.f32s(&format!("{prefix}norm.weight"), cfg.hidden)?;
    let head = ckpt.bf16s("lm_head.weight", words)?;
    Ok(Tables {
        cfg,
        ckpt,
        prefix,
        embed,
        norm,
        head,
    })
}

/// Whether a ring of `nodes` over the checkpoint in `dir` splits the full attention (`splits_attention`), read from its `config.json` alone.
pub fn qwen36_splits_attention(dir: &Path, nodes: usize) -> Result<bool> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = qwen36_config(&config)?;
    cfg.validate()?;
    Ok(splits_attention(&cfg, nodes))
}

/// The nodes `which` of a ring of `nodes`, built a layer of the checkpoint at a time: one PC passes its own number.
pub fn load_qwen36_nodes(dir: &Path, nodes: usize, which: &[usize]) -> Result<Vec<Qwen36Node>> {
    load_qwen36_nodes_with(dir, nodes, which, false)
}

/// `load_qwen36_nodes`, with `split_attention` the full attention's positions split among the nodes of a key/value head (`Qwen36NodeBuilder::split_attention`).
pub fn load_qwen36_nodes_with(
    dir: &Path,
    nodes: usize,
    which: &[usize],
    split_attention: bool,
) -> Result<Vec<Qwen36Node>> {
    let Tables {
        cfg,
        ckpt,
        prefix,
        embed,
        norm,
        head,
    } = tables(dir)?;
    let embed: Arc<[u16]> = embed.into();
    let mut builders = which
        .iter()
        .map(|&me| {
            Qwen36NodeBuilder::new(cfg.clone(), embed.clone(), norm.clone(), &head, me, nodes)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    drop(head);
    if split_attention {
        builders = builders
            .into_iter()
            .map(Qwen36NodeBuilder::split_attention)
            .collect::<std::result::Result<_, _>>()?;
    }
    for i in 0..cfg.blocks.len() {
        let layer = load_layer(&ckpt, &cfg, prefix, i)?;
        // each node cuts and builds its share of the layer on a thread of its own (a ring held in one process: the quality check)
        std::thread::scope(|scope| {
            let handles: Vec<_> = builders
                .iter_mut()
                .map(|builder| scope.spawn(|| builder.push_layer(&layer)))
                .collect();
            handles
                .into_iter()
                .try_for_each(|h| h.join().expect("a node's share could not be built"))
        })?;
    }
    Ok(builders
        .into_iter()
        .map(Qwen36NodeBuilder::finish)
        .collect::<std::result::Result<_, _>>()?)
}

/// The nodes of a ring of `nodes` (every one of them, in this process).
pub fn load_qwen36_ring(dir: &Path, nodes: usize) -> Result<Vec<Qwen36Node>> {
    load_qwen36_nodes(dir, nodes, &(0..nodes).collect::<Vec<_>>())
}

const BUNDLE_START: &[u8; 8] = b"MESHQ36\x01";
const BUNDLE_END: &[u8; 8] = b"MESHQ36.";
/// The largest header of a node's file this reader accepts.
const MAX_BUNDLE_HEADER: u32 = 1 << 20;

fn put_words(out: &mut impl Write, values: &[u16]) -> std::io::Result<()> {
    out.write_all(&(values.len() as u64).to_le_bytes())?;
    let mut bytes = Vec::with_capacity(1 << 16);
    for chunk in values.chunks(1 << 15) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|v| v.to_le_bytes()));
        out.write_all(&bytes)?;
    }
    Ok(())
}

fn put_floats(out: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    out.write_all(&(values.len() as u64).to_le_bytes())?;
    out.write_all(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

/// An array of `len` values of `N` bytes, refusing another length.
fn take<const N: usize, T>(
    input: &mut impl Read,
    len: usize,
    from: fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let mut count = [0_u8; 8];
    input.read_exact(&mut count)?;
    if u64::from_le_bytes(count) != len as u64 {
        return Err(format!(
            "the node's file has an array of {} values, {len} expected",
            u64::from_le_bytes(count)
        )
        .into());
    }
    let mut values = Vec::with_capacity(len);
    let mut bytes = vec![0_u8; (1 << 16) * N];
    while values.len() < len {
        let now = (len - values.len()).min(1 << 16) * N;
        input.read_exact(&mut bytes[..now])?;
        values.extend(bytes[..now].as_chunks::<N>().0.iter().map(|&b| from(b)));
    }
    Ok(values)
}

fn words(input: &mut impl Read, len: usize) -> Result<Vec<u16>> {
    take(input, len, u16::from_le_bytes)
}

fn floats(input: &mut impl Read, len: usize) -> Result<Vec<f32>> {
    take(input, len, f32::from_le_bytes)
}

fn put_layer(out: &mut impl Write, w: &Qwen36Layer) -> std::io::Result<()> {
    put_floats(out, &w.norm)?;
    put_floats(out, &w.experts_norm)?;
    match &w.mixer {
        MixerWeights::Linear(m) => {
            put_words(out, &m.in_qkv)?;
            put_words(out, &m.in_z)?;
            put_words(out, &m.in_a)?;
            put_words(out, &m.in_b)?;
            put_floats(out, &m.conv)?;
            put_floats(out, &m.a_log)?;
            put_floats(out, &m.dt_bias)?;
            put_floats(out, &m.out_norm)?;
            put_words(out, &m.out)?;
        }
        MixerWeights::Full(m) => {
            put_words(out, &m.q)?;
            put_words(out, &m.k)?;
            put_words(out, &m.v)?;
            put_words(out, &m.o)?;
            put_floats(out, &m.q_norm)?;
            put_floats(out, &m.k_norm)?;
        }
    }
    let e = &w.experts;
    put_words(out, &e.router)?;
    put_words(out, &e.gate_up)?;
    put_words(out, &e.down)?;
    put_words(out, &e.shared_gate)?;
    put_words(out, &e.shared_up)?;
    put_words(out, &e.shared_down)?;
    put_floats(out, &e.shared_scalar)
}

fn put_draft(out: &mut impl Write, w: &Qwen36MtpWeights) -> std::io::Result<()> {
    put_floats(out, &w.embedding_norm)?;
    put_floats(out, &w.hidden_norm)?;
    put_words(out, &w.join)?;
    put_layer(out, &w.layer)?;
    put_floats(out, &w.norm)
}

/// The share of layer `i` from a node's file; `cfg` is the share's sizes.
fn take_layer(input: &mut impl Read, cfg: &Qwen36Config, i: usize) -> Result<Qwen36Layer> {
    let h = cfg.hidden;
    let norm = floats(input, h)?;
    let experts_norm = floats(input, h)?;
    let mixer = match cfg.blocks[i] {
        Block::Linear => {
            let (channels, values, heads) =
                (cfg.conv_channels(), cfg.value_width(), cfg.value_heads);
            MixerWeights::Linear(LinearWeights {
                in_qkv: words(input, channels * h)?,
                in_z: words(input, values * h)?,
                in_a: words(input, heads * h)?,
                in_b: words(input, heads * h)?,
                conv: floats(input, channels * cfg.conv_kernel)?,
                a_log: floats(input, heads)?,
                dt_bias: floats(input, heads)?,
                out_norm: floats(input, cfg.value_dim)?,
                out: words(input, h * values)?,
            })
        }
        Block::Full => {
            let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
            MixerWeights::Full(FullWeights {
                q: words(input, 2 * q * h)?,
                k: words(input, kv * h)?,
                v: words(input, kv * h)?,
                o: words(input, h * q)?,
                q_norm: floats(input, cfg.head_dim)?,
                k_norm: floats(input, cfg.head_dim)?,
            })
        }
    };
    let (e, w, s) = (cfg.experts, cfg.width, cfg.shared_width);
    Ok(Qwen36Layer {
        norm,
        mixer,
        experts_norm,
        experts: ExpertsWeights {
            router: words(input, e * h)?,
            gate_up: words(input, e * 2 * w * h)?,
            down: words(input, e * h * w)?,
            shared_gate: words(input, s * h)?,
            shared_up: words(input, s * h)?,
            shared_down: words(input, h * s)?,
            shared_scalar: floats(input, h)?,
        },
    })
}

fn header(
    cfg: &Qwen36Config,
    me: usize,
    nodes: usize,
    split_embedding: bool,
    split_attention: bool,
    draft_head: bool,
) -> Value {
    serde_json::json!({
        "vocab": cfg.vocab, "hidden": cfg.hidden, "heads": cfg.heads, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "rotary_dim": cfg.rotary_dim, "rope_theta": cfg.rope_theta,
        "key_heads": cfg.key_heads, "value_heads": cfg.value_heads, "key_dim": cfg.key_dim, "value_dim": cfg.value_dim, "conv_kernel": cfg.conv_kernel,
        "experts": cfg.experts, "top_k": cfg.top_k, "width": cfg.width, "shared_width": cfg.shared_width, "eps": cfg.eps,
        "blocks": cfg.blocks.iter().map(|b| match b { Block::Linear => 'L', Block::Full => 'F' }).collect::<String>(),
        "me": me, "nodes": nodes, "split_embedding": split_embedding, "split_attention": split_attention, "draft_head": draft_head,
    })
}

/// A node's file's header back: the sizes of the whole model, the node's place, whether it holds only its rows of the embedding table.
fn read_header(v: &Value) -> Result<(Qwen36Config, usize, usize, bool)> {
    let n = |key: &str| number(v, key);
    let real = |key: &str| {
        v[key]
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| format!("the node's file has no number {key}"))
    };
    let blocks = v["blocks"]
        .as_str()
        .ok_or("the node's file has no list of layers")?
        .chars()
        .map(|c| match c {
            'L' => Ok(Block::Linear),
            'F' => Ok(Block::Full),
            _ => Err("the node's file has an unknown kind of layer"),
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let cfg = Qwen36Config {
        vocab: n("vocab")?,
        hidden: n("hidden")?,
        blocks,
        heads: n("heads")?,
        kv_heads: n("kv_heads")?,
        head_dim: n("head_dim")?,
        rotary_dim: n("rotary_dim")?,
        rope_theta: real("rope_theta")?,
        key_heads: n("key_heads")?,
        value_heads: n("value_heads")?,
        key_dim: n("key_dim")?,
        value_dim: n("value_dim")?,
        conv_kernel: n("conv_kernel")?,
        experts: n("experts")?,
        top_k: n("top_k")?,
        width: n("width")?,
        shared_width: n("shared_width")?,
        eps: real("eps")?,
    };
    cfg.validate()?;
    let split = v["split_embedding"]
        .as_bool()
        .ok_or("the node's file does not say what it holds of the embedding table")?;
    Ok((cfg, n("me")?, n("nodes")?, split))
}

/// The files of every node of a ring of `nodes` (`node-NN-of-MM.bundle` in `out_dir`), written in one pass over the checkpoint a layer at a time: each node's share of every layer in BF16, the final norm, its rows of the
/// output head and the embedding table (only its rows of it with `split_embedding`). `progress` is called after every layer with the layer's index.
pub fn write_qwen36_bundles(
    dir: &Path,
    nodes: usize,
    out_dir: &Path,
    split_embedding: bool,
    progress: impl FnMut(usize),
) -> Result<Qwen36Config> {
    write_qwen36_bundles_with(dir, nodes, out_dir, split_embedding, false, progress)
}

/// A checkpoint's draft head goes into the files too (each node's share of it, after its layers).
/// `write_qwen36_bundles`, with `split_attention` the files of nodes that split the full attention's positions among those of a key/value head: their full-attention layers hold every head of the group.
pub fn write_qwen36_bundles_with(
    dir: &Path,
    nodes: usize,
    out_dir: &Path,
    split_embedding: bool,
    split_attention: bool,
    mut progress: impl FnMut(usize),
) -> Result<Qwen36Config> {
    let Tables {
        cfg,
        ckpt,
        prefix,
        embed,
        norm,
        head,
    } = tables(dir)?;
    // the number of nodes is checked before any file is made
    share_config(&cfg, 0, nodes)?;
    if split_attention {
        split_attention_config(&cfg, 0, nodes)?;
    }
    std::fs::create_dir_all(out_dir)?;
    let draft_head = ckpt.contains("mtp.fc.weight");
    let rows = cfg.vocab / nodes * cfg.hidden;
    let mut files = Vec::with_capacity(nodes);
    for me in 0..nodes {
        let mut out = BufWriter::with_capacity(
            1 << 24,
            File::create(out_dir.join(format!("node-{me:02}-of-{nodes:02}.bundle")))?,
        );
        let head_json = serde_json::to_vec(&header(
            &cfg,
            me,
            nodes,
            split_embedding,
            split_attention,
            draft_head,
        ))?;
        out.write_all(BUNDLE_START)?;
        out.write_all(&(head_json.len() as u32).to_le_bytes())?;
        out.write_all(&head_json)?;
        put_words(
            &mut out,
            if split_embedding {
                &embed[me * rows..(me + 1) * rows]
            } else {
                &embed
            },
        )?;
        put_floats(&mut out, &norm)?;
        put_words(&mut out, &head[me * rows..(me + 1) * rows])?;
        files.push(out);
    }
    drop((embed, head));
    for i in 0..cfg.blocks.len() {
        let layer = load_layer(&ckpt, &cfg, prefix, i)?;
        for (me, out) in files.iter_mut().enumerate() {
            let cut = if split_attention {
                share_of_layer_split
            } else {
                share_of_layer
            };
            put_layer(out, &cut(&cfg, i, &layer, me, nodes)?)?;
        }
        progress(i);
    }
    if let Some(head) = load_qwen36_mtp(dir)? {
        for (me, out) in files.iter_mut().enumerate() {
            let share = if split_attention {
                share_of_draft_head_split(&cfg, &head, me, nodes)?
            } else {
                share_of_draft_head(&cfg, &head, me, nodes)?
            };
            put_draft(out, &share)?;
        }
    }
    for mut out in files {
        out.write_all(BUNDLE_END)?;
        out.flush()?;
    }
    Ok(cfg)
}

/// A node's file, open: its header read, its arrays still to be taken, in order.
struct NodeFile {
    path: PathBuf,
    input: BufReader<File>,
    /// The header as written, to compare the files that are read together.
    header: Value,
    cfg: Qwen36Config,
    me: usize,
    nodes: usize,
    split_embedding: bool,
    split_attention: bool,
    draft_head: bool,
    /// The sizes of its layers: of a split attention, the full-attention ones hold every head of the group.
    local: Qwen36Config,
    full: Qwen36Config,
}

impl NodeFile {
    fn open(path: &Path) -> Result<NodeFile> {
        let mut input = BufReader::with_capacity(1 << 24, File::open(path)?);
        let mut start = [0_u8; 12];
        input.read_exact(&mut start)?;
        if &start[..8] != BUNDLE_START {
            return Err(format!("{} is not the file of a Qwen node", path.display()).into());
        }
        let len = u32::from_le_bytes(start[8..].try_into().expect("four bytes"));
        if len > MAX_BUNDLE_HEADER {
            return Err(format!("the header of {} is {len} bytes", path.display()).into());
        }
        let mut head_json = vec![0_u8; len as usize];
        input.read_exact(&mut head_json)?;
        let header: Value = serde_json::from_slice(&head_json)?;
        let (cfg, me, nodes, split_embedding) = read_header(&header)?;
        // absent in files written before the attention could be split, and before the draft head went into them
        let split_attention = header["split_attention"].as_bool().unwrap_or(false);
        let draft_head = header["draft_head"].as_bool().unwrap_or(false);
        if me >= nodes {
            return Err("the node's file names a node beyond the ring".into());
        }
        let local = share_config(&cfg, me, nodes)?;
        let full = if split_attention {
            split_attention_config(&cfg, me, nodes)?.0
        } else {
            local.clone()
        };
        Ok(NodeFile {
            path: path.to_path_buf(),
            input,
            header,
            cfg,
            me,
            nodes,
            split_embedding,
            split_attention,
            draft_head,
            local,
            full,
        })
    }

    fn embed(&mut self) -> Result<Vec<u16>> {
        let rows = if self.split_embedding {
            self.cfg.vocab / self.nodes
        } else {
            self.cfg.vocab
        };
        words(&mut self.input, rows * self.cfg.hidden)
    }

    fn norm(&mut self) -> Result<Vec<f32>> {
        floats(&mut self.input, self.cfg.hidden)
    }

    fn head_rows(&mut self) -> Result<Vec<u16>> {
        words(
            &mut self.input,
            self.cfg.vocab / self.nodes * self.cfg.hidden,
        )
    }

    fn layer(&mut self, i: usize) -> Result<Qwen36Layer> {
        let sizes = if self.cfg.blocks[i] == Block::Full {
            &self.full
        } else {
            &self.local
        };
        take_layer(&mut self.input, sizes, i)
    }

    /// The node's share of the draft head, if the file has one (after its last layer).
    fn draft(&mut self) -> Result<Option<Qwen36MtpWeights>> {
        if !self.draft_head {
            return Ok(None);
        }
        let h = self.cfg.hidden;
        let one = Qwen36Config {
            blocks: vec![Block::Full],
            ..self.full.clone()
        };
        Ok(Some(Qwen36MtpWeights {
            embedding_norm: floats(&mut self.input, h)?,
            hidden_norm: floats(&mut self.input, h)?,
            join: words(&mut self.input, 2 * h * h)?,
            layer: take_layer(&mut self.input, &one, 0)?,
            norm: floats(&mut self.input, h)?,
        }))
    }

    fn end(&mut self) -> Result<()> {
        let mut end = [0_u8; 8];
        self.input.read_exact(&mut end)?;
        if &end != BUNDLE_END || self.input.read(&mut [0_u8])? != 0 {
            return Err(format!("{} does not end where it should", self.path.display()).into());
        }
        Ok(())
    }
}

/// The files one node of a ring is made from, read in step: its own file, or the files of the nodes of a finer ring whose shares make up its own (`join_shares_of_layer`).
struct NodeFiles {
    files: Vec<NodeFile>,
    cfg: Qwen36Config,
    me: usize,
    nodes: usize,
    split_attention: bool,
}

impl NodeFiles {
    /// `paths`: the file of node `me` of `nodes`, or those of nodes `me * k .. (me + 1) * k` of a ring of `k * nodes`, in that order. A share made of several files splits the full attention where a ring of `nodes`
    /// does and the files do, as the files written for that ring would.
    fn open(paths: &[PathBuf], me: usize, nodes: usize) -> Result<NodeFiles> {
        let files = paths
            .iter()
            .map(|p| NodeFile::open(p))
            .collect::<Result<Vec<_>>>()?;
        let k = files.len();
        let first = files.first().ok_or("no file of a node")?;
        // everything but the node's own number is the same in files that make one share
        let of_the_ring = |header: &Value| {
            let mut header = header.clone();
            if let Some(fields) = header.as_object_mut() {
                fields.remove("me");
            }
            header
        };
        for (j, file) in files.iter().enumerate() {
            if file.nodes != k * nodes || file.me != me * k + j {
                return Err(format!(
                    "{} is node {} of {}, not node {} of {}",
                    file.path.display(),
                    file.me,
                    file.nodes,
                    me * k + j,
                    k * nodes
                )
                .into());
            }
            if of_the_ring(&file.header) != of_the_ring(&first.header) {
                return Err(format!(
                    "{} and {} are not files of one ring",
                    first.path.display(),
                    file.path.display()
                )
                .into());
            }
        }
        let cfg = first.cfg.clone();
        share_config(&cfg, me, nodes)?;
        let split_attention = if k == 1 {
            first.split_attention
        } else {
            first.split_attention && splits_attention(&cfg, nodes)
        };
        Ok(NodeFiles {
            files,
            cfg,
            me,
            nodes,
            split_attention,
        })
    }

    /// The embedding table (or the node's rows of it), the final norm and the node's rows of the output head.
    fn tables(&mut self) -> Result<(Vec<u16>, Vec<f32>, Vec<u16>)> {
        let (mut embed, mut norm, mut head) = (Vec::new(), Vec::new(), Vec::new());
        for (j, file) in self.files.iter_mut().enumerate() {
            let part = file.embed()?;
            if j == 0 {
                embed = part;
            } else if file.split_embedding {
                embed.extend(part);
            } else if part != embed {
                return Err(
                    format!("{} holds another embedding table", file.path.display()).into(),
                );
            }
            let part = file.norm()?;
            if j == 0 {
                norm = part;
            } else if part
                .iter()
                .map(|v| v.to_bits())
                .ne(norm.iter().map(|v| v.to_bits()))
            {
                return Err(format!("{} holds another final norm", file.path.display()).into());
            }
            let part = file.head_rows()?;
            if j == 0 {
                head = part;
            } else {
                head.extend(part);
            }
        }
        Ok((embed, norm, head))
    }

    fn layer(&mut self, i: usize) -> Result<Qwen36Layer> {
        let mut parts = self
            .files
            .iter_mut()
            .map(|f| f.layer(i))
            .collect::<Result<Vec<_>>>()?;
        if parts.len() == 1 {
            return parts.pop().ok_or_else(|| "no layer".into());
        }
        Ok(join_shares_of_layer(
            &self.cfg,
            i,
            &parts.iter().collect::<Vec<_>>(),
            self.me,
            self.nodes,
            self.files[0].split_attention,
            self.split_attention,
        )?)
    }

    fn draft(&mut self) -> Result<Option<Qwen36MtpWeights>> {
        let mut parts = Vec::new();
        for file in &mut self.files {
            parts.extend(file.draft()?);
        }
        if self.files.len() == 1 || parts.is_empty() {
            return Ok(parts.pop());
        }
        Ok(Some(join_shares_of_draft_head(
            &self.cfg,
            &parts.iter().collect::<Vec<_>>(),
            self.me,
            self.nodes,
            self.files[0].split_attention,
            self.split_attention,
        )?))
    }

    fn end(&mut self) -> Result<()> {
        self.files.iter_mut().try_for_each(NodeFile::end)
    }

    /// The node, built a layer at a time.
    fn node(mut self) -> Result<Qwen36Node> {
        let (embed, norm, head) = self.tables()?;
        let mut builder = Qwen36NodeBuilder::from_shares(
            self.cfg.clone(),
            embed.into(),
            norm,
            &head,
            self.me,
            self.nodes,
        )?;
        if self.split_attention {
            builder = builder.split_attention()?;
        }
        drop(head);
        for i in 0..self.cfg.blocks.len() {
            builder.push_share(&self.layer(i)?)?;
        }
        let draft = self.draft()?;
        self.end()?;
        let mut node = builder.finish()?;
        if let Some(share) = draft {
            node.add_draft_share(&share)?;
        }
        Ok(node)
    }
}

/// A node from its file (`write_qwen36_bundles`).
pub fn load_qwen36_bundle(path: &Path) -> Result<Qwen36Node> {
    let file = NodeFile::open(path)?;
    let (me, nodes) = (file.me, file.nodes);
    drop(file);
    load_qwen36_bundles(&[path.to_path_buf()], me, nodes)
}

/// Node `me` of a ring of `nodes` from its own file, or from those of the nodes of a finer ring that make up its share (`qwen36_node_files`).
pub fn load_qwen36_bundles(paths: &[PathBuf], me: usize, nodes: usize) -> Result<Qwen36Node> {
    NodeFiles::open(paths, me, nodes)?.node()
}

/// The largest ring whose files are looked for by name.
const FINEST_RING: usize = 1024;

/// The files of the folder `dir` that node `me` of a ring of `nodes` is made from: its own (`node-NN-of-MM.bundle`), or else the files of the finer ring with the fewest nodes of which every one needed is there. So the
/// files of a ring of 16 serve rings of 16, 8, 4, 2 and 1, and a PC that holds them can take any place of any of those rings.
pub fn qwen36_node_files(dir: &Path, me: usize, nodes: usize) -> Result<Vec<PathBuf>> {
    if me >= nodes {
        return Err("the node is not of the ring".into());
    }
    let mut k = 1;
    while k * nodes <= FINEST_RING {
        let paths: Vec<PathBuf> = (me * k..(me + 1) * k)
            .map(|p| dir.join(format!("node-{p:02}-of-{:02}.bundle", k * nodes)))
            .collect();
        if paths.iter().all(|p| p.is_file()) {
            return Ok(paths);
        }
        k *= 2;
    }
    Err(format!("{} holds neither the file of node {me} of {nodes} nor every file of a finer ring that makes it up", dir.display()).into())
}

/// Writes the file of node `me` of a ring of `nodes` from the files of a finer ring (`paths`, as `qwen36_node_files` gives them), a layer at a time: the bytes `write_qwen36_bundles_with` writes from the checkpoint.
pub fn join_qwen36_bundles(paths: &[PathBuf], me: usize, nodes: usize, out: &Path) -> Result<()> {
    let mut files = NodeFiles::open(paths, me, nodes)?;
    let (split_embedding, draft_head) = (files.files[0].split_embedding, files.files[0].draft_head);
    let mut out = BufWriter::with_capacity(1 << 24, File::create(out)?);
    let head_json = serde_json::to_vec(&header(
        &files.cfg,
        me,
        nodes,
        split_embedding,
        files.split_attention,
        draft_head,
    ))?;
    out.write_all(BUNDLE_START)?;
    out.write_all(&(head_json.len() as u32).to_le_bytes())?;
    out.write_all(&head_json)?;
    let (embed, norm, head) = files.tables()?;
    put_words(&mut out, &embed)?;
    put_floats(&mut out, &norm)?;
    put_words(&mut out, &head)?;
    drop((embed, head));
    for i in 0..files.cfg.blocks.len() {
        put_layer(&mut out, &files.layer(i)?)?;
    }
    if let Some(share) = files.draft()? {
        put_draft(&mut out, &share)?;
    }
    files.end()?;
    out.write_all(BUNDLE_END)?;
    out.flush()?;
    Ok(())
}
