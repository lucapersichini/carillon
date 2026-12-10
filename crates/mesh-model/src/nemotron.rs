//! The weights of a Nemotron-H checkpoint (a directory of `*.safetensors` files and its `config.json`) read into the engine's `NemotronWeights`.
//!
//! The reader parses the header of every file itself and reads the bytes of one tensor at a time from its range, so the shards of the real model (13 files of about 4.9 GB, 63 GB in all) are never held whole: a file is
//! never read beyond the tensors asked for. `load_nemotron` asks for all of them (the model in one process, the tiny test checkpoint and the memory of a large node); a loader of one node's share of the tensors is built on `SafetensorsDir`.
//! The matrices are read as BF16 words (a float32 tensor is rounded to BF16), the small tensors as float32 (a BF16 tensor is widened).
use mesh_engine::nemotron::{
    AttentionWeights, ExpertWeights, LayerWeights, MambaWeights, MoeWeights, MtpWeights,
    NemotronBuilder, NemotronConfig, NemotronModel, NemotronWeights,
};
use mesh_engine::nemotron_ring::{BundleWriters, RingBuilder, RingNode, read_bundle};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The largest header of a safetensors file this reader accepts (the shards of the real model have about 300 KB).
const MAX_HEADER: u64 = 64 * 1024 * 1024;

/// Where a tensor is: its file, its type, its shape and the byte range of its data.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub file: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

/// The tensors of a directory of safetensors files, by name.
pub struct SafetensorsDir {
    tensors: HashMap<String, TensorInfo>,
}

impl SafetensorsDir {
    /// Reads the headers of every `*.safetensors` file of `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("no safetensors file in {}", dir.display()).into());
        }
        Self::from_files(files)
    }

    /// The tensors of one safetensors file.
    pub fn open_file(path: &Path) -> Result<Self> {
        Self::from_files(vec![path.to_path_buf()])
    }

    fn from_files(files: Vec<PathBuf>) -> Result<Self> {
        let mut tensors = HashMap::new();
        for path in files {
            let mut file = File::open(&path)?;
            let mut length = [0_u8; 8];
            file.read_exact(&mut length)?;
            let length = u64::from_le_bytes(length);
            if length > MAX_HEADER {
                return Err(format!("the header of {} is {length} bytes", path.display()).into());
            }
            let mut header = vec![0_u8; length as usize];
            file.read_exact(&mut header)?;
            let header: Value = serde_json::from_slice(&header)?;
            let base = 8 + length;
            for (name, entry) in header
                .as_object()
                .ok_or("a safetensors header is an object")?
            {
                if name == "__metadata__" {
                    continue;
                }
                let offsets = entry["data_offsets"]
                    .as_array()
                    .ok_or("a tensor has data offsets")?;
                let (start, end) = (
                    offsets
                        .first()
                        .and_then(Value::as_u64)
                        .ok_or("a tensor has a start offset")?,
                    offsets
                        .get(1)
                        .and_then(Value::as_u64)
                        .ok_or("a tensor has an end offset")?,
                );
                let shape = entry["shape"]
                    .as_array()
                    .ok_or("a tensor has a shape")?
                    .iter()
                    .map(|d| {
                        d.as_u64()
                            .map(|d| d as usize)
                            .ok_or("a dimension is a number")
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let info = TensorInfo {
                    file: path.clone(),
                    dtype: entry["dtype"]
                        .as_str()
                        .ok_or("a tensor has a type")?
                        .to_string(),
                    shape,
                    start: base + start,
                    end: base + end,
                };
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(format!("the tensor {name} is in two files").into());
                }
            }
        }
        Ok(Self { tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("the checkpoint has no tensor {name}").into())
    }

    /// The bytes of a tensor (read from its range of its file).
    pub fn bytes(&self, name: &str) -> Result<(&TensorInfo, Vec<u8>)> {
        let info = self.info(name)?;
        let mut file = File::open(&info.file)?;
        file.seek(SeekFrom::Start(info.start))?;
        let mut bytes = vec![0_u8; (info.end - info.start) as usize];
        file.read_exact(&mut bytes)?;
        Ok((info, bytes))
    }

    /// A tensor as float32 values (a BF16 or float32 tensor), checked to hold `len` of them.
    pub fn f32s(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let (info, bytes) = self.bytes(name)?;
        let values: Vec<f32> = match info.dtype.as_str() {
            "F32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect(),
            other => return Err(format!("{name} is {other}: float32 or BF16 expected").into()),
        };
        if values.len() != len {
            return Err(format!("{name} has {} values, {len} expected", values.len()).into());
        }
        Ok(values)
    }

    /// A matrix as BF16 words (a float32 tensor is rounded to nearest even), checked to hold `len` of them.
    pub fn bf16s(&self, name: &str, len: usize) -> Result<Vec<u16>> {
        let (info, bytes) = self.bytes(name)?;
        let values: Vec<u16> = match info.dtype.as_str() {
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect(),
            "F32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let bits = u32::from_le_bytes(*b);
                    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                })
                .collect(),
            other => return Err(format!("{name} is {other}: BF16 or float32 expected").into()),
        };
        if values.len() != len {
            return Err(format!("{name} has {} values, {len} expected", values.len()).into());
        }
        Ok(values)
    }

    /// An integer tensor (`I32`) as values, for the tests' token lists.
    pub fn i32s(&self, name: &str) -> Result<Vec<i32>> {
        let (info, bytes) = self.bytes(name)?;
        if info.dtype != "I32" {
            return Err(format!("{name} is {}: I32 expected", info.dtype).into());
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect())
    }
}

fn number(config: &Value, key: &str) -> Result<usize> {
    config[key]
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| format!("config.json has no number {key}").into())
}

/// The sizes of the model from its `config.json`, refusing the variants this reader does not implement (so that a checkpoint it would read wrongly is an error, not a wrong model).
pub fn nemotron_config(config: &Value) -> Result<NemotronConfig> {
    let text = |key: &str, want: &str| -> Result<()> {
        match config[key].as_str() {
            Some(v) if v == want => Ok(()),
            other => Err(format!("config.json {key} is {other:?}: {want} expected").into()),
        }
    };
    let flag = |key: &str| config[key].as_bool().unwrap_or(false);
    text("mamba_hidden_act", "silu")?;
    text("mlp_hidden_act", "relu2")?;
    for key in ["attention_bias", "mlp_bias", "mamba_proj_bias", "use_bias"] {
        if flag(key) {
            return Err(format!(
                "config.json {key}: biases on the projections are not implemented"
            )
            .into());
        }
    }
    if config["tie_word_embeddings"].as_bool().unwrap_or(false) {
        return Err("tied output embeddings are not implemented".into());
    }
    if number(config, "n_group")? != 1 || number(config, "topk_group")? != 1 {
        return Err(
            "grouped expert choice (n_group, topk_group above one) is not implemented".into(),
        );
    }
    let eps = config["layer_norm_epsilon"]
        .as_f64()
        .ok_or("config.json has no layer_norm_epsilon")?;
    if (eps - f64::from(mesh_engine::nemotron::NORM_EPS)).abs() > 1e-9 {
        return Err(format!("layer_norm_epsilon {eps}: the engine's norms use 1e-5").into());
    }
    if !flag("use_conv_bias") {
        return Err("a convolution without a bias is not implemented".into());
    }
    // the Nano names the layers in one string (`hybrid_override_pattern`); Nemotron 3.5 Lightning in a list (`layers_block_type`: mamba, moe, attention), with the same trunk
    if !config["moe_latent_size"].is_null() && config.get("moe_latent_size").is_some() {
        return Err(
            "config.json moe_latent_size: a latent mixture of experts is not implemented".into(),
        );
    }
    let pattern = match config["hybrid_override_pattern"].as_str() {
        Some(pattern) => pattern.to_string(),
        None => config["layers_block_type"]
            .as_array()
            .ok_or("config.json has neither hybrid_override_pattern nor layers_block_type")?
            .iter()
            .map(|block| match block.as_str() {
                Some("mamba") => Ok('M'),
                Some("moe") => Ok('E'),
                Some("attention") => Ok('*'),
                other => Err(format!(
                    "config.json layers_block_type has {other:?}: mamba, moe or attention expected"
                )),
            })
            .collect::<std::result::Result<String, String>>()?,
    };
    if pattern.chars().any(|c| !"M*E".contains(c)) {
        return Err(format!("the pattern {pattern} has blocks other than M, * and E").into());
    }
    if pattern.len() != number(config, "num_hidden_layers")? {
        return Err("the pattern and num_hidden_layers disagree".into());
    }
    Ok(NemotronConfig {
        hidden: number(config, "hidden_size")?,
        pattern,
        vocab: number(config, "vocab_size")?,
        mamba_heads: number(config, "mamba_num_heads")?,
        mamba_head_dim: number(config, "mamba_head_dim")?,
        ssm_state: number(config, "ssm_state_size")?,
        n_groups: number(config, "n_groups")?,
        conv_kernel: number(config, "conv_kernel")?,
        attention_heads: number(config, "num_attention_heads")?,
        kv_heads: number(config, "num_key_value_heads")?,
        attention_head_dim: number(config, "head_dim")?,
        experts: number(config, "n_routed_experts")?,
        top_k: number(config, "num_experts_per_tok")?,
        moe_width: number(config, "moe_intermediate_size")?,
        shared_width: number(config, "moe_shared_expert_intermediate_size")?,
        routed_scale: config["routed_scaling_factor"]
            .as_f64()
            .ok_or("config.json has no routed_scaling_factor")? as f32,
        norm_topk_prob: flag("norm_topk_prob"),
    })
}

/// A whole checkpoint: `config.json` and the weights of every layer, read from `dir`.
pub fn load_nemotron(dir: &Path) -> Result<(NemotronConfig, NemotronWeights)> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = nemotron_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    let weights = load_weights(&ckpt, &cfg)?;
    Ok((cfg, weights))
}

/// The weights of the model of `cfg` from the tensors of `ckpt`.
pub fn load_layer(ckpt: &SafetensorsDir, cfg: &NemotronConfig, i: usize) -> Result<LayerWeights> {
    let h = cfg.hidden;
    let letter = cfg
        .pattern
        .chars()
        .nth(i)
        .ok_or("a layer outside the pattern")?;
    {
        let (norm, mixer) = (
            ckpt.f32s(&format!("backbone.layers.{i}.norm.weight"), h)?,
            format!("backbone.layers.{i}.mixer."),
        );
        Ok(match letter {
            'M' => {
                let (inner, ch, k) = (
                    cfg.mamba_inner(),
                    cfg.mamba_conv_channels(),
                    cfg.conv_kernel,
                );
                LayerWeights::Mamba(MambaWeights {
                    norm,
                    in_proj: ckpt
                        .bf16s(&format!("{mixer}in_proj.weight"), cfg.mamba_in_rows() * h)?,
                    conv_w: ckpt.f32s(&format!("{mixer}conv1d.weight"), ch * k)?,
                    conv_b: ckpt.f32s(&format!("{mixer}conv1d.bias"), ch)?,
                    dt_bias: ckpt.f32s(&format!("{mixer}dt_bias"), cfg.mamba_heads)?,
                    a_log: ckpt.f32s(&format!("{mixer}A_log"), cfg.mamba_heads)?,
                    d: ckpt.f32s(&format!("{mixer}D"), cfg.mamba_heads)?,
                    gated_norm: ckpt.f32s(&format!("{mixer}norm.weight"), inner)?,
                    out_proj: ckpt.bf16s(&format!("{mixer}out_proj.weight"), h * inner)?,
                })
            }
            '*' => {
                let (q, kv) = (
                    cfg.attention_heads * cfg.attention_head_dim,
                    cfg.kv_heads * cfg.attention_head_dim,
                );
                LayerWeights::Attention(AttentionWeights {
                    norm,
                    wq: ckpt.bf16s(&format!("{mixer}q_proj.weight"), q * h)?,
                    wk: ckpt.bf16s(&format!("{mixer}k_proj.weight"), kv * h)?,
                    wv: ckpt.bf16s(&format!("{mixer}v_proj.weight"), kv * h)?,
                    wo: ckpt.bf16s(&format!("{mixer}o_proj.weight"), h * q)?,
                })
            }
            _ => {
                let expert = |prefix: String, width: usize| -> Result<ExpertWeights> {
                    Ok(ExpertWeights {
                        up: ckpt.bf16s(&format!("{prefix}up_proj.weight"), width * h)?,
                        down: ckpt.bf16s(&format!("{prefix}down_proj.weight"), h * width)?,
                    })
                };
                LayerWeights::Moe(MoeWeights {
                    norm,
                    router: ckpt.f32s(&format!("{mixer}gate.weight"), cfg.experts * h)?,
                    router_bias: ckpt
                        .f32s(&format!("{mixer}gate.e_score_correction_bias"), cfg.experts)?,
                    experts: (0..cfg.experts)
                        .map(|e| expert(format!("{mixer}experts.{e}."), cfg.moe_width))
                        .collect::<Result<_>>()?,
                    shared: expert(format!("{mixer}shared_experts."), cfg.shared_width)?,
                })
            }
        })
    }
}

/// The draft layer of Nemotron 3.5 Lightning (`mtp.layers.0` and `mtp.layers.1`), or `None` for a checkpoint without one (the Nano).
pub fn load_mtp(ckpt: &SafetensorsDir, cfg: &NemotronConfig) -> Result<Option<MtpWeights>> {
    if !ckpt.contains("mtp.layers.0.eh_proj.weight") {
        return Ok(None);
    }
    let h = cfg.hidden;
    let (q, kv) = (
        cfg.attention_heads * cfg.attention_head_dim,
        cfg.kv_heads * cfg.attention_head_dim,
    );
    let (a, e) = ("mtp.layers.0.mixer.", "mtp.layers.1.mixer.");
    let expert = |prefix: String, width: usize| -> Result<ExpertWeights> {
        Ok(ExpertWeights {
            up: ckpt.bf16s(&format!("{prefix}up_proj.weight"), width * h)?,
            down: ckpt.bf16s(&format!("{prefix}down_proj.weight"), h * width)?,
        })
    };
    Ok(Some(MtpWeights {
        eh_proj: ckpt.bf16s("mtp.layers.0.eh_proj.weight", h * 2 * h)?,
        enorm: ckpt.f32s("mtp.layers.0.enorm.weight", h)?,
        hnorm: ckpt.f32s("mtp.layers.0.hnorm.weight", h)?,
        attention: AttentionWeights {
            norm: ckpt.f32s("mtp.layers.0.norm.weight", h)?,
            wq: ckpt.bf16s(&format!("{a}q_proj.weight"), q * h)?,
            wk: ckpt.bf16s(&format!("{a}k_proj.weight"), kv * h)?,
            wv: ckpt.bf16s(&format!("{a}v_proj.weight"), kv * h)?,
            wo: ckpt.bf16s(&format!("{a}o_proj.weight"), h * q)?,
        },
        moe: MoeWeights {
            norm: ckpt.f32s("mtp.layers.1.norm.weight", h)?,
            router: ckpt.f32s(&format!("{e}gate.weight"), cfg.experts * h)?,
            router_bias: ckpt.f32s(&format!("{e}gate.e_score_correction_bias"), cfg.experts)?,
            experts: (0..cfg.experts)
                .map(|i| expert(format!("{e}experts.{i}."), cfg.moe_width))
                .collect::<Result<_>>()?,
            shared: expert(format!("{e}shared_experts."), cfg.shared_width)?,
        },
        final_norm: ckpt.f32s("mtp.layers.1.final_layernorm.weight", h)?,
    }))
}

/// The weights of the model of `cfg` from the tensors of `ckpt`, every layer held at once.
pub fn load_weights(ckpt: &SafetensorsDir, cfg: &NemotronConfig) -> Result<NemotronWeights> {
    let h = cfg.hidden;
    let layers = (0..cfg.pattern.len())
        .map(|i| load_layer(ckpt, cfg, i))
        .collect::<Result<Vec<_>>>()?;
    Ok(NemotronWeights {
        embed: ckpt.bf16s("backbone.embeddings.weight", cfg.vocab * h)?,
        layers,
        norm_f: ckpt.f32s("backbone.norm_f.weight", h)?,
        head: ckpt.bf16s("lm_head.weight", cfg.vocab * h)?,
    })
}

/// The model itself, built layer by layer as the tensors are read (the raw weights of one layer are held beside the model, never all of them): the way to load the real model (63 GB in 13 shards) in a node's memory.
/// `progress` is called after every layer with the layer's index.
pub fn load_nemotron_model(
    dir: &Path,
    mut progress: impl FnMut(usize),
) -> Result<(NemotronConfig, NemotronModel)> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = nemotron_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    let h = cfg.hidden;
    let mut builder = NemotronBuilder::new(
        cfg.clone(),
        ckpt.bf16s("backbone.embeddings.weight", cfg.vocab * h)?,
        ckpt.f32s("backbone.norm_f.weight", h)?,
        ckpt.bf16s("lm_head.weight", cfg.vocab * h)?,
    )?;
    for i in 0..cfg.pattern.len() {
        builder.push_layer(load_layer(&ckpt, &cfg, i)?)?;
        progress(i);
    }
    let mut model = builder.finish()?;
    // Nemotron 3.5 Lightning has a draft layer (MTP) in the same checkpoint; the Nano has none
    if let Some(mtp) = load_mtp(&ckpt, &cfg)? {
        model.set_mtp(mtp)?;
    }
    Ok((cfg, model))
}

/// The nodes `which` of a ring of `nodes` nodes, built layer by layer as the tensors are read: each node keeps only its share of every layer (a 16th of the real model's 63 GB), the raw weights of one layer are
/// held beside the nodes and dropped. One PC reads the whole checkpoint to keep its share (`which` of one node); a process that holds the whole ring (a test, a big machine) passes them all and reads it once.
/// `progress` is called after every layer with the layer's index.
pub fn load_ring_nodes(
    dir: &Path,
    nodes: usize,
    which: &[usize],
    mut progress: impl FnMut(usize),
) -> Result<(NemotronConfig, Vec<RingNode>)> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = nemotron_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    let h = cfg.hidden;
    let head = ckpt.bf16s("lm_head.weight", cfg.vocab * h)?;
    let mut builder = RingBuilder::new(
        cfg.clone(),
        ckpt.bf16s("backbone.embeddings.weight", cfg.vocab * h)?,
        ckpt.f32s("backbone.norm_f.weight", h)?,
        &head,
        nodes,
        which,
    )?;
    drop(head);
    for (i, letter) in cfg.pattern.chars().enumerate() {
        if letter == 'E' {
            // the experts one at a time: the raw weights of the whole layer (2.6 GB) are never held
            let mixer = format!("backbone.layers.{i}.mixer.");
            let mut layer = builder.begin_moe(
                ckpt.f32s(&format!("backbone.layers.{i}.norm.weight"), h)?,
                ckpt.f32s(&format!("{mixer}gate.weight"), cfg.experts * h)?,
                ckpt.f32s(&format!("{mixer}gate.e_score_correction_bias"), cfg.experts)?,
            )?;
            let expert = |prefix: String, width: usize| -> Result<ExpertWeights> {
                Ok(ExpertWeights {
                    up: ckpt.bf16s(&format!("{prefix}up_proj.weight"), width * h)?,
                    down: ckpt.bf16s(&format!("{prefix}down_proj.weight"), h * width)?,
                })
            };
            for e in 0..cfg.experts {
                layer.add_expert(&expert(format!("{mixer}experts.{e}."), cfg.moe_width)?)?;
            }
            layer.set_shared(&expert(
                format!("{mixer}shared_experts."),
                cfg.shared_width,
            )?)?;
            builder.finish_moe(layer)?;
        } else {
            builder.push_layer(load_layer(&ckpt, &cfg, i)?)?;
        }
        progress(i);
    }
    // Nemotron 3.5 Lightning's draft layer (MTP), when the checkpoint has one: every node keeps its share of it
    if let Some(mtp) = load_mtp(&ckpt, &cfg)? {
        builder.set_mtp(&mtp)?;
    }
    Ok((cfg, builder.finish()?))
}

/// The bundles of EVERY node of a ring of `nodes` nodes (`node-NN-of-MM.bundle` in `out_dir`), written in one pass over the checkpoint a layer at a time: each node's sixteenth of every layer, in BF16, with the whole embedding
/// table, the final norm and its rows of the output head (`mesh_engine::nemotron_ring::BundleWriters`). `progress` is called after every layer with the layer's index. Returns the model's configuration.
pub fn write_ring_bundles(
    dir: &Path,
    nodes: usize,
    out_dir: &Path,
    mut progress: impl FnMut(usize),
) -> Result<NemotronConfig> {
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg = nemotron_config(&config)?;
    let ckpt = SafetensorsDir::open(dir)?;
    let h = cfg.hidden;
    std::fs::create_dir_all(out_dir)?;
    let writers = (0..nodes)
        .map(|me| {
            File::create(out_dir.join(format!("node-{me:02}-of-{nodes:02}.bundle")))
                .map(|f| std::io::BufWriter::with_capacity(1 << 24, f))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let head = ckpt.bf16s("lm_head.weight", cfg.vocab * h)?;
    let embed = ckpt.bf16s("backbone.embeddings.weight", cfg.vocab * h)?;
    let norm_f = ckpt.f32s("backbone.norm_f.weight", h)?;
    let mut bundles = BundleWriters::new(cfg.clone(), &embed, &norm_f, &head, writers)?;
    drop((head, embed));
    for (i, letter) in cfg.pattern.chars().enumerate() {
        if letter == 'E' {
            let mixer = format!("backbone.layers.{i}.mixer.");
            let mut layer = bundles.begin_moe(
                ckpt.f32s(&format!("backbone.layers.{i}.norm.weight"), h)?,
                ckpt.f32s(&format!("{mixer}gate.weight"), cfg.experts * h)?,
                ckpt.f32s(&format!("{mixer}gate.e_score_correction_bias"), cfg.experts)?,
            )?;
            let expert = |prefix: String, width: usize| -> Result<ExpertWeights> {
                Ok(ExpertWeights {
                    up: ckpt.bf16s(&format!("{prefix}up_proj.weight"), width * h)?,
                    down: ckpt.bf16s(&format!("{prefix}down_proj.weight"), h * width)?,
                })
            };
            for e in 0..cfg.experts {
                layer.add_expert(&expert(format!("{mixer}experts.{e}."), cfg.moe_width)?)?;
            }
            layer.set_shared(&expert(
                format!("{mixer}shared_experts."),
                cfg.shared_width,
            )?)?;
            bundles.finish_moe(layer)?;
        } else {
            bundles.push_layer(&load_layer(&ckpt, &cfg, i)?)?;
        }
        progress(i);
    }
    // Nemotron 3.5 Lightning's draft layer (MTP), when the checkpoint has one: after the layers, in every bundle (a bundle of the Nano has none and ends at once)
    if let Some(mtp) = load_mtp(&ckpt, &cfg)? {
        bundles.push_mtp(&mtp)?;
    }
    bundles.finish()?;
    Ok(cfg)
}

/// A node from its bundle (`write_ring_bundles`).
pub fn load_ring_bundle(path: &Path) -> Result<(NemotronConfig, RingNode)> {
    let mut reader = std::io::BufReader::with_capacity(1 << 24, File::open(path)?);
    let node = read_bundle(&mut reader)?;
    Ok((node.config().clone(), node))
}
