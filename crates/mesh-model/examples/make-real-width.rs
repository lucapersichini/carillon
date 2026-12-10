//! A Nemotron-H checkpoint at the REAL widths and the real tensor names with random weights and a pattern of the caller's choice (default `M*E`: one Mamba-2, one attention, one mixture of 128 experts), for the rehearsals
//! that need the model's real shapes without its 63 GB (the loader, the split into the nodes of a ring, the integer kernel at the real sizes). The vocabulary can be made smaller (`--vocab`, a multiple of the ring's size).
//!
//! `cargo run --release -p mesh-model --example make-real-width -- REAL_CONFIG_DIR OUT_DIR [--pattern M*E] [--vocab 16384]`
//! REAL_CONFIG_DIR holds the real `config.json`; OUT_DIR gets a patched `config.json` and one `model.safetensors`.
use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 24
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() & 0xFF_FFFF) as f32 / (1u32 << 23) as f32 - 1.
    }
}

fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    // round to nearest even
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

enum Kind {
    /// BF16, values scaled to about unit variance over `cols`.
    Matrix(usize),
    /// BF16 around 1.
    Norm,
    /// BF16 with the given scale.
    Scaled(f32),
    /// f32 with the given scale.
    F32(f32),
    /// f32, `log(1 + 15 u)`.
    ALog,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (real, out) = (
        PathBuf::from(args.next().ok_or("REAL_CONFIG_DIR")?),
        PathBuf::from(args.next().ok_or("OUT_DIR")?),
    );
    let (mut pattern, mut vocab) = ("M*E".to_string(), None);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--pattern" => pattern = value,
            "--vocab" => vocab = Some(value.parse::<usize>()?),
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let mut cfg: Value = serde_json::from_slice(&std::fs::read(real.join("config.json"))?)?;
    let get = |k: &str| -> usize { cfg[k].as_u64().unwrap_or_else(|| panic!("{k}")) as usize };
    let (h, heads, hd, st, groups, k) = (
        get("hidden_size"),
        get("mamba_num_heads"),
        get("mamba_head_dim"),
        get("ssm_state_size"),
        get("n_groups"),
        get("conv_kernel"),
    );
    let (nh, nkv, ahd) = (
        get("num_attention_heads"),
        get("num_key_value_heads"),
        get("head_dim"),
    );
    let (e, w, s) = (
        get("n_routed_experts"),
        get("moe_intermediate_size"),
        get("moe_shared_expert_intermediate_size"),
    );
    let v = vocab.unwrap_or_else(|| get("vocab_size"));
    let (inner, ch) = (heads * hd, heads * hd + 2 * groups * st);
    let in_rows = 2 * inner + 2 * groups * st + heads;
    cfg["num_hidden_layers"] = Value::from(pattern.len());
    cfg["hybrid_override_pattern"] = Value::from(pattern.clone());
    cfg["vocab_size"] = Value::from(v);
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

    // the tensors, in file order
    let mut tensors: Vec<(String, Vec<usize>, Kind)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, kind: Kind| tensors.push((name, shape, kind));
    add(
        "backbone.embeddings.weight".into(),
        vec![v, h],
        Kind::Scaled(0.7),
    );
    add("backbone.norm_f.weight".into(), vec![h], Kind::Norm);
    add("lm_head.weight".into(), vec![v, h], Kind::Matrix(h));
    for (i, letter) in pattern.chars().enumerate() {
        add(
            format!("backbone.layers.{i}.norm.weight"),
            vec![h],
            Kind::Norm,
        );
        let p = format!("backbone.layers.{i}.mixer.");
        match letter {
            'M' => {
                add(
                    format!("{p}in_proj.weight"),
                    vec![in_rows, h],
                    Kind::Matrix(h),
                );
                add(
                    format!("{p}conv1d.weight"),
                    vec![ch, 1, k],
                    Kind::Scaled(0.4),
                );
                add(format!("{p}conv1d.bias"), vec![ch], Kind::Scaled(0.1));
                add(format!("{p}dt_bias"), vec![heads], Kind::F32(0.5));
                add(format!("{p}A_log"), vec![heads], Kind::ALog);
                add(format!("{p}D"), vec![heads], Kind::F32(1.));
                add(format!("{p}norm.weight"), vec![inner], Kind::Norm);
                add(
                    format!("{p}out_proj.weight"),
                    vec![h, inner],
                    Kind::Matrix(inner),
                );
            }
            '*' => {
                add(
                    format!("{p}q_proj.weight"),
                    vec![nh * ahd, h],
                    Kind::Matrix(h),
                );
                add(
                    format!("{p}k_proj.weight"),
                    vec![nkv * ahd, h],
                    Kind::Matrix(h),
                );
                add(
                    format!("{p}v_proj.weight"),
                    vec![nkv * ahd, h],
                    Kind::Matrix(h),
                );
                add(
                    format!("{p}o_proj.weight"),
                    vec![h, nh * ahd],
                    Kind::Matrix(nh * ahd),
                );
            }
            'E' => {
                add(format!("{p}gate.weight"), vec![e, h], Kind::F32(0.6));
                add(
                    format!("{p}gate.e_score_correction_bias"),
                    vec![e],
                    Kind::F32(0.1),
                );
                for x in 0..e {
                    add(
                        format!("{p}experts.{x}.up_proj.weight"),
                        vec![w, h],
                        Kind::Matrix(h),
                    );
                    add(
                        format!("{p}experts.{x}.down_proj.weight"),
                        vec![h, w],
                        Kind::Matrix(w),
                    );
                }
                add(
                    format!("{p}shared_experts.up_proj.weight"),
                    vec![s, h],
                    Kind::Matrix(h),
                );
                add(
                    format!("{p}shared_experts.down_proj.weight"),
                    vec![h, s],
                    Kind::Matrix(s),
                );
            }
            other => {
                return Err(format!("the pattern has the letters M, * and E, not {other}").into());
            }
        }
    }
    let bytes = |shape: &[usize], kind: &Kind| -> usize {
        shape.iter().product::<usize>()
            * if matches!(kind, Kind::F32(_) | Kind::ALog) {
                4
            } else {
                2
            }
    };
    let mut header = serde_json::Map::new();
    let mut offset = 0;
    for (name, shape, kind) in &tensors {
        let n = bytes(shape, kind);
        let dtype = if matches!(kind, Kind::F32(_) | Kind::ALog) {
            "F32"
        } else {
            "BF16"
        };
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}),
        );
        offset += n;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut file = std::io::BufWriter::with_capacity(
        1 << 24,
        std::fs::File::create(out.join("model.safetensors"))?,
    );
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    let mut rng = Rng(3);
    let mut chunk: Vec<u8> = Vec::with_capacity(1 << 22);
    for (_, shape, kind) in &tensors {
        let n: usize = shape.iter().product();
        let mut done = 0;
        while done < n {
            let take = (n - done).min(1 << 20);
            chunk.clear();
            for _ in 0..take {
                match kind {
                    Kind::Matrix(cols) => {
                        chunk.extend_from_slice(
                            &bf16(rng.unit() * 3_f32.sqrt() / (*cols as f32).sqrt()).to_le_bytes(),
                        );
                    }
                    Kind::Norm => {
                        chunk.extend_from_slice(&bf16(1. + 0.1 * rng.unit()).to_le_bytes())
                    }
                    Kind::Scaled(scale) => {
                        chunk.extend_from_slice(&bf16(scale * rng.unit()).to_le_bytes())
                    }
                    Kind::F32(scale) => {
                        chunk.extend_from_slice(&(scale * rng.unit()).to_le_bytes())
                    }
                    Kind::ALog => {
                        let u = (rng.unit() + 1.) / 2.;
                        chunk.extend_from_slice(&(1. + 15. * u).ln().to_le_bytes());
                    }
                }
            }
            file.write_all(&chunk)?;
            done += take;
        }
    }
    file.flush()?;
    println!(
        "wrote {} tensors, {:.2} GB, pattern {pattern}, vocabulary {v}",
        tensors.len(),
        offset as f64 / 1e9
    );
    Ok(())
}
