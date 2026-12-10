//! Pinned full-checkpoint loader for the opt-in cloud experiment.
use super::bundles::{MIB, hash, load_layer, names, open};
use mesh_engine::{
    AttentionConfig, CausalAttention, OutputHead, RmsNorm, Tensor, gated::RoutingNormalization,
};
use mesh_model::{Checkpoint, DecoderLayer, DecoderStack, Result, TextTokenizer, TokenizerLimits};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

/// Everything about a model that the loader, the resident binaries and the converter used to have written in as OLMoE's numbers (ADR 0098).
/// A manifest of schema `mesh-olmoe-full-v1` is OLMoE's; one of schema `mesh-full-v2` carries its description, which must be that of a
/// pinned model (`ModelSpec::pinned`) to the last value; the only other model accepted is a test model, and only with `MESH_MOE_TEST_MODEL=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    pub model: String,
    pub revision: String,
    pub tokenizer_sha256: String,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The width of one expert.
    pub intermediate: usize,
    /// Experts in each layer.
    pub experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    /// One norm of the width of a head for every head of the query and the key (Qwen3), or one over the whole projection (OLMoE).
    pub qk_norm_per_head: bool,
    /// The selected experts' weights sum to one (`norm_topk_prob`), or keep the mass of the whole bank.
    pub selected_softmax: bool,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub max_positions: usize,
    /// The token that ends a generation.
    pub eos_token: Option<u32>,
}
pub const V1: &str = "mesh-olmoe-full-v1";
pub const V2: &str = "mesh-full-v2";
/// The dense weights of the session peer (attention, head, embeddings) may not exceed this: a sanity bound on a manifest, not a plan.
const DENSE_LIMIT: usize = 6 * 1024 * MIB;
impl ModelSpec {
    pub fn olmoe() -> Self {
        Self {
            model: "allenai/OLMoE-1B-7B-0924".into(),
            revision: "6d84c48581ece794365f2b8e9cfb043c68ade9c5".into(),
            tokenizer_sha256: "a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40"
                .into(),
            layers: 16,
            hidden: 2048,
            heads: 16,
            kv_heads: 16,
            head_dim: 128,
            intermediate: 1024,
            experts: 64,
            top_k: 8,
            vocab: 50304,
            qk_norm_per_head: false,
            selected_softmax: false,
            rope_theta: 10000.,
            rms_norm_eps: 1e-5,
            max_positions: 4096,
            eos_token: Some(50279),
        }
    }
    pub fn qwen3_30b_a3b() -> Self {
        Self {
            model: "Qwen/Qwen3-30B-A3B".into(),
            revision: "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39".into(),
            tokenizer_sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
                .into(),
            layers: 48,
            hidden: 2048,
            heads: 32,
            kv_heads: 4,
            head_dim: 128,
            intermediate: 768,
            experts: 128,
            top_k: 8,
            vocab: 151936,
            qk_norm_per_head: true,
            selected_softmax: true,
            rope_theta: 1_000_000.,
            rms_norm_eps: 1e-6,
            max_positions: 40960,
            eos_token: Some(151645),
        }
    }
    /// The models whose identity and description are pinned.
    pub fn pinned() -> [Self; 2] {
        [Self::olmoe(), Self::qwen3_30b_a3b()]
    }
    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn total_experts(&self) -> usize {
        self.layers * self.experts
    }
    pub fn routing(&self) -> RoutingNormalization {
        if self.selected_softmax {
            RoutingNormalization::SelectedSoftmax
        } else {
            RoutingNormalization::FullSoftmax
        }
    }
    pub fn normalization_name(&self) -> &'static str {
        if self.selected_softmax {
            "selected-softmax"
        } else {
            "full-softmax"
        }
    }
    /// The width of the query norm and of the key norm.
    fn norm_widths(&self) -> (usize, usize) {
        if self.qk_norm_per_head {
            (self.head_dim, self.head_dim)
        } else {
            (self.query_width(), self.kv_width())
        }
    }
    /// What the session peer holds as dense weights, in bytes: the norms and the routers in F32, the attention matrices, the head and the
    /// embedding table as BF16 words (`bf16`) or F32, the embedding table in F32 either way.
    pub fn dense_bytes(&self, bf16: bool) -> usize {
        let (query_norm, key_norm) = self.norm_widths();
        let norms_router = self.layers
            * (2 * self.hidden + query_norm + key_norm + self.experts * self.hidden)
            * 4;
        let attention = self.layers * (2 * self.query_width() + 2 * self.kv_width()) * self.hidden;
        let table = self.vocab * self.hidden;
        let word = if bf16 { 2 } else { 4 };
        // The head in the dense words, the embedding table in F32 whatever they are.
        norms_router + attention * word + table * word + table * 4 + self.hidden * 4
    }
    /// The model a manifest of schema V2 describes; `test_model` allows the one model that is not pinned, `authored-test`.
    fn describe(m: &Value, test_model: bool) -> Result<Self> {
        let text = |key: &str| -> Result<String> {
            Ok(m[key]
                .as_str()
                .ok_or_else(|| format!("manifest: {key}"))?
                .to_owned())
        };
        let d = &m["model_spec"];
        let number = |key: &str, max: usize| -> Result<usize> {
            let n = usize::try_from(
                d[key]
                    .as_u64()
                    .ok_or_else(|| format!("model_spec: {key}"))?,
            )?;
            if n == 0 || n > max {
                return Err(format!("model_spec: {key} out of range").into());
            }
            Ok(n)
        };
        let real = |key: &str| -> Result<f32> {
            let x = d[key]
                .as_f64()
                .ok_or_else(|| format!("model_spec: {key}"))? as f32;
            if !x.is_finite() || x <= 0. {
                return Err(format!("model_spec: {key}").into());
            }
            Ok(x)
        };
        let spec = Self {
            model: text("model")?,
            revision: text("revision")?,
            tokenizer_sha256: text("tokenizer_sha256")?,
            layers: number("layers", 256)?,
            hidden: number("hidden", 65536)?,
            heads: number("heads", 128)?,
            kv_heads: number("kv_heads", 128)?,
            head_dim: number("head_dim", 1024)?,
            intermediate: number("intermediate", 65536)?,
            experts: number("experts", 4096)?,
            top_k: number("top_k", 64)?,
            vocab: number("vocab", 1 << 20)?,
            qk_norm_per_head: match d["qk_norm"].as_str() {
                Some("head") => true,
                Some("whole") => false,
                _ => return Err("model_spec: qk_norm".into()),
            },
            selected_softmax: match d["normalization"].as_str() {
                Some("selected-softmax") => true,
                Some("full-softmax") => false,
                _ => return Err("model_spec: normalization".into()),
            },
            rope_theta: real("rope_theta")?,
            rms_norm_eps: real("rms_norm_eps")?,
            max_positions: number("max_positions", 1 << 20)?,
            eos_token: None,
        };
        if !spec.heads.is_multiple_of(spec.kv_heads)
            || !spec.head_dim.is_multiple_of(2)
            || spec.top_k > spec.experts
        {
            return Err("model_spec: impossible geometry".into());
        }
        // A pinned model must be exactly the description that is pinned (the end-of-text token is not in the manifest).
        for pinned in Self::pinned() {
            if (&pinned.model, &pinned.revision, &pinned.tokenizer_sha256)
                == (&spec.model, &spec.revision, &spec.tokenizer_sha256)
            {
                if (Self {
                    eos_token: None,
                    ..pinned.clone()
                }) != spec
                {
                    return Err("model_spec differs from the pinned model".into());
                }
                return Ok(pinned);
            }
        }
        // Anything else is a test model, on purpose.
        if spec.model != "authored-test" || !test_model {
            return Err("unsupported full checkpoint manifest: the model is not pinned".into());
        }
        Ok(spec)
    }
}

pub struct Model {
    #[allow(dead_code)] // read by the resident binaries; this module is shared
    pub spec: ModelSpec,
    pub embeddings: Tensor,
    pub stack: DecoderStack,
    pub head: OutputHead,
    pub tokenizer: TextTokenizer,
    pub dense_bytes: usize,
    /// Attention and vocabulary projections hold the original BF16 words (half the bytes per token).
    #[allow(dead_code)] // read by resident-generate only; this module is shared
    pub dense_bf16: bool,
}
#[allow(dead_code)] // read by the owner's row loaders; this module is shared
pub fn read_manifest(root: &Path) -> Result<Value> {
    Ok(read_model(root)?.0)
}
/// The manifest of a converted checkpoint and the model it describes. The identity of the model is pinned, the description is checked
/// against the catalog the manifest names by digest, and the layers are as many as the model has.
pub fn read_model(root: &Path) -> Result<(Value, ModelSpec)> {
    read_model_with(
        root,
        std::env::var("MESH_MOE_TEST_MODEL").as_deref() == Ok("1"),
    )
}
fn read_model_with(root: &Path, test_model: bool) -> Result<(Value, ModelSpec)> {
    let mut bytes = Vec::new();
    File::open(root.join("full-checkpoint.json"))?
        .take((MIB + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MIB {
        return Err("manifest byte limit".into());
    }
    let m: Value = serde_json::from_slice(&bytes)?;
    let spec = match m["schema"].as_str() {
        Some(V1) => ModelSpec::olmoe(),
        Some(V2) => ModelSpec::describe(&m, test_model)?,
        _ => return Err("unsupported full checkpoint manifest".into()),
    };
    if m["model"] != spec.model.as_str()
        || m["revision"] != spec.revision.as_str()
        || m["tokenizer_sha256"] != spec.tokenizer_sha256.as_str()
        || m["layers"]
            .as_array()
            .is_none_or(|v| v.len() != spec.layers)
    {
        return Err("unsupported full checkpoint manifest".into());
    }
    let mut catalog = Vec::new();
    File::open(root.join("catalog.json"))?
        .take((mesh_model::CATALOG_LIMIT + 1) as u64)
        .read_to_end(&mut catalog)?;
    if catalog.len() > mesh_model::CATALOG_LIMIT
        || Sha256::digest(&catalog).as_slice() != hash(&m["catalog_sha256"])?
    {
        return Err("catalog identity mismatch".into());
    }
    let c: Value = serde_json::from_slice(&catalog)?;
    let size = |key: &str| c[key].as_u64().map(|n| n as usize);
    if c["normalization"] != spec.normalization_name()
        || size("input_size") != Some(spec.hidden)
        || size("hidden_size") != Some(spec.intermediate)
        || size("total_experts") != Some(spec.total_experts())
        || size("top_k") != Some(spec.top_k)
    {
        return Err("catalog does not describe the model".into());
    }
    Ok((m, spec))
}
/// Attention projections as original BF16 words; norms and the router stay F32 (small).
fn load_layer_bf16(
    root: &Path,
    oracle: &Value,
    index: usize,
    spec: &ModelSpec,
) -> Result<DecoderLayer> {
    let norm_file = open(
        root,
        &oracle["norms"],
        &format!("layer-{index}-norms.safetensors"),
    )?;
    let norm_bytes = 4 * spec.hidden.max(spec.query_width());
    let mut norms = names(&oracle["norms"], 4)?
        .iter()
        .map(|n| {
            Ok(RmsNorm::new(
                norm_file.vector(n, norm_bytes)?,
                spec.rms_norm_eps,
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    drop(norm_file);
    let key_norm = norms.pop().ok_or("missing k norm")?;
    let query_norm = norms.pop().ok_or("missing q norm")?;
    let post_norm = norms.pop().ok_or("missing post norm")?;
    let input_norm = norms.pop().ok_or("missing input norm")?;
    let projections = open(
        root,
        &oracle["attention"],
        &format!("layer-{index}-attention.safetensors"),
    )?
    .bf16_matrices(&names(&oracle["attention"], 4)?, 64 * MIB)?;
    let attention = CausalAttention::new_bf16(
        AttentionConfig {
            query_heads: spec.heads,
            kv_heads: spec.kv_heads,
            rope_theta: spec.rope_theta,
            max_positions: spec.max_positions.min(4096),
        },
        projections.try_into().map_err(|_| "projection count")?,
        Some(query_norm),
        Some(key_norm),
    )?;
    let router = open(
        root,
        &oracle["router"],
        &format!("layer-{index}-router.safetensors"),
    )?
    .matrices(
        &names(&oracle["router"], 1)?,
        MIB.max(spec.experts * spec.hidden * 4),
    )?
    .pop()
    .ok_or("missing router")?;
    if router.rows() != spec.experts || router.cols() != spec.hidden {
        return Err("router shape mismatch".into());
    }
    DecoderLayer::new(
        attention,
        input_norm,
        post_norm,
        router,
        spec.top_k,
        spec.routing(),
    )
}
impl Model {
    /// Widened F32 dense weights, as the earlier cloud examples (OLMoE only).
    #[allow(dead_code)] // used by cloud-generate; this module is shared
    pub fn open(root: &Path) -> Result<Self> {
        Self::open_dense(root, false)
    }
    pub fn open_dense(root: &Path, bf16: bool) -> Result<Self> {
        let (m, spec) = read_model(root)?;
        if !bf16 && spec != ModelSpec::olmoe() {
            return Err("the F32 dense path covers OLMoE only; use the BF16 words".into());
        }
        let dense_bytes = spec.dense_bytes(bf16);
        if dense_bytes > DENSE_LIMIT {
            return Err("dense payload budget".into());
        }
        let stack = DecoderStack::new(
            m["layers"]
                .as_array()
                .ok_or("missing layers")?
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    if bf16 {
                        load_layer_bf16(root, l, i, &spec)
                    } else {
                        load_layer(root, l, i)
                    }
                })
                .collect::<Result<Vec<_>>>()?,
        )?;
        // The table and the head are one file each: as large as the vocabulary says, and no larger.
        let table = spec.vocab * spec.hidden;
        let source = |d: &Value, name: &str| -> Result<Checkpoint> {
            if d["file"] != name {
                return Err("noncanonical full source".into());
            }
            Checkpoint::open(&root.join(name), hash(&d["sha256"])?, table * 2 + MIB)
        };
        let d = &m["embeddings"];
        let embeddings = source(d, "embeddings.safetensors")?
            .matrices(&names(d, 1)?, table * 4 + MIB)?
            .pop()
            .ok_or("missing embeddings")?;
        if embeddings.rows() != spec.vocab || embeddings.cols() != spec.hidden {
            return Err("embedding shape".into());
        }
        let d = &m["head"];
        let s = source(d, "output.safetensors")?;
        let selected = names(d, 2)?;
        let norm = RmsNorm::new(s.vector(selected[0], 4 * spec.hidden)?, spec.rms_norm_eps)?;
        let head = if bf16 {
            let weights = s
                .bf16_matrices(&[selected[1]], table * 2 + MIB)?
                .pop()
                .ok_or("missing head")?;
            if weights.rows() != spec.vocab || weights.cols() != spec.hidden {
                return Err("head shape".into());
            }
            OutputHead::new_bf16(norm, weights)?
        } else {
            let weights = s
                .matrices(&[selected[1]], table * 4 + MIB)?
                .pop()
                .ok_or("missing head")?;
            if weights.rows() != spec.vocab || weights.cols() != spec.hidden {
                return Err("head shape".into());
            }
            OutputHead::new(norm, weights)?
        };
        let tokenizer = TextTokenizer::open(
            &root.join("tokenizer.json"),
            hash(&m["tokenizer_sha256"])?,
            // A prompt of up to 4,095 tokens with the attention by heads (ADR 0100): about 32 KiB of text at most; the generation bounds the prompt of every other path itself.
            TokenizerLimits {
                max_input_bytes: 32768,
                max_tokens: 4096,
                max_decoded_bytes: 65536,
                model_vocabulary_size: spec.vocab,
            },
        )?;
        Ok(Self {
            spec,
            embeddings,
            stack,
            head,
            tokenizer,
            dense_bytes,
            dense_bf16: bf16,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn manifest(spec: &ModelSpec) -> Value {
        json!({"schema": V2, "model": spec.model, "revision": spec.revision, "tokenizer_sha256": spec.tokenizer_sha256,
            "model_spec": {"layers": spec.layers, "hidden": spec.hidden, "heads": spec.heads, "kv_heads": spec.kv_heads, "head_dim": spec.head_dim,
                "intermediate": spec.intermediate, "experts": spec.experts, "top_k": spec.top_k, "vocab": spec.vocab,
                "qk_norm": if spec.qk_norm_per_head {"head"} else {"whole"}, "normalization": spec.normalization_name(),
                "rope_theta": spec.rope_theta, "rms_norm_eps": spec.rms_norm_eps, "max_positions": spec.max_positions}})
    }

    #[test]
    fn olmoe_is_what_the_loader_had_written_in() {
        let s = ModelSpec::olmoe();
        // The budgets of the earlier loader, as it wrote them.
        let norms_router = 16 * (4 * 2048 * 4 + 64 * 2048 * 4);
        assert_eq!(
            s.dense_bytes(true),
            norms_router
                + 16 * 4 * 2048 * 2048 * 2
                + 50304 * 2048 * 2
                + 50304 * 2048 * 4
                + 2048 * 4
        );
        assert_eq!(
            s.dense_bytes(false),
            norms_router + 16 * 4 * 2048 * 2048 * 4 + 2 * 50304 * 2048 * 4 + 2048 * 4
        );
        assert_eq!(
            (s.total_experts(), s.query_width(), s.kv_width()),
            (1024, 2048, 2048)
        );
        assert_eq!(s.routing() as u8, RoutingNormalization::FullSoftmax as u8);
        assert!(s.dense_bytes(true) < 2 * 1024 * MIB);
    }

    #[test]
    fn qwen3_has_the_numbers_of_its_published_config() {
        let s = ModelSpec::qwen3_30b_a3b();
        assert_eq!(
            (s.query_width(), s.kv_width(), s.total_experts()),
            (4096, 512, 6144)
        );
        assert!(s.qk_norm_per_head && s.selected_softmax);
        // 48 layers of attention in BF16 (36.7 MiB each), the head in BF16 and the embedding table in F32.
        let attention = 48 * (2 * 4096 + 2 * 512) * 2048 * 2;
        assert!(s.dense_bytes(true) > attention + 151936 * 2048 * 6);
        assert!(
            s.dense_bytes(true) < DENSE_LIMIT,
            "the dense weights of the session peer fit the bound"
        );
        // The same description in a manifest is the pinned model; the end-of-text token is not in the manifest.
        assert_eq!(ModelSpec::describe(&manifest(&s), false).unwrap(), s);
    }

    #[test]
    fn a_pinned_model_cannot_be_redescribed_and_an_unpinned_one_is_a_test_only() {
        let s = ModelSpec::qwen3_30b_a3b();
        for (key, value) in [
            ("layers", json!(47)),
            ("experts", json!(64)),
            ("head_dim", json!(64)),
            ("normalization", json!("full-softmax")),
            ("qk_norm", json!("whole")),
            ("rope_theta", json!(10000.)),
            ("vocab", json!(151935)),
            ("top_k", json!(4)),
        ] {
            let mut m = manifest(&s);
            m["model_spec"][key] = value;
            assert!(ModelSpec::describe(&m, true).is_err(), "{key}");
        }
        let mut other = ModelSpec {
            model: "authored-test".into(),
            revision: "1".into(),
            tokenizer_sha256: "0".repeat(64),
            ..s.clone()
        };
        other.layers = 2;
        other.experts = 8;
        assert!(
            ModelSpec::describe(&manifest(&other), false).is_err(),
            "a test model needs MESH_MOE_TEST_MODEL"
        );
        let accepted = ModelSpec::describe(&manifest(&other), true).unwrap();
        assert_eq!(
            (accepted.layers, accepted.experts, accepted.eos_token),
            (2, 8, None)
        );
        let mut named = manifest(&other);
        named["model"] = json!("someone/else");
        assert!(
            ModelSpec::describe(&named, true).is_err(),
            "only authored-test is a test model"
        );
        let mut odd = manifest(&other);
        odd["model_spec"]["heads"] = json!(6);
        odd["model_spec"]["kv_heads"] = json!(4);
        assert!(
            ModelSpec::describe(&odd, true).is_err(),
            "heads that the key heads do not divide"
        );
    }

    #[test]
    fn the_manifest_must_agree_with_the_catalog_it_names() {
        let s = ModelSpec {
            model: "authored-test".into(),
            revision: "1".into(),
            tokenizer_sha256: "0".repeat(64),
            layers: 1,
            experts: 4,
            top_k: 2,
            hidden: 8,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            intermediate: 4,
            vocab: 8,
            ..ModelSpec::qwen3_30b_a3b()
        };
        let dir = std::env::temp_dir().join(format!("mesh-model-spec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let catalog = |normalization: &str, experts: usize| {
            serde_json::to_vec(&json!({"format": "mesh-gated-catalog-v1", "normalization": normalization, "input_size": 8, "hidden_size": 4,
                "total_experts": experts, "top_k": 2})).unwrap()
        };
        let write = |catalog: &[u8], layers: usize| {
            let mut m = manifest(&s);
            m["layers"] = json!(vec![json!({}); layers]);
            m["catalog_sha256"] = json!(format!("{:x}", Sha256::digest(catalog)));
            std::fs::write(dir.join("catalog.json"), catalog).unwrap();
            std::fs::write(
                dir.join("full-checkpoint.json"),
                serde_json::to_vec(&m).unwrap(),
            )
            .unwrap();
        };
        write(&catalog("selected-softmax", 4), 1);
        let (_, read) = read_model_with(&dir, true).unwrap();
        assert_eq!((read.layers, read.experts, read.total_experts()), (1, 4, 4));
        assert!(
            read_model_with(&dir, false).is_err(),
            "a test model needs the switch"
        );
        write(&catalog("full-softmax", 4), 1);
        assert!(
            read_model_with(&dir, true).is_err(),
            "the catalog normalizes the other way"
        );
        write(&catalog("selected-softmax", 8), 1);
        assert!(
            read_model_with(&dir, true).is_err(),
            "the catalog has other experts"
        );
        write(&catalog("selected-softmax", 4), 2);
        assert!(
            read_model_with(&dir, true).is_err(),
            "the manifest has other layers"
        );
        write(&catalog("selected-softmax", 4), 1);
        std::fs::write(
            dir.join("catalog.json"),
            [catalog("selected-softmax", 4), b" ".to_vec()].concat(),
        )
        .unwrap();
        assert!(
            read_model_with(&dir, true).is_err(),
            "the catalog is not the one the manifest names"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
