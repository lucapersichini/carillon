//! Immutable local real-weight catalog; network callers supply IDs, never paths.
use crate::{
    CacheMetrics, CachePayload, CatalogProfile, Checkpoint, ExpertCache, ExpertCacheKey,
    ExpertLoadProfile, Result, execute_sparse, profile::measure,
};
use mesh_engine::{
    Route, Tensor,
    gated::{GatedExpert, GatedKernel, RoutingNormalization, route},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

/// The most bytes of a `catalog.json`: about 250 per expert, so 1 MiB held OLMoE's 1,024 experts and 8 MiB holds Qwen3's 6,144 with room.
pub const CATALOG_LIMIT: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct CatalogShape {
    pub input: usize,
    pub hidden: usize,
    pub experts: usize,
    pub top_k: usize,
}

struct Entry {
    digest: [u8; 32],
    names: Vec<String>,
}
pub struct RealCatalog {
    root: PathBuf,
    shape: CatalogShape,
    /// How the weights of the selected experts are normalized, as the catalog declares it: `full-softmax` keeps the mass of the whole bank
    /// (OLMoE), `selected-softmax` makes the selected weights sum to one (Qwen3, `norm_topk_prob`).
    normalization: RoutingNormalization,
    id: [u8; 32],
    router: Arc<Tensor>,
    entries: BTreeMap<usize, Entry>,
    cache: ExpertCache<CatalogWeights>,
    source_limit: usize,
    expert_bytes: usize,
    declared_bf16: bool,
    /// The setting of the low-bit copies the expert files of this catalog hold (`expert_dtype: lowbit`), when they are copies and not BF16 weights.
    #[cfg(feature = "bf16-cpu")]
    copy: Option<mesh_engine::bf16::select::LowBitSetting>,
    profile: Option<Box<CatalogProfile>>,
    source_scratch: Option<Vec<u8>>,
    resident: Option<Box<residency::ResidentState>>,
    #[cfg(feature = "faer-cpu")]
    adaptive: Option<Box<crate::adaptive::State>>,
}
enum CatalogWeights {
    F32(GatedExpert),
    #[cfg(feature = "bf16-cpu")]
    Bf16(mesh_engine::bf16::Bf16GatedExpert),
}
impl CachePayload for CatalogWeights {
    fn cache_payload_bytes(&self) -> Result<usize> {
        match self {
            Self::F32(e) => Ok(e.payload_bytes()?),
            #[cfg(feature = "bf16-cpu")]
            Self::Bf16(e) => Ok(e.resident_bytes()?),
        }
    }
}
enum Execution {
    Fixed(GatedKernel),
    #[cfg(feature = "faer-cpu")]
    Adaptive,
}
fn digest(value: &Value) -> Result<[u8; 32]> {
    let s = value.as_str().ok_or("missing digest")?;
    if s.len() != 64 || !s.is_ascii() {
        return Err("invalid SHA256".into());
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)?;
    }
    Ok(out)
}
fn entry(value: &Value, count: usize) -> Result<Entry> {
    let values = value["names"].as_array().ok_or("missing matrix names")?;
    if values.len() != count {
        return Err("invalid matrix selection".into());
    }
    let mut names = Vec::new();
    for v in values {
        let s = v.as_str().ok_or("invalid matrix name")?;
        if s.is_empty() || s.len() > 256 || names.iter().any(|n| n == s) {
            return Err("invalid/duplicate matrix name".into());
        }
        names.push(s.to_owned());
    }
    Ok(Entry {
        digest: digest(&value["sha256"])?,
        names,
    })
}
fn load(
    root: &Path,
    file: &str,
    entry: &Entry,
    source_limit: usize,
    decoded_limit: usize,
) -> Result<Vec<Tensor>> {
    load_profiled(root, file, entry, source_limit, decoded_limit, None, None)
}
fn load_profiled(
    root: &Path,
    file: &str,
    entry: &Entry,
    source_limit: usize,
    decoded_limit: usize,
    mut profile: Option<&mut ExpertLoadProfile>,
    scratch: Option<&mut Vec<u8>>,
) -> Result<Vec<Tensor>> {
    let mut temporary = Vec::new();
    let scratch = scratch.unwrap_or(&mut temporary);
    let checkpoint = Checkpoint::open_profiled_reusing(
        &root.join(file),
        entry.digest,
        source_limit,
        scratch,
        profile.as_deref_mut(),
    )?;
    let decoded = checkpoint.matrices_profiled(
        &entry.names.iter().map(String::as_str).collect::<Vec<_>>(),
        decoded_limit,
        profile,
    );
    checkpoint.recycle_source(scratch);
    decoded
}
impl RealCatalog {
    pub fn open(root: &Path, source_limit: usize, cache_budget: usize) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(root.join("catalog.json"))?
            .take(CATALOG_LIMIT as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > CATALOG_LIMIT {
            return Err("catalog byte limit exceeded".into());
        }
        let v: Value = serde_json::from_slice(&bytes)?;
        if v["format"] != "mesh-gated-catalog-v1" {
            return Err("unsupported real catalog".into());
        }
        let normalization = match v["normalization"].as_str() {
            Some("full-softmax") => RoutingNormalization::FullSoftmax,
            Some("selected-softmax") => RoutingNormalization::SelectedSoftmax,
            _ => return Err("unsupported real catalog".into()),
        };
        for key in ["model", "revision"] {
            let s = v[key].as_str().ok_or("missing provenance")?;
            if s.is_empty() || s.len() > 256 {
                return Err("invalid provenance".into());
            }
        }
        let size = |key: &str, max: usize| -> Result<usize> {
            let n = usize::try_from(v[key].as_u64().ok_or("missing shape")?)?;
            if n == 0 || n > max {
                return Err("invalid catalog shape".into());
            }
            Ok(n)
        };
        let shape = CatalogShape {
            input: size("input_size", 65536)?,
            hidden: size("hidden_size", 65536)?,
            // Flat ids over all the layers: 1,024 for OLMoE, 6,144 for Qwen3-30B-A3B (48 layers of 128).
            experts: size("total_experts", 16384)?,
            top_k: size("top_k", 16)?,
        };
        if shape.top_k > shape.experts {
            return Err("invalid top-k".into());
        }
        let declared_bf16 = match v.get("expert_dtype") {
            None => false,
            Some(Value::String(s)) if s == "f32" => false,
            Some(Value::String(s)) if s == "bf16" => true,
            Some(Value::String(s)) if s == "lowbit" => true,
            _ => return Err("unsupported declared expert dtype".into()),
        };
        // A catalog of low-bit copies says so, and what setting they are (ADR 0097, ninth test); no other catalog may carry the key.
        let copies = v.get("expert_dtype").and_then(Value::as_str) == Some("lowbit");
        if copies != v.get("expert_copy").is_some() {
            return Err("expert_copy goes with expert_dtype lowbit and only with it".into());
        }
        #[cfg(feature = "bf16-cpu")]
        let copy = if copies {
            let c = &v["expert_copy"];
            if c["format"] != crate::COPY_FORMAT {
                return Err("unsupported expert copy format".into());
            }
            let setting = mesh_engine::bf16::select::LowBitSetting::parse(
                c["setting"].as_str().ok_or("missing expert copy setting")?,
            )?;
            Some(setting)
        } else {
            None
        };
        #[cfg(not(feature = "bf16-cpu"))]
        if copies {
            return Err("a catalog of low-bit copies needs the bf16-cpu feature".into());
        }
        let expert_bytes = shape
            .input
            .checked_mul(shape.hidden)
            .and_then(|n| n.checked_mul(12))
            .ok_or("expert size overflow")?;
        let router_bytes = shape
            .input
            .checked_mul(shape.experts)
            .and_then(|n| n.checked_mul(4))
            .ok_or("router size overflow")?;
        if router_bytes > 128 * 1024 * 1024 || expert_bytes > 256 * 1024 * 1024 {
            return Err("decoded catalog limits exceeded".into());
        }
        let mut matrices = load(
            root,
            "router.safetensors",
            &entry(&v["router"], 1)?,
            source_limit,
            router_bytes,
        )?;
        let router = matrices.pop().ok_or("missing router")?;
        if router.rows() != shape.experts || router.cols() != shape.input {
            return Err("router shape mismatch".into());
        }
        let map = v["experts"].as_object().ok_or("missing experts")?;
        if map.is_empty() || map.len() > shape.experts {
            return Err("invalid expert catalog count".into());
        }
        let mut entries = BTreeMap::new();
        for (name, value) in map {
            let id: usize = name.parse()?;
            if id >= shape.experts || name != &id.to_string() {
                return Err("invalid expert ID".into());
            }
            entries.insert(id, entry(value, 3)?);
        }
        let mut hasher = Sha256::new();
        hasher.update(b"mesh-real-swiglu-f32-catalog-v1");
        hasher.update(&bytes);
        // Every immutable descriptor has at most one cached entry per storage
        // representation. Keep metadata bounded without a hidden 64-expert cap
        // defeating an explicitly admitted RAM budget on larger catalogs.
        let variants = if cfg!(feature = "bf16-cpu") { 2 } else { 1 };
        let entry_limit = entries
            .len()
            .checked_mul(variants)
            .ok_or("catalog cache entry bound overflow")?
            .min(crate::cache::MAX_CACHE_ENTRIES);
        Ok(Self {
            root: root.to_owned(),
            shape,
            normalization,
            id: hasher.finalize().into(),
            router: Arc::new(router),
            entries,
            cache: ExpertCache::new(cache_budget, entry_limit)?,
            source_limit,
            expert_bytes,
            declared_bf16,
            #[cfg(feature = "bf16-cpu")]
            copy,
            profile: None,
            source_scratch: Some(Vec::new()),
            resident: None,
            #[cfg(feature = "faer-cpu")]
            adaptive: None,
        })
    }
    pub fn shape(&self) -> CatalogShape {
        self.shape
    }
    /// Metadata safety bound, separate from the configured weight-byte budget.
    pub fn cache_entry_limit(&self) -> usize {
        self.cache.entry_limit()
    }
    /// Reuse one source allocation across misses, never its authentication.
    /// Enabled by default; disabling immediately releases retained scratch.
    /// Source scratch is separate from the decoded weight-payload allowance.
    pub fn set_source_buffer_reuse(&mut self, enabled: bool) {
        self.source_scratch = enabled.then(Vec::new);
    }
    pub fn source_buffer_capacity(&self) -> usize {
        self.source_scratch.as_ref().map_or(0, Vec::capacity)
    }
    /// Manifest declaration only: actual dtype is authenticated/checked on load.
    pub fn original_bf16_declared(&self) -> bool {
        self.declared_bf16
    }
    /// The setting of the low-bit copies this catalog's expert files hold, if they are copies (they were shipped, not built from BF16 weights here).
    #[cfg(feature = "bf16-cpu")]
    pub fn expert_copy(&self) -> Option<mesh_engine::bf16::select::LowBitSetting> {
        self.copy
    }
    pub(crate) fn contains_expert(&self, id: usize) -> bool {
        self.entries.contains_key(&id)
    }
    pub fn model_id(&self) -> [u8; 32] {
        self.id
    }
    pub fn expert_ids(&self) -> Vec<u32> {
        self.entries.keys().map(|id| *id as u32).collect()
    }
    pub fn metrics(&self) -> CacheMetrics {
        self.cache.metrics()
    }
    /// Read-only census, no inference, selection or cache/profile mutation.
    /// Admission precedes file loading; every selected bundle is authenticated.
    pub fn audit_reuse(
        &self,
        id: usize,
        limits: crate::ReuseAuditLimits,
    ) -> Result<crate::ReuseAudit> {
        limits.admit(self.shape.input, self.shape.hidden)?;
        let e = self.entries.get(&id).ok_or("expert absent from catalog")?;
        let mut tensors = load(
            &self.root,
            &format!("expert-{id}.safetensors"),
            e,
            self.source_limit,
            self.expert_bytes,
        )?;
        let down = tensors.pop().ok_or("missing down")?;
        let up = tensors.pop().ok_or("missing up")?;
        let gate = tensors.pop().ok_or("missing gate")?;
        if gate.rows() != self.shape.hidden
            || gate.cols() != self.shape.input
            || up.rows() != self.shape.hidden
            || up.cols() != self.shape.input
            || down.rows() != self.shape.input
            || down.cols() != self.shape.hidden
        {
            return Err("expert shape mismatch".into());
        }
        crate::audit_expert_reuse(&GatedExpert::new(gate, up, down)?, limits)
    }
    /// Explicit process-local opt-in. Reconfiguration creates a fresh decision
    /// namespace; None disables/drops it. Ordinary execution is unchanged.
    #[cfg(feature = "faer-cpu")]
    pub fn set_adaptive(&mut self, config: Option<crate::AdaptiveConfig>) -> Result<()> {
        let next = config
            .map(|c| crate::adaptive::State::new(self.id, c).map(Box::new))
            .transpose()?;
        self.adaptive = next;
        Ok(())
    }
    #[cfg(feature = "faer-cpu")]
    pub fn adaptive_metrics(&self) -> Option<crate::AdaptiveMetrics> {
        self.adaptive
            .as_deref()
            .map(crate::adaptive::State::metrics)
    }
    #[cfg(feature = "faer-cpu")]
    pub fn adaptive_context(&self) -> Option<[u8; 32]> {
        self.adaptive
            .as_deref()
            .map(crate::adaptive::State::context)
    }
    #[cfg(feature = "faer-cpu")]
    pub fn adaptive_decision(&self, id: usize) -> Result<Option<crate::AdaptiveChoice>> {
        let e = self.entries.get(&id).ok_or("expert absent from catalog")?;
        let key = ExpertCacheKey::new(
            id,
            e.digest,
            &e.names.iter().map(String::as_str).collect::<Vec<_>>(),
        )?;
        Ok(self.adaptive.as_deref().and_then(|s| s.decision(key)))
    }
    #[cfg(feature = "faer-cpu")]
    pub fn execute_adaptive(&mut self, id: usize, input: &[f32]) -> Result<Vec<f32>> {
        if self.adaptive.is_none() {
            return Err("adaptive catalog execution is disabled".into());
        }
        self.execute_inner(id, input, Execution::Adaptive)
    }
    #[cfg(feature = "faer-cpu")]
    pub fn infer_adaptive(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        if self.adaptive.is_none() {
            return Err("adaptive catalog execution is disabled".into());
        }
        let router = Arc::clone(&self.router);
        Ok(execute_sparse(
            &router,
            input,
            self.shape.top_k,
            self.normalization,
            1024 * 1024,
            |id, x| self.execute_adaptive(id, x),
        )?
        .output)
    }
    /// Start a fresh profiling epoch, or disable clocks and discard its counters.
    /// Does not clear cache entries/metrics or alter numerical/integrity policy.
    /// Expert operations only: catalog/router opening and routing are excluded.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profile = enabled.then(|| Box::new(CatalogProfile::default()));
    }
    pub fn profile(&self) -> Option<CatalogProfile> {
        self.profile.as_deref().copied()
    }
    pub fn routes(&self, input: &[f32]) -> Result<Vec<Route>> {
        Ok(route(
            &self.router,
            input,
            self.shape.top_k,
            self.normalization,
            1024 * 1024,
        )?)
    }
    pub fn execute(&mut self, id: usize, input: &[f32]) -> Result<Vec<f32>> {
        self.execute_with_kernel(id, input, GatedKernel::Reference)
    }
    /// Per-call numerical policy over the same verified cache entry and budgets.
    /// Backend choice does not alter weight identity, residency or loading rules.
    pub fn execute_with_kernel(
        &mut self,
        id: usize,
        input: &[f32],
        kernel: GatedKernel,
    ) -> Result<Vec<f32>> {
        self.execute_inner(id, input, Execution::Fixed(kernel))
    }
    fn execute_inner(
        &mut self,
        id: usize,
        input: &[f32],
        execution: Execution,
    ) -> Result<Vec<f32>> {
        if input.len() != self.shape.input || input.iter().any(|x| !x.is_finite()) {
            return Err("invalid real input".into());
        }
        #[cfg(feature = "bf16-cpu")]
        if self.copy.is_some() {
            return Err("a catalog of low-bit copies runs the BF16 backend only".into());
        }
        match execution {
            Execution::Fixed(k) => self.check_resident(id, crate::SelectedExpertBackend::F32(k))?,
            #[cfg(feature = "faer-cpu")]
            Execution::Adaptive if self.resident.is_some() => {
                return Err("resident catalog requires its sealed fixed policy".into());
            }
            #[cfg(feature = "faer-cpu")]
            Execution::Adaptive => {}
        }
        let e = self.entries.get(&id).ok_or("expert absent from catalog")?;
        let key = ExpertCacheKey::new(
            id,
            e.digest,
            &e.names.iter().map(String::as_str).collect::<Vec<_>>(),
        )?;
        let root = &self.root;
        let shape = self.shape;
        let limit = self.source_limit;
        let bytes = self.expert_bytes;
        let scratch = self.source_scratch.as_mut();
        #[cfg(feature = "faer-cpu")]
        let adaptive = self.adaptive.as_deref_mut();
        let (access, load, compute) = match self.profile.as_deref_mut() {
            Some(p) => (
                Some(&mut p.cache_access),
                Some(&mut p.load),
                Some(&mut p.expert_compute),
            ),
            None => (None, None, None),
        };
        let expert = measure(access, || {
            self.cache.get_or_load(key, bytes, || {
                let mut tensors = load_profiled(
                    root,
                    &format!("expert-{id}.safetensors"),
                    e,
                    limit,
                    bytes,
                    load,
                    scratch,
                )?;
                let down = tensors.pop().ok_or("missing down")?;
                let up = tensors.pop().ok_or("missing up")?;
                let gate = tensors.pop().ok_or("missing gate")?;
                if gate.rows() != shape.hidden
                    || gate.cols() != shape.input
                    || up.rows() != shape.hidden
                    || up.cols() != shape.input
                    || down.rows() != shape.input
                    || down.cols() != shape.hidden
                {
                    return Err("expert shape mismatch".into());
                }
                Ok(CatalogWeights::F32(GatedExpert::new(gate, up, down)?))
            })
        })?;
        // The cache key binds the representation; a mismatch is an invariant
        // failure, never an implicit conversion or numerical fallback.
        #[cfg(not(feature = "bf16-cpu"))]
        let CatalogWeights::F32(expert) = expert;
        #[cfg(feature = "bf16-cpu")]
        let expert = match expert {
            CatalogWeights::F32(e) => e,
            _ => return Err("F32 cache representation mismatch".into()),
        };
        measure(compute, || match execution {
            Execution::Fixed(kernel) => {
                Ok(expert.execute_with_kernel(input, 1024 * 1024, kernel)?)
            }
            #[cfg(feature = "faer-cpu")]
            Execution::Adaptive => adaptive
                .ok_or("adaptive execution disabled")?
                .execute(key, expert, input),
        })
    }
    pub fn infer(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        self.infer_with_kernel(input, GatedKernel::Reference)
    }
    pub fn infer_with_policy(
        &mut self,
        input: &[f32],
        policy: crate::ExpertPolicy,
    ) -> Result<Vec<f32>> {
        let router = Arc::clone(&self.router);
        Ok(execute_sparse(
            &router,
            input,
            self.shape.top_k,
            self.normalization,
            1024 * 1024,
            |id, x| self.execute_policy(id, x, policy),
        )?
        .output)
    }
    /// Explicit fixed F32 numerical policy; default infer remains Reference.
    pub fn infer_with_kernel(&mut self, input: &[f32], kernel: GatedKernel) -> Result<Vec<f32>> {
        let router = Arc::clone(&self.router);
        Ok(execute_sparse(
            &router,
            input,
            self.shape.top_k,
            self.normalization,
            1024 * 1024,
            |id, x| self.execute_with_kernel(id, x, kernel),
        )?
        .output)
    }
}

#[path = "catalog_residency.rs"]
mod residency;
#[cfg(feature = "bf16-cpu")]
pub use residency::ResidentExperts;
pub use residency::ResidentReport;

#[cfg(feature = "bf16-cpu")]
#[path = "catalog_bf16.rs"]
mod bf16;

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
