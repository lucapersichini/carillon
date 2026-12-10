//! One-shot whole-shard admission. After sealing, requests cannot cause eviction.
use super::*;
use crate::{ExpertPolicy, SelectedExpertBackend};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentReport {
    pub expert_ids: Vec<usize>,
    pub backend: SelectedExpertBackend,
    /// Logical weight bytes of the shard (what the backend would occupy as plain words).
    pub payload_bytes: usize,
    /// Bytes the shard really occupies in the cache: fewer than `payload_bytes` for the split layout.
    pub resident_bytes: usize,
}
pub(super) struct ResidentState {
    report: ResidentReport,
}

/// The experts of a sealed resident shard as read-only shared handles: executing through it takes no lock, cannot load
/// or evict, and may be called from any number of threads at once. Each result is bit-identical to `execute_bf16_tokens`
/// of the catalog that sealed the shard. Original-BF16 shards only.
#[cfg(feature = "bf16-cpu")]
pub struct ResidentExperts {
    experts: BTreeMap<usize, Arc<CatalogWeights>>,
    kernel: mesh_engine::bf16::Bf16Kernel,
    input: usize,
}
#[cfg(feature = "bf16-cpu")]
impl ResidentExperts {
    pub fn input_size(&self) -> usize {
        self.input
    }
    pub fn expert_ids(&self) -> Vec<usize> {
        self.experts.keys().copied().collect()
    }
    /// `tokens` inputs laid out one after the other through the expert `id`, whose weights are read once for all of
    /// them.
    pub fn execute_tokens(&self, id: usize, input: &[f32], tokens: usize) -> Result<Vec<f32>> {
        self.execute_tokens_threads(id, input, tokens, mesh_engine::bf16::expert_threads())
    }
    /// `execute_tokens` on `threads` threads (1 to 4): the same bits for any number, so an owner that runs several experts side by side gives each one thread (ADR 0100).
    pub fn execute_tokens_threads(
        &self,
        id: usize,
        input: &[f32],
        tokens: usize,
        threads: usize,
    ) -> Result<Vec<f32>> {
        if tokens == 0
            || tokens > mesh_engine::bf16::MAX_EXPERT_TOKENS
            || input.len() != tokens * self.input
            || input.iter().any(|v| !v.is_finite())
        {
            return Err("invalid real BF16 input".into());
        }
        let expert = self
            .experts
            .get(&id)
            .ok_or("expert outside the sealed resident shard")?;
        let CatalogWeights::Bf16(expert) = expert.as_ref() else {
            return Err("BF16 cache representation mismatch".into());
        };
        // The activation census (a laboratory switch) counts by layer: 64 experts to a layer, as the dispatch of the examples assumes.
        if mesh_engine::bf16::census::enabled() {
            mesh_engine::bf16::census::set_layer(id / 64);
        }
        Ok(if tokens == 1 {
            expert.execute_threads(input, 1024 * 1024, self.kernel, threads)?
        } else {
            expert.execute_tokens_threads(
                input,
                tokens,
                tokens * 1024 * 1024,
                self.kernel,
                threads,
            )?
        })
    }
}
impl RealCatalog {
    pub fn resident_report(&self) -> Option<ResidentReport> {
        self.resident.as_ref().map(|s| s.report.clone())
    }
    /// Shared read-only handles to the experts of the sealed resident shard, when it is an original-BF16 one.
    #[cfg(feature = "bf16-cpu")]
    pub fn resident_experts(&self) -> Option<ResidentExperts> {
        let state = self.resident.as_ref()?;
        let SelectedExpertBackend::OriginalBf16(kernel) = state.report.backend else {
            return None;
        };
        let handles = self.cache.handles();
        let mut experts = BTreeMap::new();
        for &id in &state.report.expert_ids {
            let entry = self.entries.get(&id)?;
            let names: Vec<_> = entry.names.iter().map(String::as_str).collect();
            let key = ExpertCacheKey::original_bf16(id, entry.digest, &names).ok()?;
            let (_, handle) = handles.iter().find(|(k, _)| *k == key)?;
            experts.insert(id, Arc::clone(handle));
        }
        Some(ResidentExperts {
            experts,
            kernel,
            input: self.shape.input,
        })
    }
    pub fn cache_payload_budget(&self) -> usize {
        self.cache.payload_budget()
    }
    /// Preflight all IDs/count/bytes before I/O. Start from an empty cache. The shard must fit the budget
    /// at the size its experts are expected to occupy (the split layout of ADR 0069 makes BF16 experts
    /// about a quarter smaller), with the last expert reserved at its largest possible size; if the real
    /// sizes do not bear that out the warmup fails and resident service is never enabled.
    /// Warmup deliberately executes each expert with zeros: this authenticates,
    /// validates and initializes its normal backend, without creating model tokens.
    /// Setup work must be timed separately from inference. A failed warmup leaves
    /// only already-verified cache entries and never enables resident service.
    pub fn preload_resident(
        &mut self,
        ids: &[usize],
        policy: ExpertPolicy,
    ) -> Result<ResidentReport> {
        if self.resident.is_some() || self.cache.metrics().resident_bytes != 0 {
            return Err("resident admission requires a fresh empty catalog cache".into());
        }
        if ids.is_empty()
            || ids.len() > self.cache.entry_limit()
            || ids.windows(2).any(|p| p[0] >= p[1])
            || ids.iter().any(|id| !self.entries.contains_key(id))
        {
            return Err("resident shard must be sorted, unique, present and count-bounded".into());
        }
        let backend = self.select_backend(policy);
        let per_expert = match backend {
            SelectedExpertBackend::F32(_) => self.expert_bytes,
            #[cfg(feature = "bf16-cpu")]
            SelectedExpertBackend::OriginalBf16(_) => self.expert_bytes / 2,
        };
        let payload_bytes = per_expert
            .checked_mul(ids.len())
            .ok_or("resident payload overflow")?;
        let expected_each = match backend {
            SelectedExpertBackend::F32(_) => per_expert,
            #[cfg(feature = "bf16-cpu")]
            SelectedExpertBackend::OriginalBf16(_) => match self.copy {
                // Shipped copies take the bytes of the copy, not those of the BF16 weights.
                Some(setting) => mesh_engine::bf16::select::LowBitExpert::estimated_bytes(
                    setting,
                    self.shape.input,
                    self.shape.hidden,
                ),
                None => mesh_engine::bf16::estimated_expert_resident_bytes(
                    self.shape.input,
                    self.shape.hidden,
                ),
            },
        };
        let planned = expected_each
            .checked_mul(ids.len() - 1)
            .and_then(|n| n.checked_add(per_expert))
            .ok_or("resident payload overflow")?;
        if planned > self.cache.payload_budget() {
            return Err("entire resident shard does not fit the decoded payload budget".into());
        }
        let before = self.cache.metrics();
        let input = vec![0.; self.shape.input];
        for &id in ids {
            self.execute_selected(id, &input, backend)?;
        }
        let after = self.cache.metrics();
        if after.resident_bytes == 0
            || after.resident_bytes > payload_bytes
            || after.evictions != before.evictions
            || after.load_attempts - before.load_attempts != ids.len() as u64
        {
            return Err("resident warmup did not retain its complete verified shard".into());
        }
        let report = ResidentReport {
            expert_ids: ids.to_vec(),
            backend,
            payload_bytes,
            resident_bytes: after.resident_bytes,
        };
        self.resident = Some(Box::new(ResidentState {
            report: report.clone(),
        }));
        Ok(report)
    }
    pub(super) fn check_resident(&self, id: usize, backend: SelectedExpertBackend) -> Result<()> {
        if let Some(state) = &self.resident
            && (state.report.backend != backend
                || state.report.expert_ids.binary_search(&id).is_err())
        {
            return Err("expert or backend outside the sealed resident shard".into());
        }
        Ok(())
    }
}
