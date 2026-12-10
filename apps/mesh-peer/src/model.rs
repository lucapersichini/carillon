//! Execution and storage are independent of transport and peer identity.
use mesh_engine::{ComputeBackend, Config, Model, Route};
use mesh_storage::{CacheStats, CachedModel};
use std::io;
pub enum PeerModel {
    Memory(Model),
    Cached(CachedModel),
    #[cfg(feature = "real-model")]
    Real(Box<RealPeerModel>),
}
impl PeerModel {
    pub fn config(&self) -> &Config {
        match self {
            Self::Memory(m) => m.config(),
            Self::Cached(m) => m.config(),
            #[cfg(feature = "real-model")]
            Self::Real(m) => &m.config,
        }
    }
    pub fn input(&self) -> Vec<f32> {
        match self {
            Self::Memory(m) => m.input(),
            Self::Cached(m) => m.input(),
            #[cfg(feature = "real-model")]
            Self::Real(m) => vec![0.; m.config.input_size],
        }
    }
    pub fn fingerprint(&self) -> [u8; 32] {
        match self {
            Self::Memory(m) => m.fingerprint(),
            Self::Cached(m) => m.model_id(),
            #[cfg(feature = "real-model")]
            Self::Real(m) => m.id,
        }
    }
    pub fn routes(&self, input: &[f32]) -> io::Result<Vec<Route>> {
        match self {
            Self::Memory(m) => m.routes(input).map_err(io::Error::other),
            Self::Cached(m) => m.routes(input),
            #[cfg(feature = "real-model")]
            Self::Real(m) => {
                let mut routes = m.lock()?.routes(input).map_err(io::Error::other)?;
                routes.sort_unstable_by_key(|r| r.expert);
                Ok(routes)
            }
        }
    }
    pub fn infer(&self, input: &[f32], backend: &dyn ComputeBackend) -> io::Result<Vec<f32>> {
        match self {
            Self::Memory(m) => m.infer(input, backend).map_err(io::Error::other),
            Self::Cached(m) => m.infer(input, backend),
            #[cfg(feature = "real-model")]
            Self::Real(m) => {
                if backend.name() != mesh_engine::ReferenceBackend.name() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "real experts require the gated reference path",
                    ));
                }
                m.lock()?
                    .infer_with_policy(input, m.policy)
                    .map_err(io::Error::other)
            }
        }
    }
    pub fn execute_expert(
        &self,
        id: usize,
        input: &[f32],
        backend: &dyn ComputeBackend,
    ) -> io::Result<Vec<f32>> {
        if input.len() != self.config().input_size || input.iter().any(|x| !x.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid expert input",
            ));
        }
        match self {
            Self::Memory(m) => backend
                .execute_expert(m.storage().acquire(id).map_err(io::Error::other)?, input)
                .map_err(io::Error::other),
            Self::Cached(m) => m.execute_expert(id, input, backend),
            #[cfg(feature = "real-model")]
            Self::Real(m) => {
                if backend.name() != mesh_engine::ReferenceBackend.name() {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "real experts require the gated reference path",
                    ));
                }
                if let Some(sealed) = &m.sealed {
                    return m.run_sealed(sealed, id, input, 1);
                }
                m.lock()?
                    .execute_policy(id, input, m.policy)
                    .map_err(io::Error::other)
            }
        }
    }
    /// `tokens` inputs laid out one after the other through one expert: a real BF16 expert reads its weights once
    /// for all of them, every other model runs the tokens one by one; each row of the result is bit-identical to
    /// `execute_expert` of that token alone.
    pub fn execute_expert_tokens(
        &self,
        id: usize,
        input: &[f32],
        tokens: usize,
        backend: &dyn ComputeBackend,
    ) -> io::Result<Vec<f32>> {
        let width = self.config().input_size;
        if tokens == 0 || input.len() != tokens * width || input.iter().any(|x| !x.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid expert token rows",
            ));
        }
        #[cfg(feature = "real-model")]
        if let Self::Real(m) = self {
            if backend.name() != mesh_engine::ReferenceBackend.name() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "real experts require the gated reference path",
                ));
            }
            if let Some(sealed) = &m.sealed {
                return m.run_sealed(sealed, id, input, tokens);
            }
            return m
                .lock()?
                .execute_policy_tokens(id, input, tokens, m.policy)
                .map_err(io::Error::other);
        }
        let mut out = Vec::with_capacity(input.len());
        for row in input.chunks_exact(width) {
            out.extend(self.execute_expert(id, row, backend)?);
        }
        Ok(out)
    }
    /// The experts of one layer for a pass, each over the tokens that chose it (ADR 0100): group `i` is expert `experts[i]` over `tokens[i]` rows, the rows of all the groups one after the other in
    /// `input`; the result holds the rows of every group in the same order, each row the bits of `execute_expert` of that token alone. A sealed BF16 shard runs the groups side by side on
    /// one thread each when that is worth it (`group_pool::side_by_side`); every other model, and a sealed shard behind the laboratory gate or told to, runs them one after the other.
    pub fn execute_expert_groups(
        &self,
        experts: &[usize],
        tokens: &[usize],
        input: Vec<f32>,
        backend: &dyn ComputeBackend,
    ) -> io::Result<Vec<f32>> {
        let width = self.config().input_size;
        let total: usize = tokens.iter().sum();
        if experts.is_empty()
            || experts.len() != tokens.len()
            || tokens.contains(&0)
            || input.len() != total * width
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid expert groups",
            ));
        }
        #[cfg(feature = "real-model")]
        if let Self::Real(m) = self
            && let (Some(compute), None) = (&m.group_compute, &m.combiner)
            && m.groups_side_by_side
            && mesh_engine::bf16::expert_threads() >= 2
            && crate::group_pool::side_by_side(tokens)
            && backend.name() == mesh_engine::ReferenceBackend.name()
        {
            let groups: Vec<(usize, usize)> = experts
                .iter()
                .copied()
                .zip(tokens.iter().copied())
                .collect();
            crate::group_pool::note(groups.len(), true);
            return crate::group_pool::run(
                compute,
                std::sync::Arc::new(input),
                width,
                &groups,
                mesh_engine::bf16::expert_threads(),
            );
        }
        crate::group_pool::note(experts.len(), false);
        let mut out = Vec::with_capacity(input.len());
        let mut at = 0;
        for (&id, &count) in experts.iter().zip(tokens) {
            let rows = &input[at..at + count * width];
            out.extend(self.execute_expert_tokens(id, rows, count, backend)?);
            at += count * width;
        }
        Ok(out)
    }
    /// Whether the groups of a layer may run side by side here (the default of a sealed shard; false for every other model, and after `set_groups_one_by_one`).
    pub fn groups_side_by_side(&self) -> bool {
        #[cfg(feature = "real-model")]
        if let Self::Real(m) = self {
            return m.group_compute.is_some() && m.groups_side_by_side;
        }
        false
    }
    /// Tells a sealed shard to run the groups of a layer one after the other, as before the pool (laboratory); false when this model has no sealed experts.
    #[cfg(feature = "real-model")]
    pub(crate) fn set_groups_one_by_one(&mut self) -> bool {
        match self {
            Self::Real(m) if m.group_compute.is_some() => {
                m.groups_side_by_side = false;
                true
            }
            _ => false,
        }
    }
    /// Puts the expert calls of a sealed shard through a gate (laboratory); false when this model has no sealed experts.
    #[cfg(feature = "real-model")]
    pub(crate) fn set_combining(&mut self, mode: crate::combine::Combining) -> bool {
        match self {
            Self::Real(m) if m.sealed.is_some() => {
                m.combiner = Some(Box::new(crate::combine::Combiner::new(mode)));
                true
            }
            _ => false,
        }
    }
    #[cfg(feature = "real-model")]
    pub(crate) fn combine_report(&self) -> Option<crate::combine::CombineReport> {
        match self {
            Self::Real(m) => m.combiner.as_ref().map(|c| c.report()),
            _ => None,
        }
    }
    pub fn cache_stats(&self) -> io::Result<Option<CacheStats>> {
        match self {
            Self::Memory(_) => Ok(None),
            Self::Cached(m) => m.cache().stats().map(Some),
            #[cfg(feature = "real-model")]
            Self::Real(_) => Ok(None),
        }
    }
    #[cfg(feature = "real-model")]
    pub fn real_stats(&self) -> io::Result<Option<RealPeerStats>> {
        match self {
            Self::Real(m) => {
                let c = m.lock()?;
                Ok(Some(RealPeerStats {
                    backend: c.select_backend(m.policy),
                    cache: c.metrics(),
                    resident: c.resident_report(),
                    profile: c.profile(),
                    source_buffer_capacity: c.source_buffer_capacity(),
                }))
            }
            _ => Ok(None),
        }
    }
}

#[cfg(feature = "real-model")]
#[derive(Clone, Debug)]
pub struct RealPeerStats {
    pub backend: mesh_model::SelectedExpertBackend,
    pub cache: mesh_model::CacheMetrics,
    pub resident: Option<mesh_model::ResidentReport>,
    pub profile: Option<mesh_model::CatalogProfile>,
    pub source_buffer_capacity: usize,
}

#[cfg(feature = "real-model")]
pub struct RealPeerModel {
    config: Config,
    id: [u8; 32],
    catalog: std::sync::Mutex<mesh_model::RealCatalog>,
    policy: mesh_model::ExpertPolicy,
    /// Read-only shared handles to the experts of a sealed original-BF16 resident shard (ADR 0073): the requests of any
    /// number of connections run through them at once, without the catalog lock.
    sealed: Option<std::sync::Arc<mesh_model::ResidentExperts>>,
    /// The gate the calls of the connections go through, when the laboratory asks for it (ADR 0096).
    combiner: Option<Box<crate::combine::Combiner>>,
    /// What the pool of groups calls to run one group of the sealed shard on a number of threads (ADR 0100).
    group_compute: Option<std::sync::Arc<crate::group_pool::Compute>>,
    /// Whether the groups of a layer may run side by side (the default); the laboratory turns it off to compare.
    groups_side_by_side: bool,
}
#[cfg(feature = "real-model")]
impl RealPeerModel {
    pub fn new(catalog: mesh_model::RealCatalog) -> Self {
        Self::with_policy(
            catalog,
            mesh_model::ExpertPolicy::F32(mesh_engine::gated::GatedKernel::Reference),
        )
    }
    pub fn with_policy(catalog: mesh_model::RealCatalog, policy: mesh_model::ExpertPolicy) -> Self {
        let config = Self::configuration(&catalog);
        let sealed = catalog.resident_experts().map(std::sync::Arc::new);
        let group_compute = sealed.as_ref().map(|shard| {
            let shard = std::sync::Arc::clone(shard);
            let compute: std::sync::Arc<crate::group_pool::Compute> =
                std::sync::Arc::new(move |id, rows, tokens, threads| {
                    shard
                        .execute_tokens_threads(id, rows, tokens, threads)
                        .map_err(io::Error::other)
                });
            compute
        });
        Self {
            config,
            id: catalog.model_id(),
            catalog: std::sync::Mutex::new(catalog),
            policy,
            sealed,
            combiner: None,
            group_compute,
            groups_side_by_side: true,
        }
    }
    /// `tokens` rows through an expert of the sealed shard, through the gate when there is one.
    fn run_sealed(
        &self,
        sealed: &mesh_model::ResidentExperts,
        id: usize,
        input: &[f32],
        tokens: usize,
    ) -> io::Result<Vec<f32>> {
        let execute = |e: usize, i: &[f32], t: usize| {
            sealed.execute_tokens(e, i, t).map_err(io::Error::other)
        };
        match &self.combiner {
            Some(gate) => gate.run(&execute, id, input, tokens),
            None => execute(id, input, tokens),
        }
    }
    pub(crate) fn configuration(catalog: &mesh_model::RealCatalog) -> Config {
        let shape = catalog.shape();
        // Config bridges existing v2 geometry. Seed/budget are not synthetic
        // generation instructions in this variant; no Model::new is called.
        Config {
            experts: shape.experts,
            top_k: shape.top_k,
            input_size: shape.input,
            hidden_size: shape.hidden,
            seed: 0,
            ..Config::default()
        }
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, mesh_model::RealCatalog>> {
        self.catalog.try_lock().map_err(|error| match error {
            std::sync::TryLockError::WouldBlock => {
                io::Error::new(io::ErrorKind::WouldBlock, "real expert provider busy")
            }
            _ => io::Error::other("real expert provider poisoned"),
        })
    }
}
