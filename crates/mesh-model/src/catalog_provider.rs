//! Bounded local grouped provider for complete model sessions.
use crate::{CacheMetrics, RealCatalog, Result};
use mesh_engine::gated::GatedKernel;
#[derive(Clone, Copy, Debug, Default)]
pub enum ExpertPolicy {
    #[default]
    Auto,
    F32(GatedKernel),
    #[cfg(feature = "bf16-cpu")]
    OriginalBf16(mesh_engine::bf16::Bf16Kernel),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedExpertBackend {
    F32(GatedKernel),
    #[cfg(feature = "bf16-cpu")]
    OriginalBf16(mesh_engine::bf16::Bf16Kernel),
}
pub struct CatalogProvider {
    catalog: RealCatalog,
    stride: usize,
    output_budget: usize,
    policy: ExpertPolicy,
}
impl CatalogProvider {
    /// Auto is the normal policy; force F32 explicitly for diagnosis/comparison.
    /// Budget covers the group output payload, not catalog weights or workspace.
    pub fn new(
        catalog: RealCatalog,
        experts_per_layer: usize,
        output_budget: usize,
    ) -> Result<Self> {
        if experts_per_layer == 0 || !catalog.shape().experts.is_multiple_of(experts_per_layer) {
            return Err("invalid catalog layer stride".into());
        }
        Ok(Self {
            catalog,
            stride: experts_per_layer,
            output_budget,
            policy: ExpertPolicy::Auto,
        })
    }
    pub fn set_policy(&mut self, policy: ExpertPolicy) {
        self.policy = policy;
    }
    pub fn selected_backend(&self) -> SelectedExpertBackend {
        self.catalog.select_backend(self.policy)
    }
    pub fn metrics(&self) -> CacheMetrics {
        self.catalog.metrics()
    }
    /// Return ownership, retaining the shared cache and profiling epoch.
    pub fn into_catalog(self) -> RealCatalog {
        self.catalog
    }
    pub fn model_id(&self) -> [u8; 32] {
        self.catalog.model_id()
    }
    pub(crate) fn validate_model(&self, layers: usize, width: usize) -> Result<()> {
        if layers.checked_mul(self.stride) != Some(self.catalog.shape().experts)
            || width != self.catalog.shape().input
        {
            return Err("generation/catalog topology mismatch".into());
        }
        Ok(())
    }
    /// The experts several tokens of one step chose, each run once over the tokens that chose it (`TokenGroup`),
    /// for a batch of sessions in one process. Rows come back in the order of each group's tokens.
    pub fn execute_token_groups(
        &mut self,
        layer: usize,
        groups: &[crate::TokenGroup],
        hidden: &mesh_engine::Tensor,
    ) -> Result<Vec<Vec<f32>>> {
        let width = self.catalog.shape().input;
        if hidden.cols() != width || hidden.data().iter().any(|v| !v.is_finite()) {
            return Err("invalid catalog token groups".into());
        }
        let base = layer.checked_mul(self.stride).ok_or("layer ID overflow")?;
        let mut out = Vec::new();
        out.try_reserve_exact(groups.len())?;
        for group in groups {
            let index = base.checked_add(group.expert).ok_or("expert ID overflow")?;
            if group.expert >= self.stride
                || group.tokens.is_empty()
                || group.tokens.iter().any(|&t| t >= hidden.rows())
                || !self.catalog.contains_expert(index)
            {
                return Err("requested expert absent from catalog layer".into());
            }
            let mut rows = Vec::new();
            rows.try_reserve_exact(group.tokens.len() * width)?;
            for &t in &group.tokens {
                rows.extend_from_slice(&hidden.data()[t * width..(t + 1) * width]);
            }
            out.push(self.catalog.execute_policy_tokens(
                index,
                &rows,
                group.tokens.len(),
                self.policy,
            )?);
        }
        Ok(out)
    }
    pub fn execute_group(
        &mut self,
        layer: usize,
        ids: &[usize],
        input: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        if ids.is_empty()
            || ids.len() > 16
            || ids.windows(2).any(|p| p[0] >= p[1])
            || input.len() != self.catalog.shape().input
            || input.iter().any(|v| !v.is_finite())
        {
            return Err("invalid catalog group".into());
        }
        let required = ids
            .len()
            .checked_mul(input.len())
            .and_then(|n| n.checked_mul(4))
            .ok_or("group output overflow")?;
        if required > self.output_budget {
            return Err("catalog group output budget exceeded".into());
        }
        let base = layer.checked_mul(self.stride).ok_or("layer ID overflow")?;
        let mut global = Vec::new();
        global.try_reserve_exact(ids.len())?;
        for &id in ids {
            let index = base.checked_add(id).ok_or("expert ID overflow")?;
            if id >= self.stride || !self.catalog.contains_expert(index) {
                return Err("requested expert absent from catalog layer".into());
            }
            global.push(index);
        }
        let backend = self.selected_backend();
        let mut out = Vec::new();
        out.try_reserve_exact(ids.len())?;
        for id in global {
            out.push(match backend {
                SelectedExpertBackend::F32(k) => self.catalog.execute_with_kernel(id, input, k)?,
                #[cfg(feature = "bf16-cpu")]
                SelectedExpertBackend::OriginalBf16(k) => {
                    self.catalog.execute_bf16(id, input, k)?
                }
            });
        }
        Ok(out)
    }
}

impl RealCatalog {
    /// Same policy selection for local groups and authenticated peer execution.
    pub fn select_backend(&self, policy: ExpertPolicy) -> SelectedExpertBackend {
        match policy {
            ExpertPolicy::F32(k) => SelectedExpertBackend::F32(k),
            #[cfg(feature = "bf16-cpu")]
            ExpertPolicy::OriginalBf16(k) => SelectedExpertBackend::OriginalBf16(k),
            ExpertPolicy::Auto => {
                #[cfg(feature = "bf16-cpu")]
                {
                    let s = self.shape();
                    // Conservative measured envelope, not an arbitrary-model promise.
                    if self.original_bf16_declared()
                        && (512..=2048).contains(&s.input)
                        && (256..=1024).contains(&s.hidden)
                        && mesh_engine::bf16::Bf16Kernel::Auto.is_accelerated()
                    {
                        return SelectedExpertBackend::OriginalBf16(
                            mesh_engine::bf16::Bf16Kernel::Auto,
                        );
                    }
                }
                #[cfg(feature = "faer-cpu")]
                {
                    SelectedExpertBackend::F32(GatedKernel::Faer)
                }
                #[cfg(not(feature = "faer-cpu"))]
                {
                    SelectedExpertBackend::F32(GatedKernel::Reference)
                }
            }
        }
    }
    pub fn execute_policy(
        &mut self,
        id: usize,
        input: &[f32],
        policy: ExpertPolicy,
    ) -> Result<Vec<f32>> {
        self.execute_selected(id, input, self.select_backend(policy))
    }
    /// `tokens` inputs laid out one after the other through one expert: the original-BF16 backend reads the
    /// expert's weights once for all of them, the F32 backends run the tokens one by one; either way every row of
    /// the result is bit-identical to `execute_policy` of that token alone.
    pub fn execute_policy_tokens(
        &mut self,
        id: usize,
        input: &[f32],
        tokens: usize,
        policy: ExpertPolicy,
    ) -> Result<Vec<f32>> {
        let width = self.shape().input;
        if tokens == 0 || input.len() != tokens * width {
            return Err("invalid expert token rows".into());
        }
        match self.select_backend(policy) {
            #[cfg(feature = "bf16-cpu")]
            SelectedExpertBackend::OriginalBf16(k) => {
                self.execute_bf16_tokens(id, input, tokens, k)
            }
            backend => {
                let mut out = Vec::new();
                out.try_reserve_exact(input.len())?;
                for row in input.chunks_exact(width) {
                    out.extend(self.execute_selected(id, row, backend)?);
                }
                Ok(out)
            }
        }
    }
    pub(crate) fn execute_selected(
        &mut self,
        id: usize,
        input: &[f32],
        backend: SelectedExpertBackend,
    ) -> Result<Vec<f32>> {
        match backend {
            SelectedExpertBackend::F32(k) => self.execute_with_kernel(id, input, k),
            #[cfg(feature = "bf16-cpu")]
            SelectedExpertBackend::OriginalBf16(k) => self.execute_bf16(id, input, k),
        }
    }
}
