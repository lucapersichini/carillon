//! Explicit original-BF16 execution over the catalog's single shared cache.
use super::*;
use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel};
impl RealCatalog {
    /// Original BF16 only, separate storage identity, same global cache budget.
    /// Auto/Portable share weights; kernel selection does not duplicate snapshots.
    pub fn execute_bf16(
        &mut self,
        id: usize,
        input: &[f32],
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        self.execute_bf16_tokens(id, input, 1, kernel)
    }
    /// `tokens` inputs laid out one after the other through one expert, which is loaded (or hit) once and whose
    /// weights are read once for all of them: `tokens` rows of the input width back, each bit-identical to
    /// `execute_bf16` of that token alone.
    pub fn execute_bf16_tokens(
        &mut self,
        id: usize,
        input: &[f32],
        tokens: usize,
        kernel: Bf16Kernel,
    ) -> Result<Vec<f32>> {
        if tokens == 0
            || tokens > mesh_engine::bf16::MAX_EXPERT_TOKENS
            || input.len() != tokens * self.shape.input
            || input.iter().any(|v| !v.is_finite())
        {
            return Err("invalid real BF16 input".into());
        }
        self.check_resident(id, crate::SelectedExpertBackend::OriginalBf16(kernel))?;
        let e = self.entries.get(&id).ok_or("expert absent from catalog")?;
        let names: Vec<_> = e.names.iter().map(String::as_str).collect();
        let key = ExpertCacheKey::original_bf16(id, e.digest, &names)?;
        let bytes = self.expert_bytes / 2;
        let shape = self.shape;
        let copy = self.copy;
        let scratch = self.source_scratch.as_mut();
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
                let mut load = load;
                let mut temporary = Vec::new();
                let scratch = scratch.unwrap_or(&mut temporary);
                let checkpoint = Checkpoint::open_profiled_reusing(
                    &self.root.join(format!("expert-{id}.safetensors")),
                    e.digest,
                    self.source_limit,
                    scratch,
                    load.as_deref_mut(),
                )?;
                // Shipped copies: the file holds the codes and scales, the expert never had BF16 weights here.
                if let Some(setting) = copy {
                    let decoded = measure(load.map(|p| &mut p.decode), || {
                        checkpoint.lowbit_expert(setting, shape.input, shape.hidden, bytes)
                    });
                    checkpoint.recycle_source(scratch);
                    return Ok(CatalogWeights::Bf16(Bf16GatedExpert::from_copy(
                        Arc::new(decoded?),
                        bytes,
                    )?));
                }
                let decoded = measure(load.map(|p| &mut p.decode), || {
                    checkpoint.bf16_matrices(&names, bytes)
                });
                checkpoint.recycle_source(scratch);
                let mut matrices = decoded?;
                let down = matrices.pop().ok_or("missing BF16 down")?;
                let up = matrices.pop().ok_or("missing BF16 up")?;
                let gate = matrices.pop().ok_or("missing BF16 gate")?;
                if gate.rows() != shape.hidden
                    || gate.cols() != shape.input
                    || up.rows() != shape.hidden
                    || up.cols() != shape.input
                    || down.rows() != shape.input
                    || down.cols() != shape.hidden
                {
                    return Err("BF16 expert shape mismatch".into());
                }
                Ok(CatalogWeights::Bf16(Bf16GatedExpert::new(
                    gate, up, down, bytes,
                )?))
            })
        })?;
        let CatalogWeights::Bf16(expert) = expert else {
            return Err("BF16 cache representation mismatch".into());
        };
        measure(compute, || {
            Ok(if tokens == 1 {
                expert.execute(input, 1024 * 1024, kernel)?
            } else {
                expert.execute_tokens(input, tokens, tokens * 1024 * 1024, kernel)?
            })
        })
    }
    /// Same F32 router/top-k/declared normalization and ascending-ID aggregation as infer.
    /// Only selected expert storage/execution changes, explicitly for this call.
    pub fn infer_bf16(&mut self, input: &[f32], kernel: Bf16Kernel) -> Result<Vec<f32>> {
        let router = Arc::clone(&self.router);
        Ok(execute_sparse(
            &router,
            input,
            self.shape.top_k,
            self.normalization,
            1024 * 1024,
            |id, x| self.execute_bf16(id, x, kernel),
        )?
        .output)
    }
}
