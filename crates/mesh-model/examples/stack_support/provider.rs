//! Shared development-only, bounded local expert provider.
use super::bundles::{MIB, hash, load_expert, names};
use mesh_model::{ExpertCacheKey, GatedExpertCache, Result};
use serde_json::Value;
use std::{path::Path, time::Instant};
pub(super) struct Provider<'a> {
    root: &'a Path,
    pub(super) kernel: mesh_engine::gated::GatedKernel,
    layers: &'a [Value],
    keys: Vec<Vec<Option<ExpertCacheKey>>>,
    pub(super) cache: GatedExpertCache,
    pub(super) calls: Vec<Vec<u64>>,
    pub(super) prepare_ms: f64,
    pub(super) compute_ms: f64,
}
impl<'a> Provider<'a> {
    pub(super) fn execute_with(
        &mut self,
        layer: usize,
        id: usize,
        x: &[f32],
        remote: &mut impl FnMut(usize, usize, &[f32]) -> Result<Option<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        if layer >= 16 || id >= 64 || self.keys[layer][id].is_none() {
            return Err("invalid or absent provider coordinate".into());
        }
        if let Some(output) = remote(layer, id, x)? {
            if output.len() != x.len() || output.iter().any(|v| !v.is_finite()) {
                return Err("invalid remote expert result".into());
            }
            self.calls[layer].push(id as u64);
            Ok(output)
        } else {
            self.execute(layer, id, x)
        }
    }
    pub(super) fn new(root: &'a Path, layers: &'a [Value]) -> Result<Self> {
        Self::with_cache(root, layers, 840)
    }
    pub(super) fn with_cache(
        root: &'a Path,
        layers: &'a [Value],
        cache_mib: usize,
    ) -> Result<Self> {
        if !(24..=2016).contains(&cache_mib) || layers.len() != 16 {
            return Err("provider requires 16 layers and cache 24..2016 MiB".into());
        }
        let mut keys = vec![vec![None; 64]; 16];
        for (layer, d) in layers.iter().enumerate() {
            let experts = d["experts"].as_object().ok_or("missing experts")?;
            if !(8..=16).contains(&experts.len()) {
                return Err("fixture requires eight to sixteen experts per layer".into());
            }
            for (id, d) in experts {
                let id: usize = id.parse()?;
                if id >= 64 {
                    return Err("expert identifier out of range".into());
                }
                keys[layer][id] =
                    Some(ExpertCacheKey::new(id, hash(&d["sha256"])?, &names(d, 3)?)?);
            }
        }
        Ok(Self {
            root,
            kernel: mesh_engine::gated::GatedKernel::Reference,
            layers,
            keys,
            cache: GatedExpertCache::new(cache_mib * MIB, cache_mib / 24)?,
            calls: vec![vec![]; 16],
            prepare_ms: 0.,
            compute_ms: 0.,
        })
    }
    pub(super) fn execute(&mut self, layer: usize, id: usize, x: &[f32]) -> Result<Vec<f32>> {
        if layer >= 16 || id >= 64 {
            return Err("invalid provider coordinate".into());
        }
        self.calls[layer].push(id as u64);
        let start = Instant::now();
        let root = self.root;
        let desc = &self.layers[layer];
        let expert = self.cache.get_or_load(
            self.keys[layer][id].ok_or("expert not in demanded fixture")?,
            24 * MIB,
            || load_expert(root, desc, layer, id),
        )?;
        self.prepare_ms += start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let output = expert.execute_with_kernel(x, MIB, self.kernel)?;
        self.compute_ms += start.elapsed().as_secs_f64() * 1000.;
        Ok(output)
    }
    pub(super) fn reset_stats(&mut self) {
        for c in &mut self.calls {
            c.clear();
        }
        self.prepare_ms = 0.;
        self.compute_ms = 0.;
    }
    pub(super) fn verify(&self, expected: &[Vec<u64>]) -> Result<()> {
        if self.calls != expected {
            return Err("per-layer expert dispatch mismatch".into());
        }
        Ok(())
    }
}
