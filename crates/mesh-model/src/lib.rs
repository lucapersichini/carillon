//! Bounded, integrity-checked import of local Safetensors matrix bundles.
//! No remote code, model download, mmap or quantized kernels; the converted bundles are bounded to 1 GiB a file. The one exception to "no full-model loading" is `nemotron`: the whole Nemotron-H checkpoint of a directory read into
//! the engine's `nemotron` model, tensor by tensor, with its own bounds.
use mesh_engine::Tensor;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
// One file of the converted checkpoint: the embedding table of Qwen3-30B-A3B is 622 MB, a caller still sets the limit it needs.
const MAX_FILE: usize = 1024 * 1024 * 1024;
const MAX_HEADER: usize = 1024 * 1024;

mod generation;
pub mod nemotron;
pub mod qwen36;
pub use generation::{
    GenerationLimits, GenerationOutput, GreedyModel, MAX_ATTEND_NEW_TOKENS, MAX_BATCH_SESSIONS,
    MAX_CHUNKED_PROMPT_TOKENS, MAX_PROMPT_TOKENS,
};
mod catalog_provider;
pub use catalog_provider::{CatalogProvider, ExpertPolicy, SelectedExpertBackend};

mod sparse;
pub use sparse::{
    SparseOutput, TokenGroup, execute_sparse, execute_sparse_grouped, execute_sparse_grouped_with,
    execute_sparse_tokens, execute_sparse_tokens_with, grouped_workspace_extra,
    sparse_workspace_bytes,
};
mod cache;
#[cfg(feature = "bf16-cpu")]
pub use cache::Bf16ExpertCache;
pub use cache::{CacheMetrics, CachePayload, ExpertCache, ExpertCacheKey, GatedExpertCache};
mod catalog;
#[cfg(feature = "bf16-cpu")]
pub use catalog::ResidentExperts;
pub use catalog::{CATALOG_LIMIT, CatalogShape, RealCatalog, ResidentReport};
mod reuse_audit;
pub use reuse_audit::{ReuseAudit, ReuseAuditLimits, audit_expert_reuse};
#[cfg(feature = "faer-cpu")]
mod adaptive;
#[cfg(feature = "faer-cpu")]
pub use adaptive::{AdaptiveChoice, AdaptiveConfig, AdaptiveMetrics};
mod profile;
pub use profile::{CatalogProfile, ExpertLoadProfile, PhaseProfile};
mod speculation;
pub use speculation::{
    CostAwareDrafter, Drafter, MAX_SPECULATION_ROWS, RepetitionDrafter, RowCost, SpeculationStats,
    accepted,
};
mod layer;
pub use layer::{
    DecoderLayer, DecoderSession, DecoderStack, DecoderStackSession, LayerAttend, LayerOut,
    LayerQkv, LayerQkvTokens,
};
mod pool;
pub use pool::{PoolError, SessionId, SessionPool};
#[cfg(feature = "text-tokenizer")]
mod text;
#[cfg(feature = "text-tokenizer")]
pub use text::{TextTokenizer, TokenizerLimits};

pub struct Checkpoint {
    bytes: Vec<u8>,
}
#[cfg(feature = "bf16-cpu")]
mod bf16;
#[cfg(feature = "bf16-cpu")]
mod lowbit_ship;
#[cfg(feature = "bf16-cpu")]
pub use lowbit_ship::{COPY_FORMAT, Conversion, convert_catalog, lowbit_expert_file};

impl Checkpoint {
    /// SHA256 must come from a trusted manifest or an independently verified
    /// local artifact. A checksum supplied by an untrusted peer is not trust.
    /// Limits source bytes; decoded matrices and parser metadata are separate.
    pub fn open(path: &Path, expected_sha256: [u8; 32], file_limit: usize) -> Result<Self> {
        Self::open_profiled(path, expected_sha256, file_limit, None)
    }

    pub(crate) fn open_profiled(
        path: &Path,
        expected_sha256: [u8; 32],
        file_limit: usize,
        profile: Option<&mut ExpertLoadProfile>,
    ) -> Result<Self> {
        Self::open_profiled_reusing(path, expected_sha256, file_limit, &mut Vec::new(), profile)
    }

    /// Reuse allocation only. Every new read is authenticated and validated;
    /// retained bytes never serve as a verified-source cache.
    pub(crate) fn open_profiled_reusing(
        path: &Path,
        expected_sha256: [u8; 32],
        file_limit: usize,
        scratch: &mut Vec<u8>,
        mut profile: Option<&mut ExpertLoadProfile>,
    ) -> Result<Self> {
        if !(8..=MAX_FILE).contains(&file_limit) {
            return Err("invalid source byte limit".into());
        }
        let bytes = profile::measure(profile.as_mut().map(|p| &mut p.source_read), || {
            let mut file = File::open(path)?;
            let size = usize::try_from(file.metadata()?.len())?;
            if size > file_limit {
                return Err("source byte limit exceeded".into());
            }
            let mut bytes = std::mem::take(scratch);
            bytes.clear();
            bytes.try_reserve_exact(size)?;
            bytes.resize(size, 0);
            file.read_exact(&mut bytes)?;
            // Reject growth as well as truncation; never grow the allocation
            // based on a concurrent writer. The digest covers this owned copy.
            if file.read(&mut [0u8; 1])? != 0 {
                return Err("source changed size during read".into());
            }
            Ok(bytes)
        })?;
        Self::from_bytes_profiled(bytes, expected_sha256, profile)
    }

    pub(crate) fn recycle_source(self, scratch: &mut Vec<u8>) {
        *scratch = self.bytes;
        scratch.clear();
    }

    #[cfg(test)]
    fn from_bytes(bytes: Vec<u8>, expected: [u8; 32]) -> Result<Self> {
        Self::from_bytes_profiled(bytes, expected, None)
    }

    fn from_bytes_profiled(
        bytes: Vec<u8>,
        expected: [u8; 32],
        mut profile: Option<&mut ExpertLoadProfile>,
    ) -> Result<Self> {
        profile::measure(profile.as_mut().map(|p| &mut p.sha256), || {
            if Sha256::digest(&bytes).as_slice() != expected {
                return Err("checkpoint SHA256 mismatch".into());
            }
            Ok(())
        })?;
        profile::measure(
            profile.as_mut().map(|p| &mut p.structure_validation),
            || {
                if bytes.len() < 8 {
                    return Err("truncated header length".into());
                }
                let header = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
                if header > MAX_HEADER || header.checked_add(8).is_none_or(|n| n > bytes.len()) {
                    return Err("header byte limit exceeded or truncated".into());
                }
                // Mature parser validates offsets, overlap, lengths and complete data.
                let tensors = SafeTensors::deserialize(&bytes)?;
                if tensors.len() > 1024 {
                    return Err("tensor count limit exceeded".into());
                }
                Ok(())
            },
        )?;
        Ok(Self { bytes })
    }

    pub fn source_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Explicit rank-one normalization weights. Budget covers returned f32
    /// payload only; callers account for retained source and other allocations.
    pub fn vector(&self, name: &str, decoded_limit: usize) -> Result<Vec<f32>> {
        if name.is_empty() || name.len() > 256 {
            return Err("invalid vector name".into());
        }
        let tensors = SafeTensors::deserialize(&self.bytes)?;
        let view = tensors.tensor(name)?;
        if view.shape().len() != 1
            || view.shape()[0] == 0
            || !matches!(view.dtype(), Dtype::F32 | Dtype::BF16)
        {
            return Err("only nonempty rank-one F32/BF16 vectors are supported".into());
        }
        let elements = view.shape()[0];
        if elements.checked_mul(4).ok_or("byte overflow")? > decoded_limit {
            return Err("decoded payload limit exceeded".into());
        }
        let mut result = Vec::new();
        result.try_reserve_exact(elements)?;
        match view.dtype() {
            Dtype::F32 => result.extend(
                view.data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            ),
            Dtype::BF16 => result.extend(
                view.data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)),
            ),
            _ => unreachable!(),
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite vector".into());
        }
        Ok(result)
    }

    /// Decode up to16 explicitly named rank-two F32/BF16 matrices. Checks the
    /// aggregate decoded f32 payload before allocating any selected matrix.
    /// Caller owns returned weights and accounts for them across repeated calls.
    /// Raw source and bounded parser metadata are excluded from this budget.
    pub fn matrices(&self, names: &[&str], decoded_limit: usize) -> Result<Vec<Tensor>> {
        self.matrices_profiled(names, decoded_limit, None)
    }

    pub(crate) fn matrices_profiled(
        &self,
        names: &[&str],
        decoded_limit: usize,
        profile: Option<&mut ExpertLoadProfile>,
    ) -> Result<Vec<Tensor>> {
        profile::measure(profile.map(|p| &mut p.decode), || {
            if names.is_empty() || names.len() > 16 || names.iter().any(|n| n.len() > 256) {
                return Err("invalid matrix selection".into());
            }
            for (i, name) in names.iter().enumerate() {
                if names[..i].contains(name) {
                    return Err("duplicate matrix selection".into());
                }
            }
            let tensors = SafeTensors::deserialize(&self.bytes)?;
            let mut required = 0_usize;
            for name in names {
                let view = tensors.tensor(name)?;
                if view.shape().len() != 2
                    || view.shape().contains(&0)
                    || !matches!(view.dtype(), Dtype::F32 | Dtype::BF16)
                {
                    return Err("only nonempty rank-two F32/BF16 matrices are supported".into());
                }
                let elements = view.shape()[0]
                    .checked_mul(view.shape()[1])
                    .ok_or("shape overflow")?;
                required = required
                    .checked_add(elements.checked_mul(4).ok_or("byte overflow")?)
                    .ok_or("budget overflow")?;
            }
            if required > decoded_limit {
                return Err("decoded payload limit exceeded".into());
            }
            let mut result = Vec::new();
            result.try_reserve_exact(names.len())?;
            for name in names {
                let view = tensors.tensor(name)?;
                let mut values = Vec::new();
                values.try_reserve_exact(view.shape()[0] * view.shape()[1])?;
                match view.dtype() {
                    Dtype::F32 => {
                        for chunk in view.data().as_chunks::<4>().0 {
                            values.push(f32::from_le_bytes(*chunk));
                        }
                    }
                    Dtype::BF16 => {
                        for chunk in view.data().as_chunks::<2>().0 {
                            values.push(f32::from_bits((u16::from_le_bytes(*chunk) as u32) << 16));
                        }
                    }
                    _ => unreachable!(),
                }
                result.push(Tensor::new(view.shape()[0], view.shape()[1], values)?);
            }
            Ok(result)
        })
    }
}

#[cfg(test)]
mod tests;
