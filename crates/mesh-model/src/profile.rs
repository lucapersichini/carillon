//! Opt-in, bounded cumulative wall clocks. No paths, inputs or weight data.
use crate::Result;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PhaseProfile {
    pub calls: u64,
    pub failures: u64,
    pub wall_ns: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExpertLoadProfile {
    /// Open, metadata, allocation and bounded read; includes OS page cache effects.
    pub source_read: PhaseProfile,
    pub sha256: PhaseProfile,
    /// Header checks and Safetensors structure validation, after integrity check.
    pub structure_validation: PhaseProfile,
    /// Selection/budget checks, parser revisit, F32/BF16 decode and tensor creation.
    pub decode: PhaseProfile,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CatalogProfile {
    /// Inclusive cache lookup/eviction/load. Contains all load phases below.
    pub cache_access: PhaseProfile,
    pub load: ExpertLoadProfile,
    /// Expert numerical execution and its workspace/output allocation.
    pub expert_compute: PhaseProfile,
}

pub(crate) fn measure<T>(
    profile: Option<&mut PhaseProfile>,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(profile) = profile else {
        return operation();
    };
    let start = Instant::now();
    let result = operation();
    profile.wall_ns = profile
        .wall_ns
        .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
    profile.calls = profile.calls.saturating_add(1);
    if result.is_err() {
        profile.failures = profile.failures.saturating_add(1);
    }
    result
}
