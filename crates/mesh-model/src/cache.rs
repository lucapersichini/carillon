//! Single-owner LRU of immutable decoded experts. The only handles that leave it are the read-only ones of a sealed
//! resident shard (`handles`), taken once the shard is complete and no request can load or evict any more.
use crate::Result;
use mesh_engine::gated::GatedExpert;
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Arc};
pub(crate) const MAX_CACHE_ENTRIES: usize = 1024;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ExpertCacheKey([u8; 32]);
impl ExpertCacheKey {
    /// Bind expert ID, authenticated bundle digest, and ordered matrix selection.
    /// The trusted loader must actually verify this bundle/selection on a miss.
    pub fn new(expert: usize, bundle_sha256: [u8; 32], names: &[&str]) -> Result<Self> {
        Self::with_domain(expert, bundle_sha256, names, b"mesh-gated-cache-v1")
    }
    /// Representation identity is separate from numerical kernel policy.
    /// BF16 and widened F32 snapshots cannot alias even for the same bundle.
    #[cfg(feature = "bf16-cpu")]
    pub fn original_bf16(expert: usize, bundle_sha256: [u8; 32], names: &[&str]) -> Result<Self> {
        Self::with_domain(
            expert,
            bundle_sha256,
            names,
            b"mesh-gated-original-bf16-cache-v1",
        )
    }
    fn with_domain(
        expert: usize,
        bundle_sha256: [u8; 32],
        names: &[&str],
        domain: &[u8],
    ) -> Result<Self> {
        if names.len() != 3 || names.iter().any(|n| n.is_empty() || n.len() > 256) {
            return Err("cache key requires three bounded matrix names".into());
        }
        if names[0] == names[1] || names[0] == names[2] || names[1] == names[2] {
            return Err("duplicate cache matrix selection".into());
        }
        let mut hash = Sha256::new();
        hash.update(domain);
        hash.update(u64::try_from(expert)?.to_le_bytes());
        hash.update(bundle_sha256);
        for name in names {
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
        }
        Ok(Self(hash.finalize().into()))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheMetrics {
    pub hits: u64,
    pub misses: u64,
    pub load_attempts: u64,
    pub load_failures: u64,
    pub admission_rejections: u64,
    pub evictions: u64,
    pub resident_bytes: usize,
    pub peak_resident_bytes: usize,
}
/// Weight payload supplied by a trusted loader: the bytes the expert occupies in memory, which may be fewer than
/// the logical size it was reserved at (the split layout of ADR 0069). Not an allocator/RSS cap.
pub trait CachePayload {
    fn cache_payload_bytes(&self) -> Result<usize>;
}
impl CachePayload for GatedExpert {
    fn cache_payload_bytes(&self) -> Result<usize> {
        Ok(self.payload_bytes()?)
    }
}
#[cfg(feature = "bf16-cpu")]
impl CachePayload for mesh_engine::bf16::Bf16GatedExpert {
    fn cache_payload_bytes(&self) -> Result<usize> {
        Ok(self.resident_bytes()?)
    }
}
struct Entry<E> {
    key: ExpertCacheKey,
    expert: Arc<E>,
    /// The reservation the caller declared for this expert, which a hit must repeat.
    declared: usize,
    /// What the loaded expert really occupies, at most `declared`.
    bytes: usize,
}
pub struct ExpertCache<E> {
    budget: usize,
    max_entries: usize,
    entries: VecDeque<Entry<E>>,
    metrics: CacheMetrics,
}
/// Existing concrete interface, preserving its F32-only callback type.
pub type GatedExpertCache = ExpertCache<GatedExpert>;
#[cfg(feature = "bf16-cpu")]
pub type Bf16ExpertCache = ExpertCache<mesh_engine::bf16::Bf16GatedExpert>;
impl<E: CachePayload> ExpertCache<E> {
    /// Budget covers decoded weight payload only. Source buffers, loader scratch,
    /// activations, metadata, allocator overhead and process RSS are excluded.
    pub fn new(budget: usize, max_entries: usize) -> Result<Self> {
        if !(1..=MAX_CACHE_ENTRIES).contains(&max_entries) {
            return Err("cache entry limit must be 1..1024".into());
        }
        let mut entries = VecDeque::new();
        entries.try_reserve_exact(max_entries)?;
        Ok(Self {
            budget,
            max_entries,
            entries,
            metrics: CacheMetrics::default(),
        })
    }
    pub fn metrics(&self) -> CacheMetrics {
        self.metrics
    }
    /// Independent metadata bound; byte admission still applies to every entry.
    pub fn entry_limit(&self) -> usize {
        self.max_entries
    }
    pub fn payload_budget(&self) -> usize {
        self.budget
    }

    /// Borrow prevents another mutation/load while the expert is in use. Evict
    /// before loading, reserving the expected (largest possible) decoded bytes. A
    /// trusted loader must honor that reservation; arbitrary callback allocations
    /// cannot be bounded. The entry is then accounted at the bytes the loaded expert
    /// really occupies, which may be fewer, so that more experts fit the budget.
    /// Failed loads can leave prior evictions in effect, never partial entries.
    /// A hit reuses the verified in-memory snapshot without rereading the file.
    pub fn get_or_load(
        &mut self,
        key: ExpertCacheKey,
        expected_bytes: usize,
        load: impl FnOnce() -> Result<E>,
    ) -> Result<&E> {
        if let Some(index) = self.entries.iter().position(|e| e.key == key) {
            if self.entries[index].declared != expected_bytes {
                self.metrics.admission_rejections =
                    self.metrics.admission_rejections.saturating_add(1);
                return Err("cached payload declaration changed".into());
            }
            self.metrics.hits = self.metrics.hits.saturating_add(1);
            let entry = self
                .entries
                .remove(index)
                .ok_or("cache invariant violated")?;
            self.entries.push_back(entry);
            return Ok(self
                .entries
                .back()
                .ok_or("cache invariant violated")?
                .expert
                .as_ref());
        }
        self.metrics.misses = self.metrics.misses.saturating_add(1);
        if expected_bytes == 0 || expected_bytes > self.budget {
            self.metrics.admission_rejections = self.metrics.admission_rejections.saturating_add(1);
            return Err("expert does not fit cache payload budget".into());
        }
        while self.entries.len() >= self.max_entries
            || self.metrics.resident_bytes > self.budget - expected_bytes
        {
            let entry = self
                .entries
                .pop_front()
                .ok_or("cache accounting invariant violated")?;
            self.metrics.resident_bytes -= entry.bytes;
            self.metrics.evictions = self.metrics.evictions.saturating_add(1);
        }
        self.metrics.load_attempts = self.metrics.load_attempts.saturating_add(1);
        let loaded = load().and_then(|expert| {
            let bytes = expert.cache_payload_bytes()?;
            if bytes == 0 || bytes > expected_bytes {
                return Err("loaded expert exceeds reserved payload".into());
            }
            Ok((expert, bytes))
        });
        let (expert, bytes) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                self.metrics.load_failures = self.metrics.load_failures.saturating_add(1);
                return Err(error);
            }
        };
        self.entries.push_back(Entry {
            key,
            expert: Arc::new(expert),
            declared: expected_bytes,
            bytes,
        });
        self.metrics.resident_bytes += bytes;
        self.metrics.peak_resident_bytes = self
            .metrics
            .peak_resident_bytes
            .max(self.metrics.resident_bytes);
        Ok(self
            .entries
            .back()
            .ok_or("cache invariant violated")?
            .expert
            .as_ref())
    }
    /// Read-only handles to every cached expert, by key. They keep the decoded weights alive and change nothing in the
    /// cache (no hit, no reordering): meant for a sealed resident shard, which never loads or evicts again.
    pub fn handles(&self) -> Vec<(ExpertCacheKey, Arc<E>)> {
        self.entries
            .iter()
            .map(|e| (e.key, Arc::clone(&e.expert)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::Tensor;
    fn expert(scale: f32) -> GatedExpert {
        GatedExpert::new(
            Tensor::new(1, 1, vec![1.]).unwrap(),
            Tensor::new(1, 1, vec![scale]).unwrap(),
            Tensor::new(1, 1, vec![1.]).unwrap(),
        )
        .unwrap()
    }
    fn key(id: usize) -> ExpertCacheKey {
        ExpertCacheKey::new(id, [1; 32], &["gate", "up", "down"]).unwrap()
    }
    #[test]
    fn same_id_with_new_content_keeps_distinct_immutable_snapshots() {
        let mut cache = GatedExpertCache::new(24, 2).unwrap();
        let original = key(1);
        let changed = ExpertCacheKey::new(1, [2; 32], &["gate", "up", "down"]).unwrap();
        let a = cache
            .get_or_load(original, 12, || Ok(expert(1.)))
            .unwrap()
            .execute(&[1.], 12)
            .unwrap()[0];
        let b = cache
            .get_or_load(changed, 12, || Ok(expert(2.)))
            .unwrap()
            .execute(&[1.], 12)
            .unwrap()[0];
        assert!((2. * a - b).abs() < 1e-6);
        assert_eq!(
            cache
                .get_or_load(original, 12, || panic!("verified snapshot retained"))
                .unwrap()
                .execute(&[1.], 12)
                .unwrap()[0],
            a
        );
        assert_eq!(
            (cache.metrics().load_attempts, cache.metrics().hits),
            (2, 1)
        );
    }
    #[test]
    fn lru_hits_refresh_recency_and_evict_before_loading() {
        let mut cache = GatedExpertCache::new(24, 2).unwrap();
        for id in [1, 2] {
            cache
                .get_or_load(key(id), 12, || Ok(expert(id as f32)))
                .unwrap();
        }
        let expected = expert(1.).execute(&[1.], 12).unwrap();
        assert_eq!(
            cache
                .get_or_load(key(1), 12, || panic!("hit must not load"))
                .unwrap()
                .execute(&[1.], 12)
                .unwrap(),
            expected
        );
        cache.get_or_load(key(3), 12, || Ok(expert(3.))).unwrap();
        cache
            .get_or_load(key(1), 12, || panic!("recent entry retained"))
            .unwrap();
        cache.get_or_load(key(2), 12, || Ok(expert(2.))).unwrap();
        let m = cache.metrics();
        assert_eq!(
            (m.hits, m.misses, m.evictions, m.load_attempts),
            (2, 4, 2, 4)
        );
        assert_eq!((m.resident_bytes, m.peak_resident_bytes), (24, 24));
    }
    #[test]
    fn budget_reservation_and_bad_loads_do_not_poison_cache() {
        let mut cache = GatedExpertCache::new(12, 4).unwrap();
        assert!(
            cache
                .get_or_load(key(1), 13, || panic!("must preflight"))
                .is_err()
        );
        cache.get_or_load(key(1), 12, || Ok(expert(1.))).unwrap();
        assert!(
            cache
                .get_or_load(key(2), 12, || Err("corrupt file".into()))
                .is_err()
        );
        assert_eq!(cache.metrics().resident_bytes, 0);
        assert!(cache.get_or_load(key(2), 11, || Ok(expert(2.))).is_err());
        assert_eq!(cache.metrics().resident_bytes, 0);
        cache.get_or_load(key(2), 12, || Ok(expert(2.))).unwrap();
        assert!(
            cache
                .get_or_load(key(2), 11, || panic!("inconsistent hit"))
                .is_err()
        );
        assert_eq!(cache.metrics().load_failures, 2);
        assert_eq!(cache.metrics().admission_rejections, 2);
        assert_eq!(cache.metrics().peak_resident_bytes, 12);
    }
    #[test]
    fn an_expert_smaller_than_its_reservation_is_accounted_at_its_real_size() {
        // Reserved at 12 bytes, occupying 6: five fit a 36-byte budget, where reservations alone would allow three.
        struct Smaller(usize);
        impl CachePayload for Smaller {
            fn cache_payload_bytes(&self) -> Result<usize> {
                Ok(self.0)
            }
        }
        let mut cache = ExpertCache::<Smaller>::new(36, 8).unwrap();
        for id in 1..=5 {
            cache.get_or_load(key(id), 12, || Ok(Smaller(6))).unwrap();
        }
        let m = cache.metrics();
        assert_eq!((m.resident_bytes, m.evictions), (30, 0));
        // A hit repeats the declared reservation, not the real size.
        cache
            .get_or_load(key(1), 12, || panic!("retained"))
            .unwrap();
        assert!(
            cache
                .get_or_load(key(1), 6, || panic!("declaration changed"))
                .is_err()
        );
        // The next expert needs 12 free bytes before it loads: one leaves, then it takes 6.
        cache.get_or_load(key(6), 12, || Ok(Smaller(6))).unwrap();
        assert_eq!(
            (cache.metrics().resident_bytes, cache.metrics().evictions),
            (30, 1)
        );
        // Larger than reserved, or empty, is refused.
        for bytes in [13, 0] {
            assert!(
                cache
                    .get_or_load(key(7), 12, || Ok(Smaller(bytes)))
                    .is_err()
            );
        }
    }
    #[test]
    fn content_selection_and_entry_limit_are_enforced() {
        let base = key(1);
        assert_ne!(
            base,
            ExpertCacheKey::new(1, [2; 32], &["gate", "up", "down"]).unwrap()
        );
        assert_ne!(
            base,
            ExpertCacheKey::new(1, [1; 32], &["up", "gate", "down"]).unwrap()
        );
        assert!(ExpertCacheKey::new(1, [1; 32], &["gate", "gate", "down"]).is_err());
        assert!(GatedExpertCache::new(100, 0).is_err());
        let mut cache = GatedExpertCache::new(100, 1).unwrap();
        for id in [1, 2, 1] {
            cache.get_or_load(key(id), 12, || Ok(expert(1.))).unwrap();
        }
        assert_eq!(cache.metrics().evictions, 2);
        assert_eq!(cache.metrics().peak_resident_bytes, 12);
        let mut disabled = GatedExpertCache::new(0, 1).unwrap();
        assert!(
            disabled
                .get_or_load(base, 12, || panic!("zero budget"))
                .is_err()
        );
    }
}
