use super::*;
use mesh_engine::{Model, ReferenceBackend};
use std::sync::{
    Barrier,
    atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
                "mesh-store-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            )))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        if let Ok(entries) = fs::read_dir(&self.0) {
            for entry in entries.flatten() {
                let _ = fs::remove_file(entry.path());
            }
            let _ = fs::remove_dir(&self.0);
        }
    }
}
fn config() -> Config {
    Config {
        experts: 16,
        top_k: 2,
        input_size: 7,
        hidden_size: 13,
        seed: 42,
        memory_budget_bytes: 1024 * 1024,
    }
}
#[test]
fn disjoint_materialization_matches_full_identity_with_a_smaller_disk_budget() {
    let config = config();
    let payload = mesh_engine::expert_payload_bytes(&config).unwrap();
    let budget = ((payload + HEADER_BYTES) * 8 + 126 + 16 * 32) as u64;
    let full = Temp::new();
    assert!(DiskStore::create(&full.0, config.clone(), budget).is_err());
    assert!(!full.0.exists());
    let expected = Model::new(config.clone()).unwrap().fingerprint();
    let left = Temp::new();
    let right = Temp::new();
    let even = DiskStore::create_subset(
        &left.0,
        config.clone(),
        budget,
        &(0..16).step_by(2).collect::<Vec<_>>(),
    )
    .unwrap();
    let odd = DiskStore::create_subset(
        &right.0,
        config,
        budget,
        &(1..16).step_by(2).collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(even.model_id(), expected);
    assert_eq!(odd.model_id(), expected);
    for id in 0..16 {
        assert_eq!(even.expert_path(id).unwrap().exists(), id % 2 == 0);
        assert_eq!(odd.expert_path(id).unwrap().exists(), id % 2 == 1);
    }
    let cache = ExpertCache::new(Arc::new(even), payload).unwrap();
    assert!(cache.acquire(0).is_ok());
    assert_eq!(
        cache.acquire(1).err().unwrap().kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(fs::read_dir(&left.0).unwrap().count(), 9);
}
#[test]
fn invalid_subsets_reject_before_files_are_created() {
    for ids in [&[1, 1][..], &[3, 1], &[16]] {
        let temp = Temp::new();
        assert!(DiskStore::create_subset(&temp.0, config(), 1024 * 1024, ids).is_err());
        assert!(!temp.0.exists());
    }
    let temp = Temp::new();
    let empty = DiskStore::create_subset(&temp.0, config(), 126 + 16 * 32, &[]).unwrap();
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
    assert_eq!(
        DiskStore::open(&temp.0, 1024 * 1024).unwrap().model_id(),
        empty.model_id()
    );
}
fn store() -> (Temp, Arc<DiskStore>) {
    let temp = Temp::new();
    let store = Arc::new(DiskStore::create(&temp.0, config(), 1024 * 1024).unwrap());
    (temp, store)
}
#[test]
fn cached_matches_reference_and_warm_hits() {
    let (temp, store) = store();
    let reference = Model::new(config()).unwrap();
    assert_eq!(store.model_id(), reference.fingerprint());
    let model = CachedModel::open(&temp.0, store.payload * 2, 1024 * 1024).unwrap();
    assert_eq!(model.cache().stats().unwrap().bytes_read, 0);
    let expected = reference
        .infer(&reference.input(), &ReferenceBackend)
        .unwrap();
    for _ in 0..2 {
        assert_eq!(
            model.infer(&model.input(), &ReferenceBackend).unwrap(),
            expected
        );
    }
    let stats = model.cache().stats().unwrap();
    assert_eq!((stats.loads, stats.misses, stats.hits), (2, 2, 2));
    assert_eq!(stats.peak_payload_bytes, store.payload * 2);
    assert_eq!(
        stats.bytes_read,
        ((store.payload + HEADER_BYTES) * 2) as u64
    );
    let tiny = CachedModel::open(&temp.0, store.payload, 1024 * 1024).unwrap();
    assert_eq!(
        tiny.infer(&tiny.input(), &ReferenceBackend).unwrap(),
        expected
    );
    assert!(tiny.cache().stats().unwrap().peak_payload_bytes <= store.payload);
}
#[test]
fn pinning_weak_upgrade_and_budget() {
    let (_temp, store) = store();
    assert!(ExpertCache::new(store.clone(), store.payload - 1).is_err());
    let cache = ExpertCache::new(store.clone(), store.payload).unwrap();
    let pinned = cache.acquire(0).unwrap();
    let weak = Arc::downgrade(&pinned);
    assert_eq!(
        cache.acquire(1).unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    assert_eq!(cache.clear_unpinned().unwrap(), 0);
    drop(pinned);
    let upgraded = weak.upgrade().unwrap();
    assert!(cache.acquire(1).is_err());
    drop(upgraded);
    drop(cache.acquire(1).unwrap());
    assert!(weak.upgrade().is_none());
    assert_eq!(cache.clear_unpinned().unwrap(), store.payload);
    assert_eq!(cache.stats().unwrap().resident_bytes, 0);
}
#[test]
fn least_recently_used_is_evicted() {
    let (_temp, store) = store();
    let cache = ExpertCache::new(store.clone(), store.payload * 2).unwrap();
    for id in [0, 1, 0, 2, 0] {
        drop(cache.acquire(id).unwrap());
    }
    assert_eq!(cache.stats().unwrap().loads, 3);
    drop(cache.acquire(1).unwrap());
    let stats = cache.stats().unwrap();
    assert_eq!((stats.loads, stats.evictions), (4, 2));
    assert!(stats.peak_payload_bytes <= store.payload * 2);
}
#[test]
fn concurrent_load_is_single_flight() {
    let (_temp, store) = store();
    let cache = Arc::new(ExpertCache::new(store.clone(), store.payload).unwrap());
    let barrier = Arc::new(Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let cache = cache.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                cache.acquire(3).unwrap()
            })
        })
        .collect();
    let weights: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(weights.iter().all(|w| Arc::ptr_eq(w, &weights[0])));
    let stats = cache.stats().unwrap();
    assert_eq!((stats.loads, stats.misses, stats.hits), (1, 1, 7));
}
#[test]
fn corrupt_truncated_oversized_and_nonfinite_fail_without_budget_leak() {
    let (_temp, store) = store();
    let cache = ExpertCache::new(store.clone(), store.payload).unwrap();
    let path = store.expert_path(0).unwrap();
    let original = fs::read(&path).unwrap();
    let mut corrupt = original.clone();
    corrupt[HEADER_BYTES + 3] ^= 1;
    let mut oversized = original.clone();
    oversized.push(0);
    let mut nan = original.clone();
    nan[HEADER_BYTES..HEADER_BYTES + 4].copy_from_slice(&f32::NAN.to_bits().to_be_bytes());
    let mut wrong_header = original.clone();
    wrong_header[6] = 1;
    for bytes in [
        corrupt,
        original[..original.len() - 1].to_vec(),
        oversized,
        nan,
        wrong_header,
    ] {
        fs::write(&path, bytes).unwrap();
        assert!(cache.acquire(0).is_err());
        assert_eq!(cache.stats().unwrap().resident_bytes, 0);
    }
    fs::write(path, original).unwrap();
    drop(cache.acquire(0).unwrap());
    assert_eq!(cache.stats().unwrap().load_errors, 5);
    assert_eq!(cache.stats().unwrap().loads, 1);
    assert!(cache.acquire(16).is_err());
}
#[test]
fn manifest_validation_and_creation_limits() {
    let temp = Temp::new();
    assert!(DiskStore::create(&temp.0, config(), 1).is_err());
    assert!(!temp.0.exists());
    let store = DiskStore::create(&temp.0, config(), 1024 * 1024).unwrap();
    assert!(DiskStore::create(&temp.0, config(), 1024 * 1024).is_err());
    let path = temp.0.join("manifest.bin");
    let original = fs::read(&path).unwrap();
    let mut checksum_bad = original.clone();
    checksum_bad[30] ^= 1;
    fs::write(&path, checksum_bad).unwrap();
    assert!(DiskStore::open(&temp.0, 1024 * 1024).is_err());
    let mut duplicate = original.clone();
    duplicate.copy_within(94..126, 126);
    let end = duplicate.len() - 32;
    let checksum = Sha256::digest(&duplicate[..end]);
    duplicate[end..].copy_from_slice(&checksum);
    fs::write(&path, duplicate).unwrap();
    assert!(DiskStore::open(&temp.0, 1024 * 1024).is_err());
    for offset in [4, 6] {
        let mut bytes = original.clone();
        bytes[offset] ^= 127;
        let n = bytes.len() - 32;
        let checksum = Sha256::digest(&bytes[..n]);
        bytes[n..].copy_from_slice(&checksum);
        fs::write(&path, bytes).unwrap();
        assert!(DiskStore::open(&temp.0, 1024 * 1024).is_err());
    }
    fs::write(&path, &original).unwrap();
    assert_eq!(
        DiskStore::open(&temp.0, 1024 * 1024).unwrap().model_id(),
        store.model_id()
    );
    fs::remove_file(path).unwrap();
    assert!(DiskStore::open(&temp.0, 1024 * 1024).is_err());
}
