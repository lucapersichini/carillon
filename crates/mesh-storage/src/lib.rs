//! Synthetic f32 expert files and a payload-bounded, pinned RAM cache.
//! Filesystem/page cache, allocator, metadata and backend scratch are extra.
use mesh_engine::{
    ComputeBackend, Config, ExpertWeights, SyntheticRouter, Tensor, expert_payload_bytes,
    generate_expert,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
const MAX_EXPERTS: usize = 4096;
const MAX_EXPERT_BYTES: usize = 256 * 1024 * 1024;
const MAX_MANIFEST: usize = 126 + MAX_EXPERTS * 32;
const HEADER_BYTES: usize = 18;
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
#[cfg(test)]
mod tests;
fn shape(config: &Config) -> io::Result<usize> {
    if config.experts > MAX_EXPERTS || config.input_size > 65_536 || config.hidden_size > 65_536 {
        return Err(invalid("store shape exceeds limits"));
    }
    let bytes = expert_payload_bytes(config).map_err(io::Error::other)?;
    if bytes > MAX_EXPERT_BYTES {
        return Err(invalid("expert exceeds 256 MiB"));
    }
    Ok(bytes)
}
fn hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}
fn parts(expert: &ExpertWeights) -> [&[f32]; 4] {
    [
        expert.w1().data(),
        expert.b1(),
        expert.w2().data(),
        expert.b2(),
    ]
}
fn float_chunks(values: &[f32], mut visit: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut buffer = [0_u8; 4096];
    for chunk in values.chunks(1024) {
        for (value, bytes) in chunk.iter().zip(buffer.as_chunks_mut::<4>().0) {
            bytes.copy_from_slice(&value.to_bits().to_be_bytes());
        }
        visit(&buffer[..chunk.len() * 4])?;
    }
    Ok(())
}
fn hash_floats(hash: &mut Sha256, values: &[f32]) {
    float_chunks(values, |bytes| {
        hash.update(bytes);
        Ok(())
    })
    .expect("hash callback cannot fail");
}
fn header(config: &Config, id: usize) -> [u8; HEADER_BYTES] {
    let mut bytes = [0; HEADER_BYTES];
    bytes[..4].copy_from_slice(b"MMEX");
    bytes[4..6].copy_from_slice(&1_u16.to_be_bytes());
    for (offset, value) in [(6, id), (10, config.input_size), (14, config.hidden_size)] {
        bytes[offset..offset + 4].copy_from_slice(&(value as u32).to_be_bytes());
    }
    bytes
}
fn new_file(path: &Path) -> io::Result<BufWriter<File>> {
    Ok(BufWriter::with_capacity(
        4096,
        OpenOptions::new().write(true).create_new(true).open(path)?,
    ))
}
/// Trusted local manifest plus immutable expected per-expert hashes.
/// Integrity checks do not authenticate a manifest replaced together with weights.
pub struct DiskStore {
    root: PathBuf,
    config: Config,
    model_id: [u8; 32],
    router_id: [u8; 32],
    hashes: Vec<[u8; 32]>,
    payload: usize,
}
impl DiskStore {
    /// Generate only one expert at a time. The new directory is never overwritten;
    /// manifest is written last. A failed/crashed creation may leave a partial store.
    pub fn create(path: &Path, config: Config, disk_budget_bytes: u64) -> io::Result<Self> {
        Self::create_impl(path, config, disk_budget_bytes, None)
    }
    /// Materialize only sorted unique owned experts. All experts are generated
    /// transiently one at a time to preserve the full-model content identity;
    /// unowned weights are never written. Budget covers actual files+manifest,
    /// not a filesystem quota or total process RSS.
    pub fn create_subset(
        path: &Path,
        config: Config,
        disk_budget_bytes: u64,
        owned: &[usize],
    ) -> io::Result<Self> {
        Self::create_impl(path, config, disk_budget_bytes, Some(owned))
    }
    fn create_impl(
        path: &Path,
        config: Config,
        disk_budget_bytes: u64,
        owned: Option<&[usize]>,
    ) -> io::Result<Self> {
        let payload = shape(&config)?;
        if owned.is_some_and(|ids| {
            ids.len() > config.experts
                || ids.iter().any(|id| *id >= config.experts)
                || ids.windows(2).any(|pair| pair[0] >= pair[1])
        }) {
            return Err(invalid("owned experts must be sorted, unique and in range"));
        }
        let router_bytes = config
            .experts
            .checked_mul(config.input_size)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("router size overflow"))?;
        let preparation = payload
            .checked_add(router_bytes)
            .and_then(|n| n.checked_add(16 * 1024))
            .ok_or_else(|| invalid("preparation size overflow"))?;
        if preparation > config.memory_budget_bytes {
            return Err(invalid(
                "preparation exceeds memory payload/workspace budget",
            ));
        }
        let file_bytes = (payload + HEADER_BYTES) as u64;
        let total = file_bytes
            .checked_mul(owned.map_or(config.experts, |ids| ids.len()) as u64)
            .and_then(|n| n.checked_add((126 + config.experts * 32) as u64))
            .ok_or_else(|| invalid("disk size overflow"))?;
        if total > disk_budget_bytes {
            return Err(invalid("store exceeds disk budget"));
        }
        let router = SyntheticRouter::new(config.clone()).map_err(io::Error::other)?;
        let mut model = Sha256::new();
        model.update(b"mesh-moe/synthetic-ffn-relu-f32/v1\0");
        for n in [
            config.experts,
            config.top_k,
            config.input_size,
            config.hidden_size,
        ] {
            model.update((n as u64).to_be_bytes());
        }
        hash_floats(&mut model, router.weights().data());
        let mut router_hash = Sha256::new();
        hash_floats(&mut router_hash, router.weights().data());
        fs::create_dir(path)?;
        let mut hashes = Vec::with_capacity(config.experts);
        for id in 0..config.experts {
            let expert = generate_expert(&config, id).map_err(io::Error::other)?;
            let header = header(&config, id);
            let mut hash = Sha256::new();
            hash.update(header);
            for values in parts(&expert) {
                hash_floats(&mut hash, values);
                hash_floats(&mut model, values);
            }
            let digest: [u8; 32] = hash.finalize().into();
            if owned.is_none_or(|ids| ids.binary_search(&id).is_ok()) {
                let mut file = new_file(&path.join(format!("{}.expert", hex(&digest))))?;
                file.write_all(&header)?;
                for values in parts(&expert) {
                    float_chunks(values, |bytes| file.write_all(bytes))?;
                }
                file.flush()?;
                file.get_ref().sync_all()?;
            }
            hashes.push(digest);
        }
        let store = Self {
            root: path.to_owned(),
            config,
            model_id: model.finalize().into(),
            router_id: router_hash.finalize().into(),
            hashes,
            payload,
        };
        store.write_manifest()?;
        Ok(store)
    }
    fn write_manifest(&self) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(126 + self.config.experts * 32);
        bytes.extend_from_slice(b"MMST");
        bytes.extend_from_slice(&1_u16.to_be_bytes());
        for n in [
            self.config.experts,
            self.config.top_k,
            self.config.input_size,
            self.config.hidden_size,
        ] {
            bytes.extend_from_slice(&(n as u32).to_be_bytes());
        }
        bytes.extend_from_slice(&self.config.seed.to_be_bytes());
        bytes.extend_from_slice(&self.model_id);
        bytes.extend_from_slice(&self.router_id);
        for hash in &self.hashes {
            bytes.extend_from_slice(hash);
        }
        let digest = Sha256::digest(&bytes);
        bytes.extend_from_slice(&digest);
        let mut file = new_file(&self.root.join("manifest.bin"))?;
        file.write_all(&bytes)?;
        file.flush()?;
        file.get_ref().sync_all()
    }
    pub fn open(path: &Path, router_memory_budget_bytes: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        File::open(path.join("manifest.bin"))?
            .take((MAX_MANIFEST + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() < 126 || bytes.len() > MAX_MANIFEST {
            return Err(invalid("invalid manifest size"));
        }
        let end = bytes.len() - 32;
        if Sha256::digest(&bytes[..end]).as_slice() != &bytes[end..] {
            return Err(invalid("manifest checksum mismatch"));
        }
        let mut reader = &bytes[..end];
        let mut magic = [0; 4];
        reader.read_exact(&mut magic)?;
        if magic != *b"MMST" || u16::from_be_bytes(take(&mut reader)?) != 1 {
            return Err(invalid("unsupported manifest"));
        }
        let config = Config {
            experts: u32::from_be_bytes(take(&mut reader)?) as usize,
            top_k: u32::from_be_bytes(take(&mut reader)?) as usize,
            input_size: u32::from_be_bytes(take(&mut reader)?) as usize,
            hidden_size: u32::from_be_bytes(take(&mut reader)?) as usize,
            seed: u64::from_be_bytes(take(&mut reader)?),
            memory_budget_bytes: router_memory_budget_bytes,
        };
        let payload = shape(&config)?;
        if bytes.len() != 126 + config.experts * 32 {
            return Err(invalid("manifest expert table length mismatch"));
        }
        let model_id = take(&mut reader)?;
        let router_id = take(&mut reader)?;
        let mut hashes = Vec::with_capacity(config.experts);
        let mut unique = BTreeSet::new();
        for _ in 0..config.experts {
            let hash = take(&mut reader)?;
            if !unique.insert(hash) {
                return Err(invalid("duplicate expert hash"));
            }
            hashes.push(hash);
        }
        if !reader.is_empty() {
            return Err(invalid("trailing manifest data"));
        }
        Ok(Self {
            root: path.to_owned(),
            config,
            model_id,
            router_id,
            hashes,
            payload,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn model_id(&self) -> [u8; 32] {
        self.model_id
    }
    pub fn expert_payload_bytes(&self) -> usize {
        self.payload
    }
    pub fn expert_path(&self, id: usize) -> io::Result<PathBuf> {
        let hash = self
            .hashes
            .get(id)
            .ok_or_else(|| invalid("unknown expert"))?;
        Ok(self.root.join(format!("{}.expert", hex(hash))))
    }
    pub fn expert_artifact_id(&self, id: usize) -> io::Result<[u8; 32]> {
        self.hashes
            .get(id)
            .copied()
            .ok_or_else(|| invalid("unknown expert"))
    }
    fn load(&self, id: usize, bytes_read: &mut u64) -> io::Result<ExpertWeights> {
        let file = File::open(self.expert_path(id)?)?;
        let expected = self.payload + HEADER_BYTES;
        if file.metadata()?.len() != expected as u64 {
            return Err(invalid("expert file length mismatch"));
        }
        let mut reader = DigestReader {
            inner: BufReader::with_capacity(4096, file),
            hash: Sha256::new(),
            bytes: 0,
        };
        let result = (|| {
            let actual: [u8; HEADER_BYTES] = take(&mut reader)?;
            if actual != header(&self.config, id) {
                return Err(invalid("expert header mismatch"));
            }
            let d = self.config.input_size;
            let h = self.config.hidden_size;
            let w1 = read_floats(&mut reader, d * h)?;
            let b1 = read_floats(&mut reader, h)?;
            let w2 = read_floats(&mut reader, d * h)?;
            let b2 = read_floats(&mut reader, d)?;
            let mut extra = [0];
            if reader.read(&mut extra)? != 0 {
                return Err(invalid("trailing expert data"));
            }
            let digest: [u8; 32] = reader.hash.clone().finalize().into();
            if digest != self.hashes[id] {
                return Err(invalid("expert checksum mismatch"));
            }
            ExpertWeights::new(
                Tensor::new(h, d, w1).map_err(io::Error::other)?,
                b1,
                Tensor::new(d, h, w2).map_err(io::Error::other)?,
                b2,
            )
            .map_err(io::Error::other)
        })();
        *bytes_read = bytes_read.saturating_add(reader.bytes);
        result
    }
}
fn take<const N: usize>(reader: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}
struct DigestReader<R> {
    inner: R,
    hash: Sha256,
    bytes: u64,
}
impl<R: Read> Read for DigestReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        self.bytes = self.bytes.saturating_add(n as u64);
        Ok(n)
    }
}
fn read_floats(reader: &mut impl Read, len: usize) -> io::Result<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(io::Error::other)?;
    let mut bytes = [0; 4096];
    let mut remaining = len;
    while remaining > 0 {
        let count = remaining.min(1024);
        reader.read_exact(&mut bytes[..count * 4])?;
        for bytes in bytes[..count * 4].as_chunks::<4>().0 {
            let value = f32::from_bits(u32::from_be_bytes(*bytes));
            if !value.is_finite() {
                return Err(invalid("nonfinite expert weight"));
            }
            values.push(value);
        }
        remaining -= count;
    }
    Ok(values)
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub loads: u64,
    pub load_errors: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub resident_bytes: usize,
    pub peak_payload_bytes: usize,
    pub busy: u64,
}
struct Entry {
    weights: Arc<ExpertWeights>,
    used: u64,
}
struct State {
    entries: BTreeMap<usize, Entry>,
    tick: u64,
    stats: CacheStats,
}
/// Returned Arcs pin weights. All loading is serialized, including different IDs;
/// this simple single-flight policy avoids duplicate copies. Admission limits for
/// callers waiting on the mutex must be enforced by the embedding runtime.
pub struct ExpertCache {
    store: Arc<DiskStore>,
    budget: usize,
    state: Mutex<State>,
}
impl ExpertCache {
    pub fn new(store: Arc<DiskStore>, budget_bytes: usize) -> io::Result<Self> {
        if budget_bytes < store.payload {
            return Err(invalid("cache budget cannot hold one expert"));
        }
        Ok(Self {
            store,
            budget: budget_bytes,
            state: Mutex::new(State {
                entries: BTreeMap::new(),
                tick: 0,
                stats: CacheStats::default(),
            }),
        })
    }
    pub fn acquire(&self, id: usize) -> io::Result<Arc<ExpertWeights>> {
        if id >= self.store.config.experts {
            return Err(invalid("unknown expert"));
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| io::Error::other("cache lock poisoned"))?;
        state.tick = state.tick.saturating_add(1);
        let tick = state.tick;
        if let Some(entry) = state.entries.get_mut(&id) {
            entry.used = tick;
            let weights = entry.weights.clone();
            state.stats.hits = state.stats.hits.saturating_add(1);
            return Ok(weights);
        }
        state.stats.misses = state.stats.misses.saturating_add(1);
        while state.stats.resident_bytes > self.budget - self.store.payload {
            if !evict_one(&mut state) {
                state.stats.busy = state.stats.busy.saturating_add(1);
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "cache capacity pinned by active experts",
                ));
            }
        }
        // Capacity is reserved under the lock before allocating the decoded payload.
        state.stats.peak_payload_bytes = state
            .stats
            .peak_payload_bytes
            .max(state.stats.resident_bytes + self.store.payload);
        let result = self.store.load(id, &mut state.stats.bytes_read);
        let weights = match result {
            Ok(weights) => Arc::new(weights),
            Err(error) => {
                state.stats.load_errors = state.stats.load_errors.saturating_add(1);
                return Err(error);
            }
        };
        state.stats.loads = state.stats.loads.saturating_add(1);
        state.stats.resident_bytes += self.store.payload;
        state.entries.insert(
            id,
            Entry {
                weights: weights.clone(),
                used: tick,
            },
        );
        Ok(weights)
    }
    pub fn stats(&self) -> io::Result<CacheStats> {
        Ok(self
            .state
            .lock()
            .map_err(|_| io::Error::other("cache lock poisoned"))?
            .stats)
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget
    }
    pub fn clear_unpinned(&self) -> io::Result<usize> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| io::Error::other("cache lock poisoned"))?;
        let before = state.stats.resident_bytes;
        while evict_one(&mut state) {}
        Ok(before - state.stats.resident_bytes)
    }
}
fn evict_one(state: &mut State) -> bool {
    let mut candidates: Vec<_> = state
        .entries
        .iter()
        .map(|(id, entry)| (entry.used, *id))
        .collect();
    candidates.sort_unstable();
    for (_, id) in candidates {
        let entry = state
            .entries
            .remove(&id)
            .expect("candidate exists under lock");
        // try_unwrap is atomic with respect to Weak upgrades. strong_count alone
        // cannot prove that the payload will actually be freed by eviction.
        match Arc::try_unwrap(entry.weights) {
            Ok(weights) => {
                let bytes = (weights.w1().data().len()
                    + weights.b1().len()
                    + weights.w2().data().len()
                    + weights.b2().len())
                    * 4;
                drop(weights);
                state.stats.resident_bytes -= bytes;
                state.stats.evictions = state.stats.evictions.saturating_add(1);
                return true;
            }
            Err(weights) => {
                state.entries.insert(
                    id,
                    Entry {
                        weights,
                        used: entry.used,
                    },
                );
            }
        }
    }
    false
}
pub struct CachedModel {
    router: SyntheticRouter,
    cache: ExpertCache,
}
impl CachedModel {
    pub fn open(
        path: &Path,
        cache_budget_bytes: usize,
        router_memory_budget_bytes: usize,
    ) -> io::Result<Self> {
        let store = Arc::new(DiskStore::open(path, router_memory_budget_bytes)?);
        let router = SyntheticRouter::new(store.config.clone()).map_err(io::Error::other)?;
        let mut digest = Sha256::new();
        hash_floats(&mut digest, router.weights().data());
        let digest: [u8; 32] = digest.finalize().into();
        if digest != store.router_id {
            return Err(invalid("router recipe/content mismatch"));
        }
        Ok(Self {
            router,
            cache: ExpertCache::new(store, cache_budget_bytes)?,
        })
    }
    pub fn config(&self) -> &Config {
        self.router.config()
    }
    pub fn model_id(&self) -> [u8; 32] {
        self.cache.store.model_id
    }
    pub fn input(&self) -> Vec<f32> {
        self.router.input()
    }
    pub fn cache(&self) -> &ExpertCache {
        &self.cache
    }
    /// Artifact identity from the same immutable manifest used for execution.
    pub fn expert_artifact_id(&self, id: usize) -> io::Result<[u8; 32]> {
        self.cache.store.expert_artifact_id(id)
    }
    pub fn routes(&self, input: &[f32]) -> io::Result<Vec<mesh_engine::Route>> {
        self.router.routes(input).map_err(io::Error::other)
    }
    pub fn execute_expert(
        &self,
        id: usize,
        input: &[f32],
        backend: &dyn ComputeBackend,
    ) -> io::Result<Vec<f32>> {
        if input.len() != self.config().input_size || input.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid expert input"));
        }
        let weights = self.cache.acquire(id)?;
        backend
            .execute_expert(&weights, input)
            .map_err(io::Error::other)
    }
    pub fn infer(&self, input: &[f32], backend: &dyn ComputeBackend) -> io::Result<Vec<f32>> {
        let routes = self.routes(input)?;
        let mut output = vec![0.; self.config().input_size];
        for route in routes {
            let values = self.execute_expert(route.expert, input, backend)?;
            if values.len() != output.len() || values.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid backend output"));
            }
            for (out, value) in output.iter_mut().zip(values) {
                *out += route.weight * value;
            }
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite aggregate"));
        }
        Ok(output)
    }
}
