# Local expert storage

`mesh-storage` implements the first M3 slice for synthetic f32 weights. `SyntheticRouter` and `generate_expert` preserve the existing generator and full-content model fingerprint while materializing only a router and one expert during preparation. Inference loads selected experts lazily and aggregates them sequentially. Storage location remains separate from `ComputeBackend`.

`DiskStore::create` requires a new directory. Shape, preparation payload/workspace estimate and total file bytes are checked before creation. Each expert is flushed and synced before the manifest is written last. Interrupted creation can leave a partial directory; an absent or truncated manifest fails opening. This is not a resumable or transactionally durable database, and parent directory fsync is not implemented. There is no automatic cleanup of user stores.

## Format version 1

Integers and f32 bits are big-endian. An expert file contains `MMEX`, u16 version, u32 expert ID, u32 input dimension, u32 hidden dimension, then W1, b1, W2, b2. Its filename is SHA-256 of its complete bytes followed by `.expert`. The manifest contains `MMST`, u16 version, four u32 values (expert count, top-k, input, hidden), u64 seed, 32-byte full-model ID, 32-byte router digest, one 32-byte expert file hash per expert, and a trailing SHA-256 of preceding manifest bytes.

The manifest is bounded to 4096 experts and exact length; duplicate hashes, unsupported versions, zero or excessive shapes and checksum mismatches fail. Each expert is at most 256 MiB. File length and header are checked before decoding; floats stream through bounded I/O buffers into their final vectors, with finite-value and final checksum validation before publication. This avoids retaining both a complete serialized file and its decoded copy. Unknown IDs never become arbitrary file paths.

The manifest is trusted local metadata. Checksums detect corruption, not an attacker replacing the manifest and weights together. The stored router digest is checked against the deterministic router recipe when opening `CachedModel`. Model identity is inherited from preparation, not recomputed by opening every expert. Do not accept an unauthenticated remote manifest. Filesystem symlink defenses and signed model manifests remain future work.

## Cache ownership and limits

`ExpertCache::acquire` returns an immutable `Arc<ExpertWeights>`; a caller's strong reference pins its payload. LRU eviction uses `Arc::try_unwrap`, so a racing Weak upgrade cannot leave an evicted allocation alive and unaccounted for. If every candidate is pinned, acquisition returns `WouldBlock`. A global mutex serializes hits and loads, providing single-flight loading even for concurrent requests for one ID. Parallel loading, cancellation and asynchronous prefetching are deferred.

The cache reserves room before decoding. Failed loads publish nothing and leave no reserved capacity. Metrics expose hits, misses, successful/error loads, evictions, busy errors, logical file bytes read, resident payload and peak reserved payload. Peak payload is an upper bound on weights held or being decoded, not measured RSS. The budget applies per live cache; dropping a cache does not destroy handles still held by its callers. Multiple cache instances need an outer process resource controller.

The mutex does not bound the number of waiting callers. A future network embedding must provide admission limits separately; the current CLI runs sequentially.

Cache budget excludes metadata, allocator overhead, I/O buffers, filesystem/page cache, router and numerical backend scratch. Router budget is independent. Preparation estimates one expert, router and 16 KiB workspace; manifest/hash tables and allocator overhead are extra. Concurrent inference adds its own input/output/backend workspace. An SSD stores weights; the CPU executes them after loading.

Tests cover exact reference outputs/fingerprint, warm reuse, single-expert capacity, LRU, strong and Weak pinning, concurrent single-flight loads, corruption, wrong headers, nonfinite/truncated/oversized payloads and recovery after failure. CLI integration creates a store and compares complete output against `run-local`.

Peer integration is now implemented; see cached-peers.md and ADR0005. The serving subset is checked before materialization, and requesting peers load only selected local experts. Separate partial stores and warm/cold application-cache metrics are tested over plaintext and mutual TLS between independent localhost processes. Next: isolated hosts/VMs, physical LAN, asynchronous loading and calibrated scheduling. No public contribution accounting is implemented.
