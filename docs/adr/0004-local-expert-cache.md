# ADR 0004: Streaming expert files and pinned payload cache

Status: accepted for the local synthetic runtime.

The in-memory model requires all experts even when only top-k execute. Add an independent disk store and immutable pinned RAM cache, keeping compute adapters unchanged. Generate and hash one expert at a time; preserve exact M0 weights and content identity. Use versioned content-addressed f32 files, bounded manifest parsing and checksum validation before publishing decoded weights.

Start with serialized loading and LRU. Atomic Arc unwrapping is required for eviction because checking strong_count alone races with Weak upgrades. Account in-flight payload before allocation and return capacity errors when pinned weights block progress. Do not equate a payload budget with a process RSS limit.

This adopts storage-tier separation and measured warm/cold behavior from the research on ds4 and MoE-Infinity conceptually, without copying source. Predictive policies, mmap and asynchronous prefetching wait for demand traces and measurements. The first benchmark confirms severe repeated-load overhead when two selected experts cannot coexist; enough RAM for the working set is valuable. Measurements do not establish physical cold-disk latency or distributed benefits.

Consequences: simple auditable ownership and bounded weight payload, but serialized I/O, full f32 storage, no crash-resume, and no peer cache integration yet. See architecture/expert-cache.md and benchmarks/ssd-cache.md.
