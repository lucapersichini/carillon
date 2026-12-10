# ADR0025: bounded decoded real-expert LRU

Status: accepted for the sequential library/provider experiment; peer defaults unchanged.

`mesh_model::GatedExpertCache` owns immutable F32 `GatedExpert` values. Its key
binds expert ID, expected bundle SHA256 and ordered matrix names with a versioned,
length-delimited SHA256 encoding. A changed digest or projection selection cannot
reuse a previous entry merely because the integer expert ID matches. The loader
is trusted local code and must actually verify the keyed source/selection.

`get_or_load` returns a borrow tied to the mutable cache. No Arc/owned weight
handle escapes, so another cache mutation cannot run while the expert is borrowed.
This is a single-owner synchronous cache, not parallel scheduling, asynchronous
prefetch, pinned-handle accounting or shared concurrent-load coalescing.
LRU lookup is linear in a bounded entry count, maximum1024; hits promote recency.

Before a miss loader runs, reject an expert that does not fit and evict until its
declared decoded payload is reserved. The loader must obey that reservation;
arbitrary callback allocations cannot be controlled. Actual payload must match
the declaration before insertion. The real example's Safetensors decoder limits
allocation to that reservation before materialization. Failed loads leave no
partial entry; evictions already performed remain in effect. No rollback retains
extra weight copies. Hit/miss/load-attempt/failure/rejection/eviction and resident/
peak payload metrics are exposed. Zero budget rejects new loads without invoking
the loader. Saturating event counters avoid overflow.

The budget covers decoded weight vector payload, not raw source buffers, metadata,
allocator overhead, activations, caller input/router or RSS. Entry count is also
bounded. Dropping the cache releases weight ownership; allocator/OS residency is
separate. Hits reuse verified immutable memory without rereading/rechecking disk.
Change the key or drop/recreate the cache to refresh; this is not periodic file
integrity monitoring or a complete model lifecycle service.

The development `compare-sparse-block` example adds `--cache-mib N` (default0,
disabled; maximum512) and `--repeats N` (default1,1..16). Its fixture is the
existing OLMoE shape, reserving24MiB decoded per expert, with source capped32MiB
and expert workspace1MiB. The core cache is shape-agnostic; this example's known
payload is not a universal model estimate. Router is outside cache accounting.
Normal CLI/peer dispatch and the synthetic SSD cache remain unchanged.

[Executed trials](../benchmarks/olmoe-cache.md) compare streaming,96MiB and336MiB
using the same release binary/reference trace, three rotated fresh-process orders,
four repeats of two artificial inputs. Every output is verified. The336MiB cache
fits all14distinct routed experts and avoids subsequent source reads;96MiB holds
four and has zero hits on this trace. Retain that unsuccessful configuration.
No production kernel, transport, mmap or quantized layout is introduced.

Next: natural model activation traces, admission including process memory and
source buffers, measured alternative policies for constrained capacity, and a
gated catalog/protocol provider. No public-network trust or contribution claim.
