# Explicit BF16 catalog execution and one shared cache

With mesh-model feature `bf16-cpu`, `RealCatalog` exposes
`execute_bf16(id,input,Bf16Kernel)` and `infer_bf16(input,Bf16Kernel)`.
The existing `execute`/`infer` APIs still use the original F32 reference default.
`infer_with_kernel(input,GatedKernel)` explicitly selects a fixed F32 backend,
matching the existing per-expert selector. No implicit storage conversion,
fallback, auto-tuning or ordinary CLI flag is introduced.

## Identity, ownership and admission

Each catalog has **one** typed LRU and one byte budget shared by F32 and BF16
entries. A F32 entry costs `input*hidden*12` coefficient bytes, an original-BF16
entry `input*hidden*6`. Both representations of one expert may coexist only
within that same budget and catalog-derived entry bound. They do not receive separate budgets.
Different catalog instances remain separately owned; this is not a process-wide
RSS or global contribution cap.

`ExpertCacheKey::new` preserves its existing F32 domain. Explicit
`original_bf16` uses another domain, binding expert ID, authenticated bundle
digest and ordered matrix names. Representation cannot alias even for the
same source. Auto/Portable policies reuse the same BF16 snapshot; CPU selection
is not another copy of its weights. Logical catalog/model identity remains
content-based and independent of representation, just as existing fixed F32
kernel policies share a model ID. No protocol/model advertisement changes.

The shared implementation is `ExpertCache<E: CachePayload>`.
`GatedExpertCache` remains the existing concrete F32 alias; `Bf16ExpertCache`
is an optional BF16 alias. Trusted callbacks must honor reservations; custom
allocations are not bounded by a reported payload. Every loaded value is
checked against the reserved byte count. No returned `Arc` or pinned weight
handle escapes; mutable cache ownership prevents eviction during execution.

Invalid input/unknown IDs fail before cache mutation. Oversized expert payload
fails before expert-file I/O. On a miss, LRU entries are evicted before loading,
then existing source bounds, SHA256, Safetensors validation, original-BF16-only
import and manifest geometry are checked. Failed loads create no partial entry;
earlier evictions may remain. F32 sources are rejected by the BF16 path, never
rounded or served through an unnoticed F32 fallback. Catalog shape/source limits
are conservatively unchanged. Source/parser/workspace/allocator payload and
process RSS remain outside the resident-weight budget.

A hit uses the already verified immutable snapshot. Changing a file on disk
does not invalidate that snapshot; after eviction, reloading authenticates it
again and rejects corruption. This matches existing F32 semantics. Router
weights stay F32, and routing/top-k/full-softmax/ascending-ID aggregation use
the existing sparse executor. Only selected experts are invoked. No new
serialization, remote tensor dtype or distributed scheduler integration.

Profiling remains opt-in with `set_profiling(true)`. Shared metrics include
both representations. Source/SHA/structure/import phases count only misses;
cache-access and compute count all successful expert invocations. Import uses
the existing `decode` field for schema compatibility. Load phases are nested
inside cache-access clocks and must not be added to them again. Adaptive CSE
continues to use only F32 snapshots/keys/plans; explicit BF16 calls neither
populate nor reuse its metadata, although both policies share the LRU budget.

## Activation and validation

```rust
use mesh_engine::bf16::Bf16Kernel;
let mut catalog = mesh_model::RealCatalog::open(&root, source_limit, cache_budget)?;
let output = catalog.infer_bf16(&input, Bf16Kernel::Auto)?;
let memory_and_loads = catalog.metrics();
```

Enable with `--features bf16-cpu` for mesh-model; disable by omitting it or
continuing to call existing F32 APIs. Faer is independently optional. Ordinary
CLI, peer and generation defaults do not switch. Existing feature/admission
constraints and the [BF16 numerical limitations](bf16-cpu.md) still apply.

Eight added tests cover representation/content/selection identity, mixed-format
budget enforcement and eviction, kernel-policy hits, routing/aggregation parity,
pre-I/O rejection, invalid calls, corrupted-source reload and recovery, dtype/
shape rejection, actual-versus-reserved bytes, profiling and F32 adaptive-plan
isolation. No new unsafe code or dependency is needed for this integration.

The optional authored-file `catalog-bf16-bench` requires `bf16-cpu,faer-cpu`:

```text
cargo build --release -p mesh-model --features bf16-cpu,faer-cpu --example catalog-bf16-bench --locked
```

Run the built binary with exactly one **new** output directory; existing paths
are rejected. It creates bounded authored catalog/router/expert files, retains
them for review and never deletes or loads a supplied pretrained checkpoint.
There is no cloud/network/VM operation. Do not invoke to disable. Cold decoded
misses and later calls are distinct; generated/read files are already affected
by the OS page cache. See [PERF-082 results](../benchmarks/catalog-bf16.md) for
exact data, timing boundaries, gains, regressions and source/privacy limits.

## Managed default after this explicit extension

[Automatic catalog generation](automatic-catalog-generation.md) now provides a
default Auto provider over this same cache. BF16 capability is included in
mesh-model defaults; existing explicit F32 methods remain unchanged. See
[PERF-083](../benchmarks/generation-bf16.md) for complete authored-generation
checks, all timing sweeps and pretrained/distributed limitations.

## Count admission after the RAM sweep

PERF-086 exposed an old 64-entry catalog bound that prevented larger RAM
allowances from being used. Catalog construction now chooses the number of
registered descriptors times compiled representations (F32 and optional BF16),
up to the generic 1024-entry safety ceiling. Shared byte admission remains
independent and enforced. No additional flag or larger user RAM default.
`RealCatalog::cache_entry_limit()` and `ExpertCache::entry_limit()` expose this
policy; metadata overhead is bounded and separate from weight payload.
The driver's result reports it. More-than-64 retention and smaller byte-budget
eviction are locally tested. The [corrected real-model sweep](../benchmarks/real-cache-corrected.md) verifies effective capacity and records workload-specific performance; no default RAM increase.
