# ADR0024: provider-backed sparse aggregation

Status: accepted as synchronous component orchestration, not distributed serving.

`mesh_model::execute_sparse` routes a token with external gate weights and calls
a provider callback only for selected IDs. The provider owns weight loading,
compute and resource admission. It can release each expert after producing its
output, avoiding an all-expert decoded bank. Exceptions/errors propagate without
returning a partial aggregate; there is no automatic retry/fallback. Provider
outputs must match the input dimension and contain finite values; nonfinite
accumulation fails. Both full-bank and selected softmax policies are explicit.

Returned routes retain descending probability/lower-ID tie order. Execution and
f32 accumulation use ascending expert ID, matching the sparse FFN loop in the
pinned OLMoE source documented in [ADR0023](0023-bounded-checkpoint-matrices.md).
This is sequential execution, not parallel critical-path scheduling or a new
accelerated kernel. Storage/transport remain callback responsibilities; the
existing peer wire protocol still supports only the synthetic FFN representation.

`sparse_workspace_bytes` preflights live vector payloads: full-bank route capacity,
router logits during routing, sorted selected routes, aggregate and one conforming
provider result. For64experts, top8 and dimension2048 the bound is17,536bytes.
Input/router weights, provider source/decoded weights/workspace, metadata,
allocator overhead and process RSS are excluded. A provider must enforce its own
budgets; an oversized returned vector is rejected, but its earlier allocation
cannot be controlled by the aggregator. No process-wide quota is implied.

The example provider reads one checked Safetensors bundle, decodes three matrices,
executes SwiGLU and releases those weights per call. Source and decoded limits
are each32MiB, expert workspace1MiB. Router stays resident. Imported bundle bytes
are released after decoding, before expert execution. No mmap, prefetch or decoded
cache is introduced. The synchronous SHA256/parse/decode cost is measured, not
treated as pure SSD latency. Existing synthetic cache code is unchanged.

Development-only extraction downloads the full router and the14distinct experts
selected by two artificial inputs, using the checkpoint/license/revisions already
pinned in ADR0023. The two cases require16expert executions. Each expert is stored
in a separate bundle. PyTorch independently computes full64-way routing, executes
selected real FFNs and accumulates weighted outputs in ascending expert order.
No natural-token activations or full Transformer are used. The materialized bank
is sufficient for these cases, not arbitrary future routes. Missing files fail;
there is no replacement with synthetic weights.

Shared range retrieval is factored into a local development helper and restricted
to HTTPS redirects with a finite redirect count. Existing single-expert extraction
keeps its default semantics. Artifacts and redirect headers stay ignored. The new
fault harness creates fresh copies, preserves originals, checks missing/corrupted
selected bundles and enforces a10second process watchdog. See
[executed evidence](../benchmarks/olmoe-sparse.md) and PERF-033.

Next: actual model hidden-state traces, measured decoded expert caching, a gated
expert storage/catalog and authenticated protocol adapter, then distributed sparse
comparison. This does not complete Transformer decoding, memory-capacity beyond
one machine, physical LAN scaling or public cooperative participation.
