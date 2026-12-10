# ADR0031: measure existing decoded cache in the decoder provider

Status: accepted for the development comparison, 2026-10-25.

PERF-043 shows verified source read/parse/decode dominating expert arithmetic in
the two-layer supplied-token adapter. Reuse the existing single-owner bounded
`GatedExpertCache` rather than adding a second cache implementation or changing
runtime defaults. The example's streamed and cached variants call the same
bounded Safetensors loader. Layer-qualified names and bundle digest bind keys;
same-number experts from different layers cannot alias. Hits reuse an immutable
verified snapshot, not ongoing disk integrity monitoring.

Add only the explicit `--cache-bench` development-example option. Fixed cases
hold 2, 8 or all35 demanded experts, with a matched streamed baseline, four
rotated trials, empty/replay phases and fresh K/V each time. Verify every output,
route inventory, cache accounting and layer position. Retain unsuccessful small
cache configurations. No new production dependency, peer flag or unsafe code.

[PERF-044](../benchmarks/performance-index.md) and the
[experiment guide](../benchmarks/decoder-cache.md) record actual results and
timing boundaries. The full-fit replay eliminates source loads on this trace;
small caches have zero hits. This supports explicit working-set admission and
locality-aware placement, not an assumption that any cache capacity helps.
Repeated identical short text is an ideal reuse case, not generation or a varied
prompt population. One-process file-cache/power effects remain uncontrolled.

Keep cache opt-in and provider-owned. Budget covers decoded weight payload only;
source/attention/K/V/allocator/RSS admission needs separate work. Failed loads
may already have evicted entries, and decoder K/V rollback does not undo cache
or provider effects. No implicit retry, asynchronous prefetch, shared ownership,
mmap or quantized layout is introduced. Next integrate final norm/head and Rust
tokenization; measure varied traces and full-process resources before selecting
a production decoded-cache size or claiming capacity/scaling benefits.
