# ADR0017: partial materialization and an external trace oracle

Status: accepted, 2026-10-23.

Capacity experiments must not accidentally serve through a full local model.
Add `DiskStore::create_subset`, accepting sorted unique expert IDs, and expose
parity ownership in `prepare-cache`. Keep the existing manifest/content identity
and immutable expert hashes. Preparation generates every expert transiently,
one at a time, to compute the full identity; it writes only owned payloads.
This is offline synthetic preparation, not a runtime regeneration fallback.
Creation budgets cover actual file lengths plus the complete manifest, not
allocated filesystem blocks, filesystem quotas, RSS or a persistent download limit.
Invalid subsets and insufficient budgets fail before directory creation.

Add version-one deterministic activation traces: index zero preserves the old
input; later inputs domain-separate SplitMix64 by index. Indices are bounded to
0..4096, dimensions to 65536, command batches to 256. `trace-cached` executes an
explicit SSD oracle; authenticated `run-trace` uses normal remote advertisement
and expert dispatch. Both report input index, routes, model identity, output,
cache counters and elapsed time. TCP session/QUIC counters remain available.
Trace version is separate from the unchanged wire protocol version.

The benchmark completes the oracle process and removes its full store before
distributed execution. This costs a separate preparation/reference phase and
stores expected outputs in evidence. Runtime missing-file errors propagate;
neither trace command creates weights. Tests cover exact reference agreement,
disjoint stores, invalid ownership, trace bounds and a missing local expert.

The [executed experiment](../benchmarks/partial-capacity.md) proves dependency
on complementary stores under a declared creation budget. It does not demonstrate
physical memory exhaustion, real Transformer inference or public participation.
