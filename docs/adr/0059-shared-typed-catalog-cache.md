# ADR0059: share a typed bounded LRU across explicit F32/BF16 catalog execution

Status: accepted opt-in library integration, 2026-10-29.

The BF16 adapter must not gain a second independent cache budget or reuse a
F32 snapshot under the wrong representation. Factor the existing LRU through
`CachePayload`, preserving its concrete F32 interface and semantics. Store
checked typed variants in one catalog-owned cache and separate BF16 cache keys
by domain, authenticated content and ordered tensor selection. CPU kernel
choice does not duplicate BF16 weight snapshots.

Add explicit catalog expert/full-sparse APIs, preserving default F32 execution,
logical model identity, routing/aggregation, existing source limits and cold
integrity checks. Account BF16 coefficients at two bytes, F32 at four. Retain
all exclusions from logical weight budgets and immutable warm-hit semantics.
Adaptive F32 decisions stay separate; no BF16 CSE selection or public protocol
change. No new dependency or unsafe integration code.

PERF-082 validates equal-budget capacity and matched resident execution using
authored on-disk files. Lower load counts are a capacity/cache result, not a
universal numerical speedup. Existing adversarial numerical limitations remain
documented; no real-model or distributed adoption is implied. Next model-layer
integration must preserve these typed accounting and integrity boundaries.

See [contracts](../architecture/bf16-catalog-cache.md) and
[measured results](../benchmarks/catalog-bf16.md).
