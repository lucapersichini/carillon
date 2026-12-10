# ADR0060: default Auto in managed local catalog generation

Status: accepted scoped default, 2026-10-29.

The user requests defaults for beneficial optimizations. Make Auto the default
of the new `CatalogProvider`/`GreedyModel::generate_catalog` path and include
BF16 capability in mesh-model defaults. Restrict automatic BF16 selection to
declared original BF16, supported sizes and AVX2/FMA. Otherwise use available
F32 policies. Preserve explicit overrides, low-level reference APIs and the
historical cloud driver's numerical controls.

Complete authored generation preserves fixed logit tolerances, exact tokens
and routes. Large-case generation is favorable across four sweeps; substantial
variance and small same-backend control regressions forbid universal speedup
claims. A dtype declaration is checked on load and never authorizes implicit
quantization. Previous adversarial failures remain visible.

Real pretrained and distributed rollout requires a separate validation gate.
See [contracts and rollback](../architecture/automatic-catalog-generation.md)
and [all measurements](../benchmarks/generation-bf16.md).

## Follow-up: real checkpoint gate

[PERF-085](../benchmarks/real-auto-generation.md) confirms the scoped default on
complete original-BF16 OLMoE, with 21 samples passing independent PyTorch checks
and all six short faer/Auto comparisons favorable. Weight import/cache/hash
costs dominate; this is not a universal numerical certificate or a distributed,
multicore or sustained-throughput result. Historical experimental controls stay
explicit; no performance default is rolled out to remote workers here.
