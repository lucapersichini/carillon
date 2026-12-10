# Default automatic experts in managed local generation

`GreedyModel::generate_catalog` accepts a `CatalogProvider` whose default policy
is `ExpertPolicy::Auto`. Mesh-model enables `bf16-cpu` by default, without new
dependencies. Standalone mesh-engine builds retain their explicit feature.
Existing callback generation, F32 catalog methods, ordinary synthetic CLI and
historical cloud/distributed driver policies are unchanged.

Auto selects original BF16 with f32 activations/accumulation when the catalog
declares `"expert_dtype":"bf16"`, input width is 512–2048, expert hidden width
is 256–1024, and runtime AVX2/FMA detection succeeds. Otherwise it selects faer
if separately compiled, or the F32 reference. This envelope follows the measured
expert cases and authored full-generation checks; it is not a universal speed
or pretrained-model correctness certificate. No timing calibration at startup.

Missing dtype metadata uses conservative F32 policy; unknown declarations fail
opening. A declaration is not trust: actual dtype, dimensions and digest are
verified on cache misses. A false BF16 declaration fails without rounding,
hidden retries or numerical fallback. The BF16-preserving generation catalog
preparers now annotate newly created imports; existing catalogs are not rewritten.
This changes the manifest-derived identity of new catalogs. The scripts were
tested offline, not run on pretrained checkpoints or cloud in this iteration.

## Integration and controls

Create `CatalogProvider::new(catalog, experts_per_layer, group_output_budget)`
and pass it to `model.generate_catalog(prompt, limits, &mut provider, observe)`.
The provider owns the catalog and its single shared typed weight-cache budget.
`selected_backend()` reports the decision. Dense attention/head policies remain
independently controlled by existing stack/head APIs.

Use `set_policy(ExpertPolicy::F32(GatedKernel::Reference))` for explicit rollback,
or F32 Faer when compiled. Forced `OriginalBf16` also remains available, including
Portable on other CPUs. These controls share the same cache budget. For a
mesh-model-only build without BF16 capability, use `--no-default-features`.
Workspace dependency feature unification can re-enable a feature normally.

Checked `layer*stride+expert` mapping requires exact model/catalog topology.
The wrapper validates topology before allocating a generation session. Group
execution admits 1–16 sorted unique IDs, finite input of the expected shape,
present experts and checked output payload before any expert load. Source,
weights, compute workspace, outputs and allocator/process memory are distinct
budgets. Existing session commit semantics remain; cache side effects are not
rolled back after a provider error. No arbitrary code, remote dispatch or peer
discovery is introduced.

## Evidence and rollout limits

[PERF-083](../benchmarks/generation-bf16.md) covers complete authored two-layer
Transformer generation: embeddings, attention, normalization, routing, SwiGLU,
KV cache, output head and greedy feedback. All logits meet fixed reference
tolerances; routes and token IDs match exactly. Large-case Auto is favorable in
all four sweeps, but small same-backend control regressions expose substantial
timing variance. No uniform nonregression guarantee follows.

The previous adversarial numerical limits remain. [PERF-085](../benchmarks/real-auto-generation.md)
now verifies complete OLMoE against independent PyTorch and matched faer dense
kernels: 21 samples, 84 predictions, all six short unprofiled comparisons favorable.
Native execution uses one CPU and a 420 MiB cache; weight lifecycle dominates.
Other models, semantic quality, multicore baselines and distributed rollout
remain separate gates. This default belongs to the new managed local
catalog API; it does not silently switch the historical cloud driver or ordinary
CLI to BF16, or establish sustained production throughput.
