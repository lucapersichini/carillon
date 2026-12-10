# Inference backends: focused evaluation

## Evidence and decision

All upstream HEAD revisions, canonical URLs, licenses, archive state and capture timestamps are recorded in [repository-pins.json](repository-pins.json). This inventory fixes reproducibility targets; it does not mean every file has been audited at that revision. Upstream capabilities below are documentary unless explicitly marked source-inspected. None of the external full-model runtimes was compiled or benchmarked here. Mesh-MoE's reference, blocked and matrixmultiply adapters have separate local tests and measurements.

Decision: retain Rust f32 reference as correctness oracle and default. Evaluate matrixmultiply 0.3.10 as a narrow optimized CPU experiment using identical f32 layouts. GGML is the leading future CPU quantized expert adapter; it must be built and benchmarked before production adoption. No Python dependency is required by the production prototype. Backend-native quantized layouts should remain opaque instead of requiring universal f32 expansion.

## GGML / llama.cpp

Repository: https://github.com/ggml-org/llama.cpp (MIT).
Relevant sources: README.md; ggml/include/ggml.h; ggml/include/ggml-backend.h; ggml/src/ggml-cpu/; ggml/src/ggml-quants.c; src/llama-mmap.cpp; model graph builders.

Documented CPU paths cover x86 SIMD, ARM NEON, optional Apple Accelerate and hardware-dependent optimizations. CUDA, HIP, Metal and other GPU paths are optional. GGUF stores model metadata/tensors and several block-quantized types. CPU-only operation is supported upstream; model support is not proof of a stable isolated-expert API.

Source-inspected on current master: tensor byte strides depend on quantization block size; deferred context allocation is available. ggml_mul_mat_id exposes indexed expert multiplication, with a warning about duplicate selected experts on some backends. Preserve native layouts, validate unique IDs and confirm actual backend support. Pinned file fetch failed in the web audit, so this observation is explicitly branch-level, not attributed to the inventory SHA.

Source-inspected current llama-mmap.cpp has POSIX mapping/advice/lazy ranges and Windows CreateFileMapping/MapViewOfFile/PrefetchVirtualMemory. Mapping is not a hard application RAM budget; page cache, resident pages, locks and backend copies differ.

Reuse: C graph and CPU kernels, quantized weights, model container knowledge. Integration medium/high: C/C++ build, unsafe FFI ownership, graph/context lifetimes, per-thread scratch and moving upstream interfaces. Prototype an individual FFN graph, not a call to complete text generation. No local GGML performance claim.

Sources: https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h ; https://github.com/ggml-org/llama.cpp/blob/master/src/llama-mmap.cpp

## KTransformers

Repository: https://github.com/kvcache-ai/ktransformers (Apache-2.0).
Read: README.md and LICENSE. Candidate source audit: kt-kernel/, doc/en/kt-kernel/AVX2-Tutorial.md, experts-sched-Tutorial.md and Native-Precision-Tutorial.md.

Documented: CPU/GPU co-execution and MoE CPU experts, AVX2 CPU backend announced in 2026, AVX512/AMX variants and BF16/FP8/model-specific quantized formats. DeepSeek support is model/revision-specific. A CPU expert backend does not establish that every full serving recipe is GPU-free. NUMA placement, expert queues and native packing merit study; full Python/native serving integration is high complexity and maintenance risk. RAM/SSD/cache semantics need a kernel-level audit before reuse.

Source: https://github.com/kvcache-ai/ktransformers/blob/main/README.md

## T-MAC

Repository: https://github.com/microsoft/T-MAC (MIT).
Read: README.md, LICENSE. Next source audit: kernel-generation/deployment code and docs/profiling_data.md.

Documented lookup-table CPU multiplication for 1/2/3/4-bit weights and int8/fp16/fp32 activation paths, ARM/Intel targets and llama.cpp integration. NPU extensions are separate. Reusable specialized expert kernels require compatible packing, shapes and build-generated kernels. Not an expert cache/distributed scheduler. Published performance is not a Mesh-MoE measurement. Integration medium/high; low-bit conversion overhead and maintenance need benchmarking.

Source: https://github.com/microsoft/T-MAC/blob/main/README.md

## BitNet

Repository: https://github.com/microsoft/BitNet (MIT).
Read: README.md. Next audit: src/README.md, gpu/README.md, conversion scripts.

Documented x86/ARM CPU kernels for ternary models and I2_S-style formats, with separate GPU work. These semantics target appropriately trained models. Arbitrary quantized DeepSeek weights cannot be assumed compatible; ternarization is a model-quality experiment, not lossless repacking. No expert cache or distributed MoE facility established here. Reuse low-bit kernel design only after architecture/layout validation. Integration and maintenance are specialized to weight format.

Source: https://github.com/microsoft/BitNet/blob/main/README.md

## mistral.rs

Repository: https://github.com/EricLBuehler/mistral.rs (MIT).
Read: README.md and LICENSE. Next source audit: workspace manifests, model loaders, tensor backend adapters and MoE implementations.

Documented native Rust SDK, GGUF, ISQ/UQFF, device mapping/memory planning, MoE paths and optional Metal/CUDA capabilities. CPU/quantization coverage must be checked per model/backend, not inferred from Rust alone. Reuse loader and backend ownership lessons; a complete engine is not automatically a pluggable expert backend. Integration high: dependency tree, duplicated orchestration and backend tensor lifetimes. SSD/expert cache behavior not independently established.

Source: https://github.com/EricLBuehler/mistral.rs/blob/master/README.md

## matrixmultiply

Repository: https://github.com/bluss/matrixmultiply ; package pinned to 0.3.10 in Cargo.lock (MIT OR Apache-2.0; upstream GitHub metadata detects Apache-2.0).
Sources: published crate src/gemm.rs, src/lib.rs and architecture microkernels. Dense float32/float64 CPU GEMM, runtime CPU kernel selection and general strides; no GGUF, quantization, SSD policy or MoE routing. Mesh-MoE uses one-column GEMM for batch-one experts. Internal packing allocations are outside the model payload estimate. Integration low but unsafe API dimensions/strides must be checked: order is m,k,n. The initial incorrect m,n,k wrapper caused a test-process heap failure, was corrected, and analytic plus non-square per-expert tests then passed. No such failing wrapper was committed.

A GEMM library may regress single-token GEMV workloads. Select defaults from actual workload measurements and preserve the reference path.
# Gated-operation follow-up (2026-10-24)

[ADR0022](../adr/0022-gated-expert-reference.md) adds independently implemented
CPU f32 SwiGLU and external-weight routing primitives, following the pinned
Transformers architecture source cited there. This is a correctness foundation,
not a new accelerated numerical dependency or a real checkpoint integration.
Both full-bank and selected probability normalization are explicit. No performance
improvement is claimed; the original synthetic/reference backends remain intact.
# Pretrained component follow-up (2026-10-24)

[ADR0023](../adr/0023-bounded-checkpoint-matrices.md) selects OLMoE for an
isolated expert/router correctness test, not full-model deployment. Safetensors
is integrated as a bounded matrix parser, not a compute backend. Actual BF16
checkpoint matrices, promoted to F32, match an independent PyTorch CPU formula
oracle on three artificial inputs; [results](../benchmarks/olmoe-expert.md).
No reference-versus-optimized kernel benchmark or production backend change is
implied. Complete model loading, gated network/storage support and decoding remain.

## First-layer attention decision (2026-10-25)

The bounded CPU reference now covers selected token embeddings, RMSNorm,
split-half RoPE and causal MHA/GQA. Audit reference: Transformers v4.46.0,
`c2820c94916e34baf4486accae74760972183a2f`,
`src/transformers/models/olmoe/modeling_olmoe.py` and `configuration_olmoe.py`
(Apache-2.0). OLMoE's full-projection Q/K norms precede head splitting; epsilon
defaults to1e-5. The real checkpoint has no attention bias, clipping or RoPE
scaling. These constraints are checked by the optional extraction harness.
The Rust abstraction exposes geometry rather than hardcoding this checkpoint.
No upstream implementation is copied and no production backend is selected
from this correctness experiment. The new [PyTorch comparison](../benchmarks/olmoe-natural.md)
verifies natural first-layer inputs and chained sparse output. CPU-only F32
reference latency is measured; optimized kernels, KV cache and generation remain.

## K/V session follow-up (2026-10-25)

The same pinned OLMoE attention source updates cached K/V after RoPE. Choose
independent Rust fixed-capacity layer-bound buffers, compact KV-head storage and
transactional append for correctness before a full decoder/backend integration.
The [actual CPU comparison](../benchmarks/kv-attention.md) validates tokenwise
and mixed chunks against the saved PyTorch oracle and feeds cached-path states
to real experts. Reusing projections lowers observed repeated-prefix cost in
this small batch; no optimized production backend or full-model speedup follows.
No new source/package is copied or distributed. Complete decoding, quantized KV,
paged/sliding caches, SSD storage and aggregate process admission remain open.
The subsequent [top8 real FFN comparison](../benchmarks/olmoe-sparse.md) now
validates selected expert execution and aggregation through a provider callback.
It exposes substantial synchronous loading/conversion overhead relative to
reference compute for this trial. Neither pure disk attribution nor caching or
parallel/distributed speedup has been established. No numerical backend changed.

## Complete first-layer follow-up (2026-10-25)

The existing CPU primitives and provider callback now form one complete pre-norm
MoE layer, including every-token FFN and final residual. The same pinned OLMoE
source defines ordering; no upstream code/dependency is added. The independent
PyTorch oracle covers all13 supplied tokens using41 demanded experts, while Rust
recomputes attention/normalization itself. Full and incremental/chunked paths
match. [Measured load/compute phases](../benchmarks/complete-layer.md) show
streamed snapshot/hash/decode work exceeds reference FFN compute in this trial.
Decision: retain the reference and measure the existing decoded cache through
this adapter; do not infer an SSD-only bottleneck, cache benefit or new numerical
backend winner without a controlled comparison. Multi-layer decoding remains.


## faer0.24.4: sequential CPU candidate (2026-10-28)

Canonical repository recorded in the crate manifest:
[codeberg.org/sarah-quinones/faer](https://codeberg.org/sarah-quinones/faer).
Pinned archive .cargo_vcs_info revision0539947ffb757a739d7e703a7d2fa0c792a909c1,
MIT license, exact crate version/checksum in Cargo.lock. Inspected files:
faer/src/linalg/matmul/mod.rs (matvec_rowmajor,matvec_colmajor and dispatcher),
faer/src/mat/matref.rs/matmut.rs slice views, Cargo.toml and license metadata.
The source exposes special matvec paths for thin output and SIMD dispatch,
not MoE routing, quantization, SSD/cache/model loading or networking. No GPU
or Python/native BLAS installation is required by this adapter. Hardware SIMD
fallbacks are upstream responsibilities; actual instruction-path counts are
not independently profiled here. Windows/Linux numerical CI is separate from
Windows-only measured performance.

Use safe borrowed existing row-major f32 views, `Accum::Replace`, explicit
`Par::Seq`, defaults disabled/std-only. No copied kernels, model-specific
assumptions or new unsafe. Upstream internal scratch remains outside our
payload accounting.40new packages add compile/dependency maintenance cost;
[license metadata](faer-dependencies.json) records permissive MIT options for
all40 (metadata review, not a substitute for preserving distributed notices).

[Executed full synthetic ablation](../benchmarks/cpu-faer.md) distinguishes
expert-only, dense-only and combined effects, passing existing full-logit
thresholds/exact routes and IDs. Combined candidate benefits measured medians,
small dense-only can regress; do not replace defaults or extrapolate OLMoE
speedup. ADR0048 accepts an optional candidate for later matched real-model
validation, not a production-backend conclusion.

## Exact-reuse research screening (2026-10-29)

[Literature assessment and bounded experiments](exact-reuse-review.md) separates
lossless BF16 storage, product/sum reuse and batch weight reuse. It checks primary
sources and qualifies universal claims, heuristic optimality, FMA rounding and
unmeasured memory-bandwidth assumptions. ADR0057 still rejects only the current
scalar-group prototype. No new backend, default, speedup or cloud run is added.

## Experimental owned BF16 CPU adapter (2026-10-29)

[ADR0058](../adr/0058-experimental-bf16-owned-cpu-adapter.md) isolates the
promising storage/compute prototype behind `bf16-cpu`, with checked original-bit
import and runtime CPU dispatch. [PERF-081](../benchmarks/bf16-adapter.md) repeats
authored measurements through library APIs and distinguishes f64 agreement
from preserved serial-reference parity failures. This adds no production
default, full-model/catalog integration or pretrained-model speedup claim.

[ADR0059](../adr/0059-shared-typed-catalog-cache.md) subsequently adds explicit
BF16 catalog inference using one shared typed cache budget. [PERF-082](../benchmarks/catalog-bf16.md)
distinguishes fewer verified loads at equal memory from resident numerical
execution. Current validation is authored and local; defaults remain unchanged.

### Managed local default follow-up (PERF-083)

[Auto provider](../architecture/automatic-catalog-generation.md) is now the
default in the new managed local generation API. Full authored Transformer
generation is covered, with original BF16 weights and fixed-reference checks.
Pretrained/cloud rollout remains unvalidated; previous adversarial cases and
noisy timing controls remain visible in [PERF-083](../benchmarks/generation-bf16.md).
Existing explicit reference/remote drivers are preserved.

### Complete OLMoE follow-up (PERF-085)

[Real CPU experiment](../benchmarks/real-auto-generation.md): original-BF16 Auto
passes independent full-model checks and is favorable against faer experts with
the same faer dense kernels. Measured ratios 1.372–1.438 over six short paired
samples; native one CPU/420 MiB user cache. Cache access/import/hash dominates.
Next priorities are RAM working-set admission and safely verified storage reuse,
not another unmeasured kernel replacement. Broader/distributed gates remain.
