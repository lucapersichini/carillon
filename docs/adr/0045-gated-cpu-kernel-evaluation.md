# ADR 0045: keep real SwiGLU reference default after SIMD-capable comparison

Status: accepted for opt-in experiments; no production default change.

Reuse pinned matrixmultiply0.3.10/std for gate/up/down f32 projections instead
of writing an ISA-specific kernel. The synthetic ReLU backend already used it;
real GatedExpert did not. Expose an explicit GatedKernel policy and development
compare-generation positional option while preserving original execute/default
routing, attention, normalization, head and peer/storage behavior.

The measured Windows host exposes AVX2/FMA, not AVX512F/AMX capability bits. The
pinned source dispatch selects FMA+AVX2 under these runtime flags; no instruction
trace or AVX512/AMX execution is claimed. Library packing, allocation and
arithmetic ordering differ too, so this is not an isolated SIMD-width test.

Resident synthetic cases improve or regress depending on size. Three pretrained
experts show mixed results. All four full-depth checks pass the unchanged
oracle/rollback gates; end-to-end ABBA means are22.754s reference/24.253s matrix,
with two samples per variant and visible host variability. There is no evidence
to enable matrix projections by default for this batch-one workload. Source
read/hash/conversion remains substantial and is not accelerated by this change.

Packing is outside the vector workspace budget. Do not interpret that budget
as whole-process memory admission. Keep reference available for reproducibility.
Next investigate suitable mature GEMV/batched-expert kernels and profiling before
production adoption. Quantized, device and alternate layouts remain separate
backends; no lossy conversion or hard-coded hardware requirement is introduced.
See PERF-069 and [the method/results](../benchmarks/cpu-gated-kernels.md).
