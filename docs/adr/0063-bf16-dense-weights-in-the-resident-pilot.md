# ADR 0063: the resident pilot keeps dense attention and vocabulary weights as original BF16

Date: 2026-10-30. Status: accepted for the owned-cloud resident pilot loader; builds on the BF16 dot kernel of
[ADR 0058](0058-experimental-bf16-owned-cpu-adapter.md) and the default dense threads of
[ADR 0062](0062-default-dense-projection-threads.md).

The dense pass of one token streams about 1.5GB of weights that were widened from BF16 to F32 at load, and
[PERF-092](../benchmarks/dense-thread-scaling.md), [PERF-093](../benchmarks/dense-thread-resident.md) and
[PERF-094](../benchmarks/default-dense-threads.md) show it is bandwidth limited: one thread streams about
18GB/s locally and the second thread already cuts the real pilot's wall time. The owner's requirement is
that what is faster simply works and is not something to select.

Decision. `mesh-engine` gains `DenseWeights`, either F32 or (feature `bf16-cpu`) the original BF16 words with
no F32 shadow copy, used by the four attention projections and the vocabulary head
(`CausalAttention::new_bf16`, `OutputHead::new_bf16`). BF16 projections use the existing BF16 dot kernel
(AVX2/FMA, the same 32-lane reduction in the portable fallback), stream the weights once for all tokens of a
call and split large matrices by row ranges across the default dense thread count of ADR 0062. Every output
element is one independent dot product, so any thread count and any token split give identical bits. The
F32 constructors are unchanged. The owned-cloud `resident-generate` example loads the dense weights as BF16
by default; the laboratory override `MESH_LAB_DENSE_F32` (only behind the `--cloud-lab` guards of an owned
Linux pilot node) widens them to F32 to attribute the gain. It is not a user-facing setting, and the
owned-cloud adapter rejects a result whose reported dense weight format is not the requested one.

Numerics. BF16 arithmetic is not bit-identical to the F32 path: the weight values are the same but the
accumulation order differs. The gate of the real run is therefore the independent F32 PyTorch reference
(tolerance 1e-4 plus 2e-4 times the reference value), not equality with the F32 logit hashes. Greedy tokens
must match, and across samples of one weight format the logits stay bit-identical.

Evidence. [PERF-095](../benchmarks/dense-bf16-weights.md) ran the default against the F32 override at an
equal two-CPU allowance on the real pilot: -15.7% wall time for 32 predictions, -32.9% time outside expert
dispatch, 39% fewer dense bytes, identical tokens, 28/28 samples within tolerance of the independent
reference (maximum absolute error 1.14e-5 for BF16), and zero residency counters.

Consequences. The router and the embedding table stay F32, so the dense weights are 1.08GiB rather than
the theoretical half of 1.78GiB; the embedding is read one row per token, which makes a BF16 embedding a
memory-only change. Only the owned-cloud example loads BF16 dense weights; the product CLI is synthetic.
Historical dense figures (PERF-0xx up to PERF-094) are F32 figures and matched baselines use the laboratory
override. Expert weights, the BF16 expert pool and expert-level parallelism are separate decisions.
