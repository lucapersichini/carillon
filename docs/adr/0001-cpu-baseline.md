# ADR 0001: retain the reference CPU path; measure native alternatives

Status: accepted for the synthetic baseline; production quantized backend selection remains provisional.

ReferenceBackend is the deterministic f32 numerical oracle and CLI default. BlockedBackend uses independent accumulators. MatrixBackend adapts matrixmultiply 0.3.10 using checked row-major views and a documented unsafe GEMM call. Expert inputs/outputs and aggregation use the same precision and shapes. Backend execution changes accumulation order, so equivalence is tolerance-based, not guaranteed bit-for-bit across CPU architectures.

The first measured run (docs/benchmarks/initial-results.md) shows no uniform advantage: matrixmultiply regresses small/medium batch-one experts and improves the largest tested shape. Keep alternatives selectable and do not infer production superiority from one laptop run. Internal packing is outside the reference workspace estimate. Concurrent inference also requires extra admission accounting.

GGML is the leading next candidate for quantized CPU expert execution because of mature kernels, native tensor layouts and indexed MoE operations. Validate graph creation, expert extraction, layout support, context lifetimes, thread ownership and scratch memory before adopting it. Do not expand all quantized weights to f32 or call a complete text-generation API for isolated FFNs.

Pending measurements: isolated backend initialization and first-use packing, file-weight loading, quantization overhead/error, process RSS, batching and real-model behavior. No third-party offloading source has been copied.
