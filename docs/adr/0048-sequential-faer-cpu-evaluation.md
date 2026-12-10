# ADR 0048: Optional sequential faer dense/expert CPU candidate

Date:2026-10-28. Status:accepted for synthetic evaluation, not default selection.

The earlier matrixmultiply whole-decoder experiment lacked consistent benefit.
Inspect faer 0.24.4: its matmul dispatcher contains dedicated row/column matvec
paths for thin output and general GEMM for batches. Pin the MIT crate and source
revision 0539947ffb757a739d7e703a7d2fa0c792a909c1. Use only `std`, disable default
features, and always pass `Par::Seq` to avoid hidden numerical parallelism.

Use safe borrowed row-major MatRef/MatMut views and transpose views, existing
f32 precision and buffers. Preserve shape/finite/budget guards, default
reference policy and separate expert/dense selections. No custom SIMD kernel,
new unsafe code, whole-weight copy or global parallel setting is introduced.
Optional feature `faer-cpu` is library/developer-only; ordinary CLI/cloud model
selectors remain unchanged. Library internal packing is not bounded by tensor
payload accounting.

[PERF-072 ablation](../benchmarks/cpu-faer.md) tests reference, matrix, faer
experts-only, dense-only and combined, identical one-thread synthetic requests.
Two campaigns retain all windows, full-logit tolerance, exact routes/greedy IDs.
Combined faer improves the measured medians but dense-only regresses on small;
large outliers and run-to-run changes remain. Cost includes40 new optional
locked packages and several-minute initial compilation. Keep experimental and
reference fallback, then evaluate actual real-checkpoint/cache/thread conditions
before selecting a production backend. No full-model/cloud speedup follows yet.

Primary API/source: [matmul](https://docs.rs/faer/0.24.4/faer/linalg/matmul/fn.matmul.html),
[slice views](https://docs.rs/faer/0.24.4/faer/mat/type.MatRef.html),
[dispatcher](https://docs.rs/faer/0.24.4/src/faer/linalg/matmul/mod.rs.html).
