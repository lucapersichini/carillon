# ADR 0019: opt-in caller-owned CPU workspaces and limited fusion

Status: accepted as an experimental API; production defaults unchanged.

Repeated synthetic inference allocated routing, hidden, expert output and aggregate
vectors. Introduce `InferenceWorkspace` and a separate `WorkspaceBackend` extension
to `ComputeBackend`; future device/quantized implementations need not use f32
scratch. `Model::infer_into` borrows its output from caller-owned scratch. Each
concurrent inference requires its own workspace and budget admission. Failed calls
invalidate the partial result; the next successful call resets the buffers.

The budget covers reserved vector payload, including padded route entries. It
excludes model weights, allocator overhead, stack, matrixmultiply packing and RSS.
Checked dimension arithmetic and fallible reservations reject invalid requests.
Routing, top-k softmax and accumulation order match the owned path.

Buffered mode reuses vectors. Fused reference/blocked mode computes the second
projection bias and weighted aggregation without materializing each expert output.
The matrixmultiply implementation retains SGEMM and scratch, combining only its
bias/check/aggregation epilogue. Hidden projection/ReLU was already fused. This is
not full FFN fusion, batched GEMM, network batching or a new low-bit kernel.

[Two measured attempts](../benchmarks/cpu-workspace.md) show reproducible allocation
reduction but mixed latency, including regressions and outliers. Retain all three
paths for experiments, without replacing `Model::infer` or scheduler defaults.
The matrixmultiply packing allocation remains; rewriting its optimized kernels is
not justified by this experiment. Benchmark-only allocation instrumentation is
compiled separately from latency measurements.

Correctness tests check same-backend bitwise equality, cross-backend tolerance,
buffer stability, recovery after errors, overflow/budget rejection, analytic ReLU
and concurrent private workspaces. Next measure reduced-copy transport independently;
then immutable mmap storage and Candle evaluation. Do not combine changes before
isolating their effects or infer real-model throughput from these synthetic tests.
