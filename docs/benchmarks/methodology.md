# Benchmark methodology

The primary capacity objective and separate overhead/capacity/real-model
experiments are defined in
[capacity-first validation](../architecture/capacity-first-validation.md).
Local wins on feasible synthetic workloads must not be generalized to models
that cannot execute on an admitted single node. Exceeding RAM is also distinct
from exceeding local RAM plus SSD: include the offloading alternative.

Local benchmark workloads use deterministic float32 FFNs, 16 experts, top-k 2, seed 42 and three shapes: input/hidden 32/128, 256/1024 and 1024/4096. These represent increasing compute and weight size; no network dominance is established without remote measurements. All backends consume identical seeded weights and inputs.

`benchmarks/local.ps1` builds release, invokes each backend and exports JSON. Run with a quiet host and fixed power policy. The development measurements use the installed stable toolchain reporting Rust 1.98.1. Environment metadata are recorded in `environment.json`.

The harness warms inference, times repeated calls with Instant and consumes outputs through black_box. Model initialization is timed separately. Weight payload and estimated workspace are accounting metrics, not measured RSS. Generated in-memory weights do not measure SSD loading. Native kernel packing/temporary allocations may fall outside the engine payload estimate and must be reported explicitly.

Repeat the full experiment across separate runs before drawing performance conclusions. Laptop power limits, thermal throttling, background processes, cache residency and backend order affect results. Fixed three-call warmup is a convenience rather than a statistical convergence test. JSON summary means/min/max are not confidence intervals.

Planned: per-expert timing, process RSS, serialization cost, network RTT/bandwidth, bounded failure, independent-process aggregate latency, cold/warm SSD load, cache-hit ratio, quantization error and throughput under concurrent requests. Do not extrapolate synthetic local results to a real model or internet mesh.
