# ADR 0061: opt-in dense projection thread budget

Date: 2026-10-30. Status: accepted; the opt-in default was superseded the same day by
[ADR 0062](0062-default-dense-projection-threads.md) (up to two threads by default).

PERF-091 shows that 56% of a resident token (118 of 213 ms, four peers, TLS) is spent outside
expert dispatch, on the dense attention, router, head and K/V work of the coordinating peer,
all on one numerical thread. Every real-model comparison so far used one thread to stay matched
(ADR 0047, 0048); R2 lists a matched multi-core allowance as open. The dense pass of one token
streams about 1.5 GB of widened F32 weights, so it is expected (a hypothesis) to be bandwidth bound.

Add `ProjectionKernel::FaerThreads(n)` (`faer-cpu`), created with
`ProjectionKernel::faer_threads(1..=4)`; `1` is the existing sequential `Faer`. Single-token
projections of at least 2^20 weights split their output rows, aligned to 16, across `n` scoped
threads (the caller runs the first chunk, helpers are joined before returning, no detached
work). Every chunk is the same sequential faer kernel on a disjoint row range, so results are
bit-identical to `Faer` (tests over aligned, odd and short-final-chunk shapes). Batched inputs,
small matrices and the router run unsplit. Experts, attention scores and the aggregation are
unchanged.

Not chosen: faer's own `rayon` feature, because it adds a new dependency (`spindle`) outside the
admitted set; a global or shared pool, because ADR 0047 allows only private owned pools and the
scoped form needs none. The extra thread start-up cost is paid per projection and is included in
the measurements.

The budget is an explicit request and not a CPU quota: it does not cap the process, other threads
or the memory used by the library. The owned-cloud adapter sets the unit's CPU quota and affinity
to exactly the requested number of CPUs and rejects results that do not report both. The
colocated control keeps one dense thread. Ordinary-PC contribution limits remain future work (R8).

[PERF-092](../benchmarks/dense-thread-scaling.md) measures the pass locally: on one Windows
client CPU two threads cut the dense token pass by about 20% and more threads give back part of
it, so no larger default is justified. The real-model effect (cloud server cores, whose per-core memory
throughput may differ) is a separate measurement. That measurement is [PERF-093](../benchmarks/dense-thread-resident.md): on the four-node
resident pilot two dense threads cut the 32-prediction wall time by 30.9% (four: 31.7%) with identical
logits, so two is the measured setting. The default nevertheless stays one sequential thread: the
comparison is not equal-CPU (the coordinator gets 2 CPUs against 1) and ordinary-PC contribution
limits do not exist yet. Revisit the default once those limits and an equal-CPU control exist.
