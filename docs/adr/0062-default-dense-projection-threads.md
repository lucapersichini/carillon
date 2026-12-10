# ADR 0062: dense projections use up to two threads by default

Date: 2026-10-30. Status: accepted; supersedes the opt-in status of
[ADR 0061](0061-opt-in-dense-projection-thread-budget.md) and the sequential-only `Faer` policy of
[ADR 0048](0048-sequential-faer-cpu-evaluation.md) for single-token dense projections.

The owner's requirement is that the multi-thread path simply works and is not something to select.
The evidence is [PERF-093](../benchmarks/dense-thread-resident.md): on the four-node real resident
pilot two dense threads cut the 32-prediction wall time by 30.9% (four threads: 31.7%) with
bit-identical logits, and the local synthetic token pass improves by about 20%
([PERF-092](../benchmarks/dense-thread-scaling.md)). A third and fourth thread add contention and
start-up cost without a consistent gain.

Decision. `ProjectionKernel::Faer` splits large single-token projections (at least 2^20 weights) by
output rows across **min(2, CPUs available to the process)** scoped threads, each running the same
sequential faer kernel on a disjoint row range. The available CPUs come from
`std::thread::available_parallelism`, which honors the affinity mask and the cgroup CPU quota on Linux
and the processor group and job-object limits on Windows; the answer is read once. A one-CPU
allowance therefore runs the sequential kernel unchanged, so no setting is needed and a process
confined to fewer CPUs is never oversubscribed. Results are bit-identical to the sequential kernel
(tests over aligned, odd and short-final-chunk shapes; the same logit hashes in the real model).
Batched inputs, small matrices, the router, experts and aggregation run unsplit.

Retained for tests, benchmarks and attribution: `ProjectionKernel::FaerThreads(1..=4)`, where `1`
forces the sequential kernel, and a laboratory override of the owned-cloud `resident-generate`
example (`MESH_LAB_DENSE_THREADS`, only behind the `--cloud-lab` guards of an owned Linux pilot
node). They are not user-facing settings and no CLI option or product environment variable selects
the thread count. The owned-cloud adapter now sets the unit's CPU allowance (`cpus`) and rejects a
result whose reported dense threads or CPU quota differ from what the allowance implies.

Validation. [PERF-094](../benchmarks/default-dense-threads.md) ran the shipped default on the real pilot. At an equal
two-CPU allowance two dense threads cut the 32-prediction wall time by 24.9%; a second CPU alone cut it by 7.1%
(the coordinator's lane threads stop competing for one CPU); the default stayed sequential under a one-CPU quota and
used two threads with four CPUs, all with identical logits.

Consequences. Historical `Faer` figures (PERF-0xx before this ADR) are sequential-faer figures;
matched baselines use `FaerThreads(1)`. No new dependency and no pool. The extra thread is one per
projection burst, about 1.5 GB of weights per token, so a busy desktop may see the foreground
slowdown that R5 must quantify; contribution limits for ordinary PCs (R8) remain future work and are
the right place for an operator to cap CPU. Experts stay single-threaded per call; expert-level
parallelism inside a peer needs a sealed read-only expert view and peer-side concurrency and is a
separate decision. Update: [ADR 0064](0064-default-expert-threads.md) runs BF16 experts on up to two
threads inside one call; several experts of a peer at once remain a separate decision.
