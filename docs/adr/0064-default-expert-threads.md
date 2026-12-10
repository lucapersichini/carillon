# ADR 0064: BF16 experts run on up to two threads by default

Date: 2026-10-31. Status: accepted; supersedes the single-threaded expert execution assumed by
[ADR 0062](0062-default-dense-projection-threads.md) for BF16 experts.

After [ADR 0063](0063-bf16-dense-weights-in-the-resident-pilot.md) the expert dispatch is about two thirds of a
token on the real resident pilot ([PERF-095](../benchmarks/dense-bf16-weights.md)). An owner executes one expert
call at a time on one thread (about 1.07ms for 12.6MB of BF16 weights), a layer's experts are spread over four
lanes by `id % 4`, and the layer waits for its slowest lane, which executes about 3.4 experts in sequence.
Routing-aware static placement was evaluated offline on held-out prompts and gains only about 8%, so the work
inside a call is the lever. The owner's requirement is unchanged: what is faster simply works and is not
something to select.

Decision. `Bf16GatedExpert::execute` (and `Bf16Tensor::project`) split each projection by output rows across
**min(2, CPUs available to the process)** threads: the caller runs the first chunk and a parked, persistent
helper thread the second. The available CPUs come from `std::thread::available_parallelism`, which honors the
affinity mask and the cgroup CPU quota, and the answer is read once; a one-CPU allowance runs the sequential
kernel unchanged, so a process confined to fewer CPUs is never oversubscribed. Gate and up share one hand-off and
down is the second. Every output element is one independent dot product, so any thread count gives identical bits
(tests over odd shapes, both kernels, projections and whole experts; the same logit hashes in the real model).
Matrices under 2^20 weights and the F32 reference experts run unsplit. If a helper cannot be started or reached,
the caller computes its chunk.

Why a persistent helper. Scoped threads started per projection were slower than one thread in a local synthetic
token pass (238-247ms against 157-163ms for 128 experts, on Windows and on Linux): a thread start costs about
0.2ms against about 1.1ms of work per expert. `Bf16Tensor` now shares its weights through an `Arc` (no copy, no
`unsafe`), and the helper only receives a clone of that `Arc`, the input and a row range. No new dependency.

Retained for tests, benchmarks and attribution: `execute_threads` and `project_threads` (1..=4), and a
laboratory override of the owned-cloud examples (`MESH_LAB_EXPERT_THREADS`, set once per process and honored only
on an owned Linux pilot node). They are not user-facing settings and no CLI option or product environment variable
selects the thread count. The owned-cloud adapter gives owners their own CPU allowance (`owner_cpus`) and rejects a
result whose reported CPU quota or expert threads differ from what the allowance implies.

Evidence. [PERF-096](../benchmarks/expert-threads.md) ran the default against the override at an equal two-CPU
allowance on the real pilot: -18.4% wall time for 32 predictions, -29.5% expert dispatch, -39% compute per expert
call at the owners, identical tokens and logits, 28/28 samples within tolerance of the independent reference, zero
residency counters. Owners with one CPU gain nothing, as designed.

Consequences. The gain needs a second CPU at every owner that serves experts: a contributor that grants two cores
uses both while serving, so the foreground slowdown on a busy desktop and the contribution limits (R5, R8) must be
measured before this is offered on ordinary PCs. One call at a time still runs per owner and a layer's experts are
still sent one request each; the catalog stays behind its lock. Running several experts of a peer concurrently, or
batching a layer's experts per owner, needs a sealed read-only expert view and a protocol change and remains a
separate decision.
