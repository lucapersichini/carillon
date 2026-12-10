# ADR0039: explicit grouped sparse dispatch with bounded local/remote lanes

Status: accepted for opt-in CPU experiments, 2026-10-25.

The scalar expert callback forces selected experts into a sequence, preventing
local work from overlapping an outbound expert invocation. Keep the scalar API
and default behavior intact. Add execute_sparse_grouped and transactional grouped
append methods on DecoderStackSession and SessionPool. The router passes only
its selected IDs, sorted ascending; the provider returns vectors in that order.
The runtime checks count, width and finite values, then uses the same weighted
ascending-ID aggregation as the scalar reference. Scheduling never changes
routing probabilities, normalization or aggregation order.

Admit additional vector/ID payload before provider dispatch, checked for overflow.
Grouped session workspace adds conservative per-layer group payload to the
existing attention/staged-output budget; provider weights, compute scratch,
allocator and process RSS remain separate. The existing transactional attention
continuations keep all layer K/V commits behind successful final head completion.
Returned errors still consume a ready pool turn; no retry or provider-side rollback.

The development service explicitly enables a two-lane provider: sequential odd
experts on the actor thread and sequential even experts on one scoped remote
thread, one selected group/layer at a time. Homogeneous groups create no thread.
Join the remote lane even on a returned local error. Translate remote thread
panic to a returned error; local panics/nonreturning kernels remain outside the
returned-error contract. No detached jobs, unbounded task queue or per-expert
fan-out. Two client contexts remain serialized at token boundaries. The expert
worker and wire protocol are unchanged, including one persistent connection owner.

This establishes bounded overlap, not a general parallel executor, global CPU
quota or preemptible deadline. A scoped thread per mixed layer has setup/stack
cost; a persistent worker pool should only replace it after measurement. Remote
failure can overlap already-started useful or wasted local work; all admitted
work must join before the failed context is removed. Synchronous loads/kernels
cannot be interrupted. Transport per-call and control reply limits are unchanged.

Feature/build boundaries remain real-model/model-generation. Only the explicit
parallel argument or -ParallelExperts harness switch selects the new path;
absence keeps scalar dispatch. This experiment requires the configured remote
catalog and fixed selected-weight fixture; no LAN/cloud/VM/driver change is implied.
The model-agnostic group API does not itself start threads or access a network.

See [reproduction and evidence](../benchmarks/parallel-expert-groups.md), PERF-052.
Independent machines, full source partitioning and longer multi-user workloads
remain gates before cloud scaling claims.
