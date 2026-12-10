# ADR 0065: single-token dense projections use the persistent row helper

Date: 2026-10-31. Status: accepted; extends [ADR 0064](0064-default-expert-threads.md) to the dense BF16
projections of [ADR 0063](0063-bf16-dense-weights-in-the-resident-pilot.md).

A token runs 65 single-token dense projections on the coordinator (four attention matrices per layer and the
vocabulary head). Split across two threads by [ADR 0062](0062-default-dense-projection-threads.md), each one started
a scoped thread, the cost that made experts slower than one thread before ADR 0064 added a parked helper: about
0.2ms per thread start on the Windows and WSL laptop used for development. Ordinary business PCs are mostly
Windows machines, so a start per projection could cost up to about 13ms of a token there.

Decision. `Bf16Tensor::project_tokens_into` hands the second chunk of a single-token projection to the same
persistent helper as the experts. Everything else is unchanged: the same row split, the same default of
min(2, CPUs available), identical bits for any thread count and either hand-off (test over an odd shape for two to
four threads, scoped and persistent). If the helper cannot be reached, the caller computes the chunk. F32 dense
weights and multi-token inputs are unaffected. Laboratory attribution only: `MESH_LAB_DENSE_SCOPED=1` (owned Linux
pilot node, behind the `--cloud-lab` guards) restores the scoped hand-off; the example reports `dense_handoff` and
the owned-cloud adapter rejects a result whose hand-off differs from the request. It is not a product setting.

Evidence. [PERF-097](../benchmarks/dense-handoff.md) compared both hand-offs on the same four cloud nodes: the time
outside expert dispatch fell from 46.0 to 44.4ms per token (1.0-1.6ms in each of three prompts) and the wall time
by 1.4%, with identical tokens and logits. The same campaign measured four expert threads: another 5.3% for four
CPUs per owner, which is not adopted; the default stays at two threads.

Consequences. On Linux nodes, where a thread start costs about 15-25µs, the gain is small. The adoption rests on
the larger cost on Windows, which is not measured on a Windows PC yet. The dense side stays at 44-47ms per token in
every setting measured, about 16-17GB/s for the 0.74GB read per token, which points at the coordinator's memory
bandwidth: faster dense execution will need fewer bytes read by one machine (spreading the dense weights over
peers is a separate decision), not more threads.
