# ADR 0074: a caller computes the chunk of a busy kernel helper itself (tried, no effect, not adopted)

Date: 2026-11-01. Status: rejected after the measurement in [PERF-110](../benchmarks/helper-sharing.md); the code was committed (`d722353`)
and reverted. Builds on [ADR 0073](0073-concurrent-resident-owners.md) and the findings of [PERF-109](../benchmarks/core-separation.md).

When an owner serves several users at once, the speed of each user falls from the first extra user although the owners use less than
half of their cores. The row-parallel kernels hand all but the first chunk of a projection to three helper threads that belong to the
whole process and take their chunks in arrival order, so the connections of an owner share them; a request whose chunk waits behind the
chunks of the others leaves its own connection thread idle. That was the one place in the owner where concurrent requests could
queue behind each other while cores were free.

Tried. A caller reserves a helper with an atomic flag and, when the helper is working for somebody else, computes that chunk itself
before it waits for the chunks it did hand over (the chunks and the arithmetic are the same, so every output is bit-identical, tested
with six callers at once and with the helpers marked busy). `MESH_LAB_HELPER_QUEUE=1` on an owned pilot node restored the queueing for
attribution, and the owner reported the mode. In a local measurement four callers at once made 40% more projections per second, one
caller was unchanged.

Result. On the real four-peer mesh, one to four users, 24 rounds, queueing against the new hand-off on the same nodes: the speed of each
user differs by -0.6% to +1.3%, inside the spread of each size (21.73 against 21.86 tokens per second with one user, 12.91 against
12.74 with four), and the owners keep the same CPUs busy. The helpers were not what the users waited for.

Decision. Not adopted: a mechanism and a laboratory switch without a measured gain on the workload they were meant for stay out of the
engine. The commit and the measurement stay in the history and in PERF-110, so that the idea is not tried again for the same reason.
The cause of the division of the speed of each user was still open; [PERF-111](../benchmarks/staggered-start.md) then showed that
starting the users apart changes nothing and that an owner behaves as one server shared by its users, with a service time per call that
is the time to stream an expert through the node's memory.
