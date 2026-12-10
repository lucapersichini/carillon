# ADR 0066: row-sharded dense projections across peers (stage 1 adopted)

Date: 2026-10-31. Status: stage 1 (vocabulary head) accepted by the owner on 2026-10-31, implemented, measured on the
cloud pilot ([PERF-099](../benchmarks/sharded-head.md)) and adopted: distributed generation computes the vocabulary head
by row shards on the owners, and a laboratory control (`MESH_LAB_LOCAL_HEAD`) keeps it on the session peer for
comparison. Stage 2 (query, key and value projections) was done as [ADR 0075](0075-query-key-value-rows-on-the-owners.md) and measured in [PERF-112](../benchmarks/attention-rows.md) (one user +9.3%). It changes the
wire protocol (one new request kind, `ProjectRows`, answered by the existing `Output`) and the shard layout (a quarter
of the head rows per owner). Builds on [ADR 0063](0063-bf16-dense-weights-in-the-resident-pilot.md),
[ADR 0064](0064-default-expert-threads.md), [ADR 0065](0065-persistent-dense-row-hand-off.md) and
[ADR 0067](0067-pipelined-expert-requests.md).

## Evidence

On the real resident pilot a token takes about 98ms ([PERF-097](../benchmarks/dense-handoff.md)): about 54ms
waiting for the experts, which already run in parallel on four peers, and about 44ms of dense work on the one
peer that runs the session. That dense time is the same (44-47ms) in all four settings measured, whatever the CPU
allowance, expert threads or thread hand-off. A token reads 0.74GB of dense weights, which is about 16.7GB/s,
close to the 19-23GB/s that the experts reach, so the dense side is limited by the memory bandwidth of one
machine. More threads cannot help, and the weights are read by one peer while the others wait.

| Dense weights read per token (OLMoE-1B-7B, BF16) | MB | Time at 16.7GB/s |
|---|---:|---:|
| Query, key and value projections (3 matrices x 16 layers) | 403 | 24.1ms |
| Output projection (16 layers) | 134 | 8.0ms |
| Vocabulary head | 206 | 12.3ms |

## Proposal

Split the rows of selected dense matrices over the four peers, each peer keeping a quarter of the rows of every
sharded matrix, and let the peer that runs the session ask the others for their rows in parallel, in the same way
it already asks for experts. Every output element is one independent dot product of one row with the input, so
the concatenated result is **bit-identical** to the single-peer one (the same argument as the thread splits of
ADR 0062-0065); logits, tokens and the logit hashes of every earlier campaign stay the reference.

Two stages, each measured on the cloud pilot against the local dense path on the same nodes:

1. **Vocabulary head** (206MB). The session peer sends the final hidden vector once per token and receives a
   quarter of the logits from each peer. No cache or per-session state is involved.
2. **Query, key and value projections** (403MB). One request per layer carries the normalised hidden vector and
   returns the three row slices of each peer. The session peer assembles q and k, applies OLMoE's full-projection
   query and key normalisation and the rotary embedding, and keeps the attention scores, the KV cache and the
   output projection (134MB, not worth another round trip). Attention is not split by head because those norms
   need the whole vectors.

The session peer computes its own quarter locally while the requests travel. Peers are universal: any peer can run
a session, so each holds a quarter of the rows and requests the other three.

## Stage 1 measured

[PERF-099](../benchmarks/sharded-head.md) compared the head on the session peer with the head split over four peers on
the same four cloud nodes: -6.8% wall time for 32 predictions with two expert threads and -8.2% with four (ranges
disjoint), all of it in the time outside expert dispatch (7.0ms and 7.4ms per token), with identical tokens and logits
(the logit hashes equal those of the head on one peer) and zero residency counters. That is about three quarters of
the 9ms the model below estimated for stage 1; a split head call takes 3.2ms (four threads) to 4.7ms (two threads).
The model below is kept as the estimate for stage 2.

## Estimated gain (model, not measured for stage 2)

If each peer streams its quarter at about 19GB/s on two threads and a round trip costs about 0.25ms (the lane
overhead measured in PERF-096), the query, key and value stage falls from 24.1ms to about 9.3ms and the head from
12.3ms to about 3.0ms: about 24ms of the 98ms token, one quarter of the wall time, in two steps of about 9ms and
15ms. This is an estimate from byte counts and measured rates. The round trips sit on the critical path and the
peers also stream their rows from memory that the experts use, so the real figure may be lower; the pilot decides.

## What changes

- **Wire protocol:** two request kinds (project rows of a named matrix) and their replies. The advertisement states
  which dense matrices and row ranges a peer holds. Model identity is unchanged.
- **Shard layout:** converted shards gain the row slices of the dense matrices, about 150MB per peer. The session
  peer's memory falls by about 450MB; for larger models, where the dense part is large, this also moves capacity,
  which is the purpose of the project.
- **Engine:** a projection source interface so that `CausalAttention` and `OutputHead` can take rows from remote
  peers for single-token inputs and keep the local path otherwise.
- **No fallback:** a peer that does not answer fails the step, as for experts; the session peer does not silently
  recompute the rows locally.

## Risks and limits

The extra round trips (one per layer for stage 2) grow with the number of layers and the network latency, so the
gain is smaller on slower links and may turn negative on a wide-area network; the cloud pilot is a same-zone
network. Owners use their memory bandwidth for the rows while they would otherwise wait, so the foreground
slowdown on a busy desktop (R5) and contribution limits (R8) matter more, not less. Prefill and multi-token inputs
stay local until measured. Nothing here is implemented; the figures above are estimates.

## Decision

Stage 1 (head) is adopted as the behavior of distributed generation. The rows a peer holds are not advertised in this
stage: the pilot's layout is fixed (owner `k` holds rows `k * 12576` to `(k + 1) * 12576` of the 50304 of the head), the
session peer states how many rows it expects, and a peer that does not hold them or returns another number fails the
step (no fallback to computing the rows locally). Advertising dense rows needs a change of the advertisement format and
is left for when the layout is no longer fixed. Stage 2 is decided after a measurement of its own; the extra round
trip per layer makes its gain depend on the network latency, which the same-zone pilot does not stress.
