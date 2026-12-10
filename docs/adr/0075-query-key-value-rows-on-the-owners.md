# ADR 0075: the query, key and value rows of a decode step are asked from the owners (stage 2 of ADR 0066)

Date: 2026-11-01. Status: accepted after the measurement in [PERF-112](../benchmarks/attention-rows.md) (one user +9.3% with identical
logits, less than the model below). Builds on
[ADR 0066](0066-row-sharded-dense-projections.md) (stage 1, the vocabulary head, adopted), [ADR 0073](0073-concurrent-resident-owners.md)
(owners that serve several users) and the findings of [PERF-106](../benchmarks/node-bandwidth.md), [PERF-107](../benchmarks/token-breakdown.md)
and [PERF-111](../benchmarks/staggered-start.md).

## Why

One user on four `4 vCPU / 32 GiB (AMD EPYC 9R14)` takes 44.4ms per token: the expert dispatch 22.8ms, the attention projections 14.2ms, the vocabulary head
1.7ms (already split over the four owners, ADR 0066 stage 1) and 5.8ms for everything else. The attention projections are read by the
session peer alone, at about the 33GB/s of one node ([PERF-107](../benchmarks/token-breakdown.md)), while the other three nodes wait. The
query, key and value matrices are 403MB of the 537MB of attention weights read per token; the output projection is 134MB.

## What

For a decode step (one token) the session peer asks each of the four owners for its quarter of the rows of the query, key and value
projections of the layer, in one request, and joins the answers. Owner *k* holds rows `512k..512k+512` of each of the three matrices
of every layer, stored as one matrix of 1536 rows (the rows of the query, then those of the key, then those of the value) so that one
`ProjectRows` request returns all three slices: the wire protocol does not change, the matrix identifier of layer *l* is `16 + l`.
The session peer then does what it did before with the full vectors: the query and key RMS norms (they need the whole vector), the rotary
embedding, the scores against its own K/V cache, the output projection and the rest of the layer. The K/V cache stays with the session.

Every row of the answer is one independent dot product of one row of the weights with the same input, computed by the same kernel, so
the joined vectors are bit-identical to the local projection (the argument of ADR 0062-0066, tested again here with the real kernel).
The logit hashes of every earlier campaign stay the reference.

The four requests of a layer go out at the same time: three long-lived threads (one per remote owner) wait for the next layer and the
calling thread asks the fourth, so a decode step starts no thread. This matters here more than in the expert dispatch, which starts
three threads per layer: starting a thread costs tens of microseconds on Linux, and a layer saves only about half a millisecond. A
laboratory switch (`MESH_LAB_QKV_SPAWN`) starts the threads for every call instead, to measure what that costs.

Not changed, on purpose:

- **The output projection** stays on the session peer. Its 134MB takes 4ms there; spread over four owners it would take 1ms plus 16
  more round trips at 0.1-0.2ms, so the gain is about nothing.
- **Prefill and multi-token inputs** (the prompt, batches) use the local matrices, as ADR 0066 said. So the session peer still holds the
  three matrices: this stage gains speed, not memory. Moving the prompt to `ProjectRowsTokens` (op 12) would then let the session peer
  drop 403MB; it is a separate step.
- **No fallback.** A reply that fails or has another length fails the step, as for the experts and the head.

How the owners get their rows: every node already receives the attention bundles of all layers (a node is an owner and may host a
session), so an owner derives its rows at start from `layer-<l>-attention.safetensors`, checked against the manifest as the session peer
does; no new file, no new listing, no change to the staged archives. An owner holds 100MB more (1536 x 2048 x 2 bytes x 16 layers), in
the split layout where the matrix qualifies.

## Expected gain, honestly

A projection of 2048 x 2048 takes 221us on the session peer with the default two threads (PERF-107), so the
three of a layer take 0.66ms. Split over four owners each reads a quarter, about 0.17ms at the same rate, plus one round trip that I
put at 0.1-0.2ms (an expert call takes 0.37ms with one user, of which the 9.5MB read is 0.31ms, so the round trip itself is below
0.1ms; the thread hand-off of the fan-out adds to it). That is 0.27-0.37ms against 0.66ms, times 16 layers: **about 5-6ms of the
44.4ms, a speed from 22.5 to about 25.5 tokens per second (+12-14%)**. This corrects the +25-35% I quoted after PERF-111: that counted
the whole 19.8ms outside the experts, but only the attention projections can move (the query, key and value are 10.6ms of the
14.2ms), and 16 round trips come out of what is saved. With no round trip cost at all the ceiling of this stage is 8ms (+18%). It is
a model; the cloud measurement decides.

Risks: the round trips add latency per layer, so the gain falls on a slower network; the owners stream the rows from memory that the
experts also use (not at the same time for one user, but with several users the mesh reads the same bytes per token as before, only
spread over the nodes); each request is one more of the 256 a persistent connection carries before it reconnects (49 requests per owner
per token instead of 33: a reconnection every 5 tokens instead of every 8).

## How it is tested

1. Unit: the joined rows equal the local projection bit for bit, for the real kernel, for the plain and the split layout, for 1 and 4
   owners' slices; a failing or short owner fails the step; the engine falls back to the local matrices for more than one token.
2. Local: four processes on one machine, the generation compared with the local one token by token (logit hashes).
3. Linux (WSL): the same, plus the pilot job validation.
4. Cloud: the mesh of PERF-108/111 (four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 32-token generations, one user, three settings on the same nodes one after
   the other: rows asked from the owners with long-lived threads (the default), asked with threads started for every call, and the
   local matrices (laboratory controls)), tokens, logits and the logit hashes compared, then two and four users.

## Measured

[PERF-112](../benchmarks/attention-rows.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, three settings on the same nodes: one user 21.86 tokens per second with
the rows kept local, 23.27 asked from the owners with threads started for every call, 23.93 with long-lived threads (+9.3% over local
in five of five pairs, 45.7 to 41.8ms per token), all logits identical. That is 3.9ms of the 5-6ms modelled above (49% of the 8ms
ceiling): a layer's ask costs 0.401ms, the owner's read about 0.17ms and each round trip and join about 0.23ms. Starting threads for
every call costs 0.093ms per layer, 1.4ms per token, which is why the fan-out is long-lived. With two users 18.41 against 17.70 and
with four 12.66 against 12.85 tokens per second (one repetition each, inside the spread): no gain under sharing. The output projection
stays local: an ask costs 0.40ms and reading that matrix alone 0.22ms.

## Decision

Accepted as the behavior of the session peer of the mesh (`resident-user`): the rows of the query, key and value of a decode step are
asked from the owners with long-lived threads. The laboratory controls `MESH_LAB_LOCAL_QKV` and `MESH_LAB_QKV_SPAWN` keep the old ways
for attribution. The prompt still uses the local matrices (no memory is saved yet); the other examples are unchanged. Under sharing the
gain is not shown and is revisited with the replicas of the mesh.
