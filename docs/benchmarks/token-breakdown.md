# Where the time of a token goes on the four-peer pilot

2026-10-31, seventeenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-107](performance-index.md). [PERF-106](node-bandwidth.md) showed that a node with more memory bandwidth makes one session
22.5 tokens per second instead of 15.6. This campaign asks the next question: with that node, what is the token made of, and
what limits each part? The engine now counts the time it spends in the dense projections of the attention (a laboratory switch,
off by default); the single-stream pilot of PERF-106 was run with it on and with one, two and four dense threads.
Machine-readable summary: [token-breakdown-results.json](token-breakdown-results.json); raw files stay in ignored local storage.

## What was run

The pilot of PERF-106 (four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, original BF16 OLMoE in one shard of 256 experts per peer, persistent TLS,
pipelined expert requests, row-sharded vocabulary head, split layout, 4 CPUs and 4 expert threads in every peer, decoded-payload
budget 2,400MiB, 32 generated tokens), kit revision `bf9e6be`, single stream. Three settings, four repetitions each in a rotating
order, with the dense threads of the coordinator set to 1, 2 (the default) and 4: 12 rounds, checked against the independent
F32 reference.

## Result 1: the output does not change

The 32 logit hashes of a prompt equal those of the earlier `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` campaign in all 16 comparisons, and the independent F32
reference accepted all 12 samples.

## Result 2: the token

Median of four rounds, per generated token (wall time of 32 tokens over 32, prompt included):

| Dense threads | Total | Tokens per second | Expert dispatch | Attention projections | Head | The rest |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48.1ms | 20.81 | 22.6ms | 18.1ms | 1.7ms | 5.6ms |
| 2 (default) | 44.4ms | 22.51 | 22.8ms | 14.2ms | 1.7ms | 5.8ms |
| 4 | 43.7ms | 22.87 | 22.6ms | 13.3ms | 2.0ms | 5.7ms |

"Attention projections" is the time the engine spends in the four BF16 projections of every layer (`q`, `k`, `v`, `o`, 2,048
calls over the 32 tokens); "the rest" is the embedding, the norms, the rotary positions, the attention over the cache, the
router, the combination of the experts and the recording of each step by the example (0.3ms). The expert dispatch contains the
slowest lane's own work, 14.4ms per token, and 8.4ms of round trips, waiting for the slowest lane and unevenness between the
lanes.

## Result 3: both big parts are limited by memory bandwidth

A projection is one matrix of 8.4MB (`q`, `k`: the original words) or about 6.3MB (`v`, `o`: the split layout), 7.3MB on average:

| Dense threads | Time per projection | Bytes read per second |
|---:|---:|---:|
| 1 | 283µs | 26GB/s |
| 2 | 221µs | 33GB/s |
| 4 | 208µs | 35GB/s |

The laptop of PERF-106 reads 33GB/s with two threads and 41GB/s with four with the same kernel from memory. The coordinator's
projections are therefore already at what the node's memory gives; a second and a fourth thread add 28% and 6%. The expert
side is the same kind of work: each lane reads the weights of the experts it owns, and the slowest lane takes 14.4ms per token,
its round trips included.

## What this means

- **The bottleneck is memory bandwidth, used by one stage at a time.** Per token about 1.8GB of weights are read (experts
  1.2GB, attention 0.47GB, head 0.16GB). The experts are read by four nodes at once; the attention weights, 32% of the time of
  a token, are read by the coordinator alone while the three other peers wait. The experts' lanes are busy for 14.4 of the 44.4ms.
- **Sharding the attention over the peers** (ADR 0066 stage 2) is the part of the token that four nodes could read in parallel
  instead of one: modelled at about 7-10ms saved per token (16-22%) on this network, with one or two more round trips per layer
  that a LAN would make more expensive. Not built, not measured.
- **Unevenness and waiting in the expert dispatch** (8.4ms) are the next part, with a modelled gain of about 3ms.
- **More threads do not help**: the dense kernel is at the node's bandwidth. More aggregate bandwidth means more nodes or nodes
  with more memory channels.
- **For several users**, one session leaves most of the experts' bandwidth unused: each owner reads about 6.8GB/s on average
  against about 35GB/s available, so the owners could serve several session peers at once if they were allowed to; the
  attention of each user would then run on its own node. That is what the owner's concurrent serving of ADR 0073 is for; it is
  not measured here.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts of 32 tokens, four repetitions per setting; the
byte counts per projection assume that `q` and `k` stay in the original words and `v` and `o` use the split layout at about 75%
of it, which the layout report of the run supports (801 split and 32 plain matrices) but which was not counted per matrix
here; the modelled gains of the last section are estimates from byte counts and measured rates, not measurements. The counter
adds one clock read pair per projection. No Windows end-to-end run. The campaign ran 28.0 minutes from role creation to verified
cleanup (compute upper bound about USD0.57, with the modelled duration cut to 45 minutes to fit the credit gate: USD129.71
remaining, reserve for spend not yet posted USD59.26, the recorded bounds of 28 campaigns since 2026-10-29); billing is not
final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
