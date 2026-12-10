# What a node with more memory bandwidth does to the speed of the four-peer pilot

2026-10-31, sixteenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-106](performance-index.md). Every campaign so far ran on four `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)`, which have two cores with two threads each
(Ice Lake, DDR4) and read their weights from memory at about 12-17GB/s per node. A laptop measured with the same kernel
(`split12-bench`, 100MB of weights, larger than any cache) reads 41GB/s with four threads. The speed of the pilot, 15.6
tokens per second for one session, is bound by that bandwidth ([PERF-097](dense-handoff.md), [PERF-105](lockstep-batching.md)),
so this campaign runs the same pilot on four nodes of another type and changes nothing else. Machine-readable summary:
[node-bandwidth-results.json](node-bandwidth-results.json); raw files stay in ignored local storage.

## What was run

The pilot of PERF-105 (original BF16 OLMoE converted into one shard of 256 experts per peer, persistent TLS, pipelined expert
requests, row-sharded vocabulary head, split layout, 4 CPUs and 4 expert threads in every peer, decoded-payload budget
2,400MiB, 32 generated tokens), kit revision `36bf588`, on four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14, four cores without
SMT, 32GiB, DDR5; the pilot kit now accepts this type next to `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)`). Three settings, four repetitions each in a
rotating order (12 rounds):

| Setting | What runs |
|---|---|
| Single stream, dense threads 2 | the default: one session, the dense kernel on two threads |
| Single stream, dense threads 4 | the laboratory override, four threads |
| Batch of 4 | four prompts in lockstep (PERF-105), dense threads 2 |

## Result 1: the output does not change

The 32 per-step logit hashes of a prompt are the same as in the `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` campaign in all 11 comparisons of the
single-stream rounds, so the result is bit-identical across the two CPU families and memory types. The four sessions of
every batch round equal their prompts generated alone, and the independent F32 reference accepted all 8 single-stream samples
(256 predictions).

## Result 2: speed

Median of four rounds (range in the results file); the reference is the `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` pilot of PERF-105, another launch:

| Setting | Wall time of 32 tokens | Tokens per second | `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` reference | Change |
|---|---:|---:|---:|---:|
| Single stream, dense threads 2 | 1,420ms (1,403-1,450) | **22.54** | 15.64 | **+44%** |
| Single stream, dense threads 4 | 1,426ms (1,405-1,441) | 22.44 | | no gain over 2 threads |
| Batch of 4, all sessions | 4,537ms (4,525-4,553) | 28.21 | 21.42 | +32% |

One session now produces 22.5 tokens per second; four sessions together produce 28.2 (7.1 each). The spread inside a
setting is at most 3.3% in wall time. Four dense threads do nothing more than two: the nodes are bandwidth-bound at two.

## Result 3: where the time went

Per generated token, single stream (median):

| | `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` | `4 vCPU / 32 GiB (AMD EPYC 9R14)` | Change |
|---|---:|---:|---:|
| Total | 64.0ms | 44.4ms | -31% |
| Expert dispatch | 31.2ms | 22.9ms | -26% |
| Slowest lane's compute | 20.1ms | 14.6ms | -27% |
| Vocabulary head | 2.0ms | 1.7ms | -16% |
| The rest (embedding, attention, dense projections, router) | 30.5ms | 19.8ms | -35% |
| Shard preload | 5.7s | 4.7s | -17% |

Everything that reads weights from memory falls by a quarter to a third; the part left in dispatch above the lane's compute
(round trips, waiting for the slowest lane) is 8.3ms against 11.1ms.

## Result 4: memory

Unchanged: each owner holds its shard at 2,422-2,427MB (75.2-75.3% of its logical 3,221MB), no eviction in any round, the
coordinator's peak resident set is 3,366MiB single stream and 3,411MiB for four sessions.

## What this means

About a third of the 64ms per token on `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` was the node, not the code: the same code and the same weights give 22.5 tokens
per second on four cores with DDR5. The tokens per second of a node follow its memory bandwidth, and the laptop above reads 31-41GB/s
with the same kernel, so an ordinary PC should be in the range of this node or above it; that is an extrapolation, not a measurement
(real weights run only in the owned cloud, and the bandwidth of the `4 vCPU / 32 GiB (AMD EPYC 9R14)` itself was not measured). Per dollar the gain is smaller: the node costs 21% more per hour (USD0.3043 against 0.252), so
tokens per dollar of compute rise by 19%. What remains of the token is still two serial memory-bound stages (45% for the
rest, mostly dense work on the coordinator's memory alone, and 52% for the experts), so the next lever is the one of
[ADR 0066](../adr/0066-row-sharded-dense-projections.md) stage 2 (query, key and value projections on the peers); its model
has to be redone with these rates before it is built.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts of 32 tokens, four repetitions per setting; the
`4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` figures come from another launch (an earlier pair of launches differed by up to 13% with the same code), so the
size of the gain is known to a few percent, not to the digit. No Intel DDR5 type, no node with more than four cores and no
LAN were tried, and the kernel and the dense hand-off still cap a projection at four threads. No Windows end-to-end run. The
campaign ran 29.2 minutes from role creation to verified cleanup (compute upper bound about USD0.59 plus storage); the
free-credits ceiling was checked before launch (USD129.71 remaining; reserve for spend not yet posted USD56.34, the recorded
bounds of the 27 campaigns since 2026-10-29); billing is not final and this is not an invoice. Cleanup verified: no instance,
no volume, no stack, temporary role deleted.
