# What happens to the speed of a user when several users use the mesh at once

2026-11-01, eighteenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-108](performance-index.md). Until now the pilot had one session peer (node 0) and three nodes that only owned experts, and
an owner served one connection at a time behind a lock. In a mesh of universal peers every node is the owner of a share of the
experts and the session peer of its own user: this campaign builds that ([ADR 0073](../adr/0073-concurrent-resident-owners.md)) and
measures what one, two, three and four users, on different nodes and at the same time, get. Machine-readable summary:
[mesh-users-results.json](mesh-users-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14, four cores, DDR5), original BF16 OLMoE in one shard of 256 experts per node, persistent
TLS, split layout, kit revision `8e9f574`. Every node runs an **owner** of its shard (eight connection threads, the sealed shard
read without a lock, trusting the four nodes) and, for each user, a **session peer** on the node of that user: the dense weights
and the router and no expert, so that every expert and every block of the vocabulary head is asked from the four owners, the one on
its own node included (over the private address). A user generates one prompt (three prompts, by node) eight times in a row, 32
tokens each, all users starting at the same instant (the clocks of the nodes agree to the millisecond: the largest start skew
was 1ms). One to four users, three repetitions each in rotating subsets of the nodes: 12 rounds, 30 user runs. Owner and session
peer each have the four cores of their node as their CPU allowance, so they compete for them.

## Result 1: the output does not change

All 30 user runs have the 32 logit hashes of the same prompt in the single-stream campaigns (themselves accepted by the independent
F32 reference), in every generation. No owner reported a failed session and no owner loaded, evicted or read an expert during the
run.

## Result 2: speed

Median over the rounds (range in brackets):

| Users at once | Tokens per second of each user | Total of the mesh | Total against one user | Each user against alone | Step of a user, median (95th percentile) |
|---:|---:|---:|---:|---:|---:|
| 1 | 21.96 (20.90-22.00) | 21.96 | 1.00 | 1.00 | 42.2ms (44.6) |
| 2 | 17.43 (16.79-17.73) | 34.87 | 1.59 | 0.79 | 52.8ms (56.6) |
| 3 | 14.60 (14.15-14.94) | 43.99 | 2.00 | 0.66 | 62.4ms (67.5) |
| 4 | 12.62 (12.35-12.83) | 50.41 | 2.30 | 0.58 | 72.6ms (78.5) |

One user on this mesh, with all its experts asked over the network, makes 21.96 tokens per second against 22.51 for the pilot of
PERF-107, where a quarter of the experts were in its own process (-2.4%). Owners now work for several users at once: four users
make 2.3 times the tokens of one. But the speed of each user falls from the first extra user on (-21% with two, -43% with four);
there is no range in which it stays flat. The first three rounds of two earlier launches, stopped at the round of four by errors of
the laboratory owner, agree with this run within 2%.

## Result 3: where the extra time goes

Per generated token (window of a user over its tokens, prefill of each generation included), median:

| Users | Total | Expert dispatch | Head | The rest on the user's node |
|---:|---:|---:|---:|---:|
| 1 | 45.5ms | 23.3ms | 2.6ms | 19.6ms |
| 2 | 57.4ms | 32.2ms | 2.8ms | 22.4ms |
| 3 | 68.5ms | 40.9ms | 3.0ms | 24.7ms |
| 4 | 79.3ms | 49.6ms | 3.1ms | 26.5ms |

Of the 33.8ms that a token costs more with four users, 26.3ms are in the expert dispatch: it grows by 8.7ms for every user added
(8.9, 8.7, 8.7), in a straight line, so each extra user costs every user about what he costs the owners. The part on the user's own
node grows by 2.3ms per user (the owner on the same node takes memory bandwidth and cores from it). Taken as a straight line, the
owners' side would give a mesh of this size about 1/(8.7+2.3)ms, 90 tokens per second in total, four times one user; that is an
extrapolation from four points, not a measurement.

## What this means

- **The owners work for many users at once** (the lock and the one-connection-at-a-time loop were the first obstacle), bit for bit as
  before.
- **The speed of each user still divides.** Four users make 50 tokens per second together, but each gets 12.6. One user leaves
  most of the experts' bandwidth unused (each owner reads about 7GB/s on average against about 35GB/s a node reads), yet the time
  grows linearly from the first extra user. So what is shared is not bandwidth alone: the cores of a node (owner threads, session
  peer threads and the owner's connection threads on four cores), the process-wide helper threads of the kernels, or the
  scheduling of the owners are candidates. Which one it is, this campaign does not say.
- **The next measurements** were the CPU time used by the owner and the session peer of a node during these rounds and the same mesh
  on nodes with eight cores: done in [PERF-109](core-separation.md), where separate cores gain 1-3%, the owners are not CPU-bound
  and the number of kernel helper threads (fixed at three per process) is the candidate left.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts of 32 tokens, three repetitions per size; at most four
users, one per node; all users have the same length and start together; the owners are a laboratory loop (the product node still
serves one connection at a time); no admission control, fairness or limit on the cores a user may take from the owner of its node;
the extrapolation of the totals is a straight line through four points. Two earlier launches of this campaign were stopped by errors
of the laboratory owner (four connection threads for four users; a fixed count of 256 connections to serve that the owner of shard 3
had used up) and their results are not used. The campaign ran 32.2 minutes from role creation to verified cleanup (compute upper
bound about USD0.65); the free-credits ceiling was checked before launch (USD129.71 remaining, spend not yet posted estimated at
USD28.26 from the last 72 hours of campaigns, new campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup
verified: no instance, no volume, no stack, temporary role deleted.
