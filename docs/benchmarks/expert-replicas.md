# Each expert on two owners: one user 18% faster, the logits unchanged

2026-11-01, twenty-sixth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-116](performance-index.md). [PERF-114](dispatch-layers.md) found that 87% of the expert phase of a token is the busiest owner of each
layer reading its experts, and that the router's choice never falls evenly on the four owners (3.41 of the 8 chosen experts on the busiest
owner on average, an even split would be 2). [ADR 0078](../adr/0078-experts-on-two-owners.md) proposed holding every expert on two owners
and letting the session peer choose, layer by layer, the owner of each chosen expert so that the busiest owner has as few as possible; a
simulation said 7.2ms of 40.2ms per token. This campaign measures it. Machine-readable summary:
[expert-replicas-results.json](expert-replicas-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE, persistent TLS, split layout, kit revision `0406fa2`. Every owner held its
own quarter of the experts (`id % 4`, 256 experts) **and the previous quarter** (512 experts, 6.4GB of weights as they are, 4.85GB resident in
the split layout); the session peers (one per node, dense weights only) accepted an owner that advertises its own quarter and the previous
one and nothing else. A session peer takes `replica_use` percent of the experts to be usable on their second owner (a fixed pseudo-random share,
the same on every peer; the owners hold everything in all the runs) and for each layer chooses the owner of every chosen expert so that the most
experts any one owner is asked for is smallest, ties to the primary owner (`dispatch::assign`, tested against brute force).

One user at 0%, 25%, 50%, 75% and 100% of the experts replicated, on the same four nodes one setting after the other, three repetitions with the
order rotated and each on another node (15 runs of 8 generations of 32 tokens); then two users and four users, once each at 0% and 100% (4
more rounds). 19 rounds, 27 session-peer runs. The first two launches of this campaign failed before any round for mistakes of the kit
(a job timeout above the supervisor's bound; an inventory check that still expected one quarter); their resources were verified deleted and
nothing from them is used.

## Result 1: one user, 41.1 to 34.0ms per token

| Experts with a second owner | Tokens per second | Token | Faster than none (paired) | Saved per token (paired) | Simulated |
|---:|---:|---:|---:|---:|---:|
| 0% (today) | 24.34 | 41.1ms | - | - | - |
| 25% | 26.32 | 38.0ms | +5.8% (5.7 to 10.5) | 2.2ms (2.2 to 3.9) | 2.2ms |
| 50% | 27.61 | 36.2ms | +11.3% (11.0 to 14.5) | 4.2ms (4.0 to 5.2) | 4.6ms |
| 75% | 28.89 | 34.6ms | +16.2% (15.6 to 19.5) | 5.6ms (5.6 to 6.7) | 6.3ms |
| **100%** | **29.38** | **34.0ms** | **+18.2% (18.1 to 21.3)** | **6.4ms (6.2 to 7.2)** | 7.2ms |

Medians of three repetitions (range in brackets); "paired" is the difference between two settings run one after the other on the same nodes in
the same repetition, which is the only valid comparison across launches that differ by 13% or more. All 12 pairs of a share against no replicas are faster
than none. **The gain is the simulation's, a little smaller**: the simulation assumed a
uniform choice by the router and no cost for asking an expert from an owner that is not its primary one.

## Result 2: the balance is the simulation's balance

The most experts any one owner was asked for in a layer (the router chooses 8):

| Experts of the busiest owner | 0% | 25% | 50% | 75% | 100% |
|---:|---:|---:|---:|---:|---:|
| 2 (even) | 5.3% | 21.4% | 44.5% | 70.7% | **86.4%** |
| 3 | 56.8% | 67.1% | 53.0% | 29.2% | 13.6% |
| 4 | 30.0% | 10.5% | 2.4% | 0.2% | - |
| 5 or 6 | 7.9% | 1.0% | 0.2% | - | - |
| Mean | 3.41 | 2.91 | 2.58 | 2.30 | **2.14** |

The simulation said 86% of the layers at the even split and a mean of 2.14 for the whole second quarter: measured 86.4% and 2.136. The
slowest owner of a token goes from 22.1ms to 15.2ms (the expert phase from 22.5 to 15.6ms), 6.9ms, close to what the line of PERF-114 (0.31ms per
expert) gives for 1.28 fewer experts on the busiest owner in each of the 18 dispatches of a token (7.1ms). At 100%, 34% of the chosen experts are asked from their second
owner. The logits of all 27 runs equal those of the single-stream campaigns: an expert is the same bits on any owner.

## Result 3: with several users

| Users | Tokens per second per user without / with replicas | Faster (paired) | Total of the mesh |
|---:|---:|---:|---:|
| 2 | 18.74 / 21.17 | +12.9% | 37.5 / 42.3 |
| 4 | 12.85 / 14.02 | +9.6% | 51.4 / 56.1 |

One repetition each, so no spread: the gain is smaller than for one user and positive, as expected, since with more users every owner is busier
anyway and only the imbalance within a layer is removed. The work done is the same, so the total grows with the per-user speed.

## What it costs

- **Memory.** An owner holds 512 experts: 6.4GB of weights as stored, **4.85GB resident** in the split layout (2.4GB with one quarter, PERF-104),
  5.1GB peak of its unit at the start, in the unit's 8GiB; a node that also hosts a session peer has the room, an ordinary PC of 8 or 16GB may not,
  which is why the share is a dial. The decoded-payload budget of the owner was set to 5,120MiB for it (2,400MiB for one quarter).
- **Loading.** The shard preload takes 10.7 to 11.4s instead of about 6s.
- **Network and compute.** No expert is computed twice: the same experts are read once per token, only by a different owner.

A partial share does not need the whole second quarter on every owner: the subset is the same on every peer, so an owner that holds only the
experts of the subset would give the same behavior at 1.25, 1.5, 1.75 of the expert RAM (this campaign held everything and varied only the use, so
the RAM saving of the partial shares is derived, not measured).

## What this means

- **The expert phase of a token is 15.6ms instead of 22.5ms**; the 18.4ms outside it (the rows asked from the owners, the head, the rest of the
  dense work) is unchanged. One user is at 29.4 tokens per second on these nodes in this launch (24.3 before), identical logits, no approximation.
- It is the largest exact lever found so far for one user and it is the opposite trade of the others: it buys speed with RAM, and RAM is what the
  mesh pools. The owner can take it in full, in part, or not at all.
- It also gives every expert two holders, the first step of the failure recovery in the roadmap (nothing in this campaign tests a departure).

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts (one per node) of 32 tokens, the same text generated eight times,
so the choice of the router is sampled over few positions; the placement of the second quarter is the previous one (the next one two on gives half
the gain in the simulation) and a placement that follows the real use of the experts was not tried. Two and four users have one repetition. The
partial shares use the whole second quarter held. Laboratory owners (`MESH_LAB_REPLICAS`) with a laboratory staging of the shards. No Windows
end-to-end run, no departure of an owner. 37.5 minutes from launch to verified cleanup (compute upper bound about USD0.77); the two failed
launches ran about 16 and 24 minutes (about USD0.32 and USD0.48); the free-credits ceiling was checked before launch (USD123.66 remaining, spend not
yet posted estimated at USD41.61, campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup verified for the three
launches: no instance, no volume, no stack, temporary role deleted.
