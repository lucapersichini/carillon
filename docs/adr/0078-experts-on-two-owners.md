# ADR 0078: each expert on two owners, so that the experts of a layer can be balanced

Date: 2026-11-01. Status: accepted after its cloud measurement ([PERF-116](../benchmarks/expert-replicas.md)); implemented as a laboratory option for the
owners (they hold the second quarter when told to) and as the behavior of the session peer (it uses every second owner it finds advertised). The owner left
the order of the work and the memory to the engineer, so the owners of the test held the whole second quarter and the session peer chose the share of second
owners it used. Builds on
[PERF-114](../benchmarks/dispatch-layers.md), [PERF-111](../benchmarks/staggered-start.md) and [ADR 0073](0073-concurrent-resident-owners.md).

## Evidence

The expert phase of a token is 21.9ms of 40.2ms (PERF-114), and 87% of it is the busiest owner of each layer reading its experts: a call costs
0.115ms plus 0.31ms per expert, and the router's 8 experts fall on the four owners (`id % 4`) as 2, 3, 4, 5 or 6 for the busiest in 5%, 57%,
30%, 7% and 0.6% of the layers (mean 3.41; an even split is 2). A simulation of a uniform choice reproduces that distribution, and says what
another placement would give.

## Proposal

Every expert is held by two owners, `id % 4` and the next one (`(id + 1) % 4`). The advertisement of an owner already lists the experts it holds;
it would list twice as many. For each layer the session peer chooses, among the owners that hold each selected expert, the assignment that
minimizes the largest number of experts any one owner is asked for (8 experts with two choices each: 256 cases at most, microseconds; ties broken
towards the primary owner so the choice is deterministic), and hands each owner its experts as it does now. Nothing an owner computes changes: an
expert is the same bits on any owner, so **the logits stay identical**.

Simulated (uniform choice of 8 of 64 experts per layer):

| Each expert held by | Expert RAM per node | Layers at the best split (2) | Mean busiest | Saves per token |
|---|---:|---:|---:|---:|
| One owner (today) | 1x | 5% | 3.44 | - |
| Two owners, `id % 4` and the next | 2x | 86% | 2.14 | 7.2ms (40.2 to 33.0ms, 24.9 to 30.3 tokens per second) |
| Two owners, `id % 4` and the one two on | 2x | 29% | 2.76 | 3.8ms |
| A share of the experts on a second owner | 1.25x / 1.5x / 1.75x | | | 2.2 / 4.6 / 6.3ms |

The way the second owner is chosen matters (the next owner gives 7.2ms, the one two on 3.8ms), so the placement has to be chosen with the simulation
or the measured use of the experts, not by habit.

## What it costs

- **Memory.** Each node holds up to twice the expert weights: about 4.8GB instead of 2.4GB resident in the split layout, plus the dense weights of a
  session peer. The pilot nodes (32GB, 8GiB for the owner's unit) have the room; an ordinary PC with 8 or 16GB may not, and the project's purpose
  is to pool memory. The partial form (a share of the experts replicated) trades speed for memory continuously; which experts to replicate is a
  question for the measured use of the experts, which a layer-by-layer count of the router's choice over more text would answer.
- **Loading.** The shard preload doubles (about 6s to 12s).
- **Staging.** The cloud jobs build `id % 4` shards; they would also deliver the second quarter. The advertisement and the session peer's check of
  an owner's inventory (`ad.experts` equals the experts of its shard) change; the byte-aware placement of ADR 0071 already places experts by count.
- **Sharing.** More users per owner: the balance helps each of them, and the same replicas let a layer avoid an owner that is busy for another user;
  this is not measured and belongs to the sharing work.

It also gives something the project wants regardless of speed: **every expert survives the loss of one owner**, which is the first step of the
failure recovery in the roadmap.

## How it would be tested

Unit: the assignment is optimal against brute force, deterministic, and falls back to the primary owner when the second is missing; every output is
bit-identical to the single-owner placement. Local and Linux: four processes with authored experts, replicated, against not replicated. Cloud: the mesh
of PERF-112 to PERF-114, one user, replicated against not replicated on the same nodes one after the other, logits compared, and the
layer-by-layer counters of PERF-114 to see the busiest owner move from 3.4 to about 2.1.

## Implemented

`MESH_LAB_REPLICAS` (job flag `replicas`): the conversion delivers, the coordinator keeps and each owner loads its own quarter of the experts and the
previous one (512 of the 1,024), and advertises them; a session peer accepts an owner that advertises its own quarter and nothing but the previous
quarter besides. For each layer `dispatch::assign` gives each of the router's experts to the owner that minimizes the most experts any one owner is asked for
(every assignment is tried, ties go to the primary owner; tested against brute force on 400 random layers), and `dispatch::execute_assigned` runs it with the
long-lived threads. `MESH_LAB_REPLICA_USE` (job flag `replica_use`, 0 to 100) is the share of experts whose second owner a session peer may use: with the
owners holding everything, one campaign measures 0% (today), 25%, 50%, 75% and 100% on the same nodes, and the statistics report the experts asked away from
their primary owner.

## Measured

[PERF-116](../benchmarks/expert-replicas.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one user, three repetitions at 0%, 25%, 50%, 75% and 100% of the experts usable on
their second owner, on the same nodes one after the other: 24.34, 26.32, 27.61, 28.89 and 29.38 tokens per second (41.1 to 34.0ms per token). Paired
against no replicas, +5.8%, +11.3%, +16.2% and **+18.2%** (6.4ms saved per token against 7.2 simulated; 2.2, 4.2 and 5.6ms against 2.2, 4.6 and 6.3).
The balance is the simulation's: the busiest owner has 2 of the 8 experts in 86.4% of the layers (86% simulated), 2.136 on average (2.14). The logits of
all 27 runs are those of the single-stream campaigns. Two users: +12.9% each, four: +9.6% (one repetition each). Cost: an owner holds 512 experts,
4.85GB resident instead of 2.4GB, loaded in 11s instead of 6s.

## Decision

Accepted. Holding every expert on two owners (`id % 4` and the next) is the exact lever for one user: +18% at twice the expert RAM, +5.8% to +16% at a
share of it, with the logits unchanged. The mechanism that is in the product is the session peer's: it uses every second owner an owner advertises
(`replica_use` defaults to all), so a mesh whose owners advertise a second quarter is faster with no other change. What is not in the product is
the owners' side: today only a laboratory flag (`MESH_LAB_REPLICAS`) makes an owner hold and advertise the previous quarter, with a laboratory staging
of the shards. The memory it costs is the owner's to accept, in full or as a share of the experts; a share needs the owner to hold a subset that every
session peer derives the same way (the pseudo-random subset of the test is that), which is measured here only as use of a fully held second quarter.
Next in this line: a placement of the second copies by the owner's memory budget (ADR 0071), and the failure recovery that two holders make possible.

With eight owners instead of four ([ADR 0083](0083-more-owners-for-one-user.md), [PERF-122](../benchmarks/ring-of-eight.md)) the same ring of second copies holds every expert twice in half the memory a node, and one user is 14% faster
than with four owners that hold twice as much.
