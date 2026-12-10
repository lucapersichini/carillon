# ADR 0083: spread the experts over more owners and measure whether one user gets faster at the same memory per node

Date: 2026-11-02. Status: **decided: the rule is met ([PERF-122](../benchmarks/ring-of-eight.md)); the decision rule below was written before the cloud run.** Laboratory only: the default stays four owners and no protocol changes.
Builds on [ADR 0078](0078-experts-on-two-owners.md) (every expert on two owners) and [PERF-114](../benchmarks/dispatch-layers.md) (the expert phase is the wait for the busiest owner of each layer).

## Why

A layer sends 8 of its 64 experts to the owners, and the layer cannot end before the busiest owner does. With four owners and one copy of each expert the busiest holds 3.4 of the 8
on average, with every expert on two owners 2.1 ([PERF-116](../benchmarks/expert-replicas.md)); a call costs 0.115 ms plus 0.31 ms for each expert in it ([PERF-114](../benchmarks/dispatch-layers.md)).
More owners spread the same 8 experts thinner and each node holds fewer experts. A model of the expert phase (8 experts chosen uniformly out of 64 in each of 16 layers, the assignment of ADR 0078
that minimizes the busiest owner, `16 x (0.115 + 0.31 x busiest) + 2.9` ms; 20,000 layers per row) reproduces the four-owner measurements (21.7 against the measured 21.9 ms with one copy, 15.3 against 15.7 with every
expert twice) and says:

| Owners | Copies | Experts per node | Busiest owner holds | Expert phase |
|---:|---|---:|---:|---:|
| 4 | one | 256 | 3.43 | 21.7 ms |
| 4 | two (today's best) | 512 | 2.14 | 15.3 ms |
| 8 | one | 128 | 2.46 | 16.9 ms |
| 8 | two, ring | 256 | 1.78 | 13.6 ms |
| 16 | one | 64 | 1.90 | 14.2 ms |
| 16 | two, ring | 128 | 1.14 | 10.4 ms |

So eight owners with the second copies hold the same 256 experts per node as four owners with one copy and are predicted 8.1 ms faster in the expert phase (a token from 41.1 to about 33 ms, 24.3 to about 30 tokens
per second, +23%), and against today's best (which keeps twice the experts in each node) 1.7 ms faster (+5%). Eight owners with one copy keep half the experts per node and are predicted 4.8 ms
faster than four with one copy (+13%). The model counts the expert phase only; the cost it does not count is more messages per layer (the query, key and value rows, the head and the experts are asked from eight owners).
The owner's priority is the speed of one user and his thesis is that the work should not need a big machine: eight small owners that beat four at the same memory would be a step in both directions.

## What is built (laboratory, the default is unchanged)

The number of owners becomes a parameter of the mesh instead of the constant four: the owner takes it with its shard number (`resident-expert-peer ... SHARD SHARDS ...`, `id % SHARDS` and with replicas the
previous residue too), the session peer reads it from the list of owners it is given (4, 8 or 16), the dispatcher assigns each expert to the owner that holds it with the fewest experts on the busiest
owner (the rule of ADR 0078, over more owners), the query, key and value rows are asked in equal ranges of `2048 / owners` rows, the head in `50304 / owners` rows, the conversion writes the shards, the head
ranges and the delivery for the owner count, and the pilot accepts eight nodes for an inference campaign. With four owners every path computes what it computed, to the bit; the old calls and tests stay.

## The run

Eight non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` in the mesh, as in [PERF-121](../benchmarks/neuron-selection.md) and PERF-116 (four CPUs and four expert threads in each owner, the session peer asking all owners, 2,400 MiB of
decoded payload per 256 experts). One conversion and one delivery of the eight-owner layout, then two settings, the owners restarted between them:

1. **eight owners, every expert on two owners** (256 experts, 2.4 GB, in each node);
2. **eight owners, one copy of every expert** (128 experts, 1.2 GB, in each node).

For each: one user, 8 generations of 32 tokens, three repetitions, repetition `r` on node `r` with prompt `r`, the repetitions of the four-owner runs of earlier campaigns on the same node type:

- **four owners, one copy** (PERF-116 at 0% of the second owners, 256 experts per node): 24.34, 24.00 and 24.86 tokens per second on nodes 0, 1, 2;
- **four owners, every expert twice** (today's best, 512 experts per node): 29.53, 28.35 and 29.38 in PERF-116 (100%), 29.41, 28.44 and 29.31 and 29.47, 28.53 and 29.45 in the two exact runs of PERF-121,
  which agree within 0.4% a day apart.

The comparison is across campaigns, which earlier showed 13% differences on the first nodes (`r6i`) but repeated within 0.4% on these.

## Decision rule (fixed before the run)

- **Exactness.** The logits of each prompt must equal those of the four-owner runs (PERF-121's exact runs: same checkpoint, same dense weights, same prompts): the owner count must not change a single bit.
  If they differ, nothing below is a result and the change is a bug.
- **Setting 1 is adopted as the better use of the same memory** if its tokens per second over the four-owner one-copy run of the same repetition are at least **1.10** on average, with no repetition below **1.00**.
- **Setting 1 is called faster than today's best** only if its speed over the mean of the four-owner exact runs of the same repetition is at least **1.05** on average with no repetition below **1.00**.
  This one is reported even if the first is not met, and it does not decide the first.
- **Setting 2** (half the experts per node) is reported against the four-owner one-copy run and against today's best; no threshold.
- If setting 1 is below 1.10 over the one-copy run the idea is closed with the numbers, whatever setting 2 does. Nothing here changes a default: an adopted configuration would still need the owner's decision and a
  placement of the second copies by memory budget (ADR 0071), which the laboratory flag does not do.

## Limits fixed in advance

One CPU family, three repetitions, one launch, references from other campaigns (not paired); the nodes are eight, so the network and the number of messages per layer grow with them; the query, key and value rows and
the head are split in more and smaller ranges; no owner departs; sixteen owners are not run; the model above is a model of the expert phase only.

## Result and decision

[PERF-122](../benchmarks/ring-of-eight.md), eight `4 vCPU / 32 GiB (AMD EPYC 9R14)`, three repetitions of one user per setting. **All nine runs give the logits of the four-owner runs bit for bit.** The ring of eight with every expert on two owners (256
experts, 2.42 GB, in each node) runs at 33.61, 32.50 and 33.49 tokens per second (the mean of its two runs, which agree within 0.7%): **1.361 times** four owners with one copy at the same memory per node (rule: 1.10, worst repetition
1.347) and **1.141 times** today's best, four owners with every expert twice at twice the experts a node (rule: 1.05, worst repetition 1.140). **Both limits are met**: the ring is adopted as the better use of the same memory and
called faster than today's best. Eight owners with one copy (128 experts a node) are 1.23 times four owners with one copy and 1.03 times today's best. The expert phase matched the model to the tenth of a millisecond (13.5 against 13.6 ms); the
query, key and value rows and the head got shorter too, which the model did not count, so the gain is bigger than predicted (+36% and +14% against +23% and +5%). Nothing changes by default: the owner count is a laboratory parameter, and the
next steps are the placement of the copies by the memory each peer has (ADR 0071) for any number of owners, sixteen owners (predicted 10.4 ms of expert phase; run in [ADR 0084](0084-sixteen-owners-for-one-user.md): 11.05 ms and one user 8% faster still), several users on the ring and the departure of an owner.
