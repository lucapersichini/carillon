# ADR 0084: spread the experts over sixteen owners and measure whether one user gets faster still

Date: 2026-11-02. Status: **decided: the rule is met ([PERF-123](../benchmarks/ring-of-sixteen.md)); the decision rule below was written before the cloud run.** Laboratory only: the default stays four owners and no protocol changes.
Builds on [ADR 0083](0083-more-owners-for-one-user.md) (eight owners, every expert on two: 33.6 tokens per second, 1.14 times today's best of four owners).

## Why

ADR 0083 measured the expert phase of eight owners at 13.5 ms against the model's 13.6 ms, and the query, key and value rows and the head also got shorter (6.25 to 5.00 ms and 1.79 to 1.25 ms),
because each owner computes half the rows. The model of the expert phase (8 experts chosen uniformly out of 64 in each of 16 layers, the assignment of ADR 0078 that minimizes the busiest owner,
`16 x (0.115 + 0.31 x busiest) + 2.9` ms) gives for sixteen owners:

| Owners | Copies | Experts per node | Busiest owner holds | Expert phase |
|---:|---|---:|---:|---:|
| 8 | two, ring (measured, PERF-122) | 256 | 1.78 | 13.5 ms |
| 16 | one | 64 | 1.90 | 14.2 ms |
| 16 | two, ring | 128 | 1.14 | 10.4 ms |

So sixteen owners with the second copies would hold half the experts per node of the ring of eight (128, 1.21 GB) and be predicted 3.1 ms faster in the expert phase: a token from 29.9 to about 26.8 ms
(33.4 to about 37.3 tokens per second, +12%) if nothing else changes, and about 26 ms (+15%) if the query, key and value rows and the head shorten again by half of what they did from four to eight owners.
The cost the model does not count is more messages per layer (fifteen remote owners are asked for every layer) and a bigger fraction of each call that is fixed (0.115 ms), so the gain may be smaller;
and a sixteen-node stack is the whole vCPU quota (64) and twice the hourly price of the eight. The owner's priority is the speed of one user and his thesis is that the work should not need a big machine:
this run tells where the curve of "more small owners" bends.

## What is built (laboratory, the default is unchanged)

The Rust side already took the number of owners as a parameter up to the sixteen lanes the dispatcher has (ADR 0083); what was missing was the proof for sixteen and the cloud side:

- tests for sixteen owners: the vocabulary (1,088 rows in sixteen ranges of 68, standing for 50,304 in sixteen of 3,144) and the query, key and value rows (64 in sixteen of four) join to the whole matrices bit for bit, a failing owner fails the step,
  the fan of sixteen lanes gives what the call with new threads gives, the stacks of sixteen hold each matrix once in row order, the inventory of a ring of sixteen is the residue and the previous one and nothing else,
  and the dispatcher runs a layer's eight experts on eight of sixteen lanes and refuses a lane past the last;
- the job accepts 16 owners (staging, partition, mesh roles) and any of sixteen nodes for `init`, `stop_owner` and `cpu_watch`; the pilot accepts sixteen nodes for an inference campaign;
- **the template of the stack**: sixteen nodes with the script of the node in each did not fit stack template's 51,200-byte request (59,200 compact); the script now sits once in the launch template and the nodes
  carry only their number as a tag (33,247 bytes for sixteen). A node's number, which the script needs only to name the file of a interruptible interruption, is read from the metadata service (`InstanceMetadataTags`) when the interruption happens.
  This changes the template of every campaign (the script is the same, in another place); the tests check that every node still gets the script with the expiry fallback, that none carries its own, and the size on the real configuration.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` in the mesh, as in PERF-122 (four CPUs and four expert threads in each owner, the session peer asking all owners, 2,400 MiB of decoded payload per 256 experts). One conversion and one
delivery of the sixteen-owner layout, then three settings, the owners restarted between them:

1. **sixteen owners, every expert on two owners** (128 experts, 1.2 GB, in each node);
2. **sixteen owners, one copy of every expert** (64 experts, 0.6 GB, in each node);
3. setting 1 again (so that a drift of the nodes shows).

For each: one user, 8 generations of 32 tokens, three repetitions, repetition `r` on node `r` with prompt `r`. The references are the runs of earlier campaigns on the same node type:

- **eight owners, every expert on two** (PERF-122; the mean of its two runs, which agree within 0.7%): 33.61, 32.50 and 33.49 tokens per second on nodes 0, 1, 2; eight owners with one copy: 30.38, 29.43 and 30.48;
- four owners, every expert twice (today's best before the ring of eight): 29.44, 28.48 and 29.38; four owners with one copy: 24.34, 24.00 and 24.86.

The comparison is across campaigns, which repeated within 0.4% on these nodes (and 13% on the first ones, `r6i`).

## Decision rule (fixed before the run)

- **Exactness.** The logits of each prompt must equal those of the four-owner and eight-owner runs (same checkpoint, same dense weights, same prompts): the owner count must not change a single bit.
  If they differ, nothing below is a result and the change is a bug.
- **Setting 1 is called faster than the ring of eight** if its tokens per second (the mean of its two runs) over the mean of the two runs of the ring of eight of the same repetition are at least **1.05** on average,
  with no repetition below **1.00**. It uses half the experts per node and twice the nodes: the result is read as "one user is faster with more, smaller owners", not as a saving.
- If it is below 1.05 the idea of more owners is **closed here** with the numbers (the cost of doubling the nodes again is not worth less than 5%), whatever setting 2 does.
- **Setting 2** (64 experts per node) is reported against the ring of eight with one copy, the ring of eight and the four-owner runs; no threshold.
- Nothing here changes a default: an adopted configuration would still need the owner's decision and a placement of the second copies by the memory each peer has (ADR 0071), which the laboratory flag does not do.

## Limits fixed in advance

One CPU family, three repetitions, references from other campaigns (not paired), a third launch (the first stopped after the conversion because the supervisor read an answer of the staging job cut at the 24,000 characters remote-command service returns; the second stopped four seconds after the owners were started because the TLS trust pool pinned at most eight certificates, raised to sixteen; neither measured anything or left anything behind, and together they cost at most USD3.1); sixteen nodes are the whole vCPU quota, so nothing else can run and a capacity refusal of the cluster placement
group would end the launch (nothing is left behind; it is reported, not retried more than once and only if the cause was ours); the network, the number of messages per layer and the fraction of a call that is fixed grow
with the owners; no owner departs; the second copies are still the ring `id % n` and the previous residue, not a placement by memory; the model above is a model of the expert phase only.

## Result and decision

[PERF-123](../benchmarks/ring-of-sixteen.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, three repetitions of one user per setting. **All nine runs give the logits of the four-owner and eight-owner runs bit for bit.** The ring of sixteen with every expert
on two owners (128 experts, 1.21 GB, in each node) runs at 36.01, 35.40 and 36.37 tokens per second and, in its second run, 35.87, 35.19 and 36.52 (the two agree within 0.6%): **1.081 times** the ring of eight on the mean of its two runs (rule:
1.05 on average, worst repetition 1.069, none below 1.00). **The rule is met**: sixteen owners with the second copies are called faster than the ring of eight, with half its experts in each node and twice its nodes; they are
1.23 times four owners with every expert twice and 1.47 times four owners with one copy. Sixteen owners with one copy (64 experts, 0.6 GB a node) run at 32.80, 32.19 and 31.94: 1.07 times eight owners with one copy and 0.97 times the ring of
eight, which holds four times the experts in each node. The expert phase held what the model said about the busiest owner (1.16 experts of a layer against 1.14; 1.90 against 1.90 with one copy) and took 0.65 ms more than its time (11.05 against 10.4 ms);
a token went from 29.9 to 27.8 ms, not to the 26.8 predicted, because the query, key and value rows, asked from sixteen owners, got longer (5.00 to 5.94 ms) instead of shorter. The step is smaller than the one from four to eight (+8% against +14%).
Nothing changes by default: the owner count stays a laboratory parameter. The run found one bound that had to move (the TLS trust pool, eight pins to sixteen, `apps/mesh-peer/src/tls.rs`) and one that is left (an owner serves at most eight
different session peers per run). The next steps: the query, key and value rows asked from fewer owners than the experts are spread over (done in [ADR 0085](0085-query-key-value-rows-from-fewer-owners.md): 8 of the 16, +2.6%), the placement of the copies by the memory each peer has (ADR 0071) for any number of owners,
several users on the ring and the departure of an owner.
