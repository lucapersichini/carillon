# Do long-lived threads make the expert hand-off faster for one user?

2026-11-01, twenty-third campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-113](performance-index.md). [PERF-112](attention-rows.md) found that starting three threads for every layer to ask the owners
for the query, key and value rows costs 0.093ms per layer, 1.4ms per token, and that long-lived threads remove it. The expert
hand-off of the same session peer starts three threads for every layer too, and it is the biggest part of a token (23.2ms of 41.8ms).
[ADR 0076](../adr/0076-long-lived-threads-for-the-expert-hand-off.md) gives it the same long-lived threads. This campaign measures
it against threads started for every layer, on the same nodes.
Machine-readable summary: [expert-handoff-results.json](expert-handoff-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE in one shard of 256 experts per node, persistent TLS, split layout,
kit revision `1e316e6`; the mesh of PERF-108 to PERF-112 (an owner and at most one session peer on every node, eight connection
threads per owner), with the query, key and value rows asked from the owners as ADR 0075 made the default. Two settings ran one after
the other on the same nodes, the order alternating with the repetition:

- `fan`: the experts of a layer handed to the owners with three long-lived threads, the calling thread running lane 0 itself (the default);
- `spawn`: the same with threads started for every layer, as before (a laboratory control, `MESH_LAB_EXPERT_SPAWN`).

One user was run six times (on nodes 0, 1, 2, 3, 0 and 1); two and four users once each. Each run is 8 generations of 32 tokens.
16 rounds, 24 user runs, every node watched during each round as in PERF-109.

## Result 1: the output does not change

All 24 user runs have the 32 logit hashes of the same prompt in the single-stream campaigns, in both settings, and the two settings
give the same hashes for the same prompt. No owner reported a failed session.

## Result 2: one user is 4.6% faster

Median over six repetitions (range in brackets):

| Setting | Tokens per second | Milliseconds per token | Expert dispatch | Asking for the rows | Head |
|---|---:|---:|---:|---:|---:|
| `spawn` (before) | 23.83 (23.01-24.15) | 42.0 (41.4-43.5) | 23.56ms | 6.24ms | 2.59ms |
| `fan` (default) | **24.85** (24.13-25.18) | **40.2** (39.7-41.4) | 21.82ms | 6.15ms | 2.63ms |

Paired by repetition (the two runs of a repetition are on the same nodes one after the other): `fan` over `spawn` is 1.046
(1.042-1.051, every one of the six pairs). The hand-off saves 1.85ms per token (1.67-2.09), 1.75ms of it in the dispatch: 0.109ms per
layer, a little more than the 0.093ms PERF-112 measured for the rows, and more than the 1.4ms per token that the ADR estimated. The
rest of the token takes the same time in both settings (the rows 6.2ms, the head 2.6ms, the slowest owner's own time per token
14.2ms in both). The median step is 36.4ms instead of 38.1. The session peer keeps 0.77 CPUs busy instead of 0.81, each owner on a
node with a user 1.04 instead of 0.96. The `spawn` setting here, 23.83 tokens per second, is what PERF-112 measured with the rows
asked from the owners (23.93) on another launch of the same nodes, so the figures of the two campaigns can be set side by side:
since before the rows were asked from the owners (21.86 tokens per second and 45.7ms per token in PERF-112) the speed of one user has
risen **13.7%**, to 24.85 tokens per second and 40.2ms per token (a comparison across launches, but the common baseline repeats within
0.4%).

## Result 3: the same direction with several users (indicative)

One repetition each, so inside the spread of the runs:

| Users | `spawn` | `fan` | `fan` over `spawn` | Saved per token |
|---:|---:|---:|---:|---:|
| 2 | 18.25 | 18.71 | 1.025 | 1.36ms |
| 4 | 12.57 | 12.87 | 1.026 | 2.01ms |

(tokens per second of each user). The saving does not shrink with sharing, but it is a small share of a token that is slower, and
the speed of each user still divides as PERF-111 explained: the owners are one shared server per node.

## What this means

- **The long-lived threads are adopted as the default of the session peer of the mesh** (`resident-user`): +4.6% in six of six
  pairs with identical logits. The lab control `MESH_LAB_EXPERT_SPAWN=1` keeps the old way. The other examples are unchanged.
- **What is left in a token of 40.2ms:** expert dispatch 21.8ms (54%); the rows 6.2ms; the head 2.6ms; and about 9.6ms of everything else (the
  output projection, 3.5ms of it, the norms, the router and the prompt, which these per-token figures include as in the earlier reports).
  *Correction by [PERF-114](dispatch-layers.md):* this report first said that 14.2ms of the dispatch was the slowest owner and 7.7ms the wait,
  the round trips and the join. The 14.2ms was the largest per-owner total over a token, not the sum over layers of the busiest owner of each
  layer; counted layer by layer the busiest owner is 21.5ms of the 21.9ms, and the hand-off and the join together are 0.4ms.
- **Next lever for one user:** the experts of a layer spread evenly over the owners. The busiest owner of a layer holds 3.4 of the 8 chosen
  experts on average and each takes 0.31ms to stream; with each expert on two owners the choice could be balanced to about 2.1 (PERF-114
  and [ADR 0078](../adr/0078-experts-on-two-owners.md): simulated 7.2ms per token, not measured; it doubles the expert RAM per node, about
  4.8GB instead of 2.4GB).

## Limits

One campaign, four nodes of one AMD type in one region on Linux; three prompts, one per node, of 32 tokens. Six repetitions for one
user, one for two and four users. The cross-campaign figure (+13.7% since before the rows were asked from the owners) relies on a
baseline that repeats within 0.4% between two launches, not on one launch. The owners are a laboratory loop (the product node
still serves one connection at a time). No Windows end-to-end run. The campaign ran 35.4 minutes from launch to verified cleanup
(compute upper bound about USD0.72); the free-credits ceiling was checked before launch (USD126.12 remaining, spend not yet posted
estimated at USD36.32, campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup verified: no instance,
no volume, no stack, temporary role deleted.
