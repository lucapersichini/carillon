# Where do the 21.9ms of the expert phase of a token go?

2026-11-01, twenty-fourth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-114](performance-index.md). After [PERF-113](expert-handoff.md) the expert phase (the time the session peer waits for the owners to
compute the experts the router chose: sending the vector, the owners reading their experts, the answers, the wait for the last one) is 54%
of a token of 40.2ms. PERF-113 split it as the slowest owner's 14.2ms and 7.7ms of something else. This campaign counts the phase layer by
layer to say what it really is. Machine-readable summary: [dispatch-layers-results.json](dispatch-layers-results.json); raw files stay in
ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE in one shard of 256 experts per node, persistent TLS, split layout,
kit revision `c04bc91`, every setting at its default (the rows and the experts handed to the owners with long-lived threads). One user at
a time, three times round the four nodes: 12 runs of 8 generations of 32 tokens, 3,072 generated tokens, 55,296 layer dispatches (18
per generated token: 16 layers, and the 4 to 6 rows of the prompt are dispatched too). For every dispatch the session peer counts how many
experts each owner was asked for, how long each owner's call took as the session peer saw it, and how long the slowest owner took. The
first launch stopped in the download of the model (a timeout of the cloud function) before any round, with no data; its resources were
verified deleted, and the campaign was run again.

## Result 1: there is no waiting beyond the busiest owner

A layer takes 1.216ms; the slowest owner's call of that layer takes 1.195ms. **What lies outside the slowest owner of each layer is
0.022ms per layer, 0.39ms per token:** sending, thread hand-off and the join together cost almost nothing. The logits of all 12 runs
equal those of the single-stream campaigns.

This **corrects a reading of PERF-113**, which put the slowest owner at 14.2ms per token and called the other 7.7ms "the dispatch of a layer
waits for the slowest owner of that layer, plus the round trips and the join". The 14.2ms was the largest per-owner total over a whole
token; the dispatch waits for the busiest owner of *each layer*, and that owner changes from layer to layer, so the sum over layers of the
busiest is larger (21.5ms). The 7.7ms was that, not the cost of the hand-off.

## Result 2: the choice never falls evenly

The most experts any one owner was asked for in a layer (the router chooses 8; an even split would be 2 each):

| Experts of the busiest owner | Layers |
|---:|---:|
| 2 | 5.1% |
| 3 | 57.5% |
| 4 | 29.6% |
| 5 | 7.3% |
| 6 | 0.6% |

The mean is 3.41, and the busiest owner never has fewer than 2. This is what a uniform choice gives: a simulation of 8 of the 64 experts of
a layer chosen uniformly, spread by `id % 4`, gives 4.8%, 55.6%, 31.8%, 6.8% and 0.9% (mean 3.435). So the choice of the router falls on the
four owners about as it would if it were random, and the simulation can be used to ask what another placement would give.

## Result 3: the cost of a call is the experts in it, not the call

The time of an owner's call against the number of experts it carries (mean over 55,296 layers, as the session peer sees it):

| Experts in the call | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Calls | 58,032 | 76,440 | 47,928 | 16,440 | 4,008 | 312 |
| Milliseconds | 0.430 | 0.729 | 1.045 | 1.359 | 1.678 | 1.963 |

It is a straight line: **0.115ms per call plus 0.310ms per expert** (an expert of about 9.5MB streamed at about 31GB/s, the figure PERF-111
found for the service time of an owner; here it is seen again from the other side). A layer therefore costs about 0.115 + 3.41 x 0.31 =
1.17ms, and a token (18 dispatches) of the 21.9ms of the phase:

| Part | Milliseconds per token | Share |
|---|---:|---:|
| Reading the experts of the busiest owner (3.41 x 0.31 x 18) | 19.0 | 87% |
| The fixed cost of a call (0.115 x 18) | 2.1 | 9% |
| The rest (the owners differing from the line, the hand-off, the join) | 0.8 | 4% |

## Result 4: what a better balance would give (derived)

Reading is what the phase costs, and the busiest owner decides it. Taken from the line above, if no owner ever had more than 3 experts the phase
would save 2.6ms per token, and if every layer were split evenly (2, 2, 2, 2) 7.9ms. Which placement gets there is a simulation (a uniform
choice of 8 of 64 experts, the best assignment of each layer to the owners that hold its experts; it reproduces the measured distribution
of Result 2):

| Each expert held by | Expert RAM per node | Layers with the busiest owner at 2 | Mean busiest owner | Saves per token | Token |
|---|---:|---:|---:|---:|---:|
| One owner (today) | 1x | 5% | 3.44 | - | 40.2ms, 24.9 tok/s |
| Two owners: `id % 4` and the next | 2x | 86% | 2.14 | 7.2ms | 33.0ms, 30.3 tok/s |
| Two owners: `id % 4` and the one two on | 2x | 29% | 2.76 | 3.8ms | 36.4ms, 27.5 tok/s |
| All four owners | 4x | 100% | 2.00 | 8.0ms | 32.2ms, 31.1 tok/s |

and replicating only a share of the experts (the others stay on one owner) gives, at 1.25x, 1.5x, 1.75x and 2x the expert RAM, 2.2, 4.6, 6.3
and 7.2ms (26.3, 28.1, 29.5 and 30.3 tokens per second). The choice of the assignment is made by the session peer per layer, between the
owners that hold the chosen experts; an expert gives the same bits on any owner, so the logits would not change.

## What this means

- **The expert phase is 87% reading experts by the busiest owner.** Persistent threads (PERF-113) took most of what the hand-off could
  give: what is left of it and of the fixed cost of a call is about 2.5ms per token, and cutting it needs fewer round trips, not faster ones.
- **The one big lever that keeps the result bit-identical is balance:** each expert on a second owner would save about 7ms of 40 (+22%) at twice the
  expert RAM; a quarter or half of the experts replicated gives 2 to 4.6ms. It is [ADR 0078](../adr/0078-experts-on-two-owners.md).
- **Reading fewer bytes** is the other lever and is not exact: [ADR 0077](../adr/0077-activation-census-of-the-experts.md) measures how much
  of an expert could be left out.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts (one per node) of 32 tokens, the same text generated eight
times (a generation is the same every time), so the choice of the router is sampled over 3 x 36 positions x 16 layers. Everything about
other placements comes from a simulation of a uniform choice, which matches the measured distribution under the placement of today; the real
choice of the router for other text may differ, and a placement that follows the real choice (some experts used more than others) was not
measured. The line of Result 3 is fitted to calls of one to six experts with one user; with several users the owners are also busy for
the others. Laboratory owners. No Windows end-to-end run. 29.4 minutes from launch to verified cleanup (compute upper bound about USD0.60);
the free-credits ceiling was checked before launch (USD123.66 remaining, spend not yet posted estimated at USD37.53, campaign at most
USD5.01); the first launch ran about 27 minutes (about USD0.55); billing is not final and this is not an invoice. Cleanup verified: no
instance, no volume, no stack, temporary role deleted.
