# Several users on the ring: reading the same expert once for two users is worth under 3%; fewer bytes per token is the only lever that moves the numbers

2026-11-03, a local study (no model weights, no cloud, no credits). Not a PERF entry: nothing in it was measured on the nodes. It reads what the earlier campaigns measured about several users at once ([PERF-105](performance-index.md), PERF-108 to PERF-111), adds one measurement of the expert kernel on the laptop, and puts both into a small queue model
([`benchmarks/mesh-queue-sim.py`](../../benchmarks/mesh-queue-sim.py), results in [multi-user-local-study-results.json](multi-user-local-study-results.json)) to see, before building anything, which idea is worth a cloud campaign. The owner's aim: each user keeps the tokens per second of one user as users are added.

## What was already known

On four nodes (PERF-108, one user a node), the tokens per second of each user were 21.96, 17.43, 14.60 and 12.62 for one to four users (0.79, 0.66 and 0.57 of one user). It is not the cores of the node (PERF-109), not the helper threads (PERF-110, ADR 0074 rejected), not the users arriving together (PERF-111): an owner behaves as one server that all its users share, an expert call taking 0.31 ms of the node's memory bandwidth, busy 24% of the time with one user and 56% with four.
Eight sessions in lockstep (PERF-105) asked 38.5 distinct experts for 64 expert runs, so real routing repeats an expert a little more than uniform routing does. Nothing was measured on the ring of sixteen with more than one user.

## One measurement on the laptop: the second token is nearly free, the third is not

`split12-bench --expert-tokens` calls one expert (the real shape, authored weights, the split layout) with 1, 2, 4 and 8 tokens at once, from a bank that does not fit the caches. On an Intel i7-1355U (hybrid cores, noisy: two runs of nine and twenty-five rounds disagree by up to 40% on single cells), milliseconds a call:

| Tokens | 1 thread | 2 threads | 4 threads (two runs) |
|---:|---:|---:|---:|
| 1 | 1.26 | 0.91 | 0.82 / 0.60 |
| 2 | 1.94 | 1.03 | 0.58 / 0.62 |
| 4 | 3.74 | 2.59 | 1.14 / 1.18 |
| 8 | 7.65 | 3.96 | 2.22 / 3.17 |

What holds in every run is that **two tokens cost about what one costs, and from four on the cost grows in step with the tokens**: the kernel decodes a tile once for two tokens. The nodes are AMD and the curve there is not measured; PERF-105's dispatch (-35% at eight sessions) is consistent with it.

## A kernel that decodes a tile for four tokens at once: tested, no gain

The kernel takes two tokens per decode of a tile. `project_tokens` is already generic in the number of tokens, so a laboratory switch (`mesh_engine::bf16::set_token_group`, 2 by default) lets it take three or four, and a new test of the engine checks that every result is bit-identical to the tokens one by one for groups of 1 to 4, counts of 1 to 13 tokens, one, two and four threads, with and without weights outside the table (it passes).
The compiled loop is tight (eight accumulators in registers, the inputs as operands of the multiply-adds, no spills). Milliseconds a token, the three groups timed in the same process with the rounds interleaved, 21 rounds, same laptop:

| | tokens | group 2 | group 3 | group 4 |
|---|---:|---:|---:|---:|
| 16 experts (150 MB, from memory), 1 thread | 8 / 12 | 0.94 / 0.90 | 0.90 / 0.87 | 0.86 / 0.82 |
| 16 experts, 4 threads | 8 / 12 | 0.350 / 0.339 | 0.337 / 0.338 | 0.334 / 0.341 |
| 1 expert (from the cache), 1 thread | 8 / 12 | 0.351 / 0.333 | 0.338 / 0.328 | 0.338 / 0.332 |
| 1 expert, 4 threads | 8 / 12 | 0.177 / 0.178 | 0.178 / 0.173 | **0.303 / 0.301** |

A group of four is worth nothing within the noise (a pass over the same code differs by up to 15% between runs) and with four threads over a cached expert it is 70% slower. **Tested and not adopted; the switch and the test stay, for the nodes' CPU.**
The more useful reading is another: **an expert read from the cache costs 0.35 ms a token and thread (0.18 with four threads), one read from memory 0.9 (0.35)**, so on this laptop the kernel waits for the memory even when it has eight tokens to apply to each weight. Whether the same holds on the AMD nodes, where two tokens may well cost the same as one because their memory is faster, was measured on the nodes the same day: [PERF-136](expert-tokens-curve.md) (below).

## The queue model

Each user generates tokens one after the other: 16 layers, each the attention rows asked from the first eight owners, a stretch of local work, the eight chosen experts asked from the owners that hold them (one request per owner), more local work; then the head from every owner. An owner is one server, calls served in arrival order; routing is a power law whose exponent (0.5) is fitted to PERF-105's 15.0, 25.5 and 38.5 distinct experts for 2, 4 and 8 tokens (the model gives 14.7, 25.2, 39.2).
The free numbers (round trip, the owner's cost per request, the variation of a pass, a contention term for a pass that starts with others waiting, the local work a layer) are fitted to PERF-108; the part of a token on the user's own node growing by 2.3 ms for each extra user (measured, cause unknown) is carried as measured. Best fit: round trip 0.08 ms, 0.06 ms a request, variation 0.5, contention 0.2.

Against the four nodes the model gives 1.00, 0.88, 0.71 and 0.54 for one to four users, where 1.00, 0.79, 0.66 and 0.57 were measured: the right end, not the second user. For the ring of sixteen the local work is set so that one user makes the 47.7 tokens per second of PERF-134, with every expert on two owners and the attention rows from eight.

## What the model says about sixteen nodes (tokens per second of each user; in brackets, against one user)

| Policy of the owner | 1 user | 2 users | 4 users | 6 users | 8 users |
|---|---:|---:|---:|---:|---:|
| arrival order (now) | 47.3 | 40.8 (0.86) | 24.9 (0.53) | 15.3 (0.32) | 11.2 (0.24) |
| the same expert's queued calls in one pass, at the cost measured on the nodes (PERF-136) | 47.3 | 40.8 (0.86) | 25.1 (0.53) | 15.7 (0.33) | 11.1 (0.23) |
| the same at the cost the laptop suggested (two tokens for the price of one, then in step) | 47.3 | 40.8 (0.86) | 24.8 (0.52) | 15.5 (0.33) | 11.6 (0.24) |

With the node part growing as measured, arrival order gives 36.2 (0.77), 23.5 (0.50), 15.8 (0.33) and 11.3 (0.24) for 2, 4, 6 and 8 users, and the other two policies the same to within 3% (36.2, 23.5, 16.2 and 11.7 for the measured cost). **Grouping the reads of an expert across users, at the cost measured on the nodes, changes nothing the model can see up to eight users.** Calls for the same expert rarely meet in a queue, and when two do the pair costs one call instead of two (the arithmetic agrees:
with uniform routing, two users repeat an expert in 6% of the calls, four in 17%, eight in 34%).

### Fewer bytes per token

The one thing that moves the numbers is the time an owner takes to stream a call. Weights of about 3.5 bits instead of 16 would make it 4.6 times shorter (a factor 0.22) if the kernel keeps up with the memory; a kernel that decodes the low-bit weights at half the speed of the memory gives 0.5. The round trips and the local work (including the session peer's own matrices) are left as they are, which understates the gain.

| Streaming time of a call | 1 user | 2 users | 4 users | 8 users |
|---|---:|---:|---:|---:|
| as now (BF16) | 47.3 | 40.8 (0.86) | 24.9 (0.53) | 11.2 (0.24) |
| 0.5 | 66.0 (+40%) | 60.5 (0.92) | 40.1 (0.61) | 17.7 (0.27) |
| 0.22 | 84.7 (+79%) | 81.1 (0.96) | 61.7 (0.73) | 27.2 (0.32) |

Four users together make 100 tokens per second now, 160 with the factor 0.5 and 247 with 0.22.

## How far to believe it

- **One user's gain is stable, the several-user numbers are not.** A faster run of the same code with a narrower grid of free numbers gave 0.59 and 0.88 for four users at the factors 1.0 and 0.22, against 0.53 and 0.73 here: for four users the model is good to about ±0.1.
- **The calibration is one set of four points** from an older stack on four nodes; eight users is outside what it was checked against. The contention and the variation are fitted, not measured.
- **The model does not make the ring of sixteen more forgiving than the ring of four**, because one user is 2.2 times as fast there and so asks the owners for more each second. That is a result to test, not to rely on.
- **The factor 0.22 assumes a kernel that does not exist yet.** If decoding 3 bits costs more arithmetic than the 12-bit kernel does, the factor stays near 1.0 and the gain is nothing. The first thing to measure is that kernel, on a node.
- **A different quantity from quality:** whether 3 to 3.5 bits lose capacity of the model is not touched here; the published numbers for a 27B model (ISTA-DASLab GSQ-RCO) put 3.5 bits at no measurable loss, 3.0 bits at a small one and 2.5 bits at a loss on coding, and they are the authors' own.

## What this changes: nothing is dropped, everything is tested

Update, same day: the curve of an expert on the nodes was measured ([PERF-136](expert-tokens-curve.md)): the second token costs 26% of a call, not the laptop's half-and-half, and a group of four tokens a decode is 5% to 20% slower than a group of two, so the 'kernel that takes four tokens' policy of the first run of the model is refuted and the 'group' policy below uses the measured cost (the old assumption is kept as 'ideal'); the model's verdict on grouping did not change (0.53 for four users and 0.24 for eight, as for arrival order, to within the noise).

The model is a guide, not a verdict: it is fitted to a handful of points, and an idea that a model rates at under 3% is still an idea to try on the real thing (the owner's rule, 2026-11-03: the first ideas of this project were also rated out of reach by estimates, and were then measured). So:

1. **Reading the same expert once for several users** (a pass that takes every queued call for that expert) is built behind a laboratory switch in the owner (`MESH_LAB_EXPERT_COMBINE`, tested, bit-identical) and is tested as an arm of the cloud campaign. **A kernel that takes four tokens per decode** was built behind a switch and tested, on the laptop and then on the nodes ([PERF-136](expert-tokens-curve.md)): slower than two, not adopted. **The curve of an expert on the nodes** was measured: the second token costs 26% of a call.
2. **One cloud campaign of several users on the ring of sixteen**, with the prediction above written first (each user at 47 tokens per second alone, about 36 to 41 with two users, 24 with four, 11 with eight; the ring is the bottleneck from four users on), with arms: the owners as now, the owners grouping the same expert's calls, and the same with the faster kernel if it wins on the laptop.
3. **The cost of one more token in a pass** (a prompt of 1, 2, 4, 8 and 16 tokens with the profile on) in the same campaign, which tells whether verifying several guessed tokens together can pay in a model of experts; the prompt step suggests it does not, and that is also an estimate.
4. **Low-bit weights**, in two steps: the decode kernel on a node (does it keep up with the memory?) and then, on the cloud, a Qwen model of about 30 billion parameters in BF16 and in 3 to 3.5 bits, for what it loses and what it gains.

The routing counters per expert (real popularity of the experts) are added to the owners for that campaign, since the repository holds no such data.
