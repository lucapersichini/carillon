# The attention copy and the experts' copy together make a Qwen3 user 1.26 times faster (1.38 with four threads, 19.6 tokens a second) and eight users 1.85 times, for a cost of +0.039 nats that is over the rule; each copy alone keeps the model

2026-11-07, step 7 of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) (plan, prediction and rule written before the launch). Machine-readable summary: [qwen3-final-copies-results.json](qwen3-final-copies-results.json). Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16 weights delivered once (every expert on two owners, 768 a node), the defaults of ADR 0095, glibc, a lease of 80 minutes; **62 minutes from launch (09:59 UTC) to verified cleanup (11:02)**, about USD6.1 by the kit's count. The speed and the quality are measurements of one launch.

## What was run

Four blocks of owners restarted from the BF16 weights, in the order **E** (exact experts, exact attention matrices), **CD** (experts as the `4/5` copy, the session peer's four attention matrices as `4,4,5,5` copies computed on the peer), **D** (exact experts, the attention copy alone), **C** (the experts' copy alone). Every block first **scored the text of PERF-118** on the session peer of node 0 (40 chunks of 64 tokens, the first 8 the prompt, 2,240 positions), then ran 1 and 8 users on nodes 0 to U-1 (8 generations of 32 tokens, the prompt of user k being k mod 3); CD had two more rounds of 1 user: the profile of the 13 phases on, and the peer's dense kernel on four threads. 14 jobs, 37 runs of the session peer, no job failed, no step was skipped by the launcher's lease guard.

## Result

**Speed**, tokens a second of each user (a token is the window over the 256 generated, the prompt step included):

| | E exact | C experts | D attention | CD both | CD, 4 threads |
|---|---:|---:|---:|---:|---:|
| 1 user | 14.26 (70.1 ms) | 15.64 (64.0) | 16.03 (62.4) | **17.98** (55.6) | **19.63** (51.0) |
| over E | 1 | 1.096 | **1.124** | **1.261** | **1.376** |
| decode step, 1 user | 64.9 ms | 59.3 | 56.6 | 50.5 | 46.8 |
| 8 users, each | 6.82 (146.6 ms) | 8.61 (116.1) | 9.22 (108.4) | **12.59** (79.4) | |
| over E | 1 | 1.263 | **1.352** | **1.846** | |
| 8 users together | 54.6 | 68.9 | 73.8 | **100.7** | |
| decode step, 8 users | 136.6 ms | 109.1 | 98.7 | 72.2 | |

The logits of E equal step 5's and C's equal step 6's, prompt by prompt (no fault). D and CD give other logits, as approximations should. **C is within 1.2 per cent of step 6's 15.83** (no drift between the launches). The 8-user rounds have a spread between users of 2 to 3 per cent (CD 12.25 to 12.89).

**Quality**, the paired cost against E over the same 2,240 positions (nats; the 95% interval is over the 40 chunks), and the rule of ADR 0097 (at most +0.03 and the upper end below +0.05):

| | Cost against E | 95% interval | Perplexity over E | Same top choice as E | Keeps the model |
|---|---:|---|---:|---:|---|
| C experts 4/5 | **+0.0096** | -0.0021 to +0.0214 | 1.010 | 90.1% | **yes** |
| D attention 4,4,5,5 | **+0.0232** | +0.0105 to +0.0359 | 1.023 | 90.3% | **yes** |
| CD both | **+0.0394** | +0.0241 to +0.0547 | 1.040 | 87.5% | **no** (over +0.03, upper end over +0.05) |

The attention copy on top of the experts' copy costs +0.0298 (+0.0193 to +0.0403); the experts' copy on top of the attention copy +0.0163 (+0.0054 to +0.0271); the two alone add to +0.0328, the two together cost +0.0394, a little more than the sum. The exact model scores **5.913 nats** a position on this text (perplexity 370; OLMoE's exact run, 5.682 and 293), 19.5 per cent of its top choices being the text's next token; the copies' own agreement with the text is the same within the noise (C 19.8, D 19.2, CD 19.6).
**The absolute cost is not 2.1 as the plan said: that was my error. The same text costs OLMoE 5.682 nats (PERF-142, where the plain 4/5 copy cost +0.0027)**; the text is terse project jargon whose lines were joined without a separator (the first token of a line costs 12 to 17 nats in the chunks I read), and I checked that the model is not at fault: the top choices are fluent (` to`, ` model`, `LS`, `1`), the best alignment of the model's choice to the text is the intended one (19.5 per cent against 0.5 to 2 for a shift of one or two), and a generation is coherent. The paired costs are the measure; they do not depend on the absolute level.

**The profile of CD at one user** (decode step 51.37 ms, 99.5 per cent explained; the profile costs 1.3 per cent), against step 6's profile of C (58.67):

| Phase (ms a decode step) | C, step 6 | CD, now |
|---|---:|---:|
| experts | 16.38 | 16.64 |
| output matrix | 18.99 | **9.88** |
| rows q, k, v | 11.94 | 13.22 (computed on the peer, not asked) |
| route | 3.81 | 4.27 |
| attention | 2.71 | 2.67 |
| head | 1.70 | 1.70 |
| the other seven | 2.7 | 2.7 |
| **decode step** | **58.67** | **51.37** |

The rows and the output matrix, 30.9 ms before, are 23.1 now (predicted 22, 19 to 26): **the output matrix halved, the rows did not get faster** (13.2 ms of local arithmetic on two threads against 11.9 of asking eight owners). The prompt step of a generation 210.5 ms (202). With four threads the decode step is 46.8 ms and a token 51.0 against 55.6 (predicted 50.5).

**The owners and the peer.** The owners of C and CD hold 2.2397 GB of copies, 2.34 to 2.65 GiB of anonymous memory (E and D 5.18 to 5.34), cgroup peak 2.7 GiB. **The session peer of D and CD peaks at 3.47 GiB** (4.28 for E and C; predicted 3.5), its dense initialization, which converts 48 layers, **8.1 seconds** (6.1; predicted 20, 8 to 40). A score took 130 to 164 seconds (E 164, D 145, C 149, CD 130): the copy is not slower on a prompt of 8 tokens.

## Against the prediction and the rule

| | Predicted | Measured |
|---|---|---|
| D, CD at 1 user | 16.2 (15.4 to 17.1), 18.2 (17.2 to 19.2) | 16.03, 17.98 |
| CD, 4 threads | 19.8 (18.5 to 20.8); reaches 20: 40% | 19.63; **does not reach 20** (1.0 ms a token short) |
| D, CD at 8 users | 7.1 (6.5 to 7.7), 8.9 (8.0 to 9.6) | **9.22, 12.59 (both above the range by 30 and 41 per cent)** |
| CD profile, decode step | 49.9 (46.9 to 53.0) | 51.37 |
| Quality C, D, CD | +0.012, +0.015, +0.030; keeps 65, 55, 35% | +0.0096, +0.0232, +0.0394; yes, yes, **no** |
| Same top choice as E | 93, 92, 89% | 90.1, 90.3, 87.5% (a little lower) |
| Peer memory, dense initialization | 3.5 GiB, 20 s | 3.47 GiB, 8.1 s |
| The run | 74 minutes (68 to 80), USD7.3 | 62 minutes, about USD6.1 |

**By the rule.** No hash differs. *Quality:* C and D keep the model, **CD does not**; the candidate for the owner is D or C, not the product, and the cost of CD is written down (+0.039 nats, perplexity 1.04 times the exact one, the top choice changed in 12.5 per cent of the positions). *Speed:* D over E 1.124 at one user (rule 1.10) and CD over E 1.261 (rule 1.25) are met, **20 tokens a second at one user is not reached** (19.63 with four threads), and the attention copy is **not** slower at eight users (D over E 1.352, CD over C 1.462).

**What I did not predict: eight users.** I expected the attention copy to compete with the owner on the peer's node and gain little; it gained the most (CD 1.85 times E, 100.7 tokens a second together against 54.6). My reading, not measured: at eight users the owners are the limit (E's decode step is 136.6 ms against 64.9 at one user) and the asks of the rows and the output rows were a large part of their work; the peers computing them on their own cores takes that work away. A profile at eight users, or the owners' CPU a round, would say.

## Limits

One ring, one launch, one mix of the attention copy (`4,4,5,5`) and the plain fit of the experts, 1 and 8 users, one text of 2,240 positions of terse project jargon (code, other languages and long contexts are not scored; a cost in nats on one text is not a score on a benchmark), prompts of 4 to 6 tokens for the speed (the attention copy reads a token at a time: a long prompt was not timed; the scored chunks have a prompt of 8), the four-thread round at one user only and once, the copies built at start and not shipped. Not an invoice: about USD6.1 by the kit's count; cloud shows the balance a day or two later.
