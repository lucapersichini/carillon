# Where the time of a Qwen3-30B-A3B token goes on sixteen nodes: 82 per cent of a decode step is three reads of BF16 words (experts 22.6 ms, output projection 18.1, attention rows 11.9 of 64.0); the session peer's other phases are 9.2 ms

2026-11-06, step 5b of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) (plan, prediction and rule written before the launch). Machine-readable summary: [qwen3-token-profile-results.json](qwen3-token-profile-results.json). Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16 weights, every expert on two owners (768 a node), glibc, a lease of 90 minutes; 53 minutes from launch (20:31 UTC) to verified cleanup (21:25). The speed is a measurement of one launch.

## What was run

The kit of step 5 with the profile of the 13 phases of a step (ADR 0087) in some rounds: two blocks of owners (block 1 the attention rows from eight owners and the output rows on the session peer, block 2 the attention rows from sixteen and the output rows from eight), each with 1 user profile off, 1 user profile on (twice), 8 users off, 8 users on; 8 generations of 32 tokens, the prompt of user k being k mod 3. 38 runs of the session peer.

## Result

- **The logits and the tokens equal those of [step 5](qwen3-30b-a3b-ring16.md), prompt by prompt, in all 38 runs.**
- **The profile costs nothing**: tokens a second with it on over off, 1.006 and 1.004 (block 1, one and eight users), 1.001 and 0.999 (block 2); the phases explain 99.2 to 99.5 per cent of a decode step.
- **A decode step of one user**, in milliseconds (node 0, the two profile-on runs):

| | Block 1 (output rows on the peer) | Block 2 (output rows from 8 owners) |
|---|---:|---:|
| the decode step | 64.0 | 62.3 |
| experts (asks and wait) | 22.6 | 22.2 |
| query, key and value rows | 11.9 | 14.4 |
| output projection | 18.1 | 13.9 |
| head | 1.7 | 1.8 |
| **the nine other phases** | **9.2** | **9.6** |
| of them: router / scores / observer / q-k norms and rotary | 3.75 / 2.71 / 0.67 / 0.58 | 4.09 / 2.67 / 0.65 / 0.57 |
| of them: post-attention norm / combination / input norm / argmax / embedding | 0.54 / 0.52 / 0.31 / 0.08 / 0.01 | 0.68 / 0.55 / 0.32 / 0.08 / 0.01 |
| the prompt step, a generation | 230.6 | 239.1 |

- **The prompt step explains the rest of step 5's token.** Step 5 reported 72.3 ms a token (block 1) and 68.4 (block 2) over a generation of 32 tokens, the prompt included. The decode step is 64.0 and 62.3; the prompt step of five tokens costs 231 and 239 ms a generation, 7.2 and 7.5 ms spread over the 32 tokens: 64.0 + 7.2 = 71.2 and 62.3 + 7.5 = 69.8, within 1.1 ms of the 72.3 and 68.4. The prompt step is mostly experts (110 ms), the output projection (63 ms, 3.5 times a decode step's although the matrix is read once for the five tokens) and the attention rows (28 to 37 ms).
- **Eight users**: a decode step of 134.0 (block 1) and 132.1 ms (block 2); the experts 55.2 and 54.3, the rows 35.5 and 26.0, the output projection 26.6 and 35.7 (from the owners in block 2), the head 3.2, the nine others 12.9 and 12.3 (router 6.9 and 6.0). Experts, rows and output rows are 80 and 94 per cent of the growth from one user.
- **Memory**: owners 5.18 to 5.36 GiB of anonymous memory, cgroup peak 9.99 GiB in block 1 (4.6 GiB of it page cache of the shard's files) and 5.40 in block 2; the session peer 4.28 GiB.

## Against the prediction

Held: the four large phases in their ranges (experts 22.6 and 22.2 against 24, 21 to 27; rows 11.9 and 14.4; output projection 18.1 and 13.9 against 19 and 13.6; head 1.7 and 1.8), the router among the largest of the others (3.75 and 4.09, in 3 to 6), the profile on at least 0.99 of off (1.006 to 0.999), the phases explaining at least 90 per cent (99.2 to 99.5), a decode step of eight users of 135 (125 to 150), at least 75 per cent of the growth from one user in the asks, the rows and the output rows, the logits of step 5.
Not held: **the nine other phases, 9.2 and 9.6 ms against 14.6 (11 to 18)**; the scores, 2.7 against 3 to 6, and the query/key norms with the rotary embedding, 0.6 against 1 to 3; the work of the session peer outside the asks at eight users, 12.9 and 12.3 against about 20 (16 to 25), and its growth in block 2, 28 per cent against 35 to 55 (block 1 40); the owners' cgroup peak (9.99 GiB in block 1). The 8 to 11 ms that step 5b set out to find in the session peer were mostly the prompt step, which the token of step 5 includes and the arithmetic had not counted.

## What the rule decides

*Candidates of 0.7 ms or more a decode step beyond the four large phases:* the router (3.75 to 4.09 ms, 6.0 to 6.9 at eight users) and the scores against the cache (2.7 to 3.1). Neither is a cheap gain: PERF-149's router, 0.51 ms for 16 layers of 64 rows, scales by 6 (3 times the layers, twice the rows) to 3.1 ms, so Qwen3's is already on the exact vector path (ADR 0088); the scores scale to 4.7 and are 2.7. The prompt step (231 ms a generation, 11 per cent of the token) is a candidate of its own: its output projection takes 63 ms for five tokens, about 45 more than a decode step's pass over the matrix (a lower bound of what the five tokens need if the read dominates; not tested).
**The step is bound by the bytes it reads.** The experts, the output projection and the attention rows are 52.6 of 64.0 ms (82 per cent, 81 in block 2) and all three read BF16 words: 805 MB of output matrix a token at 44 GB/s is the 18.1 ms. Step 6 of the ADR, the 4/5 copy of the experts, is where the largest part sits: if the asks fall as OLMoE's did from PERF-125 to PERF-149 (10.8 to 6.2 ms, a factor 0.57) the experts go from 22.6 to about 13 ms (and the prompt's 110 ms to about 47) and a token from 71.2 to about 60, 16.7 tokens a second instead of 14.0 (my estimate, not a prediction, and without the quality cost, which is what step 6 measures).

## Limits

One ring, one launch, the BF16 weights, users 1 and 8 only; the profile counts the session peer of the nodes that run users and **not the owners, so how much of the 22.6 ms of asks is network, the owners' reading of 9.4 MB experts or the wait for the slowest owner of a layer is not seen** (it needs code on the owners that does not exist); the figures of a decode step average the 31 steps after the first token; nothing is scored. 53 minutes from launch to verified cleanup; about USD5.3 by the kit's count (compute, disks and endpoints plus USD0.50), not an invoice.
