# The 4/5 copy of Qwen3-30B-A3B's experts makes a user 1.107 times faster at one user and 1.252 at eight, an owner needs 2.4 GiB instead of 5.3; its quality was not measured (both scores were lost to a fault of mine)

2026-11-06, step 6 of [ADR 0098](../adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) (plan, prediction and rule written before the launch). Machine-readable summary: [qwen3-copy-speed-results.json](qwen3-copy-speed-results.json). Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the exact BF16 weights delivered once (every expert on two owners, 768 a node), the defaults of ADR 0095, glibc, a lease of 90 minutes; 52 minutes from launch (22:03 UTC) to verified cleanup (22:55). The speed is a measurement of one launch.

## What was run

Four blocks of owners restarted between them, in the order **E** (exact experts), **C** (the `4/5` copy, plain fit, built at start from the BF16 words and the only form of the expert; the default plan `one-row+2wakes`), **C**, **E**; in each, 1 user and 8 users on nodes 0 to U-1 (8 generations of 32 tokens, the prompt of user k being k mod 3); the first C block had one more round of 1 user with the profile of the 13 phases of a step on. Nine rounds of users, 37 runs of the session peer. **The two scores of the text of PERF-118 (the exact experts and the copy, the quality half of the plan) did not run:** the launcher called the scoring job with a wait of 1,500 seconds and a limit of 1,200, its helper refuses a wait above its limit (`job bounds`) and the dry run does not exercise that helper. It is my fault; it cost no money by itself (the other rounds went on) and it lost the half of the launch that the owner's rule is about.

## Result

- **The logits of the E blocks equal step 5's, prompt by prompt, in every run; the two C blocks have the same logits as each other** (the copy is deterministic across restarts); the copy's logits are not the exact ones, as an approximation should not be.
- **Speed**, tokens a second of each user (the two sweeps agree within 0.5 per cent: no drift):

| | Exact (E, E) | Copy (C, C) | Copy over exact | Predicted |
|---|---:|---:|---:|---:|
| 1 user | 14.30 (14.33, 14.27) | **15.83** (15.79, 15.86) | **1.107** | 1.12 (1.06 to 1.20) |
| 8 users | 6.80 (6.80, 6.80) | **8.51** (8.51, 8.51) | **1.252** | 1.25 (1.12 to 1.40) |
| 8 users together | 54.4 | 68.1 | 1.252 | 69 |

  A token (the window over 256, the prompt included) is 69.8 to 70.1 ms for the exact experts and 63.0 to 63.3 for the copy at one user (predicted 63.2); 147.2 against 117.5 at eight. The decode step (median) is 64.6 against 58.7 ms at one user and 137.0 against 110.6 at eight.
- **The profile of the copy at one user** (decode step 58.67 ms, the phases explaining 99.2 per cent, the profile's cost 1.0003): experts **16.38** (step 5b's exact experts 22.60; predicted 14.4, 12.6 to 16.1), output projection 18.99 (18.11), attention rows 11.94 (11.94), head 1.70 (1.72), the nine others 9.18 (9.18; router 3.81, scores 2.71); the prompt step 202.2 ms a generation (230.6). The asks of the experts fell by 27 per cent, not the 36 predicted, and the rest of the step did not change.
- **The owner**: the copy of its 768 experts is 2,239,758,336 bytes (2.086 GiB, 0.309 of the BF16 words); anonymous memory **2.37 to 2.70 GiB** against 5.18 to 5.34 for the exact owner (predicted 2.3, 2.1 to 2.7); the cgroup's peak 2.74 GiB against 8.79 and 5.38; ready 20 to 23 seconds after its start (9 to 22 for the exact owner); the owners' CPU a token 17.0 ms against 24.9 to 25.0 (0.68; PERF-145's OLMoE 0.63). The session peer 4.28 GiB.

## Against the prediction

Held: the speed at one and at eight users (1.107 and 1.252 against 1.12 and 1.25, both inside their ranges), a token of the copy (63.0 to 63.3 against 63.2), the prompt step (202 against about 200), the owner's memory, its start (under 60 seconds), the profile's cost, the logits of the exact blocks, the equality of the two copy blocks, no drift. Not held: the experts' phase, 16.4 ms against 14.4 (12.6 to 16.1), so the decode step is 58.7 and not 55.8 (the prompt step and the rest made up for it in the token). **Not measured: the quality** (the cost in nats of the copy against the exact experts, the share of positions where the top choice is the same) and so the quality prediction (+0.012 nats, keeps the model 65 per cent) is neither confirmed nor refuted.

## What the rule decides

*Speed:* the copy over the exact experts is at least 1.10 at one user (1.107, by 0.007) and at eight (1.252), so the gain of PERF-145 carries to Qwen3. *Quality:* nothing, the score did not run. The copy is **not** a candidate for Qwen3's experts until the cost is measured; its speed is the reason to measure it: 1.107 and 1.252 times faster and 2.6 GiB less memory an owner, for a cost that OLMoE paid at +0.0027 nats.

## Limits

One ring, one launch, the plain fit only, the copy of the experts only, 1 and 8 users, the copy built at start and not shipped; **no quality**; the owners' side of an ask still not timed. 52 minutes from launch to verified cleanup; about USD5.2 by the kit's count, not an invoice.
