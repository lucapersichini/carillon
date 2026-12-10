# ADR 0087: time the phases of a step on the session peer, the prompt and the decode steps apart

Date: 2026-11-02. Status: **decided: the conditions are met and the candidates are named ([PERF-126](../benchmarks/step-profile.md)); the predictions and the conditions below were written before the cloud run.** Measurement only: the profile is off by default and changes no result.
Builds on [ADR 0086](0086-attention-output-rows-from-the-owners.md) (a message to the owners costs about 0.2 ms a layer, so the dense work left on the session peer cannot be moved to them).

## Why

[PERF-125](../benchmarks/attention-output-rows.md) split a token of 26.8 ms into the experts (10.8), the dense work of the session peer (10.0, of which the output projection 2.8), the query, key and value rows (4.8) and the head (1.25).
Of those 10.0 ms, 7.2 are not matrix reads, and no owner can take them over by asking. The records of that campaign say more before any new code runs. Every record has the time of each generation and of each decode step:

| | Milliseconds |
|---|---:|
| a generation of 32 tokens (4 to 6 prompt tokens in, 32 out; mean of six records) | 858 |
| a decode step (median of the 31 after the first token) | 23.6 |
| the first token: the prompt and the first prediction | 124 (5.2 decode steps) |
| the prompt's share of the 26.8 ms a token the benchmark reports | 3.9 (14%) |

So the speed the campaigns report (tokens per second over a whole generation, the prompt included) mixes two things: the decode step, 23.6 ms (42.4 tokens per second), and the prompt, which costs 98 ms more than a decode step and is spread over 32
tokens. The 7.2 ms of "everything else" hold both a part of the prompt and the real work of every decode step; the counters of the earlier campaigns cannot tell them apart.

## What is built (measurement only, off by default)

`mesh_engine::profile` times 13 phases with a span that counts when dropped (one relaxed load when off): the embedding of the fed tokens, the input norm of a layer, the query, key and value rows, the query and key norms with the rotary embedding, the scores
against the cache, the output projection, the residual and the norm before the experts, the router (its projection, the softmax, the choice), the experts (from the choice to the answers), the weighted sum and the residual after them, the head, the choice
of the token and the observer of the step (the record and the hash of the logits). The counters are kept apart for the prompt step of a generation and for the decode steps. `MESH_LAB_STEP_PROFILE=1` (owned pilot nodes only; `profile` in the job's
`user` spec) switches it on in the session peer, which reports, for the prompt and the decode steps, the wall time of the steps and the milliseconds and calls of every phase. Nothing computed changes.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-125, every expert on two owners, the query, key and value rows from 8 owners, the output projection on the session peer. One conversion and one delivery, then three settings, the owners restarted between them:
the profile **off**, **on**, **off** again; in each, one user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Conditions and predictions (fixed before the run)

- **Exactness.** The logits of each prompt equal those of the earlier runs. If not, nothing below is a result.
- **The profile must not disturb what it measures.** The profile-on runs must be at least **0.99** of the mean of the two profile-off runs, repetition by repetition on average; if not, the times of the phases are discounted by the loss and said to be.
- **It must explain the step.** In the decode steps the phases add up to at least **90%** of their wall time; the rest is reported as time between phases (allocation, hand-offs, waits not inside a phase).
- **Predictions.**
  - The decode step of 23.6 ms: the experts about 10.3, the query, key and value rows 4.8, the output projection 2.8, the head 1.2 (these four are measured already), and **about 4.5 ms in the other nine phases and between them**: the observer
    (hash of 50,304 logits) 0.2 to 0.6, the router 0.3 to 0.5, the weighted sum and the residual 0.3 to 0.5, the scores 0.2 to 0.4, the norms and the rotary embedding 0.2 to 0.4, the rest below 0.2 each, and **2 to 3 ms between the phases**.
  - The prompt step: about 120 ms a generation, **mostly the experts** (the union of the experts that five tokens choose is several times the eight of one token) and the dense work of five tokens at once.
- **What the result decides.** There is no pass or fail on speed. A phase (or the time between phases) of more than **0.7 ms** a decode step, 3% of it, beyond the four already known, is named as the candidate for the next experiment;
  if the prompt step is worth more than 100 ms a generation, the prompt is named too. If nothing reaches 0.7 ms the session peer's side is closed as exhausted and the report says what is left.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the prompts are five to six tokens (a long prompt would make the prompt step much longer); the spans nest only in the ways
the report states, and the time they add up to is a lower bound of the step; the profile counts the session peer of the node that runs the user, not the owners; the figures of the decode steps average the 31 steps after the first token of each generation.

## Result and decision

[PERF-126](../benchmarks/step-profile.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **The conditions are met**: the logits are those of the earlier runs bit for bit in all nine runs; the profile on is 1.004 of the profile off
(limit 0.99); the phases add up to 99.1% of a decode step of 23.5 ms (limit 90%). The prediction of 4.5 ms for the nine phases the counters could not split held (4.8 ms) and its split did not: **the router took 1.76 ms (predicted 0.3 to 0.5), the scores against the cache
1.16 (0.2 to 0.4)**, the norms and the rotary embedding 0.75, the weighted sum 0.49, the observer 0.34; the time between the phases was 0.22 ms (predicted 2 to 3). **Candidates named by the rule (0.7 ms a step or more beyond the four known): the router, the scores and the rotary embedding**,
and the weighted sum (0.49) belongs with them; together 4.2 ms, 18% of the step. They are scalar code written for exact reference arithmetic, a chain of dependent additions; the independent outputs (the 64 router rows, the positions of the scores, the elements of a sum, the positions
of the sines and cosines) can be computed side by side without changing the order inside any one of them, so the result stays the same to the bit: [ADR 0088](0088-exact-vector-paths-on-the-session-peer.md). The prompt step is named too: 118 ms a generation (limit 100), of which 35% is in
no phase, 3.7 ms of the 26.4 ms a token that the benchmark reports.
