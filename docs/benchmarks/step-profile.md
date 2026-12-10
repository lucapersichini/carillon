# Where the time of a step goes on the session peer: 4.2 ms of a 23.5 ms step are scalar code, and the prompt is 14% of the speed we report

2026-11-02, thirty-fifth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-126](performance-index.md). [PERF-125](attention-output-rows.md) left 7.2 ms of a token that are not matrix reads and that no owner can take over by asking.
This campaign times every phase of a step on the session peer, the prompt step of a generation and the decode steps apart ([ADR 0087](../adr/0087-profile-of-the-phases-of-a-step.md); the predictions and the conditions were written before the run).
Machine-readable summary: [step-profile-results.json](step-profile-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries and job at `fa1bccd`), original BF16 OLMoE, every expert on two owners (128 experts a node), the query, key and value rows from 8 owners, the output projection on the session peer, as in PERF-125. New is the profile
(`MESH_LAB_STEP_PROFILE=1`): 13 phases timed with a span that counts when dropped, kept apart for the prompt step of a generation and for the decode steps that follow. Three settings, the owners restarted between them: the profile **off**, **on**, **off** again;
in each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts. The job checked that the report had every phase, one decode step per generation step after the first, and the head asked once per step.

## The conditions fixed beforehand are met

| Condition | Result |
|---|---|
| the logits are those of the earlier runs, bit for bit | yes, in all nine runs |
| the profile does not disturb what it measures (profile on at least 0.99 of the mean of the two off runs) | **1.004** (0.9985, 1.0006, 1.0133); tokens per second off 38.21, 36.67, 38.22 and 38.30, 36.84, 37.51, on 38.20, 36.78, 38.37 |
| the phases add up to at least 90% of a decode step | **99.1%** (23.28 of 23.49 ms; 0.22 ms between the phases) |

## A decode step: 23.5 ms

| Phase | Milliseconds a step | Share |
|---|---:|---:|
| experts (from the choice to the answers of the owners) | 9.38 | 40% |
| query, key and value rows (asked from 8 owners) | 4.98 | 21% |
| output projection of the attention (on the session peer) | 2.82 | 12% |
| **router** (projection, softmax, choice of the experts) | **1.76** | **7.5%** |
| head (final norm and logits from the owners) | 1.32 | 5.6% |
| **scores against the cache and weighted values** | **1.16** | **4.9%** |
| **query and key norms, rotary embedding** | **0.75** | **3.2%** |
| weighted sum of the experts and residual after them | 0.49 | 2.1% |
| observer (the record and the hash of the logits: the measurement's own cost) | 0.34 | 1.5% |
| residual and norm before the experts | 0.14 | 0.6% |
| input norm | 0.10 | 0.4% |
| choice of the token, embedding | 0.03 | 0.1% |
| between the phases | 0.22 | 0.9% |

The prediction of ADR 0087 for the nine phases the earlier counters could not split was 4.5 ms in all and it held (4.77 ms); the split did not: **the router took 1.76 ms where I predicted 0.3 to 0.5, the scores 1.16 where 0.2 to 0.4**, and the time between the
phases was 0.22 ms where I predicted 2 to 3. The experts, the query, key and value rows, the output projection and the head are as in PERF-124 and PERF-125.

## The prompt step of a generation: 118 ms

| Phase | Milliseconds a generation |
|---|---:|
| experts | 48.8 |
| router (five tokens) | 8.8 |
| output projection (local, five tokens) | 8.6 |
| query and key norms, rotary embedding | 3.2 |
| weighted sum and residual | 2.5 |
| head, observer, scores, residual and norm, input norm, the rest | 5.1 |
| **between the phases** | **40.8** (35%) |

Only 65% of the prompt step is inside a phase. What is not covered is most likely the query, key and value projections of the prompt, which the session peer computes with its own matrices (the span of those rows is only in the decode path, which asks the owners); this
report does not measure it, and the next experiment must. The prompt step (118 ms) is 5.0 decode steps, **3.7 ms of the 26.4 ms a token that the benchmark reports**: the tokens per second of every campaign since PERF-105 blend the decode step (23.5 ms, 42.6 tokens per second) with the prompt.

## What it means

- **4.2 ms of a decode step (18%) are scalar code**: the router (1.76), the scores (1.16), the rotary embedding (0.75) and the weighted sum of the experts (0.49). They are written for exact reference arithmetic, a chain of dependent additions: the router is 64 dot products of 2,048
  values, 131,072 multiply-adds a layer in 0.11 ms, about three cycles each, which is the latency of an addition waiting for the one before it. The wide units of the CPU stand idle. This is the cost of the implementation, not of the mathematics: the 64 router rows, the positions
  of the scores and the elements of a sum are independent of each other, so they can be computed side by side without changing the order of the operations inside any one of them, and the result stays the same **to the bit**. The rotary embedding computes the same sines and cosines for each of
  the 16 heads, for the query and for the key, in every layer; one table for the position gives the same numbers.
- **Nothing here needs an owner or a message.** It is the session peer's own code, the biggest piece of work left on it, and the part of the step that a CPU with wide units is best at.
- **The experts (40%), the rows (21%) and the output projection (12%) are what is left after that**, each close to the floor of what one message or one read of the matrix costs.
- **Open: the prompt.** 35% of its step is in no phase, and the experts of a five-token prompt take 49 ms.
- **Nothing changes by default.**

## Limits

One CPU family, three repetitions, one launch; the prompts are four to six tokens (a long prompt makes the prompt step much longer); the times of the phases are of the session peer of the node that runs the user, not of the owners; the spans do not overlap, so what they add up to is a
lower bound of the step; the figures of the decode steps are the mean of the 31 steps after the first token of each generation. 27.1 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.37). The credit gate was checked before the launch (USD114.29 remaining,
estimated unposted spend USD59.84, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
