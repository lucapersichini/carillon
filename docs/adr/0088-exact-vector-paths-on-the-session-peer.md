# ADR 0088: compute the session peer's scalar paths side by side, in the same order, so that every bit stays the same

Date: 2026-11-02. Status: **decided: the rule is met ([PERF-127](../benchmarks/exact-vector-paths.md)); the prediction and the decision rule below were written before the cloud run.** The new paths are the default; the old ones stay as the reference of the tests and as a laboratory switch.
Builds on [ADR 0087](0087-profile-of-the-phases-of-a-step.md) ([PERF-126](../benchmarks/step-profile.md): 4.2 ms of a decode step of 23.5 ms are scalar code).

## Why

Four pieces of the session peer's step are written for exact reference arithmetic as a chain of dependent additions, and the CPU's wide units wait for each addition to finish before the next starts (about three to four cycles each):

| Piece | Where | Milliseconds a decode step | What it does |
|---|---|---:|---|
| the router | `gated::route` through `project_with(.., Reference)` | 1.76 | 64 dot products of 2,048 values for each of 16 layers: 131,072 multiply-adds a layer in 0.11 ms |
| the scores against the cache | `attend` | 1.16 | a dot product of 128 values for each of 16 heads and each position of the cache (about 25), then the softmax with two `exp` for each score |
| the rotary embedding | `rotate_positions` | 0.75 | `powf` and `sin_cos` for each of 64 frequencies, for each of 16 heads, for the query and for the key, in each layer: the same numbers 32 times |
| the weighted sum of the experts | `execute_sparse_grouped`, `finish_sparse` | 0.49 | 8 experts of 2,048 values with a finiteness test on every element |

The independent results in each piece (the 64 router rows, the positions of the scores, the elements of a sum, the positions of the sines and cosines) can be computed side by side. If **each result keeps the order of its own operations**, a multiplication and then an addition
of the same two numbers in the same sequence, and nothing is fused or reordered, the result is the same bit for bit; that is the whole condition, and the tests below check it on random data.

## What is built

1. **Rows side by side**: the reference projection (F32, every F32 dense weight) takes eight rows at a time with eight accumulators, each `s = s + a * b` in the order of its own row; the rows left over take the old function.
   **The router** goes further: each layer keeps its router transposed (built once, 512 KB), so that for each value of the input the weights of 32 rows are contiguous and the 32 results advance together on wide registers; each still adds the products in the order of the input.
   The transposed copies are 8 MB for the 16 layers of the session peer.
2. **Positions side by side**: the scores of a head against eight positions at a time the same way, and each `exp` of the softmax computed once instead of twice (the sum and the probability use the same value; the sum keeps its order).
3. **The table of the rotation**: for each distinct position of a call, the 64 cosines and sines computed once with the same expressions and shared by all the heads of the row.
4. **The sum of the experts** without a test on every element: the results are checked finite first, the sum runs element by element, and the totals are checked after (a non-finite total can never become finite again, so the failures are the same; the messages are kept).

A laboratory switch (`MESH_LAB_SCALAR_REFERENCE=1`, owned pilot nodes only) puts the old code back in the session peer, so that a campaign compares both on the same nodes. The owners' expert code is not touched.

## Tests (exactness)

For each piece a test compares the new function with the old one on random inputs of the real shapes and of odd shapes (rows not a multiple of eight, one position, many) and requires **the same bits**; the existing tests of the attention, the router and the sums pass unchanged.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-126 (every expert on two owners, the query, key and value rows from 8 owners, the output projection on the session peer, the profile on so that the phases show), one conversion and one delivery, then three settings, the owners restarted between them:
the new paths, the **old paths** (`MESH_LAB_SCALAR_REFERENCE=1`), the new paths again. In each, one user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Prediction and decision rule (fixed before the run)

- **Exactness.** The logits of each prompt equal those of the earlier runs (the same hashes as PERF-122 to PERF-126). If not, nothing below is a result and the change is a bug.
- **Prediction**, revised before the run after a microbenchmark of each piece on the laptop (release build, the shapes of one layer of a decode step: the router 67 -> 8 microseconds, x8.3; the rotation 22.4 -> 2.2, x10.8; the scores of 16 heads against 26 positions x1.0 to x1.3; the laptop's
  CPU adds in two cycles where the EPYC of the nodes takes three, so the gain of the scores there should be larger than here, and the old router is slower there, 0.11 ms): the router 1.76 to about 0.3 ms, the scores 1.16 to about 0.9, the rotary embedding 0.75 to about 0.15, the weighted sum 0.49 to about 0.3:
  **a decode step from 23.5 to about 21.0 ms (-11%)**, and the speed the campaigns report (the prompt included, where the same pieces run for five tokens) from about 37.8 to about 41.5 tokens per second (+10%). The first version of this prediction, before the microbenchmark, was 20.5 ms; the rule below is unchanged.
- **The new paths are adopted as the default** if their tokens per second over the old paths of the same repetition (the old paths run once, the new ones twice: the mean of the two new runs) are at least **1.05** on average, with no repetition below **1.00**.
  If they are exact and below 1.05 they stay in the code as an option and the report says by how much. If they are slower than the old paths, they are removed.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the build targets the baseline x86-64 of the portable binaries (no wider instructions are assumed: the gain comes from independent chains, the compiler may use what the
target has); the old paths are the reference of the tests, so the claim of exactness is as strong as the tests are; the figures include the observer's own cost (0.34 ms), which a product would not have.

## Result and decision

[PERF-127](../benchmarks/exact-vector-paths.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **All nine runs give the logits of the earlier runs bit for bit.** The side-by-side paths run at 42.00, 40.84 and 42.58 tokens per second (the mean of two runs that agree within 1.7%)
against 38.02, 35.60 and 38.54 for the reference arithmetic in the same campaign: **1.119 times** (rule: 1.05 on average, no repetition below 1.00; the worst repetition 1.105). **The rule is met**: the side-by-side paths are the default, the reference arithmetic stays as the oracle of the tests and as a laboratory switch.
The prediction held: a decode step from 23.80 to 21.21 ms (predicted 21.0), the reported speed +11.9% (predicted +10%). By piece: the router 1.76 to 0.55 ms (predicted 0.3), the norms and the rotary embedding 0.75 to 0.22 (0.15), the scores 1.10 to 0.78 (0.9), the weighted sum 0.47 to 0.16 (0.3). The prompt step of a generation went from
117.9 to 107.0 ms. What is left of the session peer's own computation is 2.3 ms of a step; the experts (45%), the query, key and value rows (24%), the output projection (13.5%) and the head (6%) are messages to the owners and reads of matrices.
