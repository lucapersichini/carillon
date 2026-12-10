# The session peer's router, scores, rotation and sums computed side by side: 11.9% faster, every bit the same

2026-11-03, thirty-sixth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-127](performance-index.md). [PERF-126](step-profile.md) found that 4.2 ms of a decode step of 23.5 ms are scalar code written as a chain of dependent
additions: the router, the scores against the cache, the rotary embedding and the weighted sum of the experts. This campaign computes the independent results of each of them side by side, each keeping the order of its own operations, and compares the new code with the old on the
same nodes ([ADR 0088](../adr/0088-exact-vector-paths-on-the-session-peer.md); the prediction, revised after a microbenchmark and before the run, and the rule were written before). Machine-readable summary:
[exact-vector-paths-results.json](exact-vector-paths-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries and job at `82bada4`), original BF16 OLMoE, every expert on two owners (128 experts a node), the query, key and value rows from 8 owners, the output projection on the session peer, the profile of the phases on in every run.
The change, in the session peer's code only (the owners' code is not touched):

- **the router**: each layer keeps its router transposed (built once, 512 KB), so that for each value of the input the weights of 32 rows are contiguous and the 32 results advance together; every result still adds its products in the order of the input;
- **the scores**: eight positions at a time with eight accumulators, and each exponential of the softmax computed once instead of twice;
- **the rotary embedding**: one table of sines and cosines for a position instead of one for every head of the query and of the key;
- **the weighted sum of the experts and the residual after it**: finiteness is tested after the loop instead of inside it (a non-finite total never becomes finite again, so the inputs that fail are the same).

Every piece is tested against the old arithmetic, which stays in the code as the oracle of the tests and as a laboratory switch (`MESH_LAB_SCALAR_REFERENCE=1`), on random data of the real shapes and of odd ones, and must give the same bits. Three settings, the owners restarted between them: the **new paths**, the **reference arithmetic**, the
new paths again; in each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts. The job checked that the report said which arithmetic ran and had every phase of the profile.

## Result: the logits are those of the earlier runs, to the bit, and the user is 11.9% faster

| Arithmetic | Tokens per second (nodes 0, 1, 2) | Over the reference |
|---|---|---:|
| reference (the old paths) | 38.02, 35.60, 38.54 | 1.00 |
| side by side (first run) | 42.35, 40.86, 42.59 | |
| side by side (second run) | 41.64, 40.81, 42.57 | |
| **side by side (mean of the two)** | **42.00, 40.84, 42.58** | **1.105, 1.147, 1.105** (mean **1.119**) |

**All nine runs give the logits of the earlier runs (four, eight and sixteen owners) bit for bit.** By the rule written beforehand (1.05 on average, no repetition below 1.00) the side-by-side paths are **adopted as the default**: 1.119 times the reference, the worst repetition 1.105.
The two new runs agree within 1.7% (0.9831, 0.9989, 0.9996). They were the default already; the campaign confirms that nothing has to be switched on.

## Where the time goes (a decode step, milliseconds; the profile of three repetitions)

| Phase | Reference | Side by side | Saved | Predicted for the new |
|---|---:|---:|---:|---:|
| **router** | 1.76 | **0.55** | 1.21 | 0.3 |
| **norms and rotary embedding** | 0.75 | **0.22** | 0.53 | 0.15 |
| **scores against the cache** | 1.10 | **0.78** | 0.32 | 0.9 |
| **weighted sum and residual** | 0.47 | **0.16** | 0.31 | 0.3 |
| experts | 9.77 | 9.46 | 0.32 (owners' side, no change made) | |
| query, key and value rows | 5.03 | 5.05 | | |
| output projection | 2.81 | 2.86 | | |
| head | 1.32 | 1.33 | | |
| observer, residual and norm, input norm, the rest | 0.61 | 0.61 | | |
| **a decode step** | **23.80** | **21.21** | **2.59** | **21.0** |

The prediction of ADR 0088 for the step (21.0 ms, -11%) and for the reported speed (+10%) held: 21.21 ms, -10.9%, +11.9%. The four pieces saved 2.37 ms between them; the router kept more than I predicted (0.55 against 0.3: the softmax, the sort of 64 choices and their allocations are still there),
the scores less (0.78 against 0.9, the EPYC's slower additions let the side-by-side form gain more than on the laptop). The experts phase differs by 0.3 ms between the settings with nothing changed on the owners; it is the nodes' noise, which also explains the drift between the two new runs.
The prompt step of a generation went from 117.9 to 107.0 ms (the router of its five tokens 8.8 to 1.6, the rotation 3.2 to 0.3, the sums 2.4 to 0.9): 0.34 ms a token of the reported speed.

## What it means

- **The decode step is 21.2 ms: 47 tokens per second on its own, 41.8 blended with the prompt as the campaigns report them** (37.4 with the old arithmetic in the same campaign; 33.6 for the ring of eight, 29.4 for four owners with every expert twice).
- **The session peer's own computation is nearly done.** What is left of it is the router 0.55, the scores 0.78, the rotation 0.22, the sums 0.16, the observer 0.34 (the cost of the measurement's own hash) and 0.27 of the rest: 2.3 ms, 11% of the step. The 89% that remain are what a faster CPU
  loop cannot shorten: the experts 9.5 ms (45%) and the query, key and value rows 5.1 (24%), each a message to the owners per layer at about 0.2 ms, the output projection 2.9 (13.5%), the head 1.3 (6%), both reads of a matrix at the node's bandwidth.
- **Candidates, none decided.** (a) The prompt step, 107 ms a generation with 35% of it in no phase (probably the prompt's own query, key and value projections) and 49 ms of experts: 3.3 ms of the reported token; its projections could be asked from the owners with the multi-token request that already exists.
  (b) Fewer messages per layer for the same tokens: asking a layer's query, key and value rows and its experts for several tokens at once, which is what verifying a few guessed tokens in one pass (speculative decoding, exact when each guess is checked) would do; that is a larger piece of work, and what it gains depends on how
  often the guesses are right, which this campaign does not measure. (c) The rest of the router (0.55 ms).
- **Nothing changes by default except that the faster paths are the default**: the old arithmetic remains selectable for the tests and for comparisons.

## Limits

One CPU family, three repetitions, one launch. The old and the new paths are compared inside the campaign, on the same nodes; the figures include the profile (the cost of which was 1.004 in PERF-126) and the observer's hash. The claim of exactness is as strong as the tests: each piece against the old arithmetic on random inputs, plus the logits of nine
runs of the whole model. The side-by-side forms use the baseline x86-64 instructions of the portable binaries (the compiler may use wider ones where the target has them); no explicit wide-instruction code was written. 26.7 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.33). The credit gate was checked
before the launch (USD114.29 remaining, estimated unposted spend USD62.71, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
