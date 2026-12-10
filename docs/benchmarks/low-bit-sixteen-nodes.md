# On the ring of sixteen the 4/5 copy makes a user 1.18 to 1.37 times faster with one row at a time and two wakes of the helpers; the plan made the default after the bench, rows2 with one wake, makes two to eight users 45% to 50% slower than that, and the default goes back

2026-11-04, fifty-second campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-145](performance-index.md). The sixth test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): the speed end to end on the ring of sixteen, one to eight users, with the quality scored in the same launch. Machine-readable summary: [low-bit-sixteen-nodes-results.json](low-bit-sixteen-nodes-results.json); the raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14), original BF16 OLMoE, every expert on two owners, the defaults of ADR 0095 (the rows from eight owners, the prompt rows from the owners), the glibc set, persistent TLS, the kit of PERF-139 rebuilt (glibc) with the copies of PERF-142, of the committed tree `3b86dce` (the 125 tests of the engine library passed on Linux first). Ten blocks of owners, restarted between them, with the users on nodes 0 to U-1 started at the same instant (8 generations of 32 tokens, the prompt of user k being k mod 3); the BF16 weights stay resident in every block:

| Block | Experts | Plan | Rounds of users | Score |
|---|---|---|---|---|
| `exact-1`, `exact-2` (E) | exact | - | 1, 2, 4, 8, 1 and 1, 8, 4, 2, 1 | first |
| `rows2-1`, `rows2-2` (R) | `4/5:sq` | `rows2+1wake` (the default of PERF-144) | same | first |
| `one-row-1`, `one-row-2` (O) | `4/5:sq` | `one-row+2wakes` (what PERF-141 and 142 ran) | same | - |
| `vnni2-1`, `vnni2-2` (V) | `4/5:sq` | `vnni2+1wake` | same | - |
| `lowbit3-5sq` (T) | `3/5:sq` | `rows2+1wake` | 1, 2, 4, 8 | yes |
| `lowbit4-5` (P) | `4/5`, plain fit | `rows2+1wake` | - | yes |

The first sweep ran E, R, O, V and the second V, O, R, E (reverse order, so that a drift of the nodes shows), then T and P. The scores are the method of PERF-118 (2,240 positions, 40 chunks of 64 tokens), paired against the exact run. 44 rounds of users (143 user runs) and 4 of scoring.

## Result 1: the checks

- **Every owner and every user was as asked**: the copy's setting, plan, 128 experts held and bytes (507.5 MB a node for `4/5`, 5.042 bits a weight; 461.4 MB for `3/5`, 4.583), the glibc binaries, 4 expert threads, the rows from eight owners; no problem in any of the 143 user runs. Blocks without a plan in the spec (T and P) report `rows2+1wake`, the default of the build.
- **The exact runs have the logits of the earlier campaigns: 32 of 32.** The logits of `4/5:sq` are the same for every plan (`rows2+1wake`, `one-row+2wakes`, `vnni2+1wake`), every number of users and both sweeps, one hash for each of the three prompts, different from the exact ones.
- **Scoring on sixteen owners worked the first time and gave the earlier bits**: the exact score equals PERF-118's exact run (all 2,240 costs and top choices), and the score of `4/5:sq` with `rows2+1wake` equals PERF-142's `4/5:sq` to the last bit.

## Result 2: the speeds

Tokens a second of each user, mean of the rounds (4 rounds for one user, 2 for two, four and eight, 1 for T):

| Users | Exact (E) | `one-row+2wakes` (O) | `rows2+1wake` (R) | `vnni2+1wake` (V) | `3/5:sq`, `rows2+1wake` (T) |
|---:|---:|---:|---:|---:|---:|
| 1 | 49.82 | **58.82** | 55.59 | 55.97 | 53.71 |
| 2 | 40.05 | **48.08** | 26.62 | 26.57 | 26.86 |
| 4 | 30.74 | **39.69** | 20.04 | 19.77 | 19.75 |
| 8 | 20.68 | **28.25** | 16.57 | 16.58 | 16.74 |

Ratios:

| Users | O over E | R over E | R over O | V over R | T over R |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.181** | 1.116 | 0.945 | 1.007 | 0.966 |
| 2 | **1.201** | 0.665 | 0.554 | 0.998 | 1.009 |
| 4 | **1.291** | 0.652 | 0.505 | 0.986 | 0.985 |
| 8 | **1.366** | 0.801 | 0.587 | 1.001 | 1.010 |

- **With `one-row+2wakes` the copy makes every user faster and the gain grows with the users**: 1.18 times for one user, 1.37 for eight; all together the eight users make 226 tokens a second against 165 for the exact experts (96 against 80 with two, 159 against 123 with four). Each user keeps 0.82, 0.68 and 0.48 of one user's speed with 2, 4 and 8 users, against 0.80, 0.62 and 0.42 for the exact experts.
- **`rows2+1wake` makes one user 5.5% slower than `one-row+2wakes` and two to eight users 45%, 50% and 41% slower**, and slower than the exact experts from two users (0.67, 0.65 and 0.80). `vnni2+1wake` and `3/5` with `rows2+1wake` do the same: the three plans share the one wake and not the kernel.
- The rounds agree: for two users `one-row+2wakes` 48.24 and 47.93, `rows2+1wake` 26.77 and 26.48, `vnni2+1wake` 26.65 and 26.49; for one user (four rounds) the relative standard deviation is 0.3% (exact), 0.5% (`one-row`), 0.7% (`vnni2`) and 1.7% (`rows2`). The drift between the two sweeps is within 1.7% for the exact experts, `one-row` and `vnni2`, and 1% to 3% down for `rows2`.
- The exact experts give what PERF-137 and PERF-139 measured (49.8, 40.1, 30.7 and 20.7 against 50.1, 40.2, 30.5 and 20.8), so the nodes of this launch were at the level of the earlier ones.

## Result 3: the CPU an owner used

Milliseconds of owner CPU a token (the cgroup counter from ready to final, the mean of the sixteen owners, over the tokens of the block; the first sweep includes the scoring):

| Exact | `one-row+2wakes` | `rows2+1wake` | `vnni2+1wake` | `3/5:sq`, `rows2+1wake` |
|---:|---:|---:|---:|---:|
| 10.03 and 10.28 | **6.37 and 6.34** | 7.24 and 8.17 | 8.09 and 8.11 | 7.08 |

The copy needs 0.62 to 0.64 of the exact experts' CPU with `one-row+2wakes`; the plans with one wake need 14% to 29% more CPU than that, on the same work.

## Result 4: the quality

Cost per word of the 2,240 positions, paired against the exact run (5.68186 nats), ± the standard error:

| Setting | Bits a weight | Cost against exact | 95% interval | Top choice as exact's |
|---|---:|---:|---|---:|
| `4/5:sq` (R) | 5.042 | **+0.0003 ± 0.0044** (PERF-142's, to the bit) | -0.0084 to +0.0090 | 90.5% |
| `4/5` plain (P) | 5.042 | **+0.0027 ± 0.0045** | -0.0062 to +0.0116 | 90.9% |
| `3/5:sq` (T) | 4.583 | **+0.0255 ± 0.0078** | +0.0103 to +0.0407 | 83.4% |

The plain fit minus the squared-error fit at `4/5`: +0.0024 ± 0.0027. `3/5:sq` minus `4/5:sq`: +0.0252 ± 0.0067 (gate and up from 4 to 3 bits). By the rule that keeps the model (at most +0.03 nats and the upper end of the interval below +0.05) all three keep it; `3/5:sq` only just.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| R over E, 1 / 2 / 4 / 8 users | 1.22 / 1.25 / 1.30 / 1.38 | **1.116 / 0.665 / 0.652 / 0.801** (O, the old plan, gives 1.181 / 1.201 / 1.291 / 1.366) |
| R over O, 1 and 8 users | 1.02 and 1.04 | **0.945 and 0.587** |
| V over R | 1.00 (0.98 to 1.03) | **0.986 to 1.007** |
| T over R, 1 and 8 users | 1.02 and 1.03 | 0.966 and 1.010 |
| Owner CPU a token, R over E | 0.70 (0.50 to 0.90) | 0.72 and 0.79 (`one-row+2wakes`: 0.62 and 0.63) |
| Exact score equal to PERF-118's | 90% | **yes** |
| R's score equal to PERF-142's | 90% | **yes** |
| T against exact | +0.005 (-0.010 to +0.040), keeps: 70% | +0.0255, keeps (just) |
| P against exact | +0.002 (-0.010 to +0.020), keeps: 85% | +0.0027, keeps |
| R, O, V same logits | 95% | **yes** |
| Exact logits as the earlier campaigns | 95% | **yes** (32 of 32) |

The prediction for the plan was wrong, and by a large margin: I predicted the bench's gain of one wake and two rows to carry to an owner under load. The speed the prediction gave for R is what `one-row+2wakes` measured (1.22 / 1.25 / 1.30 / 1.38 against 1.18 / 1.20 / 1.29 / 1.37).

## By the rules written before

- **The copy on the ring** (R over E at least 1.10 at one user and at eight users): not met by the letter, with R, which is 0.80 at eight users. The plan that PERF-142 ran and this launch measured beside it, `one-row+2wakes`, is 1.18 and 1.37, with the same logits and the same quality: **the gain of PERF-142 carries from four owners to sixteen and to eight users.** The next step of the rule, the copy as the only form, stands for that plan.
- **The plan** (`rows2+1wake` stays the default if R over O is at least 0.99 at every number of users): not met, at 0.945, 0.554, 0.505 and 0.587. **The default plan of the low-bit expert is `one-row+2wakes` again** (commit `bb74c49`); the other plans stay laboratory switches. `vnni2+1wake` does not become the plan of any node (V over R 0.986 to 1.007).
- **3 bits for gate and up**: T keeps the model, so by the rule it replaces `4/5:sq` as the first candidate (4.58 against 5.04 bits a weight). I do not act on that yet and leave it to the owner: it saves 9% of the bytes for a cost of +0.0255 nats against +0.0003, and the same top choice as the exact experts in 83% of the positions against 90%, and its speed with a plan that works was not measured (the T rows ran with `rows2+1wake`, which is slower than the exact experts from two users).
- **The plain fit**: P keeps the model and its cost is 0.0024 above R's (the rule: at most 0.01), so **the plain fit replaces the squared-error fit** for `4/5`: it builds five times faster and needs no fit, and PERF-142 had already found `:sq` worse than plain at 4 bits.

## What it means

- **The 4/5 copy works on the ring of sixteen.** One user 58.8 tokens a second against 49.8 (1.18 times), eight users 28.3 against 20.7 each (1.37), the owners' CPU a token down by 37%, the model kept (+0.0003 nats with the squared-error fit, +0.0027 with the plain one), the logits the same for every plan.
- **One wake of the helpers does not hold up under load.** In the bench of one expert on idle nodes (PERF-143 and 144) one wake saved 10% of a call; on the ring it costs 5.5% for one user and about half the speed for two to eight, and the owners use more CPU for the same work. The explanation I believe, not measured: in the plans with one wake the helpers wait, spinning, for the second phase, while the owner shares four cores with the session peer and with the other asks that arrive at the same time; waiting threads take cores from the thread they wait for. No arm differs from another by the wake alone or by the kernel alone (`rows2+1wake` and `vnni2+1wake` share the wake, `one-row+2wakes` differs in both), so **whether the two-row and VNNI kernels help with two wakes is not known**, and neither is whether a one-wake plan whose helpers stop waiting after a few microseconds would hold. That is the next test.
- **A bench of one expert on idle nodes did not predict an owner under load.** The plan had been made the default after PERF-144 and was a laboratory switch of the owners precisely so that it could be set against the old one in the same launch; that is how it was caught, the day it was made, before anything used it.

## Limits

Authored prompts of three kinds; users on nodes 0 to U-1 only (arm A of ADR 0096, which pays the coupling of a user and the rows); one text, 2,240 positions; one launch; the BF16 weights resident, so no memory is saved; the owners restarted for each block; one block each for T and P (P without any rounds of users); the explanation of the one-wake result is an inference. 56.7 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD4.95); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD81.20 shown, 30.84 not yet taken off, 50.36 against 32.34 needed for an envelope of USD16.17). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
