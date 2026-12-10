# On four nodes the spinning wait of the helpers is what makes one wake 29% to 53% slower than two; with helpers that give their core up one wake is as fast as two, the two-row kernel adds under 1% to a token, and no plan beats `one-row` with two wakes

2026-11-04, fifty-third campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-146](performance-index.md). The seventh test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): [PERF-145](low-bit-sixteen-nodes.md) found the plans with one wake of the helpers 45% to 50% slower for two to eight users, and no arm differed from another by the kernel alone or the wake alone. Machine-readable summary: [low-bit-kernel-against-wake-results.json](low-bit-kernel-against-wake-results.json); the raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14), original BF16 OLMoE, every expert on two owners (512 on each), the defaults of ADR 0095, the glibc set, persistent TLS, the setting `4/5` with the plain fit, the BF16 weights resident; of the committed tree `fe2bfbd` (the 125 tests of the engine library passed on Linux first). Twelve blocks of owners, restarted between them, with the users on nodes 0 to U-1 started at the same instant (8 generations of 32 tokens, the prompt of user k being k mod 3), rounds 1, 2, 4, 1 in the first sweep and 1, 4, 2, 1 in the reverse one. Nothing was scored (the layout is the sixth test's `4/5`, whose quality is known).

| Arm | Plan | What it isolates |
|---|---|---|
| E | exact experts | the reference |
| O | `one-row+2wakes` (the default) | the control |
| W | `one-row+1wake` | the wake alone |
| Y | `one-row+1wake-yield` (new) | the wake, with helpers that give their core up after about 20 microseconds of waiting |
| K | `rows2+2wakes` | the kernel alone |
| Z | `rows2+1wake-yield` | both |

Order E O W Y K Z, then Z K Y W O E: 48 rounds, 96 user runs.

## Result 1: the checks

Every owner and user was as asked (the setting `4/5`, the plan of the block, 512 experts held, 4 expert threads, the glibc binaries, the rows from the four owners); no problem in any of the 96 user runs. **The exact runs have the logits of the earlier campaigns (16 of 16) and the logits of the `4/5` copy are the same for all five plans, every number of users and both sweeps** (one hash for each of the three prompts).

## Result 2: the speeds

Tokens a second of each user, mean of the rounds (4 rounds for one user, 2 for two and four, over both sweeps):

| Users | E | O `one-row+2wakes` | W `one-row+1wake` | Y `one-row+1wake-yield` | K `rows2+2wakes` | Z `rows2+1wake-yield` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36.39 | **46.32** | 33.02 | 46.55 | 46.48 | 46.80 |
| 2 | 23.83 | **32.11** | 15.19 | 32.26 | 32.40 | 32.47 |
| 4 | 15.00 | **21.28** | 12.24 | 20.92 | 21.43 | 21.17 |

| Users | O over E | W over O | Y over O | K over O | Z over O | Y over W |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.273 | **0.713** | 1.005 | 1.004 | 1.011 | 1.41 |
| 2 | 1.348 | **0.473** | 1.005 | 1.009 | 1.011 | 2.12 |
| 4 | 1.419 | **0.575** | 0.983 | 1.007 | 0.995 | 1.71 |

- **The wake is the cause, and it is the spinning.** `one-row` with one wake is 29%, 53% and 43% slower than with two for 1, 2 and 4 users, and the owners use 1.45 times the CPU for the same work. With the helpers giving their core up after about 20 microseconds (Y) the loss is gone: Y is within 1.7% of O at every number of users and 1.4, 2.1 and 1.7 times faster than W.
- **One wake that yields does not pay either**: Y over O is 1.005, 1.005 and 0.983. The 10% a call that one wake saved in the bench (PERF-143) does not reach the token.
- **The two-row kernel adds under 1%**: K over O 1.004, 1.009, 1.007 (`rows2` with two wakes); Z over Y 1.005, 1.007, 1.012. The bench had `rows2` 9% faster per call from memory and 15% from the cache (PERF-144).
- The copy against the exact experts on four nodes: 1.273, 1.348 and 1.419 times faster for 1, 2 and 4 users (PERF-142 measured 1.278 for one user with the squared-error fit). Each user keeps 0.69 and 0.46 of one user's speed with 2 and 4 users with the copy, against 0.66 and 0.41 with the exact experts.
- The relative standard deviation of the four one-user rounds is 0.2% to 0.3% for every arm except W (4.2%); the drift between the two sweeps is within 0.7% for every arm except W (0.93, 0.98 and 1.02).

## Result 3: the CPU an owner used

Milliseconds of owner CPU a token (the cgroup counter from ready to final, the mean of the four owners, over the tokens of the block), the two sweeps:

| E | O | W | Y | K | Z |
|---:|---:|---:|---:|---:|---:|
| 41.9 and 41.9 | **27.0 and 27.0** | 39.1 and 39.4 | 28.0 and 28.1 | 26.7 and 26.7 | 27.5 and 27.7 |

The copy needs 0.64 of the exact experts' CPU with `one-row+2wakes`. The spinning wake needs 1.45 times that; yielding brings it back to 1.04; `rows2` with two wakes 0.99.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| O over E, 1 / 2 / 4 users | 1.28 / 1.32 / 1.40 | **1.273 / 1.348 / 1.419** |
| W over O, 1 / 2 / 4 users | 0.95 / 0.60 / 0.55 | 0.713 / 0.473 / 0.575 (worse for one user) |
| W over O under 0.85 at 2 and 4 users | 75% | **yes** |
| The kernel is not the cause | 85% | **yes** (K over O 1.004 to 1.009) |
| Y over O, 1 / 2 / 4 users | 1.02 / 0.95 / 0.93 | 1.005 / 1.005 / 0.983 (better at 2 and 4) |
| Y over O at least 0.97 at 2 and 4 users | 45% | **yes** |
| K over O, 1 / 2 / 4 users | 1.02 / 1.03 / 1.03 | 1.004 / 1.009 / 1.007 (below) |
| Z over Y | 1.02 | 1.005 / 1.007 / 1.012 |
| CPU a token: W at least 1.10 of O / Y no more than W / K at most 0.97 of O | 75% / 70% / 55% | **1.45 yes / 0.72 yes / 0.99 no** |
| Same logits for every plan | 95% | **yes** |
| Exact logits as the earlier campaigns | 95% | **yes** (16 of 16) |

## By the rules written before

- **The cause**: the wake (its spinning) is the cause, W over O is 0.473 and 0.575 at 2 and 4 users (the rule: under 0.90). Four nodes show the effect even for one user (0.713).
- **A new default**: no plan qualifies (at least 1.02 on average over 1, 2 and 4 users, none under 0.99): K 1.007, Z 1.006, Y 0.998, W 0.587. **`one-row+2wakes` stays the default.**
- **Waiting**: Y over O is at least 0.97 at 2 and 4 users (1.005 and 0.983): the collapse is the spinning, and a one-wake plan that yields is a sound design, but it does not pay (average 0.998 against the 1.02 needed). **The one-wake idea and the two-row kernels are closed for the owner under load**; the plans stay as laboratory switches (`rows2+2wakes`, `rows2+1wake-yield`, `one-row+1wake-yield`; `vnni2` and `avx512` untested here).

## What it means

- **The kernel work is finished.** The bench's gains (15% to 27% of an expert call) do not survive a token: the calls are a smaller part of an ask's time than the bench suggests; what remains is the round trip, the wait for the slowest owner of a layer and the queue behind other asks (an inference, not measured here). What did help is the bytes: the copy is 1.27 to 1.42 times faster than the exact experts on four nodes and 1.18 to 1.37 on sixteen, with whichever plan waits properly.
- **The way a thread waits matters more than the kernel.** A helper that spins for another thread on a node whose four cores are shared costs 29% to 53%; the same helper giving the core up after 20 microseconds costs nothing. The same spinning is still in the expert's two-wake path (`parallel_chunks`), the caller waiting for a chunk a helper holds, and in the plain split12 path; whether yielding there pays is not measured, and it would be a test of its own.
- The next step is the copy as the only form: the BF16 weights dropped on the owners (the memory saved), with `4/5` plain.

## Limits

Four nodes (an ask carries two or three experts); users on nodes 0 to U-1 only, at most four; the plain `4/5` copy; nothing scored; the BF16 weights resident; one launch; `vnni2` and `avx512` not run (PERF-145 had `vnni2` equal to `rows2` with the same wake). The cloud login expired three minutes after the launch (its session lasts 12 hours, from 07:30 to 19:30 UTC): the stack stood idle 16.8 minutes (at most USD0.36) and the campaign was resumed on it after a new login. 70.3 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD1.54); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD81.20 shown, 36.29 not yet taken off, 44.91 against 11.34 needed for an envelope of USD5.67). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
