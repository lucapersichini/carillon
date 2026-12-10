# On the ring of sixteen each user keeps 81%, 62% and 42% of one user's speed with two, four and eight users, and reading the same expert once for several users hardly ever happens

2026-11-03, forty-fifth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-137](performance-index.md). The second test of [ADR 0096](../adr/0096-several-users-at-once-what-is-tested.md): one, two, four and eight users at once on sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, with the defaults of [ADR 0095](../adr/0095-what-is-fast-and-exact-is-the-default.md) and nothing else set, while the owners' expert calls go through the laboratory gate in three modes. Machine-readable summary: [several-users-sixteen-results.json](several-users-sixteen-results.json); the raw files stay in ignored local storage.

## What was run

Every expert on two owners, the glibc set, the binaries of the committed tree (`fc5d954`). The owners ran six blocks, restarted between them: `count` (the calls counted per expert, nothing else changes), `serial` (one pass at a time, calls in arrival order), `group` (one pass at a time, the queued calls for the same expert in one pass), then `group`, `serial` and `count` again so that a drift of the nodes would show.
In each block 1, 2, 4 and 8 users generated at once on nodes 0 to U-1, started at the same instant, 8 generations of 32 tokens, the prompt of user k being k mod 3: 24 rounds, 90 runs. Each node is the owner of its shard and the host of at most one user.
The launch was interrupted: the login's token expired at 19:11 UTC, three minutes after the stack was requested and before anything had been staged, and the run stopped with the stack up and its own cleanup unable to run. After a new login the same stack, role and plan were taken up at 19:24 by a resume script (the staging, the measurements and the cleanup are those of the run), without recreating anything.

## Result: every run has the logits of the earlier campaigns

Tokens per second of each user (the mean of the users of a round, then of the two blocks of a mode); in brackets, the share of the same mode's one user:

| Users | `count` | `serial` | `group` | Together, `count` |
|---:|---:|---:|---:|---:|
| 1 | 49.44 | 49.30 | 47.14 | 49.4 |
| 2 | 40.06 (**0.81**) | 40.30 (0.82) | 40.76 (0.87) | 80.1 |
| 4 | 30.64 (**0.62**) | 31.48 (0.64) | 31.37 (0.67) | 122.6 |
| 8 | 20.80 (**0.42**) | 21.01 (0.43) | 21.18 (0.45) | 166.4 |

`serial` over `count`: 0.997, 1.006, **1.027**, 1.010 for 1, 2, 4 and 8 users; `group` over `serial`: 0.956, 1.011, 0.997, 1.008; `group` over `count`: 0.953, 1.017, 1.024, 1.018. The two blocks of a mode agree to within 1.7%.
Four users together make 123 tokens per second and eight users 166, 2.5 and 3.4 times one user.

### What the gate counted

Every block made the same 555,008 expert calls. In the `count` and `serial` blocks each call was a pass of its own. **In the `group` blocks 99.6% of the passes had one call: 0.39% and 0.34% of the passes took two calls or more** (1,975 passes of two, 152 of three, 8 of four, 2 of five in the first block), 1.004 calls a pass. 971 of the 1,024 experts were called, and the busiest tenth received 25.9% of the calls.

## Against the prediction written first (ADR 0096)

| What | Predicted | Measured |
|---|---|---|
| Every run exact | 96% | **yes, 90 of 90** |
| Share of one user, 2 users | 0.80 (0.70 to 0.90) | **0.81** |
| Share of one user, 4 users | 0.52 (0.42 to 0.65) | **0.62** (in the range, 0.10 above the point) |
| Share of one user, 8 users | 0.26 (0.15 to 0.40) | **0.42** (above the range) |
| `serial` over `count` | 1.00 (0.93 to 1.05) | 0.997 to 1.027 |
| `group` over `serial`, 4 and 8 users | 1.00 (0.98 to 1.04) | 0.997 and 1.008 |
| Passes of `group` with two calls or more | 6% (3% to 12%) | **0.34% to 0.39%** (about sixteen times fewer) |
| Busiest tenth of the experts | 15% to 25% of the calls | 25.9% |
| `count` with one user within 3% of the same without the gate | within 3% | **not testable**: I did not run a setting without the gate, and the level of the nodes differs between launches |

By the rule written beforehand (every run exact, the mean of a mode over `count` at 4 and 8 users at least 1.03, no number of users below 0.99): `serial` 1.019, `group` 1.021: **no mode becomes the default.** The queue model is a good guide by its own test (the shares for 2 and 4 users within 0.1 of the prediction: 0.81 and 0.62), but it was too pessimistic where it was not fitted: eight users keep 0.42, not 0.26.

## What it means

- **Reading the same expert once for several users has nothing to read.** At eight users a pass held two calls 0.4% of the time; the curve of PERF-136 (a quarter of a call for the second token) would have saved something if they met, and they do not. This is measured now, not modelled.
- **A little of the gain is the serializing, not the grouping.** `serial` is 0.3% below `count` with one user and 0.6%, 2.7% and 1.0% above it with 2, 4 and 8; `group` over `serial` is 1.00. At four users each of the eight rounds is faster with `serial` than the same round with `count` (by 0.2% to 3.9%), so the 2.7% looks real, and it is under the margin I fixed (1.03). With one user `group` is 4.7% slower than `count` (4.3% and 5.1% in its two blocks), for a reason not found.
- **Each user keeps more than the model said.** Four users still make 30.6 tokens per second each and eight 20.8, more than reading speed, and the ring's total grows from 49 to 166. The speed of one user is not kept as users are added, and the owners' queue is not what costs it (`serial` equals `count`). Where it goes is not found. Candidates, all untested here: the user's node hosts an owner and a session peer on four cores (PERF-109 measured only 1% to 3% for separate cores, on another mesh, so this is doubtful), the memory bandwidth of the owners, the network. (Later: [PERF-138](where-a-users-time-goes.md) read where the time goes from these files and [PERF-139](users-away-from-the-rows.md) tested the rows and the users on one node: a real cost at 2 to 8 users, about 10% at eight; the CPU a token does not grow with users.)
- **The level of this launch's nodes is the highest yet**: 49.4 tokens per second for one user against 47.7 (PERF-134), 44.8 (the defaults of PERF-135) and 43.5 (its explicit setting): launch to launch the same configuration moved by 10% to 14%, so the 9% that PERF-135 could not explain looks like the draw of the instances (not proved: the code of the launches differs a little).

## Limits

One user a node at most; three prompts; one launch; the counts of the gate are for a whole block, not for each number of users. No block ran without the gate, so its own cost is not isolated. The login's expiry cost about 16 minutes of an idle stack, about USD1.4.
The gate counted only what cloud had not shown yet (USD99.96 shown, 44.73 not yet taken off, 55.23 against 32.34 needed for an envelope of USD16.17). One launch, 53.2 minutes from the request of the stack to verified cleanup (54.2 from the temporary role): compute, disks and endpoints at most USD4.65, billing not final, not an invoice. Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume, endpoint or stack, temporary role deleted).
