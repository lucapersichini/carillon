# With the shipped 4/5 copy on the ring of sixteen a token takes 17.3 ms for one user and 36.2 for eight: the asks of the owners are 59% of it at one user, a third of the decode step waits for nobody, and the output projection (2.8 ms) is its largest phase

2026-11-05, fourth attempt at the run written in [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md) (tenth test), indexed as [PERF-149](performance-index.md). The first three attempts lost their profile (the operator's VPN twice, a wrong check of the job once; see the ADR and the index); this one ran to the end. Machine-readable summary: [low-bit-token-profile-results.json](low-bit-token-profile-results.json); the raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14), original BF16 OLMoE, every expert on two owners (128 on each), the defaults of ADR 0095, the glibc set, the `4/5` copy (plain fit) **shipped** to the nodes by `lowbit-ship` (PERF-148) and kept alone on the owners (PERF-147), the default plan `one-row+2wakes`, of the committed tree `12f7bbf` (the binaries of the earlier launches). One block of owners, not restarted, with users on nodes 0 to U-1 started at the same instant (8 generations of 32 tokens, the prompt of user k being k mod 3), 20 rounds: profile off 1, 2, 4, 8, 1 users; profile on 1, 2, 4, 8, 1; off 8, 4, 2, 1, 1; on 8, 4, 2, 1, 1 (64 user runs, 16,384 tokens). The profile (`MESH_LAB_STEP_PROFILE`, job `profile: true`) times the 13 phases of a step on the session peer, the prompt step and the decode steps apart. Beside it every user splits its window into attention rows, expert asks, head, prompt rows and the rest, with the time of each ask by owner; every owner reports its CPU and, around the computation of each request, the time it spent on each matrix of rows (`dense_service`).

## Result 1: the checks

Every owner and every user was as asked (setting `4/5`, 128 experts held and only the copy, plan `one-row+2wakes`, the glibc binaries, the rows from eight owners, 128 prompt-row calls a generation); no problem in the 64 runs. **The logits are those of PERF-148's shipped copies for each of the three prompts** (one hash each, the same with the profile on and off). They differ from PERF-145's `one-row` blocks, which ran `4/5:sq` (the squared-error fit), as they must.

## Result 2: the speed

Tokens a second of each user, mean of the rounds (4 for one user, 2 for two, four and eight):

| Users | Profile off | Profile on | On over off | PERF-145 (`4/5:sq`, built at start) | Off over PERF-145 |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.14 | 57.27 | **0.985** | 58.82 | **0.988** |
| 2 | 47.92 | 47.65 | 0.994 | 48.08 | 0.997 |
| 4 | 39.09 | 39.03 | 0.998 | 39.69 | 0.985 |
| 8 | 27.62 | 27.72 | 1.004 | 28.25 | 0.978 |

The four one-user rounds with the profile off are 58.07, 58.36, 57.99 and 58.13. The lost third attempt had given 59.02 for one user (1.003 of PERF-145's): **the same code on the same ring moved 1.5% from one launch to another**, as much as the 2.2% gap PERF-148 left open. The profile costs 1.5% at one user here (the third attempt saw 0.999) and nothing at four and eight users.

## Result 3: where a token goes

Mean of the profile off and on rounds, ms a token (the window of a user, as in [PERF-138](where-a-users-time-goes.md)):

| Users | Token | Expert asks | Attention rows | Head | Prompt rows | The rest | Session peer CPUs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.34 | 6.20 (35.8%) | 4.14 (23.9%) | 0.90 | 0.31 | 5.78 (33.3%) | 1.24 |
| 2 | 20.94 | 7.78 (37.2%) | 5.26 (25.1%) | 1.16 | 0.40 | 6.33 (30.2%) | 1.08 |
| 4 | 25.61 | 9.53 (37.2%) | 7.27 (28.4%) | 1.39 | 0.48 | 6.94 (27.1%) | 0.94 |
| 8 | 36.15 | 13.93 (38.5%) | 11.72 (32.4%) | 1.74 | 0.70 | 8.07 (22.3%) | 0.73 |

From one user to eight the token grows 18.81 ms: **expert asks +7.73, attention rows +7.58**, the rest +2.29, the head +0.84, prompt rows +0.39 (the asks and the rows are 81% of the growth). With the exact experts (PERF-138) the asks were 9.2 ms at one user; the copy took 3.0 of them.

## Result 4: the 13 phases of a decode step (profile on)

ms a step, mean of the profile-on rounds:

| Phase | 1 user | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Experts (the wait for the asks) | 5.73 | 7.00 | 8.75 | 12.63 |
| Query, key, value rows (the wait) | 4.38 | 5.47 | 7.52 | 12.04 |
| **Output projection** (own matrix) | **2.76** | 3.11 | 3.54 | 4.34 |
| Head | 0.91 | 1.16 | 1.39 | 1.73 |
| Scores and weighted sum (`attend`) | 0.79 | 0.84 | 0.84 | 0.88 |
| Router | 0.51 | 0.58 | 0.67 | 0.76 |
| Combine, observer, post norm, rotary and norms of q/k, input norm, argmax, embedding (and 1% in no phase) | 1.16 | 1.19 | 1.24 | 1.33 |
| **Decode step** | **16.23** | **19.36** | **23.95** | **33.73** |
| Phases over step | 98.9% | 99.0% | 99.1% | 99.3% |
| Phases that wait for no owner | 5.03 (31%) | 5.52 (28%) | 6.08 (25%) | 7.08 (21%) |

The prompt step of a generation (4 to 6 tokens) is 55.6 ms at one user (experts 28.5, query, key and value rows 10.1, output projection 8.2, router 1.5) and 108.7 at eight. The output projection is the largest phase of the session peer's own work at every number of users (2.8 to 4.3 ms); it reads 16 layers of a 2048 x 2048 BF16 matrix, 134 MB a token, which at 2.76 ms is 48.6 GB/s.

## Result 5: the asks and the owners

An expert ask as the user saw it, ms, by the owner asked:

| Users | Hosts a user and holds rows | Holds rows | Plain owner |
|---:|---:|---:|---:|
| 1 | 0.196 | 0.236 | 0.238 |
| 2 | 0.296 | 0.257 | 0.249 |
| 4 | 0.355 | 0.286 | 0.266 |
| 8 | 0.444 | | 0.289 |

An attention-rows ask the users saw takes 0.29 ms on average over the block (0.18 at one user, 0.37 at eight); **the owners report 0.158 ms of computation around each such request, 0.539 of it** (the same 2,097,152 requests on both sides; the experts' side has no such counter). Owner CPU a token over the block: **6.44 ms** on average, **8.64 on the eight owners that hold the rows and host the first users, 4.24 on the other eight**; 2,367,488 expert calls, 0.71 ms of CPU each (the spinning of the helpers is included). An owner holds 0.537 GiB of anonymous memory at ready (cgroup peak 0.567) and answers the first round 7.5 s after the start.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| Speed, profile off, within 3% of PERF-145's at every number of users | 75% | **yes** (0.978 to 0.997) |
| One user within 2% | 65% | **yes** (0.988) |
| Profile on at least 0.99 of off at every number of users | 90% | **no: 0.985 at one user** (0.994, 0.998, 1.004) |
| One user, ms a token: expert asks 6.0 (5.0 to 7.0) | | 6.20 |
| Attention rows 4.0 (3.3 to 4.8) | | 4.14 |
| Head 0.9, prompt rows 0.3 | | 0.90, 0.31 |
| The rest 5.8 (4.8 to 6.8) | | 5.78 |
| Eight users: asks 14.2 (11 to 17), rows 11.0 (9 to 13), head 1.7, prompt rows 0.7, rest 7.8 (6.5 to 9.5) | | 13.93, 11.72, 1.74, 0.70, 8.07 |
| Expert ask at a plain owner: one user 0.20 (0.16 to 0.26), eight users 0.31 (0.25 to 0.40) | | 0.238, 0.289 |
| Decode step, one user: experts 5.5 (4.5 to 6.5) | | 5.73 |
| Rows 3.8 (3.0 to 4.6) | | 4.38 |
| Output projection 2.0 (1.3 to 2.8) | | 2.76 (at the edge) |
| The other phases named (router, scores, rotary, weighted sum, norms, embedding, argmax, observer) 4.0 (3.0 to 5.2) | | **2.27, below the range** (3.17 with the head, which the list did not name) |
| Phases at least 95% of a decode step | | 98.9% to 99.3% |
| Owner CPU a token 6.4 (5.4 to 7.4) | | 6.44 |
| Logits as PERF-148's shipped copies | 97% | **yes** |

## By the rules written before

- *The session peer's own code*: the phases that wait for no owner are **31%** of a decode step at one user (the rule: at least 30%) and the largest, the output projection, is **2.76 ms** (at least 1.5): **met. The next work on the session peer is the output projection, bit for bit equal to the reference** (speed for one user comes first, ADR 0095). [PERF-125](performance-index.md) asked it from the owners and closed it: the message cost more (3.2 ms) than the matrix (2.8). At 48.6 GB/s the matrix already reads at a high rate, so a bit-identical gain has little room; the bytes it reads are the other lever (below, not tested).
- *The asks*: the expert asks and the rows are **59.7%** of the token at one user (at least 55%), but the owners' computation over a rows ask is **0.539** of what the users saw (the rule: under half): **not met by the letter**, so the time is not shown to be the round trip and the queue; about half of a rows ask is the owner computing it. The experts' side is not timed.
- *Many users*: the part that grows most is the expert asks (+7.73 ms), with the rows (+7.58) within 0.15 ms of it: **the lever for several users is the owners' side of both**, not the session peer.
- *The open point*: the one-user speed with the profile off is **0.988** of PERF-145's (at least 0.98): the 0.978 of PERF-148 is **put down to the launches**; the shipped copy runs as fast as the built one on sixteen nodes (58.14 and, in the lost attempt, 59.02 tokens a second, against 58.82).

## What it means

- **A token is mostly waiting for the owners**: expert asks and rows are 6.2 + 4.1 = 10.3 of 17.3 ms at one user and 25.7 of 36.2 at eight. About half of a rows ask is the owner reading and multiplying its 768 rows (3.1 MB) in 0.158 ms (20 GB/s on one request).
- **Fewer bytes per ask is the untested lever**: the output projection (2.8 ms), the rows (4.1) and the head (0.9) are 7.8 ms, 45% of a token at one user, and all three read dense BF16 matrices; the experts already read 5 bits. A copy of these matrices at about 5 bits would read 0.31 of the bytes. This is arithmetic, not a measurement: the kernel's cost on these shapes and what the attention matrices lose at 5 bits are both unmeasured, and the second decides (ADR 0097 names the dense matrices as the next candidates).
- **The profile costs 1.5% at one user in this launch** (nothing at four and eight, 0.1% in the lost attempt): the phases it reports are accurate to about that.
- **The model of the token fits**: the prediction's split of a token, written from PERF-138 and PERF-126, held within its ranges everywhere but the minor phases (2.3 ms against 3.0 to 5.2), which are smaller than thought.

## Limits

One ring, one setting, three prompts, users on nodes 0 to U-1 only (so the eight hosting nodes also hold the rows); the profile is the session peer's, the owners' side is what they report; the PERF-145 comparison is with another launch and another fit of the same 5.04 bits (`:sq`); one launch of this attempt (the lost third gives a second reading of the speeds only); the owners' expert asks are not timed on their side. 34.2 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.99); the four attempts together at most USD13.73; billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD66.12 shown, 22.76 not yet taken off, 43.36 against 24.44 needed for an envelope of USD12.22). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, DELETE_COMPLETE; temporary role absent).
