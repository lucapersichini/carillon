# With the 4/5 copy as the only form of an expert, an owner holds 2.17 GiB instead of 4.70 (0.46 of the exact owner's memory, 0.32 of the owner that keeps both), with the same logits and the same speed

2026-11-04, fifty-fourth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-147](performance-index.md). The eighth test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): until now an owner with the low-bit copy held the copy next to the BF16 weights (more memory than the exact owner, not less); the copy is what the experts are computed from, so the BF16 weights can go. Machine-readable summary: [low-bit-copy-only-results.json](low-bit-copy-only-results.json); the raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14), original BF16 OLMoE, every expert on two owners (512 on each), the defaults of ADR 0095, the glibc set, the `4/5` copy with the plain fit and the default plan (`one-row+2wakes`), of the committed tree `f0ddda4` (the 126 tests of the engine library passed on Linux first). The new laboratory switch, `MESH_LAB_LOWBIT_ONLY=1` (job field `lowbit_only`): each expert builds its copy and then drops its three BF16 matrices (their shapes stay); the bytes it reports are those of the copy; every call goes through the copy as before. Six blocks of owners, restarted between them, with the users on nodes 0 to U-1 started at the same instant (8 generations of 32 tokens, the prompt of user k being k mod 3), rounds 1, 2, 4, 1 and then 1, 4, 2, 1:

| Block | What the owner holds |
|---|---|
| E (`exact-1`, `exact-2`) | the BF16 weights, in the 12-bit split layout |
| B (`both-1`, `both-2`) | the BF16 weights and the copy (what PERF-145 and 146 ran) |
| S (`only-1`, `only-2`) | the copy alone |

Order E B S, then S B E: 24 rounds, nothing scored (the layout is the sixth test's `4/5`, whose quality is known). Per owner, at ready and at the end: the cgroup's anonymous, file and current memory and its peak, the process's peak RSS, the bytes the owner reports for its experts.

## Result 1: the checks

Every owner and user was as asked (the setting `4/5`, 512 experts held, `only` as the block said, the glibc binaries, 4 expert threads, the rows from the four owners); no problem in any of the 48 user runs. **The exact runs have the logits of the earlier campaigns (16 of 16) and the logits of the copy alone are the same as those of the copy next to the BF16 weights**, for every prompt, number of users and sweep (one hash for each of the three prompts).

## Result 2: the memory

Memory of one owner process (the mean of the four owners, the two blocks of each kind; GiB):

| | E exact | B both | S the copy alone | S over E | S over B |
|---|---:|---:|---:|---:|---:|
| Bytes the owner reports for its 512 experts | 4.514 | 4.514 | **1.891** | 0.419 | 0.419 |
| Anonymous memory at ready | 4.700 | 6.877 | **2.171** | **0.462** | **0.316** |
| cgroup memory now, at ready | 4.717 | 6.892 | 2.176 | 0.461 | 0.316 |
| cgroup peak (loading included) | 4.745 | 6.919 | **2.203** | 0.464 | 0.318 |
| Process peak RSS | 4.732 | 6.909 | 2.202 | 0.465 | 0.319 |

- **The memory comes back.** The owner with the copy alone holds 2.17 GiB, of which 1.89 are the copies of its 512 experts; the BF16 buffers of each expert are freed after its copy is built and the process does not keep them (the cgroup peak, loading included, is 2.20 GiB, below the exact owner's 4.75). Outside the experts an owner holds 0.19 GiB (exact) to 0.28 (copy alone), the dense rows and the working memory.
- **The page cache is negligible** (the cgroup's file memory is 0 to 0.013 GiB), so the anonymous memory is the owner's memory.
- Time from the start of the owners to the first round of users: E 14.1 s, B 23.1 s, S 22.5 s: building the copies of 512 experts costs about 9 s, and dropping the weights none.

## Result 3: the speed and the CPU

Tokens a second of each user, mean of the rounds (4 for one user, 2 for two and four, over both sweeps):

| Users | E | B | S | B over E | S over B | S over E |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36.94 | 47.00 | 47.01 | 1.272 | **1.000** | 1.273 |
| 2 | 24.21 | 32.66 | 32.51 | 1.349 | **0.995** | 1.343 |
| 4 | 15.14 | 21.37 | 21.39 | 1.411 | **1.001** | 1.413 |

The copy alone is as fast as the copy next to the BF16 weights, and the copy against the exact experts gives what PERF-146 measured (1.273, 1.348, 1.419). The owners' CPU over a whole block: E 85.1 and 85.2 s, B 55.1 and 54.6, S 55.0 and 54.8.

## Against the prediction written first (ADR 0097)

The prediction was in decimal GB; the measurement is in GiB (1 GiB is 1.074 GB).

| What | Predicted | Measured |
|---|---|---|
| Bytes reported for the experts: E and B / S | 4.81 GB / 2.03 GB (within 3%) | **4.85 GB / 2.03 GB** (4.514 / 1.891 GiB) |
| Anonymous memory at ready: E / B / S | 5.6 GB (4.9 to 6.6) / 7.6 (6.8 to 8.7) / 3.0 (2.5 to 4.3) | 5.05 GB / 7.38 GB / **2.33 GB** (S below its range) |
| S over E | 0.54 (0.42 to 0.75); at most 0.65: 70% | **0.462**; yes |
| cgroup peak of S below E's | 85% | **yes** (0.464) |
| S within 10% of B in time to ready | 80% | **yes** (22.5 s against 23.1) |
| S over B in speed | 1.00 (0.98 to 1.02) | **1.000 / 0.995 / 1.001** |
| B over E | 1.27 / 1.35 / 1.42 | **1.272 / 1.349 / 1.411** |
| Logits of S equal B's | 97% | **yes** |
| Exact logits as the earlier campaigns | 95% | **yes** (16 of 16) |

The risk I named, the allocator keeping the freed BF16 buffers, did not happen: the saving is larger than predicted.

## By the rules written before

- **Faithful and smaller**: the logits of S equal B's, S over B is at least 0.995 at every number of users (the rule: 0.98), and the anonymous memory is 0.462 of the exact owner's (the rule: at most 0.70). **The owner that runs a low-bit setting drops the BF16 weights**: an expert built with a low-bit setting now keeps only its copy by default (commit `2265a48`; `MESH_LAB_LOWBIT_ONLY=0`, job field `lowbit_only: false`, keeps the BF16 weights next to the copy for comparisons). The exact owner is unchanged.
- A number of bits stays the default of nothing: that needs the owner's decision on the quality and the rule of ADR 0095.

## What it means

- **Memory a node needs falls by more than half**: an OLMoE owner holds 512 experts in 2.2 GiB instead of 4.7, and all 1,024 experts of the model in about 3.8 GiB of copies; with every expert on two owners a ring of four holds the model in 2.2 GiB a node. The `4 vCPU / 32 GiB (AMD EPYC 9R14)` of these tests have 32 GiB. By the same arithmetic (5.04 bits a weight) a model of about 30 billion parameters needs about 19 GB of copies against about 61 GB in BF16 (an extrapolation: it has not run, and its quality at 4/5 is not measured).
- **Not changed**: the download and the disk. The owner still receives the BF16 shards and builds the copy at start (9 seconds for 512 experts). Shipping the copy instead of the BF16 weights would shrink the transfer by the same ratio (about 2.4 times).
- The next steps: the copy shipped to the owners instead of the BF16 weights; the Qwen adapter (the engine runs OLMoE only), then a Qwen model of about 30 billion parameters in BF16 and in 4/5.

## Limits

Four nodes; the memory measured is the owner's, not the session peer's (a session peer is a separate process with its dense matrices); users on nodes 0 to U-1 only; nothing scored; one launch; the copy is built from the BF16 weights at start, so a node still needs the BF16 shard on its disk and the memory for one expert's BF16 words while it builds. 41.2 minutes from the request of the stack to verified cleanup (compute, disks and endpoints at most USD0.91); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD79.69 shown, 25.67 not yet taken off, 54.02 against 11.34 needed for an envelope of USD5.67). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
