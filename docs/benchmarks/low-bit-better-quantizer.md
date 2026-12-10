# With the down matrix at 5 bits and gate and up at 4 the experts keep the model (+0.0003 nats, 5.04 bits a weight) and one user runs 1.28 times faster; the squared-error fit is worse than the plain one, and the loss sits in the down matrix

2026-11-04, forty-ninth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-142](performance-index.md). The third test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): after [PERF-141](low-bit-quality-and-speed.md) found that the plain quantizer at 4, 3 and 2 bits does not keep OLMoE's quality, a better quantizer and 5 bits, with the speed measured in the same launch. Machine-readable summary: [low-bit-better-quantizer-results.json](low-bit-better-quantizer-results.json); the raw files stay in ignored local storage.

## What was run

The method and the ring of [PERF-141](low-bit-quality-and-speed.md): four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the original BF16 OLMoE in the 12-bit split layout, every expert on two owners, the glibc set, persistent TLS, the binaries of the committed tree `6a679a0`. The kit is the current kit of the ring of four (PERF-141's), with the list of settings changed.
At each of ten settings the four owners were restarted, a session peer on node 0 scored the **same 2,240 positions of the same text as [PERF-118](approximate-experts.md)** (cost `-log p(word)` and top choice for each), and one user generated 8 times 32 tokens with each of three prompts (the speed). The settings, in the order run: **exact; `4`; `4:sq`; `5:sq`; `5/4:sq`; `4/5:sq`; `4/3:sq`; `3/4:sq`; `3:sq`; exact again.** A setting is the bits of the gate and up matrices, then (after a slash, when it differs) the bits of the down matrix, then `:sq` if the scale of each group of 32 weights is fitted to the squared error of the group instead of being taken from its largest weight (the plain quantizer of PERF-141). Every expert of the 16 layers is computed whole from a copy at those bits (one 16-bit scale per group, the input at 16 bits); the attention, the dense matrices and the head stay BF16, and the owners keep their BF16 weights as well, so the memory is not saved here. The new kernel reads 5 bits (three groups to a 16-bit lane, 6.08 bits a weight including the scales and the padding; 4 bits are 4.50, 3 bits 3.92). Each owner reported its setting back (as text) and that it had built a copy of all 512 experts it holds, and the job checked that the copies computed something (about 107,000 calls an owner in every setting).

## Result 1: the exact runs and the plain 4 bits are the earlier ones, to the bit

The two exact runs are identical to the bit, identical to the exact run of PERF-118 (largest difference between the costs of a position 0.0) and the six exact speed runs have the logits of the earlier campaigns (6 of 6). **The plain 4-bit setting gives the same 2,240 costs, to the last bit, as the 4-bit run of PERF-141** (hash `29abc93d60860995` in both): the code that was added changed nothing for the plain quantizer.

## Result 2: the quality

Cost of a word under the model, paired against the exact run over the same 2,240 positions (the exact run: 5.682 nats, perplexity 293 on this text):

| Setting (gate and up / down) | Bits a weight | Cost against exact (nats, ± standard error) | 95% interval | Perplexity over exact | Same top choice as exact | Keeps the model |
|---|---:|---:|---|---:|---:|:--:|
| Exact | 16 (12.03 split) | 0 | | 1.000 | 100% | |
| `4` (plain, as PERF-141) | 4.50 | +0.0635 ± 0.0145 | +0.035 to +0.092 | 1.066 | 82.4% | no |
| `4:sq` | 4.50 | **+0.0899 ± 0.0175** | +0.056 to +0.124 | 1.094 | 82.4% | no |
| **`5:sq`** | 6.08 | **+0.0021 ± 0.0032** | -0.004 to +0.008 | 1.002 | 93.6% | **yes** |
| `5/4:sq` (5 bits for gate and up, 4 for down) | 5.54 | +0.1305 ± 0.0226 | +0.086 to +0.175 | 1.139 | 83.6% | no |
| **`4/5:sq`** (4 bits for gate and up, 5 for down) | **5.04** | **+0.0003 ± 0.0044** | -0.008 to +0.009 | **1.000** | 90.5% | **yes** |
| `4/3:sq` | 4.38 | +0.2746 ± 0.0306 | +0.215 to +0.335 | 1.316 | 67.6% | no |
| `3/4:sq` | 4.04 | +0.0953 ± 0.0165 | +0.063 to +0.128 | 1.100 | 77.6% | no |
| `3:sq` | 3.92 | +0.2998 ± 0.0313 | +0.238 to +0.361 | 1.350 | 65.9% | no |

The rule (at most +0.03 nats and the upper end of the 95% interval below +0.05): **two settings keep the model, `4/5:sq` (5.04 bits a weight, +0.0003) and `5:sq` (6.08, +0.0021).** Against the 12.03 bits of the split layout `4/5:sq` is 2.4 times fewer bytes (3.2 times against plain BF16); the copies an owner holds are 2.03 GB, against 4.8 GB.

Paired differences between settings, which tell which change does what (cost in nats, ± standard error, 95% interval):

| Change | Difference |
|---|---|
| the squared-error fit, 4 bits (`4:sq` - `4`) | **+0.0265 ± 0.0065** (+0.014 to +0.039): worse |
| down matrix 4 to 5 bits, gate and up at 4 | **-0.0896 ± 0.0169** (-0.123 to -0.057) |
| down matrix 4 to 5 bits, gate and up at 5 | **-0.1284 ± 0.0223** (-0.172 to -0.085) |
| down matrix 4 to 3 bits, gate and up at 4 | +0.1847 ± 0.0188 (+0.148 to +0.222) |
| gate and up 4 to 3 bits, down at 4 | +0.0054 ± 0.0078 (-0.010 to +0.021): nothing measurable |
| gate and up 4 to 5 bits, down at 5 | +0.0018 ± 0.0036 (-0.005 to +0.009): nothing measurable |
| gate and up 4 to 3 bits, down at 3 | +0.0251 ± 0.0079 (+0.010 to +0.041) |
| gate and up 4 to 5 bits, down at 4 | **+0.0406 ± 0.0076** (+0.026 to +0.056): worse, not understood (below) |

Where the cost sits: with the down matrix at 4 bits or fewer, a few positions carry the whole excess. The worst 5% of the 2,240 positions add 111% to 146% of it at 4 bits (plain and fitted) and at 5/4, 118% at 3/4, 73% to 77% at 3 bits for the down matrix, and one position costs +9 to +19 nats more than under the exact model. With the down matrix at 5 bits there is no such position: the worst single one costs +0.8 nats (`5:sq`) and +1.8 (`4/5:sq`).

## Result 3: the speed

Tokens a second of one user (three runs, one for each prompt), and the speed over the mean of the two exact settings (35.61; the two agree to 0.2%):

| Setting | Prompt 0 | Prompt 1 | Prompt 2 | Mean | Over exact | Owner copies (GB) |
|---|---:|---:|---:|---:|---:|---:|
| Exact | 36.51 | 34.55 | 35.89 | 35.65 | 1.00 | |
| `4` | 47.25 | 44.37 | 46.46 | 46.03 | 1.293 | 1.81 |
| `4:sq` | 47.32 | 44.42 | 46.23 | 45.99 | 1.292 | 1.81 |
| `5:sq` | 45.12 | 42.43 | 44.01 | 43.85 | **1.232** | 2.45 |
| `5/4:sq` | 45.68 | 43.11 | 44.77 | 44.52 | 1.250 | 2.23 |
| **`4/5:sq`** | 46.69 | 43.92 | 45.85 | 45.49 | **1.278** | 2.03 |
| `4/3:sq` | 47.51 | 44.25 | 46.51 | 46.09 | 1.294 | 1.76 |
| `3/4:sq` | 47.62 | 44.77 | 46.74 | 46.38 | 1.302 | 1.63 |
| `3:sq` | 47.80 | 45.12 | 46.87 | 46.60 | 1.309 | 1.58 |
| Exact again | 36.56 | 34.73 | 35.39 | 35.56 | 1.00 | |

The speed does not depend on the fit and hardly on the bits: from 3 to 5 bits it goes from 1.31 to 1.23. The kernel and the rest of the token set the time, as in PERF-140 and PERF-141.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| Exact runs identical, equal to PERF-141's and PERF-118's | 95% | **yes** |
| Plain `4` equal to PERF-141's run, hash and all | 95% | **yes** |
| `4:sq` | +0.058 (0.045 to 0.064) | **+0.0899**: outside, and worse than plain `4` |
| `:sq` better than plain by the rule | 35% | **no** (+0.0265, worse) |
| `5:sq` | +0.015 (0.006 to 0.030) | **+0.0021**: below the range |
| `5:sq` keeps the model | 85% | **yes** |
| `5/4:sq` (5 bits gate and up, 4 down) | +0.029 (0.015 to 0.048) | **+0.1305**: far above |
| `4/5:sq` | +0.044 (0.025 to 0.060) | **+0.0003**: far below |
| `5/4:sq` keeps / `4/5:sq` keeps | 45% / 12% | **no / yes** |
| `5/4:sq` costs less than `4/5:sq` | 65% | **no** (the opposite, by 0.13 nats) |
| `3:sq`, `4/3:sq`, `3/4:sq` | +0.205, +0.11, +0.15 | +0.2998 (above the range), +0.2746 (above), +0.0953 (just below) |
| Speed, exact | 36.5 (33 to 40) | **35.61** |
| Speed over exact: `4` / `4:sq` / `5:sq` / `5/4:sq` / `4/5:sq` | 1.285 / 1.285 / 1.25 / 1.26 / 1.27 | **1.293 / 1.292 / 1.232 / 1.250 / 1.278** |
| Speed over exact: `3:sq` / `4/3:sq` / `3/4:sq` | 1.28 to 1.30 | 1.309 / 1.294 / 1.302 |
| The two exact runs within 3% | 85% | yes (0.2%) |
| Owners started each setting within 300 s | 90% | yes (46 to 51 s) |

**What was wrong in the prediction.** I scaled the cost with the squared error of the output of an expert on authored (iid) weights, taken from the bench: there the fit lowers the error by 3% and the gate and up matrices count more than the down one. On the real weights the fit does the opposite and the down matrix is what matters. The speed predictions were right to within 3%.

The rules written beforehand:

- **Keeps the model** (at most +0.03 nats and the upper end of the 95% interval below +0.05): `4/5:sq` and `5:sq` do.
- **The fit is better than plain** (`4:sq` against `4` at most -0.004 with the upper end of the interval below 0): **no**. By the rule the plain fit stays and `:sq` is dropped as the general quantizer.
- **Fewest bytes of those that keep the model:** `4/5:sq`, 5.04 bits a weight against 6.08 (more than 0.2 bits apart), so it is the first candidate for the speed test end to end on the ring of sixteen, with the copy as the only form (the BF16 weights dropped); `5:sq` is the second. Speed: 1.278 and 1.232, both over 1.10, the exact runs within 3% (0.2%).

## What it means

- **The experts can be stored at about 5 bits a weight without losing anything that this test sees**, with gate and up at 4 bits and the down matrix at 5: perplexity ×1.000 against exact, the same top word as exact in 90.5% of the positions (the rule uses the cost, not the top word). One user runs 28% faster with the BF16 weights still resident, and the copies are 2.4 times smaller than the split layout.
- **The quality sits in the down matrix.** Giving it a fifth bit takes off 0.09 to 0.13 nats; taking a bit off the gate and up matrices costs +0.005 ± 0.008 (nothing measurable) from 4 to 3 bits. A few positions are ruined when the down matrix is rounded to 4 bits or fewer (a single position +9 to +19 nats). A reading, not a measured cause: the down matrix reads the product of gate and up, where a few very large entries may exist.
- **Fitting the scale to the squared error hurts.** It shrinks the scale of a group below what its largest weight needs, so the largest weights are clipped, and the largest weights are the ones that count. On authored weights the same fit gains 3%, which says that the weights' own error is no guide to what the model loses. The plain quantizer (scale from the largest weight) is the one to keep.
- **Gate and up 4 to 5 bits at 4 bits for down costs +0.04 ± 0.008, not understood.** With more bits on gate and up the model gets worse by this amount in the arm whose cost is carried by a few positions (`5/4:sq` is worse than `4:sq` and than `3/4:sq`). I have no cause. It does not touch the candidates (with the down matrix at 5 bits no position is ruined and the gate and up bits change nothing, +0.0018 ± 0.0036), but it is a warning not to read the arms with a 4-bit down matrix as a curve.
- **The speed is the kernel's.** From 3 to 5 bits the gain only goes from 1.31 to 1.23; to go further the kernel has to change (an AVX-512 integer path, one wake of the helpers for the two phases), as the owner's order says after the quality.
- **Untested ideas the numbers point at** (each is a setting of the same test, nearly free once a stack stands): the plain fit with the candidate (`4/5` without `:sq`, which should be as good or better and builds five times faster); 3 bits for gate and up with 5 for down (4.64 bits a weight; 3/4 against 4/4 already says gate and up lose nothing at 3 bits); gate and up at 2 bits; the largest weights of the down matrix kept at more bits so that the down matrix can be 4 bits.

## Limits

One text of technical prose cut into pieces (2,240 positions), one model, the original OLMoE only; the cost of the settings with a 4-bit or smaller down matrix is carried by a few positions, so its intervals are less reliable than their width says. The speed is one user on four nodes with the BF16 weights still resident (the memory not saved, the ring of sixteen and several users not measured), three runs a setting. The text is scored with teacher forcing, so the quality is the next-word cost, not generation quality or any task.
**This launch was interrupted once:** the cloud login expired at 07:23 UTC, five minutes after the stack was requested, during the staging, and the campaign could not clean up or go on. The stack stood idle for 7.7 minutes until the owner approved a new login; the campaign was then resumed on the same stack (the archive already uploaded, the node already initialised, the others staged), not launched again. 70 minutes from the request of the stack to verified cleanup, compute, disks and endpoints at most USD1.53 (about USD0.17 of it the idle stack); billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD85.43 shown, 36.37 not yet taken off, 49.06 against 11.34 needed for an envelope of USD5.67). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
