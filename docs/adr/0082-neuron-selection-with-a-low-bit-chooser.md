# ADR 0082: compute only the neurons a 3-bit copy picks, and measure whether one user gets faster at no cost in the next word

Date: 2026-11-02. Status: **closed with the numbers ([PERF-121](../benchmarks/neuron-selection.md)); the decision rule below was written before the cloud run.** Laboratory only: no default, protocol or product behavior changes.
Builds on [ADR 0081](0081-activation-weighted-low-rank.md) (second part, [PERF-120](../benchmarks/neuron-predictors.md)) and [ADR 0078](0078-experts-on-two-owners.md).

## Why

PERF-120 found one predictor of the neurons an expert needs that meets the criterion fixed beforehand: a copy of gate and up at 3 bits a weight (groups of
32, 16-bit scale), used **only to rank the neurons**, while the 55% that rank highest are computed from the original BF16 weights. The expert's output is
12.1% off (the oracle 9.3%) and 69.6% of the bytes of a BF16 expert are read. That is an upper bound on the gain and it ignores the decoding of the copy, the
choice of the neurons, the irregular reads and the extra memory. The owner's question is whether one user gets faster, with the model itself untouched
(no quantization of what is computed) and no measurable loss in the next word. This ADR builds the owner side and fixes how it is judged.

## What was built (laboratory, owned pilot nodes only)

- `MESH_LAB_NEURON_SELECT=<bits>,<percent kept>` on an owner (job flag `neuron_select: [bits, percent]`, validated, the owner's state checked against it:
  setting, an expert built for every expert it holds, memory added, calls made). Off by default; honored only on an owned Linux pilot node.
- Per expert, at load (`crates/mesh-engine/src/bf16/select.rs`): the copy of gate and up (codes packed several to a 16-bit lane, so a vector of codes is read as
  words without unpacking; 3 bits: five groups to a lane), and the down matrix **neuron by neuron** (a transposed copy, in the split12 form when it qualifies).
  The dense matrices stay; the copy and the transposed matrix add 5.0 MB per expert at 3 bits (5.5 MB at 4), 2.6 GB to an owner that holds 512 experts.
- Per token (one token at a time; several tokens at once run the dense path): scores `|silu(g~) u~|` of the 1,024 neurons from the copy (input rounded to 16 bits,
  integer products per group), the best share, their exact gate and up rows, then the down rows of those neurons summed in blocks of 64 neurons in block order.
  Four phases of chunks that the caller and the engine's parked helpers claim in any order, so the result is the same for any number of threads and
  for concurrent callers (tested); a helper that comes late only means the caller does more of the chunks.
- Kernels with a scalar reference for each: scoring (AVX2), accumulation of split12 rows (bit-identical to the scalar chain at any escape rate), exact rows of a list.
  `select-bench` times the dense and the selected expert from memory.

## Bound of the gain, corrected

The 30% of PERF-120 counted BF16 bytes; the experts are resident in the split12 form (75.9% of those bytes). Against that, a call reads the copy (about
2.0 MB), 55% of gate and up (3.5 MB) and 55% of the transposed down matrix (1.7 MB): 7.2 MB against 9.55 MB, **25% fewer bytes**. Of the 11.9 ms the busiest
owner reads for one token with every expert on two owners (PERF-116) that is at most **3.0 ms of 34 ms, +9.7% tokens per second**, and only if every phase ran
at the speed of the dense kernel. It does not: the scoring is arithmetic, not only reading.

## Measured before the run (laptop, Intel i7-1355U, Windows; `select-bench`, 40 experts of 1024 x 2048 from memory, banks alive together, order rotated each round)

Not the cloud CPU and not decisive; it gated whether to spend cloud time. Paired time per expert call against the dense expert, 3 bits keeping 55%:
**1.18 (1 thread), 1.28 (2), 0.98 (4)**; 3 bits keeping 40%: 1.00, 1.09, 0.81. The first version of the kernels was 1.26-1.57 times slower; the changes that
helped were reading the down rows in blocks (a row at a time, sequentially) instead of by columns of tiles, the 16-bit-lane layout of the copy, the exact rows
of a list in one call with the next rows asked for in advance. Where the time goes at one thread (55%, microseconds of about 650): scores 220, exact rows 270,
down rows 145, choice 10, setup 11. The scoring is limited by arithmetic on this CPU; the cloud CPU (AMD EPYC 9R14) may do better, and thread wake-ups are cheaper
on Linux than on Windows. The owners of the baseline run four expert threads, so four threads is where the campaign looks.

## The run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-116 (every expert on two owners, the session peer using the second owners, four CPUs and four expert threads in each owner,
2,400 MiB budget for the decoded payload per 256 experts, so 5,120 MiB; owners admitted with 12 GiB because the copies add memory). One kit, owners restarted per
setting: **exact; 3 bits keep 55%; 4 bits keep 55%; 3 bits keep 40%; exact again**. For each:

1. the same text of the project's documents scored with teacher forcing (4,096 tokens, 3,584 scored positions) by one session peer: cost of each position and
   top choice, paired differences to the exact run with standard errors, as in [PERF-118](../benchmarks/approximate-experts.md);
2. one user, 8 generations of 32 tokens, three repetitions on different nodes (repetition `r` on node `r % 4`, prompt `r % 3`), the same repetitions in every setting.

Speed of a setting is compared repetition by repetition with the mean of the two exact runs on the same node and prompt. The two exact runs must agree to the bit
in cost and top choice at every position (they did in PERF-118).

## Decision rule (fixed before the run)

A setting is **adopted as a laboratory option** only if both hold:

- **Speed:** the mean over the three repetitions of its tokens per second over the mean of the two exact runs of the same repetition is at least **1.05**, and no
  repetition is below 1.00;
- **Cost in the next word:** the paired mean difference in cost per position (select minus exact, in nats) is at most **+0.010**, which is +1.0% in perplexity.

If speed is met and the cost is not, the setting is **not adopted** and the report gives the pair of numbers (what speed was bought at what cost). If speed is not
met, the idea is **closed with the numbers**, whatever the cost. Nothing here changes a default: an adopted option would still need the owner's decision, an
owner-side budget for the extra memory and its own accounting in the cache.

## Limits fixed in advance

One text, one model, one CPU family, three repetitions per setting, a single launch; the cost is measured on the owners' own selection with the same copy for every
token (no re-calibration); the speed includes the extra memory traffic and the extra threads' wake-ups of the whole mesh, not of one expert; the prompt of every
generation (a few tokens at once) runs dense; the copy is built at load by the plainest quantizer (uniform levels, group maximum), which a better one could improve.

## Result and decision

[PERF-121](../benchmarks/neuron-selection.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 3,584 scored positions and three repetitions of one user per setting, the two exact runs identical to the bit.
Speed over the exact runs: **0.838** (3 bits, 55% kept), **0.840** (4 bits, 55%), **0.902** (3 bits, 40%), every repetition below 1.00. Cost of the next word, paired: +0.0058 +- 0.0040,
+0.0053 +- 0.0036 and +0.0352 +- 0.0061 nats. **By the rule, the idea is closed on speed** (not adopted as a laboratory option, whatever the cost): the cost is met at 55% kept
(+0.5-0.6% in perplexity) and not at 40% (+3.6%), the speed is met nowhere. The expert phase of a token went from 15.7 to 22.3 ms instead of down by 3.0: a selected call took
406-450 microseconds against about 310 for the dense one, of which about 100 are fixed costs (waking helpers, choosing the neurons) and about 90 the separate stream of each kept neuron in
the down projection. Even at the node's streaming speed the byte count leaves at most +5-8% tokens per second, so no further kernel work is planned on this design. The code stays off by
default as a laboratory option; the finding that survives is that the model can keep 55% of an expert's neurons per token, chosen by a 3- or 4-bit copy, at no measurable cost in the next word.
