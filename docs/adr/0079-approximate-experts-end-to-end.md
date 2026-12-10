# ADR 0079: what leaving out the small entries of an expert costs in the logits, measured end to end on real text

Date: 2026-11-01. Status: measured ([PERF-118](../benchmarks/approximate-experts.md)); the exact path stays the only default and the
original BF16 rule is not changed by this ADR. Builds on [ADR 0077](0077-activation-census-of-the-experts.md) and
[PERF-115](../benchmarks/activation-census.md).

## Why

PERF-115 counted, for 38,144 real expert calls, how much of an expert could be left out and how far one expert's output moves when it is
(it moves as the square root of the energy left out: 3.1%, 9.8%, 22% for 0.1%, 1%, 5%). It did not measure what matters: the logits. Sixteen
layers of eight experts each add their errors to the residual stream, and a model can be insensitive to an error that looks large per expert
(many of its neurons are redundant) or sensitive to one that looks small (the same direction is wrong in every layer). Nobody knows which until
a text is run through the real model. Without that number the whole family of "read fewer bytes because it does not matter" ideas (activation
sparsity, input sparsity, low rank) has no quality side, and the owner cannot decide whether to drop the bit-identical rule for any of it.

The owner asked for speed of one user first and asked to question everything about how the weights are represented; this ADR makes the
approximate path measurable without making it a product behavior.

## What

Two laboratory switches on an owned Linux pilot node, both off by default:

- **The owners leave entries out** (`MESH_LAB_SKIP_ACTIVATION`, `MESH_LAB_SKIP_INPUT`, job flags `skip_activation`, `skip_input`, an index 0 to 4
  into 0.1%, 1%, 5%, 10% and 20% of the energy). In every expert call the entries of smallest magnitude that together hold at most that share
  of the sum of squares of the input of the expert (the gate and up columns it would not read) or of its activation (the down columns) are
  set to zero before the projections. `mesh_engine::bf16::approx` is the only place where the engine gives up the bit-identical result on
  purpose; it is thread-local when a test asks and process-wide when an owner is told, and the owner reports the setting it runs in its state,
  which the job checks against what the spec asked. The entries are zeroed, not skipped: nothing is read faster. The test measures quality;
  the speed gain of not reading them is bounded by PERF-115 (at most 1.6 to 6.2 ms of the 19 ms per token the busiest owner reads).
- **The session peer scores a text instead of generating** (`MESH_LAB_TEACHER_TEXT`, `MESH_LAB_TEACHER_TOKENS`, job flag `teacher_tokens`).
  The text is cut into chunks of 64 tokens; for each chunk the model gets the first 8 as a prompt and is fed the next 56 as they are in the text
  (`GreedyModel::generate_teacher`, teacher forcing), and the cost of each of the 56 next tokens under the model, `-log p(token)`, and the model's
  top choice at that position are recorded. The mean cost gives the perplexity; the same text through the same mesh at several settings gives a
  paired difference per position (a mean and a standard error), and the top choices give how often the approximate model would have generated
  what the exact model would. Chunks make the cost of a long text bounded (a chunk is 56 steps) and independent of the 128-token prompt limit.

The text is made by `benchmarks/teacher-text.py` from the project's own English documents (one sentence in twelve of `docs/adr` and
`docs/benchmarks`, no identifiers of the cloud account); it is technical prose, so the absolute perplexity is higher than on ordinary
English, but every setting scores the same tokens, so the comparison between settings does not depend on it. Its SHA-256 is in the results.

## How it is tested

Unit: with nothing left out the result is bit-identical to the exact path; more left out moves the output further; the threaded and the
sequential expert paths agree with each other under every setting; the setting of a thread wins over the process's and ends cleanly. The
teacher-forced generation feeds the forced tokens and returns the logits it would have computed (16 generation tests). The cost of a position
is checked against a closed form (four equal logits cost ln 4; a sure token costs nothing; large logits do not overflow). The job validates
every flag, the owner's reported setting against the spec, and the score of the text (chunks, positions, finite cost, a cost and a top choice
for each position).

Cloud: the mesh of PERF-112 to PERF-115 (four `4 vCPU / 32 GiB (AMD EPYC 9R14)`), 2,560 tokens of the text (40 chunks, 2,240 positions) scored at eleven settings with
the owners restarted for each: exact; the activation at 0.1%, 1%, 5%, 10% and 20%; the input at 1%, 5% and 10%; both at 5%; exact again. The two
exact runs must agree to the bit.

## Measured

[PERF-118](../benchmarks/approximate-experts.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 2,240 positions of a text of the project's documents, eleven settings, the two exact
runs identical to the bit. **Leaving out the neurons that hold the smallest 1% of the energy of the activation (46.3% of them) cannot be told from
exact in the cost of the next word** (+0.0016 ± 0.0043 nats, +0.16% of perplexity); at 0.1% (25.6%) -0.0014 ± 0.0022; at 5% (67.1%) +0.0546 ± 0.0090
(+5.6%), at 10% +12.7%, at 20% +35.9%. The input side is worse: 1% of its energy already costs +5.6%, 10% +15.0%; activation 5% with input 5% +8.9%.
The model's top choice differs from the exact run's in 3.8% of the positions at activation 0.1% and 8.5% at 1%. Zeroing is not skipping: a scored
position took 0.0400 s exact and 0.0416-0.0437 s approximate.

## Decision

The rule that decides it was: an approximation is worth an owner's decision only if its paired cost is small against what the owner would gain. The
cost is small where it is free (activation, up to 1% of the energy), and the gain without a prediction of the active neurons is small too: the down
columns alone, at most 15.4% of an expert's bytes, at most 1.8ms of 34ms with every expert on two owners (2.9ms of 41 without), for a kernel that
skips columns and for words that differ in 8.5% of the positions. **That is not worth building on its own**, and the exact path stays the only path of
the product. What the measurement does show is that about half of the neurons of an expert are not needed for the next word, so the question that
matters moves to whether the active neurons can be predicted by a summary much smaller than the gate (up to 46.3% of an expert's bytes at 1%, an
upper bound with the oracle of this test): [ADR 0081](0081-activation-weighted-low-rank.md). Dropping the bit-identical rule for a version of the mesh
remains the owner's decision; nothing here takes it.
