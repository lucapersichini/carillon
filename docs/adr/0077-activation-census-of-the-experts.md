# ADR 0077: count how much of an expert could be left out (activation census), without changing any result

Date: 2026-11-01. Status: accepted as a laboratory measurement; no behavior of the engine, the protocol or the defaults changes.
Builds on [ADR 0068](0068-lossless-weight-representation-limits.md) (what the weights allow without loss) and
[PERF-101](../benchmarks/weight-census.md).

## Why

An expert is read from memory in full for every token (about 9.5MB, 0.3ms), and reading is what a token costs. Every exact way of reading
fewer bytes has been closed by data: equal values (PERF-101: the index costs more than the value), a smaller lossless layout (25% taken,
34% is the ceiling). What is left is to read less *because it does not matter for this token*. Two places could allow it:

- **The activation.** After `silu(gate) * up` an expert holds one value per neuron (1,024) and the down projection reads one column of
  its matrix for each. A neuron whose value is small adds little to the output.
- **The input.** The gate and the up projections read one column for each of the 2,048 entries of their input. This is known before any
  weight is read, so no predictor is needed: a small entry adds little to the output.

Whether either is worth anything depends on how the values are distributed in OLMoE, which has never been measured (the documents
mention intermediate activations only for privacy). The owner asked to question the form of the data as well (the matrix, the vector),
since the weights could be loaded into any shape that costs less to use; this census gives the number every such idea starts from.

## What

An opt-in switch on an owned pilot owner (`MESH_LAB_ACTIVATION_CENSUS`, job flag `activation_census`). After an expert call has produced
its result, the engine computes for five shares of energy (0.1%, 1%, 5%, 10%, 20% of the sum of squares), for the activation and for the
input separately, the entries of smallest magnitude that together hold at most that share; it then recomputes the expert's output
without them, with the real projections, and records per layer how many entries that was and how far the output moved (distance to
the exact output over its norm: mean and largest). A histogram keeps the spread across calls at 5%. The result is reported in the
owner's final statistics. The census slows the owner (it is a measurement run, not a speed run) and never reaches a result: a test
checks that the output is bit-identical with it on and off, and that the census' own recomputation reproduces the output.

## Measured

[PERF-115](../benchmarks/activation-census.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 38,144 expert calls of the real model on eight prompts: about half of the
neurons of an expert hold 1% of the energy of its activation and a third of its input entries hold 1% of the energy of the input, the same in every
layer. But the output of the expert moves as the square root of the energy left out (3.1% for 0.1%, 9.8% for 1%, 22% for 5%), so the usable range
is small: leaving out 0.1% of the energy would not read 8.5% (activation) and 10.1% (input) of an expert's bytes, 1% would not read 15.4% and
20.2% (upper bounds, the two not measured together). Whether an output a few percent off per expert is tolerable depends on the logits, which
the census does not measure.

## What it does not decide

- It measures the standard basis. The model is one of many exactly equivalent forms (the hidden vector can be rotated and the rotation
  folded into the weights; neurons can be permuted; the up and down of a neuron can be scaled in opposite ways), and a form in which
  the entries are more concentrated would skip more. Folding a rotation into BF16 weights gives numbers BF16 cannot hold, so it costs
  either bytes (F32) or a new rounding error, and it would break the rule that the weights stay the original BF16 and the logits
  bit-identical. Whether a better basis exists is decided by the spectrum of the inputs, which this census does not measure; it is
  worth measuring only if the standard basis turns out to be poor but not hopeless.
- Skipping anything is an approximation. Using it is a decision for the owner about the rule of the original BF16 and the bit-identical
  logits, and it needs a check against the independent F32 reference. To turn skipped entries into skipped bytes the matrix would also
  have to be stored by columns, which changes the order of the sums.
- Exact skipping is out of reach in this dimension: bounds that hold for every input (Cauchy-Schwarz) are far looser than the typical
  size of a product of two vectors of 2,048 entries.

## Decision

The census is added as a laboratory switch with tests. Its numbers (above) keep the idea alive without making it attractive: the next measurement
is the end-to-end one (the entries zeroed in the real path, tokens and logits against the reference), which needs the owner's decision to leave
the rule of the original BF16 and the bit-identical logits for a laboratory test.
