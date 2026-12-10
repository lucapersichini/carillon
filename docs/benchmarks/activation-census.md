# How much of an expert could be left out, and what would it cost?

2026-11-01, twenty-fifth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-115](performance-index.md). Every exact way of reading fewer bytes of an expert has been closed by data ([PERF-101](weight-census.md)):
what is left is to leave out what does not matter for this token, which is an approximation. [ADR 0077](../adr/0077-activation-census-of-the-experts.md)
adds a laboratory census that counts, for every expert call, how much of the activation (the columns of the down projection) and of the input
(the columns of the gate and the up projections) could be left out for a given share of its energy, and how far the output of the expert would
move. This campaign runs it on the real model. It measures the standard basis; it changes no result.
Machine-readable summary: [activation-census-results.json](activation-census-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, original BF16 OLMoE in one shard of 256 experts per node, kit revision `e1240b2`, the four owners with the census
on (`MESH_LAB_ACTIVATION_CENSUS`). One user at a time, eight rounds, each on the next node with the next of the eight prompts of the batch example,
32 tokens each: **38,144 expert calls, 2,384 in each of the 16 layers.** For each call and each of five shares of the energy (0.1%, 1%, 5%, 10%
and 20% of the sum of squares), the entries of smallest magnitude that together hold at most that share are left out, the output of the
expert is computed again with the real projections, and its distance to the exact output over the norm of the exact output is recorded. The
owners are slower with the census on, so nothing here is a speed.

## Result 1: part of an expert carries very little

Share of the energy left out and what it leaves out, mean over the 38,144 calls (the expert output's relative distance to the exact one; largest in brackets):

| Share of the energy | Neurons of the activation left out | Output moves by | Input entries left out | Output moves by |
|---:|---:|---:|---:|---:|
| 0.1% | 25.6% | 3.1% (5.8%) | 15.1% | 3.6% |
| 1% | 46.3% | 9.8% (16.6%) | 30.3% | 11.4% |
| 5% | 67.1% | 22.0% (31.1%) | 49.1% | 25.5% |
| 10% | 77.1% | 31.2% (46.7%) | 60.1% | 36.7% |
| 20% | 86.9% | 44.1% (69.7%) | 72.8% | 52.7% |

About half of the 1,024 neurons of an expert hold 1% of the energy of the activation, and a third of the 2,048 entries of its input hold 1% of
the energy of the input. It is much the same in every layer (the neurons left out at 1%: 43-50%, the input entries 27-36%; the input is sparsest in the
first layer and least in the last), and the share per call is concentrated (at 5%, 95% of the calls leave out 50-80% of the neurons).

## Result 2: but the output moves as the square root of the energy

The relative distance of the output to the exact one is the square root of the share of the energy left out: 3.1%, 9.8%, 22.0%, 31.2% and
44.1% against 3.2%, 10%, 22.4%, 31.6% and 44.7%. The columns of the down projection act like independent directions, so what is left out is
not made up for by the rest. On the input side, where the activation is then computed from the changed input, it is 10-20% worse. The largest
errors of the input side exceed 100% in some calls (not examined; probably calls whose exact output is small).

So the usable range is the first row or two: leaving out 0.1% of the energy gives an output about 3% off, 1% gives about 10% off. For comparison,
the rounding of a weight to BF16 is at most 0.4% of its value.

## Result 3: bytes not read, as an upper bound

The down projection is a third of an expert's bytes and the gate and the up two thirds; stored by columns, leaving a column out would leave
its bytes unread. Upper bounds on the share of an expert's bytes not read, and what that would save of the 19.0ms per token in which the
busiest owner reads its experts (PERF-114), before the cost of a kernel that skips columns:

| Share of the energy | Activation only: bytes not read | Saves at most | Input only: bytes not read | Saves at most |
|---:|---:|---:|---:|---:|
| 0.1% | 8.5% | 1.6ms | 10.1% | 1.9ms |
| 1% | 15.4% | 2.9ms | 20.2% | 3.8ms |
| 5% | 22.4% | 4.2ms | 32.7% | 6.2ms |

The two sides were not measured together, so no combined figure is claimed; added without interaction they would give 18.6% at 0.1% of the
energy (about 3.5ms, +10% of speed, each side's output 3-4% off) and 35.6% at 1% (about 6.8ms, +20%, each side's output about 10% off). The input side
needs no predictor, because the input is known before any weight is read; the activation side only saves the down projection unless a predictor
guesses which neurons will be small.

## What this means

- **The idea is not dead:** there is a lot that carries almost no energy, and the shares are stable across layers and prompts.
- **It is approximate and the error is not small.** Reading 18% fewer bytes costs an output of each expert 3-4% off, and 35% fewer costs about 10%;
  whether that is tolerable depends on how it propagates through 16 layers to the logits, which this census does not measure.
- **The lossless layout already took 25% of the bytes at no error** (ADR 0069), and each expert on a second owner would save about 7ms at no
  error for twice the RAM (ADR 0078). The approximation is only worth it if it stays well under a few percent of end-to-end error.
- **The next measurement is the end-to-end one:** zero the entries in the real path (no faster kernel yet) and compare the tokens and the logits
  with the reference over many tokens. It needs the owner's decision to leave the rule of the original BF16 and the bit-identical logits for a
  laboratory test.

## Limits

One campaign, four nodes of one AMD type on Linux; eight short English prompts of 32 tokens, so 38,144 calls of a handful of subjects. The error is
that of one expert's output, not of the logits. Thresholds on the share of energy, not on a fixed magnitude; the energy of the input is that of the
vector after normalization. The bytes are upper bounds that assume the matrices stored by columns and perfect skipping. 25.2 minutes from launch to
verified cleanup (compute upper bound about USD0.51); the free-credits ceiling was checked before launch (USD123.66 remaining, spend not yet posted
estimated at USD38.68, campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no
stack, temporary role deleted.
