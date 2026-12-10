# ADR 0080: spectrum census of the weights (how low-rank, Toeplitz or circulant the real matrices are)

Date: 2026-11-01. Status: accepted as a laboratory measurement; no behavior of the engine, the protocol or the defaults changes. Builds on
[ADR 0068](0068-lossless-weight-representation-limits.md), [ADR 0077](0077-activation-census-of-the-experts.md) and
[PERF-101](../benchmarks/weight-census.md).

## Why

The owner asked to question the form in which the weights are stored: a matrix could be replaced by something that has fewer numbers and still
does the same job. Three families were proposed in the owner's notes, each cuts the bytes read per token only if the real matrices have the
structure it needs:

- **Low rank** (SVD, and its activation-weighted form): `W` of 1,024 x 2,048 becomes `A` (1,024 x k) times `B` (k x 2,048); it reads
  `k (1,024 + 2,048)` numbers instead of `1,024 x 2,048`, so it pays only below `k = 683`, and at `k = 128` it would read 19% of the bytes. It works
  if the singular values fall fast. For trained transformer weights the usual finding is that they do not (the spectrum is wide and flat
  at the tail), but nobody had measured OLMoE's, and the question is per kind of matrix (the 64 experts, the attention).
- **Toeplitz** (constant along diagonals, `2n - 1` numbers instead of `n^2`) and **circulant** (`n` numbers, a multiplication by FFT).
  A trained matrix has no reason to be Toeplitz; the share of its energy on the best Toeplitz approximation says how far it is.
- **Exact structure that survives permutations**: not measured here; the equivalence classes of the model (permuting neurons, scaling
  up/down, rotating the hidden basis) were examined separately and change nothing about the bytes.

Whether any of these is worth building depends first on one number per matrix: the share of the energy (sum of squared singular values)
that the best rank-`k` approximation keeps. That number does not need a model run, only the weights, and it bounds from above the quality of
every low-rank scheme: an error of `sqrt(1 - E(k))` on the matrix.

## What

`spectrum-census` (an example of `mesh-model`, built with `faer-cpu`; `mesh_engine::singular_values` is the one new function of the engine,
an SVD of an `f32` matrix through `faer`): for a fixed sample of tensors of an original BF16 checkpoint, read in place one tensor at a time,
it reports for each matrix the captured energy `E(k)` at `k = 8, 16, ... , 1024`, the relative Frobenius error `sqrt(1 - E(k))`, the bytes of the
two factors of a rank-`k` product against the dense matrix, the smallest rank for 90%, 99% and 99.9% of the energy, the stable rank
`sum s_i^2 / s_1^2`, the share of the squared norm kept by the best Toeplitz approximation (the mean along every diagonal) and, for square
matrices, by the best circulant one; per kind of matrix the median, minimum and maximum are added. Tests check the closed forms (a rank-3
matrix keeps all its energy at `k = 3`; a circulant matrix is also Toeplitz and keeps all of it; a random one keeps almost none), cross-checked
against numpy on two matrices.

The cloud job (`spectrum` action of `resident_job.py`) runs it on the coordinator over the raw checkpoint it already holds, before the mesh
starts: 16 layers x (8 experts x gate, up, down + attention q, k, v, o) = 448 matrices, four threads. It reads the weights in place, runs no
inference and writes only its result; the weights stay in the owned cloud and only the statistics leave it.

## Measured

[PERF-117](../benchmarks/spectrum-census.md), 448 matrices (16 layers x 8 experts x gate, up, down + q, k, v, o) of the real checkpoint, 44 seconds on the
coordinator of a four-node campaign. **Low rank does not pay:** a rank that reads 19% of the bytes of an expert matrix keeps 35-42% of its energy
(a matrix off by 76-81%), 38% of the bytes keeps 56-62%, and 90% of the energy takes a rank of 610-643, which reads 89-94% of the bytes; 99% takes
925-935 of at most 1,024, more than the matrix. The attention matrices are a little better for q and k (90% at rank about 560-600, half of the energy at
rank 128) and worse for v and o (90% at 850-910). The stable rank is small (59-208) but the tail is wide. **Toeplitz and circulant keep what a random
matrix keeps** (0.00096-0.00098 and 0.00146-0.00147 of the energy against 0.00098 and 0.00146 for random entries, circulant 0.00049 against 0.00049):
there is no diagonal structure. The one exception is the q and k of layer 0 (and less layer 1), which are low-rank (99% of the energy at rank 252-301,
a saving of about 12MB of the 1.8GB read per token).

## Decision

The weight-space forms are closed by the number: SVD of the weights, Toeplitz and circulant do not reduce the bytes read per token for OLMoE, the one
niche (layer 0 q and k) is worth 0.6% of a token. What stays open is the data-aware form: a truncation judged on the inputs the model really produces
(activation-weighted SVD, input covariance), which needs a run of the model and is the follow-up of this census; its starting point is the sparsity of PERF-115
and the end-to-end cost of ADR 0079.
