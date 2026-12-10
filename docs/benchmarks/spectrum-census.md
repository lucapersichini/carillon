# The weights are neither low-rank nor Toeplitz: the spectrum of OLMoE's matrices

2026-11-01, indexed as [PERF-117](performance-index.md). The owner asked to question the form in which the weights are stored, and the
notes shared for the purpose proposed three families: low rank (a matrix as the product of two thin ones, SVD or its activation-weighted
form), Toeplitz (constant along diagonals) and circulant (a multiplication by FFT). Each cuts the bytes read per token only if the real
matrices have the structure it needs, and that is a question about the weights alone: how much of the energy (the sum of the squared
singular values) the best rank-`k` approximation keeps, and how much the best Toeplitz or circulant approximation keeps.
[ADR 0080](../adr/0080-spectrum-census-of-the-weights.md) measures it. Machine-readable summary:
[spectrum-census-results.json](spectrum-census-results.json) (every matrix); the raw file stays in ignored local storage.

## What was run

`spectrum-census` (kit revision `21d2087`) on the coordinator of a four-node `4 vCPU / 32 GiB (AMD EPYC 9R14)` campaign, before its owner started, four threads, over
the original BF16 checkpoint it had converted from: **448 matrices**, 44 seconds. For each of the 16 layers: the gate, up and down projections of
8 experts (ids 0, 9, 18, ..., 63; 1,024 x 2,048 for gate and up, 2,048 x 1,024 for down) and the attention q, k, v and o projections
(2,048 x 2,048). Per matrix: the captured energy `E(k)` at `k` = 8 to 1,024, the smallest ranks for 90%, 99% and 99.9% of the energy, the stable
rank (`sum s_i^2 / s_1^2`), and the shares of the squared norm kept by the best Toeplitz and (square matrices) the best circulant approximation.
The tool was checked against numpy on two matrices (the energy to 1e-6, the ranks equal) and against closed forms in its tests. It reads the weights
in place and writes nothing; the weights stay in the owned cloud and only these statistics leave it. The launch it rode on stopped after its first
scoring because the report of the session peer indexed an empty list (fixed, ADR 0079); the census was already collected.

## Result 1: low rank does not pay

Medians per kind of matrix (the rank at which a product of two thin matrices reads as many bytes as the matrix is 1,024 for the attention
matrices and 682 for the experts):

| Kind | Matrices | `E(128)` | `E(256)` | `E(512)` | Rank for 90% of the energy | Rank for 99% | Stable rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| Expert gate (1,024 x 2,048) | 128 | 0.42 | 0.62 | 0.85 | 610 | 925 | 59 |
| Expert up | 128 | 0.35 | 0.56 | 0.82 | 643 | 935 | 156 |
| Expert down (2,048 x 1,024) | 128 | 0.37 | 0.58 | 0.83 | 631 | 931 | 98 |
| Attention q (2,048 x 2,048) | 16 | 0.52 | 0.70 | 0.88 | 561 | 1,185 | 66 |
| Attention k | 16 | 0.50 | 0.69 | 0.87 | 599 | 1,187 | 56 |
| Attention v | 16 | 0.33 | 0.52 | 0.74 | 846 | 1,437 | 193 |
| Attention o | 16 | 0.28 | 0.46 | 0.70 | 914 | 1,453 | 208 |

A rank that reads a quarter of the bytes of an expert matrix (`k` = 128 reads 19%, `k` = 256 reads 38%) keeps 35-42% and 56-62% of the energy, which
is a matrix off by 76-81% and 62-66% (`sqrt(1 - E)`). Keeping 90% of the energy, a matrix off by 32%, takes a rank of 610-643, which reads 89-94% of the
bytes; 99% takes 925-935 of at most 1,024 and costs more than the matrix. The stable rank is small (59-208) because a few singular values are large, but
the tail is wide and flat, and the tail is where the energy of a trained matrix is. For comparison PERF-115 left out 25% of the neurons of an
expert with an output 3% off (and not read 8.5% of its bytes): the activation is far more compressible than the weights.

One exception: **the q and k projections of layer 0** (and, much less, layer 1) are strongly low-rank:

| Matrix | `E(128)` | `E(256)` | Rank for 90% | Rank for 99% |
|---|---:|---:|---:|---:|
| q, layer 0 | 0.87 | 0.99 | 143 | 252 |
| k, layer 0 | 0.82 | 0.98 | 167 | 301 |
| q, layer 1 | 0.59 | 0.80 | 387 | 731 |
| k, layer 1 | 0.59 | 0.79 | 397 | 724 |

At rank 300 these two matrices would read 29% of their bytes with 1% of the energy left out; it is two matrices of 64, about 12MB of the 1.8GB read per
token (0.6%, about 0.2ms of 34ms). Every other attention matrix, layers 2 to 15, has its 90% rank between 490 and 663 for q and k, above 750 for v and above 580 for o, and every
expert matrix sampled above 520.

## Result 2: the weights are not Toeplitz and not circulant

The share of the squared norm kept by the best Toeplitz approximation (the mean along every diagonal) is 0.0009-0.0012 for the 2,048 x 2,048 matrices and
0.0014-0.0016 for the experts; by the best circulant one, about 0.0005. That is what a matrix of independent random entries keeps: its best Toeplitz
approximation has `rows + cols - 1` free numbers out of `rows x cols`, 0.00098 for 2,048 x 2,048 and 0.00146 for 1,024 x 2,048, and its circulant one `1 / rows`,
0.00049. The measured medians (0.00096-0.00098, 0.00146-0.00147, 0.00049-0.00050) equal those to three digits in every kind: **there is no diagonal
structure at all to use**, so a Toeplitz or circulant form (or an FFT multiplication) would replace each matrix by a different, unrelated one.

## What this means

- **The weight-space ideas are closed by the number.** Low rank (SVD, truncated or not) would turn a matrix into one that is off by a third at best for
  a saving of a tenth of its bytes; Toeplitz and circulant keep a thousandth of the energy. The one place it pays, layer 0 q and k, is worth 0.6% of the
  bytes of a token.
- **What is not closed is the data-aware form**: a low-rank product is judged on `W x` for the `x` the model really produces, not on `W`; if the inputs
  of a projection live in a small subspace (the stable ranks above and PERF-115's input sparsity suggest they might), the error of a truncation that
  weighs the singular directions by the input covariance (ASVD) can be much smaller than `sqrt(1 - E)`. That needs the covariance of the real inputs
  of each projection, which only a run of the model gives; it is the next census, and the end-to-end test of ADR 0079 measures what leaving entries out
  costs in the logits.
- The sample is 8 of 64 experts in every layer and the four attention projections of every layer; per-kind spreads are narrow (the experts' 90% rank
  is 604-649 in every layer by median), so the conclusion does not depend on which experts.

## Limits

One model (OLMoE-1B-7B in its original BF16), 448 of its 3,136 matrices of layers (8 experts of 64 per layer, all attention matrices), the weights alone (no
inputs), `f32` SVD of the BF16 values. The rank at which a product of two matrices pays counts bytes only, not the extra multiplications or the kernel
(the split layout's 25% saving is not applied to the factors). The tool was written and tested for this question; the numpy cross-check covers two
matrices. The census ran in the first launch of the approximation campaign (23.5 minutes from launch to verified cleanup, compute upper bound about
USD0.48, of which the census itself was 44 seconds); the credit gate was checked before launch (USD123.66 remaining, estimated unposted spend
USD42.93, campaign at most USD6.34); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary
role deleted.
