# ADR 0093: make the engine's sine and cosine independent of the C library, so that the glibc build gives the bits that the project has kept

Date: 2026-11-03. Status: **decided: the rule is met ([PERF-133](../benchmarks/same-bits-on-any-libc.md)): all six runs have the logits of the earlier campaigns, so the glibc build is the build for the nodes, its speed to be confirmed on sixteen nodes.** The prediction and the decision rule below were written before the cloud run.
Builds on [ADR 0092](0092-nodes-binaries-against-glibc.md) ([PERF-132](../benchmarks/glibc-vs-musl.md): the glibc build is 11.6% faster and its logits differ from the first step).

## Why

The logits that every campaign since the first has compared are bit for bit those of a build for musl, because that is the C library whose math the engine's `exp`, `powf`, `sin` and `cos` have called. A glibc build gives other bits: its `sin` and `cos` differ from musl's in 1.38% and 0.86% of the angles of the rotary embedding (by 1 ulp), and its `exp` on `f64` in 0.069% of the inputs, where it picks an FMA variant by the CPU.
That makes the speed of the glibc build unusable as long as "exact" means "the same bits as before", and it shows a weakness of its own: the engine's bits depend on the library and, with glibc, on the CPU.

The `libm` crate is the C library's math written in Rust. PERF-132 measured that its `sincosf` gives exactly musl's bits for all 32,768 angles tested (the sine and the cosine) and the same bits on a glibc build and on a musl one. Its `exp` is not musl's (10% of inputs differ by 1 ulp), so `exp` stays the library's: in the engine the `f64` exp is used for the softmax of the router and of the attention
(`p = exp(x - max) / sum`, then `as f32`), and a 1-ulp difference of 2^-52 in the `f64` changes a result rounded to `f32` only when it falls on the rounding boundary: about one in 2^29 of the 0.069% that differ. The `f32` `exp` (the SiLU of the experts) and `powf` are the same on both libraries.

## What would be built

1. `libm` (the version already in the lockfile, `=0.2.16`) becomes a dependency of `mesh-engine`, and the rotary embedding calls `libm::sincosf(angle)` instead of `angle.sin_cos()`, in the function used (`rotate_positions`) and in the reference kept as oracle (`rotate_positions_reference`), so that both stay equal to each other and to musl's old result.
2. A test with angles and the bits that musl gave for them (taken from the `libm-diff` run), which must come out the same on every system; the existing bit-for-bit tests of the rotation stay.
3. The campaign: the same commit built for musl and for glibc, run on **four** `4 vCPU / 32 GiB (AMD EPYC 9R14)` (the logits of the earlier runs are the same for four, eight and sixteen owners, PERF-122), one user, three repetitions with their prompts, in two settings, the owners and the session peer on the same libc: glibc, musl. Four nodes instead of sixteen because the question is the bits, not the speed, which PERF-132 measured.

## Prediction and decision rule (fixed before the run)

- **Prediction.** The musl runs keep the logits of the earlier runs (the `libm` crate's sine and cosine are musl's). The glibc runs have them too: the angles are the only place where the two libraries disagreed in a way that reaches the result, and the `f64` exp differences should flip a result about once in 10^12 values (a run has 10^6 to 10^7). I put the chance that all six runs are equal to the earlier hashes at 95%.
  The rotation costs the same: the engine does about 2,000 sine and cosine a token.
- **The glibc build becomes the build for the nodes** if all six runs have the logits of the earlier runs bit for bit; the speed it brings is that of PERF-132 (1.116, a step of 19.4 ms against 21.4) and is confirmed on sixteen nodes at the next campaign that runs on them, with the same rule as ADR 0092 (1.03 on average, none below 1.00).
- If the glibc runs differ, the cause is looked for in the order: the `f64` exp (replace it by an exact implementation, which needs musl's table), the CPU's FMA in other places, a function I did not list. If the musl runs differ, the change to the rotation is wrong and is reverted.

## Limits fixed in advance

Four nodes of one instance type, three prompts, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the check is on the logits of those prompts and the equality of `sincosf` on the angles the engine uses (positions up to 511), not on every `f32`; the speed is not remeasured here. Windows builds would use the same sine and cosine and so give musl's bits too, which the cloud run does not test (the unit tests do, see the result below).

## Result and decision

[PERF-133](../benchmarks/same-bits-on-any-libc.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, three prompts of 32 steps on glibc and on musl: **all six runs have the logits of the earlier campaigns bit for bit, at every one of the 32 steps** (the chance I had put on it was 95%), and each result shows that the file that ran was the one asked for. The rotary embedding now takes its sine and cosine from `libm::sincosf`,
and the unit tests pin musl's bits for sixteen angles and six whole positions on every system, Windows included. By the rule **the glibc build becomes the build for the nodes**; its speed is that of PERF-132 (1.116, a step of 19.4 ms against 21.4) and is confirmed on sixteen nodes at the next campaign that runs on them (1.03 on average, none below 1.00). The `f64` exp stays the library's: it did not change a bit in these runs.
A first launch failed before measuring, for a cache budget of mine that was too small for a ring of four (at most USD0.43); the job now reports an owner's error output when it ends early.
