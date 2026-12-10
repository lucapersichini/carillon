# ADR 0092: build the binaries for the nodes against glibc instead of musl, and measure what the allocator costs end to end

Date: 2026-11-03. Status: **decided ([PERF-132](../benchmarks/glibc-vs-musl.md)): the speed prediction held and the exactness condition failed, so the glibc build is not adopted as it is; [ADR 0093](0093-the-same-bits-on-any-c-library.md) found the way to have both and [ADR 0094](0094-the-glibc-build-on-the-ring-of-sixteen.md) adopted the glibc build on the ring of sixteen.** The prediction and the decision rule below were written before the cloud run. No product code changes in this ADR: the same commit is built for the native Linux target as well as for musl, and the job can choose which set a role runs.
Builds on [ADR 0091](0091-what-an-ask-costs-apart-from-the-owners-computation.md) ([PERF-130](../benchmarks/ask-floor.md): about 114 us of the 311 us of an ask of the rows are the product's own) and on [PERF-131](../benchmarks/wire-codec-and-allocator.md).

## Why

The binaries that run on the nodes are built for `x86_64-unknown-linux-musl`, because the nodes run Linux (glibc 2.34) and a static binary does not depend on it. PERF-131 measured on the laptop that the codec of the protocol is not slow (1 to 2 ns a float, about 6 us in an ask of the rows), and that **the same decode run by eight threads at once takes
65 to 81 us a call on musl and 6 to 10 on glibc**, against 3 to 4 for one thread on either; copying a 41 KB frame takes 35 us on musl and 1.4 on glibc. The lanes of the session peer and the connection threads of an owner allocate at the same moments, a few blocks of 3 to 40 KB each. The lane to the owner of the session peer's own node, which has no network,
spends about 60 us of CPU of its own on a request of one token and about 580 us on the five tokens of the prompt. If musl's allocator is the cause, a build against glibc removes most of it with no change to the code, and also speeds up whatever else allocates from several threads (the owners' kernels, the session peer's tensors).

A binary built here asks for glibc symbols up to 2.34 only (checked with `objdump -T` on `wire-bench`), which the nodes have. Every binary of the set has to be checked the same way, and its needed libraries must be among those the nodes have (`libc`, `libm`, `libgcc_s`, `libdl`, `libpthread`, the loader).

## What is built

1. The native (glibc) build of the same examples that are built for musl (`resident-expert-peer`, `resident-generate`, `resident-batch-generate`, `resident-user`), with a check script that fails if any needs a glibc symbol newer than 2.34 or a library the nodes lack.
2. A field `libc` (`musl`, the default, or `gnu`) in the job's `owner`, `user` and `init` specs, which picks `cloud-bin` or `cloud-bin/gnu`; the kit stages both sets and the job refuses any other value.
3. The campaign runs `init` with the glibc binary on every node first, before the download of the checkpoint and the conversion, so that a binary that does not run on the nodes fails in minutes and not after half an hour.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-129 (every expert on two owners, the rows from the first 8 owners, the profile on, the owners timed), three settings, the owners restarted between them, in each **both the owners and the session peer on the same libc**: musl, glibc, musl again. One user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Prediction and decision rule (fixed before the run)

- **Exactness.** The logits equal those of the earlier runs (the same hashes as PERF-122 to PERF-129). The arithmetic is the same code; a difference would be a bug of the build, and nothing below would be a result.
- **Prediction.** The musl allocator is most of the 114 us an ask of the rows loses beyond the floor (about 80 us), on the 33 asks of a decode step: about **2.6 ms** of a step of 21.2 ms, and some more from the other allocating threads, so **a decode step of about 19.3 ms (range 18.5 to 20.5)** and the speed the campaigns report **+10% (range +3% to +15%)**. The profile should show it in the asks (the rows phase 5.0 ms to about 3.5, the experts 9.5 ms to a little less)
  and the prompt step (91 to 98 ms) falling most, since its blocks are the largest.
- **The glibc build becomes the build for the nodes** if the logits are exact, its tokens per second over the mean of the two musl runs are at least **1.03** on average, and no repetition is below **1.00**. If it is exact and between 1.00 and 1.03 both sets are kept and musl stays the default; if it is slower, or does not run on the nodes, musl stays and the report says why.

## Limits fixed in advance

One CPU family and one distribution (Linux); the glibc binaries are dynamically linked and depend on the system's libraries, which the static musl ones do not; the effect on a mesh of other systems is not measured; a failed launch is reported with its cause and cost, and relaunched only if the cause was ours.
If the allocator is not the cause the ratio will be near 1.00 and the 114 us stay unexplained: the next suspects would then be the encrypted session and the system calls of the stream wrapper (`set_read_timeout` before every read), measured on a node with the part of `wire-bench` that compares a whole ask with a bare echo.

## Result and decision

[PERF-132](../benchmarks/glibc-vs-musl.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions per setting, the owners and the session peer on the same libc. **Speed**: glibc 46.95, 45.48, 46.16 tokens per second against 41.35, 40.95, 41.85 and 41.35, 41.08, 41.74 for musl: **1.116 on average, the worst repetition 1.105**; a decode step from 21.44 to **19.36 ms** (predicted about 19.3), the prompt step 107.4 to 92.5 ms.
**Exactness**: the musl runs have the logits of the earlier runs bit for bit (six of six); **the glibc runs differ at every step from the first**. By the rule written beforehand the condition of exactness comes first, so **the glibc build is not adopted**.
The cause is not a bug of the build: the C libraries disagree. glibc's `sin` and `cos` differ from musl's in 1.38% and 0.86% of the angles of the rotary embedding, by 1 ulp (with FMA and AVX2 turned off as well), and its `exp` on `f64` in 0.069% of the inputs by the CPU's FMA variant; `exp` on `f32` and `powf` are equal. The `libm` crate's `sincosf` gives musl's bits on all the angles tested.
The musl set stays the default; ADR 0093 proposes the change that would make the bits independent of the library.
