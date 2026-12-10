# ADR 0094: confirm on the ring of sixteen that the glibc build, with the rotation on the libm crate, is faster and gives the same bits

Date: 2026-11-03. Status: **decided: the rule is met ([PERF-134](../benchmarks/glibc-confirmed-on-sixteen.md)): nine runs of nine exact and the glibc build 12.5% faster, so it is the default build for the nodes.** The prediction and the decision rule below were written before the cloud run. The only change in the product is that the job's `libc` field defaults to the glibc set.
Closes the open condition of [ADR 0093](0093-the-same-bits-on-any-c-library.md) ([PERF-133](../benchmarks/same-bits-on-any-libc.md): the glibc build gives the earlier bits on four nodes) and of [ADR 0092](0092-nodes-binaries-against-glibc.md) ([PERF-132](../benchmarks/glibc-vs-musl.md): the glibc build is 11.6% faster on sixteen nodes, with other bits).

## Why

The two halves of the case were measured apart. PERF-132 measured the speed on the ring of sixteen with the rotary embedding on the C library's sine and cosine, where glibc and musl disagree. PERF-133 measured the bits on four nodes after the rotation was moved to `libm::sincosf`, and saw speeds in the same direction (1.14 to 1.18 over musl) that are not a measure of the gain: one run of each, a ring of four.
What the owner needs before the nodes switch libraries is both together, on the ring that the speed is quoted for: **the ring of sixteen, the code of c8e5d4b, every run compared with the hashes of the earlier campaigns, and the speed of glibc over musl by the same rule as ADR 0092.** The rotation is a small part of a step (about a thousand sine and cosine pairs a token), so the speed of either build should not move
from PERF-132; the point is to show it, with the binaries that will actually be used.

## The run

The same as PERF-132, so that the two campaigns can be compared side by side: sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (Linux), every expert on two owners, the query, key and value rows from the first 8 owners, the profile on, three settings with the owners restarted between them, in each both the owners and the session peer on the same libc: **musl, glibc, musl again.**
One user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts (nine runs). The binaries are built from the commit that is checked out when the kit is built (the Rust code of c8e5d4b); every result says which file ran, with its hash, and the summary refuses a run whose file is not the one asked for.
The `init` of every node runs with the glibc binary first, as before.

## Prediction and decision rule (fixed before the run)

- **Exactness.** All nine runs have the logits of the earlier campaigns (the hashes of PERF-122 to PERF-129 and of PERF-132's musl runs), at every step. The chance I put on it: **95%** (PERF-133 had six of six on four nodes; what could still break it is the CPU-dependent `f64` exp of glibc, one flip in about 10^12 values).
- **Speed.** glibc over the mean of the two musl runs: **1.11 on average (range 1.07 to 1.15), no repetition below 1.06.** A decode step of **19.4 ms for glibc (18.9 to 20.0)** and **21.4 ms for musl (21.0 to 22.0)**, tokens per second about 46.5 and 41.5, the prompt step about 92 and 107 ms. The two musl runs of a repetition within 3% of each other.
  If the rotation on `libm` moves the speed of either build it will be by well under 1%, because it is tens of microseconds of a 20 ms step (a thousand pairs at some 20 ns each, by estimate, not measured here).
- **The glibc build becomes the default build for the nodes** if all nine runs are exact, the mean ratio is at least **1.03**, and no repetition is below **1.00**: then the `libc` field of the job defaults to `gnu`, the kit keeps staging both sets, and the next campaigns say `musl` where they need it.
  If all are exact and the ratio is between 1.00 and 1.03, or a repetition is below 1.00, both sets are kept and musl stays the default. If a run is not exact, the glibc build is not made the default and the report says which value and step differ and why. If glibc is slower, musl stays and the report says why.

## Limits fixed in advance

One CPU family (`r7a`, AMD) and one distribution (Linux); three prompts of four to six tokens; three repetitions of each setting; a ring of sixteen with every expert on two owners; the speeds are those of a user on the nodes of the ring, not of a laptop. A failed launch is reported with its cause and cost, and relaunched only if the cause was ours.
The credit gate (remaining credits less the estimated unposted spend, at least twice the envelope of the campaign) is checked before the launch; the stack expires at its duration; cleanup is verified from the supervisor's record and a separate read of the account.

## Result and decision

[PERF-134](../benchmarks/glibc-confirmed-on-sixteen.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch of 31.0 minutes (at most USD2.71), nine runs. **Exactness**: all nine have the logits of the earlier campaigns at every step (predicted at 95%). **Speed**: glibc 48.25, 46.11 and 48.67 tokens per second against 42.5, 41.3 and 43.4 for the mean of the two musl runs: **1.125 on average, the worst repetition 1.117** (predicted 1.11, range 1.07 to 1.15, worst not below 1.06);
the two musl runs of a repetition within 0.3%. The decode steps came out below my ranges (glibc 18.73 ms against 18.9 to 20.0, musl 20.91 against 21.0 to 22.0): both builds are 2.5% to 3.2% faster than in PERF-132, almost all in the experts' phase, for a reason this run cannot tell (the likeliest is the instances). The rotation's own phase is 0.01 to 0.02 ms slower, as expected.
By the rule **the glibc build becomes the default build for the nodes**: the `libc` field of the job defaults to `gnu` (59 tests of the job and the 152 of the infrastructure pass), the kit builds and stages both sets, and a spec says `musl` to run the other.
