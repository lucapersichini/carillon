# On the ring of sixteen the glibc build is 12.5% faster than musl and gives the same bits: nine runs of nine

2026-11-03, forty-second campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-134](performance-index.md). [PERF-132](glibc-vs-musl.md) measured the glibc build 11.6% faster on sixteen nodes with other bits; [PERF-133](same-bits-on-any-libc.md) put the rotary embedding on `libm::sincosf` and showed on four nodes that both builds give the earlier bits.
[ADR 0094](../adr/0094-the-glibc-build-on-the-ring-of-sixteen.md) asked for both together on the ring the speed is quoted for, by the rule of ADR 0092, with the prediction written before the run. Machine-readable summary: [glibc-confirmed-on-sixteen-results.json](glibc-confirmed-on-sixteen-results.json); raw files stay in ignored local storage.

## What was run

The run of PERF-132 again, so that the two can be put side by side: sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (Linux), every expert on two owners, the query, key and value rows from the first 8 owners, the profile on; three settings with the owners restarted between them, in each both the owners and the session peer on the same libc:
**musl, glibc, musl again.** One user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts: nine runs. The binaries were rebuilt from the checked-out commit and are **byte for byte those of PERF-133** (the same sha256 for all seven files); every result says which file ran, with its hash, and the summary refuses a run whose file is not the one asked for.
The `init` of every node ran with the glibc binary first.

## Result

| Setting | Prompt 0 | Prompt 1 | Prompt 2 | Logits equal to the earlier hashes |
|---|---:|---:|---:|---|
| musl | 42.55 | 41.21 | 43.37 | 3 of 3 |
| glibc | **48.25** | **46.11** | **48.67** | **3 of 3** |
| musl again | 42.45 | 41.34 | 43.39 | 3 of 3 |

Tokens per second. **glibc over the mean of the two musl runs: 1.135, 1.117 and 1.122, 1.125 on average** (PERF-132: 1.136, 1.109, 1.105, 1.116 on average). The two musl runs of a repetition are within 0.3% of each other (0.998, 1.003, 1.001), so the nodes did not drift. **All nine runs have the logits of the earlier campaigns bit for bit, at every one of the 32 steps and in all 8 generations**
(the musl ones as in PERF-132, and now the glibc ones too).

| Where the time goes | musl | glibc | PERF-132 musl / glibc |
|---|---:|---:|---:|
| Decode step (ms) | 20.91 | **18.73** | 21.44 / 19.36 |
| of it: experts | 9.34 | 8.40 | 9.85 / 8.94 |
| of it: query, key, value rows | 4.96 | 4.20 | 4.98 / 4.24 |
| of it: head | 1.33 | 1.07 | 1.33 / 1.10 |
| of it: query and key norms and rotation | 0.23 | 0.21 | 0.22 / 0.18 |
| Prompt step (ms) | 105.97 | 90.59 | 107.38 / 92.52 |
| A lane waits for an owner (us a request of the rows) | 197.1 | 169.4 | 199.4 / 172.2 |

## Against the prediction written first (ADR 0094)

| What | Predicted | Measured |
|---|---|---|
| Every run exact | 95% | **yes, 9 of 9** |
| glibc over musl, on average | 1.11 (1.07 to 1.15) | **1.125** |
| Worst repetition | not below 1.06 | **1.117** |
| Two musl runs of a repetition within 3% | yes | **yes (within 0.3%)** |
| Decode step, glibc | 19.4 ms (18.9 to 20.0) | **18.73**, below the range |
| Decode step, musl | 21.4 ms (21.0 to 22.0) | **20.91**, below the range |
| Prompt step | about 92 / 107 ms | **90.6 / 106.0** |

The ratio and the exactness are as predicted; **the steps of both builds came out 2.5% (musl) and 3.2% (glibc) faster than PERF-132 measured and below what I predicted and than PERF-132 measured, and I do not know why.** Almost all of it is in the experts' phase (musl 9.85 to 9.34 ms, glibc 8.94 to 8.40), which the rotation does not touch; the rotation's own phase went up by 0.01 to 0.02 ms (musl 0.219 to 0.229, glibc 0.184 to 0.205),
which is the tens of microseconds the ADR expected from the Rust sine and cosine. The likeliest reason is the instances (another draw of nodes, another moment), not the code, but this campaign cannot tell; what it does show is that the two builds moved together and their ratio did not.

## Decision

By the rule written beforehand (all nine runs exact, mean at least 1.03, no repetition below 1.00) **the glibc build becomes the default build for the nodes.** One change follows: the `libc` field of the job defaults to `gnu` (the owners, the session peer and the `init` run the glibc set unless a spec says `musl`; the result's `binary` field says which). The kit still stages and builds both sets.
Tests: the 59 of the resident job and the whole suite of the infrastructure (152) pass. A campaign kit from before this change that does not stage the glibc set has to say `libc: musl`.

## Limits

One CPU family (`r7a`, AMD) and one distribution; three prompts of four to six tokens; three repetitions of each setting; the speeds are those of a user on the nodes of the ring, not of a laptop. The equality of the bits is of the runs made: the `f64` exp is still the C library's and glibc picks its variant by the CPU, so a CPU of another kind could differ, with a chance of about one flip in 10^12 values.
The glibc binaries are dynamically linked and depend on the nodes' own libraries (the symbols they need are all in glibc 2.34). The unexplained 2.5% to 3.2% above stands.
One launch, 31.0 minutes from launch to verified cleanup (32.0 from the temporary role): compute, disks and endpoints at most USD2.71, billing not final, not an invoice. The credit gate was checked before the launch (USD99.96 remaining, estimated unposted spend USD71.79, campaign envelope USD13.53). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume, endpoint or stack; temporary role deleted).
