# Binaries built for glibc are 11.6% faster than the musl ones, and not bit-identical: the C libraries disagree on the last bit of sine and cosine

2026-11-03, fortieth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-132](performance-index.md). [PERF-131](wire-codec-and-allocator.md) found on the laptop that threads allocating together take 20 times as long on musl as on glibc, and the binaries for the nodes are built for musl. This builds the same commit for glibc and runs both on the same nodes
([ADR 0092](../adr/0092-nodes-binaries-against-glibc.md); the prediction and the rule were written before). Machine-readable summary: [glibc-vs-musl-results.json](glibc-vs-musl-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (Linux, glibc 2.34; binaries and job at `d19714b`), original BF16 OLMoE, every expert on two owners (128 experts a node), the query, key and value rows from the first 8 owners, the profile of the phases on. The same commit was built for `x86_64-unknown-linux-musl` (the set used so far) and for the native glibc target on Ubuntu 22.04;
both glibc binaries ask for symbols up to `GLIBC_2.34` only and for `libc`, `libm`, `libgcc_s` and the loader, which the nodes have. The job has a field `libc` that picks the set; every node's first job was `init` with the glibc binary, and each result says which file ran, with its hash (checked against the build's). Three settings, the owners restarted between them, **the owners and
the session peer on the same libc in each**: musl, glibc, musl again; one user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Result: faster by 11.6%, and the logits are not those of the earlier runs

| | Tokens per second (nodes 0, 1, 2) | Over musl |
|---|---|---:|
| musl | 41.35, 40.95, 41.85 | |
| musl, again | 41.35, 41.08, 41.74 | |
| **glibc** | **46.95, 45.48, 46.16** | **1.136, 1.109, 1.105** (mean **1.116**) |

The two musl runs agree (1.000, 1.003, 0.997). **The musl runs have the logits of the earlier runs bit for bit, in all six; the glibc runs differ from them at every one of the 32 steps, from the first**, and are consistent inside themselves (the eight generations of each run are identical). The rule fixed beforehand requires exact logits first, so by it **the glibc build is not adopted**, and the speed below is the speed of a build
that does not give the same bits.

## Where the 2.1 ms a decode step went (milliseconds; the profile of three repetitions)

| Phase of a decode step | musl | glibc |
|---|---:|---:|
| experts (the owners' asks) | 9.85 | **8.94** |
| query, key and value rows (the asks) | 4.98 | **4.24** |
| head | 1.33 | 1.10 |
| output projection (the session peer) | 2.81 | 2.75 |
| the rest (router, scores, rotation, sums, observer) | 2.46 | 2.33 |
| **a decode step** | **21.44** | **19.36** |

The prompt step of a generation goes from 107.4 to 92.5 ms (experts 50.4 to 44.2, the rows 34.7 to 32.0). A lane waits 199 us for an owner on a request of the rows with musl and 172 us with glibc. The prediction of ADR 0092 held: a step of about 19.3 ms (18.5 to 20.5), measured 19.36; the speed +10% (+3% to +15%), measured +11.6%; the prompt step the one to fall most.
The asks gained less than I had put in the prediction (46 us a request of the rows against 80), the owners' side more: the allocator costs everywhere, not only in the transport.

## Why the bits differ: sine and cosine, and the CPU's FMA

The engine calls four functions of the C library: `exp` on `f32` (the SiLU of the experts) and on `f64` (the softmax of the router and the attention), `powf` and `sin_cos` (the rotary embedding). The same inputs through the glibc build and the musl build (`libm-diff`, results compared bit by bit):

| function | inputs | differ between glibc and musl | largest gap |
|---|---:|---:|---:|
| `exp` f32 | 200,000 | 0 | |
| `powf` | 64 | 0 | |
| `sin` | 32,768 | **453 (1.38%)** | 1 ulp |
| `cos` | 32,768 | **282 (0.86%)** | 1 ulp |
| `exp` f64 | 200,000 | 138 (0.069%) | 1 ulp |

The sine and the cosine are applied to every query and key of every layer and the difference changes the logits from the first token. With glibc's FMA and AVX2 variants turned off (`GLIBC_TUNABLES`) the 138 differences of `exp` f64 vanish and those of sine and cosine do not: **glibc picks its `exp` by the CPU it runs on (so two glibc nodes with different CPUs may not agree with each other either), and its sine and cosine are another algorithm than musl's.**
The `libm` crate (the C library's math written in Rust, already in the lockfile through `faer`) gives for `sincosf` exactly the bits of musl on all 32,768 angles, both sine and cosine, and the same on a glibc build and on a musl one; its `exp` is not musl's (10% of the inputs differ by 1 ulp), so it is not a replacement for that function.

## What it means

- **The speed is real and the exactness is a library question, not a bug of the build.** The glibc build does what the code says with another library's sine, cosine and `exp`. The bits the project has kept since the first runs are, in fact, musl's.
- **A way to have both is measured, not yet built:** the rotary embedding with `libm::sincosf` gives musl's bits on any library (and on Windows), and the `f64` exp of the softmax, whose differences come out through a quotient rounded to `f32`, should very rarely change a result (a flip in about one in 10^12 values). [ADR 0093](../adr/0093-the-same-bits-on-any-c-library.md) proposes it with a prediction and a rule; it would need a check of the logits of the glibc build against the old hashes.
- **Nothing in the product changed in this campaign** apart from the job's field to pick the set of binaries. The musl set stays the default.

## Limits

One CPU family and one distribution (Linux), three repetitions, one launch; the glibc binaries are dynamically linked and depend on the system's libraries (checked, not otherwise tested on other systems); the libm comparison is on grids of inputs of the ranges the engine uses (one SiLU range, one softmax range, 512 positions of a head of 128), not on every value it can meet.
28.8 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.52). The credit gate was checked before the launch (USD99.96 remaining, estimated unposted spend USD67.39, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no endpoint, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
