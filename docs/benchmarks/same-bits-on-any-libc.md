# With the sine and cosine from the libm crate, the glibc build gives the bits that musl gave: six runs of six

2026-11-03, forty-first campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-133](performance-index.md). [PERF-132](glibc-vs-musl.md) found the glibc build 11.6% faster and not bit-identical, because glibc's sine and cosine differ from musl's in the last bit for about 1% of the angles of the rotary embedding. [ADR 0093](../adr/0093-the-same-bits-on-any-c-library.md)
proposed taking those two functions from the `libm` crate, which gives musl's bits on every system, and checking the logits of both builds against the hashes of the earlier campaigns (the prediction and the rule were written before the run). Machine-readable summary: [same-bits-on-any-libc-results.json](same-bits-on-any-libc-results.json); raw files stay in ignored local storage.

## What was changed and run

The rotary embedding (`rotate_positions` and the reference kept as oracle) calls `libm::sincosf`; `libm` is a dependency of `mesh-engine` without default features. Tests, which pass on Windows too: sixteen angles with the bits musl gives (twelve where glibc gives others), and six whole positions through the rotation and its reference. The same commit (`c8e5d4b`) was built for musl and for glibc (symbols up to `GLIBC_2.34`).
Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (Linux), a ring of four owners with every expert on two (512 experts an owner), one user, three prompts with 32 steps each, in two settings with the owners and the session peer on the same libc: glibc, then musl. The first job of every node was `init` with the glibc binary.

## Result: all six runs have the logits of the earlier campaigns, bit for bit

| Libc | Prompt | Steps equal to the earlier hashes | Tokens per second |
|---|---:|---:|---:|
| glibc | 0 | **32 of 32** | 37.43 |
| glibc | 1 | **32 of 32** | 35.47 |
| glibc | 2 | **32 of 32** | 36.70 |
| musl | 0 | **32 of 32** | 31.96 |
| musl | 1 | **32 of 32** | 31.00 |
| musl | 2 | **32 of 32** | 31.00 |

By the rule written beforehand (all six runs equal to the earlier hashes, with the glibc build's speed that of PERF-132 and to be confirmed on sixteen nodes) **the glibc build is adopted as the build for the nodes**. Each result says which file ran, with its hash: the glibc owners and session peers ran the glibc binaries and the musl ones the musl binaries (checked against the build, owner by owner).
The chance I had put on all six being equal was 95%.

The speeds are not a measurement of the gain: one run of each prompt in each setting, the settings not interleaved, a ring of four. They agree in direction and size with PERF-132 (1.17, 1.14 and 1.18 over musl) and the gain on the real ring of sixteen is what PERF-132 measured (1.116). It is confirmed on sixteen nodes, with the same rule as ADR 0092, at the next campaign that runs on them.

## A failed launch before it, and its cause

The first launch ended in 19.4 minutes (compute, disks and endpoints at most USD0.43): the first owner exited in under two seconds. The cause was mine: I had given the owners the cache budget of the ring of sixteen (2,400 MiB, for 128 experts) and in a ring of four with every expert on two an owner holds 512 experts, 6,144 MiB of plain words; the earlier four-owner campaigns used 5,120 MiB and 12 GiB.
The job gave no hint because it only parsed the owner's first line; it now reports the exit code, the line and the tail of the owner's error output (with a test). The relaunch changed only the budget and the memory.

## What it means

- **The bits do not depend on the C library any more for what the engine uses most**: the rotation takes its sine and cosine from Rust code that gives the same result on musl, glibc and Windows. The `exp` on `f64` is still the library's: glibc picks its variant by the CPU's FMA, differs from musl in 0.07% of the inputs by one unit in the last place of the `f64`, and
  changes an `f32` result only when that falls on a rounding boundary (about one in 10^12 values); in these 6 runs of 32 steps it changed none.
- **The nodes can run the glibc build.** It needs symbols up to 2.34 and the libraries `libc`, `libm`, `libgcc_s` and the loader, all on Linux; the musl set stays staged and selectable (`libc` in the job).
- **Windows now gives musl's bits for the rotation** (the unit tests pin them); the laptop results and the cloud results of the same prompt should agree to the bit for that function.

## Limits

Four nodes of one instance type and one CPU family; three prompts of four to six tokens with 32 steps, one run of each in each setting; the equality is of the logits of those runs, and a different CPU (without FMA, or from another maker) could pick another variant of glibc's `exp` on `f64`. The glibc binaries are dynamically linked and depend on the system's libraries (checked, not tried on other distributions).
Second launch 23.7 minutes from launch to verified cleanup (compute, disks and endpoints at most USD0.52); both launches at most USD0.95. The credit gate was checked before the second launch (USD99.96 remaining, estimated unposted spend USD70.76, campaign at most USD5.01); billing is not final and this is not an invoice. Cleanup verified for both: no instance, no volume, no endpoint, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
