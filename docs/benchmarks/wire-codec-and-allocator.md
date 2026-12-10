# The codec is not slow, the allocator of musl is: threads that allocate together take 20 times as long

2026-11-03, a local measurement (no cloud), indexed as [PERF-131](performance-index.md). [PERF-130](ask-floor.md) found that about 114 us of the 311 us of an ask of the rows are the product's own, and that an extra token costs about 190 us in the product against 5 us on the wire. The first suspect I named, read from the code, was the one-number-at-a-time loops of the protocol
([ADR 0091](../adr/0091-what-an-ask-costs-apart-from-the-owners-computation.md)). This measures it on the laptop, with the new example `wire-bench` ([ADR 0092](../adr/0092-nodes-binaries-against-glibc.md) draws the consequence). The laptop is an Intel i7-1355U (10 logical CPUs), Windows 11, and Ubuntu 22.04 under WSL2 for the Linux builds.

## The codec: 1 to 2 nanoseconds a float, my suspect is refuted

`mesh-protocol` encoding a vector of floats into a frame, decoding it back, and for comparison copying the same bytes and scanning the same floats for finiteness (nanoseconds a float, microseconds a call in brackets; median of 21 samples):

| floats | encode, Windows | decode, Windows | encode, Linux glibc | decode, Linux glibc | copy bytes (glibc) | scan finite (glibc) |
|---:|---:|---:|---:|---:|---:|---:|
| 768 | 1.16 (0.9) | 1.24 (1.0) | 0.95 (0.7) | 1.04 (0.8) | 0.05 | 0.46 |
| 2,048 | 1.16 (2.4) | 1.12 (2.3) | 1.00 (2.0) | 1.22 (2.5) | 0.05 | 0.49 |
| 10,240 | 1.21 (12.4) | 1.28 (13.1) | 1.19 (12.2) | 1.35 (13.8) | 0.12 | 0.61 |
| 32,768 | 1.44 (47.1) | 2.26 (74.0) | 1.46 (47.8) | 1.52 (49.8) | 0.10 | 0.59 |

One lane's ask of the rows for one token encodes 2,048 floats and decodes 768 on the session peer's side and the same the other way on the owner's: about **6 microseconds** in all, of the 65 that PERF-130 found beyond the network. For the five tokens of the prompt it is about 34 microseconds of the roughly 580 a lane spends outside the owner's computation and the loopback. The loops are fine; the compiler makes of them what a bulk conversion would.

## Where the time goes when threads allocate together

A decode allocates the vector it returns. The same decode of one 2,048-float frame, run by 1, 2, 4 and 8 threads at once (microseconds a call, 4,000 calls each; three runs for each libc):

| threads | glibc, run 1 / 2 / 3 | **musl**, run 1 / 2 / 3 (the libc of the binaries we send to the nodes) |
|---:|---|---|
| 1 | 3.38 / 3.61 / 3.47 | 3.73 / 3.14 / 3.20 |
| 2 | 4.29 / 3.67 / 4.50 | **27.2 / 18.2 / 14.9** |
| 4 | 5.25 / 4.98 / 4.42 | 8.6 / 12.1 / 8.6 |
| 8 | 9.83 / 6.38 / 8.65 | **80.8 / 67.4 / 65.2** |

With one thread the two libcs are the same (3 to 4 us). With eight threads glibc takes two to three times as long, musl **twenty times**. Larger blocks are worse on musl even for one thread: copying a 41 KB frame takes 35 us on musl and 1.4 on glibc (3.41 and 0.14 ns a float), and the decode of 10,240 floats 46 us against 19.

## What it says

- **The cost is CPU of ours, not network.** In the PERF-129 runs the lane to the owner on the session peer's own node, which has no network but the loopback (about 16 us at this size), takes 150 us a request of one token and about 820 us for the five tokens of the prompt (read from the lanes' own counters: the decode-only runs, and the runs with the prompt less the decode requests);
  the owner's computation is 74 and 220 us. That leaves about **60 and 580 us** of the product's own CPU, in a request whose codec costs 6 and 34.
- **The session peer's fan and the owners' connection threads allocate together, on musl.** An ask of the rows makes a handful of allocations of 3 to 8 KB on each lane thread (the message, the reply, the join), at the same moments on eight threads. The 65 to 80 us that eight threads lose per allocation here is of the size of the 65 us per lane and the 114 us per ask that PERF-130 left unexplained,
  and the larger blocks of the prompt's five tokens (41 KB, 15 KB) are where musl is slowest, which fits the 130 us a token that the lane spends outside everything else.
- **This is evidence, not yet a result.** The test is a decode in a loop on eight threads, harsher than the product's pattern; in the product the threads allocate at about the same time but do other things between. The end-to-end effect is what matters and is not measured.
- **The binaries for the nodes were built for musl because the nodes run Linux (glibc 2.34).** A binary built here against glibc 2.35 asks for symbols up to `GLIBC_2.34` only (checked on `wire-bench` with `objdump -T`), so it can run there; the other binaries have to be checked the same way. No code changes: the same commit built for the native target instead of musl.
- **Part B of the benchmark (a whole ask over the encrypted session on the loopback, against a bare echo) did not give usable figures here**: the loopback of Windows and of WSL2 is slow and noisy (a bare echo of 64 bytes takes 444 us on WSL2 against 16 on the nodes), so its results are not quoted. It is kept in the example to run on a node.

## Limits

One laptop, one CPU family, two operating systems; a microbenchmark of one function, three runs; the 2-thread and 4-thread musl figures are not monotonic (27, 18, 15 us then 9, 12, 9), which I take as the allocator's lock behaving unevenly and not as a feature of the measure. Nothing was run on the cloud and nothing in the product changed.
