# ADR 0047: Opt-in bounded local resident expert pool

Date:2026-10-28. Status:accepted for R2 synthetic experiments.

Use optional Rayon1.12.0 (MIT OR Apache-2.0, checksum/version pinned in
Cargo.lock) to reuse mature work scheduling. This is scheduling infrastructure,
not a new numerical backend. Fixed private pools have1..4workers, requested2MiB
stacks, synchronous exclusive submissions of1..32resident expert references,
conservative scratch/output payload admission and ordered joined results.
No global pool, service/CLI default or public participation policy changes.

The owned pool boundary follows the upstream
[ThreadPoolBuilder](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPoolBuilder.html)
and [ThreadPool::install](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPool.html#method.install)
contracts. Indexed parallel collection retains caller order; collecting all
per-expert Results before propagating errors prevents returning with detached
work. Lifetime-borrowed immutable weights/input avoid copying weight banks.
No unsafe or received executable code is introduced.

[PERF-072 measurements](../benchmarks/cpu-local-parallelism.md) show workload-
specific benefits for larger top4 groups and regressions for small/top2 cases.
Keep serial defaults; pool4 is not a universal recommendation. Worker counts
are not global CPU/thread/RSS quotas, nor immediate cancellation or multi-user
fairness. All numerical kernels must be single-threaded to interpret this
experiment's allowance; nested threaded backends require fresh admission and
measurement. Real-model/dense-parallel/GEMV and distributed comparisons remain
separate gates, without paid infrastructure authorization here.
