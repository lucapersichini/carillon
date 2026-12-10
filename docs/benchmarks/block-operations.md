# Reusing identical block operations, not only weight storage

Local Windows experiment, 2026-10-28. [Raw results](block-operation-results.json),
PERF-075 in the [single index](performance-index.md). Benchmark-only common
subexpression elimination (CSE); no quantization, checkpoint or network work.
Measured source is frozen at `da1cc57`; the subsequent selector adds structural
metadata checks outside the original timed kernel. Keep the original fingerprints
and results rather than attributing them to a later source revision.

```text
cargo test -p mesh-model --example block-operation-bench --features faer-cpu --locked
cargo run --release -p mesh-model --example block-operation-bench --features faer-cpu --locked -- --rounds 5 --target-ms 30
```

Defaults: five odd rounds, 30ms reference calibration; accepted bounds1..19odd
and10..1000ms. Same per-case iterations2..4096 across five rotated methods.
Input/hidden64/128,256/512,512/1024; 32/64-coefficient blocks. Eighteen cases,
450 timed windows; full resident SwiGLU, one numerical thread. Windows11Enterprise,
i7-1355U,34,029,125,632bytes RAM, Rust1.98.1/faer0.24.4, default target CPU.
Power/cache/interference uncontrolled; no confidence intervals or RSS measurement.

## Identity and experiment

The static operation graph interns full f32 block bits/length and input offset.
Operator, dtype and contiguous layout are fixed. Each invocation owns fresh
temporary result storage: another token/request cannot reuse stale values.
Gate/up may share the same immutable input scope. Down gets a separate scope for
its nonlinear hidden activation, even when weight bytes happen to match.
Identical weights at different input offsets remain different operations.
No global hash-only result cache, arbitrary code or cross-kernel result reuse.

Compare dense reference, dense faer, deduplicated block storage without arithmetic
reuse, CSE within each projection, and CSE also across gate/up. Preprocessing
builds direct operation/row indices; runtime does not hash blocks. Counters report
requested/executed/reused block dots and conceptual scalar multiplication count,
not hardware instruction counts. Repeated row accumulation/output work remains.

Three authored controls: no forced repetitions; original repeated32-coefficient
pieces with varied row arrangements; two different gate/up matrices sharing only
alternate32-coefficient pieces. Hashes verify that changing compiler width32→64
does not change the weights. Larger repeated-piece cases have completely unique
full rows, demonstrating reuse beyond the previous row/expert equality test.
Real-model exact block repetition rates remain unmeasured.

Four inputs/case pass fixed1e-5absolute+2e-4relative comparison to dense reference;
maximum observed error4.190951585769653e-9. CSE preserves chosen blocked arithmetic
bit for bit. Blocking can reassociate the original scalar reduction; a deliberate
cancellation test demonstrates a material difference and the fixed checker rejects
it. Fourteen target tests (seven reused/seven operation checks) cover input offsets,
cross-projection reuse, per-call lifetime, ragged/signed-zero blocks, reconstruction,
nonlinear boundaries and tolerance. Current validation is local Windows; hosted
validation for this increment has not run.

## Measured examples

Median full-expert milliseconds, five windows/method:

| 512/1024 case | Block width | Dense faer | Storage only | Per-projection CSE | Shared gate/up CSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| No forced repeats | 32 | 0.13075 | 0.77084 | 1.23175 | 0.84780 |
| Repeated pieces, unique full rows | 32 | 0.12477 | 0.49433 | 0.04674 | 0.04465 |
| Repeated pieces, unique full rows | 64 | 0.11718 | 0.46719 | 0.05655 | 0.04734 |
| Only alternate gate/up pieces shared | 32 | 0.11844 | 0.75554 | 1.09500 | 0.64554 |
| Only alternate gate/up pieces shared | 64 | 0.13385 | 0.64896 | 0.83844 | 0.64494 |

Repeated-piece width32: block storage alone executes49,152dots; per-projection
CSE512; cross-projection CSE384. Multiplications1,572,864→12,288; logical requests
remain49,152. The improvement from0.49433→0.04465ms isolates operation reuse from
the already-shared block storage. It also beats faer0.12477ms in this deliberately
favorable repetition pattern. There are1,024/1,024/512unique full matrix rows.

Alternate-piece sharing alone removes8,192of49,152dot computations at width32,
but remains slower than faer. At width64 those shared32-value pieces sit inside
different64-value blocks, so no operations match. No-repeat controls regress.
Less arithmetic is beneficial only when lookup/scatter/memo costs are outweighed;
this is not a universal replacement for optimized dense kernels.

Largest repeated-piece shared plan construction3.7371ms versus native weight
copy2.0694ms, single observations. Cold one-shot end-to-end advantage is not
established. Reported canonical weights2,048bytes plus199,680index/operation bytes,
and1,536bytes memo scalar upper bound, compare with6,291,456dense F32 weight bytes.
All source/other variants coexist; builder HashMaps, Vec metadata, allocator,
activation buffers and process RSS are excluded. These are logical payloads,
not measured total RAM savings. Build2.255444s/run11.622303s; build/setup clocks
are separate from hot inference. No SSD/hash-loading or real token-rate gain follows.

Keep this benchmark-only until a real authorized cloud audit establishes enough
identical block operations, matched optimized-kernel performance and full-model
correctness. Cross-expert/subsession graphs, persistent plans and guarded automatic
selection remain future work. Current runtime defaults and peer protocols stay
unchanged. No new paid cloud test or hosted job was started for this experiment.
