# Exact weight deduplication and distributive CPU experiment

Executed on Windows, 2026-10-28. This tests **exact reuse, not quantization**.
[Raw observations](exact-reuse-results.json) contain nine full SwiGLU cases,
three eight-expert weighted banks and 240 timed windows. See PERF-074 in the
[single performance index](performance-index.md) and [ADR0051](../adr/0051-exact-weight-reuse-experiment.md).

## Reproduce and boundaries

```text
cargo test -p mesh-model --features faer-cpu --example exact-reuse-bench --locked
cargo run --release -p mesh-model --features faer-cpu --example exact-reuse-bench --locked -- --rounds 5 --target-ms 30
```

The benchmark-only example prints one JSON document. `--help` lists options:
odd `--rounds` from 1 through 19, `--target-ms` from 10 through 1000. Defaults
are 5/30. This target calibrates iterations against reference execution, capped
at 2..4096, then uses the same iteration count for all methods in that case.
It is not a minimum duration guarantee for faster methods. One thread; five
rotated method orders; compare all methods on four deterministic input vectors,
then recheck outside each timed window. Hash fingerprints bind normalized-LF
example/support sources to the actual binary output.

Windows 11 Enterprise, Intel Core i7-1355U, 34,029,125,632 bytes RAM, Rust1.98.1,
faer0.24.4; default target CPU with faer's runtime dispatch. Power, scheduling,
background interference and hardware cache state are uncontrolled. No RSS,
confidence interval or energy measurement. Encoded payload counts include stored
weights/indices, exclude allocator metadata, source/other resident variants,
construction HashMaps and activations. All variants/source fixtures coexist;
these counters are **not measured process-memory reductions**.

No file/model loader, pretrained weights, network, SSD I/O or cloud resources.
Timing covers resident full SwiGLU or the whole eight-expert aggregation; plan
construction and fixture generation are separately recorded (one construction
per variant/case). It does not measure
the real checkpoint's 25-second load/preparation phase, tokens/s or distributed
throughput. Optional feature defaults and normal runtime behavior are unchanged.

## Three mechanisms, with negative controls

1. Exact row reuse interns bit-identical rows inside each gate/up/down matrix.
   Compute each unique row dot product once and scatter through u32 aliases.
   Ordered reference arithmetic is preserved bit for bit. All three projections
   and the nonlinear SwiGLU activation execute; unequal experts are never merged.
2. Distributive regrouping stores each exact coefficient once per row, with u16
   column indices/u32 offsets, and computes `sum_g weight_g * sum_{i in g} x_i`.
   Coefficients are keyed by original f32 bits, including signed zero; indices
   are lossless positions, not quantized weights. HashMap iteration never chooses
   arithmetic order. This saves multiplications but keeps gathers/additions and
   changes floating-point reduction order. A reconstruction test verifies every
   original coefficient bit; a cancellation test explicitly demonstrates that
   resulting outputs need not remain bitwise equal. Fixed numerical tolerance is
   `1e-5 + 2e-4 * abs(reference)`; errors/NaN/Inf fail, never widen the tolerance.
3. Whole-expert reuse interns complete bit-identical gate/up/down weights, then
   evaluates each unique expert once **for the same input within that call**.
   Weighted aggregation keeps the original eight logical routes and eight 0.125
   coefficients in original order. No cross-input output cache or distributing
   through nonlinearities. Compare reference-to-reference and faer-to-faer;
   both preserve result bits. Exact key equality resolves hash collisions.

Expert dimensions input/hidden:64/128,256/512,512/1024. Fixtures: independently
generated random f32 control without forced repetition (accidental exact scalar
matches are retained/counted); exact eightfold row repetition; eight exact coefficient values per
matrix. Those eight values are present at generation, **not obtained by rounding
or clustering real weights**. Banks have eight logical experts and 8/4/2 unique
experts, dimensions256/512. These intentionally favorable repetition patterns
do not establish duplication rates in any pretrained MoE.

## Observations

Selected medians in milliseconds; each has five measured windows:

| Authored case | Dense reference | Dense faer | Exact row reuse | Distributive grouping |
| --- | ---: | ---: | ---: | ---: |
| 64/128, unique | 0.01393 | 0.00454 | 0.01818 | 0.06846 |
| 256/512, repeated rows | 0.48473 | 0.04894 | 0.05898 | 1.27494 |
| 512/1024, repeated rows | 1.35277 | 0.39120 | **0.19855** | 5.32399 |
| 512/1024, repeated coefficients | 2.35136 | **0.41089** | 2.13856 | 1.96103 |

Full JSON retains all cases/windows, order, variability, setup times and errors.
Row reuse wins against faer in the small repeated-row case and approximately
halves its time in the largest repeated-row case, but loses in the medium case.
Unique controls do not justify enabling it indiscriminately. At512/1024, exact
row encoding uses796,672 versus6,291,456payload bytes (87.34% less), including
aliases. This conditional result depends on authored eightfold repeated rows.

In the largest repeated-coefficient case, distributive groups reduce projection
multiplications1,572,864→20,480 and encoded bytes6,291,456→3,319,832 (47.23% less).
Nevertheless the full expert takes1.96103ms versus faer0.41089ms: **4.77 times
slower** in this run. Saving multiplications does not remove gather/index/sum
costs or guarantee beating an optimized dense implementation. On unique weights
the grouping increases encoded storage and regresses sharply. This is a portable
scalar grouping prototype, not a proof that every specialized grouped kernel loses.

| Eight-expert bank | Dense faer | Exact whole-expert reuse, faer | Encoded payload |
| --- | ---: | ---: | ---: |
| 8 unique | 1.16117ms | 1.45232ms | 12,582,912→12,582,976bytes |
| 4 unique | 1.09913ms | 0.44818ms | 12,582,912→6,291,520bytes |
| 2 unique | 2.11079ms | 0.30241ms | 12,582,912→3,145,792bytes |

The no-duplicate bank regresses; four-unique/eight-logical bank benefits in this
measurement. Do not extrapolate the two-unique ratio into a universal speedup:
timings across cases vary with uncontrolled scheduling/cache state. Preprocessing
and interning costs are outside hot inference, exported separately; actual
end-to-end benefit depends on reuse frequency and whether duplicates exist.

All correctness checks pass. Row/whole-expert reuse remains bitwise identical to
its same-kernel baseline; distributive reassociation remains within fixed
tolerance for the four tested inputs. Max observed full-expert error among these
cases is2.6226043701171875e-6. Deliberate cancellation differs materially and is
rejected by the comparison function. Nine tests cover exact reconstruction,
signed zero/adjacent floats, cancellation, rejection, nonlinear non-equivalence,
input-scoped reuse and no-duplicate storage overhead. This is not a real-model
accuracy/perplexity or router-parity validation.

## Decision

Keep the mechanisms benchmark-only. Deduplication has demonstrated conditional
storage/compute benefits when **identical rows or experts actually exist**.
Distributivity is valid algebra, but this implementation does not outperform
faer even on the repeated-coefficient fixtures; retain that negative result.
Before runtime adoption, audit exact duplicates/positions in a future authorized
cloud model pass, including index/setup costs and trusted content identity.
Then compare a targeted implementation against the same optimized backend,
with full-model accuracy and warm/cold generation boundaries. That audit is
planned, not performed locally or authorization for another paid campaign.
