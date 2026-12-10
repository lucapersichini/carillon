# Owned BF16 CPU adapter: authored validation and diagnosis

2026-10-29; [API/contracts](../architecture/bf16-cpu.md),
[ADR0058](../adr/0058-experimental-bf16-owned-cpu-adapter.md), PERF-081.
Original coefficients remain BF16, activations and accumulation remain f32.
This is an opt-in library adapter, not full-model/catalog/network integration.

## Reproducible evidence

Source revision6e03df1; full revision, source fingerprints, timing boundaries,
checks and hardware are in [validation JSON](bf16-adapter-validation.json).
Unmodified [first](bf16-adapter-windows-1.json) and
[second](bf16-adapter-windows-2.json) sweeps use that same source.
The benchmark/adapter source fingerprints are checked against the Git revision.
No `target-cpu=native`: the portable release artifact selects AVX2/FMA at runtime.
An initial exploratory run before a documentation-only kernel comment change
took1.929s; its private evidence is retained, excluded from paired-sweep counts.

Windows build26300, Intel Core i7-1355U, 10cores/12logical processors,12MiB LLC,
approximately32GiB RAM, Rust1.98.1/faer0.24.4. Only the launcher and child are
pinned to logical CPU0, then restored. Frequency/thermals/background processes
and P/E-core classification are uncontrolled. No Linux/ARM or physically
unsupported-ISA machine is validated here; forcing the portable policy tests
its code path on the Windows host. No hosted Actions, cloud, VM or server use.

Three input/hidden shapes128/64,512/256,2048/1024; four seeds42/59/76/93;
broad authored BF16 distributions with and without rare exponent outliers.
Four deterministic input vectors per case. This reproduces the earlier
outlier-generator specification, not measured real-model activation statistics.
Per sweep:24cases,96Auto/Portable bit comparisons,480windows/1920timed complete
expert calls. Two sweeps total960windows/3840calls. Order alternates ABBA/BAAB,
five rounds with four calls/window; reported latency is a median of ten window
means, not a p99 distribution. Setup, wider-reference work and warm-up are
outside timed expert calls; validation/output/scratch allocation inside the
actual adapter and faer calls are included. All weights are RAM-resident and
both BF16/F32 representations coexist for comparison. No SSD read/load-rate or
DRAM-bandwidth measurement.

## Results and limits

The first matched large-shape sweep yields faer/adapter median ratios1.63–1.75,
the second1.64–1.72 across all eight large cases. Restricting to the four
large cases also passing historical parity gives1.67–1.75 and1.66–1.72.
This repeats the earlier benefit through checked library APIs and portable
build dispatch. It is an authored expert-latency result, not evidence of
real-model speed, distributed throughput or token-rate improvement.

A large expert owns12,582,912coefficient bytes, versus25,165,824bytes in the
comparison F32 expert, with16,384bytes conservative vector workspace. The
adapter stores no F32 shadow, decoded row or lookup table. Checkpoint source
bytes during import are a separate lifetime/budget; tested owned weights remain
usable after source release. Process-peak observations in the linked metadata
include both comparison representations and builders, not BF16-only RSS.

### Numerical diagnosis stays separate from software success

All24cases in both sweeps pass fixed `1e-5+2e-4*abs(reference)` full-output
comparisons of the adapter with wider f64 SwiGLU, and96/96Auto/Portable output
bit comparisons per sweep. The largest adapter/f64 normalized error is0.53960
(1is the limit); faer/f64 reaches0.58410. These are measured cases, not a
proof for all inputs or an official model oracle.

Historical serial-reference parity still fails on4of24cases in each sweep,
all large outlier cases. Old serial/f64 error reaches2.83661times the limit;
adapter/serial reaches2.72112. The three individual projection checks using
identical inputs remain within tolerance (serial/f64 maxima gate0.25495,
up0.21142, down0.73364). Local tolerances do not compose into the same full
SwiGLU output guarantee: changed reductions/rounding and intervening activation
propagate through the complete calculation. The down diagnostic deliberately
uses common serial-hidden input; full f64 uses its own wider hidden state.

This supports distinguishing coefficient preservation from reduction-order
sensitivity. No source bit was rounded, no threshold changed, no historical
failure removed and no reference default replaced. The full diagnostic
continues to exit1, with20/24cases strictly passing both contracts. It must not
be described as an entirely successful parity campaign or used to promote a
production default. General shared-product/pair kernels are not adopted here.

## Verification and next integration gate

Eight new library tests cover finite-bit preservation, nonfinite/overflow and
dimension guards, payload/workspace admission, portable/SIMD tails and exact
reduction agreement, original-BF16 import, aggregate selection budgets and
checksum-verified bundle execution after source release.336workspace tests
with BF16/faer enabled pass, plus3offline evidence tests. Build, formatting,
default Clippy and combined BF16/faer/parallel/tokenizer all-target Clippy pass.
Existing workflow library/Clippy steps include BF16 for future CI runs without
adding jobs; none were triggered for this branch.

Reproduction commands are in the API guide. Evidence-only validation:

```text
python benchmarks/bf16_adapter_analysis.py docs/benchmarks/bf16-adapter-windows-1.json
python -m unittest discover -s benchmarks -p test_bf16_adapter_analysis.py -v
```

The checker validates coverage, fixed outcomes, clocks, payloads and ordering;
it does not rerun floating-point arithmetic. Future work must integrate a typed
BF16 catalog/cache policy with correct byte accounting and content identity,
then compare a separately authorized real checkpoint against independent model
outputs before enabling a full inference path. Current normal CLI, peer,
generation and cache behavior remains unchanged.
