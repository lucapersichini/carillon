# Authored cache replay and cloud profile forwarding

Executed 2026-10-28 on Windows x86-64, Intel Core i7-1355U, 34,029,125,632 bytes
reported RAM, Rust 1.98.1. [Raw observations](catalog-cache-profile-results.json)
include normalized-LF source fingerprints, hardware, counters and phase clocks.
PERF-072 in [the performance index](performance-index.md) remains the single cost
ledger. Newly authored tiny matrix bundles only: no pretrained model or cloud
resources are used in this experiment.

## Reproduction and scope

```sh
cargo test -p mesh-model --example catalog-cache-bench --locked
cargo run --release -p mesh-model --example catalog-cache-bench --locked -- NEW_FIXTURE_DIRECTORY
```

The parent directory must exist; the fixture directory must not exist. Existing
directories are refused. Four synthetic expert bundles, a router and a manifest
are written there and retained for inspection. No network, arbitrary checkpoint
import or recursive deletion. Output is one JSON document on stdout. Use a new
directory for another run. These commands work in PowerShell and Unix shells.
Reference backend, sequential execution, release/default target CPU, no GPU or
target-cpu=native flags.

Four experts, input64, hidden128, F32 payload98,304bytes/expert. Every case uses
the explicit expert trace `[0,1,0,1,2,3,0,1]`, bypassing routing and Transformer
layers. Budgets hold1/2/4decoded experts; three rounds rotate each budget through
each order position. Each case opens a fresh catalog and executes the trace
twice with the same cache. Profiling counters reset without clearing weights;
outputs must stay bitwise identical across budgets/phases.18observations total,
three per budget/phase. All are profiled; observer overhead is not measured.

## Results

| Decoded capacity | Empty-cache misses /8calls | Retained-cache misses /8calls | Median empty trace | Median retained trace |
| --- | ---: | ---: | ---: | ---: |
|1expert /96KiB|8|8|3.1211ms|2.9409ms|
|2experts /192KiB|6|4|2.1831ms|1.4876ms|
|4experts /384KiB|4|0|1.5144ms|0.0754ms|

Miss counts agree across all three repeats. Fully resident replay has eight
hits and zero read/hash/structure/decode calls. Its median expert compute is
0.0717ms and inclusive cache access0.0006ms. One-expert replay still loads eight
times: median read1.7174ms, SHA2560.4357ms, decode0.4609ms. These phase medians
are not additive components of a median total. Read includes opening/allocation
and OS-cache effects, not pure physical SSD service time. Cache access contains
load phases: never add parent and children. Catalog initialization is outside
trace wall, recorded once per pair (zero on the retained phase).

Payload budgets are respected. RSS, OS page cache, storage type, CPU interference
and power/thermal state are not independently controlled/measured. Tiny files
and sub-millisecond compute make this a mechanism check, not a realistic OLMoE
load/compute ratio, LLM speedup, throughput or storage benchmark. It does not
predict cache hit rates for large models, longer contexts or multiple users.

## Cloud forwarding: offline validation only

The guarded full-checkpoint controller accepts `--cpu-baseline --profile-experts`
together; both default off. Profiling without CPU baseline rejects before
resource operations. A matching artifact must advertise `expert_profiling: true`
before checkpoint download. Each of15local CPU jobs forwards strict Boolean
`profile_experts: true`; remote/non-Boolean profiling rejects before config/native
work. Four fault checks and the reference-policy QUIC recovery stay unprofiled.
The16record/61prediction oracle, resource/deadline/cleanup bounds and default
campaign are unchanged. This is preparation, not spending approval or a launch.

Controller validation requires exact schema/scope, bounded integer counters,
zero failures for successful records, calls matching cache hits/misses and full
route counts, and child times within inclusive cache wall. Saved completed
samples enter partial-reference evidence before profile checks. Bad profiles
fail the campaign while still permitting numerical checking of those records;
partial oracle success never masks the original failure. Reply-size limits
remain.78offline cloud-kit tests pass, including the mocked full fault/recovery/
reference sequence with profiling enabled. No real checkpoint is executed.

Next reconcile cumulative budget/billing and freeze a real profiling campaign.
Design persistent full-model cache/budget comparisons separately: this small
benchmark does not change the cloud cache allowance, implement persistent cloud
requests or establish multi-core/distributed optimized performance.
