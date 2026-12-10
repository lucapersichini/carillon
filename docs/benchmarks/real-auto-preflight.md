# PERF-084: real-checkpoint Auto comparison preparation

Status at preflight commit `eaa05ac`: driver and offline admission implemented.
The subsequent [PERF-085 cloud experiment](real-auto-generation.md) is complete,
numerically verified and cleaned up. The following preserves preflight history.
No pretrained weights were loaded on the developer machine. No new cloud
resources, downloads, paid campaign or hosted CI were launched here.

`mesh-peer` example `cloud-generate`, built with `--features faer-cpu`, now
accepts `--cpu-backend auto` for **local dispatch inside the owned Linux cloud
lab**. It uses the same faer dense attention/head as `--cpu-backend faer`, and
`CatalogProvider` for expert groups. The older reference/matrix/faer behavior
and default reference remain intact. Remote Auto is rejected before model I/O;
worker policies need independent integration/validation first. Normal CLI and
production defaults are not changed by this experiment.

Auto is not permission to round weights. Newly prepared original-BF16 catalogs
carry verified dtype metadata. A legacy catalog without it falls back to F32;
the comparison checker rejects that as an untested BF16 hypothesis. Do not
relabel an unverified artifact manually. All compared processes must use the
same newly prepared catalog/model identity. Dtype/integrity errors fail normally.

## Frozen comparison contract

- Same artifact/build, model, prompt IDs, four prediction limit and one kernel
  thread. Use the existing cloud bootstrap guard; no model upload from the PC.
- Compare explicit `reference`, `faer` and `auto` runs. Reference is the native
  numerical control; faer versus Auto is the performance pair with equal dense
  kernels. Require reported `OriginalBf16(Auto)`, not just the requested name.
- Equal 420 MiB cache budgets, source limit 33 MiB, 64 KiB group output limit;
  original session budgets remain. Auto preserves cache/profiling state when
  returning catalog ownership after generation.
- Rotate and mirror execution order across repetitions. Retain initialization,
  first-call/OS-cache state, misses, loads, evictions, resident/peak payload,
  process RSS and profiling status. Equal budgets do not mean equal residency:
  gains can combine avoided reloads and faster compute. Do not report all gains
  as a pure kernel improvement. Separate profiled from unprofiled clocks.
- Compare every logit with the historical real-checkpoint gate
  `1e-4 + 2e-4*abs(reference)`, exact greedy IDs and routes. Preserve failures;
  do not raise tolerance to get a pass. Native reference is not an independent
  oracle; run the existing independent original-BF16 PyTorch check before a
  pretrained default promotion.

Inside the dedicated cloud node, retain the JSON stdout for each invocation:

```sh
cloud-generate ROOT PROMPT 4 local UNUSED UNUSED --cloud-lab --cpu-backend reference
cloud-generate ROOT PROMPT 4 local UNUSED UNUSED --cloud-lab --cpu-backend faer
cloud-generate ROOT PROMPT 4 local UNUSED UNUSED --cloud-lab --cpu-backend auto
```

The existing environment/bootstrap guard is still required. The command does
not create a lab. For profiling, append `--profile-experts` consistently to all
three controls; omit it for headline unprofiled timing. The 1–4 token experiment
limit remains and is not a sustained token-throughput benchmark.

Offline admission (no network/model access):

```sh
python benchmarks/compare_auto_generation.py reference.json faer.json auto.json
python -m unittest discover -s benchmarks -p test_compare_auto_generation.py
```

The checker rejects different model IDs/prompts/cache budgets/threads/routes,
missing BF16 selection and inconsistent steps. It preserves numerical violations
as a failed report. `first_prediction_ms` includes prefill and the first logits;
it is not a pure prefill clock. Remaining prediction clocks are reported
separately, with no decode estimate for a one-step sample. A single triplet is
not evidence of a speedup or steady-state throughput. Full source/numerical and
performance provenance must accompany any future saved campaign.

## Budget gate

A read-only account-verified the provider's cost report query on 2026-10-29 showed about
USD 3.73 posted usage offset by credits over the inspected period. Records are
still estimated; unposted usage and final billing are not proved complete.
Original identifiers and billing details remain private. Do not use net credits
as free headroom under the EUR 15 spending ceiling. Before provisioning, reconcile
all previous campaign bounds, current prices/FX, ancillary reserve and teardown
allowance into a prospective cumulative budget. No launch or additional retry
is authorized by a successful read-only query alone.

## Executed preparation checks

Local Windows driver unit harness: 14 tests with faer, 14 without faer, including
explicit local Auto selection, rejection when unavailable, remote-policy and
malformed-input guards. Three offline comparison tests pass, including numerical
failure retention and silent-fallback rejection. First faer test build reported
16.11s, non-faer build 22.62s; individual unit suites 0.03s. These are build/test
clocks, not real-model performance. Workspace compilation, 358 tests, formatting and all-target Clippy passed.
The initial sandbox socket failures/stall and successful unchanged unsandboxed
rerun are preserved in [validation metadata](real-auto-preflight-validation.json)
and PERF-084. No real-model performance result is claimed.
