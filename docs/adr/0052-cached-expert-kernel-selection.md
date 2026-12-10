# ADR0052: conservative cold selection, cached hot dispatch

Status: benchmark prototype accepted; production integration deferred.

Exact common-operation reuse wins only on some repetition patterns; faer is
the conservative default on the measured controls. Reanalyzing weights or
benchmarking both methods per token would defeat the intended benefit.

Use bounded coefficient sampling before constructing an optional CSE plan,
then structural/payload gates, numerical probes and three paired timing rounds.
Require more than10% CSE benefit in every round, otherwise keep faer and discard
the CSE plan. Store a function pointer on an immutable prepared expert; no hot
hashing, duplicate search, clock reads or calibration. Scope intermediate values
to each invocation, preserving gate/up versus nonlinear-down boundaries.

[Executed evidence](../benchmarks/adaptive-operations.md) records setup costs,
sample false positives, selected/direct timings and disabled/deadline controls.
Sampling can miss useful patterns; calibration can become stale under later
load changes and does not prove accuracy for arbitrary inputs. Do not claim zero
dispatch cost or always-optimal execution. Gate real-model validation, authenticated
persistent-choice identity/invalidation and eviction-independent decision metadata
before runtime adoption. Keep normal engine/peer defaults unchanged.
