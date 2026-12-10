# ADR0036: share immutable decoder weights under bounded token turns

Status: accepted library API and opt-in experiment, not a multi-user network daemon.

PERF-048 duplicates dense weights in independent coordinator processes and does
not establish fairness. Introduce a single-owner pool borrowing one immutable
stack while each ready session owns K/V. The caller can also share its immutable
head and mutable single-owner expert cache. Use explicit maximum session count
and aggregate K/V payload admission, opaque nonreused IDs, explicit cancellation
and token-round-robin order. Reject unavailable capacity rather than enqueueing
unbounded admission requests.

One token attempt consumes a turn even when execution returns an error, retaining
the existing downstream-success K/V transaction. Wrong-turn/invalid-chunk calls
do not consume a turn. Count fairness is testable; wall-time fairness/preemption
is not promised. Caller owns ready-work availability and external deadlines.

Compare shared versus duplicated instances using the same serial token sequence
and validation procedure, with rotated fresh-process trials and sampled Windows
working set. Preserve timing regressions and distinguish payload accounting from
OS observations. Prior simultaneous network processes are a different experiment.
See [reproduction and constraints](../benchmarks/shared-sessions.md), PERF-049.

Next connect bounded admission to a trusted runtime service, manage idle/ready
sessions explicitly, and evaluate parallel expert groups independently. This does
not implement public contribution verification, global CPU/RAM quotas, network
fairness or asynchronous multi-user generation.
