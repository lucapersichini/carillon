# ADR0015: bounded explicit cost refresh

Status: accepted for the experimental runtime; 2026-10-23.

## Problem

An unused lane's observation expires. Inference cannot discover a recovery or
improvement without additional work. Importing baseline timings or silently
probing alternatives would conceal that cost and change contribution behavior.

## Decision

Expose `AdaptiveState::refresh`, a synchronous caller-initiated operation for
exactly one routed expert on one explicitly selected local/remote lane. Inference
does not call it. It uses the same model/target/endpoint/transport profile and
advertisement validation as adaptive execution; remote experts must be offered.
It can create a missing observation or replace an expired one. No arbitrary
expert IDs or filesystem paths come from the wire.

Admit at most one attempt per second per state, shared across experts and lanes.
An admitted execution or verification failure consumes that interval, imports
no observation and is never retried. Invalid preflight requests do not consume
it. `&mut self` serializes refresh and inference for that state. This is a local
guard, not a network-wide quota: creating another state can bypass it.

Caller verification of the individual expert output precedes estimator update.
Its completion timestamp is captured before verification; stale feedback is
rejected rather than made fresh. The caller decides the verifier's strength;
timing or successful transport is not proof of useful contribution. Refresh
never resets or updates assignment history. A later inference independently
rechecks eligibility and applies its usual switching margin.

The requested timeout is 1ns..60s and starts before validation. Remaining time
is passed to the RPC; expiry is checked again after verification. Synchronous
storage, CPU kernels and caller verification cannot be preempted: the function
can return after the deadline, but cannot commit a late observation. There is
no hidden background worker or replay.

`RefreshResult` separates expert execution/RPC elapsed time from whole refresh
wall time, which also includes validation, verification and estimator update.
The CLI `bench-refresh` requires explicit mutual TLS, seeds local costs only,
refreshes one remote alternative, then verifies complete adaptive inference.
Preparation, refresh, inference and command wall times are reported separately;
nested timings must not be added again.

## Limits and evidence

This is an explicit primitive, not a policy that chooses when/what to explore.
There are no global queues, memory reservations, public participation changes,
automatic recovery probes or extra remote lanes. A long TTL or explicit refresh
policy remains a caller decision. The default discovery/inference policy stays
unchanged. [Measurements and tests](../benchmarks/bounded-refresh.md) assess
correctness and extra cost, not a claimed latency improvement.
