# Dense projection thread budget: local synthetic scaling

2026-10-30, indexed as [PERF-092](performance-index.md). Decision:
[ADR 0061](../adr/0061-opt-in-dense-projection-thread-budget.md). Raw windows:
[dense-thread-results.jsonl](dense-thread-results.jsonl). No real weights, network, VM or cloud
resource; synthetic weights only.

## What was measured

`dense-thread-bench` (`mesh-engine`, feature `faer-cpu`) builds the dense work of one OLMoE decode
token: 64 distinct 2048x2048 attention projections (16 layers x q/k/v/o, 1.07 GB; distinct
matrices, so none stays in cache between uses) and the 50304x2048 vocabulary head (412 MB), 1.48 GB
of F32 weights in total. Each window runs 4 token passes; the four thread budgets (1, 2, 3, 4)
rotate through the timing slots over 15 windows, reversing on odd windows. The digest of every output
bit is compared with the one-thread run. Windows x86-64, Intel Core i7-1355U, 34,029,125,632 bytes of
RAM, Rust 1.98.1 release, other desktop load uncontrolled.

```text
cargo run --release -p mesh-engine --features faer-cpu --example dense-thread-bench 15 4
```

## Results

Median window mean for one token's dense pass (initialization excluded):

| Threads | Token pass median (min-max) | Against 1 thread | Effective GB/s |
|---:|---:|---:|---:|
| 1 | 82.22ms (76.27-101.54) | - | 18.1 |
| 2 | 65.37ms (61.87-90.23) | -20.5% | 22.7 |
| 3 | 70.04ms (63.94-98.67) | -14.8% | 21.2 |
| 4 | 74.56ms (67.97-120.11) | -9.3% | 19.9 |

The vocabulary head alone (412 MB) went from 32.97ms to 26.73 / 23.29 / 21.34ms with 2 / 3 / 4
threads, with a wide spread (minimum 21.25ms, maximum 39.32ms at one thread) that shows the desktop
was noisy during this run. Every thread budget returned bit-identical outputs.

An earlier run that re-used one 2048x2048 matrix ten times in a row (cache resident) showed -12%
in one run and +14% in the next for the same matrix; it did not model decode and was replaced by the
token pass above. Per-projection start-up of the helper threads is part of every number.

## Reading

- The dense pass looks bandwidth limited on this CPU (a hypothesis, not profiled): one thread streams
  about 18GB/s and two threads reach about 23GB/s; more threads add contention and start-up cost.
- Two threads would save about 17ms of the dense pass of a token on this machine, a few percent of a
  full resident token; the remaining dense time and the experts are unchanged.
- This is a client CPU. A cloud server core may stream memory at a different rate, so the gain can differ
  and must be measured on the real pilot; nothing here is a real-model result.

## Not established

Real-model whole-token benefit, server cores, prompts with many tokens (prefill runs unsplit), other
operating systems, power or thermal limits, interaction with a busy desktop, and any default
change. n is 15 windows of one local run on a noisy machine.
