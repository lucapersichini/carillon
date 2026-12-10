# Natural-text first-layer OLMoE reference

2026-10-25. [ADR0027](../adr/0027-bounded-first-layer-prefill.md) implements CPU
reference components before extending the distributed boundary. This is a
first-layer component check, not a complete LLM or text generation benchmark.

The checkpoint remains `allenai/OLMoE-1B-7B-0924`, Apache-2.0, immutable revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`. Input/hidden/expert sizes remain
2048/1024/64, top8/full-bank softmax; attention has16 Q/KV heads of dimension128,
RoPE theta10000 and context4096. Source BF16 weights are decoded to F32.
Only the first layer is used; no complete7B checkpoint is downloaded.

Two fixed public test strings, `The sky is blue.` and
`A small computer can share useful work.`, tokenize to5/8 tokens without added
special tokens. Twelve distinct embedding rows are fetched individually.
Tokenizer JSON SHA256:
`a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40`.
Python tokenizers0.22.1 and PyTorch2.12.0+cpu, one Torch thread, are development
tools only. The PyTorch oracle uses explicit functional operations, not a
Transformers runtime or imported remote model code.

Rust computes embedding lookup, input RMSNorm, Q/K projections and their full
RMSNorm, split-half RoPE, masked causal attention, V/O projection, residual and
post-attention RMSNorm. Every value in five phase outputs is compared to PyTorch.
The last token's Rust hidden state is then routed and evaluated through real
SwiGLU experts. Both eight-expert route orders/weights pass;12 unique experts
serve the two requests. This validates the actual chained Rust path rather than
feeding the saved PyTorch vector into the Rust expert check.

| Sequence | Prefill ms | Expert load+execution ms | Largest hidden-state error | Sparse aggregate error |
| --- | ---: | ---: | ---: | ---: |
|5tokens|67.6337|277.2814|4.5299530029296875e-6|9.685754776000977e-8|
|8tokens|117.7969|330.0146|3.6656856536865234e-6|9.685754776000977e-8|

Each row is **one sample**, release reference backend, on Windows11,
Intel i7-1355U/12 logical processors, approximately32GiB RAM, SSD storage,
Rust1.98.1. This is correctness evidence with diagnostic timing, not a speedup,
throughput distribution or comparison to PyTorch performance. Power, thermal
state, background activity and OS page cache are uncontrolled. RSS is unmeasured.
Prefill excludes initialization, oracle parsing and comparisons. Expert phase
includes source read, hashing, decoding, routing, arithmetic and accumulation.
Shared component loading takes85.6419ms; do not add phase timings to enclosing
process/deployment walls. [Raw numerical report](natural-first-layer-results/rust.json).
[Recorded environment and binary hash](natural-first-layer-results/environment.json).

The download/oracle campaign takes88.2788265s:149,418,380 downloaded bytes,
86.4581718s inside HTTPS fetch calls. Those fetch times are nested, not additive.
Previously cached expert/router bundles are SHA256-verified before reuse.
Raw binary range parts, model subsets, prompts/activations, redirect headers and
development packages stay in ignored `.local-lab`; weights are not redistributed.
[Artifact hashes and preparation summary](natural-first-layer-results/preparation.json).

Four decoded attention matrices plus Q/K norm vectors occupy67,125,248 payload
bytes. Attention scratch is163,860/262,176 bytes for5/8 tokens. The example caps
each tensor workspace at1MiB, each source bundle at33MiB, decoded attention
matrices at64MiB and one decoded expert at24MiB. These separate budgets are
**not** an aggregate RSS cap. Simultaneously retained weights, input/stage
outputs, raw source snapshots, JSON and allocator metadata must also fit.
Only selected vocabulary rows and demanded experts are present; this does not
establish capacity for the full model under a4GiB limit.

## Reproduce on Windows

Requires existing development Python/PyTorch CPU and the verified sparse oracle
directory from [the earlier extraction](olmoe-sparse.md). Use new output paths:

```powershell
python -m pip install --target .local-lab/natural-python --no-deps tokenizers==0.22.1
python benchmarks/olmoe-natural-oracle.py --output .local-lab/natural-NEW --reuse .local-lab/sparse-VERIFIED --tokenizers-path .local-lab/natural-python
cargo run -p mesh-model --release --example compare-first-layer --locked -- .local-lab/natural-NEW
```

Run extraction to completion before invoking the Rust example. Its oracle files
are local trusted development inputs, not accepted from network peers. Downloads
use exact bounded HTTPS ranges and fixed revisions. Only the two built-in strings
are supported by this harness; it is not a user-facing chat interface.

An initial comparator invocation preceded oracle completion and failed for a
missing file; it was retried only after the producer exited successfully.
The first compile also caught an unused import and a checked integer conversion;
both were fixed before numerical validation. Incremental hard-link warnings
caused Cargo to copy cache files; no runtime performance implication is inferred.

The first QUIC guest attempt was incomplete: its first client passed, then the
supervisor rejected provider PID ownership after successful client completion.
The run ended at166.8026458s; cleanup reported zero owned processes/rules/port
endpoints and both guests Off. A provider exiting between `Get-Process` and
reading `.Path` can yield an empty path; this is a plausible race, not evidence
of a numerical or QUIC transport failure. The guard now checks `HasExited`
before and after reading the path. A live different-path process is still
rejected and never treated as owned. Only QUIC was retried after the previous
supervisor had exited. Retain the failed attempt separately from completed runs.

## Distributed natural-activation checks

The existing two Windows11 Hyper-V guests (2vCPU/4GiB each, private virtual
switch) now pass both TLS and QUIC in both provider directions. Each transport
checks4 inferences,8192 output values,16 remote expert operations, one reused
authenticated connection per requester and3 bounded negative probes. Across
both completed guest campaigns:8 inferences,16,384 values,32 remote expert
operations and6 faults. Maximum aggregate error2.1606683731079102e-7.
Each node stores6 of the12 demanded experts; files and shared catalog/oracle
hashes are checked after transfer. No full expert bank is placed on either node.

These peer runs consume the **saved PyTorch natural activations**; embedding and
attention are not executed inside the guest peer example. The separate local
Rust first-layer comparison above checks the actual chained upstream path.
Do not combine these two experiments into a claim of distributed full-model
inference or text generation.

TLS campaign wall227.5007501s; successful QUIC retry157.3174452s, including
guest boots, sessions, copying/hashing, fault checks and cleanup. TLS was first;
cache/boot conditions differ, so this is not evidence of a QUIC speedup.
Both disconnected-peer probes return failure around2s; catalog mismatch and
missing expert produce exit2 with no success output. All watchdogs remain unused.
Final cleanup records zero owned processes/rules/port endpoints and both guests
Off; the independent final audit checks unchanged disk/NIC/private-switch
ownership and stopped supervisors. Guest test files remain for reproducibility.

[TLS report](natural-first-layer-results/guests-tls/report.json),
[QUIC report](natural-first-layer-results/guests-quic/report.json),
[TLS summary](natural-first-layer-results/guests-tls/summary.json),
[QUIC summary](natural-first-layer-results/guests-quic/summary.json),
[final audit](natural-first-layer-results/guests-quic/host-audit.json),
[incomplete first attempt](natural-first-layer-results/quic-incomplete-attempt.json).
The [same-host process campaign](natural-first-layer-results/processes.json)
separately passes8 inferences/16,384 values over TLS/QUIC; it is not virtual
Ethernet or physical network evidence. Its initial preparation also executed
4 TLS inferences, which are separate from those8 comparison samples.

Reproduce with a new owned lab source prepared by `benchmarks/real-peers.py`
using the natural oracle above, then run the existing
`benchmarks/test-real-hyperv-peers.ps1` once for each `-Transport tls`/`quic`.
The dedicated-guest ownership/elevation/cleanup requirements in
[the lab guide](real-hyperv-peers.md) still apply. Saved evidence uses
`benchmarks/summarize-real-hyperv-peers.ps1 -EvidenceDirectory DIRECTORY -WorkloadPath docs/benchmarks/natural-first-layer-results/workload.json -OutputPath SUMMARY_JSON`;
CI verifies both completed reports without provisioning machines. Omitting the
fixture retains the historical artificial-input validator. The probe now selects
an even expert actually routed by the first sample rather than a fixed ID.

## Next boundary

The existing two dedicated Windows11 guests remain suitable for transport,
disjoint-weight correctness, corruption and bounded failure checks with saved
natural activations. They share a physical host and cannot prove aggregate
independent RAM, physical LAN scaling or20-node model capacity. Cloud is not
required for this increment. First complete the remaining layer/decoding work,
then compare independent physical PCs (LAN) or an explicitly budgeted cloud
campaign. No cloud resources or driver changes are part of this experiment.
