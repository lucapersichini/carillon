# ADR0026: opt-in real expert catalog in the universal peer

Accepted 2026-10-24 for development validation, not full-model serving.

`mesh-model::RealCatalog` loads router and SwiGLU expert selections from a local
`catalog.json`. `mesh-peer` feature `real-model` adds `PeerModel::Real` and
`Peer::with_real_experts`; the normal synthetic CLI remains unchanged. The same
Peer can request and provide experts. No Python dependency or upstream numerical
code is added to the production runtime. The real path uses existing F32 gated
reference kernels; other named ComputeBackend implementations are rejected.

The catalog format is `mesh-gated-catalog-v1`, full-bank softmax only. It records
model/revision, input/hidden dimensions, total experts/top-k, SHA256 digests and
ordered tensor names (gate/up/down). The only file paths are locally configured
root plus `router.safetensors` and `expert-{canonical_integer}.safetensors`.
Descriptor `file` fields are not interpreted. Network inputs contain expert IDs
and activations, never file paths or executable code. Missing files fail on lazy
load; there is no synthetic regeneration fallback.

Protocol v2, ALPN, request correlation, finite tensor/size validation, mutual TLS
and persistent-session deadlines are reused. Model identity is SHA256 of domain
`mesh-real-swiglu-f32-catalog-v1` followed by the **exact catalog bytes**. Both
peers must receive identical catalog copies, including whitespace, even when
their physical expert files differ. The hash binds provenance, layout, router,
expert digests and numerical selection; it is not a proof of useful contribution
or a substitute for certificate trust. A Config adapter supplies existing wire
geometry; its seed and synthetic memory budget do not generate real weights or
set the real cache budget. No protocol v3 or model-download service is introduced.

Catalog limit1MiB, provenance/name fields256bytes, up to4096 expert IDs,
dimensions<=65536, top-k<=16, decoded router<=32MiB, one decoded expert<=256MiB.
Underlying Checkpoint source/header/selection limits and integrity checks remain.
Example source limit32MiB and decoded expert cache96MiB are explicit. Router,
source buffers, temporary numerical workspace, parser/TLS/OS/allocator overhead
are outside cache payload accounting. This is not process RSS admission.

RealCatalog owns a single sequential LRU. Peer wraps it in a Mutex with try_lock:
busy access fails instead of building an unbounded waiting queue. Router uses
Arc without copying its tensor on every inference. Expert execution/aggregation
is sequential in ascending selected ID, preserving the oracle accumulation
order; dispatch is not a new parallel scheduler. Real cache metrics are exposed
on RealCatalog, not mapped onto synthetic peer CacheStats.

The example `real-peer` uses explicit certificate pinning, one persistent TLS
connection per server process and two-second per-operation deadlines. Numerical
CPU work is synchronous, not preempted by a wall quota. Parent harness watchdogs
bound process waits; an idle server accept is otherwise not globally timed.
Activation privacy limitations remain: trusted remote peers see intermediate
vectors. Default CLI/discovery, QUIC real-model measurements, multi-provider
placement and automatic expert discovery are outside this change.

[Executed scope and reproduction](../benchmarks/real-peers.md) validate actual
OLMoE weights in two independent processes with complementary files and an
independent saved PyTorch oracle. Future work: natural hidden-state traces,
guest/physical LAN trials, multiple providers/resource admission, quantized
backend evaluation, then attention/KV/decoding and actual capacity benchmarks.
