# Real OLMoE expert execution between peers

Follow-up: [the same FFN now passes between two Windows11 guests](real-hyperv-peers.md).
The remainder records the original same-host process experiment.

2026-10-24. Development experiment, CPU reference F32 after BF16 import.
Source: allenai/OLMoE-1B-7B-0924, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, Apache2. Existing selected bundles
and saved independent PyTorch2.12.0+cpu oracle are reused from
[the top8 experiment](olmoe-sparse.md); no new download or whole-model run.

Two Windows processes on the same PC, explicit mutual TLS, persistent protocol
v2. Roots have eight even-ID and six odd-ID expert bundles, identical router/catalog and
oracle metadata. The selected union is14 of64 experts. Inputs are two artificial
2048-element hidden vectors, hidden FFN1024, top8/full-bank softmax. Provider
parity is reversed for a second run. Each participant uses the same Peer runtime.
Requesting peers execute their own experts and invoke missing selected experts
remotely. Missing files cannot be generated or obtained from the other root.

Reproduce from repository root, Windows with stable Rust1.98.1 and a development
Python (runtime binaries do not use Python):

```powershell
cargo build -p mesh-peer --release --features real-model --example real-peer
cargo build -p mesh-peer --release
python benchmarks/real-peers.py --oracle-directory .local-lab/olmoe-sparse-6d84c485 --output .local-lab/real-peers-NEW
python benchmarks/real-peer-faults.py --lab .local-lab/real-peers-NEW --output .local-lab/real-peer-faults-NEW
```

Build the source bundles/oracle first using the linked top8 procedure. Output
directories must be new. Harnesses generate protected identities locally; private
keys/weights are ignored by Git and are not part of published evidence.
Underlying example syntax (six required positional arguments):

```text
real-peer ROOT IDENTITY_DIR TRUST_CERT serve|check ADDRESS even|odd [tls|quic]
```

`serve` emits a ready address and serves one TLS session; `check` describes the
peer, executes every saved sample, validates every output element with
`abs <= 1e-5 + 1e-4*abs(reference)`, then emits one result JSON. Failures return
exit2, with no successful partial result on stdout. Source limit32MiB,
expert cache96MiB (four decoded experts); source/router/workspace/RSS excluded.
Each decoded expert is24MiB. These are payload limits, not a memory quota.

Raw positive/failure evidence and exact measured timings are linked by
[PERF-035](performance-index.md#perf-035--real-expert-peer-execution).
First positive probe: four inferences/8192 checked elements,32 expert executions
of which16 remote; maximum absolute error3.912e-8. One TLS connection per
direction,10/8 requests with9/7 reuse respectively (including Describe).
Initial inference walls:326.2862/243.6118ms with even provider,
279.9468/240.5500ms with odd provider. These include local and remote execution,
cache loads and application overhead. They exclude initial Describe/handshake;
the client-process timer includes those and startup. Do not add nested timings.

Only two samples per direction and no matched local timing control: this proves
real remote arithmetic/correctness, not acceleration. Logical disjoint files on
one PC do not prove capacity beyond one machine, physical LAN throughput or
independent disk behavior. No prompt/tokenizer, embeddings, attention, shared
dense layers, normalization, KV cache or text generation. Other inputs can select
unmaterialized experts and fail. No real-model QUIC/DHT/adaptive scheduling claim.

Negative probes check incompatible catalog, untrusted certificate, missing remote
weights, disconnected peer and a TCP peer that accepts but never speaks TLS.
The latter measures handshake timeout, not CPU cancellation or an established
inference-session interruption. Existing generic peer tests cover additional
protocol/session failures. Harnesses may terminate their own idle server after a
five-second teardown wait; that wait is outside reported client request time.
See [ADR0026](../adr/0026-real-expert-peer-catalog.md) and
[optional features](../optional-features.md).

Follow-up: [real expert TLS/QUIC comparison](real-transports.md). TLS remains the
example's default; the original evidence above describes persistent TLS only.
