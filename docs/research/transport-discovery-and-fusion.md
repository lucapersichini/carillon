# Feasibility: QUIC, DHT, Candle, reduced copies, mmap and fusion

Reviewed 2026-10-22 by the research agent and integration agent, using primary upstream documentation/source and the current Mesh-MoE implementation. This report does not claim those dependencies were integrated or benchmarked. The TCP/TLS persistent-session experiment was independently executed; see ../benchmarks/persistent-sessions.md.

## Pinned upstream inventory

| Project | Source revision inspected | License declaration |
|---|---|---|
| [Quinn](https://github.com/quinn-rs/quinn/tree/ecc0dcfdeaec996d276da31d836f965753b66ea4) | ecc0dcfdeaec996d276da31d836f965753b66ea4 | MIT OR Apache-2.0 |
| [rust-libp2p](https://github.com/libp2p/rust-libp2p/tree/a8fe2d3dea21c34b862f70fd29dbb889a3426de9) | a8fe2d3dea21c34b862f70fd29dbb889a3426de9 | MIT |
| [Candle](https://github.com/huggingface/candle/tree/12bb5d1f6350f4ea9827d9086f213feec1f0af6a) | 12bb5d1f6350f4ea9827d9086f213feec1f0af6a | MIT OR Apache-2.0 |
| [memmap2](https://github.com/RazrFalcon/memmap2-rs/tree/4692b056b327aa08dace3a7e345a99e4cff77534) | 4692b056b327aa08dace3a7e345a99e4cff77534 | MIT OR Apache-2.0 |

SHAs were retrieved through GitHub API. Versions must distinguish published packages from branch manifests: Quinn docs 0.11.12 versus development manifest 0.12.0; Candle inspected manifest 0.11.0; libp2p-kad published docs 0.49.0; memmap2 docs 0.9.12. A future dependency integration must pin its actual selected release and preserve applicable notices, including native/transitive dependencies. None was added to Cargo.lock in this increment.

## QUIC: experimental transport, measure against a fair baseline

[Quinn 0.11.12](https://docs.rs/quinn/0.11.12/quinn/) supports bidirectional streams and endpoints that both initiate and accept connections. Independent streams are relevant to concurrent expert requests; a sequential request stream does not establish that benefit. [RecvStream](https://docs.rs/quinn/0.11.12/quinn/struct.RecvStream.html) offers chunk reads that can avoid a caller-buffer copy, but chunks are not application frames and partial read cancellation needs explicit handling.

Use one authenticated connection per peer and one bounded bidirectional stream per request. Disable 0-RTT initially; resource-consuming inference must not be replayed implicitly. Match certificate/identity validation, frame bounds, timeouts, expert precision and workloads against persistent TCP+TLS. Bound concurrent streams, bytes and work admission. Quinn is async; the current synchronous Transport API requires a deliberate async boundary rather than a new Tokio runtime per request. UDP reachability, NAT and relay behavior must be tested; QUIC is not assumed to solve them automatically.

Experiment: concurrency 1/2/8/32; three expert shapes; loopback, isolated LAN, then controlled RTT/loss in a dedicated network environment. Include a small response competing with a large one. Measure handshake time, p50/p95/p99, throughput, CPU, memory, cancellations, recovery and errors. Report cold connections and reused connections separately. QUIC has not yet been benchmarked here and is not the default.

## DHT: required future peer discovery, separate from execution

The user requires every cooperative node to use a DHT to announce expert ownership. Adopt Kademlia provider discovery for that future network; static addresses remain only the current laboratory bootstrap. In [libp2p-kad](https://github.com/libp2p/rust-libp2p/blob/a8fe2d3dea21c34b862f70fd29dbb889a3426de9/protocols/kad/src/behaviour.rs), providing and finding providers are separate from fetching/executing content. Stopping provision does not immediately revoke already distributed announcements. TTL, refresh and filtering matter; see the [provider-record specification](https://github.com/libp2p/specs/blob/master/kad-dht/README.md).

Planned key: domain/version plus model revision/content hash, layer/expert identity, weight digest and dtype/layout. A provider means a candidate able to load/serve that exact artifact, not proof of current RAM residency, correctness or capacity. Do not republish on every LRU eviction. Discover candidates in the DHT, then authenticate them, check a bounded descriptor and measure live availability before scheduling. Keep activations, prompts and weights out of the DHT.

Current TLS peer identity hashes the leaf certificate. libp2p PeerId uses its identity key; these are not interchangeable. Before integration, specify a stable node identity and signed binding to transport certificate/public key, including renewal, expiry and replay rules. Provider records alone do not verify computation or contribution. Enforce record/query limits and TTL; test stale/false records, Sybil resistance assumptions, bootstrap, NAT and reachable-versus-relayed peers. An outbound-only peer may need client-mode DHT plus reachable provider/relay arrangements; do not require every residential node to be a public DHT server.

Experiment: 5–20 independent local processes, replicated expert providers, join/leave/crash/restart and stale/incompatible records. Measure lookup p95, control traffic, discovery-to-success latency and failover. Validate a provider directly before using it. This DHT has not been implemented yet.

## Candle: candidate CPU backend, verify the materialization path

Inspect [CPU backend](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/src/cpu_backend/mod.rs), [features](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/Cargo.toml), [Safetensors](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/src/safetensors.rs) and [GGUF](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-core/src/quantized/gguf_file.rs). CPU storage is owned; mapped Safetensors loading can still materialize Tensor data. GGUF's inspected tensor read allocates a raw-data buffer and reads it. A mapped file wrapper does not prove zero-copy tensor execution or identical support for every quantization.

Prototype only the necessary candle-core/candle-nn CPU pieces. Compare identical f32 tensors to ReferenceBackend and MatrixBackend before choosing native acceleration features. Keep model/device/layout-specific handles possible; do not force future quantized/GPU tensors through an owned f32 conversion on each request. Measure dependency/build complexity, initialization, expert load and steady compute separately. Candle has not been independently run in Mesh-MoE.

## Copies, serialization and memory mapping

Current protocol v2 uses big-endian f32; encode builds a frame Vec, receive reads a body Vec, and decoding builds owned floats. These are targets for measurement, not proof that serialization dominates. First instrument allocations/copies and CPU per input size. Compare current codec against bounded streaming or reusable owned buffers while keeping frame validation, finite checks, request correlation and deadlines. A borrowed tensor view is useful only if ownership, alignment and lifetime remain valid. TLS/kernel/backend copies still exist; call this reduced-copy rather than end-to-end zero-copy.

Current expert files have an 18-byte header and big-endian floats. On this little-endian host, blindly casting mapped bytes to aligned f32 is incorrect. A mapped format would need explicit versioned offsets, alignment, endianness/layout and an ownership model. [memmap2 safety](https://docs.rs/memmap2/0.9.12/memmap2/struct.MmapOptions.html#safety) requires addressing externally modified/truncated files; checking a hash once is insufficient for later mutation. Retain safe decoded loading until immutable publication and platform guarantees are designed.

This is not Linux-only. [memmap2](https://github.com/RazrFalcon/memmap2-rs) provides a cross-platform mapping abstraction, including Windows and macOS targets; Unix mmap and Windows file mapping are platform mechanisms behind that concept. Some options are platform-specific. The implementation must test each target's file-sharing, mapping lifetime, deletion/replacement and memory-accounting behavior, rather than exclude Windows or assume identical behavior.

Mapping virtual bytes does not bound resident pages or OS page cache. Measure RSS/working set, page faults, logical/physical I/O and first/warm latency separately. Compare ordinary reads, mapped container plus copy, and a genuinely mapped-compatible backend; mmap is not enabled in the production path yet.

## Operator fusion: feasible, but some fusion already exists

Implementation follow-up: caller-owned CPU workspaces and limited fusion are
measured in ADR0019/PERF-025; latency is mixed, so opt-in. Single-buffer v2 encoding
and bounded TCP/TLS scratch now implement the first reduced-copy step; see
ADR0020/PERF-026 and `docs/benchmarks/reduced-copy-codec.md`. Decoded vectors and
endian conversion remain, and actual routed codec benefit is unmeasured. No mmap
or Candle production integration is implied by these experiments.


Local source inspection: Reference/Blocked computes dot+bias+finite check+ReLU before writing each hidden element; W2 similarly combines dot and bias. MatrixBackend already combines bias/finite/ReLU in one epilogue loop after GEMM. It still allocates hidden/output and performs separate product validation. Aggregation combines expert weight multiplication with the running sum. Do not describe the current path as separate full tensors for every elementary operator.

At the pinned Candle revision, [Linear](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-nn/src/linear.rs) calls matmul then broadcast_add. This is not evidence of automatic FFN fusion. [Custom normalization ops](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-nn/src/ops.rs) demonstrate specific composed kernels; [MoE paths](https://github.com/huggingface/candle/blob/12bb5d1f6350f4ea9827d9086f213feec1f0af6a/candle-nn/src/moe.rs) require backend-specific auditing before assuming CPU support. Graph capture/dispatch reuse and arithmetic kernel fusion are different optimizations.

Feasible next: caller-owned workspace or execute_expert_into, preserving per-call concurrency ownership; fewer intermediate allocations/scans; optional weighted accumulation without a per-expert output allocation. Preserve overflow/finite checks and route order. Matrixmultiply's current sgemm API does not expose a ReLU epilogue; do not replace mature GEMM with handwritten kernels without measured benefit. Whole-FFN fusion, GPU-specific kernels and fusion across remote experts are deferred.

Experiment: identical matrices, three shapes, true per-expert batches 1/16/64, matched thread limits; compare existing reference/matrix, workspace reuse, explicit epilogue changes and Candle CPU. A loop of single-token calls is not batched GEMM. Include routing gather/scatter and batching wait. Measure steady-state latency/throughput, p95, allocations, workspace peak and RSS, separating weight load/packing. Check odd shapes, cancellation, near-zero/negative bias and overflow; initial tolerance follows existing tests: abs_err <= 1e-6 + 1e-4 * max(abs(reference),abs(candidate)). Record worse performance as well as improvements.

## Engineering decision and sequence

1. Finish measured persistent TCP/TLS baseline (implemented in this increment).
2. Prototype equivalent Quinn transport and compare under matched conditions before choosing a default.
3. Define stable identity/provider keys and implement bounded Kademlia provider discovery as required for the cooperative network; test churn before public exposure.
4. Prototype Candle CPU, reusable workspace/fusion and reduced-copy serialization independently, so performance causes remain attributable.
5. Introduce mmap only with a compatible format/backend and safe immutable lifetime design; then measure actual resident memory.

Initial progress on item 2: the sequential authenticated Quinn adapter and localhost comparison are now implemented (ADR0007, architecture/quic.md, benchmarks/quic-comparison.md). This is not the full concurrency/controlled-loss experiment specified above, and results do not select QUIC as default. Items 3–5 remain implementation tasks. No giant checkpoint, public discovery network or GPU backend is justified by this research alone.

## Subsequent implemented increments

The report above describes the initial research state. QUIC was subsequently integrated and measured in ADR0007 and docs/benchmarks/quic-comparison.md. Bounded loopback Kademlia discovery and stable signed node identities were then integrated in ADR0008 and docs/architecture/discovery.md. The selected published control-plane packages are libp2p0.57.1, identity0.3.0, kad0.49.0, identify0.48.0, tcp0.45.0, noise0.47.0 and yamux0.48.0. Their exact checksums and all transitive versions are in Cargo.lock. Published-package source inspection found that MemoryStore's max_provided_keys does not bound unknown remote keys, and that repeated Identify/routing updates need cumulative address limits; the implementation adds a finite key whitelist and address pruning. Multihop loopback lookup and explicitly trusted TLS inference are independently exercised by process integration tests and benchmarks/discovery.ps1. This does not establish public-network readiness. Candle, memory mapping and further copy/fusion optimizations remain unimplemented research candidates.

2026-10-23 follow-up: bounded direct metadata observations and same-provider expert
request grouping are implemented as explicit experimental paths (ADR0018).
The routed TCP/QUIC comparison in docs/benchmarks/roundtrips.md verifies1080
outputs and reports preparation costs, optional protocol opcodes and telemetry
limitations. It does not implement operator fusion, reduced-copy codec, mmap or
Candle. Those candidates remain separate experiments in the order above.
