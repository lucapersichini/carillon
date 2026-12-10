# Research log: from a synthetic mesh to Qwen3.6 on a ring of PCs

This is the project's running narrative, kept in the order the work happened: each paragraph states what was built or measured, links the report and the raw results, and says what the result does not show. It was the project's front page until the work settled on one model; the [README](../README.md) is now the short version, and [results](results.md) groups the findings by topic.

Experimental cooperative MoE inference in Rust, with CPU-only execution and
bounded expert storage. Development repository; no stable release yet.
Production text generation and public-network deployment remain planned.

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) ·
[Community conduct](../CODE_OF_CONDUCT.md) · [MIT license](../LICENSE).
[Changelog](../CHANGELOG.md) · [Development and CI](development.md).

Quick start with the pinned Rust toolchain:

```sh
cargo build --workspace --locked
cargo test --workspace --locked
cargo run -p mesh-cli -- run-local --experts 32 --top-k 2 --hidden-size 256 --seed 42
```

These Cargo commands work from PowerShell as well as a Unix shell. The example
executes synthetic inference on CPU; it does not load a language model.

[Implementation roadmap and current status](roadmap.md).
[Optional features: defaults, activation, prerequisites and limitations](optional-features.md).
[Published Windows test metadata](benchmarks/metadata-privacy.md).

[Managed local catalog generation](architecture/automatic-catalog-generation.md)
now uses **Auto by default**. Original BF16 is selected for supported catalogs,
shapes and CPUs, with explicit F32 overrides. Mesh-model includes BF16 capability
in its default build. [Complete real OLMoE CPU tests](benchmarks/real-auto-generation.md)
also pass independent PyTorch verification: Auto is favorable against matched
faer controls in all six short comparisons. Weight lifecycle remains the main
bottleneck. Broader quality/multicore/distributed gates remain; historical
CLI/reference/cloud-driver policies are unchanged.

An [opt-in adaptive catalog API](benchmarks/runtime-adaptive-catalog.md)
now chooses faer or exact repeated-block execution once and reuses decisions
across verified weight reloads. Tested on authored files locally; normal CLI,
peer and full-model execution defaults are unchanged. Real-weight applicability
and end-to-end generation gains are not yet established.

A [read-only reuse audit](benchmarks/reuse-audit.md) can inspect an existing
trusted catalog before execution, separating storage duplicates, reusable
operations and scalar grouping. It is validated on authored F32/BF16 files;
the subsequent [real-weight cloud census](benchmarks/reuse-audit-real.md)
covers16OLMoE experts, with no within-expert row/32-block repeats and a theoretical
scalar grouping opportunity. It does not measure inference speed or model quality.

The subsequent [matched expert-kernel comparison](benchmarks/distributive-catalog.md)
tests that opportunity: the current scalar-group prototype passes numerical
checks but is25.69..27.47times slower than faer with larger payloads. It remains
benchmark-only; runtime defaults and full-model quality claims are unchanged.

The [full-checkpoint cloud pilot](benchmarks/cloud-full-checkpoint.md)
now generates four-token continuations for three prompts using complete OLMoE
weights. Fifteen local/persistent-TLS/QUIC samples pass independent handwritten
PyTorch checks on all 3,018,240 logits and greedy IDs. The historical campaign's
silent-QUIC assertion failed before recovery; the later
[CPU comparison campaign](benchmarks/cloud-cpu-baseline.md) now passes all
four fault checks and independently verified distributed QUIC recovery.
Cloud cleanup is verified; the ordinary CLI remains synthetic. Preliminary
timings use a serial native reference baseline and do not establish a general
speedup or a QUIC advantage over TLS.

An optional [sequential faer CPU evaluation](benchmarks/cpu-faer.md) now
isolates expert and dense kernels under identical one-thread synthetic decoding.
Measured benefits coexist with small dense-only regressions and dependency/build
cost. A separate cloud-only real OLMoE comparison now measures median four-token
time of 36.748/31.699/28.815 seconds for reference/matrixmultiply/faer on one
prompt repeated three times, with one numerical thread and a small decoded cache.
All 61 predictions including recovery match the independent oracle. Reference
defaults remain; cache/residency and matched multi-core baselines are still open.

Opt-in [expert phase profiling](optional-features.md#expert-loadcompute-profiling)
now separates cache access, source reading, SHA256, validation, decoding and
expert compute in the library/cloud developer example. Tiny authored-fixture
tests validate the counters. A [partial real-checkpoint profile](benchmarks/cloud-expert-profile.md)
now records 12 samples: repeated expert loading/preparation dominates this small-cache
setup. Outputs exactly match retained previously oracle-checked records; the new
oracle/fault/recovery gates did not run after lease admission failed. Cleanup is
verified. Profiling overhead remains unmeasured; enabling the feature starts no campaign.
Controller forwarding and an [authored cache replay experiment](benchmarks/catalog-cache-profile.md)
now validate profile counters and retained decoded-weight reuse; this is not a
real-model persistent-cache performance claim.

A separate [exact reuse/distributivity benchmark](benchmarks/exact-reuse.md)
tests lossless row/expert deduplication and regrouped equal coefficients without
quantization. Authored duplicates can benefit; scalar distributive grouping loses
against faer here. Real-model duplication rates remain unmeasured; no runtime defaults change.

Optional [local expert parallelism](benchmarks/cpu-local-parallelism.md)
compares the same synthetic decoder/reference arithmetic with direct serial and
1/2/4worker pools. Larger top4 workloads can benefit; small/top2 may regress.
Default execution stays serial; this is not a distributed or real-model result.

An additional [synthetic whole-decoder CPU baseline](benchmarks/cpu-decoder-baseline.md)
now compares reference and matrixmultiply for attention/head and experts with
identical resident weights and one thread. Results include a medium-case
regression; reference remains default. Matched threaded real-model and SSD
baselines are still required before drawing scaling conclusions.

An opt-in [real SwiGLU CPU-kernel comparison](benchmarks/cpu-gated-kernels.md)
now tests resident experts and the complete fixed trace with a mature runtime-
dispatched f32 backend. Results are mixed; reference defaults are retained.

The opt-in [real three-lane example](benchmarks/real-multi-provider.md)
now executes experts of the same token locally and on two pinned providers,
with deterministic aggregation, numerical checks and joined failure handling.
Windows three-process tests pass; full-checkpoint TLS timings are now available in the partial cloud pilot above,
with independent PyTorch validation now available for 15 samples. Ordinary CLI remains synthetic.

The [shared three-lane service](benchmarks/shared-multi-provider.md) adds
explicit two-provider routing to owner-isolated sessions, with configurable
bounded decoded caches and queue/failure tests. Its dedicated two-Windows-guest
campaign passes all three transports in both directions with 60 checked predictions.
It remains a fixed two-token development trace with serialized token requests;
ordinary CLI defaults are unchanged.

The cloud pilot kit prepares a bounded private 3-4 node
Linux experiment (interruptible by default, explicitly authorized non-interruptible available):
offline plan, read-only preflight, explicit provisioning,
authenticated synthetic fanout/real pair adapters, collection and whole-stack
expiry/cleanup verification. A three-node non-interruptible campaign passes nine
synthetic cases and six real fixed-trace OLMoE pair checks; both deployed stacks
were verified deleted. See [results, timings and limits](benchmarks/cloud-pilot.md)
and PERF-062–066. This does not establish general chat or 20–30-node capacity.

The [private Windows guest laboratory](benchmarks/private-guest-sessions.md)
combines shared owner sessions with parallel local/remote experts and disjoint
selected-weight storage. Explicit private-address opt-in, deployment integrity,
worker loss/restart and final cleanup are covered by ADR0041/PERF-054; physical
LAN and independent-hardware capacity remain separate gates.
All three transports pass 30 real fixed-trace predictions in total, including
fresh-context recovery after worker restart and zero retained contexts/K/V.

A [repeated three-user laboratory](benchmarks/repeated-session-load.md)
now exercises context reopening, mixed client pacing and persistent connection
rollover, correlating request queue/backend timings and sampled resident/private
memory. It repeats the verified two-step trace with K/V reset, not longer-context
chat. Results and limitations are indexed in PERF-053.

An opt-in [bounded expert-group adapter](benchmarks/parallel-expert-groups.md)
now overlaps one local and one remote expert lane, keeps ascending-ID weighted
aggregation and admits extra result payload before dispatch. Shared sessions keep
transactional K/V on group/head failures; default execution remains sequential.
Matched TLS process trials and persistent/QUIC correctness checks are indexed
in PERF-052. Independent-machine capacity and longer multi-user tests remain.

An [authenticated session-control prototype](benchmarks/authenticated-sessions.md)
now connects the shared pool to independent pinned-TLS clients, with bounded
FIFO/owner admission, replay/position checks, paused contexts, cancellation and
idle leases. Two clients pass the real fixed two-step trace while capacity and
untrusted/abandoned-client cases are verified. The optional expert bridge now dispatches even-numbered experts to a separate
pinned peer using TLS, persistent TLS or QUIC, while keeping dense weights and
independent K/V in the shared coordinator. Expert callbacks are still sequential;
independent-machine capacity and arbitrary prompts remain follow-ups (PERF-051).

A [bounded shared-session pool](benchmarks/shared-sessions.md) now borrows
one decoder stack across independent K/V sessions, enforcing aggregate cache
admission and one-token round-robin turns. Matched local two-user trials observe
about2.41GB sampled working set with shared components versus4.80GB with duplicated
components; latency varies substantially, so no causal speedup is claimed.
This is an opt-in CPU API/experiment, not yet network multi-user admission.

A [bounded autoregressive experiment](benchmarks/autoregressive-model.md)
now feeds the first native greedy prediction into a second full-depth step,
checking position-one K/V attention against complete-prefix PyTorch results.
The opt-in peer bridge executes even/odd experts across separate Windows
processes; a two-session TLS harness records sampled memory and completion
times. This remains a fixed two-step development trace, without arbitrary-prompt
loading, fair multi-user admission or independent-hardware scaling (PERF-048).

The earlier [full-depth prefill experiment](benchmarks/full-prefill.md) runs
all16actual pretrained OLMoE layers on a one-token prompt, checking every layer,
full-vocabulary logits and the first greedy prediction against PyTorch. It uses
selected expert snapshots and explicit payload budgets. The recorded full-depth
numerical tolerance differs from component tests after diagnosed upstream error
propagation. This is not yet a feedback loop, arbitrary-prompt loader or a model
running across multiple peers.

An opt-in [first-layer real-text experiment](benchmarks/olmoe-natural.md)
now checks selected token embeddings, RMSNorm, causal RoPE attention and real
top8 experts against PyTorch. Rust-computed activations feed the expert stage.
This is a bounded CPU reference component, not full-model loading or generation;
normal CLI behavior remains synthetic. Local Windows guests remain useful for
correctness/fault tests; independent hardware scaling is a later milestone.

An opt-in [bounded K/V session](benchmarks/kv-attention.md) now reuses
projected keys/values across contiguous token appends. Add `--kv-check` to the
first-layer comparison example to validate tokenwise/chunked real attention
and compare with repeated full-prefix execution. This remains CPU reference
component validation; general autoregressive text generation remains planned.

The [complete first-layer example](benchmarks/complete-layer.md) now checks
attention, both residuals and top8 MoE execution for **every** supplied token,
in full, tokenwise and mixed-chunk modes. Expert/provider errors leave that
layer's K/V position unchanged.

The [two-layer stack](benchmarks/decoder-stack.md) composes distinct pretrained
layers and verifies full/tokenwise/mixed outputs against PyTorch. Returned errors
in later layers preserve all earlier K/V positions. Aggregate payload admission
and layer-qualified expert callbacks are library APIs. General prompt loading,
general prompt loading and longer generation still need integration.
An explicit [`--cache-bench` experiment](benchmarks/decoder-cache.md) now
measures decoded expert reuse on that same real two-layer trace, including
constrained caches that get no hits. This is an opt-in development comparison.
The [output-head check](benchmarks/output-head.md) now validates final RMSNorm
and all50,304 logits per token against PyTorch after those two layers, with
output-error-safe K/V commit. This deliberately truncated network does not yield
full-model predictions; it remains a separate truncated-network experiment.
An opt-in [native BPE tokenizer](benchmarks/native-tokenizer.md) now matches
the pinned Python binding on text/special-token cases. Its Rust API checks
source integrity, explicit limits and the tokenizer/model ID distinction.
A metadata-only resource plan separates resident weights from an SSD scenario;
a fixed full-depth prefill is now verified, while general model loading and
complete generation remain unimplemented.



A [gated expert reference](adr/0022-gated-expert-reference.md) now accepts
external SwiGLU/router tensors on CPU. Run
`cargo run -p mesh-engine --example gated-oracle` for the hand-authored numerical
fixture. A separate [bounded Safetensors importer](adr/0023-bounded-checkpoint-matrices.md)
now loads selected F32/BF16 matrices; an isolated real OLMoE expert and router
[match PyTorch CPU](benchmarks/olmoe-expert.md). Full model loading and
real-model text generation remain unimplemented.
The [real top8 FFN comparison](benchmarks/olmoe-sparse.md) now verifies
weighted aggregation of every selected expert, streaming one decoded expert at
a time on two artificial inputs. This is a sparse sublayer, not a full Transformer.
An opt-in [decoded real-expert cache](benchmarks/olmoe-cache.md) now bounds
resident weight payload and measures both warm reuse and constrained-cache
thrashing. An opt-in [real expert peer prototype](benchmarks/real-peers.md)
now executes those gated weights between two independent processes with disjoint
expert files, persistent mutual TLS and independent PyTorch output validation.
This is a development example, separate from the synthetic CLI;
complete Transformer inference remains pending. The same real FFN now also
[passes between the two Windows11 guests](benchmarks/real-hyperv-peers.md),
including three bounded failures and cleanup; physical LAN validation is pending.
The same real expert path now also [passes with QUIC](benchmarks/real-transports.md)
between processes and both dedicated Windows clients. TLS remains the default;
the guest results establish correctness and bounded failures, not a network speedup.

The primary goal is **capacity beyond one participant**, with useful performance.
Local/remote latency comparisons on models that fit both hosts measure overhead;
they do not decide whether a larger distributed model is useful. The next
[capacity validation](architecture/capacity-first-validation.md) separates
partial peer placement from local SSD offloading and complete real-model inference.

The first [routed laptop-to-server test](benchmarks/routed-server.md)
verified120outputs against a Windows virtualized VM using mutual TLS.
Small-expert network overhead dominates on this path; it is not a controlled
physical LAN or real-model result. Application files/processes/test firewall
rule were removed; remoting access is deliberately retained for user-authorized
follow-up. [Network and three-size results](benchmarks/routed-network-costs.md)
now identify the Windows test network route and compare cached expert sizes; these
remain distinct from a low-latency physical LAN experiment.

See the [matched local/remote expert-size experiment](benchmarks/local-remote.md)
for repeated reference-CPU and authenticated TCP measurements, and the
[LAN validation plan](architecture/lan-validation.md) for the planned
progression from two to twenty physical PCs. Neither establishes real-model or
twenty-node deployment support today.

For the first physical two-PC experiment, follow the
[authenticated LAN check](benchmarks/lan-peer.md). `mesh-peer bench-peer`
validates every result and exports per-request timings; the Windows PowerShell
wrapper retains host metadata, failures and partial samples. The wrapper has
been verified on loopback; physical LAN validation remains pending.

An opt-in [cost-aware scheduler](benchmarks/scheduler.md) now assigns routed
experts to concurrent local/remote lanes. `bench-schedule` calibrates experts and
compares local, static remote and scheduled inference; existing discovery and
inference placement defaults remain unchanged. The exact planner is bounded to
16 routed experts; the frozen benchmark does not refresh its costs. Several
remote providers are not yet scheduled together.

`bench-adaptive` compares frozen and online scheduling using bounded observations,
estimate expiry and switching margins. Its feedback comes only from verified
selected jobs; it does not automatically probe unused peers. See
[online cost experiments](benchmarks/online-estimates.md). It remains an
experimental benchmark/API, with physical LAN validation and real models pending.

`bench-refresh` explicitly measures and verifies one remote expert before adaptive
inference. The runtime API limits refresh attempts to one per second per state,
including failed attempts, and reports the extra cost separately. It introduces
no background probing. See [refresh measurements](benchmarks/bounded-refresh.md).
Add `--refresh-policy` to select a missing/old routed alternative under a bounded
window of attempts and admitted wall time. Failures consume the budget too;
normal inference does not invoke this work. See
[selection and budget evidence](benchmarks/refresh-policy.md).

Private experimental Rust runtime for cooperative, heterogeneous Mixture-of-Experts inference. The research question is whether expert locality and shared capacity can outweigh network and storage costs. Additional peers are not assumed to improve latency.

## Current implementation

M0: deterministic synthetic CPU MoE, feed-forward experts, projection router, top-k softmax routing, weighted aggregation, bounded model construction, reference, blocked and matrixmultiply CPU execution, JSON CLI and reproducible benchmark harness. No production Python dependency.

This is not an LLM and does not generate text. Remote expert execution supports loopback plaintext, explicitly paired mutual TLS and experimental QUIC. Local synthetic inference also supports SSD-backed expert files and a bounded RAM payload cache. Experimental loopback Kademlia discovery uses stable node keys and signed endpoint assertions. Public P2P participation, GPU execution, real weights and the desktop application are planned. Networking starts only through explicit peer commands; discovery and QUIC requesters also bind ephemeral endpoints.

## Build and validate

Stable Rust 1.98.1 with MSVC C/C++ build tools on Windows, or a native C compiler/linker on Linux (ring includes native cryptographic kernels).

The current Windows MSVC release executable imports VCRUNTIME140.dll. A fresh
Windows11 client needs the compatible Microsoft Visual C++ v14 x64 Runtime;
build tools are needed for building, not for running a prebuilt peer. See the
[client deployment evidence](benchmarks/hyperv-lab.md#fresh-client-native-runtime-prerequisite).
Windows Server is not required. Static-CRT packaging is not implemented here.

Two fresh Windows11 Hyper-V client guests have now passed120exact synthetic
outputs over TLS, persistent TLS and QUIC in both directions, plus six bounded
connection/handshake failure tests. See [results and limitations](benchmarks/windows11-two-guests.md).
This validates private virtual Ethernet, not physical-LAN scaling or XDP.

```sh
cargo build --workspace
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

The toolchain file records 1.98.1. On the development host the already installed `stable` toolchain also reports 1.98.1; `RUSTUP_TOOLCHAIN=stable` was used to avoid a redundant toolchain download.

## Run

```sh
cargo run --release -p mesh-cli -- run-local --experts 32 --top-k 2 --input-size 64 --hidden-size 256 --seed 42
cargo run --release -p mesh-cli -- bench --experts 32 --top-k 2 --input-size 256 --hidden-size 1024 --seed 42 --iterations 100 --backend reference
cargo run --release -p mesh-cli -- bench --experts 32 --top-k 2 --input-size 256 --hidden-size 1024 --seed 42 --iterations 100 --backend blocked
```

Use `--memory-budget-mib` to limit estimated model and workspace payload. This estimates one sequential reference/blocked inference, not an operating-system RSS limit; allocator overhead, executable pages, concurrent calls and matrixmultiply internal packing are extra. Outputs and benchmark summaries are JSON. See the [single performance index](benchmarks/performance-index.md) for measured delays, optimization status and supporting reports.

Create a new expert store, then run without materializing the complete expert bank:

```sh
cargo run --release -p mesh-cli -- prepare-cache --cache-dir ./expert-store --experts 16 --top-k 2 --input-size 512 --hidden-size 2048 --seed 42 --disk-budget-mib 256 --memory-budget-mib 64
cargo run --release -p mesh-cli -- run-cached --cache-dir ./expert-store --cache-budget-mib 17 --backend matrix
cargo run --release -p mesh-cli -- bench-cached --cache-dir ./expert-store --cache-budget-mib 17 --backend matrix --iterations 30
```

`prepare-cache` requires a new directory and generates one expert at a time. Existing stores supply their own dimensions and seed. `--cache-budget-mib` covers decoded expert payload, including pinned handles and a pending load; router memory, allocator overhead, I/O buffers, OS page cache and backend scratch are extra. The manifest and expert files have versioning and SHA-256 integrity checks. The cache serializes loads and returns an explicit capacity error when all resident weights are pinned. Both local inference and `mesh-peer` support this storage path. See [storage design](architecture/expert-cache.md) and [measurements](benchmarks/ssd-cache.md).

Use an existing store on each peer, with compatible manifests:

```sh
mesh-peer serve 127.0.0.1:7777 1000 even --cache-dir ./expert-store-b --cache-budget-mib 17
# Another terminal / peer:
mesh-peer run-distributed 127.0.0.1:7777 --cache-dir ./expert-store-a --cache-budget-mib 17 --iterations 20
```

`run-distributed` executes every selected expert advertised by the remote peer there, and the rest locally. It does not run a full local baseline or regenerate weights. `compare` still executes a local baseline and therefore requires all selected experts locally. Per-iteration JSON includes output, timings and local cache metrics; a server that reaches its explicit connection limit prints a final cache summary. `--router-budget-mib` independently controls router payload/workspace. TLS flags work unchanged. Tests cover complementary missing files and both selected experts remote; use [the benchmark harness](../benchmarks/cached-peers.ps1) for a reproducible partitioned experiment. A store manifest describes the full model; advertised subsets and placement are operator-configured, without automatic placement or downloads.

Add `--persistent` to both serve and run-distributed to reuse a bounded sequential connection (256 requests / 60-second lifetime cap, shorter idle deadlines). JSON includes connection/reuse/failure counters. The default remains one request per connection. Errors discard the stream without automatic replay. See [session limits](architecture/persistent-sessions.md) and [executed comparison](benchmarks/persistent-sessions.md). QUIC, DHT provider discovery, Candle, reduced-copy serialization, mmap and operator fusion have a [pinned feasibility evaluation](research/transport-discovery-and-fusion.md); they are not implemented by this option.

Optional `--quic` on both peers instead uses authenticated UDP/QUIC, one bounded stream per request and reused connections. It requires all TLS identity/trust flags and cannot be combined with --persistent. The requesting process binds an ephemeral UDP endpoint; expert serving is still explicit. See [QUIC setup and limits](architecture/quic.md) and the [executed TCP+TLS versus QUIC comparison](benchmarks/quic-comparison.md). Results are mixed, so QUIC remains experimental; parallel dispatch, packet loss, physical LAN and Internet behavior are unmeasured.

## Architecture and roadmap

`crates/mesh-engine` owns tensors, experts, compute interfaces, storage and local scheduling. `apps/mesh-cli` owns argument parsing and measurement. Keep these modules separate; split crates when independent implementations justify it.

The first optimized CPU comparison, versioned invocation, authenticated TLS, partial expert materialization, SSD cache, optional persistent sessions, experimental QUIC, bounded loopback DHT discovery and a unified node lifecycle are implemented. Bounded explicit trust sets and metadata-only replica failover are also implemented. Next expand churn/restart coverage, add a local control/request interface, evaluate matched concurrent transports and controlled network conditions, validate on isolated hosts/VMs and two physical LAN machines, then add critical-path-aware scheduling and cooperative accounting. CPU backend/workspace/fusion and storage-copy experiments remain distinct measured tasks. Real model integration follows synthetic storage/network validation. A Tauri desktop application remains separate from the runtime and comes later.

Research records distinguish source inspection from independent execution. Benchmark results do not imply GGML, GPU, quantized, disk or distributed performance. Intermediate activations sent to peers may reveal private prompt information; distributed inference alone provides no prompt privacy guarantee.

## Third-party dependency notices

The Cargo dependency matrixmultiply 0.3.10 is authored by its upstream contributors and available under MIT OR Apache-2.0. Its dependencies autocfg and rawpointer retain their upstream licenses. See each crate source and Cargo.lock for versions/checksums. No upstream expert-offloading implementation has been copied.


## Loopback peer prototype

```sh
cargo run --release -p mesh-peer -- serve 127.0.0.1:7777 1000
# In another terminal:
cargo run --release -p mesh-peer -- compare 127.0.0.1:7777
```

The same Peer runtime can request and serve experts. Synthetic defaults: 16 experts, top-k 2, input64/hidden256, seed42; cached mode reads dimensions and seed from its manifest. Each advertised selected expert executes remotely and the remaining experts locally, sequentially. Without `--cache-dir` both processes generate all weights; with it, expert payload is loaded only on demand and bounded per cache. Request IDs, protocol version, health checks, tensor limits and deadlines are implemented. Model fingerprints and served-expert advertisements are implemented in protocol v2. Mutual TLS authentication is available with explicit certificate pairing. Without TLS, non-loopback connections are rejected. Physical two-machine LAN validation remains pending. Tracing emits structured events to stderr; JSON results remain on stdout.


## Model-aware peers (protocol v2)

```sh
# Serve only even expert IDs (without --cache-dir all weights reside in RAM):
cargo run --release -p mesh-peer -- serve 127.0.0.1:7777 1000 even
cargo run --release -p mesh-peer -- inspect 127.0.0.1:7777
cargo run --release -p mesh-peer -- compare 127.0.0.1:7777
```

`serve [address] [max-connections] [all|even|odd|none] [seed]`; defaults are 127.0.0.1:7777, 1000, all, 42. `inspect` emits the peer ID, model hash, dimensions and offered experts as JSON. `compare` rejects incompatible weights before sending activations and reports discovery time separately from execution. Plaintext peer IDs are ephemeral and unauthenticated; TLS peer IDs are bound to verified certificates. See docs/architecture/protocol-v2.md and ADR0002 for format, validation, deadlines and limits.


## Authenticated transport

Generate a local identity with `mesh-peer init-identity NEW-DIRECTORY`. Configure serve/inspect/compare with all three flags: `--tls-cert LOCAL-CERT.der --tls-key LOCAL-KEY.der --trust-cert PEER-CERT.der`. The trusted file is the remote public certificate, exchanged through a trusted channel; private keys remain local. TLS1.3 and client authentication are mandatory in this mode, and there is no plaintext fallback.

See [authenticated transport](architecture/authenticated-transport.md) for complete commands, credential handling and tested limits. This increment was tested on localhost between independent processes; it does not establish two-machine LAN performance or public-network readiness.

## Experimental provider discovery

`mesh-peer init-node NEW-DIRECTORY` creates a persistent Ed25519 node key and TLS credentials with owner-only protection. `dht-node --node-dir DIR --catalog STORE` starts an explicitly enabled loopback Kademlia node and prints its bootstrap address. Add `--bootstrap ADDRESS --provide all --inference-address 127.0.0.1:7777` on a provider whose separate inference process is serving that store. `dht-lookup` discovers artifact-specific candidates; `dht-infer` additionally requires `--trusted-cert CERT` and validates authenticated model/subset metadata before execution.

See [complete commands and trust model](architecture/discovery.md), [ADR0008](adr/0008-stable-identity-and-discovery.md) and [measurements](benchmarks/discovery.md). Discovery uses TCP/Noise/Yamux; inference retains its existing TCP/TLS and optional QUIC adapters. Stable node IDs differ from TLS leaf IDs. Signed announcements do not prove TLS-key ownership, useful contribution or trust; discovered certificates are never automatically accepted. The laboratory has finite catalog/query/record/address limits and rejects non-loopback discovery dials. Public enrollment, NAT/relays and automatic placement remain pending. Lookup JSON includes bounded phase diagnostics and Kademlia request counters; see the [DHT phase experiment](benchmarks/discovery-phases.md). These diagnostics preserve query behavior and separate first-provider arrival from the remaining query tail.

## Unified node lifecycle

Start both discovery and authenticated expert serving in one opt-in process:

```sh
mesh-peer node --node-dir NODE-DIR --catalog STORE --trusted-cert PEER-CERT.der --provide all --seconds 180 --cache-budget-mib 16
```

Add `--bootstrap ADDRESS` to join another laboratory node; `NODE_READY` JSON includes its actual inference and discovery addresses. Offering defaults to `none`; choose `all`, `even` or `odd` explicitly. All offered weights are integrity-checked one at a time before networking. The same serving subset determines DHT artifact announcements. Duration expiry, worker termination and observed expert-loading errors stop refresh and close the service. Remote records can remain until TTL. This command uses sequential one-shot TCP/mutual TLS; separate `serve` still supports QUIC and persistent sessions.

See [lifecycle and limits](architecture/unified-node.md), [ADR0009](adr/0009-unified-peer-lifecycle.md) and [executed validation](benchmarks/unified-node-validation.md). `NODE_PUBLICATION_PROGRESS` is cumulative progress, not proof of complete remote publication. `node-summary` reports timing, connection, discovery and cache counters. Repeat --trusted-cert to authorize up to eight distinct inference partners. Local control/chat API, graceful signal handling and managed QUIC remain planned.

The [crash/restart experiment](benchmarks/node-restart.md) verifies persistent
identity and fresh discovery of a changed endpoint after provider restart, using
independent production processes. It does not establish automatic refresh of
retained requester claims or general network churn recovery.

## Trusted replicas

`node` and `dht-infer` accept repeated `--trusted-cert CERT.der` flags (maximum eight distinct files by certificate contents). The server accepts only explicitly listed client leaves; each outbound connection retains one exact selected target pin. For discovered inference, certificate order sets static provider preference:

```sh
mesh-peer dht-infer --node-dir E --catalog MANIFEST-ONLY-STORE --bootstrap A_ADDRESS --trusted-cert B/cert.der --trusted-cert C/cert.der
```

B and C must already publish compatible expert artifacts. If B is unavailable during authenticated metadata probing, the requester can choose C. Once expert execution begins, errors propagate without replay on another provider. This does not copy weights automatically or split top-k across several remote providers. See [selection/trust bounds](architecture/replica-selection.md), [ADR0010](adr/0010-trusted-replica-selection.md) and [measured outage experiment](benchmarks/replicas.md). Repeated requests can use bounded process-local failure memory: add `--iterations 5 --health-cache on` (default on), or `--health-cache off` for a matched baseline. Both reuse the same DHT descriptors and revalidate expiry; JSONL reports each request separately. The cache stores at most 64 failures for ten seconds and is discarded on process exit. See [ADR0011](adr/0011-bounded-replica-health.md) and the [health comparison](benchmarks/replica-health.md). Public DHT deployment, adaptive scheduling, persistent health history and VM/LAN validation remain pending.

Experimental `dht-infer --discovery-mode early` verifies arrived candidates while
DHT search continues, using one bounded Describe worker. The default remains
`full`. Early can stop after one trusted compatible selection and can choose a
lower-priority certificate before another provider's claim arrives. Execute
rechecks the lease/trust and never replays failed work. Compare the common
`request_us` and independent command wall time: early phase timers overlap and
are not directly interchangeable with full-search phase timers. See
[ADR0012](adr/0012-incremental-verified-discovery.md) and the
[matched experiment](benchmarks/early-discovery.md).

## Varying-input partial-store validation

`prepare-cache --owned-parity even|odd|none|all` writes only the selected experts
and the complete manifest. `trace-cached` and authenticated `mesh-peer run-trace`
execute deterministic varying inputs (`--iterations 1..256`, `--trace-start`,
indices below4096). Missing weights are errors; inference does not regenerate
them. See [ADR0017](adr/0017-partial-stores-and-trace-oracle.md).

The [PC-to-VM capacity experiment](benchmarks/partial-capacity.md) verified
128 exact outputs using disjoint halves, a separate completed/deleted SSD oracle,
cache eviction, offline provider and explicit restart. This proves dependency on
complementary placement under declared storage budgets; a full local SSD baseline
still works and was faster. It is not a real-model or physical memory capacity
result. Raw timings and limitations remain in the performance index.

The [matched PC-to-server QUIC/TCP experiment](benchmarks/routed-transports.md)
now covers360 verified synthetic outputs with three sizes and alternating trial
order. Session JSON reports successful connection setup and TCP-connect counters;
QUIC improves observed setup but established-session inference results are mixed.
TCP remains the baseline; these are Windows virtual-peer measurements, not physical-LAN proof.

## Experimental metadata reuse and expert grouping

`mesh-peer bench-roundtrips ADDRESS --persistent --cache-dir STORE --tls-cert CERT --tls-key KEY --trust-cert PEER-CERT --iterations 20`
compares fresh metadata, bounded reused metadata, and a grouped request for two
experts on one provider. Add `--expert-batches` to that provider's `serve` command;
QUIC can be selected on both endpoints instead of `--persistent`. Providers reject
groups by default. Both hosts need complete stores for this benchmark's explicit
local reference. These flags do not change the regular node/scheduler path.

The [routed comparison](benchmarks/roundtrips.md) verifies1080 exact outputs
and lower measured latency after reducing three RPCs to one steady-state RPC.
Metadata expires within30s and preparation is separately accounted; batch sizes,
output frames and deadlines remain bounded. See [ADR0018](adr/0018-bounded-metadata-and-expert-batches.md)
for no-replay behavior, optional protocol extension and resource limitations.
This groups expert requests; it is not CPU operator fusion or batched GEMM.

## Experimental CPU workspace and fusion

`mesh-engine` exposes caller-owned `InferenceWorkspace`, `WorkspaceBackend` and
`Model::infer_into` with buffered/fused modes. The regular owned API and peer
defaults remain unchanged. Reference/blocked measurements eliminate six observed
allocations per inference; matrixmultiply reduces ten to four. Latency is mixed,
including regressions. See [the two measured attempts](benchmarks/cpu-workspace.md)
and [ADR0019](adr/0019-caller-owned-cpu-workspaces.md). Reproduce on Windows
with `./benchmarks/workspace.ps1 -Iterations 20 -Trials 5`; use a separate workspace
and budget for each concurrent inference. This is limited f32 CPU fusion, not
full-model, network or quantized execution.

Protocol v2 encodes directly into one frame instead of copying a separate body;
persistent TCP/TLS sessions reuse bounded transmit/receive buffers. Wire bytes
and security checks are unchanged. Decoded tensors still own their memory.
The [CPU codec comparison](benchmarks/reduced-copy-codec.md) measures fewer
allocations and lower encoding means; routed end-to-end benefit remains unmeasured.

Optional Windows runtime telemetry: build `cargo build --release -p mesh-peer --features windows-etw`,
then prefix commands with `--etw [--etw-sample-every 1..1000000]`. Default sampling
is every16 requests per operation; a separate ETW controller must enable the
runtime provider. Request/expert summaries exclude activation content. With --etw,
INFO text is suppressed and warnings/errors retained; ordinary logging stays unchanged.
See [activation/schema](architecture/windows-etw-runtime.md) and the
[two-process measured comparison](benchmarks/runtime-etw.md), including
regressions. This is optional diagnostics, not a promised inference speedup.
`./benchmarks/runtime-etw.ps1` manages its own bounded sessions and cleanup;
`./benchmarks/etw.ps1` retains the separate earlier emitter-only experiment.


Complete-shard residency now has explicit admission and sealed backend/inventory
APIs, with [four-process authored checks](benchmarks/resident-peer-local.md)
on Windows/Linux for persistent TLS and QUIC. Real-model four-peer capacity and
throughput require the separately gated cloud pilot; local checks are not that proof.
