# Protocol v2: model-aware expert invocation

Status: implemented; supersedes v1. v1 frames are deliberately rejected. Plaintext is loopback-only; the authenticated-transport.md extension defines explicit mutual TLS. This is not a public-network admission protocol.

## Encoding

Frame prefix: u32 body length, big-endian, rejected before allocation unless 15..262239 bytes. Header: magic MMOE (4 bytes), version u16=2, operation u8, request_id u64. All integers and IEEE754 f32 bit patterns use big-endian order. Tensor vectors carry a u32 element count, limited to 1..65536 finite f32 values; trailing bytes are rejected.

| Operation | Code | Body after header |
|---|---:|---|
| Execute | 1 | recipient peer ID [32], model ID [32], expert u32, vector |
| Output | 2 | vector |
| Failure | 3 | error code u32 |
| Ping / Pong | 4 / 5 | empty |
| Describe | 6 | empty |
| Advertise | 7 | peer ID [32], model ID [32], input/hidden/total-experts/top-k u32, count u32, expert IDs u32[], optional memory budget u64 |
| ExecuteBatch / BatchOutput | 8 / 9 | several experts of one layer in one operation (ADR 0067) |
| ProjectRows | 10 | recipient peer ID [32], model ID [32], matrix u32, vector: the rows of a dense matrix the peer holds (ADR 0066) |
| ExecuteTokens | 11 | recipient peer ID [32], model ID [32], expert u32, tokens u32 (1..16), vector of `tokens` equal rows laid one after the other (ADR 0072) |
| ProjectRowsTokens | 12 | recipient peer ID [32], model ID [32], matrix u32, tokens u32 (1..16), vector of `tokens` equal rows (ADR 0072) |

Advertisements validate positive dimensions up to 65536, 1..8192 total experts, valid top-k and sorted distinct expert IDs in range. Expert lists are bounded before allocation. Empty lists are permitted for local experiments and mean no remote expert execution is offered. The optional memory budget (ADR 0071) is the decoded-payload bytes the peer admits for experts; a frame without it is the frame that existed before the field, the decoder accepts exactly those two lengths, and the figure is a claim enforced by the peer's own residency admission, not a verified fact. The public cooperative network and its admission policy do not exist yet.

ExecuteTokens and ProjectRowsTokens carry the rows of the sessions of a lockstep batch to the peer that owns an expert or a block of vocabulary rows, so that it reads its weights once for all of them (ADR 0072). The reply is an ordinary `Output`: `tokens` consecutive rows of the expert's width, or, for a projection, for each token in order the rows the peer holds. A request with zero or more than 16 tokens, or whose vector is not a whole number of rows, is refused before any work; a projection whose reply would not fit the 65,536 elements of a vector is refused, so a caller splits a larger batch (the pilot's 12,576-row head shards take five tokens per request). A single token is sent as the older `Execute` or `ProjectRows`. There is no capability flag yet: a peer that does not know operation 11 or 12 closes the request with a decoding failure, which fails the step.

## Identity and validation

Model ID is SHA-256 over the domain `mesh-moe/synthetic-ffn-relu-f32/v1` followed by a zero byte, then expert-count/top-k/input/hidden as u64 big-endian, router f32 values, and each expert's W1/b1/W2/b2 in registry order. Shapes define all tensor lengths unambiguously. Each value uses to_bits big-endian. Memory budget, backend choice and serving subset are excluded. Hashing actual content prevents accidental cross-seed or tensor-layout substitution. Peer creation computes it once. Different platforms may generate different f32 bits and therefore be rejected rather than silently treated as identical.

In plaintext mode a peer ID is 32 bytes of OS randomness, stable only for the Peer instance. In TLS mode it is the SHA-256 of the verified local certificate DER and is checked against the authenticated channel. A monotonic AtomicU64 supplies request IDs without wrapping; uniqueness is scoped to the issuing instance. Request IDs are correlation identifiers, not authentication keys. Low-level invoke callers supply their own IDs. Server-side replay detection is not implemented.

Describe/inspect validates and returns metadata even for a different model. Before sending activations the inference caller requests Describe, checks the model hash and all dimensions, then executes every routed expert offered by the remote peer there. The remaining experts execute locally. If no selected expert is advertised, all execute locally; transport/model errors remain explicit errors. Every Execute repeats recipient peer ID and model ID. The server validates both and verifies membership in its immutable serving subset, preventing accidental use after an instance replacement. A malicious peer can still lie: this is not remote-computation verification. Earlier prototypes chose at most one remote expert; the cached-peer increment removes that scheduling limitation without changing the wire format.

Errors: 1 expert execution/input/storage failure; 2 unexpected operation; 3 model mismatch; 4 expert not served; 5 recipient peer mismatch; 6 cache capacity pinned. Responses echo the request ID. Error 6 is an additive failure code; unknown failure codes are already treated as errors by v2 callers.

## Lifecycle and limits

Default: one request per TCP connection, sequential serving. Optional --persistent on both peers permits bounded repeated frames; see persistent-sessions.md. max-connections always counts accepted TCP connections, including malformed attempts; without persistence every Ping/Describe/Execute needs one. Per-operation deadlines cover connect/write/read with remaining time recomputed for each socket operation. An inference may perform Describe and Execute with separate budgets; CPU execution is not preempted. The listening service intentionally waits for new connections. Tests use bounded accept waits to avoid hanging even when a sandbox disallows sockets.

Without --cache-dir both peers generate the full model. Cached peers read the full-model manifest/router and load only requested experts, respecting their own payload budgets. Files outside the local assigned subset may be absent. Optional persistent sessions are implemented; announcement caching, DHT provider discovery and cost-aware distributed scheduling remain pending. Plaintext requires loopback; explicitly configured mutual TLS permits non-loopback endpoints. Physical two-machine LAN validation is pending. Activations are visible to the authorized provider even over TLS and may contain sensitive information.
