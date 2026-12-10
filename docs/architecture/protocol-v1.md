# Protocol v1 experiment specification

Status: specification for the first bounded loopback experiment, not a public P2P protocol.

A universal peer may request and provide expert execution. The first experiment uses one coordinator per inference and static peer addresses. It does not establish decentralized discovery or verified cooperative contributions.

## Frame

4-byte big-endian unsigned payload length; reject zero or lengths above 16 MiB before allocation. Fixed header: magic `MMOE`, version u16=1, operation u8, request_id u64. All integers big-endian; f32 encoded using IEEE754 big-endian bits. No paths, executable code or arbitrary model deserialization are accepted.

Operations: health, advertise configured expert IDs and shape, execute one advertised expert with bounded activation vector, success output, structured failure. Responses echo request ID. Reject unsupported versions, unknown operations, nonfinite activations, incorrect dimensions and expert IDs outside advertised registry.

Initial loopback prototype may use a simpler stricter subset and must document its actual encoding. Production adds session/model content hashes, authenticated peer identities, replay policy and per-peer authorization.

## Limits and failure

Configure read/write/connect timeouts, maximum input dimension, maximum weights, bounded concurrent operations and bounded pending queue. A read deadline alone is insufficient against a peer that trickles bytes: enforce an overall request deadline. On timeout or malformed reply, report an explicit inference error; do not silently substitute different experts. Retry must be bounded and idempotent.

## Experiments

1. Compare local output against a second independently running process serving the same seeded expert.
2. Split selected experts across local and remote execution; compare aggregation numerically.
3. Measure serialization, ping RTT, execution and total local/distributed inference separately.
4. Kill the serving process and verify bounded failure; test truncated/oversized/malformed frames.
5. Test two physical machines on LAN only after authenticated transport is implemented. Do not present loopback results as LAN measurements.

## Privacy and trust

Loopback-only plaintext is acceptable for local testing. Reject non-loopback binding until authentication is implemented. Request IDs correlate responses; they do not authenticate peers or prevent replay. Intermediate activations can expose prompt content. Remote numerical correctness is not guaranteed by a successful transport response. Contribution proofs, Sybil resistance, collusion handling and reputation are unsolved in this prototype.

## Implemented subset

mesh-protocol uses a maximum body of 262167 bytes and at most 65536 f32 elements (stricter than the initial 16MiB ceiling). Types are Execute=1, Output=2, Failure=3, Ping=4, Pong=5. Execute carries expert u32 then vector length u32 and f32 values. Output carries vector length and values. Failure carries a numeric u32 code. Ping/Pong have no extra payload. Shape/model are fixed by mesh-peer's synthetic recipe rather than advertised on the wire. There is no session identity, authentication or replay protection yet.

mesh-peer uses one request per connection and sequential serving with a finite request count. A DeadlineStream recomputes remaining timeout for each read/write; connect time is subtracted from the client budget. Server expert computation is synchronous and not preempted. An idle serving listener intentionally waits for new connections. Request failures are bounded; public deployment and concurrent scheduling are not implemented.

Superseded by [protocol-v2.md](protocol-v2.md). This file records the initial experiment; current binaries reject v1.
