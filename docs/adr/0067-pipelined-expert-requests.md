# ADR 0067: the requests of a layer to one owner are pipelined on its connection

Date: 2026-10-31. Status: accepted; builds on [ADR 0064](0064-default-expert-threads.md).

A layer's experts are spread over four lanes by `id % 4`, and the lane of a remote owner sent its experts one request
at a time: the owner finished an expert and then waited for the next request to travel while the coordinator waited
for the previous reply. With a lane of about 3.4 calls and about 0.2ms of request overhead per call
([PERF-097](../benchmarks/dense-handoff.md)), that wait was a visible part of the expert dispatch, which is about half
of a token.

Decision. `Transport` gains `invoke_many`, which sends several requests to one peer and returns the replies in
order; the default sends them one at a time. `SessionTransport`, the persistent TLS and plaintext connection, keeps a
window of two requests in flight, so the next request is already queued when the owner finishes the previous one.
`Peer::execute_advertised_experts_with` returns the outputs of up to eight experts of one peer in the order asked,
and the four-lane dispatcher of the resident examples hands each lane all the experts it owns in one call. The owner
is unchanged: its session loop already reads one request at a time from the stream and answers it, so queued requests
are served in order. The window is two so that the bytes buffered in either direction stay a few KiB, far below the
socket buffers: neither side can block writing while the other is not reading. Any failure, including a reply with
the wrong correlation id, discards the connection and fails the whole operation; nothing is replayed, and a rejected
operation sends nothing. Other transports keep the default.

Laboratory attribution only: `MESH_LAB_NO_PIPELINE=1` (owned Linux pilot node, behind the `--cloud-lab` guards) sends
the requests one at a time again; the example reports `expert_requests` and the owned-cloud adapter rejects a result
whose mode differs from the request. It is not a product setting.

Evidence. [PERF-098](../benchmarks/pipelined-requests.md) compared both modes on the same four cloud nodes: -5.2% wall
time for 32 predictions with two expert threads and -6.6% with four, the dispatch per layer 8-12% shorter, identical
tokens and logits, zero residency counters.

Consequences. The gain is the part of the request overhead that can be hidden: the first request of a layer still pays
its round trip, and a layer still waits for its slowest lane. Because the owner serves one request at a time, the
requests of a layer are still computed in sequence; running several at once, or one frame for a whole layer
(`ExecuteBatch` exists on the wire and was not measured), are separate decisions. The QUIC transport and the
non-persistent TLS transport keep one request at a time.
