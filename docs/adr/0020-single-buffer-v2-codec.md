# ADR 0020: single-buffer v2 encoding and bounded session scratch

Status: accepted for the existing protocol and TCP/TLS sessions.

The encoder built an expanding body Vec and copied it into another length-prefixed
Vec. Validate and calculate bounded length first, reserve once, and serialize into
the final frame. `encode` keeps its owned API; `encode_into` reuses caller scratch
and empties it on validation/reservation failure. Wire bytes, endian conversion
and finite/size checks remain unchanged. No dependency or unsafe code is added.

`read_next_message_buffered` reuses only the wire body after validating the prefix.
Decoded tensors and batch IDs still allocate and own their storage.
`write_message_buffered` retains the outgoing frame. TCP/TLS SessionTransport owns
both buffers in its existing serialized connection; failure drops that connection.
Server scratch is local to each session handler. IDs, deadlines, EOF semantics,
authentication and no replay remain unchanged. Single-use TCP/TLS and QUIC benefit
from the new `encode` wrapper; QUIC gains no retained connection scratch here.

Requested transmit/receive lengths are bounded by MAX_FRAME+4/MAX_FRAME, together
524466bytes at current limits, excluding allocator overhead, decoded messages,
TLS/model/kernel memory and RSS. Capacity can persist until disconnect/drop or
the next call notices expiry; there is no background disposal timer. Activations
are not securely erased by clear/drop. Retention increases their memory lifetime;
it does not protect prompts. Session limits are not a total process memory budget.

[Measurements](../benchmarks/reduced-copy-codec.md) show lower observed allocations
and encoding means. Retain counterexamples: large batch reuse is slightly slower
than fresh single-buffer encoding in one run. This is reduced-copy CPU work, not
zero-copy or measured network acceleration. Keep transport defaults unchanged.

Tests compare all opcodes against the frozen prior encoder, maximum frames,
changing sizes, scratch stability and malformed/truncated/oversized messages.
Existing process/TLS/session timeout, correlation and no-replay tests remain
required. Next: actual routed A/B, immutable mapped storage and Candle evaluation,
followed by real-model validation. Borrowed outbound tensors need separate evidence.
