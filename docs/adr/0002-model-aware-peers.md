# ADR 0002: content identity and explicit expert advertisements

Status: accepted for M2 loopback development.

v1 implicitly assumed that all peers used identical seeds, dimensions and expert registries. v2 adds bounded Describe/Advertise messages, a SHA-256 fingerprint of actual model tensors, an OS-random ephemeral peer ID, per-instance monotonic request IDs and server-enforced expert subsets. Both caller and provider validate identity before numerical execution. v1 interoperability is intentionally broken and fails explicitly.

Hash actual weights and router rather than only model names/configuration. Compute once during peer construction; retain immutable weights. SHA-256/getrandom are mature libraries, not new cryptographic implementations. An identifier is not an authentication key: authenticated transport and durable peer credentials remain mandatory before LAN access. Repeated IDs are not tracked server-side, so no replay-resistance claim is made.

Keep one request per connection for this increment to isolate correctness. Measure Describe separately; do not compare total v2 latency to v1 as if connection count and warm/cold conditions were identical. When no routed expert is offered, local execution is allowed in this local experiment. Remote errors are not silently replaced by local results.

Serving subsets do not free unused model weights yet. Next: authenticated peer transport, model manifests and partial expert materialization, followed by the byte-budgeted SSD cache. Persistent sessions and bounded concurrency require explicit admission accounting before adding parallel scheduling.
