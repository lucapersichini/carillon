# ADR 0011: bounded local replica failure memory

Status: accepted for the synthetic loopback laboratory.

The replica outage experiment repeatedly paid a two-second metadata deadline
for a dead preferred provider. Add process-local negative health memory scoped
to TLS leaf, endpoint, model fingerprint and first routed expert. Store at most
64 entries with a ten-second monotonic cooldown and deterministic eviction.
Only eligible transport failures during Describe enter this memory. Successful
metadata probes clear their entry. Incompatible metadata, authentication
rejection and execution failures do not establish a transport outage.

Trust, endpoint policy and signed lease expiry remain mandatory before consulting
health. Cooldown expiry permits a new metadata probe; it does not permanently
ban peers or change trust. If every eligible candidate is cooling down, fail
without sending activations. There is no speculative early recovery probe: a
recovered peer may wait up to ten seconds. Execution errors still propagate
without replay. This local observation is neither reputation nor verified useful
contribution, and is never advertised to other peers.

Expose `dht-infer --iterations 1..32 --health-cache on|off` to exercise repeated
requests in one process. Both modes perform one DHT lookup and reuse the same
verified descriptors, revalidating leases and metadata on each request. An
expired descriptor is skipped; the finite batch does not refresh discovery and
can fail after previously successful rows. Emit JSONL with a one-based iteration,
lookup reuse, actual Describe time and cooldown skips. Attribute lookup time only
to the first row. Default one-request behavior remains, and health memory is not
persisted between commands.

This addresses repeated metadata probes within a session. It does not fix DHT
queries to unavailable nodes, first-failure detection, transport connection setup,
or the small-expert communication/compute imbalance. Compare health on/off with
the same descriptor reuse and isolate first versus subsequent requests. The
single performance index tracks those remaining costs separately.
