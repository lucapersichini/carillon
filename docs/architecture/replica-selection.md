# Explicit trust sets and pre-execution replica selection

The laboratory can now authorize several inference partners and select a live replica of an expert artifact. It does not automatically distribute weights: operators still prepare compatible stores on each provider. Kademlia announcements index those existing copies. Selection remains sequential and static-priority; this is not a calibrated cost-aware scheduler, multi-provider top-k dispatch or verified contribution accounting.

## Trust and identities

`node` and `dht-infer` accept repeated `--trusted-cert CERT.der` flags, with one to eight distinct certificates. The complete set is loaded and validated before discovery networking; empty, malformed, oversized or duplicate DER inputs and excess entries fail. Equal file contents under different paths still count as duplicates. The other CLI commands keep their existing single-partner TLS flags.

`TlsPeerSet` preserves the operator's certificate order. Each outgoing transport has exactly one selected trusted server leaf/root and exact DER SHA-256 pin; a different certificate in the same overall set does not become an acceptable substitute for that connection. The shared server config authenticates client certificates through WebPKI and then requires an exact leaf from the explicit allowlist. TLS1.3, mandatory client authentication, protocol ALPN, validity checks and disabled resumption/early data remain. QUIC's inbound verification uses the client allowlist; outbound QUIC retains target-specific pinning. The unified `node` command still serves TCP/TLS; this does not add managed QUIC to that command.

A trust entry authorizes an inbound inference partner when serving and can be selected explicitly for outbound inference. DHT records never add trust. Stable Ed25519 node IDs remain separate from TLS leaf IDs; signed descriptors remain assertions, not proof of ownership of the named TLS private key or proof of useful computation. There is no public enrollment, automatic certificate rotation or role-specific authorization policy in this experiment.

## Selection and failure boundary

1. Find at most four providers of the first routed expert's artifact key through the existing finite-catalog DHT. Fetch signed descriptors under the overall discovery deadline, with at most two seconds per descriptor. Failed descriptor lookups are counted and skipped; truncation at the overall deadline is reported. One unavailable descriptor no longer aborts every other candidate.
2. Filter candidate descriptors against the explicit TLS set, expiry and literal loopback/nonzero-port endpoint policy. Deduplicate by endpoint plus TLS leaf. Keep the descriptor with the furthest expiry for a duplicate endpoint, so an older short lease cannot hide a newer usable one; preserve the endpoint's original tie-break position. Order remaining candidates by the operator's certificate order and then original discovery order.
3. Probe authenticated protocol-v2 `Describe` metadata only, with a shared metadata deadline and at most two seconds per probe. Verify the selected leaf, full model fingerprint and dimensions/top-k/expert count, plus availability of the first routed expert. Unavailable, untrusted, expired or incompatible candidates do not receive input activations. Recheck descriptor expiry and the deadline after probing.
4. Commit to one provider. `Peer::infer_advertised_with` revalidates advertisement/transport/model metadata, then executes using the already probed advertisement without a second `Describe`. Every selected expert advertised by that provider runs remotely; other selected experts still run locally. A manifest-only requester therefore needs a provider offering all of its selected experts.

Once step 4 starts, every error propagates to the caller. There is no automatic execution replay, even if another provider is healthy, no output arrived, or a failure might have happened before computation completed. Metadata failover does not provide exactly-once remote execution or recovery from a provider disappearing during execution. Partial numerical results are not emitted as a successful inference.

`--timeout-secs` supplies separate discovery and selection deadlines, not one whole-command deadline. Each expert invocation has its existing two-second operation budget in the CLI. CPU execution, synchronous storage and OS scheduling are not preempted by those budgets. Selection is bounded to four candidate claims and eight trusted certificates. A malicious or stale DHT can still omit or eclipse legitimate replicas, consume candidate slots, or fail discovery entirely; explicit trust limits activation disclosure but does not solve availability or Sybil attacks.

## Commands and metrics

```sh
# B and C already run `node --provide all`, trust E's certificate, and publish
# the same synthetic model/artifacts through an explicit bootstrap.
mesh-peer dht-infer --node-dir E --catalog MANIFEST-ONLY-STORE --bootstrap A_ADDRESS --trusted-cert B/cert.der --trusted-cert C/cert.der
# A provider can accept requests from E and F:
mesh-peer node --node-dir B --catalog STORE --trusted-cert E/cert.der --trusted-cert F/cert.der --provide all --seconds 180
```

The first command prefers B when eligible; if its metadata probe fails, it can select C. A successful result reports the chosen stable node ID, lookup time, binding failures/truncation, selection counters/timing and the numerical result. `inference_us` now covers selection plus committed execution after DHT lookup; `selection.selection_us` isolates candidate preparation/probing. Earlier discovery reports used a different timing boundary and should not be treated as direct performance comparisons. Normal top-k-two discovered inference now uses one authenticated Describe plus two Execute connections instead of the earlier duplicate Describe.

`benchmarks/replicas.ps1` records both-live, preferred-provider-killed and all-providers-killed phases with raw JSON. Every successful output is checked against local reference execution. Fresh requesters do not retain a negative health cache: each command can pay the dead provider's probe cost again. Finite batches (`--iterations 1..32`) now retain a bounded ten-second process-local failure cache (`--health-cache on|off`); both modes reuse discovered descriptors, validate leases on every request, and stop on error rather than silently refreshing discovery or extending expired claims. `cooldown_skips` counts suppressed probes; `probe_us` sums actual Describe calls and is included in `selection_us`, which is included in `inference_us`. Lookup time appears only in the first JSONL row; later rows have `lookup_reused:true` and zero new lookup time. See [ADR0011](../adr/0011-bounded-replica-health.md). Adaptive deadlines, ranking by measured critical-path cost, parallel expert dispatch, restart/large churn, isolated VMs and physical LAN/Internet remain future work.
