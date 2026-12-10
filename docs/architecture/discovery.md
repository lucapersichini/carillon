# Stable identities and experimental provider discovery

`mesh-discovery` adds a loopback-only Kademlia control plane. It does not move activations or weights through the DHT. Every laboratory node runs the same server-capable discovery implementation; requesting and providing remain execution roles. These commands are opt-in experiments, not a public participation or credit system.

## Identity and trust

`mesh-peer init-node NEW-DIRECTORY` creates an Ed25519 libp2p private key (`node-key.protobuf`) alongside the existing TLS certificate/private key. Creation reuses the owner-only directory/file protection (Unix modes / Windows ACL), refuses existing directories, and never overwrites keys. Loading accepts only canonical, bounded Ed25519 protobuf; corrupt or missing keys fail rather than regenerate. A failed initial creation may leave a partial directory requiring operator inspection. Private key copies in memory are not guaranteed to be zeroized.

The stable node ID derives from the Ed25519 public key. Existing inference protocol-v2 IDs still hash the TLS leaf DER. These identities are deliberately distinct: rotating a certificate need not change the node key. Automated rotation and certificate enrollment are not implemented.

A canonical signed descriptor uses `MMBD`, version 1, raw Ed25519 public key, TLS leaf SHA-256, issue/expiry seconds, IP family/address/port and a 64-byte signature. Integers are big-endian; the signature includes the `mesh-moe/discovery-binding/v1\0` domain and entire preceding body. Exact IPv4/IPv6 lengths are 157/169 bytes, with a 1024-byte admission cap. Verification uses strict Ed25519 verification, checks the derived expected node ID, exact length, lifetime 1..300 seconds, expiry and at most 30 seconds future clock skew. Discovery additionally rejects every non-loopback endpoint.

The descriptor authenticates an assertion made by the node key. It does **not** prove possession of the named TLS key: a node can assert a third party's endpoint/certificate. It establishes neither resource ownership nor verified contribution. TLS remains independently paired through `--trusted-cert`; no certificate learned from the DHT becomes trusted automatically. Valid descriptors can be replayed during their lifetime; there is no monotonic sequence, immediate revocation or newest-record consensus. Clocks must be reasonably synchronized.

## Keys and bounded storage

An expert provider key is SHA-256 over domain/version, actual model fingerprint, layer/expert IDs, expert-file digest and layout ID. The current synthetic adapter uses layer 0 and layout 1 (versioned big-endian f32 expert file). This is an artifact identity, not RAM residency or evidence of fast execution. A separate domain-derived node key stores its signed descriptor. Model manifests remain trusted local inputs; the DHT cannot supply arbitrary manifests or download paths.

The laboratory admits a fixed catalog of at most 64 unique expert keys, four providers per key, 32 locally published experts, 64 descriptors of at most 1024 bytes, and at most two loopback addresses per provider record. Unknown provider keys are rejected: libp2p MemoryStore's `max_provided_keys` alone limits local publications, not all remote keys. Expired descriptors/providers are filtered on read and reclaimed before insertion. Provider TTL is configured between 2 and 300 seconds and refreshed periodically. Provider records are hints, not signed useful-computation proofs; false claims still require direct validation.

Application admission limits active explicit queries to 64, with query parallelism two, three-second Kademlia query/substream timeouts, an 8192-byte Kademlia packet limit, 32 established connections, eight pending connections each direction, and two established connections per peer. The identified-peer/address catalog has a cumulative cap of 32 peers and two addresses each. Routing updates are pruned as well as Identify input. Query-local address vectors and transient protocol allocations still exist; these settings are not a measured whole-process RSS or anti-DoS guarantee. Public Sybil resistance is unsolved.

## Transport and request flow

Discovery uses libp2p 0.57.1, Kademlia 0.49.0, literal TCP loopback, Noise identity authentication and Yamux. Inference retains its existing TCP/TLS and optional QUIC transports. The laboratory discovery adapter wraps the transport itself: DNS, wildcard, private LAN, global, relay and extra-protocol addresses are rejected **before dialing**, including addresses learned from DHT replies. A bootstrap address must include the expected `/p2p/PeerId`; Noise verifies the remote key. All nodes explicitly use Kademlia server mode; this is not yet residential NAT/relay behavior.

`dht-node` publishes selected artifact keys and a signed inference endpoint and keeps polling the swarm. `dht-lookup` finds at most four candidates and fetches verified descriptors under one absolute lookup deadline. Timeouts return errors, not successful empty discovery. `dht-infer` routes the synthetic input, discovers candidates for its first selected expert, filters them against the explicitly trusted TLS leaf, then probes authenticated protocol-v2 model/subset metadata. It chooses one live provider and uses the existing sequential expert executor: all selected experts advertised by that provider execute remotely, others locally. Multi-provider top-k dispatch is not implemented. A manifest-only requester works when the provider serves all selected experts.

Candidate metadata probes use two-second per-operation deadlines. After expert execution begins there is no automatic replay or failover of uncertain work. A discovery timeout and inference timeout are separate bounds; the complete command includes runtime startup, lookup, bounded probes and execution. Background discovery is driven by a two-worker Tokio runtime during each laboratory command. `dht-node` and `serve` can run as separate opt-in processes. The subsequent `node` command combines discovery and TLS service ownership and derives announcements from the actual serving subset; see unified-node.md and ADR0009. The `Peer` inference runtime remains universal.

## Reproduce

Prepare compatible expert stores with `mesh-cli prepare-cache`, then create identities A, B and E with `mesh-peer init-node`. Run:

```sh
mesh-peer dht-node --node-dir A --catalog STORE --seconds 180
# Copy A's printed DHT_READY address, including /p2p/ID:
mesh-peer serve 127.0.0.1:7777 1000 all --cache-dir STORE --tls-cert B/cert.der --tls-key B/key.der --trust-cert E/cert.der
mesh-peer dht-node --node-dir B --catalog STORE --bootstrap A_ADDRESS --provide all --inference-address 127.0.0.1:7777 --seconds 180
mesh-peer dht-lookup --node-dir E --catalog STORE --bootstrap A_ADDRESS --expert 0
mesh-peer dht-infer --node-dir E --catalog STORE --bootstrap A_ADDRESS --trusted-cert B/cert.der
```

`DHT_READY` means a listening address exists. `DHT_PUBLISHED` is a publication-progress diagnostic, not proof every remote store retains each key or that inference is reachable. Use lookup and authenticated execution to verify availability. `--provide none|all|even|odd` defaults to none. `--ttl-secs` defaults to 10; `--timeout-secs` defaults to 8 and is bounded to 30. `benchmarks/discovery.ps1` exercises a five-identity multihop topology and writes raw JSON. Isolated VMs, physical LAN, Internet, churn at scale, NAT, relays, replication policies, contribution verification, global memory/traffic measurements and public enrollment remain pending.

The subsequent replica increment supports ordered explicit certificate sets for dht-infer/node and candidate-local descriptor failure handling. Descriptor failures/truncation are reported; a failed provider need not abort the other candidates. Metadata-only replica selection and the execution commit boundary are specified in replica-selection.md and ADR0010. No automatic trust, weight download or execution replay is introduced.

Lookup diagnostics now separate setup, complete provider search, first provider
arrival, the query tail after that arrival, descriptor attempts and runtime
shutdown. Kademlia request counters are query-local observations, not traffic
measurements or peer reputation. Batch rows with reused descriptors emit
`lookup_phases:null`; no extra lookup is charged. Successful discovery phases
are logged on stderr before selection so a subsequent inference failure retains
the evidence. Provider-query errors also retain a bounded diagnostic snapshot.
See [timing definitions and executed results](../benchmarks/discovery-phases.md).
The query termination policy and timeout values remain unchanged.
