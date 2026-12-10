# ADR0003: mutual TLS with explicit leaf-certificate pairing

Status: accepted for the authenticated M2 transport prototype.

The previous transport sent activations in plaintext and could only identify a random process ID. Add a Transport interface, retain LoopbackTransport for explicit local tests, and implement TlsTransport with standard rustls/WebPKI verification plus exact leaf pinning on both sides. Derive the peer ID from its certificate and validate the advertisement against the authenticated channel identity. Reuse all model checks, routing, tensor limits and numerical paths.

Choose blocking TCP/TLS1.3 for the first authenticated transport because the existing runtime is sequential and already uses deadline-aware socket I/O. Tokio/QUIC/libp2p would add concurrency, transport and discovery responsibilities before they are needed. They remain candidates when measured workloads justify their complexity. Do not implement cryptographic primitives or bypass certificate verification.

Manual pairing is deliberately limited to one authorized remote certificate per TlsTransport. Both nodes can request and serve using the same identity/runtime. No global CA, account service or unrestricted public client mode is introduced. Credential generation is native Rust; Windows ACL utilities are invoked only for local key protection, never from peer-supplied requests.

Disable 0-RTT/resumption for this experiment and measure the resulting full handshakes. Preserve plaintext benchmark history. TLS authenticates the configured certificate holder; it does not prove useful contribution, model execution correctness or prompt privacy against authorized peers. Replay of captured TLS records is handled by TLS, but application-level deduplication across sessions is not implemented.

Next: physically independent LAN validation, bounded concurrent admission, credential rotation/allowlists and partial expert materialization. Then implement the byte-budgeted SSD cache. Numerical-engine memory estimates exclude TLS configuration/buffers and concurrent network workspaces.
