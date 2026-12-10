# Authenticated transport

Status: implemented for explicit manually paired peers. TLS was tested between independent processes on one host, not between two physical LAN machines. Plaintext remains loopback-only. There is no public discovery or public-network admission system.

## Trust and protocol

Use rustls0.23.46 with ring0.17.14, TLS1.3 only, mandatory client certificates and standard WebPKI certificate/signature/time/usage/name validation. Each side loads exactly one explicitly trusted remote leaf certificate as a trust anchor and additionally requires the presented leaf SHA-256 to match that exact certificate. This prevents accepting a replacement leaf merely because it uses the same trusted key. No dangerous/custom certificate verifier is installed.

Both sides complete mutual authentication and exact pinning before reading or writing application messages. ALPN must be mesh-moe/2. The TLS peer ID is SHA-256 of its local certificate DER. The client checks that each received advertisement uses the configured remote certificate ID. Execute repeats that authenticated recipient ID and model hash. The synthetic model identity format and frame limits remain protocol v2.

The fixed certificate SAN is mesh-peer. Numeric socket addresses select the destination; certificate identity and the exact pinned leaf authorize it. No system CA store or DNS discovery is used. The caller must exchange cert.der and verify its displayed fingerprint through a trusted channel. There is no trust-on-first-use, automatic enrollment or plaintext fallback.

0-RTT is disabled, client session resumption is disabled and the server issues no TLS1.3 tickets. Each connection performs a new handshake. The socket deadline includes connect, handshake, framing and response. The server remains sequential; unauthenticated connections can consume its bounded handshake time. TLS does not prevent network denial of service, malicious authorized results or disclosure of activations to an authorized peer.

## Credentials

`mesh-peer init-identity NEW-DIRECTORY` generates an ECDSA P-256 identity with serverAuth/clientAuth usages, valid from five minutes before creation until one year after creation. It prints only the public certificate fingerprint. Local files are cert.der and key.der (unencrypted PKCS#8). The directory must not already exist; files use create_new and are never overwritten. A partial failure may leave a new partial directory for the operator to inspect.

On Unix, directory mode700 and key mode600 are applied at creation. On Windows, System32 whoami resolves the current user SID and System32 icacls removes inherited grants and grants that SID full access to the new directory before writing keys. ACL-command failure returns an error before key creation. Admin/account compromise, backups and storage encryption are outside this protection. Certificate/key/trust files are bounded to 16KiB while reading, not just by metadata checks.

Default `.mesh-peer-*/` directories are ignored by Git. Never copy key.der to the other peer or commit credentials. Exchange only cert.der. Renewal changes the peer ID and requires explicit trust-file updates. There is no automatic revocation or rotation service yet.

## CLI example

Run these local setup commands once (the new directories must not exist):

```sh
cargo run -p mesh-peer -- init-identity .mesh-peer-a
cargo run -p mesh-peer -- init-identity .mesh-peer-b
```

In separate terminals, after verifying the public fingerprints:

```sh
cargo run --release -p mesh-peer -- serve 127.0.0.1:7777 1000 all --tls-cert .mesh-peer-b/cert.der --tls-key .mesh-peer-b/key.der --trust-cert .mesh-peer-a/cert.der
cargo run --release -p mesh-peer -- compare 127.0.0.1:7777 --tls-cert .mesh-peer-a/cert.der --tls-key .mesh-peer-a/key.der --trust-cert .mesh-peer-b/cert.der
```

The same three TLS flags apply to inspect. All three are required together. To use two computers, create each identity on its own machine, exchange only public certificates through a trusted channel, then explicitly select the serving LAN address and destination. Firewall configuration remains operator-controlled. No LAN benchmark or two-machine validation is claimed here.

`bench-peer` additionally exports repeated authenticated Ping and checked
local/remote inference as JSONL. `--timeout-secs 1..60` configures each transport
operation (default 2) on serve/inspect/compare/run-distributed/bench-peer.
The [two-PC evidence wrapper](../benchmarks/lan-peer.md) adds a separate command
watchdog and retains failure reports. Its smoke checks run on loopback; physical
LAN measurements remain pending. Discovery/unified-node address policy is
unchanged, and wire messages remain protocol v2.

References: [rustls mutual client verification](https://docs.rs/rustls/0.23.46/rustls/server/struct.WebPkiClientVerifier.html), [blocking StreamOwned](https://docs.rs/rustls/0.23.46/rustls/struct.StreamOwned.html), [rcgen certificate parameters](https://docs.rs/rcgen/0.14.10/rcgen/struct.CertificateParams.html). Exact dependencies and checksums are in Cargo.lock.
