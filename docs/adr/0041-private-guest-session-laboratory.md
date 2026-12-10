# ADR0041: explicit private-guest expert laboratory

Date: 2026-10-25. Status: accepted for development examples.

## Context and decision

The shared control actor, two expert lanes and repeated owner lifecycle have
passed same-host process tests. The next gate must place expert files on separate
guest filesystems and exercise failure/recovery without installing host drivers.

Add a trailing `--private-lab` opt-in to the `session-service` expert bridge and
`full-model-peer` development examples. Without it, expert endpoints remain
loopback-only. With it, an explicit RFC1918 IPv4 address/nonzero port is accepted;
wildcard, public and link-local remote/listener addresses are rejected. TLS leaf
pins, protocol versions, payload/queue/cache limits and operation deadlines are
unchanged. Session control remains loopback-only inside the coordinator guest.
The authenticated QUIC client binds an ephemeral wildcard IPv4 UDP socket for a
private destination, so the OS can route it through the guest interface. It is
not an unauthenticated expert listener or automatic discovery mechanism.

The harness validates owner SID, VM IDs/names/disk paths, initially-Off states and
one NIC on the manifest's dedicated private switch before starting either guest.
Only that switch and its two dedicated Windows 11 clients are used. Expert files
are disjoint: coordinator odd IDs plus dense components; worker even IDs. Catalog
metadata and its directory router are shared, without materializing absent expert
weights. All copied files are hash-checked. Keys go only to the executing guest;
public leaf pins go to both. No implicit retry/local fallback masks worker loss.

## Validation and consequences

Use `benchmarks/test-session-hyperv.ps1`; the guest-side supervisor runs three
owners for one two-prediction cycle, a dropped/expired context, healthy recovery,
intentional worker loss, explicit worker restart and a fresh successful context.
Repeat TLS, persistent TLS and QUIC on the same deployment. This is fixed-trace
selected-weight execution, not arbitrary-prompt chat or full checkpoint loading.

Retain raw logs locally and publish only anonymized numerical evidence. Record
boot, deployment, inference and fault costs separately in PERF-054. Individual
guest memory samples have separate clocks and peaks, which must not be summed
as a simultaneous total. A private virtual switch traverses guest network stacks
but not a physical NIC; this gate cannot demonstrate independent-hardware capacity
or physical LAN latency. cloud provisioning and XDP remain outside the harness.

Disable by omitting the flag/not invoking the harness. Temporary guest firewall
rules are restricted to the other guest, TCP/UDP17881; remove them in cleanup,
terminate only owned binaries and restore initially-Off guests. Retain deployed
files for evidence/reuse; no recursive deletion or disk compaction is automatic.
The 1 GiB initial host disk reserve and 768 MiB transfer guard prevent an unbounded
copy, but are not a filesystem quota and cannot prevent other host writers.
