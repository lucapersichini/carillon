# Complete resident shards: functional checks

2026-10-30. Authored-fixture evidence, not a pretrained-model capacity or speed
benchmark. [Machine-readable evidence](resident-peer-local-results.json).

Whole-shard admission preflights sorted unique inventory, count bounds, selected
representation and complete payload bytes before I/O. Setup authenticates,
validates and executes every owned expert with zeros to initialize its normal
backend; it is separately timed and does not create model tokens. Successful
admission seals the inventory and exact kernel/representation. Unowned experts,
adaptive execution or a changed backend cannot evict admitted payloads. Failed
warmup never seals service; discard the partially warmed catalog. Payload budgets
exclude source scratch, metadata, dense weights, KV/workspaces and process overhead.

Policy-aware real peers use the same Auto selector as local execution. The legacy
constructor retains F32 Reference. Selection is reported by each controlled lab
process; the wire advertisement does not attest a remote backend or contribution.
Activation wire dtype/model identity remain unchanged.

## Four independent processes

The Python harness creates four authored scalar catalogs and identities, one
disjoint expert per process. After all admissions and authenticated discovery it
deletes every payload, then executes three inputs in serial and four-lane parallel
modes. A separate double-precision SwiGLU expression checks each expert output.

Windows and Linux/WSL both passed TLS persistent and QUIC:24 expert comparisons
per transport/OS,96 overall. Each lane makes6 calls; every process has zero new
expert loads, misses, evictions, source reads, SHA reloads or decodes after admission.
No payload remains as a fallback. Loopback establishes correctness, not LAN speed.
Remaining declared sessions are drained outside measured execution.

Windows workspace/all-targets497 tests passed; Linux model87, no-default model60,
peer112 and resident-example6 passed. Shared modules are tested in multiple
binaries; these are not unique scenario counts. Formatting, workspace build,
Clippy with warnings denied and93 offline Python control tests passed. An initial
Python run encountered denied sandbox TEMP ACLs; rerunning with the existing
dedicated writable TEMP passed. No cloud resources, pretrained weights, Actions
jobs or host-network changes were required. Build/check/harness clocks are saved
in the JSON/common performance index, not interpreted as inference speedups.

Build the `resident-expert-peer` and `resident-four-probe` examples with
`mesh-peer/faer-cpu`, then use a new output directory:

```text
python benchmarks/resident-four-process.py --binaries target/debug/examples --output .local-lab/new-resident-check
```

The harness preserves evidence and stops only its own child processes.

## Cloud experiment status

The separate owned-Linux-cloud `resident-generate` example provides Auto BF16
experts/faer dense components, offloading, complete local residency or four peers,
cache/profile snapshots and process/cgroup counters. The job adapter requests
8GiB/no-swap/one-CPU inference units (32GiB for the unconstrained local control)
and separates conversion/reference work. Local controls fsync and advise DONTNEED
on converted files before each case; actual process I/O must still be reported.
block storage gp3 is not local NVMe; cache advice is not proof of a physically cold device.

The job adapter requests four predictions per sample. The native example allows
at most32, but longer campaigns require revised independent-reference and result
collection bounds. These checks do not establish real1024-expert residency,
enforced cloud cgroups, capacity gain or token throughput. Those require the
[capacity pilot](../architecture/resident-capacity-pilot.md). The real-model
cloud run that followed is in [resident-cloud-pilot.md](resident-cloud-pilot.md).

Additional four-process fault checks passed on Windows/Linux for both transports:
the controller kills one admitted owner; inference reports an error within its
bound and does not execute the missing expert locally. Live peers are drained and
all harness children are joined. These four injected failures are not model outputs.
