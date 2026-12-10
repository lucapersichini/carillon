# ADR0042: bounded cloud pilot before target-scale deployment

> **Historical report.** It describes cloud orchestration scripts (provisioning, staging, launchers) that are not part of this repository. The results, hardware and limits recorded here are kept as evidence; the programs that ran on the machines are in this repository.

Date:2026-10-25. Status: accepted for preparation; paid provisioning pending.

Use the cloud CLI v2, through a standard-library Python controller, with a generated
reviewable stack template stack. Do not introduce Terraform state/providers as
an additional requirement. This is infrastructure tooling, not a Python dependency
of the Rust inference runtime. Default to 3 Linux interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` instances;
allow 4, reject 20-30 until pilot evidence and runtime capacity gates pass.

One AZ/private private network/subnet/Cluster Placement Group, no SSH/public IP/NAT/IGW;
remote-command service/remote-command messages interface endpoints and object storage gateway access support the control and
artifact plane. mTLS remains the expert trust boundary. Pin node certificates
through the authenticated remote-command service operator path; no peer announcement enrolls trust.
Private keys originate/stay on nodes. Static x86_64-musl artifacts avoid assuming
Ubuntu's newer dynamic libc exists on the selected official AL2023 machine image.

Keep planning and read-only preflight separate from `--execute` mutations. Require
account/Region/AZ/service-role identity, positive current rate inputs, explicit
USD budget, interruptible ceiling, cleanup allowance and an absolute TTL. Hash-bind plan,
template and preflight. An uncertain create response blocks duplicate launches;
recovery verifies exact account/name/run tags. Never delete by broad tags alone.

The external expiry schedule is established before cloud VM nodes and invokes owned
stack deletion through the supplied stack template execution role. Local instance
shutdown is only a fallback: endpoints/disks/buckets also cost money. A narrowly
scoped custom resource empties the owned unversioned bucket before teardown.
Cleanup includes remote results: collect locally before TTL. It is best effort,
not a hard billing cap. `down` is a request; `verify-down` checks completed stack
deletion plus remaining owned active instances/volumes. No shared account service
role is automatically created/modified/deleted.

First calibrate three synthetic sizes/all providers/three transports with native
output comparisons and independent parallel requests. Then optionally upload
the existing fixed real fixture using an integrity-checked disjoint manifest,
without local archive duplication, and run the full two-step pair against each
provider. Real multi-provider single-token expert aggregation, shared-session
cloud admission, arbitrary prompts, longer contexts and useful distributed
capacity are **not** implemented by this infrastructure increment. The pilot
cannot establish them by allocating more RAM alone.

Validate guards with simulated cloud responses, stack template schemas and actual
Linux native process smoke tests, with no cloud credentials. Record preparation,
failed checks and subsequent cloud experiment costs in PERF-055; do not describe
offline schemas/loopback tests as a completed cloud deployment. See the executable
operator runbook for exact commands, costs,
permissions, limitations and current primary-source references.
