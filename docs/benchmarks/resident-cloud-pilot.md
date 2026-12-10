# Four-peer resident capacity pilot on real OLMoE (cloud)

2026-10-30, attempt 2 of the [capacity pilot](../architecture/resident-capacity-pilot.md).
Attempt 1 failed at shard staging and produced no measurement
([PERF-089](performance-index.md)). Machine-readable summary:
[resident-cloud-pilot-results.json](resident-cloud-pilot-results.json). Raw
per-sample files (about 4MB each, with logits) stay in ignored local storage.
Indexed as [PERF-090](performance-index.md).

## What was run

Four dedicated non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum
8375C, Linux 6.18, gp3 64GiB root, one availability zone, cluster placement).
The original BF16 OLMoE checkpoint was downloaded in the cloud with verified
hashes and converted on the coordinator into 1024 expert payloads
(12MiB each, 12GiB unique) plus about 1.78GiB dense weights; conversion took
97.7s (outside any inference limit). Peer `i` owns experts `i, i+4, ...`: 256 per
peer, disjoint, coordinator included. Three shard archives of 3.0GiB were staged
through the owned bucket and verified by SHA-256 at the receivers.

Every case uses the same Auto/BF16 expert policy, Faer dense backend, one kernel
thread, three prompts and four greedy predictions per sample.

| Case | Execution | Inference limits |
|---|---|---|
| A | one node, 4096MiB expert cache, expert reloads from local gp3 | MemoryMax 8GiB, no swap, 1 CPU |
| B | four peers, 256 experts resident each, TLS persistent or QUIC | 8GiB, no swap, 1 CPU per peer |
| C | one node, all 1024 experts resident | 32GiB, no swap, 1 CPU |

Limits were enforced with `systemd-run` cgroups and checked in every result.
Before B the coordinator's unowned converted experts were removed and full-model
control processes terminated, so remote experts could not be served locally.
Before each A/C case the converted files were fsynced and advised
`DONTNEED`; this is not proof of a physically cold device, and gp3 is not NVMe.

## Results (one sample per cell)

Wall time of the four predictions, excluding separately timed initialization.

| Case | Median | Range | Samples |
|---|---:|---:|---:|
| A offload, 8GiB | 58.52s | 51.37-62.17s | 3 |
| C all resident, 32GiB | 1.681s | 1.512-1.813s | 3 |
| B four peers, TLS persistent | 1.259s | 1.144-1.359s | 3 |
| B four peers, QUIC | 1.533s | 1.242-1.792s | 3 |

Per-step times. A: first step 34.4-44.9s, later steps 4.0-7.8s. C: first
0.76-1.05s, later about 0.25s. B persistent: first 0.58-0.78s, later 0.19s. B
QUIC later steps 0.20-0.43s. Dense initialization is 6.8-6.9s in every case.
Preload: A none; C 97.9s for 1024 experts; B coordinator 11.84s on the first
round (cold files), then 4.9s for 256 experts.

Memory (cgroup peak includes page cache): A peaks at 8.00 of 8GiB with 198-312
evictions, 539-653 misses and 7.2-8.6GiB read per sample, RSS 5.8GiB. C needs
RSS 13.8GiB and a cgroup peak of 19.8-21.4GiB. In B each worker peaks at
3.03GiB (cgroup and RSS) and the coordinator at 4.83-6.85GiB (RSS 4.83GiB;
the 6.85GiB peak is the first round), below the 8GiB limit with swap 0.

## Correctness and residency

- Logits are identical (maximum difference 0.0 over 4 steps x 50,304 values)
  for A, C, B persistent and B QUIC on all three prompts.
- Independent F32 PyTorch full-prefix recomputation matched all 12 samples
  (48 predictions; three independent gold runs, the others reuse the gold of the
  same prompt). Maximum absolute error 1.38e-5, tolerance 1e-4.
- In all six B generations, the coordinator and each of three workers had zero
  new expert cache misses, evictions, load attempts, source reads, SHA-256
  computations and decodes during measured generation, and zero transport
  failures. All 112-144 dispatch groups per sample ran in parallel; 69-100 used
  all four lanes.

## Not established

- **No general speedup.** B has four CPUs of aggregate quota; A and C have one.
  B being 25% below C, or 46x below A, cannot be attributed to network or
  resident placement alone. No local control with four CPUs was run.
- **A is not an optimized local baseline:** gp3 with page-cache advice, first
  step dominated by cold reloads, and an 8GiB limit that holds page cache.
- B and C exclude preload; B's first preload is 11.8s and C's is 97.9s.
- TLS persistent versus QUIC: medians differ but ranges overlap; n=1 per prompt
  and transport, alternating order. No transport ranking.
- Four predictions from short contexts: not sustained decode. The 32-prediction
  warm test, longer prompts and repeated samples remain.
- Same-zone private network. No physical LAN, internet path, cloud failure
  recovery or replica behavior was measured; failure checks exist only locally.
- Charges are unmeasured; billing is not final. Not an invoice.

## Reproduction

Cloud job adapter: `cloud-pilot/full_checkpoint/resident_job.py`; native
examples `resident-expert-peer` and `resident-generate`
(`mesh-peer/faer-cpu`). The private operator script and raw captures are not
published. A new paid run needs a fresh quote and cumulative budget check.
