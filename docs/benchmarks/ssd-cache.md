# Synthetic disk-backed expert cache

Measured 2026-10-21 on Intel i7-1355U, approximately 32 GiB RAM, Windows 10.0.26300, Rust 1.98.1, release profile, matrixmultiply 0.3.10, f32 without quantization. Storage inventory includes a Micron NVMe SSD and a KIOXIA USB SSD; the stores are on the workspace C: volume. Raw metadata, preparation timing, outputs and metrics: [ssd-cache-results.json](ssd-cache-results.json).

Reproduce in PowerShell from repository root with `RUSTUP_TOOLCHAIN=stable` where needed:

```powershell
./benchmarks/ssd-cache.ps1 -Iterations 30
```

The script creates fresh ignored target directories, 16 experts, top-k 2, seed 42. Each row starts a new process/cache and measures its first inference, then 30 repeats of the same deterministic input. Budgets round payload to whole MiB: for the smallest shape even the nominal one-slot budget fits both experts. OS page cache is uncontrolled; first inference is RAM-cache-cold, not physical-SSD-cold. Results are descriptive single-run samples, without confidence intervals or thermal isolation.

| Input / hidden | Cache MiB | First inference ms | Repeated mean ms | Loads / evictions |
|---|---:|---:|---:|---:|
| 32 / 128 | 1 | 0.5664 | 0.00767 | 2 / 0 |
| 32 / 128 | 1 | 0.6443 | 0.01347 | 2 / 0 |
| 128 / 512 | 1 | 11.4474 | 7.80977 | 62 / 61 |
| 128 / 512 | 2 | 4.3544 | 0.20864 | 2 / 0 |
| 512 / 2048 | 9 | 41.8758 | 48.98350 | 62 / 61 |
| 512 / 2048 | 17 | 36.4614 | 2.98076 | 2 / 0 |

Two expert loads are needed initially. A one-expert budget repeatedly evicts the preceding expert, so every repeated inference reloads both. A budget holding both selected experts produces warm hits after the first invocation. These results support a working-set-aware cache and show why cold streaming can be impractical. They do not prove useful real-model decoding, a general speedup, disk bandwidth or network scalability. Tiny-shape timing variation is not evidence of a backend improvement.

Payload peak remains within each configured cache budget. This is accounting, not an RSS measurement. Network cost is absent. A varying-input demand trace, physical cold-cache experiment, resident-set sampling, backend packing measurements and integration with authenticated peer execution remain pending.

Validation on the development host: workspace build, fmt check, Clippy with warnings denied and all 56 tests passed. Socket/TLS/Windows ACL tests required execution outside the filesystem/network sandbox; the sandboxed attempt failed these environment-dependent tests. Storage tests and CLI integration also passed in the sandbox. The strengthened manifest tests were rerun after review. No VM test was executed: the current Windows token cannot manage Hyper-V.
