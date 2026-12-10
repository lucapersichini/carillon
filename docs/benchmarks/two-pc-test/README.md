# The two-PC test (PERF-337): one node's computing, a ring of two and the cost of the sums, on two ordinary PCs, natively on Windows and under WSL

A kit to be copied to two PCs of a LAN. It uses the **stand-in checkpoint** of [`qwen36-standin.py`](../qwen36-standin.py) (random weights: nothing it writes means anything, and no real data is involved). The ring's transport is a measuring prototype: use the kit with the stand-in only.

## Build the kit

1. `python docs/benchmarks/qwen36-standin.py KIT/stand-in-model` (about 0.9 GB; needs torch and safetensors).
2. Into `KIT/windows/`: `qwen-ring-node.exe` (`cargo build --release -p mesh-peer --features real-model --example qwen-ring-node`) and `qwen36-node-read.exe` (`cargo build --release -p mesh-model --example qwen36-node-read`), with `RUSTFLAGS="-C target-feature=+crt-static"` so that no runtime needs installing.
3. Into `KIT/linux/`: the same two, built for `x86_64-unknown-linux-musl`.
4. `python docs/benchmarks/two-pc-test/make_kit.py KIT --zip FILE.zip` writes the scripts, the scenarios and a random secret, and zips the folder.

## Run it on two PCs

Wired LAN, UDP ports 47000 to 47100 open inbound on both (Windows firewall; under WSL also the Hyper-V firewall, with `networkingMode=mirrored` in `.wslconfig`, Windows 11 22H2 or later). On both PCs the same command, the first argument 0 on one and 1 on the other:

- Windows: `trial.cmd 0 192.0.2.10 192.0.2.11`
- WSL: `bash trial.sh 0 192.0.2.10 192.0.2.11`

Each runs, one after the other: one node's computing alone (`qwen36-node-read`: a read of 2,048 tokens and passes of 1 to 512 rows), a short write and read on the ring of the two, and the sums alone between them (`"time_sums": true`: 1 to 1,024 rows on both integer wires, and where a small sum's time goes). The last two are separate runs, so that a failure of one keeps the other's results. Results go to `results/`; they name the processor, the network card and the addresses: **do not publish them as they are** ([metadata privacy](../metadata-privacy.md)).

## Rehearsals on one laptop

Both scripts, two processes over loopback ([PERF-337](../performance-index.md)): natively on Windows everything finished; under a WSL in mirrored networking the write and read finished and the timed sums stopped at 1,024 rows. [`wsl_loopback.sh`](wsl_loopback.sh) repeats that comparison over `127.0.0.1` and over Linux's own loopback. Raw records: [WSL sums](rehearsal-wsl-sums.txt), [Windows sums](rehearsal-windows-sums.txt), [the laptop's computing reference](rehearsal-reference.txt).

## Looking into a stop

[`udp_probe.py`](udp_probe.py) sends bursts of datagrams over a path and sends again, byte for byte, whatever did not arrive (one way or both, optionally shaped like the ring's, with a second small flow beside it); [`stall_capture.py`](stall_capture.py) reads a `tcpdump` capture of a ring of two and says what left and what arrived before a link gave up. What they showed on the laptop, and a remedy that did not help ([`spare-ports.patch`](spare-ports.patch)): [PERF-338](../performance-index.md), [kept lines](stall-investigation.txt).

## Not measured

Two real PCs; the Windows or Hyper-V firewall rules; a mirrored WSL between two PCs; the real model.
