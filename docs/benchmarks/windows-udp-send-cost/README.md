# Windows UDP send cost: bare tests (PERF-295)

Five small Rust programs and a folder of trace scripts, no code of this project in them, that measure what the operating system charges for one UDP datagram. Results are in
[`results.txt`](results.txt) and summarised, with their limits, in [PERF-295](../performance-index.md). The trace scripts in [`trace/`](trace/trace_send.ps1) (an administrator-run kernel CPU-sampling trace, its analysis, the pool-tag list) show where inside a send the time is; the comment at the end of `trace_send.ps1` gives the order of the commands. The trace file and its dump contain every process name and path of the machine and stay local, never committed. Build each program with
`rustc -O --edition 2024 FILE.rs -o NAME` (the same file builds on Windows and Linux, except `rio_probe.rs`, which is Windows only).

| Program | What it measures |
|---|---|
| `udp_bench.rs` | one send call: `loop SIZE COUNT [CPU]` (loopback, a thread drains it) or `to ADDR:PORT SIZE COUNT [CPU]` (an address nobody answers). `CPU` pins the thread (Windows only). |
| `udp_bench2.rs` | the cheap calls around it: `syscall` (cheapest kernel call), `poll` (a non-blocking receive with nothing waiting), `drain` (send 30, then receive them), `nosendbuf` (send buffer set to 0), `sleepy` (200 us idle before each send) |
| `udp_par.rs` | 1, 3 or 6 sends one after the other from one thread, against the same sends made at the same time by one spinning thread each (one socket each) |
| `udp_bench3.rs` | which layer charges the send, Windows only: `unix` (a stream socket on a file path: the socket layer, no network stack), `tcp`, `udp4`, `udp6`, with the thread's kernel and user time per call |
| `rio_probe.rs` | whether the system hands out its Registered I/O function table (its way to give several sends over in one call), by socket kind |

Hardware and conditions of the published run: a laptop with a hybrid 13th-generation Intel Core i7 (performance cores are logical processors 0 to 7,
efficiency cores 8 and above), Windows 11 Enterprise with the hypervisor present and virtualization-based security running, and the WSL2 Ubuntu 22.04 of the
same laptop for the Linux figures (same processor, a virtual machine). The laptop had a corporate security and network stack that is not described here and was
not changed in any way for the tests. Addresses in `results.txt` are documentation addresses standing for the laptop's gateway and for the address of a virtual
network of a virtual-machine product.
