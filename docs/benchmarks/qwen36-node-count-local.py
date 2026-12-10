"""PERF-348: what one node computes, and what it would send in a pass, when the ring has 2, 4, 8 or 16 nodes. One process holds node 0's share of eight layers at Qwen3.6's real widths (random weights, the product's integer
kernel, two compute threads), the partners of its sums answer at once: the times are of computing alone, on this PC, and the bytes are counted, nothing is sent. The sizes are run in turn and mirrored, twice; then
16 nodes with forty layers against eight, then 16 and 8 nodes with forty layers (about 15 GB for 8). (The published raw file holds those last four runs from a second launch made right after the first.)

    cargo build --release -p mesh-model --example qwen36-share-check
    python qwen36-node-count-local.py PROGRAM [--affinity MASK] [--layers L] [--rounds R]

PROGRAM is the built `qwen36-share-check`. `--affinity` (Windows): the logical processors the runs are kept on, as a mask (5: the first thread of each of the two fast cores of a laptop with two). Each run's peak memory is printed
(Windows); the share of 2 nodes with eight layers needs about 14 GB free.
"""

import ctypes
import os
import subprocess
import sys
import time

PROGRAM = sys.argv[1]


def option(name, or_):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else or_


AFFINITY, LAYERS, ROUNDS = option("--affinity", 0), option("--layers", 8), option("--rounds", 2)
SIZES, ROWS = [16, 8, 4, 2], "1,4,8,64"


def peak_bytes(process):
    if os.name != "nt":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "page", "peak_page")]

    counters = Counters(cb=ctypes.sizeof(Counters))
    ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(int(process._handle)), ctypes.byref(counters), counters.cb)
    return counters.peak if ok else None


def run(nodes, layers, rows):
    command = [PROGRAM, "--speed-only", "--int", "--more", "--down", "--threads", "2", "--read", "--count", "--nodes", str(nodes), "--layers", str(layers), "--rows", rows]
    began = time.time()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if AFFINITY:
        if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(process._handle)), ctypes.c_size_t(AFFINITY)):
            raise SystemExit("the affinity was refused")
    out, _ = process.communicate()
    peak = peak_bytes(process)
    memory = "" if peak is None else f", peak memory {peak / 1e9:.1f} GB"
    print(f"== {nodes} nodes, {layers} layers (affinity mask {AFFINITY}): exit {process.returncode}, {time.time() - began:.0f} s{memory}")
    print(out.strip(), flush=True)


for _ in range(ROUNDS):
    for nodes in SIZES + SIZES[::-1]:
        run(nodes, LAYERS, ROWS)
# do eight layers stand for forty? both on the smallest share, one after the other
for layers in (40, 8, 8, 40):
    run(16, layers, "1,8")
# 8 nodes against 16 with all forty layers (the share of 8 needs about 15 GB)
for nodes in (16, 8, 8, 16):
    run(nodes, 40, "1,4,8")
