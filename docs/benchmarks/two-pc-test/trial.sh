#!/bin/bash
# Two-PC test, Linux or WSL side (README.md). On both PCs the same command, only the first number differs:
#   bash trial.sh 0 ADDRESS_OF_PC0 ADDRESS_OF_PC1      (on the first PC)
#   bash trial.sh 1 ADDRESS_OF_PC0 ADDRESS_OF_PC1      (on the second)
# 1. one node's computing alone (no network); 2. a short write and read on the ring of the two; 3. the sums between the two PCs, timed. Results go to results/ next to this script.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [ $# -ne 3 ]; then echo "usage: bash trial.sh 0|1 ADDRESS_OF_PC0 ADDRESS_OF_PC1"; exit 1; fi
node="$1"; ip0="$2"; ip1="$3"
# in WSL the files on the Windows disk are slow to read and to run: a copy in the Linux home
work="$HOME/mesh-trial"
mkdir -p "$work/stand-in-model" "$here/results"
cp "$here/linux/qwen-ring-node" "$here/linux/qwen36-node-read" "$work/"
chmod +x "$work/qwen-ring-node" "$work/qwen36-node-read"
cp -u "$here"/stand-in-model/* "$work/stand-in-model/"
out="$here/results/linux-pc$node"
{ date -u; uname -r; echo "processors: $(nproc)"; grep -m1 "model name" /proc/cpuinfo; free -h | head -2; wslinfo --networking-mode 2>/dev/null || true; } > "$out-pc.txt"
echo "1/3  computing on one machine alone (one or two minutes)"
"$work/qwen36-node-read" "$work/stand-in-model" --tokens 2048 --threads 2 --reps 3 --wire-int4 > "$out-compute.txt" 2>&1
"$work/qwen36-node-read" "$work/stand-in-model" --tokens 576 --threads 2 --reps 3 --wire-int4 --sweep >> "$out-compute.txt" 2>&1
secret=$(head -c 64 "$here/secret.txt")
# two runs, so that a failure of one keeps the other's results; the second PC may be started up to 30 minutes later
ring() {
  "$work/qwen-ring-node" --model "$work/stand-in-model" --nodes 2 --me "$node" --hosts "$ip0,$ip1" --secret "$secret" --startup-secs 1800 \
    --scenarios "$here/scenarios-$1.json" --out "$out-$1.json" > "$out-$1.txt" 2>&1 || echo "The trial '$1' FAILED: the lines already written still count"
  grep -v '^RESULT' "$out-$1.txt" || true
}
echo "2/3  writing and reading between the two PCs (waits for the other PC)"
ring ring
echo "3/3  network timings (a few minutes)"
ring sums
echo "DONE. Bring back the results folder."
