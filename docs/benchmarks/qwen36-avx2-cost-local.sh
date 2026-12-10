#!/bin/sh
# What one node loses without VNNI (an AVX2-only processor): the same computing with the integer products on the VNNI kernel and on the AVX2 one (MESH_INT_KERNEL), the same bits, in turn, order turned each pair.
# Windows, from the repository's root, after `cargo build --release -p mesh-model --example qwen36-node-read`; STAND_IN: a checkpoint written by qwen36-standin.py (here 8 layers of the real widths).
# MASK: the affinity mask of two fast cores. Usage: sh docs/benchmarks/qwen36-avx2-cost-local.sh STAND_IN [PAIRS] [MASK] > out.txt
model="$1"; pairs="${2:-6}"; mask="${3:-5}"
exe='target\release\examples\qwen36-node-read.exe'
run() { MESH_INT_KERNEL="$1" cmd //c "start /b /wait /affinity $mask $exe $model $2"; }
echo "== check that the switch acts: one read on the plain loops"
run plain "--tokens 512 --threads 2 --reps 1 --wire-int4"
i=1
while [ "$i" -le "$pairs" ]; do
  if [ $((i % 2)) -eq 1 ]; then order="vnni avx2"; else order="avx2 vnni"; fi
  for k in $order; do
    echo "== pair $i read kernel=$k"
    run "$k" "--tokens 2048 --threads 2 --reps 4 --wire-int4"
    echo "== pair $i sweep kernel=$k"
    run "$k" "--tokens 576 --threads 2 --reps 3 --wire-int4 --sweep"
  done
  i=$((i + 1))
done
echo done
