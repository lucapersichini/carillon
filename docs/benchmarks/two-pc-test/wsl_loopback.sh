#!/bin/bash
# The timed sums between two node processes on one PC under Linux or WSL (PERF-337): once over 127.0.0.1, which a WSL in "mirrored" networking sends through Windows, once over two further loopback
# addresses (127.0.0.2 and 127.0.0.3, each node bound to its own), which stay inside Linux.
#   bash wsl_loopback.sh NODE_PROGRAM MODEL_DIR SCENARIOS_SOMME_JSON [TRIES]
set -u
program="$1"; model="$2"; scenarios="$3"; tries="${4:-2}"
tmp=$(mktemp -d)
secret=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
run() { # hosts bind0 bind1
  for i in 0 1; do
    bind="$2"; [ "$i" -eq 1 ] && bind="$3"
    timeout 400 "$program" --model "$model" --nodes 2 --me "$i" --hosts "$1" --bind "$bind" --secret "$secret" --startup-secs 120 --scenarios "$scenarios" --out "$tmp/r$i.json" > "$tmp/n$i.log" 2>&1 &
  done
  wait
  grep -E "a sum of|failed|tokens a second|the ring of" "$tmp/n0.log" | grep -v '^RESULT'
}
for t in $(seq 1 "$tries"); do
  echo "== through 127.0.0.1, try $t"; run 127.0.0.1,127.0.0.1 0.0.0.0 0.0.0.0
  echo "== inside Linux (127.0.0.2 and .3), try $t"; run 127.0.0.2,127.0.0.3 127.0.0.2 127.0.0.3
done
rm -rf "$tmp"
