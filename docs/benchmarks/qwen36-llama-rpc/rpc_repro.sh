#!/bin/bash
# usage: rpc_repro.sh N_SERVERS [MODEL]   (loopback servers, the tiny model, the head's own start)
N=${1:-16}; M=${2:-/opt/mesh-moe-pilot/llama/bin/tiny/tiny-Q8_0.gguf}
B=/opt/mesh-moe-pilot/llama/bin/llama
pkill -f ggml-rpc-server; pkill -f llama-server; sleep 1
list=
for i in $(seq 1 $N); do
  p=$((19000+i)); HOME=/root $B/ggml-rpc-server -H 127.0.0.1 -p $p -t 1 > /tmp/rpcs-$p.log 2>&1 &
  list="$list,127.0.0.1:$p"
done
list=${list#,}
sleep 3
timeout 60 $B/llama-server -m $M -c 20480 -np 1 -t 4 -tb 4 -b 2048 -ub 512 -fa on --rpc $list -ngl 99 --no-webui -cram 0 -lv 4 --fit off --host 127.0.0.1 --port 19100 > /tmp/head-$N.log 2>&1 &
pid=$!
for i in $(seq 1 40); do
  sleep 1
  if ! kill -0 $pid 2>/dev/null; then echo "head exited early after $i s"; wait $pid; echo "exit code $?"; break; fi
  if curl -s -m 2 http://127.0.0.1:19100/health | grep -q ok; then echo "head healthy after $i s"; break; fi
done
tail -n 25 /tmp/head-$N.log | cut -c1-240
pkill -f ggml-rpc-server; pkill -f llama-server
