"""PERF-310: one node's computing a row against the rows in a pass and the threads, and several one-thread nodes at once (what two independent pieces of work on two threads could give). One node alone: node 0's
share of 16 of the stand-in at the real widths, its sums answered with zeros (`qwen36-node-read --sweep`). Run from the repository root after `cargo build --release -p mesh-model --example qwen36-node-read`:
python docs/benchmarks/qwen36-rows-sweep.py PROGRAM STANDIN_DIR"""
import re, subprocess, sys

program, model = sys.argv[1], sys.argv[2]
command = lambda threads, reps: [program, model, '--threads', str(threads), '--reps', str(reps), '--wire-int4', '--sweep']
for threads in (1, 2):
    print('== one node, %d thread(s), best of 5' % threads)
    print(subprocess.run(command(threads, 5), capture_output=True, text=True, check=True).stdout.strip())
for n in (1, 2, 4):
    processes = [subprocess.Popen(command(1, 12), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(n)]
    outputs = [p.communicate()[0] for p in processes]
    rows = {}
    for text in outputs:
        for k, mixer, experts in re.findall(r'passes of\s+(\d+) row\(s\): [\d.]+ ms a row; mixer ([\d.]+), experts ([\d.]+)', text):
            rows.setdefault(int(k), []).append(round(float(mixer) + float(experts), 2))
    print('== %d one-thread node(s) at once, best of 12: mixer plus experts, ms a row, each' % n)
    for k, v in sorted(rows.items()):
        print('   passes of %3d: %s' % (k, v))
