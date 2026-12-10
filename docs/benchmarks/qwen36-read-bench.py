"""How long a ring takes to read a long prompt with an emulated network card, whole or in parts, by the butterfly or halved (PERF-262). The nodes are processes of one PC over loopback UDP: they share its cores and
memory, so the figures compare the ways with each other and are NOT the speed of a ring of PCs. Every scenario must write the same token on every node and the same as the others.

python qwen36-read-bench.py NODE_PROGRAM BUNDLES_DIR OUT_DIR [--nodes 8] [--mbps 1000] [--prompt-tokens 2048] [--rounds 2] [--ways 1:b,2:b,1:h,2:h] [-- flags for every node]

A way is PARTS:SUM, PARTS the parts a pass is read in (`--read-parts`), SUM `b` (butterfly) or `h` (halved, needs 8 nodes or more to differ). The ways run in order, then backwards, `--rounds` times in all.
--mbps 0: no emulated card. BUNDLES_DIR holds node-NN-of-MM.bundle files (`qwen36-ring-bundle`), for example of the stand-in checkpoint (`qwen36-standin.py`).
"""

import argparse
import json
import pathlib
import random
import statistics
import subprocess
import sys


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program")
    p.add_argument("bundles")
    p.add_argument("out")
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--mbps", type=int, default=1000)
    p.add_argument("--prompt-tokens", type=int, default=2048)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--ways", default="1:b,2:b,1:h,2:h")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--port", type=int, default=46000)
    a = p.parse_args(argv)
    out, bundles = pathlib.Path(a.out), pathlib.Path(a.bundles)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(11)
    prompt = [random.randrange(a.vocab) for _ in range(a.prompt_tokens)]
    ways = [(int(w.split(":")[0]), w.split(":")[1] == "h") for w in a.ways.split(",")]
    order = []
    for r in range(a.rounds):
        order += ways if r % 2 == 0 else list(reversed(ways))
    link = {"link": {"mbps": a.mbps, "mtu": 1500, "switch": True}} if a.mbps else {}
    scenarios = [dict(name="warm-up", prompt=prompt[:64], tokens=2, **link)]
    scenarios += [dict(name="%d-%s-%d" % (parts, "halved" if h else "butterfly", i), prompt=prompt, tokens=2, read_parts=parts, halving=h, **link) for i, (parts, h) in enumerate(order)]
    (out / "scenarios.json").write_text(json.dumps(scenarios))
    logs, procs = [], []
    try:
        for me in range(a.nodes):
            command = [a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1",
                       "--base-port", str(a.port), "--secret", "ef" * 32, "--no-placement", "--startup-secs", "300", "--scenarios", str(out / "scenarios.json"), "--out", str(out / ("result-%d.json" % me))] + extra
            log = open(out / ("node-%d.log" % me), "w")
            logs.append(log)
            procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        ended = [proc.wait(timeout=1800) for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for log in logs:
            log.close()
    if any(ended):
        for me, code in enumerate(ended):
            if code:
                print("--- node", me, "ended with", code)
                print((out / ("node-%d.log" % me)).read_text()[-1500:])
        sys.exit(1)
    results = [json.loads((out / ("result-%d.json" % me)).read_text()) for me in range(a.nodes)]
    first = results[0]["scenarios"][1]["tokens"]
    rows = {}
    for i, s in enumerate(scenarios[1:], 1):
        of = [r["scenarios"][i] for r in results]
        if any(x["tokens"] != first for x in of):
            print(s["name"], "OTHER TOKENS than the first scenario's, or the nodes disagree")
            sys.exit(1)
        # the slowest node's time; the means over the nodes of what its passes spent computing and waiting for sums
        read = max(x["prefill_ms"] for x in of) / 1e3
        part = lambda key: statistics.mean(x["prefill_per_pass_ms"][key] * x["prefill_per_pass_ms"]["passes"] for x in of) / 1e3
        row = (read, part("mixer") + part("experts"), part("exchange"), sum(x["links_delta"]["retransmitted"] for x in of) / max(1, sum(x["links_delta"]["sent"] for x in of)))
        way = s["name"].rsplit("-", 1)[0]
        rows.setdefault(way, []).append(row)
        print("%-20s read in %6.2f s (computing %5.2f s, exchanging or waiting %5.2f s, sent again %4.1f%%)" % (s["name"], row[0], row[1], row[2], 100 * row[3]))
    print("\n%d nodes, %s, a prompt of %d tokens; every scenario wrote the same token on every node" % (a.nodes, "emulated %d Mbit/s with a switch" % a.mbps if a.mbps else "no emulated card", a.prompt_tokens))
    base = statistics.mean(r[0] for r in rows[next(iter(rows))])
    for way, got in rows.items():
        mean = statistics.mean(r[0] for r in got)
        print("%-18s %6.2f s (%d readings, %.2f to %.2f), %.2f times the first way's speed" % (way, mean, len(got), min(r[0] for r in got), max(r[0] for r in got), base / mean))
    (out / "summary.json").write_text(json.dumps({"nodes": a.nodes, "mbps": a.mbps, "prompt_tokens": a.prompt_tokens, "ways": {w: [list(r) for r in g] for w, g in rows.items()}}))


if __name__ == "__main__":
    main()
