"""Reading a long prompt against loading it back from each node's disk (PERF-265): a conversation on processes of one PC reads a prompt, saves it, writes; goes elsewhere, loads it and writes again; then ends, a new
ring is started, loads it and writes. Every time it must write the same tokens. Times are the first node's.

python qwen36-store-bench.py NODE_PROGRAM BUNDLES_DIR WORK_DIR [--nodes 4] [--tokens 4000] [--vocab 4096] [-- flags for every node]
"""

import argparse
import json
import pathlib
import random
import socket
import subprocess
import sys
import time


def ring(a, extra, work, port, label):
    procs, logs = [], []
    for me in range(a.nodes):
        log = open(work / ("%s-%d.log" % (label, me)), "w")
        logs.append(log)
        procs.append(subprocess.Popen([a.program, "--bundle", str(pathlib.Path(a.bundles) / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes),
                                       "--bind", "127.0.0.1", "--base-port", str(port), "--secret", "5c" * 32, "--no-placement", "--startup-secs", "300", "--converse", "127.0.0.1:%d" % (port + 900),
                                       "--state-dir", str(work / ("disk-%d" % me))] + extra, stdout=log, stderr=subprocess.STDOUT))
    until = time.time() + 180
    while True:
        try:
            link = socket.create_connection(("127.0.0.1", port + 900), timeout=600)
            break
        except OSError:
            if time.time() > until or any(p.poll() is not None for p in procs):
                for p in procs:
                    p.kill()
                print((work / ("%s-0.log" % label)).read_text()[-2000:])
                sys.exit(1)
            time.sleep(0.5)
    return procs, logs, link.makefile("rw", encoding="utf-8", newline="\n")


def ask(lines, request):
    lines.write(json.dumps(request) + "\n")
    lines.flush()
    tokens = []
    while True:
        answer = json.loads(lines.readline())
        if "token" in answer:
            tokens.append(answer["token"])
            continue
        if "error" in answer:
            print("refused:", answer["error"])
        return tokens, answer


def end(procs, logs, lines):
    ask(lines, {"quit": True})
    codes = [p.wait(timeout=120) for p in procs]
    for log in logs:
        log.close()
    assert not any(codes), codes


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program")
    p.add_argument("bundles")
    p.add_argument("work")
    p.add_argument("--nodes", type=int, default=4)
    p.add_argument("--tokens", type=int, default=4000)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--port", type=int, default=51000)
    a = p.parse_args(argv)
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    random.seed(17)
    prompt = [random.randrange(a.vocab) for _ in range(a.tokens)]
    question = prompt[:20]

    procs, logs, lines = ring(a, extra, work, a.port, "first")
    _, read = ask(lines, {"read": prompt})
    _, saved = ask(lines, {"save": "prompt"})
    written, _ = ask(lines, {"append": question, "max_new": 12})
    ask(lines, {"reset": True})
    _, loaded = ask(lines, {"load": "prompt"})
    again, _ = ask(lines, {"append": question, "max_new": 12})
    _, missing = ask(lines, {"load": "nothing-by-this-name"})
    end(procs, logs, lines)

    procs, logs, lines = ring(a, extra, work, a.port + 100, "second")
    _, later = ask(lines, {"load": "prompt"})
    third, _ = ask(lines, {"append": question, "max_new": 12})
    end(procs, logs, lines)

    files = [f for me in range(a.nodes) for f in (work / ("disk-%d" % me)).glob("*.talk")]
    size = max(f.stat().st_size for f in files)
    assert written == again == third and len(written) == 12 and "error" in missing, (written, again, third, missing)
    print("%d nodes, a prompt of %d tokens: read in %.1f s; saved in %.2f s (%.1f MB a node); loaded in %.2f s, and in %.2f s by a ring started anew; the same %d tokens written each time; a missing name is refused" % (
        a.nodes, a.tokens, read["ms"] / 1e3, saved["ms"] / 1e3, size / 1e6, loaded["ms"] / 1e3, later["ms"] / 1e3, len(written)))
    (work / "summary.json").write_text(json.dumps({"nodes": a.nodes, "prompt_tokens": a.tokens, "read_s": read["ms"] / 1e3, "save_s": saved["ms"] / 1e3, "bytes_a_node": size,
                                                   "load_s": loaded["ms"] / 1e3, "load_new_ring_s": later["ms"] / 1e3, "same_tokens": True}))


if __name__ == "__main__":
    main()
