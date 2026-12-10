"""Rehearses the Qwen3.6 ring as separate processes of one PC over loopback UDP, one node optionally started late: every node must end well and write the same tokens. It checks the program, not its speed (the nodes
share one PC's cores and memory).

python qwen36-ring-rehearsal.py NODE_PROGRAM BUNDLES_DIR OUT_DIR [--nodes 16] [--late SECONDS] [--prompt-tokens 2000] [--tokens 16] [--vocab 4096] [-- flags for every node]

BUNDLES_DIR holds node-NN-of-MM.bundle files (`qwen36-ring-bundle`), for example of the stand-in checkpoint (`qwen36-standin.py`).
"""

import argparse
import json
import pathlib
import random
import subprocess
import sys
import time


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program")
    p.add_argument("bundles")
    p.add_argument("out")
    p.add_argument("--nodes", type=int, default=16)
    p.add_argument("--late", type=float, default=0.0)
    p.add_argument("--prompt-tokens", type=int, default=2000)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--port", type=int, default=47000)
    a = p.parse_args(argv)
    out, bundles = pathlib.Path(a.out), pathlib.Path(a.bundles)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(7)
    prompt = [random.randrange(a.vocab) for _ in range(a.prompt_tokens)]
    gigabit = {"mbps": 1000, "mtu": 1500, "switch": True}
    # longer than where a head's attention starts to be shared among threads (512 positions)
    long = [random.randrange(a.vocab) for _ in range(700)]
    scenarios = [
        {"name": "default", "prompt": prompt, "tokens": a.tokens},
        {"name": "no-read-ahead", "prompt": prompt, "tokens": a.tokens, "read_ahead": False},
        {"name": "pieces-4", "prompt": prompt, "tokens": a.tokens, "pieces": 4},
        {"name": "gigabit", "prompt": prompt, "tokens": a.tokens, "link": gigabit},
        # the exchange: the program's default is groups of four, except for a message in pieces; on the 4-byte wire they give the butterfly's bits (and tokens), on the 8-bit wire other bits, which every node must share
        {"name": "butterfly", "prompt": prompt, "tokens": a.tokens, "radix": 2},
        # the prompt read the old way: whole passes, long sums by the plain butterfly. The default (in parts, halved on 8 nodes or more) must give its bits
        {"name": "whole", "prompt": prompt, "tokens": a.tokens, "read_parts": 1, "halving": False},
        {"name": "f32", "prompt": prompt, "tokens": a.tokens, "wire": "f32", "radix": 2},
        {"name": "groups-f32", "prompt": prompt, "tokens": a.tokens, "wire": "f32"},
        # the full attention over a long context: its thread count changes no bit; the BF16 cache is another approximation, which every node must share
        {"name": "long-1-thread", "prompt": long, "tokens": a.tokens, "attention_threads": 1},
        {"name": "long-4-threads", "prompt": long, "tokens": a.tokens, "attention_threads": 4},
        {"name": "bf16-1-thread", "prompt": long, "tokens": a.tokens, "cache": "bf16", "attention_threads": 1},
        {"name": "bf16-4-threads", "prompt": long, "tokens": a.tokens, "cache": "bf16", "attention_threads": 4},
    ]
    # a prompt that holds a quarter of the vocabulary, so that the token just written has often been read before and the next one is guessed (rarely right on random weights): guesses change no token
    repeating = list(range(0, a.vocab, 4))
    scenarios += [{"name": "repeating", "prompt": repeating, "tokens": 3 * a.tokens}, {"name": "guessed", "prompt": repeating, "tokens": 3 * a.tokens, "guess": True},
                  # the guessed rounds' sums in flight together (the default has them one after the other)
                  {"name": "guessed-in-flight", "prompt": repeating, "tokens": 3 * a.tokens, "guess": True, "overlap": True}]
    (out / "scenarios.json").write_text(json.dumps(scenarios))
    logs, procs = [], []
    try:
        for me in range(a.nodes):
            if a.late and me == a.nodes - 1:
                time.sleep(a.late)
            command = [a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me),
                       "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1", "--base-port", str(a.port), "--secret", "ab" * 32,
                       "--no-placement", "--startup-secs", "300", "--scenarios", str(out / "scenarios.json"), "--out", str(out / ("result-%d.json" % me))] + extra
            log = open(out / ("node-%d.log" % me), "w")
            logs.append(log)
            procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        ended = [proc.wait(timeout=900) for proc in procs]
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
    streams = {}
    for i, s in enumerate(scenarios):
        all_streams = [r["scenarios"][i]["tokens"] for r in results]
        if any(t != all_streams[0] for t in all_streams):
            print(s["name"], "THE NODES DISAGREE")
            sys.exit(1)
        r = results[0]["scenarios"][i]
        streams[s["name"]] = all_streams[0]
        waits = sum(x["scenarios"][i][key]["count"] for x in results for key in ("prompt_slow_waits", "decode_slow_waits"))
        print("%-14s %d tokens, the %d nodes agree; prompt %d tokens in %.1f s; retransmitted datagrams (all nodes) %d; waits of 100 ms or more %d" % (
            s["name"], len(all_streams[0]), a.nodes, r["prompt_tokens"], r["prefill_ms"] / 1e3, sum(x["scenarios"][i]["links_delta"]["retransmitted"] for x in results), waits))
        # what the system counted (Linux): a socket's drops are its node's own, the UDP errors are the machine's (one PC here: every node reads the same)
        counted = [x["scenarios"][i]["system_counted"] for x in results]
        if any(counted):
            print("%14s the system counted: drops of the nodes' sockets %s, receive-buffer errors of the machine %s; arrived ahead of a missing datagram (all nodes) %d" % (
                "", sum(c["socket.drops"] for c in counted) if all("socket.drops" in c for c in counted) else "not counted",
                max((c.get("udp.RcvbufErrors", 0) for c in counted), default=0), sum(x["scenarios"][i]["links_delta"]["ahead"] for x in results)))
    first = streams["default"]
    # what each scenario's exchange resolved to, as the program records it: groups unless told otherwise or the message goes in pieces
    steps = {s["name"]: results[0]["scenarios"][i]["network"]["radix"] for i, s in enumerate(scenarios)}
    expected = {s["name"]: s.get("radix", 2 if s.get("pieces", 1) > 1 else 4) for s in scenarios}
    if "--radix" in extra or "--pieces" in extra:
        expected = steps
    print("the exchange of every scenario is the expected one:", steps == expected)
    # a message in pieces goes by the butterfly: its bits are those of the butterfly, not of the default; reading in parts and halved sums change no bit
    same_bits = all(streams[n] == first for n in ("no-read-ahead", "gigabit", "whole")) and streams["pieces-4"] == streams["butterfly"]
    groups = streams["groups-f32"] == streams["f32"]
    print("the network settings do not change the tokens:", same_bits, "| groups of four on the 4-byte wire give the butterfly's tokens:", groups)
    threads = streams["long-1-thread"] == streams["long-4-threads"] and streams["bf16-1-thread"] == streams["bf16-4-threads"]
    print("the attention's thread count does not change the tokens:", threads)
    made = results[0]["scenarios"][[s["name"] for s in scenarios].index("guessed")]["guesses"]
    guessed = streams["guessed"] == streams["repeating"] == streams["guessed-in-flight"] and made["made"] > 0
    print("guessing the next token does not change the tokens: %s (%d guesses, %d right)" % (guessed, made["made"], made["right"]))
    if not (steps == expected and same_bits and groups and threads and guessed):
        sys.exit(1)
    print("first tokens:", first[:8])


if __name__ == "__main__":
    main()
