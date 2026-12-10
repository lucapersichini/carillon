"""How long a ring takes to write a token with an emulated network card, one at a time or with a guess of the next read together with it (PERF-263). The nodes are processes of one PC over loopback UDP, so the figures
compare the ways and are NOT the speed of a ring of PCs. The guesses are given from outside (`guess_from`): a first launch writes the continuation, the second writes it again with every guess RIGHT, with every guess
WRONG and without guesses, in mirrored order; every way must write the same tokens. From the two guessing ways, the share of right guesses `p` at which guessing neither gains nor loses, and the speed at a given p.

python qwen36-write-bench.py NODE_PROGRAM BUNDLES_DIR OUT_DIR [--nodes 4] [--mbps 0] [--tokens 48] [--rounds 2] [--right 0.51] [--cover 0.69] [-- flags for every node]

--right and --cover: the share of guesses that are right and of tokens that have a guess, for the speed it derives (default: PERF-263's recorded text, lookup of the last 1 to 3 tokens).
"""

import argparse
import json
import pathlib
import random
import statistics
import subprocess
import sys


def launch(a, extra, out, scenarios, port):
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenarios.json").write_text(json.dumps(scenarios))
    logs, procs = [], []
    try:
        for me in range(a.nodes):
            command = [a.program, "--bundle", str(pathlib.Path(a.bundles) / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes),
                       "--bind", "127.0.0.1", "--base-port", str(port), "--secret", "9a" * 32, "--no-placement", "--startup-secs", "300", "--scenarios", str(out / "scenarios.json"), "--out", str(out / ("result-%d.json" % me))] + extra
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
    return [json.loads((out / ("result-%d.json" % me)).read_text()) for me in range(a.nodes)]


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program")
    p.add_argument("bundles")
    p.add_argument("out")
    p.add_argument("--nodes", type=int, default=4)
    p.add_argument("--mbps", type=int, default=0)
    p.add_argument("--delay-us", type=int, default=0, help="a latency added to the emulated card (with --mbps)")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--right", type=float, default=0.51)
    p.add_argument("--cover", type=float, default=0.69)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--port", type=int, default=45000)
    a = p.parse_args(argv)
    out = pathlib.Path(a.out)
    random.seed(13)
    prompt = [random.randrange(a.vocab) for _ in range(64)]
    link = {"link": {"mbps": a.mbps, "mtu": 1500, "switch": True, "delay_us": a.delay_us}} if a.mbps else {}
    plain = dict(prompt=prompt, tokens=a.tokens, **link)
    written = launch(a, extra, out / "first", [dict(name="plain", **plain)], a.port)[0]["scenarios"][0]["tokens"]
    wrong = [(t + 1) % a.vocab for t in written]
    ways = [("one-at-a-time", {}), ("right-guesses", {"guess": True, "guess_from": written}), ("wrong-guesses", {"guess": True, "guess_from": wrong}),
            # the same with the two positions' sums one after the other instead of in flight together
            ("right-in-turn", {"guess": True, "guess_from": written, "overlap": False}), ("wrong-in-turn", {"guess": True, "guess_from": wrong, "overlap": False})]
    order = []
    for r in range(a.rounds):
        order += ways if r % 2 == 0 else list(reversed(ways))
    scenarios = [dict(name="warm-up", **dict(plain, tokens=4))] + [dict(name="%s-%d" % (name, i), **plain, **more) for i, (name, more) in enumerate(order)]
    results = launch(a, extra, out / "second", scenarios, a.port + 100)
    got = {}
    for i, s in enumerate(scenarios[1:], 1):
        of = [r["scenarios"][i] for r in results]
        if any(x["tokens"] != written for x in of):
            print(s["name"], "OTHER TOKENS")
            sys.exit(1)
        way = s["name"].rsplit("-", 1)[0]
        ms = 1e3 / statistics.mean(x["tokens_per_second"] for x in of)
        got.setdefault(way, []).append(ms)
        print("%-18s %7.2f ms a token written (guesses %d, right %d)" % (s["name"], ms, of[0]["guesses"]["made"], of[0]["guesses"]["right"]))
    t = statistics.mean(got["one-at-a-time"])
    # a round with a right guess writes two tokens, with a wrong one a single token: the round's own times from the two ways
    right_round, wrong_round = 2 * statistics.mean(got["right-guesses"]), statistics.mean(got["wrong-guesses"])
    cover, hit = a.cover, a.right
    def derived(right_round, wrong_round):
        mean_round = cover * (hit * right_round + (1 - hit) * wrong_round) + (1 - cover) * t
        return mean_round / (cover * (1 + hit) + (1 - cover))

    per_token = derived(right_round, wrong_round)
    in_turn = derived(2 * statistics.mean(got["right-in-turn"]), statistics.mean(got["wrong-in-turn"]))
    print("\n%d nodes, %s: one at a time %.2f ms a token; a round with a right guess %.2f ms (2 tokens), with a wrong one %.2f ms (1 token); every way wrote the same %d tokens" % (
        a.nodes, "emulated %d Mbit/s with a switch and %d us more latency" % (a.mbps, a.delay_us) if a.mbps else "no emulated card", t, right_round, wrong_round, len(written)))
    print("derived at %.0f%% of tokens with a guess, %.0f%% of them right: %.2f ms a token, %.2f times the speed (with the sums one after the other: %.2f ms, %.2f times)" % (100 * cover, 100 * hit, per_token, t / per_token, in_turn, t / in_turn))
    (out / "summary.json").write_text(json.dumps({"nodes": a.nodes, "mbps": a.mbps, "delay_us": a.delay_us, "tokens": a.tokens, "ms_per_token": got, "right_round_ms": right_round, "wrong_round_ms": wrong_round,
                                                 "cover": cover, "right": hit, "derived_ms_per_token": per_token, "derived_in_turn_ms_per_token": in_turn}))


if __name__ == "__main__":
    main()
