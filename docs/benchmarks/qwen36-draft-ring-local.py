"""Writing with the draft head on N processes of one PC, stand-in node files: the same tokens with the head, without it, and with known right drafts; the time a round.

python p283_ring.py PROGRAM BUNDLES [--nodes 4] [--tries 2] [--mbps 1000]
"""
import argparse
import json
import pathlib
import random
import statistics
import subprocess
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument("program")
p.add_argument("bundles")
p.add_argument("--nodes", type=int, default=4)
p.add_argument("--tries", type=int, default=2)
p.add_argument("--mbps", type=int, default=1000)
p.add_argument("--tokens", type=int, default=64)
a = p.parse_args()
random.seed(7)
prompt = [random.randrange(4096) for _ in range(300)]
link = {"mbps": a.mbps, "mtu": 1500, "switch": True}
bundles = pathlib.Path(a.bundles)


def ring(scenarios, extra, tmp, tag):
    (tmp / (tag + ".json")).write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(a.nodes):
        command = [a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes),
                   "--bind", "127.0.0.1", "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "60", "--scenarios", str(tmp / (tag + ".json")), "--out", str(tmp / ("%s-%d.json.out" % (tag, me)))] + extra
        log = open(tmp / ("%s-%d.log" % (tag, me)), "w")
        logs.append(log)
        procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    ended = [proc.wait(timeout=900) for proc in procs]
    for log in logs:
        log.close()
    if any(ended):
        for me in range(a.nodes):
            print("node", me, (tmp / ("%s-%d.log" % (tag, me))).read_text()[-600:])
        sys.exit(1)
    results = [json.loads((tmp / ("%s-%d.json.out" % (tag, me))).read_text()) for me in range(a.nodes)]
    for i, s in enumerate(scenarios):
        assert all(r["scenarios"][i]["tokens"] == results[0]["scenarios"][i]["tokens"] for r in results), "the nodes disagree on " + s["name"]
    said = [line for line in (tmp / (tag + "-0.log")).read_text().splitlines() if "draft head" in line or "writes on" in line]
    return results[0]["scenarios"], said


def base(name, **extra):
    return dict(name=name, prompt=prompt, tokens=a.tokens, link=link, **extra)


with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    first, said = ring([base("plain", draft=False)], [], tmp, "first")
    tokens = first[0]["tokens"]
    print(" | ".join(said))
    scenarios = [base("no head", draft=False), base("head"), base("known drafts, 1", drafts_from=tokens, drafts=1), base("known drafts, 2", drafts_from=tokens, drafts=2), base("known drafts, 3", drafts_from=tokens, drafts=3)]
    times = {s["name"]: [] for s in scenarios}
    for attempt in range(a.tries):
        order = scenarios if attempt % 2 == 0 else scenarios[::-1]
        got, _ = ring(order, [], tmp, "run%d" % attempt)
        for s, r in zip(order, got):
            same = r["tokens"] == tokens
            times[s["name"]].append(r)
            assert same, "%s wrote other tokens: %s against %s" % (s["name"], r["tokens"][:12], tokens[:12])
    for name, runs in times.items():
        speed = [r["tokens_per_second"] for r in runs]
        rounds = runs[0]["draft_rounds"]
        per = rounds["tokens"] / rounds["rounds"] if rounds["rounds"] else 0
        ms = statistics.median(r["decode_ms"]["p50"] for r in runs)
        if name == "head" and rounds["rounds"]:
            drafting = statistics.median(r["per_pass_ms"]["draft"] * r["per_pass_ms"]["passes"] / r["draft_rounds"]["rounds"] for r in runs)
            print("                 the head's drafting: %.1f ms a draft round (per pass %.2f ms over %d passes)" % (drafting, runs[0]["per_pass_ms"]["draft"], runs[0]["per_pass_ms"]["passes"]))
        print("%-16s tokens a second %s (median %.1f) | ms a round (p50) %.1f | rounds %d, tokens a round %.2f | exchange ms a pass %.1f" % (name, ["%.1f" % v for v in speed], statistics.median(speed), ms, rounds["rounds"], per, statistics.median(r["per_pass_ms"]["exchange"] for r in runs)))
    print("every way wrote the same", len(tokens), "tokens")
