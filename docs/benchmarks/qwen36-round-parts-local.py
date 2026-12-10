"""A round with drafts on N processes of one PC, stand-in node files, an emulated card: the rows in one message of every sum against one row a part (as before PERF-285), the drafts known and right.

python qwen36-round-parts-local.py PROGRAM BUNDLES_OR_CHECKPOINT [--nodes 4] [--tries 3] [--mbps 1000] [--threads 1] [--wire int4] [--delay-us 0] [--no-card] [--calls]

A BUNDLES_OR_CHECKPOINT that holds no node-NN-of-MM.bundle files is a checkpoint (`--model`): each node loads it whole and keeps its share (small stand-ins only).
--delay-us adds a latency to every datagram of the emulated card, so that the network weighs about as it does on the real ring.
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
p.add_argument("--tries", type=int, default=3)
p.add_argument("--mbps", type=int, default=1000)
p.add_argument("--threads", type=int, default=1)
p.add_argument("--wire", default="int4")
p.add_argument("--delay-us", type=int, default=0)
p.add_argument("--no-card", action="store_true", help="the loopback as it is, no emulated card")
p.add_argument("--calls", action="store_true", help="the rows in one message with a send call a packet too (PERF-288), without the parts of two")
p.add_argument("--q8", action="store_true", help="also writing without drafts on the 8-bit wire (2 packets a row), a call each and in one")
p.add_argument("--tokens", type=int, default=64)
a = p.parse_args()
random.seed(7)
prompt = [random.randrange(4096) for _ in range(120)]
link = None if a.no_card else {"mbps": a.mbps, "mtu": 1500, "switch": True, "delay_us": a.delay_us}
bundles = pathlib.Path(a.bundles)
share = ["--bundle", None] if (bundles / ("node-00-of-%02d.bundle" % a.nodes)).exists() else ["--model", str(bundles)]


def ring(scenarios, tmp, tag):
    (tmp / (tag + ".json")).write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(a.nodes):
        command = [a.program, share[0], share[1] or str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1",
                   "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "60", "--threads", str(a.threads), "--scenarios", str(tmp / (tag + ".json")), "--out", str(tmp / ("%s-%d.json.out" % (tag, me)))]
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
    return results[0]["scenarios"]


def one(name, **extra):
    return dict(name=name, prompt=prompt, tokens=a.tokens, link=link, wire=a.wire, draft=False, datagram=1436, **extra)


with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    tokens = ring([one("plain")], tmp, "first")[0]["tokens"]
    scenarios = [one("no drafts")]
    if a.q8:
        scenarios.append(dict(one("no drafts, q8"), wire="q8"))
        scenarios.append(dict(one("no drafts, q8, call/pkt"), wire="q8", send_together=False))
    for k in (1, 2, 3):
        scenarios.append(one("%d drafts, one message" % k, drafts_from=tokens, drafts=k, round_parts=1))
        if a.calls:
            scenarios.append(one("%d drafts, 1 msg, call/pkt" % k, drafts_from=tokens, drafts=k, round_parts=1, send_together=False))
        scenarios.append(one("%d drafts, a row a part" % k, drafts_from=tokens, drafts=k, round_parts=8))
        if k == 3 and not a.calls:
            scenarios.append(one("3 drafts, two parts", drafts_from=tokens, drafts=3, round_parts=2))
    runs = {s["name"]: [] for s in scenarios}
    for attempt in range(a.tries):
        order = scenarios if attempt % 2 == 0 else scenarios[::-1]
        for s, r in zip(order, ring(order, tmp, "run%d" % attempt)):
            assert r["tokens"] == tokens or s["wire"] != a.wire, "%s wrote other tokens" % s["name"]
            runs[s["name"]].append(r)
    plain = statistics.median(r["decode_ms"]["p50"] for r in runs["no drafts"])
    for name, got in runs.items():
        round_ms = statistics.median(r["decode_ms"]["p50"] for r in got)
        speed = statistics.median(r["tokens_per_second"] for r in got)
        sent = statistics.median(r["links_delta"]["sent"] for r in got)
        mixer = statistics.median(r["per_pass_ms"]["mixer"] for r in got)
        experts = statistics.median(r["per_pass_ms"]["experts"] for r in got)
        exchange = statistics.median(r["per_pass_ms"]["exchange"] for r in got)
        spread = sorted(r["decode_ms"]["p50"] for r in got)
        print("%-24s tries %5.1f to %5.1f ms" % (name, spread[0], spread[-1]), end=" | ")
        print("%-24s round %6.1f ms (p50; %.2f plain rounds)  tokens a second %6.1f  datagrams %6d  a pass: mixer %.1f experts %.1f waiting %.1f ms" % (name, round_ms, round_ms / plain, speed, sent, mixer, experts, exchange))
    print("every way wrote the same", len(tokens), "tokens")
