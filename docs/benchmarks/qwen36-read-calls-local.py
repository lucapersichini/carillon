"""Reading a prompt on N processes of one PC, stand-in node files, the loopback as it is: the datagrams of a message handed to the system in one call (`send_together`, PERF-288) against a call each.

python qwen36-read-calls-local.py PROGRAM BUNDLES [--nodes 4] [--tries 5] [--tokens 2000] [--wire int4]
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
p.add_argument("--tries", type=int, default=5)
p.add_argument("--tokens", type=int, default=2000)
p.add_argument("--wire", default="int4")
p.add_argument("--rto", default="", help="instead: one call, with these shortest resend timeouts in microseconds, comma separated, and a call each at 300")
a = p.parse_args()
random.seed(7)
prompt = [random.randrange(4096) for _ in range(a.tokens)]
scenarios = [dict(name=name, prompt=prompt, tokens=2, draft=False, wire=a.wire, datagram=1436, send_together=on) for name, on in (("a call each", False), ("one call", True))]
if a.rto:
    one = dict(prompt=prompt, tokens=2, draft=False, wire=a.wire, datagram=1436)
    scenarios = [dict(one, name="call each, 300", send_together=False, rto_min_us=300)] + [dict(one, name="one call, %s" % v, send_together=True, rto_min_us=int(v)) for v in a.rto.split(",")]
bundles = pathlib.Path(a.bundles)


def ring(order, tmp, tag):
    (tmp / (tag + ".json")).write_text(json.dumps(order))
    procs, logs = [], []
    for me in range(a.nodes):
        command = [a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1",
                   "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "60", "--threads", "1", "--scenarios", str(tmp / (tag + ".json")), "--out", str(tmp / ("%s-%d.out" % (tag, me)))]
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
    return json.loads((tmp / ("%s-0.out" % tag)).read_text())["scenarios"]


with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    got = {s["name"]: [] for s in scenarios}
    for attempt in range(a.tries):
        order = scenarios if attempt % 2 == 0 else scenarios[::-1]
        for s, r in zip(order, ring(order, tmp, "run%d" % attempt)):
            got[s["name"]].append(r)
    assert len({tuple(r["tokens"]) for runs in got.values() for r in runs}) == 1, "the ways wrote other tokens"
    for name, runs in got.items():
        seconds = sorted(r["prefill_ms"] / 1e3 for r in runs)
        print("%-18s reading %d tokens: %.2f s (median; %.2f to %.2f), datagrams sent %.0f, resent %.0f, received twice %.0f" % (name, a.tokens, statistics.median(seconds), seconds[0], seconds[-1], *(statistics.median(r["links_delta"][k] for r in runs) for k in ("sent", "retransmitted", "duplicates"))))
