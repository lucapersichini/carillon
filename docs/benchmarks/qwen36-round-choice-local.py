"""What the ring chooses when it times its rounds (PERF-290): N processes of one PC, stand-in node files with a draft head, the loopback as it is and an emulated 1 Gbit/s card with a switch; then it writes with its choice.

python qwen36-round-choice-local.py PROGRAM BUNDLES [--nodes 4] [--tries 2]
"""
import argparse
import json
import pathlib
import random
import subprocess
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument("program")
p.add_argument("bundles")
p.add_argument("--nodes", type=int, default=4)
p.add_argument("--tries", type=int, default=2)
a = p.parse_args()
random.seed(7)
prompt = [random.randrange(4096) for _ in range(60)]
bundles = pathlib.Path(a.bundles)
base = dict(prompt=prompt, tokens=24, wire="int4", datagram=1436, time_rounds=True)
scenarios = [dict(base, name="loopback"), dict(base, name="gigabit", link={"mbps": 1000, "mtu": 1500, "switch": True}), dict(base, name="gigabit-no-drafts", link={"mbps": 1000, "mtu": 1500, "switch": True}, draft=False, time_rounds=False)]
with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    (tmp / "s.json").write_text(json.dumps(scenarios))
    for attempt in range(a.tries):
        procs, logs = [], []
        for me in range(a.nodes):
            log = open(tmp / ("%d.log" % me), "w")
            logs.append(log)
            procs.append(subprocess.Popen([a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes),
                                           "--bind", "127.0.0.1", "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "120", "--threads", "1", "--scenarios", str(tmp / "s.json"),
                                           "--out", str(tmp / ("%d.out" % me))], stdout=log, stderr=subprocess.STDOUT))
        ended = [proc.wait(timeout=900) for proc in procs]
        for log in logs:
            log.close()
        if any(ended):
            for me in range(a.nodes):
                print("node", me, (tmp / ("%d.log" % me)).read_text()[-700:])
            sys.exit(1)
        results = [json.loads((tmp / ("%d.out" % me)).read_text())["scenarios"] for me in range(a.nodes)]
        print("\n".join(line for line in (tmp / "0.log").read_text().splitlines() if "rounds timed" in line))
        for i, s in enumerate(scenarios):
            assert all(r[i]["tokens"] == results[0][i]["tokens"] for r in results) and all(r[i]["round_choice"]["parts_for_1_2_3_drafts"] == results[0][i]["round_choice"]["parts_for_1_2_3_drafts"] for r in results), "the nodes disagree"
            r = results[0][i]
            print("  %-18s parts for 1, 2, 3 drafts %s, a draft costs %.2f, round by drafts %s" % (s["name"], r["round_choice"]["parts_for_1_2_3_drafts"], r["round_choice"]["draft_cost"], {k: v["rounds"] for k, v in r["by_drafts"].items()}))
        assert results[0][1]["tokens"] == results[0][2]["tokens"], "writing with drafts wrote other tokens"
    print("every way wrote the same tokens")
