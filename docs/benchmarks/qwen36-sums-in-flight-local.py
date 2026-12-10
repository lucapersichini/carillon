"""The sums of a round (one or two rows, 80 sums each, a row's sum waiting for its own of the stage before), one after the other against in flight together with each way of waiting, and where a sum's time goes in
each, on N processes of one PC: `qwen-ring-node --time-sums` under an emulated 1 Gbit/s card with a switch, as it is and with a latency added to the card.

python qwen36-sums-in-flight-local.py PROGRAM STANDIN_DIR [--nodes 4] [--delays 0,40] [--tries 1]
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument("program")
p.add_argument("model")
p.add_argument("--nodes", type=int, default=4)
p.add_argument("--delays", default="0,40", help="microseconds added to the emulated card")
p.add_argument("--tries", type=int, default=1)
a = p.parse_args()
scenarios = [dict(prompt=[1, 2, 3], tokens=2, draft=False, wire="int4", datagram=1436, min_datagrams=1, name="gigabit+%s us" % d,
                  link={"mbps": 1000, "mtu": 1500, "switch": True, "delay_us": int(d)}) for d in a.delays.split(",")]
with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    (tmp / "s.json").write_text(json.dumps(scenarios))
    for attempt in range(a.tries):
        procs, logs = [], []
        for me in range(a.nodes):
            command = [a.program, "--model", a.model, "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1",
                       "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "120", "--threads", "1", "--no-draft", "--time-sums", "--scenarios", str(tmp / "s.json"), "--out", str(tmp / ("%d.json" % me))]
            log = open(tmp / ("%d.log" % me), "w")
            logs.append(log)
            procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        ended = [proc.wait(timeout=900) for proc in procs]
        for log in logs:
            log.close()
        if any(ended):
            for me in range(a.nodes):
                print("node", me, (tmp / ("%d.log" % me)).read_text()[-700:])
            sys.exit(1)
        print("\n".join(line.replace("node 0: ", "") for line in (tmp / "0.log").read_text().splitlines() if "of 80 sums" in line))
