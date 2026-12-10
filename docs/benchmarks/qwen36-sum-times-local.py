"""The sums alone (no computing), by rows a message and by packets a message, on N processes of one PC: `qwen-ring-node --time-sums` under an emulated 1 Gbit/s card with a switch, and on the loopback with the same bytes in more packets and, on Windows, whole in one datagram.

python qwen36-sum-times-local.py PROGRAM BUNDLES [--nodes 4]
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

p = argparse.ArgumentParser()
p.add_argument("program")
p.add_argument("bundles")
p.add_argument("--nodes", type=int, default=4)
p.add_argument("--together", action="store_true", help="only: a message's packets one call each against in one call")
a = p.parse_args()
base = dict(prompt=[1, 2, 3], tokens=2, draft=False, wire="int4")
gigabit = {"mbps": 1000, "mtu": 1500, "switch": True}
scenarios = [dict(base, name="gigabit", link=gigabit, datagram=1436, min_datagrams=1),
             # the same bytes (a row of the 4-bit wire is 1,280, of the 8-bit one 2,112) in more packets, on the loopback as it is: what a packet costs
             dict(base, name="packets-of-1436", datagram=1436, min_datagrams=1), dict(base, name="packets-of-640", datagram=640, min_datagrams=1), dict(base, name="packets-of-320", datagram=320, min_datagrams=1)]
# the loopback of this PC's WSL drops datagrams above 1,500 bytes: these only where the system takes them
if sys.platform == "win32":
    scenarios += [dict(base, name="jumbo-8192", datagram=8192, min_datagrams=2), dict(base, name="one-datagram", datagram=60000, min_datagrams=1)]
if a.together:
    # a message of 1, 2 and 4 packets (datagrams of 1,436 bytes), handed to the system one call a packet and in one call
    scenarios = [dict(base, name=("one-call" if on else "a-call-each"), datagram=1436, min_datagrams=1, send_together=on) for on in (False, True)]
bundles = pathlib.Path(a.bundles)
with tempfile.TemporaryDirectory() as t:
    tmp = pathlib.Path(t)
    (tmp / "s.json").write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(a.nodes):
        command = [a.program, "--bundle", str(bundles / ("node-%02d-of-%02d.bundle" % (me, a.nodes))), "--nodes", str(a.nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * a.nodes), "--bind", "127.0.0.1",
                   "--base-port", "47700", "--secret", "ab" * 32, "--no-placement", "--startup-secs", "60", "--threads", "1", "--time-sums", "--scenarios", str(tmp / "s.json"), "--out", str(tmp / ("%d.json" % me))]
        log = open(tmp / ("%d.log" % me), "w")
        logs.append(log)
        procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    ended = [proc.wait(timeout=600) for proc in procs]
    for log in logs:
        log.close()
    if any(ended):
        for me in range(a.nodes):
            print("node", me, (tmp / ("%d.log" % me)).read_text()[-600:])
        sys.exit(1)
    print("\n".join(line for line in (tmp / "0.log").read_text().splitlines() if "alone" in line or "; of it " in line))
