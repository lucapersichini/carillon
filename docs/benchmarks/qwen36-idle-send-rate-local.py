"""PERF-355: HOW MANY MESSAGES A NODE'S LINKS SEND WHILE NOBODY ASKS THE RING, AND WHILE IT IS ASKED. The supervisor tells a ring that is asked from one that is not by the count of messages the node says it has sent
(`links_sent` of the status line, every 5 s: `node_status::Activity`, threshold `BUSY_RATE` = 40 messages a second). This script measures the two rates it rests on with the real supervisor program: N supervisors over loopback
on one PC make a ring of N, the count of every node is read from the first PC's door every 5 s for a while with nothing asked, then one request of 16 tokens is asked and the counts are read again.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node --example qwen-ring-supervisor
    python qwen36-idle-send-rate-local.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR --work FOLDER [--pcs N] [--idle SAMPLES] [--no-ask]

The figures are of one laptop, loopback, a random stand-in: they say what an idle ring's links send and what a ring that is asked sends there, NOT what a ring of sixteen PCs on a network does (the idle rate of sixteen is
extrapolated from two and four).
"""

import importlib.util
import json
import pathlib
import random
import socket
import sys
import tempfile
import time


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NODE, SUPERVISOR, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:5])
PCS, IDLE = int(option("--pcs", "2")), int(option("--idle", "14"))
saved = sys.argv
sys.argv = ["", NODE, SUPERVISOR, BUNDLE, STANDIN]
spec = importlib.util.spec_from_file_location("seals", pathlib.Path(__file__).with_name("qwen36-file-seals-local.py"))
seals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seals)
sys.argv = saved


def counts(office):
    """The messages sent so far by the node of each PC in the ring, as the first PC's door says (None: not said yet)."""
    status = office.status()
    return {pc["name"]: (pc.get("stats") or {}).get("links_sent") for pc in status["pcs"] if pc["place"] is not None}


def ask(office, tokens):
    """One request of `tokens` tokens: the tokens written and the end the ring says."""
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(200)]
    login = (json.dumps({"key": office.key}) + "\n").encode()
    with socket.create_connection(("127.0.0.1", seals.DOOR), timeout=300) as link:
        lines = link.makefile("r", encoding="utf-8")
        link.sendall(login + (json.dumps({"reset": True}) + "\n").encode())
        lines.readline()
        link.sendall((json.dumps({"append": prompt, "max_new": tokens}) + "\n").encode())
        written = 0
        while True:
            got = json.loads(lines.readline() or "null")
            if got is None or "error" in got or "done" in got:
                return written, got
            written += 1


def main():
    with tempfile.TemporaryDirectory(dir=option("--work", None), ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        seals.harness.write_files(work / "pc-0", 16)
        office = seals.Office(work)
        try:
            for k in range(PCS):
                office.start(k)
            office.until("the ring stands", lambda: (s := office.ring()) and s["state"] == "complete" and s["nodes"] == PCS and s, limit=420)
            print(f"a ring of {PCS} stands; the count of messages sent by each node, every 5 s, nothing asked", flush=True)
            previous, began = None, time.time()
            for _ in range(IDLE):
                now, at = counts(office), time.time() - began
                steps = {n: now[n] - previous[n] for n in now if previous and now[n] is not None and previous.get(n) is not None}
                print(f"  idle {at:5.1f} s {now}" + (f"   since the last: {steps}" if steps else ""), flush=True)
                previous = now
                time.sleep(5)
            if "--no-ask" in sys.argv:
                return
            print("one request of 16 tokens", flush=True)
            before, began = counts(office), time.time()
            written, end = ask(office, 16)
            asked_for = time.time() - began
            after = counts(office)
            print(f"  asked: {written} tokens written in {asked_for:.1f} s, the ring says {end}", flush=True)
            print(f"  messages sent by each node while it was asked: {({n: after[n] - before[n] for n in after if after[n] is not None and before.get(n) is not None})}", flush=True)
            for _ in range(6):
                now, at = counts(office), time.time() - began
                print(f"  after {at:5.1f} s {now}", flush=True)
                time.sleep(5)
        finally:
            office.stop()


main()
