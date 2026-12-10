"""Saving and loading a conversation on a ring of 2 processes of one PC: the faults looked for.

python qwen36-save-faults-local.py NODE_PROGRAM CHECKPOINT WORK [--slow]

PERF-274. CHECKPOINT: the stand-in of qwen36-standin.py. WORK: a folder that does not exist yet. P274_NODES (2) and
P274_FLAGS ("--exact") change the ring.

mixed: a save that fails on one node only, then a load of that name.
other: one node's file put back from an earlier save of the same name, then a load.
slow:  (needs a program with the temporary MESH_TEST_SLOW_SAVE / _LOAD hook) one node saves, then loads, 15 s late.
"""

import json
import os
import pathlib
import random
import shutil
import socket
import subprocess
import sys
import time

program, checkpoint, work = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
NODES, WRITE = int(os.environ.get("P274_NODES", "2")), 16
FLAGS = os.environ.get("P274_FLAGS", "--exact").split()
random.seed(7)
IDS = [random.randrange(4096) for _ in range(300)]


class Ring:
    def __init__(self, folder, port, slow_env=None):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.procs, self.logs = folder, [], []
        for me in range(NODES):
            command = [program, "--model", checkpoint, "--nodes", str(NODES), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * NODES),
                       "--bind", "127.0.0.1", "--base-port", str(port), "--secret", "ab" * 32, "--no-placement", "--startup-secs", "300",
                       "--converse", f"127.0.0.1:{port + 90}", "--state-dir", str(folder / f"state{me}"), *FLAGS]
            env = dict(os.environ)
            if me == 1 and slow_env:
                env.update(slow_env)
            log = open(folder / f"node-{me}.log", "w")
            self.logs.append(log)
            self.procs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
        deadline = time.time() + 300
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port + 90), timeout=5)
                break
            except OSError:
                if time.time() > deadline or any(p.poll() is not None for p in self.procs):
                    raise SystemExit("the ring did not start: " + (folder / "node-0.log").read_text()[-800:])
                time.sleep(0.3)
        self.sock.settimeout(120)
        self.lines = self.sock.makefile("r", encoding="utf-8")

    def ask(self, request):
        self.sock.sendall((json.dumps(request) + "\n").encode())
        tokens = []
        while True:
            line = self.lines.readline()
            if not line:
                return {"error": "the ring went away", "log": (self.folder / "node-0.log").read_text()[-300:]}
            answer = json.loads(line)
            if "token" in answer:
                tokens.append(answer["token"])
                continue
            if "done" in answer:
                answer["written"] = tokens
            return answer

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            p.wait()
        for log in self.logs:
            log.close()

    def read_to(self, start, point):
        """Reads up to the token before `point` (that one comes with the continuation)."""
        return self.ask({"read": IDS[start:point - 1]})

    def go_on(self, point):
        return self.ask({"append": IDS[point - 1:point], "max_new": WRITE}).get("written")

    def expected(self, point):
        self.ask({"reset": True})
        self.read_to(0, point)
        return self.go_on(point)

    def file(self, node, name):
        return self.folder / f"state{node}" / f"{name}.node-{node:02}-of-{NODES:02}.talk"


def brief(answer):
    return {k: v for k, v in answer.items() if k in ("ok", "error", "saved", "loaded", "positions")}


def same(a, b):
    return f"{sum(x == y for x, y in zip(a or [], b or []))}/{WRITE} tokens the same"


def mixed(ring):
    at200, at300 = ring.expected(200), ring.expected(300)
    ring.ask({"reset": True})
    ring.read_to(0, 200)
    print("mixed: save at 199:", brief(ring.ask({"save": "x"})))
    ring.read_to(199, 300)
    blocker = ring.file(1, "x").with_suffix(".partial")
    blocker.mkdir()
    print("mixed: save at 299, node 1 cannot write:", brief(ring.ask({"save": "x"})))
    blocker.rmdir()
    ring.ask({"reset": True})
    loaded = ring.ask({"load": "x"})
    print("mixed: load:", brief(loaded))
    if loaded.get("ok"):
        point = loaded["positions"] + 1
        print(f"mixed: written on from {loaded['positions']}:", same(ring.go_on(point), at200 if point == 200 else at300), "as a run that never saved")


def other(ring):
    ring.ask({"reset": True})
    ring.read_to(0, 200)
    ring.ask({"save": "y"})
    shutil.copy(ring.file(1, "y"), ring.folder / "earlier")
    ring.read_to(199, 300)
    ring.ask({"save": "y"})
    shutil.copy(ring.folder / "earlier", ring.file(1, "y"))
    ring.ask({"reset": True})
    print("other: node 1's file from an earlier save; load:", brief(ring.ask({"load": "y"})))


def slow(ring):
    ring.ask({"reset": True})
    ring.read_to(0, 200)
    print("slow: save, node 1 15 s late:", brief(ring.ask({"save": "z"})))
    print("slow: load, node 1 15 s late:", brief(ring.ask({"load": "z"})))
    print("slow: the ring still answers:", brief(ring.ask({"mark": True})))


if work.exists():
    raise SystemExit("WORK must not exist yet")
cases = [("mixed", mixed, None), ("other", other, None)]
if "--slow" in sys.argv:
    cases.append(("slow", slow, {"MESH_TEST_SLOW_SAVE": "15", "MESH_TEST_SLOW_LOAD": "15"}))
for number, (name, case, env) in enumerate(cases):
    ring = Ring(work / name, 47400 + 200 * number, env)
    try:
        case(ring)
    finally:
        ring.close()
