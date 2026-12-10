"""PERF-347: what happens on one PC when a node of the ring is killed, idle and while writing, and what a restart with a saved conversation gives; and whether the conversation port runs the body of a request shaped like the
one a web page can send (it did at 7deb260, `qwen36-node-loss-local.txt`; roadmap step R1 closes the connection instead). Four node processes over loopback with a random checkpoint (`qwen36-standin.py`, or any the node program splits in four). Detection times are the program's own
timeouts; the times of starting and loading say NOTHING about the real model.

    python qwen36-standin.py STANDIN_DIR
    python qwen36-node-loss-local.py NODE_PROGRAM STANDIN_DIR

NODE_PROGRAM is the built `qwen-ring-node` (`cargo build --release -p mesh-peer --features real-model --example qwen-ring-node`).
"""

import json
import pathlib
import random
import socket
import subprocess
import sys
import tempfile
import time

PROGRAM, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:3])
NODES, WAIT = 4, 90


def start(work, run):
    port = 46100 + run * 100
    processes, logs = [], []
    for me in range(NODES):
        command = [PROGRAM, "--model", STANDIN, "--nodes", str(NODES), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * NODES),
                   "--bind", "127.0.0.1", "--base-port", str(port), "--secret", "ab" * 32, "--no-placement",
                   "--startup-secs", "120", "--converse", f"127.0.0.1:{port + 90}", "--state-dir", str(work / "state")]
        log = open(work / f"node-{run}-{me}.log", "w")
        logs.append(log)
        processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
    began = time.time()
    while "takes requests" not in (work / f"node-{run}-0.log").read_text(errors="replace"):
        if time.time() - began > 120 or any(p.poll() is not None for p in processes):
            finish(processes, logs)
            raise SystemExit("the ring did not start:\n" + "\n".join((work / f"node-{run}-{i}.log").read_text(errors="replace") for i in range(NODES)))
        time.sleep(0.05)
    return processes, logs, port + 90, time.time() - began


class Link:
    def __init__(self, port):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=WAIT)
        self.lines = self.socket.makefile("r", encoding="utf-8")

    def send(self, item):
        self.socket.sendall((json.dumps(item) + "\n").encode())

    def line(self):
        text = self.lines.readline()
        return json.loads(text) if text else None

    def ask(self, item):
        self.send(item)
        while True:
            got = self.line()
            if got is None or "done" in got or "error" in got or "ok" in got:
                return got

    def close(self):
        self.lines.close()
        self.socket.close()


def ended_after(processes, victim, since):
    """Seconds after `since` at which each surviving node ended, with its exit code."""
    ended = {}
    while len(ended) < NODES - 1 and time.time() - since < WAIT:
        for i, p in enumerate(processes):
            if i != victim and i not in ended and p.poll() is not None:
                ended[i] = (round(time.time() - since, 1), p.returncode)
        time.sleep(0.05)
    return dict(sorted(ended.items()))


def finish(processes, logs):
    for p in processes:
        if p.poll() is None:
            p.kill()
            p.wait()
    for log in logs:
        log.close()


def last_words(work, run, me):
    lines = (work / f"node-{run}-{me}.log").read_text(errors="replace").strip().splitlines()
    return lines[-1].split(" links [")[0] if lines else ""


def web_shaped_request(port):
    body = b'{"mark": true}\n'
    link = Link(port)
    answers, closed = [], False
    try:
        link.socket.sendall(b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://example.com\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        while not answers or "mark" not in answers[-1]:
            got = link.line()
            if got is None:
                closed = True
                break
            answers.append(got)
    except OSError:
        closed = True
    link.close()
    time.sleep(1)
    # the first mark of a ring is number 0: a higher one here would say the body's own mark ran
    after = Link(port)
    mark = after.ask({"mark": True})
    after.close()
    ran = mark.get("mark") != 0 or any("mark" in a for a in answers)
    refused = sum("error" in a for a in answers)
    print(f"web-shaped request: {refused} line(s) refused, connection closed by the ring: {closed}, the body ran: {ran}")


def killed_idle(work, processes, port, prompt):
    link = Link(port)
    print("first request:", link.ask({"append": prompt, "max_new": 8}))
    print("saved:", link.ask({"save": "before"}))
    time.sleep(2)
    victim, since = 2, time.time()
    processes[victim].kill()
    print("idle, node 2 killed; the others ended (seconds after, exit code):", ended_after(processes, victim, since))
    try:
        print("  the program asking then gets:", link.ask({"append": prompt[:3], "max_new": 4}))
    except OSError as why:
        print("  the program asking then gets a broken connection and no message:", type(why).__name__)
    for me in (0, 1, 3):
        print(f"  node {me}, last words:", last_words(work, 0, me))


def killed_writing(work, processes, port, prompt):
    link = Link(port)
    link.send({"append": prompt, "max_new": 8000})
    for count in range(100):
        got = link.line()
        if got is None or "token" not in got:
            raise SystemExit(f"writing ended early after {count} tokens: {got}")
    victim, since = 1, time.time()
    processes[victim].kill()
    while True:
        try:
            got = link.line()
        except OSError as why:
            got = f"a broken connection and no message ({type(why).__name__})"
            break
        if got is None or "token" not in got:
            break
    print(f"writing, node 1 killed after 100 tokens; after {time.time() - since:.1f} s the program asking gets: {got or 'the connection closed with no message'}")
    print("  the others ended (seconds after, exit code):", ended_after(processes, victim, since))
    for me in (0, 2, 3):
        print(f"  node {me}, last words:", last_words(work, 1, me))


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(1000, vocabulary) for _ in range(600)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        processes, logs, port, _ = start(work, 0)
        try:
            web_shaped_request(port)
            time.sleep(1)
            killed_idle(work, processes, port, prompt)
        finally:
            finish(processes, logs)
        processes, logs, port, took = start(work, 1)
        try:
            link = Link(port)
            began = time.time()
            got = link.ask({"load": "before"})
            print(f"started again in {took:.1f} s (small checkpoint); the save loaded in {time.time() - began:.2f} s: {got}")
            link.close()
            time.sleep(1)
            killed_writing(work, processes, port, prompt[:50])
        finally:
            finish(processes, logs)


if __name__ == "__main__":
    main()
