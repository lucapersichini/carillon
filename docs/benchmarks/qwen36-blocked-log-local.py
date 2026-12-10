"""PERF-350: A NODE WHOSE LOG DOES NOT TAKE ITS LINES, made on purpose, on one PC. A ring of 2 node processes over loopback; node 0 writes its log into a pipe that this program fills to the last byte once the ring is
complete and does not read for `--stall` seconds, so that node 0's next line (the timing of its rounds) cannot be written. Then the pipe is read again and one request is sent. A node whose ring waits for its log
loses the ring after the 10 s its partner waits; one that does not answers.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node
    python qwen36-blocked-log-local.py NODE_PROGRAM BUNDLE_PROGRAM STANDIN_DIR [--stall 25]
"""

import json
import os
import pathlib
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

NODE, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:4])
STALL = float(sys.argv[sys.argv.index("--stall") + 1]) if "--stall" in sys.argv else 25.0
PORT, WAIT = 26000, 300


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(200)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        subprocess.run([BUNDLE, STANDIN, str(work / "files"), "--nodes", "2"], check=True, capture_output=True)
        read_end, write_end = os.pipe()
        log = open(work / "node-1.log", "w")
        processes = []
        for me in range(2):
            command = [NODE, "--bundle", str(work / "files"), "--nodes", "2", "--me", str(me), "--hosts", "127.0.0.1,127.0.0.1", "--bind", "127.0.0.1", "--base-port", str(PORT),
                       "--secret", "ab" * 32, "--no-placement", "--busy-poll", "0", "--wire", "int4", "--startup-secs", str(WAIT), "--converse", f"127.0.0.1:{PORT + 900}"]
            out = write_end if me == 0 else log
            processes.append(subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT))
        said, reading = bytearray(), threading.Event()
        reading.set()
        seen = threading.Condition()

        def read():
            while True:
                reading.wait()
                # one byte at a time until the ring is complete, so that nothing is left half read when this stops
                piece = os.read(read_end, 1)
                if not piece:
                    return
                with seen:
                    said.extend(piece)
                    if said.endswith(b"\n"):
                        if b"is complete" in said and not stalled.is_set():
                            reading.clear()
                            stalled.set()
                        seen.notify_all()

        stalled, filling = threading.Event(), threading.Event()

        def fill():
            filling.set()
            while filling.is_set():
                os.write(write_end, b".")

        threading.Thread(target=read, daemon=True).start()
        try:
            if not stalled.wait(WAIT):
                raise SystemExit("the ring did not form:\n" + said.decode(errors="replace"))
            threading.Thread(target=fill, daemon=True).start()
            began = time.time()
            ended = None
            while time.time() - began < STALL:
                if ended is None and any(p.poll() is not None for p in processes):
                    ended = time.time() - began
                time.sleep(0.1)
            print(f"node 0's log took nothing for {STALL:.0f} s; " + ("both nodes were still running at the end of it" if ended is None else f"a node had ended after {ended:.1f} s"))
            filling.clear()
            reading.set()
            with seen:
                if not seen.wait_for(lambda: b"takes requests" in said or any(p.poll() is not None for p in processes), 30) or b"takes requests" not in said:
                    time.sleep(1)
                    raise SystemExit("RESULT: the ring was lost\n" + last_lines(said, work))
            link = socket.create_connection(("127.0.0.1", PORT + 900), timeout=60)
            lines = link.makefile("r", encoding="utf-8")
            link.sendall((json.dumps({"append": prompt, "max_new": 48}) + "\n").encode())
            tokens = 0
            while True:
                try:
                    got = json.loads(lines.readline() or "null")
                except OSError as why:
                    got = {"error": type(why).__name__}
                if got is None or "error" in got:
                    time.sleep(15)
                    raise SystemExit(f"RESULT: the ring was lost: after {tokens} tokens it answered {got}\n" + last_lines(said, work))
                if "done" in got:
                    break
                tokens += 1
            print(f"RESULT: the ring answered with {tokens} tokens")
        finally:
            filling.clear()
            for p in processes:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            log.close()


def last_lines(said, work):
    ends = {0: re.sub(r"\.{4,}", "", bytes(said).decode(errors="replace")), 1: (work / "node-1.log").read_text(errors="replace")}
    return "\n".join(f"node {me}: " + " / ".join(line[:220] for line in text.strip().splitlines()[-2:]) for me, text in ends.items())


if __name__ == "__main__":
    main()
