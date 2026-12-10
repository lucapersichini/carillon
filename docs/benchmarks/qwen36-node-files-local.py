"""PERF-349: ONE SET OF NODE FILES FOR EVERY SIZE OF THE RING, run on one PC. The files of a ring of 16 are written from a random checkpoint (`qwen36-standin.py`: the real widths, four layers), then rings of 2, 4, 8
and 16 node processes over loopback each answer the same request twice: with the files written for that size, and with the folder of the files of 16 (every node makes its share of two, four, ... of them). The two must
write the same tokens. The times to the first request taken include writing the shares into memory; on a random stand-in of four layers they say NOTHING about the real model.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node
    python qwen36-node-files-local.py NODE_PROGRAM BUNDLE_PROGRAM STANDIN_DIR [--sizes 2,4,8,16] [--pairs]

--pairs (PERF-351), alone: a ring of 8 where every node's folder holds NOTHING but files 2j and 2j+1 of the 16, against the ring of 8 over the folder of all 16.
"""

import json
import os
import pathlib
import random
import socket
import subprocess
import sys
import tempfile
import time

NODE, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:4])
SIZES = [int(n) for n in sys.argv[sys.argv.index("--sizes") + 1].split(",")] if "--sizes" in sys.argv else [2, 4, 8, 16]
TOKENS, WAIT = 48, 300


def write_files(folder, nodes):
    subprocess.run([BUNDLE, STANDIN, str(folder), "--nodes", str(nodes)], check=True, capture_output=True)
    return sum(f.stat().st_size for f in folder.iterdir())


def answers(work, files, nodes, port, prompt):
    """One ring of `nodes` over the node files in `files`: the tokens it writes after `prompt`, the seconds until it took requests, what node 0 said it read."""
    processes, logs = [], []
    began = time.time()
    try:
        for me in range(nodes):
            command = [NODE, "--bundle", str(files[me] if isinstance(files, list) else files), "--nodes", str(nodes), "--me", str(me), "--hosts", ",".join(["127.0.0.1"] * nodes), "--bind", "127.0.0.1", "--base-port", str(port),
                       "--secret", "ab" * 32, "--no-placement", "--busy-poll", "0", "--wire", "int4", "--startup-secs", str(WAIT), "--converse", f"127.0.0.1:{port + 900}"]
            log = open(work / f"node-{port}-{me}.log", "w")
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        first = work / f"node-{port}-0.log"
        while "takes requests" not in first.read_text(errors="replace"):
            if time.time() - began > WAIT or any(p.poll() is not None for p in processes):
                raise SystemExit("the ring did not start:\n" + "\n".join((work / f"node-{port}-{i}.log").read_text(errors="replace")[-2000:] for i in range(nodes)))
            time.sleep(0.05)
        took = time.time() - began
        link = socket.create_connection(("127.0.0.1", port + 900), timeout=WAIT)
        lines = link.makefile("r", encoding="utf-8")
        link.sendall((json.dumps({"append": prompt, "max_new": TOKENS}) + "\n").encode())
        tokens = []
        while True:
            try:
                got = json.loads(lines.readline() or "null")
            except OSError as why:
                got = {"error": type(why).__name__}
            if got is None or "error" in got:
                time.sleep(15)
                words = "\n".join(f"node {i} (exit {p.poll()}): " + " / ".join((work / f"node-{port}-{i}.log").read_text(errors="replace").strip().splitlines()[-2:])[-600:] for i, p in enumerate(processes))
                raise SystemExit(f"after {len(tokens)} tokens the ring answered {got}\n{words}")
            if "done" in got:
                break
            tokens.append(got["token"])
        lines.close()
        link.close()
        read = next(line for line in first.read_text(errors="replace").splitlines() if "reading" in line)
        mine = files[0] if isinstance(files, list) else files
        return tokens, took, read.replace(str(mine), mine.name)
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
                p.wait()
        for log in logs:
            log.close()


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(200)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        sixteen = work / "files-16"
        print(f"files of 16 nodes: {write_files(sixteen, 16) / 1e9:.2f} GB")
        if "--pairs" in sys.argv:
            pairs = []
            for j in range(8):
                pairs.append(work / f"pair-{j}")
                pairs[j].mkdir()
                for me in (2 * j, 2 * j + 1):
                    # a second name of the same file: no second copy on the disk
                    os.link(sixteen / f"node-{me:02}-of-16.bundle", pairs[j] / f"node-{me:02}-of-16.bundle")
            held = sum(f.stat().st_size for f in pairs[0].iterdir())
            every = answers(work, sixteen, 8, 33000, prompt)
            two = answers(work, pairs, 8, 35000, prompt)
            print(f"ring of 8, every node with all 16 files: {len(every[0])} tokens, first {every[0][:6]}; {every[2]}")
            print(f"ring of 8, every node with its pair only ({held / 1e9:.2f} GB each): {len(two[0])} tokens; {two[2]}")
            print(f"the same tokens: {'yes' if two[0] == every[0] else 'NO'}")
            return
        wrong = 0
        for k, nodes in enumerate(SIZES):
            own = sixteen if nodes == 16 else work / f"files-{nodes}"
            if nodes != 16:
                print(f"files written for {nodes} nodes: {write_files(own, nodes) / 1e9:.2f} GB")
            direct = answers(work, own, nodes, 21000 + 2000 * k, prompt)
            made = direct if nodes == 16 else answers(work, sixteen, nodes, 31000 + 2000 * k, prompt)
            same = direct[0] == made[0]
            wrong += not same
            print(f"ring of {nodes}: {len(direct[0])} tokens ({len(set(direct[0]))} different ones), first {direct[0][:6]}")
            print(f"  its own files : takes requests after {direct[1]:5.1f} s; {direct[2]}")
            if nodes != 16:
                print(f"  the files of 16: takes requests after {made[1]:5.1f} s; {made[2]}")
                print(f"  the same tokens: {'yes' if same else 'NO'}")
    print("all sizes write the same tokens from the files of 16" if not wrong else f"{wrong} size(s) DIFFER")


if __name__ == "__main__":
    main()
