"""PERF-350: ONE SIZE OF RING STARTED MANY TIMES on one PC, each time after writing its node files anew (the condition of the failures of PERF-349), one request a start. Beside it, two threads of this program tell
whether the PC held anything back meanwhile: one sleeps 0.1 s at a time, one writes 100 bytes to a file of its own; what takes over 2 s is printed. The logs of a start that fails are kept in `--keep FOLDER`.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node
    python qwen36-ring-starts-local.py NODE_PROGRAM BUNDLE_PROGRAM STANDIN_DIR --nodes 8 --starts 14 [--keep FOLDER]
"""

import importlib.util
import json
import pathlib
import random
import shutil
import sys
import tempfile
import threading
import time


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NODES, STARTS, KEEP = int(option("--nodes", 8)), int(option("--starts", 14)), option("--keep", None)
spec = importlib.util.spec_from_file_location("files_harness", pathlib.Path(__file__).with_name("qwen36-node-files-local.py"))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
STARTED = time.time()


def say(what):
    print(f"[{time.time() - STARTED:7.1f} s] {what}", flush=True)


def watch(folder):
    def clock():
        last = time.time()
        while True:
            time.sleep(0.1)
            now = time.time()
            if now - last > 2:
                say(f"this program itself was held {now - last:.1f} s")
            last = now

    def disk():
        with open(folder / "written-all-along.txt", "w") as f:
            while True:
                began = time.time()
                f.write("x" * 99 + chr(10))
                f.flush()
                if time.time() - began > 2:
                    say(f"a write of 100 bytes to a file took {time.time() - began:.1f} s")
                time.sleep(0.1)

    for target in (clock, disk):
        threading.Thread(target=target, daemon=True).start()


def main():
    random.seed(5)
    vocabulary = json.loads((pathlib.Path(harness.STANDIN) / "config.json").read_text())["vocab_size"]
    prompt = [random.randrange(100, vocabulary) for _ in range(200)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        watch(work)
        files, failed = work / "files", 0
        for start in range(STARTS):
            shutil.rmtree(files, ignore_errors=True)
            harness.write_files(files, NODES)
            port = 23000 + 100 * (start % 60)
            began = time.time()
            try:
                harness.answers(work, files, NODES, port, prompt)
                outcome = "answered"
            except SystemExit as why:
                failed += 1
                outcome = "FAILED: " + " ".join(str(why).split())[:200]
                if KEEP:
                    pathlib.Path(KEEP).mkdir(parents=True, exist_ok=True)
                    for me in range(NODES):
                        shutil.copy(work / f"node-{port}-{me}.log", pathlib.Path(KEEP) / f"start-{start}-node-{me}.log")
            say(f"start {start}: {outcome}; {time.time() - began:.1f} s in all")
        say(f"{failed} of {STARTS} starts of a ring of {NODES} failed, its files written anew before each")


if __name__ == "__main__":
    main()
