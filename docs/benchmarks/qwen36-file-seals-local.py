"""PERF-355: THE SEALS OF THE NODE FILES, tried with the real supervisor program on one PC (roadmap R1, "node files have no checksum"). Two supervisors over loopback, each with a folder of its own as if it were a PC: the
first holds the 16 node files of a random stand-in (`qwen36-standin.py`) and the second begins with nothing and copies. What is checked, in order:

  1. the first start of the first supervisor reads the 16 files, seals each (`NAME.sha256`: SHA-256 and length, compared here with a hash made by Python) and counts them as held only as they are sealed; the seconds it
     took are the FIRST-CHECK time of the folder (PERF-355 says what that measures and what it does not);
  2. a start again takes the files as sound by what `supervisor/verified.json` remembers (their length and time of change) and reads nothing: the seconds until all are held;
  3. with `verified.json` removed, a start reads every file again and finds each as its seal says (no word about sealing): the seconds of a re-reading;
  4. two files are damaged by one byte with their time of change put back (what a failing disk does), and the second supervisor is started: it must not end up holding a file that is not the original, the supervisor that
     was asked for a damaged file must say it is damaged and set it aside, and the damaged file nobody asked for stays undiscovered until the next full reading (a day: said, not waited for here);
  5. the file set aside is put back by hand, the other mended, and the two supervisors make a ring (the program as a whole still works);
  6. the daily re-reading beside a ring that is asked (the owner's rule: never during inference; a file read through 24 hours ago is read at once, request or none). One file is damaged by a byte with its time put back
     and the time of the last reading kept in `verified.json` is set back, then the two supervisors make a ring, in three cases:
       a. last read 21 hours ago, nobody asks the ring: the damage is found, but not before the ring has been quiet for a while;
       b. last read 21 hours ago, the ring is asked without a pause: the damage is NOT found while it is asked, and is found some seconds after the asking stops;
       c. last read a few minutes short of 24 hours ago, the ring is asked without a pause: the damage is not found before the day is out and is found soon after it, while the ring is still being asked and still
          answers with all its tokens.
     The ring here is the stand-in's on one laptop; what it says of a real ring's speed is nothing (PERF-355).

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node --example qwen-ring-supervisor
    python qwen36-file-seals-local.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR [--work FOLDER]

The times are of one laptop, of files just written (a good part of them in the system's cache) and of loopback: they say NOTHING of a PC that reads its files cold, nor of a network, nor of the real model's 91 GB.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import random
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NODE, SUPERVISOR, BUNDLE, STANDIN = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:5])
PORT, DOOR, NODES_PORT = 47900, 47990, 33500
TIMING = "settle=2,adopt=60,idle=5,steady=20,roster=3,away=15,rescue=5,stuck=30"
STARTED = time.time()
CHECKS = []

saved = sys.argv
sys.argv = ["", NODE, BUNDLE, STANDIN]
spec = importlib.util.spec_from_file_location("files_harness", pathlib.Path(__file__).with_name("qwen36-node-files-local.py"))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
sys.argv = saved


def say(what):
    print(f"[{time.time() - STARTED:7.1f} s] {what}", flush=True)


def check(what, good, detail=""):
    CHECKS.append(bool(good))
    print(f"  {'ok  ' if good else 'FAIL'} {what}" + (f": {detail}" if detail and not good else ""), flush=True)


def name(file):
    return f"node-{file:02d}-of-16.bundle"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class Office:
    def __init__(self, work):
        self.work, self.running = work, {}
        self.supervisor = shutil.copy(SUPERVISOR, work / ("supervisor-trial" + pathlib.Path(SUPERVISOR).suffix))
        self.node = shutil.copy(NODE, work / "qwen-ring-node-seals-trial.exe" if os.name == "nt" else work / "ring-node-seals-trial")
        self.key_file = work / "local-key"
        self.key = secrets.token_hex(32)
        self.key_file.write_text(self.key)

    def folder(self, k):
        return self.work / f"pc-{k}"

    def start(self, k):
        command = [self.supervisor, "--files", str(self.folder(k)), "--port", str(PORT + k), "--name", f"pc-{k}", "--node", self.node, "--base-port", str(NODES_PORT), "--timing", TIMING, "--local-key-file", str(self.key_file)]
        command += ["--peer", f"127.0.0.1:{PORT}"] if k else ["--converse", f"127.0.0.1:{DOOR}"]
        command += ["--", "--no-placement", "--busy-poll", "0", "--wire", "int4"]
        log = open(self.work / f"pc-{k}.log", "a")
        log.write(f"\n=== start {time.time():.0f}\n")
        log.flush()
        self.running[k] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log, self.work / f"pc-{k}.log")
        return time.time()

    def lose(self, k):
        process, log, _ = self.running.pop(k)
        process.kill()
        process.wait()
        log.close()
        # a node of this PC ends with it (its standard input closes); the trial waits for that before it goes on
        time.sleep(1.5)

    def stop(self):
        for k in list(self.running):
            self.lose(k)

    def said(self, k, word, since=0):
        """The lines of the log of PC k that hold `word`, from the byte `since` of it."""
        text = (self.work / f"pc-{k}.log").read_bytes()[since:].decode(errors="replace")
        return [line for line in text.splitlines() if word in line]

    def log_size(self, k):
        return (self.work / f"pc-{k}.log").stat().st_size

    def status(self):
        with socket.create_connection(("127.0.0.1", DOOR), timeout=10) as link:
            link.sendall((json.dumps({"key": self.key}) + "\n" + '{"supervisor":"status"}\n').encode())
            return json.loads(link.makefile("r", encoding="utf-8").readline())

    def ring(self):
        """The ring as the first PC's door says it (None: it does not answer yet)."""
        try:
            return self.status()["ring"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def held(self, k=0):
        """The files PC k holds, as the first PC's door says (None: it does not answer yet)."""
        try:
            return next((pc["files"] for pc in self.status()["pcs"] if pc["name"] == f"pc-{k}"), None)
        except (OSError, ValueError):
            return None

    def until(self, what, good, limit=240):
        began = time.time()
        while time.time() - began < limit:
            got = good()
            if got:
                return time.time() - began, got
            time.sleep(0.1)
        tails = "\n".join(f"--- pc-{k}\n" + "\n".join((self.work / f"pc-{k}.log").read_text(errors="replace").splitlines()[-10:]) for k in sorted(self.running))
        raise SystemExit(f"{what}: not within {limit} s\n{tails}")


def flip_quietly(path, at):
    """One byte of the file changed with its time of change put back: what a failing disk does."""
    before = path.stat()
    data = bytearray(path.read_bytes())
    data[at] ^= 0x55
    path.write_bytes(bytes(data))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def set_last_read(folder, seconds_ago):
    """The time of the last reading of every file, as `supervisor/verified.json` keeps it (the supervisor is stopped)."""
    path = folder / "supervisor" / "verified.json"
    entries = json.loads(path.read_text())
    for entry in entries.values():
        entry["checked_unix"] = int(time.time() - seconds_ago)
    path.write_text(json.dumps(entries))


class Asker(threading.Thread):
    """Asks the ring for 16 tokens again and again until stopped; counts the answers that came whole."""

    def __init__(self, office, vocabulary):
        super().__init__(daemon=True)
        self.office, self.stop_asking, self.whole, self.wrong = office, threading.Event(), 0, []
        random.seed(5)
        self.prompt = [random.randrange(100, vocabulary) for _ in range(200)]

    def run(self):
        login = (json.dumps({"key": self.office.key}) + "\n").encode()
        while not self.stop_asking.is_set():
            try:
                with socket.create_connection(("127.0.0.1", DOOR), timeout=120) as link:
                    lines = link.makefile("r", encoding="utf-8")
                    link.sendall(login + (json.dumps({"reset": True}) + "\n").encode())
                    lines.readline()
                    link.sendall((json.dumps({"append": self.prompt, "max_new": 16}) + "\n").encode())
                    tokens = 0
                    while True:
                        got = json.loads(lines.readline() or "null")
                        if got is None or "error" in got:
                            self.wrong.append(got)
                            break
                        if "done" in got:
                            self.whole += tokens == 16
                            break
                        tokens += 1
            except (OSError, ValueError) as why:
                self.wrong.append(str(why))
                time.sleep(1)


def daily_reading(office, seed, original, sizes):
    """Step 6: the daily re-reading and a ring that is asked."""
    vocabulary = json.loads((pathlib.Path(STANDIN) / "config.json").read_text())["vocab_size"]
    held_by_second = office.held(1) or []
    used = set()

    def damage():
        """One byte of a file both PCs hold changed, its time put back (a file a node has open on this system may refuse: the next is tried). A file is damaged in one case only: one found damaged is set aside with its seal
        removed, and put back it would be sealed as it is, damage included, at the next start (trust on first use), which is not what the case is about."""
        for f in held_by_second:
            if f in used:
                continue
            try:
                flip_quietly(seed / name(f), sizes[f] // 2)
                used.add(f)
                return f
            except OSError:
                continue
        raise SystemExit("no file could be damaged")

    def mend(f):
        """The file as it was: set aside by the supervisor or still in place; the byte put back, the seal made again as it is."""
        if (seed / (name(f) + ".damaged")).exists():
            os.replace(seed / (name(f) + ".damaged"), seed / name(f))
        if sha256(seed / name(f)) != original[f]:
            flip_quietly(seed / name(f), sizes[f] // 2)
        check(f"(file {f} is the original again)", sha256(seed / name(f)) == original[f])

    def found(f, since):
        return bool(office.said(0, f"{name(f)} is damaged", since))

    def make_ring(ago):
        """A file damaged, the time of the last reading set `ago` seconds back, the two supervisors started and a ring of the two standing: the file, the log's size before, when the ring stood and when the time was set."""
        office.stop()
        set_at = time.time()
        set_last_read(seed, ago)
        damaged = damage()
        since = office.log_size(0)
        office.start(0)
        office.start(1)
        office.until("the two PCs make a ring", lambda: (s := office.ring()) and s["state"] == "complete" and s["nodes"] == 2 and s, limit=300)
        return damaged, since, time.time(), set_at

    # a. quiet
    print("6a. last read 21 hours ago, the ring is not asked", flush=True)
    f, since, ring_at, _ = make_ring(21 * 3600)
    sooner = False
    while time.time() - ring_at < 20:
        sooner = sooner or found(f, since)
        time.sleep(1)
    check("the damage was not found in the first 20 s of a ring (the ring has to be quiet for a while first)", not sooner)
    try:
        took, _ = office.until("the damage is found at a quiet moment", lambda: found(f, since), limit=240)
        check("the damage was found once the ring had been quiet", True)
        say(f"6a: the damage of file {f} was found {took + 20:.0f} s after the ring stood")
    except SystemExit as why:
        check("the damage was found once the ring had been quiet", False, str(why).splitlines()[0])
    office.stop()
    mend(f)

    # b. asked without a pause
    print("6b. last read 21 hours ago, the ring is asked without a pause for 100 s", flush=True)
    f, since, ring_at, _ = make_ring(21 * 3600)
    asker = Asker(office, vocabulary)
    asker.start()
    sooner = False
    while time.time() - ring_at < 100:
        sooner = sooner or found(f, since)
        time.sleep(1)
    check(f"the damage was NOT found during 100 s of asking ({asker.whole} whole answers of 16 tokens)", not sooner and asker.whole > 10, f"found={sooner} whole={asker.whole}")
    asking_stopped = time.time()
    asker.stop_asking.set()
    asker.join(timeout=60)
    try:
        took, _ = office.until("the damage is found after the asking stopped", lambda: found(f, since), limit=240)
        check("the damage was found once the asking had stopped", True)
        say(f"6b: found {time.time() - asking_stopped:.0f} s after the last request")
    except SystemExit as why:
        check("the damage was found once the asking had stopped", False, str(why).splitlines()[0])
    office.stop()
    mend(f)

    # c. the day is out
    print("6c. last read 3 minutes 20 s short of 24 hours ago, the ring is asked without a pause", flush=True)
    short = 200
    f, since, ring_at, set_at = make_ring(24 * 3600 - short)
    # the time of the reading was set `short` seconds before the day is out
    day_out = set_at + short
    if ring_at > day_out - 40:
        check("the ring stood early enough for the trial to mean something", False, f"{ring_at - set_at:.0f} s of {short}")
        office.stop()
        mend(f)
        return
    asker = Asker(office, vocabulary)
    asker.start()
    early = False
    while time.time() < day_out - 3:
        early = early or found(f, since)
        time.sleep(1)
    check(f"the damage was NOT found before the day was out ({asker.whole} whole answers by then)", not early and asker.whole > 10, f"found={early} whole={asker.whole}")
    try:
        _, _ = office.until("the damage is found after the day is out, the ring still asked", lambda: found(f, since), limit=120)
        late = time.time() - day_out
        check("the damage was found after the day was out, with the ring being asked", True)
        say(f"6c: found {late:.0f} s after the day was out; the ring was asked all the while")
    except SystemExit as why:
        check("the damage was found after the day was out, with the ring being asked", False, str(why).splitlines()[0])
    before = asker.whole
    time.sleep(15)
    asker.stop_asking.set()
    asker.join(timeout=60)
    check(f"the ring kept answering with all its tokens ({before} whole answers up to the finding, {asker.whole} at the end, {len(asker.wrong)} wrong)", asker.whole > before and not asker.wrong, str(asker.wrong[:2]))
    office.stop()
    mend(f)


def main():
    where = option("--work", None)
    with tempfile.TemporaryDirectory(dir=where, ignore_cleanup_errors=True) as folder:
        work = pathlib.Path(folder)
        seed = work / "pc-0"
        total = harness.write_files(seed, 16)
        say(f"files of 16 nodes: {total / 1e9:.2f} GB, in the folder of pc-0")
        original = {f: sha256(seed / name(f)) for f in range(16)}
        sizes = {f: (seed / name(f)).stat().st_size for f in range(16)}
        say("their SHA-256 made here with Python, for what the supervisor's seals are compared with")
        office = Office(work)
        try:
            # 1. the first start reads and seals
            print("1. the first start of a folder with no seals", flush=True)
            began = office.start(0)
            office.until("the first PC holds its 16 files", lambda: (h := office.held(0)) is not None and len(h) == 16 and h)
            first_check = time.time() - began
            say(f"pc-0 holds all 16 files {first_check:.1f} s after its start: the first check of {total / 1e9:.2f} GB, files in the system's cache")
            sealed = office.said(0, "sealed (sha256")
            check("every file was said sealed, once", len(sealed) == 16, f"{len(sealed)} lines")
            kept = {}
            for f in range(16):
                text = (seed / (name(f) + ".sha256")).read_text().split() if (seed / (name(f) + ".sha256")).exists() else []
                kept[f] = text
            check("every seal is the SHA-256 and the length of its file, as Python made them", all(kept[f] == ["sha256", original[f], str(sizes[f])] for f in range(16)), str({f: k for f, k in kept.items() if k != ["sha256", original[f], str(sizes[f])]}))
            remembered = json.loads((seed / "supervisor" / "verified.json").read_text())
            check("verified.json remembers the 16 files", sorted(remembered) == sorted(name(f) for f in range(16)))
            print(f"   first check: {first_check:.1f} s for {total / 1e9:.2f} GB (start to all held; includes the supervisor's own start)", flush=True)

            # 2. a start again reads nothing
            print("2. a start again", flush=True)
            office.lose(0)
            since = office.log_size(0)
            began = office.start(0)
            office.until("all held again", lambda: (h := office.held(0)) is not None and len(h) == 16 and h)
            again = time.time() - began
            check("no file was sealed or read again (nothing said of sealing)", not office.said(0, "sealed", since), str(office.said(0, "sealed", since)[:2]))
            print(f"   start again, from verified.json: {again:.1f} s to hold all 16", flush=True)

            # 3. verified.json removed: every file is read again
            print("3. verified.json removed", flush=True)
            office.lose(0)
            (seed / "supervisor" / "verified.json").unlink()
            since = office.log_size(0)
            began = office.start(0)
            office.until("all held after a re-reading", lambda: (h := office.held(0)) is not None and len(h) == 16 and h)
            reread = time.time() - began
            check("the files were found as their seals say, with no word of sealing and none set aside", not office.said(0, "sealed", since) and not office.said(0, "damaged", since))
            print(f"   re-reading all 16 files: {reread:.1f} s ({total / 1e9 / reread:.2f} GB/s, start included, files in the cache)", flush=True)

            # 4. silent damage, then the second PC copies
            print("4. a byte changed in files 3 and 12 (their time of change put back), the second PC started", flush=True)
            office.lose(0)
            for f in (3, 12):
                flip_quietly(seed / name(f), sizes[f] // 2)
            since0 = office.log_size(0)
            office.start(0)
            office.until("the first PC is back", lambda: (h := office.held(0)) is not None and len(h) == 16 and h)
            check("a start takes by their length and time what verified.json remembers: the damage is not seen at once (this is the limit, said)", not office.said(0, "damaged", since0))
            office.start(1)
            office.until("the second PC refused a file or the first set one aside", lambda: office.said(1, "not what its seal says") and any((seed / (name(f) + ".damaged")).exists() for f in (3, 12)), limit=240)
            time.sleep(5)
            asked = [f for f in (3, 12) if (seed / (name(f) + ".damaged")).exists()]
            say(f"the first PC set aside file(s) {asked}")
            check("the second PC said that a file is damaged on the first PC and did not take it", bool(office.said(1, "not what its seal says")))
            check("the first PC said which file is damaged and set it aside", bool(office.said(0, "is damaged", since0)) and bool(asked), str(office.said(0, "is damaged", since0)))
            check("the file set aside has no seal and is no longer held", all(not (seed / (name(f) + ".sha256")).exists() and not (seed / name(f)).exists() for f in asked))
            held1 = office.folder(1)
            arrived = [f for f in range(16) if (held1 / name(f)).exists()]
            check("what the second PC holds is the original, byte for byte (by SHA-256), and each file has its seal", all(sha256(held1 / name(f)) == original[f] and (held1 / (name(f) + ".sha256")).read_text().split() == ["sha256", original[f], str(sizes[f])] for f in arrived), f"holds {arrived}")
            unasked = [f for f in (3, 12) if f not in asked]
            check("the damaged file nobody asked for is still held (found only by the next full reading)", all((seed / name(f)).exists() for f in unasked) and all(sha256(seed / name(f)) != original[f] for f in unasked), f"{unasked}")
            say(f"second PC holds {len(arrived)} files; first PC: file(s) {asked} set aside, file(s) {unasked} damaged and still held")
            office.stop()

            # 5. mended, a ring
            print("5. the files mended by hand, a ring of the two", flush=True)
            for f in asked:
                os.replace(seed / (name(f) + ".damaged"), seed / name(f))
                flip_quietly(seed / name(f), sizes[f] // 2)
            for f in unasked:
                flip_quietly(seed / name(f), sizes[f] // 2)
            office.start(0)
            office.start(1)
            office.until("the two PCs make a ring", lambda: (s := office.ring()) and s["state"] == "complete" and s["nodes"] == 2 and s, limit=300)
            check("the files put back by hand were sealed as they are (trust on first use), and are the originals", all(sha256(seed / name(f)) == original[f] for f in range(16)))
            check("a ring of the two stands", True)

            # 6. the daily re-reading beside a ring that is asked
            print("6. the daily re-reading and a ring that is asked", flush=True)
            daily_reading(office, seed, original, sizes)
        finally:
            office.stop()
    print(f"\n{sum(CHECKS)} of {len(CHECKS)} checks passed", flush=True)
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
