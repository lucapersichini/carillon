"""PERF-358: THE SIGNED LIST OF THE NODE FILES, tried with the real programs on one PC (roadmap R1, "a file that is sound by its seal but is not the builder's"). `qwen-ring-setup` makes a ring (a builder's key whose secret half stays on
the first PC), a second PC joins from the join file, and supervisors run over loopback, each with a folder of its own as if it were a PC; the first holds the 16 node files of a random stand-in (`qwen36-standin.py`).
What is checked, in order:

  1. `new-ring`: the builder's secret key is made and stays in the first PC's home; the join file and the second PC's configuration hold only its public half; `check` says no list is signed yet;
  2. a supervisor with the builder's key and NO list holds no file (and says so), however sound the files are by their seals, and touches nothing;
  3. `sign` reads the 16 files and signs the list: its entries are compared with SHA-256 and lengths made here by Python; the running supervisor then holds all 16 and says each is what the list says;
  4. a second supervisor, with the builder's key and nothing else, takes the list by copy (the same bytes), then the half of the files a ring of two gives it, each equal to the original (the ring of two stands);
  5. a list signed again later (a newer `made`) replaces the older on the other PC without a restart, and nothing is set aside;
  6. a file changed by one byte with its time put back AND its seal made again to match (what a seal alone cannot see) is found not to be what the list says, set aside as .damaged, and held again once mended;
  7. a giver that is not the builder's: a PC with no builder's key holds tampered copies of two files with their own matching seals. A PC without the key takes one (the control: seals are a note of accidents, not of
     who built the file); a PC with the key and the list refuses it, and is asked less and less often; then it takes the original from a PC that has it;
  8. a list that is not the builder's (signed by another builder; one digest edited after signing) is refused and said, nothing is held, and the builder's list is taken from the other PC;
  9. a ring that already holds sealed files (one of them tampered before it was first seen, so sealed as it was) is given a builder's key and the list: the file that is not what the list says is set aside, by what the
     supervisor remembers of it, and the sound ones are held.

    python qwen36-standin.py STANDIN_DIR
    cargo build --release -p mesh-model --example qwen36-ring-bundle
    cargo build --release -p mesh-peer --features real-model --example qwen-ring-node --example qwen-ring-supervisor --example qwen-ring-setup
    python qwen36-signed-list-local.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR SETUP_PROGRAM [--work FOLDER]

The times are of one laptop, of files just written (a good part of them in the system's cache) and of loopback: they say NOTHING of a PC that reads its files cold, nor of a network, nor of the real model's 91 GB.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


NODE, SUPERVISOR, BUNDLE, STANDIN, SETUP = (str(pathlib.Path(a).resolve()) for a in sys.argv[1:6])
PORT, DOOR, NODES_PORT = 47900, 47990, 33500
TIMING = "settle=2,adopt=60,idle=5,steady=20,roster=3,away=15,rescue=5,stuck=30"
STARTED = time.time()
CHECKS = []
RESULTS = {}
WORK = None

saved = sys.argv
sys.argv = ["", NODE, BUNDLE, STANDIN]
spec = importlib.util.spec_from_file_location("files_harness", pathlib.Path(__file__).with_name("qwen36-node-files-local.py"))
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
sys.argv = saved


def tidy(text):
    """What is printed: no long hexadecimal run (keys, digests) and no local folder."""
    text = re.sub(r"[0-9a-fA-F]{64,}", "<hex>", text)
    for form in (str(WORK), str(WORK).replace("\\", "/")):
        text = text.replace(form, "<work folder>")
    return text


def say(what):
    print(tidy(f"[{time.time() - STARTED:7.1f} s] {what}"), flush=True)


def check(what, good, detail=""):
    CHECKS.append(bool(good))
    print(tidy(f"  {'ok  ' if good else 'FAIL'} {what}" + (f": {detail}" if detail and not good else "")), flush=True)


def name(file):
    return f"node-{file:02d}-of-16.bundle"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def setup(*args):
    """A run of qwen-ring-setup: (exit code, what it printed)."""
    run = subprocess.run([SETUP, *map(str, args)], capture_output=True, encoding="utf-8", errors="replace", timeout=900)
    return run.returncode, run.stdout + run.stderr


def listing(path):
    """A signed list as the program keeps it: (text, {file: (digest, size)}, builder, signature)."""
    text = pathlib.Path(path).read_text()
    entries, builder, signature = {}, None, None
    for line in text.splitlines():
        words = line.split(" ")
        if words[0] == "file":
            entries[int(words[1])] = (words[2], int(words[3]))
        elif words[0] == "builder":
            builder = words[1]
        elif words[0] == "signature":
            signature = words[1]
    return text, entries, builder, signature


class Office:
    def __init__(self, work):
        self.work, self.running = work, {}
        self.supervisor = shutil.copy(SUPERVISOR, work / ("supervisor-trial" + pathlib.Path(SUPERVISOR).suffix))
        self.node = shutil.copy(NODE, work / "qwen-ring-node-signed-trial.exe" if os.name == "nt" else work / "ring-node-signed-trial")
        self.key_file = work / "local-key"
        self.key = secrets.token_hex(32)
        self.key_file.write_text(self.key)

    def folder(self, k):
        return self.work / f"pc-{k}"

    def start(self, k, builder=None, peers=None, door=None):
        """PC k: with the builder's public key if given; asking the PCs `peers` (default: the first, for any but the first); with the door the ring is asked through (default: the first PC has it)."""
        peers = ([] if k == 0 else [0]) if peers is None else peers
        door = k == 0 if door is None else door
        command = [self.supervisor, "--files", str(self.folder(k)), "--port", str(PORT + k), "--name", f"pc-{k}", "--node", self.node, "--base-port", str(NODES_PORT), "--timing", TIMING, "--local-key-file", str(self.key_file)]
        if builder:
            command += ["--builder-key", builder]
        for p in peers:
            command += ["--peer", f"127.0.0.1:{PORT + p}"]
        if door:
            command += ["--converse", f"127.0.0.1:{DOOR}"]
        command += ["--", "--no-placement", "--busy-poll", "0", "--wire", "int4"]
        log = open(self.work / f"pc-{k}.log", "a")
        log.write(f"\n=== start {time.time():.0f}\n")
        log.flush()
        self.running[k] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log)
        return time.time()

    def lose(self, k):
        process, log = self.running.pop(k)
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
        try:
            return self.status()["ring"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def held(self, k=0):
        """The files PC k holds, as the PC with the door says (None: it does not answer yet)."""
        try:
            return next((pc["files"] for pc in self.status()["pcs"] if pc["name"] == f"pc-{k}"), None)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def until(self, what, good, limit=240):
        began = time.time()
        while time.time() - began < limit:
            got = good()
            if got:
                return time.time() - began, got
            time.sleep(0.1)
        tails = "\n".join(f"--- pc-{k}\n" + "\n".join((self.work / f"pc-{k}.log").read_text(errors="replace").splitlines()[-10:]) for k in sorted(self.running))
        raise SystemExit(tidy(f"{what}: not within {limit} s\n{tails}"))

    def holds_all(self, k):
        return lambda: (h := self.held(k)) is not None and len(h) == 16 and h


def flip_quietly(path, at):
    """One byte of the file changed with its time of change put back: what a failing disk does."""
    before = path.stat()
    data = bytearray(path.read_bytes())
    data[at] ^= 0x55
    path.write_bytes(bytes(data))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def main():
    global WORK
    where = option("--work", None)
    with tempfile.TemporaryDirectory(dir=where, ignore_cleanup_errors=True) as folder:
        work = WORK = pathlib.Path(folder)
        seed = work / "pc-0"
        total = harness.write_files(seed, 16)
        say(f"files of 16 nodes: {total / 1e9:.2f} GB, in the folder of pc-0")
        original = {f: sha256(seed / name(f)) for f in range(16)}
        sizes = {f: (seed / name(f)).stat().st_size for f in range(16)}
        say("their SHA-256 made here with Python, for what the program's list is compared with")
        office = Office(work)
        try:
            # 1. a ring made by the setup program
            print("1. qwen-ring-setup: new-ring on the first PC, join on the second", flush=True)
            home0, home1, join_file = work / "home-0", work / "home-1", work / "join.json"
            code, out = setup("new-ring", "--home", home0, "--files", seed, "--out", join_file)
            print("   " + tidy(out).strip().replace("\n", "\n   "), flush=True)
            check("new-ring ended well", code == 0, f"exit {code}")
            secret_half = (home0 / "builder-key").read_text().strip() if (home0 / "builder-key").exists() else ""
            check("the builder's secret key is kept in the first PC's home", len(secret_half) >= 64)
            join_text = join_file.read_text()
            join = json.loads(join_text)
            builder = join.get("builder_key", "")
            check("the join file holds a public builder's key of 64 hexadecimal digits", bool(re.fullmatch(r"[0-9a-f]{64}", builder)), builder[:12])
            check("the join file does not hold the builder's secret key", bool(secret_half) and secret_half not in join_text and secret_half[:40] not in join_text)
            config0 = json.loads((home0 / "ring.json").read_text())
            check("the first PC's configuration has the builder's public key", config0.get("builder_key") == builder)
            code, out = setup("check", "--home", home0, "--files", seed)
            say("check on the first PC, before any list is signed:")
            print("   " + "\n   ".join(tidy(line) for line in out.splitlines() if "list" in line or "builder" in line), flush=True)
            check("check says that no signed list is here yet", "no signed list" in out, out[:300])
            code, out = setup("join", join_file, "--home", home1, "--files", office.folder(1))
            check("join ended well", code == 0, f"exit {code}: {out[:200]}")
            config1 = json.loads((home1 / "ring.json").read_text())
            check("the second PC's configuration has the same public key and it holds no builder's secret key", config1.get("builder_key") == builder and not (home1 / "builder-key").exists())

            # 2. the builder's key and no list: nothing is held
            print("2. a supervisor with the builder's key and no list", flush=True)
            since = office.log_size(0) if (work / "pc-0.log").exists() else 0
            office.start(0, builder=builder)
            office.until("the first PC answers", lambda: office.held(0) is not None, limit=60)
            time.sleep(25)
            check("no file is held (the 16 files are whole and have no seal or any other fault)", office.held(0) == [], str(office.held(0)))
            check("it said that no list is here and that no file is held until one comes", bool(office.said(0, "no list of the node files signed by this ring's builder is here", since)))
            check("it read nothing and sealed nothing", not list(seed.glob("*.sha256")) and not list(seed.glob("*.damaged")) and not office.said(0, "sealed", since))

            # 3. sign
            print("3. qwen-ring-sign: the first PC signs the list of its 16 files", flush=True)
            began = time.time()
            code, out = setup("sign", "--home", home0, "--files", seed)
            sign_time = time.time() - began
            RESULTS["sign_seconds"] = round(sign_time, 1)
            print("   " + "\n   ".join(tidy(line) for line in out.splitlines()[-3:]), flush=True)
            check("sign ended well", code == 0, f"exit {code}: {out[-300:]}")
            say(f"sign: {sign_time:.1f} s for {total / 1e9:.2f} GB (reading the 16 files and signing; the supervisor runs beside it)")
            text0, entries, signer, signature = listing(seed / "node-files.manifest")
            check("the list has 16 entries and each is the SHA-256 and the length Python made", entries == {f: (original[f], sizes[f]) for f in range(16)})
            check("the list names the builder's public key and carries a signature of 128 hexadecimal digits", signer == builder and bool(re.fullmatch(r"[0-9a-f]{128}", signature or "")))
            took, _ = office.until("the first PC holds all 16 files after the list", office.holds_all(0), limit=240)
            RESULTS["first_pc_held_after_sign_seconds"] = round(time.time() - began - sign_time, 1)
            say(f"pc-0 holds all 16 files {took:.1f} s after sign ended (the supervisor reads each file once to find it is what the list says)")
            check("each file was said to be what the signed list says", len(office.said(0, "is what the signed list says")) == 16, str(len(office.said(0, "is what the signed list says"))))
            check("each seal is the SHA-256 and the length of its file", all((seed / (name(f) + ".sha256")).read_text().split() == ["sha256", original[f], str(sizes[f])] for f in range(16)))

            # 4. the second PC takes the list, then the files
            print("4. a second PC with the builder's key and nothing else", flush=True)
            began = office.start(1, builder=config1["builder_key"])
            took, _ = office.until("the second PC takes the list", lambda: office.said(1, "took the signed list"), limit=120)
            RESULTS["list_taken_seconds"] = round(took, 1)
            say(f"pc-1 took the list {took:.1f} s after its start")
            check("the list on the second PC is the same bytes as the builder's", (office.folder(1) / "node-files.manifest").read_bytes() == (seed / "node-files.manifest").read_bytes())
            # a ring of two: each PC holds its own half of the 16 files, the first all it was built with
            ring = office.until("the two PCs make a ring", lambda: (s := office.ring()) and s["state"] == "complete" and s["nodes"] == 2 and s, limit=900)
            RESULTS["ring_of_two_stood_seconds"] = round(time.time() - began, 1)
            check("a ring of the two stands", bool(ring))
            share = sorted(office.held(1) or [])
            check("the second PC holds its half of the files: 8 of the 16", len(share) == 8, str(share))
            arrived = sorted(int(p.name[5:7]) for p in office.folder(1).glob("node-??-of-16.bundle"))
            check("the files on the second PC are those it holds, and each is the original, byte for byte (SHA-256)", arrived == share and all(sha256(office.folder(1) / name(f)) == original[f] for f in arrived), f"{arrived} {share}")
            copying = [l for l in office.said(1, "copying node-")]
            copied = [l for l in office.said(1, "copied node-")]
            stamp = lambda l: float(l.split(" s ")[0])
            if copying and copied:
                RESULTS["share_copy_seconds"] = round(stamp(copied[-1]) - stamp(copying[0]), 1)
                say(f"pc-1 took the list and copied {len(copied)} files ({sum(sizes[f] for f in share) / 1e9:.2f} GB) over loopback in {RESULTS['share_copy_seconds']} s, each checked against the list; the ring of two stood {RESULTS['ring_of_two_stood_seconds']} s after its start")
            check("every copy was said and none refused", len(copied) == len(share) and not office.said(1, "not the file the signed list says"), f"{len(copied)} copied")

            # 5. a list signed again replaces the old one on the other PC
            print("5. the list signed again, later", flush=True)
            time.sleep(2)
            old_made = int(listing(seed / "node-files.manifest")[0].splitlines()[1].split()[1])
            code, out = setup("sign", "--home", home0, "--files", seed)
            check("sign ended well again", code == 0, out[-200:])
            text_new = listing(seed / "node-files.manifest")[0]
            new_made = int(text_new.splitlines()[1].split()[1])
            check("the new list is made later and is not the old text", new_made > old_made and text_new != text0, f"{old_made} {new_made}")
            took, _ = office.until("the second PC has the new list", lambda: (office.folder(1) / "node-files.manifest").read_text() == text_new, limit=240)
            RESULTS["new_list_reaches_other_pc_seconds"] = round(took, 1)
            say(f"pc-1 has the new list {took:.1f} s after it was signed (its supervisor asks a PC every 30 s)")
            check("both PCs still hold what they held (16 and the half) and nothing was set aside", len(office.held(0) or []) == 16 and sorted(office.held(1) or []) == share and not list(seed.glob("*.damaged")) and not list(office.folder(1).glob("*.damaged")))
            office.stop()

            # 6. a file changed with its own seal made to match
            print("6. file 5 changed by a byte, its time put back, its seal made again to match, verified.json removed", flush=True)
            flip_quietly(seed / name(5), sizes[5] // 2)
            changed = sha256(seed / name(5))
            (seed / (name(5) + ".sha256")).write_text(f"sha256 {changed} {sizes[5]}\n")
            (seed / "supervisor" / "verified.json").unlink()
            check("(the file is changed and its seal says what it is now)", changed != original[5])
            since = office.log_size(0)
            began = office.start(0, builder=config0["builder_key"])
            took, _ = office.until("the file is set aside", lambda: (seed / (name(5) + ".damaged")).exists() and len(office.held(0) or []) == 15, limit=300)
            say(f"pc-0 set file 5 aside {took:.1f} s after its start (it read all 16 files again) and holds 15")
            check("it said that the file is not what the signed list says", bool(office.said(0, f"{name(5)} is not the file the signed list says", since)), str(office.said(0, "not the file", since)[:2]))
            check("the file is set aside as .damaged with no seal and 5 is not among the held", not (seed / name(5)).exists() and not (seed / (name(5) + ".sha256")).exists() and 5 not in (office.held(0) or []))
            os.replace(seed / (name(5) + ".damaged"), seed / name(5))
            flip_quietly(seed / name(5), sizes[5] // 2)
            took, _ = office.until("the file mended is held again", office.holds_all(0), limit=300)
            say(f"pc-0 holds 16 again {took:.1f} s after the file was put back")
            check("the mended file is the original", sha256(seed / name(5)) == original[5])
            office.stop()

            # 7. a giver that is not the builder's
            print("7. a PC with no key holds tampered copies of files 5 and 13 with their own seals; a PC with no key and a PC with the key and the list ask it", flush=True)
            bad = (5, 13)
            for k in (2, 3, 4):
                shutil.rmtree(office.folder(k), ignore_errors=True)
                office.folder(k).mkdir()
            for f in bad:
                shutil.copy(seed / name(f), office.folder(2) / name(f))
                flip_quietly(office.folder(2) / name(f), sizes[f] // 2)
            poisoned = {f: sha256(office.folder(2) / name(f)) for f in bad}
            check("(pc-2's files 5 and 13 are not the originals)", all(poisoned[f] != original[f] for f in bad))
            shutil.copy(seed / "node-files.manifest", office.folder(3) / "node-files.manifest")
            since = {k: office.log_size(k) if (work / f"pc-{k}.log").exists() else 0 for k in (2, 3, 4)}
            # a ring of three deals the files in halves: whichever half a PC is to hold, one of the two tampered files is in it
            office.start(2, peers=[3, 4], door=False)
            started_3 = office.start(3, builder=builder, peers=[2, 4], door=True)
            office.start(4, peers=[2], door=False)
            took, _ = office.until("pc-4 (no key) takes a tampered file", lambda: any((office.folder(4) / name(f)).exists() and sha256(office.folder(4) / name(f)) == poisoned[f] for f in bad), limit=240)
            say(f"control: pc-4, with no builder's key, took a tampered file from pc-2 {took:.1f} s after its start: its seal and the copy checks are those of an accident, they do not say who built it")
            check("control: without a builder's key a tampered file is taken", True)
            try:
                office.until("pc-3 (the key and the list) refuses it", lambda: office.said(3, "not the file the signed list says", since[3]), limit=240)
                check("pc-3 refused a tampered file and said it is not the file the signed list says", True)
            except SystemExit as why:
                check("pc-3 refused a tampered file and said it is not the file the signed list says", False, str(why).splitlines()[0])
            time.sleep(3)
            check("pc-3 holds neither file (not under its name and not half-copied)", not [p.name for f in bad for p in office.folder(3).glob(f"node-{f:02d}*")], str([p.name for f in bad for p in office.folder(3).glob(f"node-{f:02d}*")]))
            check("pc-3 holds no file at all", not office.held(3), str(office.held(3)))
            # a PC whose file is refused is asked less and less often (the whole file moves at every try): 10 s, 20 s, 40 s ... for each giver and file
            time.sleep(100)
            tries = office.said(3, "not copied from", since[3])
            span = time.time() - started_3
            per_giver = {}
            for t in tries:
                giver = t.split("copied from ")[1].split(":")[1][:5]
                per_giver[giver] = per_giver.get(giver, 0) + 1
            say(f"pc-3 was refused {len(tries)} times in {span:.0f} s since its start: {sorted(per_giver.values())} by each of {len(per_giver)} PCs (a try every 12.5 s from one giver, as before, would be about {int(span / 12.5)} each)")
            check("pc-3 asked each giver less and less often (fewer times than every 12.5 s) and said so", bool(per_giver) and max(per_giver.values()) < int(span / 12.5) and any("not asked again for" in t for t in tries), f"{per_giver} in {span:.0f} s")
            office.stop()

            print("   the builder's PC and pc-3 (which still asks pc-2 too)", flush=True)
            office.start(0, builder=builder)
            began = office.start(3, builder=builder, peers=[2, 0], door=False)
            office.start(2, peers=[3], door=False)
            took, _ = office.until("pc-3 holds an original of file 5 or 13", lambda: any((office.folder(3) / name(f)).exists() and sha256(office.folder(3) / name(f)) == original[f] for f in bad), limit=300)
            say(f"pc-3 holds an original file {took:.1f} s after its start; no tampered file is among what it holds")
            time.sleep(8)
            present = sorted(p.name for p in office.folder(3).glob("node-??-of-16.bundle"))
            check(f"every node file pc-3 holds is the original ({len(present)} files)", all(sha256(office.folder(3) / n) == original[int(n[5:7])] for n in present))
            office.stop()

            # 8. a list that is not the builder's
            print("8. a list signed by another builder, and one changed after signing, put on pc-3 (the builder's PC being the other)", flush=True)
            home_x, link = work / "home-x", work / "foreign-files"
            link.mkdir()
            for f in range(16):
                try:
                    os.link(seed / name(f), link / name(f))
                except OSError:
                    shutil.copy(seed / name(f), link / name(f))
            code, out = setup("new-ring", "--home", home_x, "--files", link, "--out", work / "join-x.json")
            check("another builder made a ring of its own", code == 0)
            code, out = setup("sign", "--home", home_x, "--files", link)
            check("and signed the list of the same 16 files", code == 0, out[-200:])
            foreign = (link / "node-files.manifest").read_text()
            good = (seed / "node-files.manifest").read_text()
            lines = good.splitlines(keepends=True)
            first_digest = lines[2].split(" ")
            first_digest[2] = ("0" if first_digest[2][0] != "0" else "1") + first_digest[2][1:]
            edited = "".join(lines[:2] + [" ".join(first_digest)] + lines[3:])
            for what, text, word in (("signed by another builder", foreign, "signed by another builder"), ("changed after signing", edited, "the signature is not the builder's")):
                office.stop()
                (office.folder(3) / "node-files.manifest").write_text(text)
                since = office.log_size(3)
                office.start(0, builder=builder)
                office.start(3, builder=builder, peers=[0], door=False)
                took, _ = office.until(f"pc-3 says the list ({what}) is refused", lambda: office.said(3, word, since), limit=120)
                refusal = office.said(3, word, since)[0]
                check(f"the list ({what}) was refused and the line says why", "no file is held until a list signed by this ring's builder comes" in refusal or "is refused" in refusal, tidy(refusal))
                took, _ = office.until(f"pc-3 takes the builder's list", lambda: office.said(3, "took the signed list", since), limit=120)
                check(f"the builder's list was taken from the other PC {took:.1f} s later", (office.folder(3) / "node-files.manifest").read_text() == good)
                lines_said = [l for l in office.said(3, "", since) if word in l or "took the signed list" in l or "is what the signed list says" in l]
                first_refusal = next(i for i, l in enumerate(lines_said) if word in l)
                first_taken = next(i for i, l in enumerate(lines_said) if "took the signed list" in l)
                check("the refusal came before the taking, and nothing was said to be what a list says in between", first_refusal < first_taken and not any("is what the signed list says" in l for l in lines_said[first_refusal:first_taken]), tidy(str(lines_said[:4])))

            # 9. a ring that already has seals is given a builder's key
            print("9. files 0, 1 and 2 sealed by a supervisor with no builder's key (file 1 tampered before it was first seen), then the builder's key and its list", flush=True)
            office.stop()
            shutil.rmtree(office.folder(5), ignore_errors=True)
            office.folder(5).mkdir()
            for f in (0, 1, 2):
                shutil.copy(seed / name(f), office.folder(5) / name(f))
            flip_quietly(office.folder(5) / name(1), sizes[1] // 2)
            office.start(5, door=True, peers=[])
            office.until("pc-5 holds its three files by their seals", lambda: sorted(office.held(5) or []) == [0, 1, 2], limit=120)
            check("with no key the tampered file was sealed as it was and held (trust on first use)", True)
            office.stop()
            shutil.copy(seed / "node-files.manifest", office.folder(5) / "node-files.manifest")
            since = office.log_size(5)
            office.start(5, builder=builder, door=True, peers=[])
            took, _ = office.until("pc-5 sets file 1 aside", lambda: (office.folder(5) / (name(1) + ".damaged")).exists() and sorted(office.held(5) or []) == [0, 2], limit=120)
            say(f"pc-5 set file 1 aside {took:.1f} s after its start, by what verified.json remembered of it")
            check("it said that file 1 is not what the signed list says", any(name(1) in l and "not the file the signed list says" in l for l in office.said(5, "", since)))
            check("files 0 and 2 are held and are the originals, file 1 is not held", sorted(office.held(5) or []) == [0, 2] and all(sha256(office.folder(5) / name(f)) == original[f] for f in (0, 2)))
        finally:
            office.stop()
    print(f"\nRESULTS {json.dumps(RESULTS)}", flush=True)
    print(f"{sum(CHECKS)} of {len(CHECKS)} checks passed", flush=True)
    if not all(CHECKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
