"""The interface and the coding agent's screen against the real supervisor on one PC: several `qwen-ring-supervisor`
processes over loopback, each with a folder of its own as if it were a PC (the first holds the 16 node files of a small
random checkpoint and is the one asked from), the rings they form, and `ring_chat.py` on the first one's address. What
the rings write means nothing, and nothing is measured.

    python small_standin.py STANDIN_DIR --sixteen
    python check_supervisor.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR MODEL_FOLDER --pi PI_FOLDER
                               [--port 47640] [--node-ports 34000] [--work FOLDER]

The supervisors keep the PC's key in a file of the work folder (`--local-key-file`) and take no line without it; the
interface offers it to them and asks its callers for the account's own key (made if there is none), which pi's launcher
sends. Checked: the interface finds the supervisor by itself and shows its ring and PCs; after a PC is lost while nothing was
asked, and after the ring grew again, the next request is answered at the first try; a PC lost while the ring writes is
said to the caller and the request after it waits for the next ring; where no ring can be formed a request is told so.
It takes several GB under --work (the system's temporary folder unless given) and several minutes, two of them waiting
for that last refusal.
"""

import argparse
import contextlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import local_key
import ring_chat
from check_real_ring import CHECKS, check
from check_screen import DIRECT, SESSION, SHORT, ask, completion, pi_on, status
from conversation import Conversation
from pi_driver import Screen, answering, messages
from qwen_format import QwenFormat
from ring_chat import PROBE_EVERY, Interface
from ring_link import RingLink, RingProbe, loopback
from talk_saves import TalkSaves, fingerprint
from win_terminal import ESCAPE

PCS = 4
# shorter than the supervisor's own, which are for a network
TIMING = "settle=2,adopt=60,idle=5,steady=20,roster=3,away=15"
WAIT = 300


class Office:
    """The supervisors, each a PC with its folder."""

    def __init__(self, a, work):
        self.a, self.work, self.running = a, work, {}
        suffix = pathlib.Path(a.supervisor).suffix
        # under names of their own, so that what is left of this check can be told apart
        self.supervisor = shutil.copy(a.supervisor, work / ("supervisor-check" + suffix))
        self.node = shutil.copy(a.node, work / ("node-check" + suffix))
        self.address = f"127.0.0.1:{a.port + 90}"
        # the PC's key, as the supervisors keep it by default, but in the folder of this check: where people ask takes
        # nothing without it (the interface below offers it, as it does for a ring of its own PC)
        self.key_file = work / "local-key"
        self.key = local_key.load(self.key_file)
        self.probe = RingProbe(loopback(self.address), key=self.key)

    def folder(self, k):
        return self.work / f"pc-{k}"

    def start(self, k):
        folder = self.folder(k)
        folder.mkdir(parents=True, exist_ok=True)
        command = [self.supervisor, "--files", str(folder), "--port", str(self.a.port + k), "--name", f"pc-{k}", "--node", self.node,
                   "--base-port", str(self.a.node_ports), "--timing", TIMING,
                   "--local-key-file", str(self.key_file)]
        command += ["--peer", f"127.0.0.1:{self.a.port}"] if k else ["--converse", self.address]
        # no --state-dir: the supervisor gives its node the folder of its own (supervisor/saves)
        command += ["--", "--no-placement", "--busy-poll", "0"]
        log = open(self.work / f"pc-{k}.log", "a")
        self.running[k] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log)

    def lose(self, k):
        """The PC is gone: its supervisor is ended, and its node with it."""
        process, log = self.running.pop(k)
        process.kill()
        process.wait()
        log.close()

    def stop(self):
        for k in list(self.running):
            self.lose(k)
        self.probe.close()

    def told(self):
        """The supervisor's status, asked directly: the interface does not look."""
        return self.probe.ask()[3]

    def wait(self, what, good, limit=WAIT):
        began, last = time.time(), None
        while time.time() - began < limit:
            last = self.told()
            if last is not None and good(last):
                print(f"      {what}", flush=True)
                return last
            time.sleep(0.5)
        for k in range(PCS):
            log = self.work / f"pc-{k}.log"
            print(f"--- pc-{k}\n" + "\n".join(log.read_text(errors="replace").splitlines()[-10:]), file=sys.stderr)
        raise SystemExit(f"{what}: not within {limit} s\n{json.dumps(last, indent=1)}")

    def stands(self, nodes, without=()):
        def good(told):
            heard = {pc["name"] for pc in told["pcs"] if pc["heard"]}
            return told["ring"]["state"] == "complete" and told["ring"]["nodes"] == nodes and not heard & {f"pc-{k}" for k in without}
        return self.wait(f"a ring of {nodes} stands" + (f" without {', '.join(f'pc-{k}' for k in without)}" if without else ""), good)

    def copied(self):
        """The node files the supervisors have copied from one another, as their lines say."""
        logs = (self.work / f"pc-{k}.log" for k in range(PCS))
        return sum(" copied node-" in line for log in logs for line in log.read_text(errors="replace").splitlines())

    def at_place(self, place):
        return next(int(pc["name"].split("-")[1]) for pc in self.told()["pcs"] if pc["place"] == place)


def streamed(interface, content, most=16):
    """A streamed request: the lines of the answer."""
    body = json.dumps({**completion(content, most), "stream": True}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{interface.server_address[1]}/v1/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {interface.key}"})
    with DIRECT.open(request, timeout=1200) as answer:
        return answer.read().decode().splitlines()


def shown(pi):
    return messages(pi.command("/ring", answering(), seconds=120))


def part(text, start, count=6):
    lines = text.splitlines()
    at = next((n for n, line in enumerate(lines) if line.startswith(start)), 0)
    return "\n".join("      | " + line for line in lines[at: at + count])


def checks(a, office, interface, pi, folder):
    def totals():
        return status(interface)["totals"]

    def faults():
        return status(interface)["faults"]["count"]

    told = status(interface)
    names = sorted(pc["name"] for pc in (told["supervisor"] or {}).get("pcs", []))
    check("the interface finds the supervisor by itself and shows its ring and PCs",
          told["ring"]["state"] == "ready" and told["supervisor"]["ring"]["nodes"] == 4 and names == [f"pc-{k}" for k in range(PCS)], f"{told['ring']}")
    pi.turn("Hello", seconds=600)
    pi.turn("And again", seconds=600)
    last = status(interface)["last"]
    check("two turns of pi, the second reading only what is new", totals()["failed"] == 0 and last["reused"] > last["read"],
          f"reused {last['reused']} of {last['prompt']}")
    text = shown(pi)
    check("/ring shows the ring and the PCs", "of 4 nodes" in text and "4 heard of 4" in text, "")
    print(part(text, "Ring        ", 1) + "\n" + part(text, "PCs ", 5), flush=True)
    # what the nodes say of themselves (every 5 s: memory, messages sent again, drafts), through the supervisor and the interface to the screen
    began = time.time()
    while time.time() - began < 40:
        said = [pc["stats"] for pc in status(interface)["supervisor"]["pcs"] if pc["place"] is not None and pc.get("stats")]
        if len(said) == PCS:
            break
        time.sleep(1)
    text = shown(pi)
    check("every node of the ring says its memory and its links, and the screen shows them",
          len(said) == PCS and all(s["memory_mb"] > 0 and s["links_sent"] > 0 for s in said) and f"{PCS} of {PCS} have said their state" in text and "memory " in text and "drafts: " in text,
          f"{said}\n{part(text, 'Nodes', 4)}")
    print(part(text, "Nodes", 4), flush=True)
    if os.name == "nt":
        screen = Screen(a.pi, f"http://127.0.0.1:{interface.server_address[1]}/v1", folder, sessions=SESSION, launcher=SHORT)
        try:
            screen.open()
            screen.wait("4 heard of 4")
            print("\n".join("      # " + line for line in screen.shown().splitlines() if line.strip()), flush=True)
            screen.type(ESCAPE)
            screen.gone("Ring - administration")
        finally:
            screen.close()
    held = len(interface.talk.held)
    code, answer = ask(interface, "/ring/admin", {"action": "save"})
    saved = {k: list(office.folder(k).glob("supervisor/saves/*.talk")) for k in range(PCS)}
    written = [k for k in range(PCS) if saved[k]]
    check("saved now, a file on every PC of the ring, in the folder the supervisor gave its node", code == 200 and written == list(range(PCS)), f"{answer}; files on {written}")
    # sealed on disk (the unit tests of the cipher say what that keeps out): every file begins as a sealed one does
    sealed = all(path.read_bytes()[:8] == b"MSAVE1\0\0" for files in saved.values() for path in files)
    check("every saved file is sealed (it begins MSAVE1)", sealed, f"{ {k: [p.name for p in f] for k, f in saved.items()} }")

    # a PC lost while nothing is asked, and nobody looking
    gone = office.at_place(3)
    before, failed = faults(), totals()["failed"]
    office.lose(gone)
    office.stands(2, without=[gone])
    pi.turn("After the loss", seconds=600)
    told = status(interface)
    check("after a PC was lost with nothing asked, the next request is answered at the first try",
          told["totals"]["failed"] == failed and told["faults"]["count"] == before + 1,
          f"failed {told['totals']['failed']}; {[f['words'] for f in told['faults']['latest']][-1:]}")
    check("it read from the beginning: a ring of 2 has nothing of a ring of 4", told["last"]["reused"] == 0 and held > 0,
          f"reused {told['last']['reused']}; taken back {told['totals']['taken_back']}")

    # a PC lost while the ring writes
    partner = office.at_place(1)
    answers = {}
    writing = threading.Thread(target=lambda: answers.setdefault("long", ask(interface, "/v1/chat/completions", completion("Write on.", 4000))), daemon=True)
    writing.start()
    deadline = time.time() + WAIT
    while writing.is_alive() and time.time() < deadline:
        now = status(interface)["now"]
        if now and now["written"] >= 5:
            break
        time.sleep(0.05)
    copied = office.copied()
    office.lose(partner)
    writing.join(WAIT)
    code, body = answers.get("long", (None, None))
    check("a PC lost while the ring writes: the caller is told", code == 502 and "the ring ended before the answer was complete" in body["error"]["message"],
          f"HTTP {code}; {body}"[:300])
    check("and nothing is believed held", interface.talk.held is None)
    failed = totals()["failed"]
    lines, meanwhile = [], []
    asking = threading.Thread(target=lambda: lines.extend(streamed(interface, "Are you there?")), daemon=True)
    asking.start()
    while asking.is_alive():
        meanwhile.append(status(interface)["ring"]["state"])
        time.sleep(0.3)
    check("the request after it waits for the next ring and is answered", lines[-2:] == ["data: [DONE]", ""] and totals()["failed"] == failed,
          f"states seen meanwhile: {sorted(set(meanwhile))}; lines that kept the stream: {sum(l.startswith(': the ring') for l in lines)}")
    print(f"      node files copied between the loss and that answer (both PCs of a pair were gone): {office.copied() - copied}", flush=True)

    # the ring grows again while nothing is asked, and nobody looking
    before, failed = faults(), totals()["failed"]
    office.start(gone)
    office.start(partner)
    office.stands(4)
    pi.turn("All back", seconds=600)
    told = status(interface)
    check("after the ring grew again with nothing asked, the next request is answered at the first try",
          told["totals"]["failed"] == failed and told["faults"]["count"] == before + 1,
          f"failed {told['totals']['failed']} (were {failed}), failures counted {told['faults']['count']} (were {before}); "
          f"reused {told['last']['reused']} of {told['last']['prompt']}, taken back {told['totals']['taken_back']}")

    # no ring can be formed
    for k in range(1, PCS):
        office.lose(k)
    office.wait("no ring stands: the first PC is alone", lambda t: t["ring"]["state"] == "none")
    time.sleep(PROBE_EVERY + 0.5)
    text = shown(pi)
    check("/ring says there is no ring, and why", "Ring        there is none" in text, "")
    print(part(text, "Ring        ", 2) + "\n" + part(text, "PCs ", 5), flush=True)
    lines = streamed(interface, "Anybody?")
    said = next((l for l in lines if '"error"' in l), "")
    check("a request is told there is none, its stream kept while it waits", "there is no ring to ask" in said and any(l.startswith(": the ring") for l in lines),
          said[:200])
    for k in range(1, PCS):
        office.start(k)
    office.stands(4)
    failed = totals()["failed"]
    pi.turn("Once more", seconds=600)
    check("and with the PCs back a request is answered", totals()["failed"] == failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("node")
    parser.add_argument("supervisor")
    parser.add_argument("bundle")
    parser.add_argument("standin", help="of small_standin.py --sixteen")
    parser.add_argument("model", help="folder with tokenizer.json and chat_template.jinja")
    parser.add_argument("--pi", required=True, help="where pi is installed")
    parser.add_argument("--port", type=int, default=47640, help="the supervisors' ports (default %(default)s; the address asked is 90 above)")
    parser.add_argument("--node-ports", type=int, default=34000)
    parser.add_argument("--work", help="where the PCs' folders go")
    a = parser.parse_args()
    fmt = QwenFormat(a.model)
    ring_chat.log = lambda text: None
    # so that a wait of seconds shows in the stream
    ring_chat.QUIET = 1.0
    with tempfile.TemporaryDirectory(dir=a.work, ignore_cleanup_errors=True) as where:
        work = pathlib.Path(where)
        folder = work / "project"
        folder.mkdir()
        office = Office(a, work)
        saves = TalkSaves(work / "talks", fingerprint(a.model))
        try:
            office.folder(0).mkdir()
            subprocess.run([a.bundle, a.standin, str(office.folder(0)), "--nodes", "16"], check=True, capture_output=True)
            for k in range(PCS):
                office.start(k)
            office.stands(4)
            talk = Conversation(RingLink(office.address, key=office.key), fmt, saves=saves, save_every=10**9, worth=64, log=lambda text: print(f"      > {text}", flush=True))
            # the callers' key is this account's own, which pi's launcher reads and sends by itself
            interface = Interface("127.0.0.1:0", talk, key=local_key.load())
            threading.Thread(target=interface.serve_forever, daemon=True).start()
            try:
                with pi_on(a.pi, interface, folder) as pi:
                    checks(a, office, interface, pi, folder)
            finally:
                interface.shutdown()
                interface.server_close()
                talk.ring.close()
        finally:
            office.stop()
            saves.close()
            # the nodes end with their supervisors
            time.sleep(3)
            if os.name == "nt":
                listed = subprocess.run(["tasklist", "/FI", "IMAGENAME eq node-check.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
                with contextlib.suppress(Exception):
                    check("no node is left behind", "node-check.exe" not in listed)
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
