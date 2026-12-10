"""A PC that only asks (a guest), against the real supervisor on one PC: five `qwen-ring-supervisor` processes over loopback, each with a
folder of its own as if it were a PC. The first holds the 16 node files of a small random checkpoint; pc-0 to pc-3 form a ring of four real
nodes; pc-4 is a guest (`--guest`): it holds nothing and takes no place, and the interface is started on ITS address, so every line of every
conversation goes through its supervisor to the supervisor of the first node's PC, sealed with the ring's secret. pc-0 and pc-3 are asked from
too, so that conversations of other PCs are on the same ring. What the ring writes means nothing, and nothing is measured.

    python small_standin.py STANDIN_DIR --sixteen
    python check_guest.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR MODEL_FOLDER [--port 47740] [--node-ports 34400] [--work FOLDER]

Checked: the ring of four forms with the guest among the PCs and holding nothing; the guest's own status says it is a guest and forwards; two
requests asked through the guest are answered whole and its continuations read only what is new; requests asked at once from the guest's
interface and from the first node's own are all answered (the numbers of conversations of the PCs do not meet); a PC that leaves the ring
at its door (`{"supervisor": "leave"}`) ends the ring of four, and a ring of two forms without it and answers through the guest; the guest
asked to join (`{"supervisor": "join"}`) is refused or taken in, and what it answers is said. It takes several GB under --work and some minutes.
"""

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import local_key
import ring_chat
from check_real_ring import CHECKS
from check_real_ring import check as record
from check_screen import ask, completion, status
from check_supervisor import TIMING, WAIT, Office
from qwen_format import QwenFormat
from ring_chat import Interface
from ring_link import RingLink, RingProbe, RingRefused, loopback
from slots import Pool
from talk_saves import TalkSaves, fingerprint

PCS = 5
GUEST = 4
ASKS = {0: 90, 3: 92, GUEST: 91}


def check(what, good, detail=""):
    """What was seen is told only when it is not as it should be."""
    record(what, good, "" if good else detail)


class GuestOffice(Office):
    """pc-0 to pc-3 are PCs of the ring, pc-4 a guest; each one that is asked from has an address of its own."""

    def __init__(self, a, work):
        super().__init__(a, work)
        # a PC's key is its own: the guest's is not the others'
        self.keys = {k: local_key.load(work / f"local-key-{k}") for k in ASKS}
        self.addresses = {k: f"127.0.0.1:{a.port + n}" for k, n in ASKS.items()}
        self.probes = {k: RingProbe(loopback(self.addresses[k]), key=self.keys[k]) for k in ASKS}

    def start(self, k):
        folder = self.folder(k)
        folder.mkdir(parents=True, exist_ok=True)
        command = [self.supervisor, "--files", str(folder), "--port", str(self.a.port + k), "--name", f"pc-{k}", "--node", self.node,
                   "--base-port", str(self.a.node_ports), "--timing", TIMING,
                   "--local-key-file", str(self.work / f"local-key-{k}" if k in ASKS else self.key_file)]
        if k:
            command += ["--peer", f"127.0.0.1:{self.a.port}"]
        if k in ASKS:
            command += ["--converse", self.addresses[k]]
        if k == GUEST:
            command += ["--guest"]
        command += ["--", "--no-placement", "--busy-poll", "0"]
        log = open(self.work / f"pc-{k}.log", "a")
        self.running[k] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log)

    def told_by(self, k):
        return self.probes[k].ask()[3]

    def told(self):
        """The first PC's status (this PC's key, not the check's)."""
        return self.told_by(0)

    def stop(self):
        super().stop()
        for probe in self.probes.values():
            probe.close()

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

    def door(self, k, word):
        """What the supervisor of pc-k answers to `{"supervisor": word}` at its door (its words, if it refuses)."""
        link = RingLink(self.addresses[k], key=self.keys[k])
        try:
            return link.supervisor(word)
        except RingRefused as why:
            return {"refused": str(why)}
        finally:
            link.close()


def at_once(interfaces, requests):
    """Every request asked at the same moment, each on its own thread, to the interface it is given with: the answers in order."""
    answers = [None] * len(requests)

    def one(k, interface, body):
        answers[k] = ask(interface, "/v1/chat/completions", body)

    threads = [threading.Thread(target=one, args=(k, interface, body), daemon=True) for k, (interface, body) in enumerate(zip(interfaces, requests))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)
    return answers


def whole(answers, tokens=16):
    return all(a and a[0] == 200 and a[1]["usage"]["completion_tokens"] == tokens for a in answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("node", "supervisor", "bundle", "standin", "model"):
        parser.add_argument(name)
    parser.add_argument("--port", type=int, default=47740)
    parser.add_argument("--node-ports", type=int, default=34400)
    parser.add_argument("--work")
    a = parser.parse_args()
    fmt = QwenFormat(a.model)
    ring_chat.log = lambda text: None
    ring_chat.QUIET = 1.0
    with tempfile.TemporaryDirectory(dir=a.work, ignore_cleanup_errors=True) as where:
        work = pathlib.Path(where)
        office = GuestOffice(a, work)
        saves = TalkSaves(work / "talks", fingerprint(a.model))
        pools, interfaces = {}, {}
        try:
            office.folder(0).mkdir()
            subprocess.run([a.bundle, a.standin, str(office.folder(0)), "--nodes", "16"], check=True, capture_output=True)
            for k in range(PCS):
                office.start(k)
            told = office.wait("a ring of four stands", lambda t: t["ring"]["state"] == "complete" and t["ring"]["nodes"] == 4)
            pcs = {pc["name"]: pc for pc in told["pcs"]}
            guest = pcs.get(f"pc-{GUEST}") or {}
            check("the guest is among the PCs, a guest, and holds no node files and has no place",
                  bool(guest) and guest.get("guest") is True and not guest.get("held") and guest.get("place") is None, json.dumps(guest))
            check("the ring's places are taken by the four others only", sorted(pc["name"] for pc in told["pcs"] if pc.get("place") is not None) == [f"pc-{k}" for k in range(4)],
                  json.dumps([pc["name"] for pc in told["pcs"] if pc.get("place") is not None]))
            own = office.told_by(GUEST)
            check("the guest's own status says: guest, forwards, a block of conversations", own is not None and own.get("guest") is True and own.get("forwards") is True
                  and own.get("conversations", {}).get("count") == 8, json.dumps(own)[:300])

            for k in (0, GUEST):
                pools[k] = Pool.open(office.addresses[k], office.keys[k], fmt, 2, saves=saves, save_every=10**9, worth=64, log=lambda text: print(f"      > {text}", flush=True))
                interfaces[k] = Interface("127.0.0.1:0", pools[k], key=f"guest-check-key-{k}")
                threading.Thread(target=interfaces[k].serve_forever, daemon=True).start()
            through = interfaces[GUEST]
            told = status(through)
            check("the interface on the guest finds the ring (ready) with its 2 conversations", told["ring"]["state"] == "ready" and told["interface"]["slots"] == 2, f"{told['ring']} {told.get('interface')}")

            first = [completion(f"Through the guest, number {k}.", 16) for k in range(2)]
            answers = at_once([through, through], first)
            check("two requests through the guest are answered whole", whole(answers), str(answers)[:400])
            second = []
            for k, answer in enumerate(answers):
                if answer and answer[0] == 200:
                    said = answer[1]["choices"][0]["message"]["content"]
                    second.append({"model": "ring", "max_tokens": 16, "messages": first[k]["messages"] + [{"role": "assistant", "content": said}, {"role": "user", "content": "And then?"}]})
            answers2 = at_once([through] * len(second), second)
            used = [(a2[1]["usage"]["prompt_tokens_details"]["cached_tokens"], a2[1]["usage"]["prompt_tokens"]) for a2 in answers2 if a2 and a2[0] == 200]
            check("the continuations through the guest read only what is new (each in its own conversation)", len(used) == 2 and all(0 < cached < prompt for cached, prompt in used), str(used))
            print(f"      cached / prompt tokens of the continuations: {used}", flush=True)

            direct = interfaces[0]
            mixed = at_once([through, direct, through, direct], [completion(f"At once from two PCs, number {k}.", 16) for k in range(4)])
            check("four requests at once, two through the guest and two from the first node's PC, are all answered whole", whole(mixed), str([m and m[0] for m in mixed]))
            check("none failed on either interface", status(through)["totals"]["failed"] == 0 and status(direct)["totals"]["failed"] == 0,
                  f"{status(through)['totals']} {status(direct)['totals']}")
            # what the hop costs: one short request (a fresh text each, so each reads its prompt), asked in turn from the guest and from the first node's PC. A random checkpoint, no network but this PC's loopback: only the
            # supervisors' work added by the hop (sealing, passing on) shows, and nothing of a real network's time
            node_zero = next((pc["name"] for pc in office.told()["pcs"] if pc.get("place") == 0), "?")
            times, good = {"guest": [], "direct": []}, True
            for k in range(12):
                for name in (("guest", "direct") if k % 2 == 0 else ("direct", "guest")):
                    began = time.perf_counter()
                    answer = ask(through if name == "guest" else direct, "/v1/chat/completions", completion(f"Timing, request {k} from the {name}: tell me about the number {k * 13}.", 16))
                    times[name].append(time.perf_counter() - began)
                    good = good and whole([answer])
            check("24 requests timed in turn, 12 from the guest and 12 from the first node's PC, were all answered whole", good)
            summary = {name: (statistics.median(v) * 1000, min(v) * 1000, max(v) * 1000) for name, v in times.items()}
            print(f"      timing (a random checkpoint, loopback; node 0 on {node_zero}; milliseconds, median / least / most): through the guest "
                  f"{summary['guest'][0]:.0f} / {summary['guest'][1]:.0f} / {summary['guest'][2]:.0f}, from the first node's PC {summary['direct'][0]:.0f} / {summary['direct'][1]:.0f} / {summary['direct'][2]:.0f}", flush=True)

            block = {k: office.told_by(k)["conversations"] for k in (0, GUEST)}
            numbers = {k: [s.ring.number for s in pools[k].slots] for k in (0, GUEST)}
            inside = all(block[k]["first"] <= n < block[k]["first"] + block[k]["count"] for k in numbers for n in numbers[k])
            check("the two interfaces ask with conversation numbers of their own PC's block, and no number is on both", inside and not set(numbers[0]) & set(numbers[GUEST]),
                  f"{block} {numbers}")
            print(f"      numbers: first node's PC {numbers[0]}, the guest {numbers[GUEST]}", flush=True)

            # a PC that goes: the ring of four ends and one of two forms without it
            word = office.door(3, "leave")
            check("pc-3 leaving the ring at its door is told it changed (it is a guest now)", word.get("guest") is True and word.get("changed") is True, json.dumps(word))
            told = office.wait("a ring of two stands without pc-3", lambda t: t["ring"]["state"] == "complete" and t["ring"]["nodes"] == 2
                               and not any(pc["name"] == "pc-3" and pc.get("place") is not None for pc in t["pcs"]))
            tries, answer = 0, None
            while tries < 5:
                tries += 1
                answer = at_once([through], [completion("After a PC left.", 16)])[0]
                if whole([answer]):
                    break
                time.sleep(1)
            check("a request through the guest is answered whole after the ring changed", whole([answer]), str(answer)[:400])
            print(f"      answered at try {tries}", flush=True)
            check("and the interface on the guest shows the new ring as ready", status(through)["ring"]["state"] == "ready", json.dumps(status(through)["ring"]))

            # the guest asked to join: refused (the disk) or taken in; what it says is said
            word = office.door(GUEST, "join")
            print(f"      the guest asked to join: {json.dumps(word)[:300]}", flush=True)
            check("the guest's answer to join is the supervisor's own (taken in, or refused with its words)", word.get("guest") is False or "refused" in word, json.dumps(word))
        finally:
            for interface in interfaces.values():
                interface.shutdown()
                interface.server_close()
            for pool in pools.values():
                pool.close()
            office.stop()
            saves.close()
            time.sleep(3)
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
