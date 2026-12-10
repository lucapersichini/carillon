"""Several requests at once (`ring_chat.py --slots N`) against the real supervisor on one PC: four `qwen-ring-supervisor` processes over loopback, each with a folder of its own as if it were a PC (the first holds the 16 node
files of a small random checkpoint and is the one asked from), the ring they form with four real nodes, and the interface with N conversations on the first one's address. What the ring writes means nothing, and nothing is
measured.

    python small_standin.py STANDIN_DIR --sixteen          (or any stand-in of 16 nodes: `qwen36-standin.py`)
    python check_supervisor_slots.py NODE_PROGRAM SUPERVISOR_PROGRAM BUNDLE_PROGRAM STANDIN_DIR MODEL_FOLDER [--slots 4] [--port 47640] [--node-ports 34000] [--work FOLDER]

Checked: the status shows the conversations; N requests at once are all answered whole and more than one is seen at work at the same time; each continues in its own conversation and reads only what is new; a PC lost while two requests
are written is said to both of them and to nothing else, and N requests at once after the ring is formed again are all answered. It takes several GB under --work and a few minutes.
"""

import argparse
import pathlib
import subprocess
import tempfile
import threading
import time

import ring_chat
from check_real_ring import CHECKS
from check_real_ring import check as record
from check_screen import ask, completion, status
from check_supervisor import WAIT, Office
from qwen_format import QwenFormat
from ring_chat import Interface
from slots import Pool
from talk_saves import TalkSaves, fingerprint

PCS = 4


def check(what, good, detail=""):
    """What was seen is told only when it is not as it should be."""
    record(what, good, "" if good else detail)


def at_once(interface, requests):
    """Every request asked at the same moment, each on its own thread: the answers (HTTP status, body) in order, and the most requests seen at work together meanwhile."""
    answers, most = [None] * len(requests), 0

    def one(k, body):
        answers[k] = ask(interface, "/v1/chat/completions", body)

    threads = [threading.Thread(target=one, args=(k, body), daemon=True) for k, body in enumerate(requests)]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        most = max(most, len(status(interface).get("working") or []))
        time.sleep(0.05)
    return answers, most


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("node", "supervisor", "bundle", "standin", "model"):
        parser.add_argument(name)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--port", type=int, default=47640)
    parser.add_argument("--node-ports", type=int, default=34000)
    parser.add_argument("--work")
    a = parser.parse_args()
    fmt = QwenFormat(a.model)
    ring_chat.log = lambda text: None
    ring_chat.QUIET = 1.0
    n = a.slots
    with tempfile.TemporaryDirectory(dir=a.work, ignore_cleanup_errors=True) as where:
        work = pathlib.Path(where)
        office = Office(a, work)
        saves = TalkSaves(work / "talks", fingerprint(a.model))
        pool = None
        try:
            office.folder(0).mkdir()
            subprocess.run([a.bundle, a.standin, str(office.folder(0)), "--nodes", "16"], check=True, capture_output=True)
            for k in range(PCS):
                office.start(k)
            office.stands(PCS)
            pool = Pool.open(office.address, office.key, fmt, n, saves=saves, save_every=10**9, worth=64, log=lambda text: print(f"      > {text}", flush=True))
            interface = Interface("127.0.0.1:0", pool, key="slots-check-key")
            threading.Thread(target=interface.serve_forever, daemon=True).start()
            try:
                told = status(interface)
                check(f"the interface has {n} conversations and finds the supervisor's ring", told["ring"]["state"] == "ready" and told["interface"]["slots"] == n and len(told["slots"]) == n, f"{told['ring']} {told.get('interface')}")

                first = [completion(f"Question number {k}: tell me about the number {k * 7}.", 16) for k in range(n)]
                answers, most = at_once(interface, first)
                codes = [code for code, _ in answers]
                check(f"{n} requests at once are all answered whole", all(code == 200 and body["usage"]["completion_tokens"] == 16 for code, body in answers), f"{codes} {[body for _, body in answers][:2]}"[:400])
                check("more than one was seen at work at the same time", most >= 2, f"most at work together: {most}")
                check("none failed", status(interface)["totals"]["failed"] == 0)
                held = [slot["held"] for slot in status(interface)["slots"]]
                check(f"each conversation holds its own request ({n} of {n} hold something)", all(h for h in held), str(held))

                second = []
                for k, (_, body) in enumerate(answers):
                    said = body["choices"][0]["message"]["content"]
                    second.append({"model": "ring", "max_tokens": 16, "messages": first[k]["messages"] + [{"role": "assistant", "content": said}, {"role": "user", "content": "And then?"}]})
                answers2, most2 = at_once(interface, second)
                used = [(body["usage"]["prompt_tokens_details"]["cached_tokens"], body["usage"]["prompt_tokens"]) for code, body in answers2 if code == 200]
                check(f"{n} continuations at once are answered, each in its own conversation, reading only what is new", len(used) == n and all(0 < cached < prompt for cached, prompt in used), str(used))
                print(f"      cached / prompt tokens of the continuations: {used}; most at work together {most2}", flush=True)

                # a PC lost while two requests are written
                before = status(interface)["totals"]["failed"]
                long = [completion("Write on and on.", 4000), completion("Write on, a different text.", 4000)]
                results = {}
                writers = [threading.Thread(target=lambda k=k, body=body: results.__setitem__(k, ask(interface, "/v1/chat/completions", body)), daemon=True) for k, body in enumerate(long)]
                for writer in writers:
                    writer.start()
                deadline = time.time() + WAIT
                while time.time() < deadline:
                    working = status(interface).get("working") or []
                    if len(working) == 2 and all(w["written"] >= 5 for w in working):
                        break
                    time.sleep(0.05)
                else:
                    check("two requests were being written when the PC was lost", False, str(status(interface).get("working")))
                gone = office.at_place(3)
                office.lose(gone)
                for writer in writers:
                    writer.join(WAIT)
                told = [results.get(k) for k in range(2)]
                check("a PC lost while two requests are written: both callers are told", all(r and r[0] == 502 and "the ring ended before the answer was complete" in r[1]["error"]["message"] for r in told), str(told)[:400])
                check("and nothing else failed", status(interface)["totals"]["failed"] == before + 2, str(status(interface)["totals"]))
                office.stands(2, without=[gone])
                answers3, most3 = at_once(interface, [completion(f"After the loss, number {k}.", 16) for k in range(n)])
                check(f"{n} requests at once after the ring was formed again are all answered", all(code == 200 and body["usage"]["completion_tokens"] == 16 for code, body in answers3), str([code for code, _ in answers3]))
                final = status(interface)
                check("only the two that were being written failed", final["totals"]["failed"] == before + 2, str(final["totals"]))
                print(f"      most at work together after the loss: {most3}", flush=True)
            finally:
                interface.shutdown()
                interface.server_close()
        finally:
            if pool is not None:
                pool.close()
            office.stop()
            saves.close()
            time.sleep(3)
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
