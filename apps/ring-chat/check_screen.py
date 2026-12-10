"""The administration screen of the coding agent against the real node program on one PC: `/ring` in pi, the interface
and a ring of `qwen-ring-node` processes over loopback, with the small random checkpoint (what the ring writes means
nothing).

    python check_screen.py NODE_PROGRAM STANDIN_DIR MODEL_FOLDER --pi PI_FOLDER [--nodes 2] [--port 47400]
                           [--words 8000] [-- flags for every node]

On a first ring: the node program answers what is asked beside the conversation; the numbers of a request while it reads,
with a second one waiting and nothing offered or done meanwhile; saving now, starting the conversation again, and the
next request taking the save back from the nodes' disks; deleting the saves, the nodes' files too; and on Windows pi's
terminal screen once. On a second ring: what the screen says once a node has been ended. It measures no time.
"""

import argparse
import contextlib
import json
import os
import pathlib
import random
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

import ring_chat
from check_long_context import words
from check_real_ring import CHECKS, check
from conversation import Conversation
from pi_driver import Pi, Screen, answering, english, lists, messages
from qwen_format import QwenFormat
from real_ring import running
from ring_chat import PROBE_EVERY, Interface
from ring_link import RingLink
from talk_saves import TalkSaves, fingerprint
from win_terminal import ESCAPE

# straight to this PC, whatever proxy the PC has
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# pi asks for short answers (a random model rarely ends one by itself), and without thought
SESSION, SHORT = ("--no-session", "--thinking", "off"), ("--max-tokens", "24")


def ask(interface, path, body=None):
    """(HTTP status, answer) of the interface."""
    data = None if body is None else json.dumps(body).encode()
    # an interface that was given a key is asked with it, as its callers are
    headers = ({} if body is None else {"Content-Type": "application/json"}) | ({"Authorization": f"Bearer {interface.key}"} if interface.key else {})
    request = urllib.request.Request(f"http://127.0.0.1:{interface.server_address[1]}{path}", data, headers)
    try:
        with DIRECT.open(request, timeout=1000) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as refused:
        return refused.code, json.loads(refused.read())


def status(interface):
    return ask(interface, "/ring/status")[1]


def completion(content, most=16):
    return {"model": "ring", "messages": [{"role": "user", "content": content}], "max_tokens": most}


@contextlib.contextmanager
def interface_on(ring, fmt, saves, lines, silence=900):
    """The interface on the ring's first node, serving."""
    talk = Conversation(RingLink("%s:%d" % ring.address, silence=silence), fmt, saves=saves, save_every=10**9, worth=64, log=lines.append)
    interface = Interface("127.0.0.1:0", talk)
    threading.Thread(target=interface.serve_forever, daemon=True).start()
    try:
        yield interface
    finally:
        interface.shutdown()
        interface.server_close()
        talk.ring.close()


@contextlib.contextmanager
def pi_on(home, interface, folder):
    pi = Pi(home, f"http://127.0.0.1:{interface.server_address[1]}/v1", folder, sessions=SESSION, launcher=SHORT)
    try:
        yield pi
    finally:
        pi.close()


def files(work):
    """The nodes' saved conversations: name and size."""
    return {f.name: f.stat().st_size for f in sorted((work / "state").glob("*.talk"))}


def at_work(interface, pi, count):
    """A long request, a second one behind it, and what is said and offered meanwhile."""
    answers = {}

    def send(which, body):
        answers[which] = ask(interface, "/v1/chat/completions", body)

    long = threading.Thread(target=send, args=("long", completion(words(random.Random(3), count))), daemon=True)
    long.start()
    seen, deadline = [], time.time() + 600
    while long.is_alive() and time.time() < deadline:
        told = status(interface)
        if told["now"] and told["now"]["phase"] == "reading" and told["now"]["read"]:
            seen.append(told)
            break
        time.sleep(0.1)
    check("the numbers of a request while it reads", bool(seen) and seen[0]["ring"]["state"] == "busy", f"{seen[0]['now'] if seen else None}")
    second = threading.Thread(target=send, args=("second", completion("And a second one.")), daemon=True)
    second.start()
    shown = pi.command("/ring", answering())
    refused = ask(interface, "/ring/admin", {"action": "restart"})
    while long.is_alive() and time.time() < deadline:
        seen.append(status(interface))
        time.sleep(0.2)
    long.join(timeout=600)
    second.join(timeout=600)
    read = [t["now"]["read"] for t in seen if t["now"] and t["now"]["phase"] == "reading"]
    check("they move on while it reads", len(set(read)) > 1 and read == sorted(read), f"{len(set(read))} values up to {max(read, default=0)}")
    check("a second request is counted as waiting", any(t["waiting"] == 1 for t in seen))
    check("/ring shows it and offers nothing meanwhile", "reading:" in messages(shown) and lists(shown)[0]["options"] == ["Close", "Refresh"],
          messages(shown).splitlines()[2:5].__repr__())
    check("an action asked meanwhile is refused", refused == (409, {"ok": False, "why": "busy", "words": None}), f"{refused}")
    check("both requests are answered", [answers.get(k, (None,))[0] for k in ("long", "second")] == [200, 200])


def first_ring(a, fmt, extra, work):
    folder = work / "project"
    folder.mkdir()
    lines = []
    with running(a.program, a.standin, a.nodes, a.port, work, 0, extra) as ring:
        saves = TalkSaves(work / "talks", fingerprint(a.model))
        try:
            with interface_on(ring, fmt, saves, lines) as interface:
                told = status(interface)
                check("the node program answers what is asked beside the conversation", told["ring"]["state"] == "ready", f"{told['ring']}")
                check("before any request the interface does not say what the ring holds, and nothing is saved",
                      told["context_held"] is None and told["saves"]["recorded"] == 0)
                with pi_on(a.pi, interface, folder) as pi:
                    pi.turn("Hello", seconds=600)
                    held = len(interface.talk.held)
                    shown = pi.command("/ring", answering("save now", "Yes, save"))
                    text = messages(shown)
                    check("/ring shows the ring and the context", "Ring        answers" in text and f"Context     {english(held)} of" in text,
                          f"{held} tokens held")
                    check("saved now, after a question with No first",
                          lists(shown)[1]["options"] == ["No", "Yes, save"] and f"Done: {english(held)} tokens saved" in text)
                    written = files(work)
                    check("every node wrote its file", len(written) == a.nodes, f"{written}")
                    shown = pi.command("/ring", answering("restart the conversation", "Yes, restart"))
                    check("the conversation started again", f"the ring forgot {english(held)} tokens" in messages(shown)
                          and status(interface)["context_held"] == 0)
                    pi.turn("And again", seconds=600)
                    told = status(interface)
                    check("the next request takes the save back from the nodes' disks",
                          told["totals"]["taken_back"] == 1 and told["last"]["reused"] >= held - 1,
                          f"reused {told['last']['reused']} of {told['last']['prompt']}, taken back {told['totals']['taken_back']}")
                    at_work(interface, pi, a.words)
                    before, count = files(work), status(interface)["saves"]["recorded"]
                    shown = pi.command("/ring", answering("delete the saves", "Yes, delete"))
                    done = "Done: 1 save deleted." if count == 1 else f"Done: {count} saves deleted."
                    check("the saves deleted", count > 0 and done in messages(shown) and saves.recorded() == [],
                          f"{count} names; {[l for l in messages(shown).splitlines() if 'Cancellati' in l]}")
                    after = files(work)
                    check("each node's file of each name is written over with an empty conversation",
                          bool(before) and set(after) == set(before) and all(after[n] < before[n] for n in before), f"bytes {before} then {after}")
                    pi.turn("Once more", seconds=600)
                    told = status(interface)
                    check("and nothing is taken back afterwards", told["last"]["reused"] == 0 and told["totals"]["taken_back"] == 1,
                          f"reused {told['last']['reused']}")
                if os.name == "nt":
                    screen = Screen(a.pi, f"http://127.0.0.1:{interface.server_address[1]}/v1", folder, sessions=SESSION, launcher=SHORT)
                    try:
                        screen.open()
                        screen.wait("Ring        answers")
                        screen.wait("r restart the conversation")
                        screen.type("r")
                        screen.choose("Yes, restart")
                        screen.wait("Done: the ring forgot")
                        screen.type(ESCAPE)
                        screen.gone("Ring - administration")
                    finally:
                        screen.close()
                    check("in pi's terminal: the screen, a restart chosen with the keys, closed", status(interface)["context_held"] == 0)
        finally:
            saves.close()
    check("every node ends well", ring.ended_well)


def second_ring(a, fmt, extra, work):
    """A node ended under the interface's feet."""
    folder = work / "project"
    folder.mkdir(parents=True)
    lines = []
    with running(a.program, a.standin, a.nodes, a.port + 100, work, 0, extra) as ring:
        with interface_on(ring, fmt, None, lines, silence=60) as interface, pi_on(a.pi, interface, folder) as pi:
            pi.turn("Hello", seconds=600)
            ring.processes[-1].kill()
            ring.processes[-1].wait()
            time.sleep(PROBE_EVERY + 1)
            idle = status(interface)["ring"]
            print(f"      a node ended while the ring was idle: the state says {idle}", flush=True)
            code, _ = ask(interface, "/v1/chat/completions", completion("Are you there?"))
            time.sleep(PROBE_EVERY + 1)
            told = status(interface)
            check("a request after a node ended fails, and is counted as a fault", code >= 500 and told["faults"]["count"] >= 1,
                  f"HTTP {code}; {[f['words'] for f in told['faults']['latest']]}")
            check("the state then says the ring does not answer", told["ring"]["state"] in ("gone", "silent"), f"{told['ring']}")
            shown = pi.command("/ring", answering(), seconds=120)
            check("/ring says so, with the fault, and offers nothing",
                  "does NOT answer" in messages(shown) and "Faults      " in messages(shown) and lists(shown)[0]["options"] == ["Close", "Refresh"],
                  repr(messages(shown).splitlines()[2:4]))
            refused = ask(interface, "/ring/admin", {"action": "restart"})
            print(f"      a restart asked then: {refused}", flush=True)
        for process in ring.processes:
            if process.poll() is None:
                process.kill()
            process.wait()


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("standin")
    parser.add_argument("model")
    parser.add_argument("--pi", required=True, help="where pi is installed")
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--port", type=int, default=47400)
    parser.add_argument("--words", type=int, default=8000, help="the words of the long request watched while it reads (default %(default)s)")
    a = parser.parse_args(argv)
    fmt = QwenFormat(a.model)
    ring_chat.log = lambda text: None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        first_ring(a, fmt, extra, pathlib.Path(work))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        second_ring(a, fmt, extra, pathlib.Path(work))
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed on {a.nodes} nodes, flags {extra}")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
