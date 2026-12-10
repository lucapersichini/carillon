"""pi, the interface and the real node program on one PC, to the point where pi summarizes a conversation that has nearly
filled the context (pi does so above 245,760 tokens of 262,144). pi runs for real over its RPC lines; the conversation is
long messages of random words, answered by the stand-in checkpoint's random weights (what it writes means nothing).

    python check_pi_long.py NODE_PROGRAM STANDIN_DIR MODEL_FOLDER --pi PI_FOLDER [--nodes 4] [--port 47700]
                            [--message-tokens 12000] [--answer 128] [--context 262144] [--json FILE] [-- flags for every node]

What it shows: that pi and the interface keep their connection through the long reading that follows (pi gives up on a
stream silent for 300 s), how long the node takes to read pi's request for the summary and what that request is, and what
pi does with the answer. **A random model never ends a summary**: it writes until the answer's limit, and pi counts that as
a failed summary ("generation hit the token cap"). A summary that succeeds is tried in `test_pi.py` against the stand-in ring
with known texts. It takes about as long as reading the conversation twice.
"""

import argparse
import json
import pathlib
import random
import re
import sys
import tempfile
import threading
import time

import ring_chat
from check_real_ring import CHECKS, check
from check_long_context import memory, words
from conversation import MOST_CONTEXT, Conversation
from pi_driver import Pi
from qwen_format import QwenFormat
from real_ring import running
from ring_chat import Interface
from ring_link import RingLink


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
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--port", type=int, default=47700)
    parser.add_argument("--message-tokens", type=int, default=12000, help="the tokens of each message sent to pi (default %(default)s)")
    parser.add_argument("--context", type=int, default=MOST_CONTEXT, help="the context of the interface and of pi (default %(default)s)")
    parser.add_argument("--answer", type=int, default=128, help="the longest answer pi asks for (default %(default)s)")
    parser.add_argument("--json", help="write the measurements here")
    a = parser.parse_args(argv)
    fmt = QwenFormat(a.model)
    rng = random.Random(9)
    lines, numbers, started = [], {"context": a.context, "nodes": a.nodes, "node_flags": extra, "message_tokens": a.message_tokens, "answer": a.answer}, time.time()
    ring_chat.log = lambda text: (lines.append(text), print("  interface:", text, flush=True))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        work = pathlib.Path(work)
        folder = work / "project"
        folder.mkdir()
        with running(a.program, a.standin, a.nodes, a.port, work, 0, extra, silence=900) as ring:
            talk = Conversation(RingLink("%s:%d" % ring.address, silence=900), fmt, context=a.context, log=lambda text: None)
            interface = Interface("127.0.0.1:0", talk)
            threading.Thread(target=interface.serve_forever, daemon=True).start()
            # thought off: a random model never closes its thought, and pi does not send back an answer that is only thought
            pi = Pi(a.pi, f"http://127.0.0.1:{interface.server_address[1]}/v1", folder, sessions=("--no-session", "--thinking", "off"), launcher=("--max-tokens", str(a.answer), "--context", str(a.context)))
            events, turns, ended = [], 0, []
            try:
                while not ended and turns < 40:
                    turns += 1
                    began = time.time()
                    _, got = pi.turn(words(rng, int(a.message_tokens / 2.6)), seconds=3 * 3600)
                    events += got
                    ended = [e for e in got if e.get("type") == "compaction_end"]
                    requests = [re.match(r"prompt (\d+) tokens \((\d+) already held\), wrote (\d+), (\w+), ([\d.]+) s", t) for t in lines]
                    last = [m.groups() for m in requests if m][-1]
                    print(f"turn {turns}: {time.time() - began:.0f} s; last request {last[0]} tokens, {last[1]} held, wrote {last[2]} ({last[3]})", flush=True)
                numbers["memory_mb"] = memory(ring)
            finally:
                pi.close()
                interface.shutdown()
                interface.server_close()
                talk.ring.close()
        check("every node ends well", ring.ended_well)

    check("pi came to the point of summarizing", bool(ended), f"after {turns} messages")
    if ended:
        end = ended[0]
        numbers["compaction"] = {"reason": end.get("reason"), "aborted": end.get("aborted"), "willRetry": end.get("willRetry"),
                                 "error": end.get("errorMessage"), "has_result": bool(end.get("result"))}
        print("pi's compaction:", json.dumps(numbers["compaction"]), flush=True)
    requests = [m.groups() for m in (re.match(r"prompt (\d+) tokens \((\d+) already held\), wrote (\d+), (\w+), ([\d.]+) s \(([\d.]+) s to the first token\)", t) for t in lines) if m]
    numbers["requests"] = [{"prompt": int(p), "held": int(h), "written": int(w), "finish": f, "seconds": float(s), "seconds_to_first_token": float(first)}
                           for p, h, w, f, s, first in requests]
    numbers["seconds"] = round(time.time() - started)
    print(json.dumps({k: v for k, v in numbers.items() if k != "requests"}, indent=1))
    print("the last requests:", json.dumps(numbers["requests"][-4:], indent=1))
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed in {time.time() - started:.0f} s on {a.nodes} nodes, flags {extra}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
