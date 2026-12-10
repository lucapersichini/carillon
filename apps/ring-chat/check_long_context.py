"""A conversation near the context's end on the real node program, on one PC, through the interface's own code: a
conversation of about 259,000 tokens read, answered, gone on from, taken to the very last positions, refused one token
beyond, and gone back in. It checks that the node and the interface agree on the limit (262,144 positions), that going
back to a saved point at that length writes the same tokens again, and it records the time and the memory.

    python check_long_context.py NODE_PROGRAM STANDIN_DIR MODEL_FOLDER [--nodes 4] [--port 47600] [--tokens 259000]
                                 [--compare 0 [--skip-long]] [--json FILE] [-- flags for every node]

NODE_PROGRAM is the built `qwen-ring-node`, STANDIN_DIR the output of `small_standin.py` (random weights: what it writes
means nothing and its speed is not the real model's), MODEL_FOLDER holds tokenizer.json and chat_template.jinja. The
nodes are processes of this PC over loopback, started with the node program's own defaults (nothing is asked of it that
a user would not): what is given after `--` is added to every node's command.

`--compare N` first reads a conversation of N tokens in the interface's pieces and then at once, and compares the tokens
written. On 4 nodes or more with an integer wire (the default) that can differ for rounding alone; `-- --radix 2` or
`--exact` should not. It takes about as long as reading N tokens twice.

It takes a long time: reading 259,000 tokens is the larger part. `--json` keeps the numbers.
"""

import argparse
import json
import pathlib
import platform
import random
import string
import sys
import tempfile
import time

from check_real_ring import CHECKS, check, write
from conversation import MOST_CONTEXT, Conversation, TooLong
from qwen_format import QwenFormat
from real_ring import resident_mb, running
from ring_link import RingRefused

SYSTEM = {"role": "system", "content": "You are a careful assistant that reads files before it changes them. " * 12}


def words(rng, count):
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9))) for _ in range(count))


class Talk:
    """A conversation of the interface, and the messages that make it a given length."""

    def __init__(self, ring, fmt, lines):
        self.fmt = fmt
        self.interface = Conversation(ring, fmt, log=lines.append)
        self.rng = random.Random(5)
        self.history = [SYSTEM]

    def length(self, messages):
        """The prompt's length in ids, also where it is longer than the context."""
        context, self.interface.context = self.interface.context, 1 << 30
        try:
            return len(self.interface.prepare(messages)["ids"])
        finally:
            self.interface.context = context

    def pad(self, messages, tokens):
        """`messages` with the last (user) message made so that the prompt is exactly `tokens` long: random words for most of
        it, then single-token words (" a") for the rest."""
        base = self.length(messages)
        if base > tokens:
            raise SystemExit(f"{base} tokens already, more than {tokens}")
        pool = [words(self.rng, 1) for _ in range(tokens - base)]
        # the tokens a random word takes, from a sample
        sample = pool[:2000]
        rate = len(self.fmt.encode(" ".join(sample))) / len(sample)

        def made(count, extra=0):
            text = messages[-1]["content"] + " " + " ".join(pool[:count]) + " a" * extra
            return [*messages[:-1], {**messages[-1], "content": text}]

        count = max(0, int((tokens - base) / rate) - 20)
        for _ in range(8):
            missing = tokens - self.length(made(count))
            if 0 <= missing <= 4 * rate + 8:
                # single-token words (" a") for the rest
                return made(count, missing)
            count = max(0, count + int(missing / rate) - (1 if missing > 0 else 2))
        raise SystemExit(f"could not make a prompt of {tokens} tokens")

    def turn(self, messages, most, on_event=None):
        request = self.interface.prepare(messages)
        started = time.monotonic()
        result = self.interface.answer(request, most, on_event)
        result.wall = time.monotonic() - started
        return request, result

    def go_on(self, messages, result, text):
        return [*messages, {"role": "assistant", "content": result.content}, {"role": "user", "content": text}]


def memory(ring):
    found = [resident_mb(p.pid) for p in ring.processes]
    return [round(m) for m in found if m is not None]


def long_conversation(ring, talk, a, numbers):
    """The long conversation, request by request."""
    # the long conversation: the first request
    first = talk.pad([SYSTEM, {"role": "user", "content": "Here are the files."}], a.tokens)
    reading, last = [], [time.monotonic()]

    def on_event(kind, value):
        if kind == "reading":
            now = time.monotonic()
            reading.append((value, now - last[0]))
            last[0] = now
            if len(reading) % 25 == 0:
                print(f"  read {value} tokens, {now - begun:.0f} s", flush=True)

    print(f"first request: {talk.length(first)} tokens", flush=True)
    begun = last[0] = time.monotonic()
    request, one = talk.turn(first, 32, on_event)
    numbers["first_request"] = {"prompt_tokens": one.prompt_tokens, "reused": one.reused_tokens, "written": one.completion_tokens,
                                "seconds": round(one.wall, 1), "seconds_to_first_token": round(one.first_seconds, 1)}
    check("the first request is read and answered", one.completion_tokens == 32 and one.prompt_tokens == len(request["ids"]),
          f"{one.prompt_tokens} read in {one.wall:.0f} s, first token after {one.first_seconds:.0f} s")
    quarter = max(1, len(reading) // 4)
    numbers["reading_tokens_per_second"] = {
        "whole": round((one.prompt_tokens - one.reused_tokens) / one.first_seconds, 1),
        "first_quarter": round(1024 * quarter / sum(s for _, s in reading[:quarter]), 1),
        "last_quarter": round(1024 * quarter / sum(s for _, s in reading[-quarter:]), 1)}
    numbers["memory_mb_after_first"] = memory(ring)
    print(f"  reading tokens a second: {numbers['reading_tokens_per_second']}; memory (MB): {numbers['memory_mb_after_first']}", flush=True)

    # the second request: only what is new is read
    messages = talk.go_on(first, one, "What did you read?")
    request, two = talk.turn(messages, 32)
    held = one.prompt_tokens + one.completion_tokens
    check("the second request reads only what is new", two.reused_tokens == held and two.prompt_tokens - held < 100,
          f"{two.reused_tokens} held of {two.prompt_tokens}")
    numbers["second_request"] = {"prompt_tokens": two.prompt_tokens, "reused": two.reused_tokens, "seconds": round(two.wall, 1),
                                 "seconds_to_first_token": round(two.first_seconds, 1),
                                 "written_tokens_per_second": round((two.completion_tokens - 1) / max(1e-9, two.wall - two.first_seconds), 2)}
    print(f"  second request: {numbers['second_request']}", flush=True)

    # a request that leaves room for 32 tokens, written
    near = talk.pad(talk.go_on(messages, two, "Continue."), MOST_CONTEXT - 400)
    request_near, three = talk.turn(near, 32)
    check("a request 400 tokens short of the context is read and answered in full", three.completion_tokens == 32 and three.prompt_tokens == MOST_CONTEXT - 400,
          f"{three.prompt_tokens} read, {three.completion_tokens} written")

    # the very last: the interface leaves one token for the answer
    last_messages = talk.pad(talk.go_on(near, three, "And now."), MOST_CONTEXT - 2)
    request_last, four = talk.turn(last_messages, 32)
    check("a request two tokens short of the context gets one token, as the node allows", four.completion_tokens == 1
          and four.prompt_tokens == MOST_CONTEXT - 2 and four.finish == "length", f"{four.prompt_tokens} read, {four.completion_tokens} written, {four.finish}")
    numbers["limit"] = {"last_prompt_tokens": four.prompt_tokens, "written": four.completion_tokens}

    # one more is refused by the interface, and what the node refuses it says so
    longer = [*last_messages[:-1], {**last_messages[-1], "content": last_messages[-1]["content"] + " a"}]
    try:
        talk.interface.prepare(longer)
        check("a request one token longer is refused by the interface", False)
    except TooLong as why:
        check("a request one token longer is refused by the interface", True, str(why))
    for name, ask in (("an addition past the node's limit", lambda: ring.append([5], 1, [], lambda token: None)),
                      ("reading past the node's limit", lambda: ring.read([5, 6]))):
        try:
            ask()
            check(f"the node refuses {name}", False)
        except RingRefused as why:
            check(f"the node refuses {name}", True, str(why))
    numbers["memory_mb_at_the_limit"] = memory(ring)

    # going back to a saved point, 2,000 tokens or more behind, writes the same tokens again (the ring goes on after
    # the refusals, too)
    again_request, again = talk.turn(near, 32)
    check("going back to a saved point at that length writes the same tokens again", again.tokens == three.tokens,
          f"{again.reused_tokens} of {again.prompt_tokens} held, {sum(x == y for x, y in zip(again.tokens, three.tokens))} of 32 the same")
    numbers["going_back"] = {"prompt_tokens": again.prompt_tokens, "reused": again.reused_tokens, "seconds": round(again.wall, 1)}
    numbers["memory_mb_at_the_end"] = memory(ring)
    print(f"  going back: {numbers['going_back']}; memory (MB) at the end: {numbers['memory_mb_at_the_end']}", flush=True)


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("standin")
    parser.add_argument("model")
    parser.add_argument("--nodes", type=int, default=4)
    parser.add_argument("--port", type=int, default=47600)
    parser.add_argument("--tokens", type=int, default=259000, help="the first request's length (default %(default)s)")
    parser.add_argument("--compare", type=int, default=0, help="first compare reading in pieces with reading at once at this length")
    parser.add_argument("--skip-long", action="store_true", help="with --compare: only that, not the long conversation")
    parser.add_argument("--json", help="write the measurements here")
    a = parser.parse_args(argv)
    if not 20000 < a.tokens < MOST_CONTEXT - 1000:
        parser.error(f"--tokens is between 20,000 and {MOST_CONTEXT - 1000}")
    fmt = QwenFormat(a.model)
    numbers = {"nodes": a.nodes, "node_flags": extra, "python": platform.python_version(), "system": platform.system()}
    lines = []
    started = time.time()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        work = pathlib.Path(work)
        try:
            with running(a.program, a.standin, a.nodes, a.port, work, 0, extra, silence=900) as ring:
                numbers["memory_mb_at_start"] = memory(ring)
                talk = Talk(ring, fmt, lines)
                print(f"nodes started; memory of each (MB): {numbers['memory_mb_at_start']}", flush=True)

                if a.compare:
                    messages = talk.pad([SYSTEM, {"role": "user", "content": "Begin."}], a.compare)
                    request, result = talk.turn(messages, 32)
                    ring.reset()
                    talk.interface.held, talk.interface.marks = [], []
                    at_once = write(ring, request["ids"], 32)
                    check(f"{a.compare} tokens read in pieces give the tokens of reading at once", at_once == result.tokens,
                          f"{len(request['ids'])} read, {sum(x == y for x, y in zip(at_once, result.tokens))} of 32 the same")
                    ring.reset()
                    talk.interface.held, talk.interface.marks = [], []

                if not a.skip_long:
                    long_conversation(ring, talk, a, numbers)
        finally:
            if a.json:
                # what was measured, also when a check stopped the run
                pathlib.Path(a.json).write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
        check("every node ends well", ring.ended_well)
        numbers["log_of_the_interface"] = lines[-12:]
    numbers["seconds"] = round(time.time() - started)
    print(json.dumps({k: v for k, v in numbers.items() if k != "log_of_the_interface"}, indent=1))
    print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed in {time.time() - started:.0f} s on {a.nodes} nodes, flags {extra}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
