"""Checks, on one PC, that what the interface does to the real ring program changes no token: asking a few tokens at a
time, going back to a saved point, saving and loading what was read, reusing a conversation's earlier turns, and taking
a saved conversation back after another one or after every node started again all give the tokens of reading everything
from the start; tokens drawn (`sampling.py`) too.

    python check_real_ring.py NODE_PROGRAM STANDIN_DIR MODEL_FOLDER [--nodes 2] [--port 47900] [-- flags for every node]

NODE_PROGRAM is the built `qwen-ring-node` (from commit acfb55d on: earlier ones fail the checks of savings),
STANDIN_DIR the output of `small_standin.py`, MODEL_FOLDER holds tokenizer.json and chat_template.jinja. The nodes are
processes of this PC over loopback.

On 4 nodes or more give `-- --radix 2` (or `--exact`): with an integer wire (the node program's default, which it
chooses) the ring rounds short and long messages differently (they go different ways), so a text read in other cuts may
give other tokens, and the checks that compare with reading everything can fail for that alone.
"""

import argparse
import pathlib
import random
import sys
import tempfile
import time

from conversation import Conversation
from qwen_format import QwenFormat
from real_ring import running
from ring_link import RingError
from talk_saves import TalkSaves

CHECKS = []


def check(name, passed, detail=""):
    CHECKS.append(passed)
    print(("ok    " if passed else "FAIL  ") + name + (f" ({detail})" if detail else ""), flush=True)


def write(ring, ids, count):
    """Reads `ids` and writes `count` tokens in one request (no stop)."""
    tokens = []
    ring.append(ids, count, [], tokens.append)
    return tokens


def protocol(ring):
    random.seed(7)
    prompt = [random.randrange(1000, 200000) for _ in range(700)]
    ring.reset()
    whole = write(ring, prompt, 48)
    check("a reply writes what was asked", len(whole) == 48, f"{len(set(whole))} different tokens of 48")

    ring.reset()
    pieces = write(ring, prompt, 16) + write(ring, [], 16) + write(ring, [], 16)
    check("16 tokens at a time give the tokens of 48 at once", pieces == whole)

    ring.reset()
    ring.read(prompt[:300])
    ring.read(prompt[300:500])
    check("a prompt read in pieces gives the same tokens", write(ring, prompt[500:], 48) == whole)

    ring.reset()
    write(ring, prompt[:200], 8)
    mark = ring.mark()["mark"]
    first = write(ring, prompt[200:300], 8)
    write(ring, prompt[300:400], 8)
    ring.back(mark)
    check("after going back to a saved point the same tokens", write(ring, prompt[200:300], 8) == first)

    ring.reset()
    ring.read(prompt[:300])
    ring.save("check")
    ring.reset()
    positions = ring.load("check")["positions"]
    check("what was saved is loaded back", positions == 300, f"position {positions}")
    check("after loading the same tokens", write(ring, prompt[300:], 48) == whole)

    for name, bad in (("an unknown saved point", lambda: ring.back(99)), ("an unknown saved name", lambda: ring.load("nothing-here"))):
        try:
            bad()
            check(name + " is refused", False)
        except RingError:
            check(name + " is refused", True)
    ring.reset()
    check("and the ring goes on after a refusal", write(ring, prompt, 48) == whole)


def drawing(ring, fmt):
    """Tokens drawn (`sampling.py`, `mesh_engine::choice`): a function of the model's probabilities, the seed and the
    position, whatever the pieces they are asked in; a request that does not draw takes the likeliest again."""
    random.seed(13)
    prompt = [random.randrange(1000, 200000) for _ in range(300)]
    sample = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "seed": 42}

    def drawn(ids, count, how=sample):
        tokens = []
        ring.append(ids, count, [], tokens.append, sample=how)
        return tokens

    ring.reset()
    greedy = write(ring, prompt, 32)
    ring.reset()
    whole = drawn(prompt, 32)
    differ = sum(a != b for a, b in zip(whole, greedy))
    check("drawn tokens are not the likeliest ones", differ > 4, f"{differ} of 32 differ")
    ring.reset()
    check("the same seed draws the same tokens", drawn(prompt, 32) == whole)
    ring.reset()
    check("8, 8 and 16 at a time draw the tokens of 32 at once", drawn(prompt, 8) + drawn([], 8) + drawn([], 16) == whole)
    ring.reset()
    check("another seed draws other tokens", drawn(prompt, 32, {**sample, "seed": 43}) != whole)
    ring.reset()
    ring.read(prompt[:200])
    mark = ring.mark()["mark"]
    first = drawn(prompt[200:], 16)
    ring.back(mark)
    check("after going back to a saved point the same draw", drawn(prompt[200:], 16) == first)
    ring.reset()
    check("a request that does not draw takes the likeliest again", write(ring, prompt, 32) == greedy)
    try:
        drawn([5], 1, {**sample, "top_k": 65})
        check("a draw the node cannot make is refused", False)
    except RingError as why:
        check("a draw the node cannot make is refused", True, str(why))

    # through the interface: an answer asked 5 tokens at a time
    talk = Conversation(ring, fmt, chunk=5, read_chunk=64, log=lambda line: None)
    request = talk.prepare([{"role": "user", "content": "What does this program do? " * 10}])
    request["sample"] = sample
    result = talk.answer(request, 24)
    ring.reset()
    check("an answer drawn 5 tokens at a time is the draw of reading everything", drawn(request["ids"], len(result.tokens)) == result.tokens,
          f"{len(result.tokens)} written")


def savings(ring, state, nodes):
    """What the node program does with a save that cannot be written, and with files of two savings (PERF-274)."""
    random.seed(11)
    prompt = [random.randrange(1000, 200000) for _ in range(400)]

    def after(count):
        """The tokens written after the first `count`, everything read."""
        ring.reset()
        return write(ring, prompt[:count], 17)[1:]

    expected = after(200)
    second = state / f"two.node-01-of-{nodes:02}"
    ring.reset()
    ring.read(prompt[:199])
    ring.append([prompt[199]], 1, [], lambda token: None)
    ring.save("two")
    older = second.with_name(second.name + ".talk").read_bytes()

    # where node 1's new file goes there is a directory
    second.with_name(second.name + ".partial").mkdir()
    ring.read(prompt[200:300])
    try:
        ring.save("two")
        check("a save one node cannot write is refused", False)
    except RingError as why:
        check("a save one node cannot write is refused", True, str(why))
    second.with_name(second.name + ".partial").rmdir()
    ring.reset()
    positions = ring.load("two")["positions"]
    tokens = write(ring, [], 16)
    check("and leaves the earlier saving of the name whole", positions == 200 and tokens == expected, f"position {positions}")

    ring.reset()
    ring.read(prompt[:300])
    ring.save("two")
    second.with_name(second.name + ".talk").write_bytes(older)
    ring.reset()
    ring.read(prompt[:10])
    try:
        ring.load("two")
        check("files of two savings are not loaded", False)
    except RingError as why:
        check("files of two savings are not loaded", True, str(why))
    ring.reset()
    check("and the ring goes on", write(ring, prompt[:200], 17)[1:] == expected)


def interface(ring, fmt):
    system = {"role": "system", "content": "You are a careful assistant that reads files before it changes them. " * 12}
    lines = []

    def conversation(**options):
        return Conversation(ring, fmt, chunk=5, read_chunk=64, log=lines.append, **options)

    talk = conversation()
    turns = []

    def turn(messages, name, talk=talk, **options):
        request = talk.prepare(messages)
        result = talk.answer(request, options.pop("most", 24), **options)
        turns.append((name, request["ids"], result.tokens))
        return result

    def history(messages, result):
        return [*messages, {"role": "assistant", "content": result.content}]

    first = [system, {"role": "user", "content": "What does this program do? " * 10}]
    a = turn(first, "the first turn")
    second = [*history(first, a), {"role": "user", "content": "And then?"}]
    b = turn(second, "a second turn")
    held = a.prompt_tokens + a.completion_tokens
    check("the second turn reads only what is new", b.reused_tokens == held and b.prompt_tokens > held, f"{b.reused_tokens} held of {b.prompt_tokens}")
    changed = [*second[:-1], {"role": "user", "content": "Un'altra domanda."}]
    c = turn(changed, "a changed second question")
    check("a changed question goes back to the point after the first answer", c.reused_tokens == held, f"{c.reused_tokens} held")
    d = turn([system, {"role": "user", "content": "Altro."}], "a new conversation, same instructions")
    check("a new conversation keeps the instructions", 0 < d.reused_tokens < a.prompt_tokens, f"{d.reused_tokens} held")

    asked = []
    e = turn(first, "a cancelled answer", most=200, cancelled=lambda: asked.append(1) is None and len(asked) > 1)
    check("an answer is cancelled between two pieces", e.cancelled and e.completion_tokens < 200, f"{e.completion_tokens} of 200 written")
    f = turn([*history(first, e), {"role": "user", "content": "Continua."}], "the turn after a cancelled one")
    check("the cancelled answer is still held", f.reused_tokens == e.prompt_tokens + e.completion_tokens, f"{f.reused_tokens} held")

    saving = conversation(save_instructions=True)
    turn(first, "instructions read and saved", talk=saving)
    loading = conversation(save_instructions=True)
    g = turn(first, "instructions loaded", talk=loading)
    check("the instructions are loaded by a later run", g.reused_tokens > 0 and any("loaded" in line for line in lines), f"{g.reused_tokens} tokens")

    # each turn again, everything read from the start
    everything(ring, turns)


def everything(ring, turns):
    for name, ids, tokens in turns:
        ring.reset()
        check(f"{name}: the tokens of reading everything", write(ring, ids, len(tokens)) == tokens, f"{len(ids)} read, {len(tokens)} written")


class Kept:
    """`--save-talks` over a restart of the interface AND of every node: what is on the disks is all that stays."""

    def __init__(self, fmt, folder, state):
        self.fmt, self.folder, self.state = fmt, folder, state
        self.lines, self.talk, self.saves, self.turns = [], None, None, []
        self.history = [{"role": "system", "content": "You are a careful assistant that reads files before it changes them. " * 12},
                        {"role": "user", "content": "What does this program do? " * 30}]

    def run(self, ring):
        """A new run of the interface."""
        if self.saves is not None:
            self.saves.close()
        self.saves = TalkSaves(self.folder, "stand-in")
        self.talk = Conversation(ring, self.fmt, chunk=5, read_chunk=64, log=self.lines.append, saves=self.saves, save_every=100000, worth=32)

    def turn(self, messages, name=None):
        request = self.talk.prepare(messages)
        result = self.talk.answer(request, 24)
        if name:
            self.turns.append((name, request["ids"], result.tokens))
        return result

    def go_on(self, result, text):
        self.history = [*self.history, {"role": "assistant", "content": result.content}, {"role": "user", "content": text}]

    def before_the_restart(self, ring):
        self.run(ring)
        first = self.turn(self.history)
        self.go_on(first, "And then? " * 20)
        second = self.turn(self.history)
        # another conversation takes the ring: the first one is saved before, and taken back after
        self.turn([{"role": "user", "content": "A title."}])
        check("a long conversation is saved before another takes the ring", any("before the ring leaves it" in line for line in self.lines))
        self.go_on(second, "Continua. " * 10)
        third = self.turn(self.history, "taken back after another conversation")
        check("and taken back when it returns", third.reused_tokens == second.prompt_tokens + second.completion_tokens, f"{third.reused_tokens} held")
        self.go_on(third, "Ancora. " * 10)
        check("saved at the stop", self.talk.checkpoint(stopping=True))
        self.held = third.prompt_tokens + third.completion_tokens

        # a save that one node cannot write: where its partial file goes there is a directory
        for number in range(self.saves.count):
            (self.state / f"{self.saves.name(number)}.node-01-of-{self.nodes:02}.partial").mkdir(exist_ok=True)
        fourth = self.turn(self.history)
        check("a save one node cannot write is not trusted", not self.talk.checkpoint(stopping=True)
              and any("not saved" in line for line in self.lines), self.lines[-1])
        check("the ring goes on after it", self.turn([*self.history, {"role": "assistant", "content": fourth.content},
                                                      {"role": "user", "content": "Yes?"}]).completion_tokens > 0)
        for path in self.state.glob("*.partial"):
            path.rmdir()

    def after_the_restart(self, ring):
        self.run(ring)
        result = self.turn(self.history, "taken back after every node started again")
        check("after every node and the interface started again only what is new is read", result.reused_tokens == self.held,
              f"{result.reused_tokens} held of {result.prompt_tokens}")
        self.go_on(result, "Grazie.")
        self.turn(self.history, "the turn after that")
        everything(ring, self.turns)
        self.saves.close()


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("standin")
    parser.add_argument("model")
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--port", type=int, default=47900)
    a = parser.parse_args(argv)
    fmt = QwenFormat(a.model)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        work = pathlib.Path(work)

        def nodes(run):
            """The ring started, a link to it, and every node ended at the end."""
            return running(a.program, a.standin, a.nodes, a.port, work, run, extra)

        kept = Kept(fmt, work / "talks", work / "state")
        kept.nodes = a.nodes
        started = time.time()
        with nodes(0) as ring:
            protocol(ring)
            drawing(ring, fmt)
            savings(ring, work / "state", a.nodes)
            interface(ring, fmt)
            kept.before_the_restart(ring)
        check("every node ends well", ring.ended_well)
        with nodes(1) as ring:
            kept.after_the_restart(ring)
        check("every node ends well", ring.ended_well)
        print(f"{CHECKS.count(True)} of {len(CHECKS)} checks passed in {time.time() - started:.0f} s on {a.nodes} nodes, flags {extra}")
    return 0 if CHECKS and all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
