"""A stand-in for the first node's conversation, without any model: the same JSON lines, the same pending token and
saved points, and answers that are known texts. For trying `ring_chat.py` and the programs that use it.

    python fake_ring.py --model MODEL_FOLDER --listen 127.0.0.1:7000

What the last user turn says chooses the answer:
    [[tool NAME {"json": "arguments"}]]  a call of that tool
    [[long]]                             a long answer (to try cancelling)
    [[unicode]]                          accented and other characters
    [[loop]]                             a thinking that writes one line 40 times (to try the loop brake), and an answer
                                         that writes one line 30 times
    [[answer loop]]                      an answer that writes one line 400 times
    [[numbers]]                          a long answer with no repeat (about 11,000 tokens)
    the end of a thinking, given alone   (the loop brake's words) a line that says so
    a request for a summary (pi's)       a short summary
    a tool's result                      a line that says it arrived
    anything else                        how many tokens this turn read and the conversation holds

It serves what the node program serves of several conversations: the turns of several connections together
(`{"turn": k, ...}`, each its own conversation, at most `--conversations`), and beside them the other requests, which work on the
conversation at work (`{"conversation": k}` puts another to work), are one connection's at a time and are done only while no turn is
served; turns that come after one wait for it.

For the tests it also stands in for a ring behind a supervisor (`supervise`), and for another ring taking its place.
"""

import argparse
import contextlib
import json
import re
import socket
import threading
import time

import local_key
from local_key import NEEDS, WRONG
from qwen_format import QwenFormat
from ring_link import LOST, loopback

ENDED = f"{LOST[0]}; ask again on a new connection: a ring is formed on the PCs that are there"


def a_stats(memory_mb=1709, links_sent=51234, links_resent=12, drafts=980, drafts_taken=700):
    """What a node says of itself in a supervisor's status (roadmap R4.2)."""
    return {"memory_mb": memory_mb, "links_sent": links_sent, "links_resent": links_resent, "drafts": drafts, "drafts_taken": drafts_taken}


def a_pc(name, place, node="ready", files=range(8), should_hold=None, heard=True, unheard_s=0, here=False, why=None, stats=None, guest=None):
    """A PC as a supervisor's status says it; the address is a documentation one. `stats`: what its node says of itself (`a_stats`), none before its first words.
    `guest`: whether it only asks (None: left out, as a supervisor of before R4 does)."""
    pc = {"id": f"{sum(name.encode()):016x}", "name": name, "here": here, "heard": heard, "unheard_s": unheard_s,
          "address": f"192.0.2.{1 + sum(name.encode()) % 200}" if heard else None, "front": here, "files": list(files),
          "should_hold": list(files if should_hold is None else should_hold), "place": place, "node": node if heard else None, "why": why,
          "stats": stats}
    if guest is not None:
        pc["guest"] = guest
    return pc


def write_arguments(arguments):
    return "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in arguments.items())


def sample_error(item):
    """Why a request's "sample" is refused, as the node program says it, or None: all four of temperature 0 to 2, top_k 1
    to 64, top_p above 0 to 1, a seed below 2^64."""
    if "sample" not in item:
        return None
    sample = item["sample"]
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    whole = lambda v: isinstance(v, int) and not isinstance(v, bool)
    good = (isinstance(sample, dict) and set(sample) == {"temperature", "top_k", "top_p", "seed"} and number(sample["temperature"])
            and 0 <= sample["temperature"] <= 2 and whole(sample["top_k"]) and 1 <= sample["top_k"] <= 64 and number(sample["top_p"])
            and 0 < sample["top_p"] <= 1 and whole(sample["seed"]) and 0 <= sample["seed"] < 1 << 64)
    return None if good else 'sample is {"temperature": 0 to 2, "top_k": 1 to 64, "top_p": above 0 to 1, "seed": a whole number below 2^64}'


class Talk:
    """One conversation held: what was read, the token written and not yet read, what it will write next, its saved points."""

    def __init__(self):
        self.read, self.pending, self.queue, self.marks = [], None, [], []


class FakeRing:
    def __init__(self, fmt, listen="127.0.0.1:0", delay=0.0, saves=True, most=262144, key=None, conversations=8):
        self.fmt, self.delay, self.saves = fmt, delay, saves
        # the PC's key a connection must offer first, as the node program and the supervisor ask for it (None: no key; a login is then left out);
        # and for the tests, how many connections were refused for lack of it
        self.key, self.refused = key, 0
        # the positions a conversation may reach, refused as the node program refuses
        self.most = most
        self.disk = {}
        # the conversations held by number, and the one at work (which the single-conversation requests, and `read` and the like here, mean)
        self.talks, self.at_work, self.conversations = {0: Talk()}, 0, conversations
        # who is served: the conversations whose turn is under way, the requests of the other kind that wait or are done, and for the tests the
        # most turns served at once
        self.cond, self.serving, self.others_waiting, self.others_active, self.together = threading.Condition(), set(), 0, False, 0
        # for the tests: the next saves that fail as when another node could not write, and how long a save takes
        self.fail_saves, self.save_delay = 0, 0.0
        # what was asked, for the tests: (request, ids given); and the lines that were only asked whether it answers
        self.asked, self.written, self.probed = [], 0, 0
        # for the tests: how each request that writes asked its tokens to be chosen ("sample", None for the likeliest); the stand-in writes its texts anyway
        self.samples = []
        # the requests of the conversation at work are one connection's at a time, from its first one until it closes
        self.conversation, self.connections, self.ended = threading.Lock(), set(), False
        # what a supervisor in front would answer (None: a first node alone), the connections that asked its ring, those
        # whose request is being answered (several, where turns are served together), and how long a request waits where no ring is being formed
        self.supervisor, self.passed, self.answering, self.patience = None, set(), set(), 0.2
        # for the tests: the supervisor's words that refuse a `join` (None: taken), and the words asked of it
        self.refuse_join, self.roles = None, []
        # for the tests: another ring takes this one's place after so many tokens of an answer, or at a request of this kind
        self.lose_after, self.lose_on = None, None
        host, port = loopback(listen)
        self.listener = socket.create_server((host, port))
        self.address = f"{host}:{self.listener.getsockname()[1]}"

    # the conversation at work
    def _work(self):
        return self.talks[self.at_work]

    read = property(lambda self: self._work().read, lambda self, value: setattr(self._work(), "read", value))
    pending = property(lambda self: self._work().pending, lambda self, value: setattr(self._work(), "pending", value))
    queue = property(lambda self: self._work().queue, lambda self, value: setattr(self._work(), "queue", value))
    marks = property(lambda self: self._work().marks, lambda self, value: setattr(self._work(), "marks", value))

    def serve(self):
        """Connections side by side, as the first node takes them: a line of a turn is answered beside the others'."""
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            if self.ended:
                connection.close()
                return
            self.connections.add(connection)
            threading.Thread(target=self._connection, args=(connection,), daemon=True).start()

    def supervise(self, pcs, first=None, forwards=None, guest=None):
        """As behind `qwen-ring-supervisor`: a status line is answered, a request waits for a ring being formed, and one
        ring takes another's place (`new_ring`). `first`: the first of this PC's conversation numbers, as a supervisor gives
        them; `forwards`: it passes requests to a first node on another PC; `guest`: this PC only asks (None: left out, as
        a supervisor of before R4 said nothing of them). `join` and `leave` are answered as a supervisor answers them (`refuse_join`)."""
        ring = {"number": 1, "nodes": sum(pc["place"] is not None for pc in pcs), "state": "complete", "why": ""}
        self.supervisor = {"supervisor": "status", "pc": pcs[0]["name"], "decides": pcs[0]["name"], "ring": ring, "pcs": pcs, "copying_here": None}
        if first is not None:
            self.supervisor["conversations"] = {"first": first, "count": 8}
        if forwards is not None:
            self.supervisor["forwards"] = forwards
        if guest is not None:
            self.supervisor["guest"] = guest
        return self

    def renumber(self, first):
        """The supervisor gives this PC other conversation numbers (another PC had the same)."""
        self.supervisor = {**self.supervisor, "conversations": {"first": first, "count": 8}}

    def _role(self, word, say):
        """A supervisor's answer to `{"supervisor": "join" | "leave"}`."""
        self.roles.append(word)
        if word not in ("join", "leave"):
            return say({"error": f"this supervisor takes \"status\", \"join\" or \"leave\", not \"{word}\""})
        if word == "join" and self.refuse_join is not None:
            return say({"error": self.refuse_join})
        guest = word == "leave"
        changed = bool(self.supervisor.get("guest", False)) != guest
        self.supervisor = {**self.supervisor, "guest": guest}
        say({"supervisor": word, "guest": guest, "changed": changed, "kept": True, "why": None})

    def stands(self, state="complete", why=""):
        """What the supervisor now says of its ring."""
        self.supervisor = {**self.supervisor, "ring": {**self.supervisor["ring"], "state": state, "why": why}}

    def new_ring(self, state="complete", why="", close=True):
        """Another ring, which has read nothing, takes this one's place. The connections that asked this one end, one that
        waits for an answer with a line that says so (`close` off: they are left, to try what the ring's number tells)."""
        ring = self.supervisor["ring"]
        self.talks, self.at_work = {0: Talk()}, 0
        self.supervisor = {**self.supervisor, "ring": {**ring, "number": ring["number"] + 1, "state": state, "why": why}}
        if not close:
            return
        for connection in list(self.passed):
            with contextlib.suppress(OSError):
                if connection in self.answering:
                    connection.sendall((json.dumps({"error": ENDED}) + "\n").encode())
                connection.shutdown(socket.SHUT_RDWR)
        self.passed.clear()

    def _formed(self):
        """Whether there is a ring to pass a request to, after waiting as the supervisor does."""
        until = time.monotonic() + self.patience
        while not self.ended:
            state = self.supervisor["ring"]["state"]
            if state == "complete":
                return True
            if state != "starting" and time.monotonic() >= until:
                break
            time.sleep(0.02)
        return False

    def _connection(self, connection):
        mine = ready = False

        def say(item):
            connection.sendall((json.dumps(item) + "\n").encode())

        try:
            with connection, connection.makefile("r", encoding="utf-8") as lines:
                for line in lines:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        item = None
                    login = isinstance(item, dict) and set(item) == {"key"} and isinstance(item["key"], str)
                    if login and self.key is None:
                        continue
                    if self.key is not None:
                        if login and item["key"].lower() == self.key:
                            ready = True
                            continue
                        if login or not ready:
                            self.refused += 1
                            say({"error": WRONG if login else f"{NEEDS}: a line {{\"key\": \"64 hexadecimal digits\"}}"})
                            self._linger(connection)
                            break
                    if isinstance(item, dict) and self.supervisor is not None and item.get("supervisor") == "status":
                        self.probed += 1
                        say(self.supervisor)
                        continue
                    if isinstance(item, dict) and self.supervisor is not None and "supervisor" in item:
                        self._role(item["supervisor"], say)
                        continue
                    turn = isinstance(item, dict) and "turn" in item
                    if turn and not (isinstance(item["turn"], int) and not isinstance(item["turn"], bool) and 0 <= item["turn"] < 1 << 20):
                        # what only asks whether it answers (`ASKED_BESIDE`), or a bad turn: refused as the node refuses it, at once
                        self.probed += 1
                        say({"error": "turn takes a conversation's number below 1048576"})
                        continue
                    if self.supervisor is not None:
                        if not self._formed():
                            say({"error": f"{LOST[1]}: {self.supervisor['ring']['why']}"})
                            break
                        self.passed.add(connection)
                    if not turn:
                        while not mine and not self.ended:
                            mine = self.conversation.acquire(timeout=0.1)
                        if self.ended:
                            break
                    self.answering.add(connection)
                    try:
                        if turn:
                            self._turn(item, say)
                        else:
                            self._alone(line, say)
                    finally:
                        self.answering.discard(connection)
        except OSError:
            pass
        finally:
            if mine:
                self.conversation.release()
            self.connections.discard(connection)

    @staticmethod
    def _linger(connection):
        """As the node ends a refused connection: its writing end is closed and what the other side already sent is read and dropped, a second at most (a connection closed over unread lines is reset, and on Windows the reset takes the words not yet read)."""
        with contextlib.suppress(OSError):
            connection.shutdown(socket.SHUT_WR)
            connection.settimeout(0.25)
            until = time.monotonic() + 1.0
            while time.monotonic() < until and connection.recv(4096):
                pass

    def start(self):
        threading.Thread(target=self.serve, daemon=True).start()
        return self

    def close(self):
        """The ring ends: no connection is taken, and those there are end."""
        self.ended = True
        # a listener waiting in `accept` on another thread is woken by a connection of our own
        with contextlib.suppress(OSError):
            socket.create_connection(self.listener.getsockname()[:2], timeout=1).close()
        self.listener.close()
        for connection in list(self.connections):
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)

    def _answer(self, ids, talk=None):
        """The tokens it will write after reading `ids`, in conversation `talk` (the one at work)."""
        talk = talk or self._work()
        text = self.fmt.decode(ids)
        if "<|im_start|>" not in text and "</think>" in text:
            # the interface closed a thinking while it was written (its loop brake): the answer after it
            return self.fmt.encode("An answer after the thinking was closed.") + [self.fmt.im_end]
        turn = text.rsplit("<|im_start|>user", 1)[-1]
        tool = re.search(r"\[\[tool (\S+) (\{.*?\})\]\]", turn, re.DOTALL)
        if "<conversation>" in turn:
            # pi's request for a summary: the whole conversation sits in one user message
            answer = "## Goal\nA stand-in summary, not a model's."
        elif "<tool_response>" in turn:
            answer = "The tool's result arrived."
        elif tool:
            answer = f"I call the tool.\n\n<tool_call>\n<function={tool.group(1)}>\n{write_arguments(json.loads(tool.group(2)))}</function>\n</tool_call>"
        elif "[[long]]" in turn:
            answer = "word " * 400
        elif "[[unicode]]" in turn:
            answer = "Café, naïve: déjà 🚀 done — 完成."
        elif "[[loop]]" in turn:
            answer = "The same line again.\n" * 30 + "Done."
        elif "[[answer loop]]" in turn:
            answer = "Again and again.\n" * 400 + "Done."
        elif "[[numbers]]" in turn:
            # a long answer with no repeat: past what was once the default limit of 8,192 tokens
            answer = " ".join(str(n) for n in range(2500)) + "."
        else:
            answer = f"This turn read {len(ids)} tokens; the conversation holds {len(talk.read) + len(ids)}."
        thinking = ids[-2:] == [self.fmt.think, *self.fmt.newline] if len(ids) >= 2 else False
        if thinking:
            loop = "I check the case again.\n" * 40 if "[[loop]]" in turn else ""
            answer = "I am a stand-in, not a model.\n" + loop + "</think>\n\n" + answer
        return self.fmt.encode(answer) + [self.fmt.im_end]

    def _alone(self, line, say):
        """A request that works on the conversation at work: done while no turn is served, and the turns that come meanwhile wait."""
        with self.cond:
            self.others_waiting += 1
            try:
                while self.serving and not self.ended:
                    self.cond.wait(0.1)
            finally:
                self.others_waiting -= 1
            self.others_active = True
        try:
            self._line(line, say)
        finally:
            with self.cond:
                self.others_active = False
                self.cond.notify_all()

    def _line(self, line, say):
        try:
            item = json.loads(line)
            key = next(k for k in ("append", "read", "back", "save", "load", "mark", "reset", "quit", "conversation", "close") if k in item)
        except (ValueError, StopIteration, TypeError):
            return say({"error": "a request has one of turn, append, read, mark, back, save, load, conversation, close, reset, quit"})
        self.asked.append((key, list(item[key]) if key in ("append", "read") else item[key]))
        if key == self.lose_on:
            self.lose_on = None
            return self.new_ring()
        # the node's rule: a token written and not yet read takes a position too
        room = max(0, self.most - len(self.read) - 1)
        if key in ("append", "read") and len(item[key]) > room:
            return say({"error": f"{key} is at most {room} token ids below the vocabulary"})
        if key == "append" and len(item[key]) + item["max_new"] > room:
            return say({"error": f"the conversation would pass {self.most} positions"})
        if key == "append" and sample_error(item):
            return say({"error": sample_error(item)})
        if key == "append":
            self.samples.append(item.get("sample"))
            self._reply(item["append"], item["max_new"], item.get("stop", []), say)
        elif key == "read":
            self.read += ([] if self.pending is None else [self.pending]) + item["read"]
            self.pending, self.queue = None, []
            say({"ok": True, "positions": len(self.read)})
        elif key == "mark":
            self.marks.append((len(self.read), self.pending, list(self.queue)))
            say({"ok": True, "mark": len(self.marks) - 1, "positions": len(self.read)})
        elif key == "back":
            if not 0 <= item["back"] < len(self.marks):
                return say({"error": f"back takes a saved point below {len(self.marks)}"})
            length, self.pending, queue = self.marks[item["back"]]
            self.read, self.queue = self.read[:length], list(queue)
            del self.marks[item["back"] + 1:]
            say({"ok": True, "positions": len(self.read)})
        elif key == "reset":
            self.read, self.pending, self.queue, self.marks = [], None, [], []
            say({"ok": True, "positions": 0})
        elif key in ("conversation", "close"):
            which = item[key]
            if not (isinstance(which, int) and not isinstance(which, bool) and 0 <= which < 1 << 20):
                return say({"error": f"{key} takes a number below 1048576"})
            if key == "conversation":
                if which not in self.talks and len(self.talks) >= self.conversations:
                    return say({"error": f"the node holds {self.conversations} conversations at most: close one first"})
                self.talks.setdefault(which, Talk())
                self.at_work = which
                say({"ok": True, "conversation": which, "positions": len(self.read), "held": sorted(self.talks), "ms": 0.0})
            elif which == self.at_work:
                say({"error": "the conversation at work is not closed: change to another first"})
            elif which not in self.talks:
                say({"error": "no conversation of that number"})
            else:
                del self.talks[which]
                say({"ok": True, "conversation": self.at_work, "held": sorted(self.talks)})
        elif key in ("save", "load"):
            name = item[key]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
                return say({"error": f"{key} takes a name of 1 to 64 letters, digits, - or _"})
            if not self.saves:
                return say({"error": "this node saves no conversations: start every node with --state-dir"})
            if key == "save" and self.fail_saves:
                self.fail_saves -= 1
                return say({"error": "another node could not write its file: what the name held is as it was"})
            if key == "save":
                time.sleep(self.save_delay)
                self.disk[name] = (list(self.read), self.pending, list(self.queue))
                return say({"ok": True, "saved": name, "bytes_here": 100 + 4 * len(self.read), "positions": len(self.read)})
            if name not in self.disk:
                return say({"error": "no saved conversation of that name here"})
            read, self.pending, queue = self.disk[name]
            self.read, self.queue, self.marks = list(read), list(queue), []
            say({"ok": True, "loaded": name, "positions": len(self.read)})
        else:
            say({"ok": True})

    def _turn(self, item, say):
        """A turn of a conversation, served beside the turns of others: the node's own checks, then the reading and the writing."""
        keys = {"turn", "append", "max_new", "stop", "sample"}
        if set(item) - keys:
            return say({"error": f"the request takes only {sorted(keys)}"})
        if sample_error(item):
            return say({"error": sample_error(item)})
        which, ids, stop = item["turn"], item.get("append", []), item.get("stop", [])
        max_new = item.get("max_new")
        if not isinstance(max_new, int) or isinstance(max_new, bool) or not 1 <= max_new <= 8192:
            return say({"error": "max_new is 1 to 8192"})
        if not isinstance(ids, list) or not isinstance(stop, list):
            return say({"error": "append and stop are lists of token ids"})
        with self.cond:
            # a turn waits for the one of its conversation that is under way, and for requests of the other kind that wait or are done
            while (self.others_waiting or self.others_active or which in self.serving) and not self.ended:
                self.cond.wait(0.1)
            talk = self.talks.get(which)
            room = max(0, self.most - (len(talk.read) if talk else 0) - 1)
            if len(ids) > room:
                return say({"error": f"append is at most {room} token ids below the vocabulary"})
            if len(ids) + max_new > room:
                return say({"error": f"the conversation would pass {self.most} positions"})
            if talk is None and len(self.talks) >= self.conversations:
                return say({"error": "the node holds no more conversations: close one first"})
            if not ids and (talk is None or talk.pending is None):
                return say({"error": f"conversation {which} has nothing to write on from"})
            self.asked.append(("turn", {"conversation": which, "append": list(ids), "max_new": max_new}))
            self.samples.append(item.get("sample"))
            if self.lose_on == "turn":
                self.lose_on = None
                return self.new_ring()
            talk = self.talks.setdefault(which, Talk())
            self.serving.add(which)
            self.together = max(self.together, len(self.serving))
        try:
            self._reply(ids, max_new, stop, say, talk, which)
        finally:
            with self.cond:
                self.serving.discard(which)
                self.cond.notify_all()

    def _reply(self, ids, max_new, stop, say, talk=None, which=None):
        """Reads `ids` and writes up to `max_new` tokens of conversation `talk` (the one at work); `which`: it is a turn, of that number."""
        talk = talk or self._work()
        tell = (lambda item: say({"conversation": which, **item})) if which is not None else say
        if not ids and talk.pending is None:
            return say({"error": "nothing to write on from: the conversation is empty"})
        if not 1 <= max_new <= 8192:
            return say({"error": "max_new is 1 to 8192"})
        new = ([] if talk.pending is None else [talk.pending]) + ids
        if ids:
            talk.queue = self._answer(new, talk)
        talk.read += new
        last, count, listening = None, 0, True
        while True:
            if last is not None:
                talk.read.append(last)
            last = talk.queue.pop(0) if talk.queue else self.fmt.im_end
            count += 1
            self.written += 1
            if self.delay:
                time.sleep(self.delay)
            if listening:
                try:
                    tell({"token": last})
                except OSError:
                    # the ring writes on to the end of the request when its caller has gone
                    listening = False
            if self.lose_after is not None and count >= self.lose_after:
                self.lose_after = None
                return self.new_ring()
            if last in stop or count >= max_new:
                break
        talk.pending = last
        tell({"done": True, "tokens": count, "stopped": last in stop, "first_ms": 0.0, "ms": 0.0, "positions": len(talk.read)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder with tokenizer.json and chat_template.jinja")
    parser.add_argument("--listen", default="127.0.0.1:7000")
    parser.add_argument("--delay-ms", type=float, default=0.0, help="a pause before each token it writes")
    parser.add_argument("--no-saves", action="store_true", help="as nodes started without --state-dir")
    parser.add_argument("--conversations", type=int, default=8, help="the conversations held at most, as the node program's --conversations (default %(default)s)")
    parser.add_argument("--key-file", metavar="FILE", help="ask for the PC's key in FILE (made if there is none), as the node program does with --converse-key-file")
    a = parser.parse_args()
    ring = FakeRing(QwenFormat(a.model), a.listen, a.delay_ms / 1000, not a.no_saves, key=local_key.load(a.key_file) if a.key_file else None,
                    conversations=a.conversations)
    print(f"stand-in ring on {ring.address} (known texts, no model)", flush=True)
    try:
        ring.serve()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
