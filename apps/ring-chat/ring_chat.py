"""The OpenAI chat protocol on one side, the Qwen ring on the other: chat programs and coding agents point at it.

Run it on the first node's PC, beside `qwen-ring-node --converse`, or on a PC whose `qwen-ring-supervisor` was given
`--converse` (it finds out by itself which of the two answers):

    python ring_chat.py --model MODEL_FOLDER --ring 127.0.0.1:7000

MODEL_FOLDER holds tokenizer.json and chat_template.jinja of the model's revision. It listens on a loopback address
only, answers up to `--slots` requests at once (each with a conversation of its own on the ring: `slots.py`; `--slots 1`
answers one at a time), lets an answer run until the model ends it or the context is full (unless a limit is asked),
closes a thinking that goes round in circles so that the model answers and stops an answer that does (`loop_brake.py`;
`--no-loop-brake`: not), and writes no text of the conversations in its log. Beside the chat protocol it
says how the ring is doing (`GET /ring/status`, numbers and no text) and takes the administration's actions
(`POST /ring/admin`): the screen `/ring` of the coding agent (`pi/ring_screen.ts`) uses both. With `--save-talks DIR`
(nodes started with `--state-dir`) the conversations are kept on disk and not read again after a restart; stop it with
Ctrl+C, before the ring, so that it saves.

A key keeps other accounts' programs of this PC out (`local_key.py`, roadmap R1): unless told otherwise it uses the PC's
own, made in this account's folder if there is none, as the key that callers of this interface must send (`Authorization:
Bearer KEY`; `RING_CHAT_KEY` names another for the callers, if set) and that it offers the ring's conversation port first.
`--no-key`: none of it, for trials.
"""

import argparse
import hmac
import json
import os
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import local_key
import sampling
from conversation import MOST_CONTEXT, SAVE_EVERY, Conversation, TooLong
from qwen_format import BadRequest, QwenFormat
from ring_link import RingError, RingLink, RingProbe, RingRefused, address_text, loopback
from slots import Pool
from talk_saves import TalkSaves, fingerprint

MOST_BODY = 32 << 20
# the most conversations at once: the node program holds 8 unless told (`--conversations`), the same on every node; a
# supervisor starts it with 64, and gives each PC's programs 8 numbers of their own
MOST_SLOTS = 8
# the longest a stream stays silent while the ring writes what cannot be shown yet (a tool call is given whole): a
# caller gives up on a silent stream, pi after 300 s
QUIET = 15.0
LOCAL_NAMES = ("127.0.0.1", "localhost", "::1")
# whether an idle ring answers is asked again after this long, not at every look at its state
PROBE_EVERY = 2.0
# what the administration can ask: what works today. "join" and "leave" go to this PC's supervisor: this PC takes a place
# in the rings it forms from now on, or only asks
ACTIONS = ("restart", "save", "delete_saves", "join", "leave")
# the longest wait for the supervisor's answer to "join" or "leave" (it looks at the free disk and writes its configuration)
ROLE_SILENCE = 30.0


def log(text):
    print(time.strftime("%H:%M:%S"), text, file=sys.stderr, flush=True)


class Interface(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, listen, talk, name="qwen3.6-35b-a3b", max_tokens=None, key=None, sample="model"):
        """`talk`: the conversations the requests are answered with, a `Pool` or one `Conversation`; `max_tokens`: the
        longest answer of a request that gives none (None: no limit but the room left in the context); `sample`: how the
        tokens are chosen, one of `sampling.MODES`."""
        host, port = loopback(listen)
        if ":" in host:
            self.address_family = socket.AF_INET6
        if sample not in sampling.MODES:
            raise ValueError(f"sample is one of {sampling.MODES}")
        self.talk, self.name, self.max_tokens, self.key, self.sample = talk, name, max_tokens, key, sample
        self.pool = talk if isinstance(talk, Pool) else Pool([talk])
        # chat requests taken and not yet answered, and whether the interface is on its way out
        self.coming, self.counting, self.stopping = 0, threading.Lock(), threading.Event()
        # whether the ring answers, asked beside its conversation; the last answer: (when, state, milliseconds, words, a
        # supervisor's status); and whether a supervisor is what answers (None: not found out yet)
        self.probe, self.probing, self.seen, self.supervised = RingProbe(self.pool.address, key=self.pool.key), threading.Lock(), None, None
        super().__init__((host, port), Request)

    def server_close(self):
        super().server_close()
        self.probe.close()

    def ring_state(self):
        """(what the ring does, a supervisor's status or None), found without disturbing it. A supervisor answers at any
        time; a first node alone is asked, with a line that changes nothing, only while the interface asks nothing else of
        it."""
        pool = self.pool
        with self.probing:
            if not pool.busy() and pool.dropped():
                self._look_again()
            may_ask = self.supervised is not False or not pool.busy()
            if may_ask and (self.seen is None or time.monotonic() - self.seen[0] >= PROBE_EVERY):
                self.seen = (time.monotonic(), *self.probe.ask())
                state, told = self.seen[1], self.seen[4]
                if told is not None or state == "ready":
                    self.supervised = told is not None
                elif pool.busy():
                    # a first node at work keeps the question waiting; a supervisor does not
                    self.supervised = False
                if told is not None:
                    # the conversation numbers this PC's supervisor gives it now
                    pool.see(told)
                    if pool.formed_other_than(told["ring"]["number"]) or pool.renumbered():
                        self._look_again()
            told = None
            if self.seen is not None:
                at, state, milliseconds, words, told = self.seen
                # of a ring at work only a supervisor can say that it is not there to work (forming, none, elsewhere)
                if not pool.busy() or (told is not None and state != "ready"):
                    return {"state": state, "checked_s_ago": round(time.monotonic() - at, 1), "answer_ms": milliseconds, "words": words}, told
            heard = pool.heard()
            return {"state": "busy", "heard_s_ago": None if heard is None else round(time.monotonic() - heard, 1)}, told

    def _look_again(self):
        """What the conversations hold against the ring there is now, unless something else is using them."""
        if self.pool.look_again():
            self.seen = None

    def status(self):
        """What the administration screen shows: numbers, the ring's words about its failures, and under a supervisor
        what it says of the ring and of the PCs (their names and addresses among it). No text of any conversation, and
        nothing about this PC's folders. With several conversations (`slots`): `now` is the request that began first and
        `working` all of them; `context_held` is the most any conversation holds (None: none is known)."""
        pool = self.pool
        ring, supervisor = self.ring_state()
        ring["reconnections"] = pool.reconnections()
        told = pool.meter.snapshot()
        saves = None
        if pool.saves is not None:
            saves = {"names": pool.saves.count, "recorded": len(pool.saves.recorded()),
                     "usable": pool.saves.listing(pool.current_talks())}
        now = time.monotonic()
        slots = [{"slot": number, "held": slot.holding(), "busy": slot.lock.locked(), "idle_s": round(now - slot.last_used, 1) if slot.last_used else None}
                 for number, slot in enumerate(pool.slots)]
        return {"interface": {"model": self.name, "context": pool.context, "save_talks": pool.saves is not None,
                              "save_instructions": pool.save_instructions, "slots": len(pool.slots), "loop_brake": pool.slots[0].loop_brake},
                "ring": ring, "supervisor": supervisor, "context_held": pool.holding(), "slots": slots, "saves": saves, **told}

    def administer(self, action):
        """What the administration screen asks, done only while the ring is free: (HTTP status, answer). The answer says
        `ok`; else `why` ("unknown", "no_saves", "busy", "nothing", "not_saved", "ring") and the ring's words. With several
        conversations the numbers are their sums."""
        pool = self.pool

        def no(status, why, words=None):
            return status, {"ok": False, "why": why, "words": words}

        if action not in ACTIONS:
            return no(400, "unknown")
        if action in ("join", "leave"):
            return self.take_part(action)
        if action != "restart" and pool.saves is None:
            return no(409, "no_saves")
        held = None if self.stopping.is_set() else pool.hold_all(1)
        if held is None:
            return no(409, "busy")
        started = time.monotonic()
        try:
            for slot in held:
                slot.look_again()
            if action == "restart":
                forgotten = [slot.forget() for slot in held]
                known = [tokens for tokens in forgotten if tokens is not None]
                done = {"forgotten": sum(known) if known else None}
            elif action == "save":
                holding = [slot for slot in held if slot.held]
                if not holding:
                    return no(409, "nothing")
                done = {"tokens": sum(len(slot.held) for slot in holding)}
                for slot in holding:
                    if not slot.save("asked on the administration screen"):
                        return no(502, "not_saved")
            else:
                deleted, left, words = pool.delete_saves()
                done = {"deleted": deleted, "left": left, "words": words}
        except RingError as why:
            return no(502, "ring", str(why))
        finally:
            pool.release_all(held)
            self.seen = None
        log(f"administration: {action}")
        return 200, {"ok": True, "seconds": round(time.monotonic() - started, 1), **done}

    def take_part(self, action):
        """"join" or "leave", asked of this PC's supervisor: whether this PC takes a place in the rings it forms from now on
        (its files are copied to it first: about 11 GB), or only asks. What runs is not stopped for it: a PC that leaves
        ends its node when the supervisors form the next ring. The answer: `guest` (this PC only asks now), `changed`,
        `kept` (written in the supervisor's configuration, for its next start) and the supervisor's words; or `why`
        "no_supervisor" (a first node alone was found), "refused" (the supervisor's words say why) or "ring"."""
        _, told = self.ring_state()
        if told is None:
            return 409, {"ok": False, "why": "no_supervisor", "words": None}
        link = RingLink(address_text(self.pool.address), silence=ROLE_SILENCE, key=self.pool.key)
        try:
            said = link.supervisor(action)
        except RingRefused as why:
            return 409, {"ok": False, "why": "refused", "words": str(why)}
        except RingError as why:
            return 502, {"ok": False, "why": "ring", "words": str(why)}
        finally:
            link.close()
        with self.probing:
            self.seen = None
        log(f"administration: {action}")
        return 200, {"ok": True, "guest": said.get("guest"), "changed": said.get("changed"), "kept": said.get("kept"), "words": said.get("why")}

    def handle_error(self, request, client_address):
        log(f"a request failed: {sys.exc_info()[1]!r}")

    def count(self, by):
        with self.counting:
            self.coming += by

    def save_if_idle(self):
        """After an answer: each conversation to the nodes' disks, if no request is coming or waiting and enough of it is
        in no save."""
        pool = self.pool
        for slot in pool.slots:
            if self.coming or self.stopping.is_set():
                return
            if not slot.lock.acquire(blocking=False):
                continue
            try:
                if not self.coming and not self.stopping.is_set():
                    slot.checkpoint()
            finally:
                pool.release(slot)

    def stop(self):
        """Ends the answers being written at their next piece, and saves the conversations held."""
        self.stopping.set()
        pool = self.pool
        if pool.saves is None:
            return
        for slot in pool.slots:
            # in short waits, so that a second Ctrl+C is heard
            while not slot.lock.acquire(timeout=1):
                pass
            try:
                slot.checkpoint(stopping=True)
            finally:
                pool.release(slot)


class Request(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ring-chat"
    sys_version = ""

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, status, message, code=None, kind="invalid_request_error"):
        self._send(status, {"error": {"message": message, "type": kind, "code": code}})

    def _allowed(self):
        """A program on this PC, not a web page: a page's request carries its origin, and one led here by a name that
        resolves to this PC carries that name."""
        host = self.headers.get("Host", "")
        name = host[1: host.find("]")] if host.startswith("[") else host.split(":")[0]
        if name.lower() not in LOCAL_NAMES:
            self._refuse(403, "only requests addressed to this PC are taken")
        elif self.headers.get("Origin") is not None:
            self._refuse(403, "requests from web pages are not taken")
        elif self.server.key and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {self.server.key}".encode()):
            self._refuse(401, "wrong or missing key")
        else:
            return True
        return False

    def do_GET(self):
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path in ("/v1/models", "/models"):
            context = self.server.pool.context
            self._send(200, {"object": "list", "data": [{"id": self.server.name, "object": "model", "owned_by": "ring",
                                                          "context_window": context, "max_model_len": context}]})
        elif path == "/health":
            self._send(200, {"ok": True})
        elif path == "/ring/status":
            self._send(200, self.server.status())
        else:
            self._refuse(404, "unknown path")

    def do_POST(self):
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MOST_BODY:
            return self._refuse(413, f"the body has a length, at most {MOST_BODY} bytes")
        # read before anything is refused: closing with the body unread can lose the refusal on its way
        raw = self.rfile.read(int(length))
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path not in ("/v1/chat/completions", "/chat/completions", "/ring/admin"):
            return self._refuse(404, "unknown path")
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return self._refuse(415, "the body is application/json")
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._refuse(400, "the body is not a JSON object")
        if path == "/ring/admin":
            return self._send(*self.server.administer(body.get("action")))
        self.server.count(1)
        try:
            self._chat(body)
        finally:
            self.server.count(-1)
            if self.server.pool.saves is not None:
                # beside this thread, which closes the connection: a caller must not wait for the disks
                threading.Thread(target=self.server.save_if_idle, daemon=True).start()

    def _chat(self, body):
        if body.get("n") not in (None, 1):
            return self._refuse(400, "one answer a request (n = 1)")
        tools = body.get("tools") or None
        if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
            return self._refuse(400, "tools is a list")
        if body.get("tool_choice") == "none":
            tools = None
        kwargs = body.get("chat_template_kwargs")
        thinking = (kwargs if isinstance(kwargs, dict) else {}).get("enable_thinking", body.get("enable_thinking", True))
        thinking = thinking is not False and body.get("reasoning_effort") != "none"
        # with no limit asked or set, an answer ends where the model ends it, at the latest when the context is full
        most = body.get("max_completion_tokens") or body.get("max_tokens") or self.server.max_tokens or self.server.pool.context
        if not isinstance(most, int) or most < 1:
            return self._refuse(400, "max_tokens is a positive number")
        try:
            sample = sampling.choose(body, thinking, self.server.sample)
        except sampling.Unusable as why:
            return self._refuse(400, str(why))
        try:
            request = self.server.pool.prepare(body.get("messages"), tools, thinking)
        except BadRequest as why:
            return self._refuse(400, str(why))
        except TooLong as why:
            self.server.pool.meter.too_long()
            return self._refuse(400, str(why), code="context_length_exceeded")
        request["sample"] = sample
        if body.get("stream"):
            options = body.get("stream_options")
            self._stream(request, most, bool(isinstance(options, dict) and options.get("include_usage")))
        else:
            self._whole(request, most)

    def _gone(self):
        """Whether the caller has closed the connection."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _answer(self, request, most, on_event, cancelled, waiting):
        """A request has a conversation of the ring to itself (one of `--slots`); if all are at work it waits for one. `None`
        if the caller left while waiting for it, or the interface is stopping."""
        pool = self.server.pool
        slot = pool.acquire(request["ids"], cancelled, waiting)
        if slot is None:
            return None
        try:
            if self.server.stopping.is_set():
                return None
            result = slot.answer(request, most, on_event, cancelled)
        finally:
            pool.release(slot)
        log(f"prompt {result.prompt_tokens} tokens ({result.reused_tokens} already held), wrote {result.completion_tokens}, "
            f"{'cancelled' if result.cancelled else result.finish}, {result.seconds:.1f} s ({result.first_seconds:.1f} s to the first token)"
            + ("" if request.get("sample") is None else f"; {sampling.describe(request['sample'])}")
            + ("" if result.loop is None else f"; the thinking was closed after {result.loop[1]} tokens of it, a block of {result.loop[0]} tokens over and over")
            + ("" if result.cut is None else f"; the answer was stopped after {result.cut[1]} tokens of it, a block of {result.cut[0]} tokens over and over"))
        return result

    def _usage(self, result):
        return {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": result.reused_tokens}}

    def _call(self, call):
        name, arguments = call
        return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}

    def _whole(self, request, most):
        try:
            result = self._answer(request, most, None, lambda: self.server.stopping.is_set() or self._gone(), lambda: None)
        except RingError as why:
            log(f"the ring failed: {why}")
            return self._refuse(502, f"the ring failed: {why}", kind="api_error")
        if result is None or result.cancelled:
            self.close_connection = True
            return
        message = {"role": "assistant", "content": result.content or (None if result.calls else ""), "reasoning_content": result.reasoning}
        if result.calls:
            message["tool_calls"] = [self._call(c) for c in result.calls]
        self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()), "model": self.server.name,
                         "choices": [{"index": 0, "message": message, "finish_reason": result.finish}], "usage": self._usage(result)})

    def _stream(self, request, most, with_usage):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        lost, calls, said, writing = [False], [0], [time.monotonic()], threading.Lock()
        head = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion.chunk", "created": int(time.time()), "model": self.server.name}

        # it never raises: the ring's answer is read to its end even when nobody listens
        def write(text):
            with writing:
                said[0] = time.monotonic()
                if not lost[0]:
                    try:
                        self.wfile.write(text.encode())
                        self.wfile.flush()
                    except OSError:
                        lost[0] = True

        def data(item):
            write(f"data: {json.dumps(item, ensure_ascii=False)}\n\n")

        def delta(value, finish=None):
            data({**head, "choices": [{"index": 0, "delta": value, "finish_reason": finish}]})

        def event(kind, value):
            if kind == "reading":
                write(f": reading, {value} tokens held\n\n")
            elif kind == "writing":
                if time.monotonic() - said[0] >= QUIET:
                    write(f": writing, {value} tokens\n\n")
            elif kind == "reasoning":
                delta({"reasoning_content": value})
            elif kind == "content":
                delta({"content": value})
            elif kind == "tool_call":
                delta({"tool_calls": [{"index": calls[0], **self._call(value)}]})
                calls[0] += 1

        # the ring can be silent for longer than a caller waits: a ring being formed, the nodes' disks
        answered = threading.Event()

        def alive():
            while not answered.wait(min(1.0, QUIET)):
                if time.monotonic() - said[0] >= QUIET:
                    write(": the ring has not answered yet\n\n")

        delta({"role": "assistant", "content": ""})
        beside = threading.Thread(target=alive, daemon=True)
        beside.start()
        failed = result = None
        try:
            result = self._answer(request, most, event, lambda: lost[0] or self.server.stopping.is_set() or self._gone(),
                                  lambda: write(": waiting for the ring\n\n"))
        except RingError as why:
            failed = why
        finally:
            # nothing is written beside once the answer's end is
            answered.set()
            beside.join()
        if failed is not None:
            log(f"the ring failed: {failed}")
            data({"error": {"message": f"the ring failed: {failed}", "type": "api_error"}})
            return
        if result is None or result.cancelled:
            return
        delta({}, result.finish)
        if with_usage:
            data({**head, "choices": [], "usage": self._usage(result)})
        write("data: [DONE]\n\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder with tokenizer.json and chat_template.jinja")
    parser.add_argument("--ring", required=True, help="the first node's --converse address (loopback)")
    parser.add_argument("--listen", default="127.0.0.1:8080", help="where to listen (loopback only; default %(default)s)")
    parser.add_argument("--name", default="qwen3.6-35b-a3b", help="the model's name in the protocol")
    parser.add_argument("--context", type=int, default=MOST_CONTEXT, help="the longest conversation, in tokens (default %(default)s, the model's own; a limit, not memory taken at the start)")
    parser.add_argument("--max-tokens", type=int, help="the longest answer of a request that gives none; unless given, none but the room left in the context: an answer ends where the model ends it")
    parser.add_argument("--chunk", type=int, default=16, help="tokens asked of the ring at a time; an answer is cancelled between two (default %(default)s)")
    parser.add_argument("--slots", type=int, default=4, help=f"the requests answered at once, each with a conversation of its own on the ring, 1 to {MOST_SLOTS}: needs a node program that serves "
                                                              "turns (PERF-324), and at least this many conversations held (its --conversations, 8 unless told); 1 answers one at a time (default %(default)s)")
    parser.add_argument("--save-instructions", action="store_true", help="keep what was read of the instructions on the nodes' disks (nodes started with --state-dir)")
    parser.add_argument("--key-env", default="RING_CHAT_KEY", help="environment variable holding the key callers must send, if set; otherwise it is the PC's key (default %(default)s)")
    parser.add_argument("--key-file", metavar="FILE", help="the PC's key (64 hexadecimal digits; made if there is none): this account's own file unless given")
    parser.add_argument("--no-key", action="store_true", help="no key: any program of this PC may use the interface, and none is offered to the ring")
    parser.add_argument("--no-loop-brake", action="store_true", help="leave a thinking that goes round in circles (one block written three times in a row) to run to the answer's limit, "
                                                                     "instead of closing it so that the model answers, and an answer that does too, instead of "
                                                                     "stopping it (loop_brake.py); for trials")
    parser.add_argument("--sample", choices=sampling.MODES, default="model",
                        help="how the tokens are chosen: greedy, the likeliest, whatever a request asks; model, drawn as the model card advises (thinking: temperature 0.6, top-p 0.95, "
                             "top-k 20; no thinking: 0.7, 0.8, 20; no presence penalty), a request's own temperature, top_p, top_k and seed replacing them (default %(default)s: "
                             "on the ring of 16 no cost in speed over 1,024 tokens, PERF-365, about 9%% over long thinkings and no loops in 22, PERF-366; sampling.py)")
    parser.add_argument("--save-talks", metavar="DIR", help="keep whole conversations on the nodes' disks (nodes started with --state-dir), and what the interface needs to take them back in DIR on this PC: both hold the text")
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY, help="with --save-talks: save after an answer when this many tokens held are in no save (default %(default)s)")
    parser.add_argument("--save-slots", type=int, default=4, help="with --save-talks: the names reused on the nodes' disks, each at most one conversation (default %(default)s)")
    a = parser.parse_args(argv)
    if not 1 <= a.chunk <= 8192 or not 1024 <= a.context <= MOST_CONTEXT or (a.max_tokens is not None and a.max_tokens < 1):
        parser.error(f"--chunk is 1 to 8192, --context 1024 to {MOST_CONTEXT}, --max-tokens at least 1")
    if not 256 <= a.save_every <= MOST_CONTEXT or not 2 <= a.save_slots <= 16:
        parser.error("--save-every is 256 to 262144, --save-slots 2 to 16")
    if not 1 <= a.slots <= MOST_SLOTS:
        parser.error(f"--slots is 1 to {MOST_SLOTS}")
    try:
        # the PC's key: made here if no program has made it yet
        pc_key = None if a.no_key else local_key.load(a.key_file)
        fmt = QwenFormat(a.model)
        saves = TalkSaves(a.save_talks, fingerprint(a.model), a.save_slots) if a.save_talks else None
        talk = Pool.open(a.ring, pc_key, fmt, a.slots, context=a.context, chunk=a.chunk, save_instructions=a.save_instructions, log=log,
                         saves=saves, save_every=a.save_every, loop_brake=not a.no_loop_brake)
        interface = Interface(a.listen, talk, a.name, a.max_tokens, os.environ.get(a.key_env) or pc_key, a.sample)
    except (ValueError, OSError) as why:
        parser.error(str(why))

    # a stop asked by the system saves as Ctrl+C does (SIGBREAK is Windows' Ctrl+Break)
    def interrupt(*ignored):
        raise KeyboardInterrupt

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    log(f"listening on http://{a.listen}/v1 for the ring at {a.ring}" + (", with a key" + (" of its own" if os.environ.get(a.key_env) else " (the PC's)") if interface.key else ", without a key: any program of this PC may use it"))
    log("sampling settings in requests are ignored: the ring takes the likeliest token" if a.sample == "greedy" else
        "tokens are drawn as the model card advises, or as a request asks (--sample greedy: always the likeliest)")
    if a.no_loop_brake:
        log("a thinking or an answer that goes round in circles is left to run to the answer's limit (--no-loop-brake)")
    log(f"{a.slots} conversation{'s' if a.slots > 1 else ''} at once" + ("" if a.slots == 1 else ", the ring asked in turns"))
    if saves is not None:
        log(f"conversations are kept on the nodes' disks, {len(saves.slots)} usable now; stop with Ctrl+C, before the ring")
    try:
        interface.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            interface.stop()
        except KeyboardInterrupt:
            log("stopped without waiting for the save")
        interface.server_close()


if __name__ == "__main__":
    main()
