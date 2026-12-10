"""The ring's conversation requests, one JSON object a line over TCP: the first node's (`qwen-ring-node --converse ADDR`),
or a supervisor's (`qwen-ring-supervisor --converse ADDR`), which passes them to the first node of the ring it has formed
and answers by itself what that ring is.

Only a loopback address is taken. With a key (`local_key.py`, the PC's own) a connection offers it first, as a line
`{"key": "..."}` that nothing answers: a port that has the key refuses the others, and one that has none leaves the line out.
"""

import ipaddress
import json
import select
import socket
import time

from local_key import NEEDS, WRONG

# the longest wait for a line of the ring: a supervisor lets a request wait up to an hour for a ring that is on its way
# (being formed, or the files for one being copied: PERF-353), and the first answer comes after that
SILENCE = 3720.0
# the least silence allowed while the nodes save or load: they themselves wait up to 600 s for the slowest disk, after
# the first node has done its own part
DISK_SILENCE = 900.0
# the words of a supervisor that ends the connection with them: the ring it passed requests to is gone, or there is none
# to pass them to. Either way nothing of the conversation is held there
LOST = ("the ring ended before the answer was complete", "there is no ring to ask")
# a line both programs answer at once, beside any conversation, changing nothing: a supervisor with what it knows (any
# object that says `"supervisor": "status"`); a first node with a refusal, before any other node hears of it (a turn takes
# no "supervisor", and none is numbered -1)
ASKED_BESIDE = {"supervisor": "status", "turn": -1}


class RingError(Exception):
    """The ring refused a request, or the connection to it failed."""


class RingRefused(RingError):
    """The ring answered that it will not: it holds what it held."""


def loopback(address):
    """`host:port` resolved, refused unless every address of the host is a loopback address."""
    host, separator, port = address.rpartition(":")
    host = host.strip("[]")
    if not separator or not host or not port.isdigit():
        raise ValueError(f"an address is host:port, not {address!r}")
    found = {info[4][0] for info in socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)}
    if not found or not all(ipaddress.ip_address(a.split("%")[0]).is_loopback for a in found):
        raise ValueError(f"{address} is not a loopback address")
    return host, int(port)


def address_text(address):
    """(host, port) as `host:port`, which `RingLink` takes."""
    host, port = address
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def standing(told):
    """What a supervisor's status says of asking its ring on this PC: ("ready" | "forming": being formed, or the files
    for one on their way: a request waits | "none": a request waits a while and is refused | "elsewhere": the first node
    is on another PC and this supervisor does not pass requests there (one that does says `"forwards": true`); the
    supervisor's reason, or None)."""
    ring = told["ring"]
    if ring["state"] == "starting" or ring.get("coming"):
        return "forming", ring["why"]
    if ring["state"] != "complete":
        return "none", ring["why"]
    first = next((pc for pc in told["pcs"] if pc["place"] == 0), None)
    if first is not None and not first["here"] and not told.get("forwards"):
        return "elsewhere", f"the first node of the ring is on {first['name']}"
    return "ready", None


def first_conversation(told):
    """The first of the conversation numbers this PC's programs ask the first node with (a supervisor gives each PC a
    block of its own, so that the programs of two PCs never take the same conversation); 0 without one (a first node
    alone, or a supervisor that gives none)."""
    block = told.get("conversations") if isinstance(told, dict) else None
    first = block.get("first") if isinstance(block, dict) else None
    return first if isinstance(first, int) and not isinstance(first, bool) and first >= 0 else 0


class RingLink:
    """One connection to the ring. A first node takes the turns of several connections together; its other requests (those
    that work on the conversation at work) are one connection's at a time, from the first until the connection closes."""

    def __init__(self, address, silence=SILENCE, key=None, home=None):
        """`home`: the conversation every connection puts to work first (`{"conversation": home}`), for the requests of a
        single conversation (`append`, `mark`, ...) under a supervisor that gives this PC numbers of its own: the first node's
        conversation at work is the last one any connection put to work, another PC's perhaps. None: the one at work."""
        self.address = loopback(address)
        self.silence = silence
        # the PC's key, offered first on every connection (None: nothing is offered)
        self.key = key
        self.home = home
        self.socket = self.lines = None
        # the connections made, and when the ring last said a line (`time.monotonic`)
        self.opened, self.heard = 0, None
        # the question beside (`ring_number`), the connection during which no supervisor answered it, and what a supervisor
        # last said there (None: nothing yet)
        self.beside, self.alone, self.told = None, None, None

    def close(self):
        if self.socket is not None:
            try:
                self.lines.close()
                self.socket.close()
            except OSError:
                pass
        self.socket = self.lines = None
        if self.beside is not None:
            self.beside.close()
        # the next connection puts to work the conversation this PC's supervisor gives it now
        if self.home is not None and self.told is not None:
            self.home = first_conversation(self.told)

    def renumbered(self, look=False):
        """Whether this PC's supervisor gives it another conversation than the one this connection works on. `look`: the
        supervisor is asked first."""
        if look and self.home is not None:
            self.ring_number()
        return self.home is not None and self.told is not None and first_conversation(self.told) != self.home

    def _say(self, request, silence=None):
        if self.socket is None:
            self.socket = socket.create_connection(self.address, timeout=min(10, silence or self.silence))
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.lines = self.socket.makefile("r", encoding="utf-8", newline="\n")
            self.opened += 1
            if self.key:
                self.socket.sendall((json.dumps({"key": self.key}) + "\n").encode())
            if self.home is not None:
                self.socket.settimeout(silence or self.silence)
                self.socket.sendall((json.dumps({"conversation": self.home}) + "\n").encode())
                line, item = self._hear()
                if not (isinstance(item, dict) and item.get("ok")):
                    raise RingError(f"the ring did not put this PC's conversation {self.home} to work: {line}")
        self.socket.settimeout(silence or self.silence)
        self.socket.sendall((json.dumps(request) + "\n").encode())

    def _hear(self):
        """The next line, and what it holds."""
        line = self.lines.readline()
        if not line:
            raise RingError("the ring closed the connection")
        self.heard = time.monotonic()
        return line.strip()[:200], json.loads(line)

    def _ask(self, request, on_token=None, silence=None):
        """Sends a request and reads its answers up to the one that ends it. `silence`: the longest wait between two
        lines, if not the link's."""
        done = False
        try:
            self._say(request, silence)
            while True:
                line, item = self._hear()
                if "error" in item:
                    if str(item["error"]).startswith((NEEDS, WRONG)):
                        raise RingError(f"the ring's port did not take the PC's key: {item['error']}")
                    if str(item["error"]).startswith(LOST):
                        raise RingError(item["error"])
                    done = True
                    raise RingRefused(item["error"])
                if "token" in item:
                    if on_token is not None:
                        on_token(item["token"])
                    continue
                if "done" in item or "ok" in item:
                    done = True
                    return item
                raise RingError(f"the ring said something unknown: {line}")
        except (OSError, ValueError) as why:
            raise RingError(f"the connection to the ring failed: {why}") from why
        finally:
            # a request left half read would give its lines to the next one
            if not done:
                self.close()

    def status(self):
        """Asks what answers beside the conversation (`ASKED_BESIDE`): a supervisor's status, or None from a first node
        alone."""
        done = False
        try:
            self._say(ASKED_BESIDE)
            line, item = self._hear()
            if isinstance(item, dict) and str(item.get("error", "")).startswith((NEEDS, WRONG)):
                raise RingError(f"the ring's port did not take the PC's key: {item['error']}")
            if isinstance(item, dict) and "error" in item:
                done = True
                return None
            if isinstance(item, dict) and item.get("supervisor") == "status" and "ring" in item:
                done = True
                return item
            raise RingError(f"the ring said something unknown: {line}")
        except (OSError, ValueError) as why:
            raise RingError(f"the connection to the ring failed: {why}") from why
        finally:
            if not done:
                self.close()

    def supervisor(self, word):
        """What a supervisor answers to `{"supervisor": word}`: "join" (this PC takes a place in rings from now on) or
        "leave" (it only asks). RingRefused with its words where it will not (or where a first node alone was asked)."""
        done = False
        try:
            self._say({"supervisor": word})
            line, item = self._hear()
            if isinstance(item, dict) and str(item.get("error", "")).startswith((NEEDS, WRONG)):
                raise RingError(f"the ring's port did not take the PC's key: {item['error']}")
            if isinstance(item, dict) and "error" in item:
                done = True
                raise RingRefused(item["error"])
            if isinstance(item, dict) and item.get("supervisor") == word:
                done = True
                return item
            raise RingError(f"the ring said something unknown: {line}")
        except (OSError, ValueError) as why:
            raise RingError(f"the connection to the ring failed: {why}") from why
        finally:
            if not done:
                self.close()

    def ring_number(self):
        """The number of the ring a supervisor has now (it counts those it forms), asked on a second connection; None
        without a supervisor, or if it did not say. A first node alone is asked once a connection."""
        if self.alone == self.opened:
            return None
        if self.beside is None:
            self.beside = RingProbe(self.address, key=self.key)
        state, _, _, told = self.beside.ask()
        if told is None:
            if state == "ready":
                self.alone = self.opened
            return None
        self.told = told
        return told["ring"]["number"]

    def dropped(self):
        """Whether this connection is of no use any more, with nothing asked of it: the other side has closed it (the node
        ended, or a supervisor formed another ring), or said something nobody asked."""
        held = self.socket
        if held is None:
            return False
        try:
            return bool(select.select([held], [], [], 0)[0])
        except (OSError, ValueError):
            return True

    def append(self, ids, max_new, stop, on_token, sample=None):
        """Reads `ids`, then writes up to `max_new` tokens; `sample`: how they are drawn (`sampling.choose`), None for the
        likeliest."""
        request = {"append": ids, "max_new": max_new, "stop": stop}
        if sample is not None:
            request["sample"] = sample
        return self._ask(request, on_token)

    def read(self, ids):
        return self._ask({"read": ids})

    def turn(self, conversation, ids, max_new, stop, on_token, sample=None):
        """A turn of conversation `conversation`, for a first node that serves the turns of several connections together: the ids
        added (none: it writes on from its last turn), then up to `max_new` tokens, drawn as `sample` says (None: the
        likeliest). One turn at a time on a connection."""
        request = {"turn": conversation, "max_new": max_new, "stop": stop}
        if ids:
            request["append"] = ids
        if sample is not None:
            request["sample"] = sample
        return self._ask(request, on_token)

    def switch(self, conversation):
        """The conversation the requests below work on (a new, empty one if there is none of that number)."""
        return self._ask({"conversation": conversation})

    def mark(self):
        return self._ask({"mark": True})

    def back(self, mark):
        return self._ask({"back": mark})

    def reset(self):
        return self._ask({"reset": True})

    def save(self, name):
        return self._ask({"save": name}, silence=max(self.silence, DISK_SILENCE))

    def load(self, name):
        return self._ask({"load": name}, silence=max(self.silence, DISK_SILENCE))


class RingProbe:
    """Whether the ring answers, and under a supervisor which ring it is, asked over a connection of its own with a line
    that changes nothing (`ASKED_BESIDE`). A supervisor answers it at any time. A first node alone answers it beside the
    turns of others, but while it obeys a request of the conversation at work the answer waits, so it is asked when
    nothing else is; it needs a node program that serves turns of several connections (PERF-324 on)."""

    def __init__(self, address, wait=3.0, key=None):
        """`address`: the ring's, as (host, port); `key`: the PC's, if it is to be offered."""
        self.address, self.wait, self.link, self.key = address, wait, None, key

    def ask(self):
        """(state, the milliseconds to the answer or None, what went wrong or why not "ready", or None, a supervisor's
        status or None). The state is "ready", "silent" (connected, no answer in time), "gone" (no connection), or under a
        supervisor "forming", "none" or "elsewhere" (`standing`)."""
        if self.link is None:
            self.link = RingLink(address_text(self.address), silence=self.wait, key=self.key)
        for again in (False, True):
            old = self.link.socket is not None
            started = time.monotonic()
            try:
                told = self.link.status()
            except RingError as failed:
                if isinstance(failed.__cause__, TimeoutError):
                    return "silent", None, str(failed), None
                # a connection kept from before may be of a ring that has ended since: once more, with a new one
                if old and not again:
                    continue
                return "gone", None, str(failed), None
            milliseconds = round((time.monotonic() - started) * 1000, 1)
            state, words = ("ready", None) if told is None else standing(told)
            return state, milliseconds, words, told

    def close(self):
        if self.link is not None:
            self.link.close()
