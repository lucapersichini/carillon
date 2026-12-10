"""What the interface can say about the ring from outside it: counts, speeds, what is under way and what went wrong.

Numbers, and the ring's own words when it fails: never any text of a conversation. The times are the interface's: a
reading speed includes the network, the nodes' waits and making the first token. The ring says nothing here about its
nodes.
"""

import collections
import contextlib
import statistics
import threading
import time

from ring_link import RingError

# the finished requests the recent figures are of, and the failures remembered
KEPT = 20
FAULTS_KEPT = 5
# below these a speed says more about one round than about reading or writing: none is given
LEAST_READ, LEAST_WRITTEN = 256, 8
# the longest of the ring's words kept about a failure
LONGEST_WORDS = 300


def _rate(tokens, seconds):
    return round(tokens / seconds, 1) if seconds > 0 else None


class _Work:
    """A request that has the ring."""

    def __init__(self, prompt, most, now, slot=None):
        self.prompt, self.most, self.started, self.slot = prompt, most, now, slot
        # tokens the ring already held, new ones read so far, tokens written
        self.reused = self.read = self.written = 0
        # when reading began and when the first token came
        self.reading_from = self.first = None

    def numbers(self, ended):
        """The speeds of reading and writing up to `ended`."""
        read_s = None if self.reading_from is None else (ended if self.first is None else self.first) - self.reading_from
        write_s = None if self.first is None else ended - self.first
        return {
            "prompt": self.prompt, "reused": self.reused, "read": self.read, "written": self.written,
            "seconds": round(ended - self.started, 2),
            "first_token_s": None if self.first is None else round(self.first - self.started, 2),
            "read_s": read_s, "write_s": write_s,
            "read_per_s": _rate(self.read, read_s) if read_s is not None and self.read >= LEAST_READ else None,
            # the first token ends the reading: the others are the writing
            "write_per_s": _rate(self.written - 1, write_s) if write_s is not None and self.written >= LEAST_WRITTEN else None,
        }


class Meter:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.started = clock()
        # the requests at work, the one that began first first: one, unless the ring serves several conversations together
        self.works = []
        # what the nodes do with their disks now: (what, since when)
        self.disk = None
        self.waiting = 0
        self.finished = collections.deque(maxlen=KEPT)
        # `loops_closed`: thinkings closed by the loop brake (`loop_brake.py`); `loops_cut`: answers it stopped
        self.totals = dict.fromkeys(("requests", "cancelled", "failed", "too_long", "read", "reused", "written",
                                     "saved", "not_saved", "taken_back", "loops_closed", "loops_cut"), 0)
        self.last_save = None
        self.fault_count = 0
        self.faults = collections.deque(maxlen=FAULTS_KEPT)

    # a request. Each call names the request (what `begin` gave); without one it is the latest to begin, which is the only
    # one where a single conversation is served

    def begin(self, prompt, most, slot=None):
        """A request begins; `slot`: which conversation of the interface it is (None: there is one). What to name it by."""
        work = _Work(prompt, most, self.clock(), slot)
        with self.lock:
            self.works.append(work)
        return work

    def _named(self, work):
        return work if work is not None else (self.works[-1] if self.works else None)

    def reading(self, reused, work=None):
        """Reading begins: the ring holds `reused` tokens of the prompt."""
        with self.lock:
            work = self._named(work)
            if work is not None:
                work.reused = reused
                if work.reading_from is None:
                    work.reading_from = self.clock()

    def read(self, count, work=None):
        with self.lock:
            work = self._named(work)
            if work is not None:
                work.read += count

    def token(self, work=None):
        with self.lock:
            work = self._named(work)
            if work is None:
                return
            if work.first is None:
                work.first = self.clock()
                # what was left of the prompt went with the request that writes
                work.read = work.prompt - work.reused
            work.written += 1

    def progress(self, work):
        """The tokens the conversation of a request holds so far: those it had, those read and those written."""
        with self.lock:
            return work.reused + work.read + work.written

    def end(self, cancelled, finish, work=None):
        self._finish("cancelled" if cancelled else finish, work)

    def failed(self, why, work=None):
        """The request ended in an error. Only the ring's words are kept: another error's could hold text."""
        if isinstance(why, RingError):
            self.fault(str(why))
        elif isinstance(why, Exception):
            self.fault(f"the interface failed: {type(why).__name__}")
        self._finish("failed", work)

    def _finish(self, how, work):
        with self.lock:
            work = self._named(work)
            if work is None or work not in self.works:
                return
            self.works.remove(work)
            now = self.clock()
            self.finished.append({**work.numbers(now), "finish": how, "ended": now})
            self.totals["requests"] += 1
            if how in ("cancelled", "failed"):
                self.totals[how] += 1
            for key in ("read", "reused", "written"):
                self.totals[key] += getattr(work, key)

    def too_long(self):
        with self.lock:
            self.totals["too_long"] += 1

    def loop_closed(self):
        with self.lock:
            self.totals["loops_closed"] += 1

    def loop_cut(self):
        with self.lock:
            self.totals["loops_cut"] += 1

    def wait(self, by):
        """A request began (1) or stopped (-1) waiting for the ring."""
        with self.lock:
            self.waiting += by

    def fault(self, words):
        with self.lock:
            self.fault_count += 1
            self.faults.append((self.clock(), "".join(c if c.isprintable() else " " for c in words)[:LONGEST_WORDS]))

    # the nodes' disks

    @contextlib.contextmanager
    def on_disk(self, what):
        """While the nodes write or read their disks: `what` is "saving", "loading" or "deleting"."""
        with self.lock:
            self.disk = (what, self.clock())
        try:
            yield
        finally:
            with self.lock:
                self.disk = None

    def saved(self, tokens, seconds, node_bytes):
        with self.lock:
            self.totals["saved"] += 1
            self.last_save = {"tokens": tokens, "seconds": round(seconds, 1), "node_bytes": node_bytes, "ended": self.clock()}

    def not_saved(self):
        with self.lock:
            self.totals["not_saved"] += 1

    def taken_back(self):
        with self.lock:
            self.totals["taken_back"] += 1

    # what it all says

    def snapshot(self):
        with self.lock:
            now = self.clock()

            def live(one):
                told = one.numbers(now)
                phase = "writing" if one.first is not None else "reading" if one.reading_from is not None else "starting"
                told.update(phase=phase, most=one.most, to_read=max(0, one.prompt - one.reused))
                if one.slot is not None:
                    told["slot"] = one.slot
                return told

            working = [live(one) for one in self.works]
            disk = None if self.disk is None else {"what": self.disk[0], "seconds": round(now - self.disk[1], 1)}
            done = list(self.finished)
            reads = [r for r in done if r["read_per_s"] is not None]
            writes = [r for r in done if r["write_per_s"] is not None]
            firsts = [r["first_token_s"] for r in done if r["first_token_s"] is not None]

            def shown(record):
                kept = {k: v for k, v in record.items() if k not in ("ended", "read_s", "write_s")}
                if "ended" in record:
                    kept["seconds_ago"] = round(now - record["ended"], 1)
                return kept

            return {
                "uptime_s": round(now - self.started, 1),
                # the request that began first; every one at work, in that order (one, where a single conversation is served)
                "now": shown(working[0]) if working else None,
                "working": [shown(one) for one in working],
                "disk": disk,
                "waiting": self.waiting,
                "totals": dict(self.totals),
                "last": shown(done[-1]) if done else None,
                "recent": {"requests": len(done),
                           "read_per_s": _rate(sum(r["read"] for r in reads), sum(r["read_s"] for r in reads)) if reads else None,
                           "write_per_s": _rate(sum(r["written"] - 1 for r in writes), sum(r["write_s"] for r in writes)) if writes else None,
                           "first_token_s": round(statistics.median(firsts), 2) if firsts else None},
                "last_save": None if self.last_save is None else shown(self.last_save),
                "faults": {"count": self.fault_count, "latest": [{"seconds_ago": round(now - at, 1), "words": words} for at, words in self.faults]},
            }
