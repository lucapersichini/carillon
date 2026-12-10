"""Several conversations at once on one ring (`ring_chat.py --slots N`).

The first node serves the TURNS of several connections together (`{"turn": k, "append": [ids], "max_new": n, "stop": [ids]}`:
the ids are read in pieces beside the others' writing, then it writes; one turn at a time on a connection; each conversation k
keeps its own caches in the nodes, at most `--conversations` of them). Its other requests (`mark`, `back`, `save`, `load`,
`reset`, `read`, `conversation`) work on ONE conversation, the one at work: they are one connection's at a time, from its first
until it closes, and the node does them only while no turn is served, and what comes after one waits for it.

So this is how a slot (a `Conversation`, its own connection) asks:

- The turns of the conversation it holds go on the slot's own connection, a chunk of tokens each (`--chunk`; a caller that
  leaves is noticed between two). What is new in the request is in the first turn: a long text is read in one turn, beside the
  turns of the others, and cannot be cancelled while it is read.
- Everything else goes through ONE connection shared by the slots (`Control`), each time as `{"conversation": k}` and then the
  request, and only while the ring is had alone (`Gate`): no turn of ours under way, none begun. That connection is closed after
  each request, for the node gives those requests to one connection until it closes: the programs of other PCs ask the same
  first node (through their supervisors). A request that must have it
  (going back, starting a conversation again, a save or a load) waits for the turns under way, and the turns that come meanwhile
  wait for it, unless a long text is being read: that may take minutes, and what waits for it must not stop the others. A
  saved point after an answer is taken only if the ring can be had alone at once; else that answer has none, and going back
  to it reads again from an earlier point.

The node keeps these rules itself: a request of the second kind is not done while turns are served, so a mistake here costs time
and never the order. A turn whose caller has gone is written on by the ring to its end (a chunk), and what has the ring alone
waits for it there.

The conversation numbers are this PC's: a supervisor gives every PC a block of its own (`"conversations": {"first": n}` in its
status), and slot k asks with n + k, so that the conversations of two PCs' programs are never the same one. A first node alone
gives none: 0 on. Where the block changes (two PCs found to have the same), what each slot held under the old numbers is taken
as lost, and read again under the new ones.
"""

import collections
import contextlib
import threading
import time

from conversation import Conversation
from ring_link import RingError, RingLink, RingProbe, first_conversation, loopback
from ring_meter import Meter


class Numbers:
    """The first of this PC's conversation numbers on the ring, as a supervisor last said it (0 until one does)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.first, self.known = 0, False

    def see(self, told):
        """What a supervisor's status (or None) says of them."""
        if told is None:
            return
        with self.lock:
            self.first, self.known = first_conversation(told), True


class Gate:
    """Who has the ring: turns side by side, or one request that needs it alone."""

    def __init__(self):
        self.cond = threading.Condition()
        # the turns under way, how many of them are still reading a long text, whether one request has the ring alone, and how many wait for it
        self.turns, self.reading, self.alone, self.wanting = 0, 0, False, 0

    @contextlib.contextmanager
    def shared(self, reading=False):
        """A turn is under way. `reading`: it begins with a long text; it calls `read` on what it yields when it has been read."""
        turn = _Turn(self, reading)
        with self.cond:
            # a turn waits for a request that has the ring alone, and for those that wait for it - unless a long text is being read
            while self.alone or (self.wanting and not self.reading):
                self.cond.wait()
            self.turns += 1
            self.reading += bool(reading)
        try:
            yield turn
        finally:
            with self.cond:
                self.turns -= 1
                self.reading -= bool(turn.reading)
                self.cond.notify_all()

    @contextlib.contextmanager
    def exclusive(self, wait=True):
        """The ring alone; what it yields is whether the caller has it. Without `wait` that is only if it can be had at once."""
        with self.cond:
            if not wait and (self.turns or self.alone or self.wanting):
                got = False
            else:
                got = True
                self.wanting += 1
                try:
                    while self.turns or self.alone:
                        self.cond.wait()
                finally:
                    self.wanting -= 1
                self.alone = True
        try:
            yield got
        finally:
            if got:
                with self.cond:
                    self.alone = False
                    self.cond.notify_all()


class _Turn:
    def __init__(self, gate, reading):
        self.gate, self.reading = gate, bool(reading)

    def read(self):
        """The long text of this turn has been read: others need not go on beside it for it any more."""
        if not self.reading:
            return
        with self.gate.cond:
            if self.reading:
                self.reading = False
                self.gate.reading -= 1
                self.gate.cond.notify_all()


class Control:
    """The connection that the requests which work on the conversation at work go through, for all the slots, with the gate."""

    def __init__(self, address, key=None):
        self.link = RingLink(address, key=key)
        self.gate = Gate()

    def ask(self, conversation, name, *args, wait=True):
        """The answer of the ring to request `name` (a method of `RingLink`) on conversation `conversation`, done with the ring
        alone; None, without `wait`, if it could not be had at once."""
        with self.gate.exclusive(wait) as alone:
            if not alone:
                return None
            try:
                self.link.switch(conversation)
                return getattr(self.link, name)(*args)
            finally:
                # the node gives these requests to one connection until it closes: let go at once, the programs of other PCs ask it too
                self.link.close()

    def close(self):
        self.link.close()


class TurnRing:
    """What a `Conversation` asks of its ring (the methods of `RingLink`), for the conversation of slot `index` of a ring that
    serves turns: number `numbers.first + index`."""

    by_turns = True

    def __init__(self, link, index, control, numbers=None, long_text=1024):
        self.link, self.index, self.control, self.long_text = link, index, control, long_text
        self.numbers = numbers if numbers is not None else Numbers()
        # the first of this PC's numbers when this conversation was last asked (None: nothing held under any)
        self.first_used = None

    # what the interface reads of the connection
    address = property(lambda self: self.link.address)
    key = property(lambda self: self.link.key)
    opened = property(lambda self: self.link.opened)
    heard = property(lambda self: self.link.heard)

    @property
    def number(self):
        return self.numbers.first + self.index

    def renumbered(self, look=False):
        """Whether this PC's numbers changed since this conversation was asked: what it held is under other numbers.
        `look`: the supervisor is asked first which they are now."""
        if look and self.first_used is not None:
            self.ring_number()
        return self.first_used is not None and self.first_used != self.numbers.first

    def _asked(self):
        """The number to ask with now; refused if this PC's numbers changed in the middle of a request (where the
        supervisor gives this PC others while it is answered: the next request reads again under the new ones)."""
        if self.first_used is None:
            # a conversation begun, or begun again: the supervisor is asked which numbers are this PC's now
            self.ring_number()
        if self.renumbered():
            raise RingError("this PC's conversations were given other numbers on the ring")
        self.first_used = self.numbers.first
        return self.number

    def append(self, ids, max_new, stop, on_token, sample=None):
        number = self._asked()
        with self.control.gate.shared(len(ids) > self.long_text) as turn:
            def token(value):
                turn.read()
                on_token(value)

            return self.link.turn(number, ids, max_new, stop, token, sample=sample)

    def read(self, ids):
        return self.control.ask(self._asked(), "read", ids)

    def mark(self, wait=True):
        return self.control.ask(self._asked(), "mark", wait=wait)

    def back(self, mark):
        return self.control.ask(self._asked(), "back", mark)

    def reset(self):
        return self.control.ask(self._asked(), "reset")

    def save(self, name):
        return self.control.ask(self._asked(), "save", name)

    def load(self, name):
        return self.control.ask(self._asked(), "load", name)

    def close(self):
        self.link.close()
        self.first_used = None

    def dropped(self):
        return self.link.dropped()

    def ring_number(self):
        # only what the supervisor says now: what this link heard before may be older than what another slot heard since
        self.link.told = None
        found = self.link.ring_number()
        self.numbers.see(self.link.told)
        return found


class Pool:
    """The conversations of the interface, and which request goes to which. With one it is the single conversation of before."""

    def __init__(self, slots, control=None, numbers=None):
        self.slots, self.control, self.numbers = list(slots), control, numbers
        for slot in self.slots:
            slot.neighbours = [other for other in self.slots if other is not slot]
        # woken when a slot is let go
        self.changed = threading.Condition()
        # how long a request waits for a slot before the caller is told so and looked at (seconds)
        self.notice = 2.0

    @classmethod
    def open(cls, address, key, fmt, slots=1, **options):
        """The pool of `slots` conversations on the ring at `address`. With one, the ring is asked as a single conversation is
        (`append`, `mark`, `back`); with more, in turns beside each other."""
        # this PC's conversation numbers, if a supervisor answers now (a ring need not be there for that); else asked at the first request
        probe = RingProbe(loopback(address), key=key)
        try:
            told = probe.ask()[3]
        finally:
            probe.close()
        if slots == 1:
            # the first of them is put to work on every connection, where a supervisor gives them
            home = first_conversation(told) if isinstance(told, dict) and "conversations" in told else None
            return cls([Conversation(RingLink(address, key=key, home=home), fmt, **options)])
        control = Control(address, key)
        numbers = Numbers()
        numbers.see(told)
        saves = options.get("saves")
        # the meter, the answers' ids and the saves are the interface's: every slot has them
        options = {**options, "meter": Meter(), "turns": collections.OrderedDict(saves.turns() if saves else {})}
        long_text = options.get("read_chunk", 1024)
        found = [Conversation(TurnRing(RingLink(address, key=key), number, control, numbers, long_text), fmt, number=number, **options)
                 for number in range(slots)]
        return cls(found, control, numbers)

    def see(self, told):
        """What a supervisor's status says of this PC's conversation numbers (`Numbers`)."""
        if self.numbers is not None:
            self.numbers.see(told)

    # what the interface asks of the conversation, one for all

    @property
    def fmt(self):
        return self.slots[0].fmt

    @property
    def context(self):
        return self.slots[0].context

    @property
    def meter(self):
        return self.slots[0].meter

    @property
    def saves(self):
        return self.slots[0].saves

    @property
    def save_instructions(self):
        return self.slots[0].save_instructions

    @property
    def address(self):
        return self.slots[0].ring.address

    @property
    def key(self):
        return self.slots[0].ring.key

    def prepare(self, messages, tools=None, thinking=True):
        return self.slots[0].prepare(messages, tools, thinking)

    def close(self):
        for slot in self.slots:
            slot.ring.close()
        if self.control is not None:
            self.control.close()

    # which slot

    def _take(self, ids):
        """The slot for a request of `ids`, locked; None if every one is at work. The one that gives the most of the request;
        else one that holds nothing; else the one idle longest, whose conversation is then replaced. The caller holds `changed`."""
        idle = [slot for slot in self.slots if not slot.lock.locked()]
        if not idle:
            return None
        if len(idle) == 1:
            chosen = idle[0]
        else:
            gives = {id(slot): slot.reusable(ids) for slot in idle}
            # equal gains: the one that loses less of what it holds, then the one idle longest
            best = max(idle, key=lambda slot: (gives[id(slot)], -(len(slot.held or ()) - gives[id(slot)]), -slot.last_used))
            if gives[id(best)] > 0:
                chosen = best
            else:
                empty = [slot for slot in idle if not slot.held]
                chosen = empty[0] if empty else min(idle, key=lambda slot: slot.last_used)
        return chosen if chosen.lock.acquire(blocking=False) else None

    def acquire(self, ids, cancelled, waiting):
        """The slot that answers a request of `ids`, locked, and let go with `release`; None if `cancelled()` says the caller left
        while it waited for one. `waiting()` is called every `notice` seconds (2) of waiting."""
        with self.changed:
            slot = self._take(ids)
        if slot is not None:
            return slot
        self.meter.wait(1)
        try:
            while True:
                # looking and waiting under one lock: a slot let go in between would not be heard of
                with self.changed:
                    slot = self._take(ids)
                    if slot is None:
                        self.changed.wait(self.notice)
                        slot = self._take(ids)
                if slot is not None:
                    return slot
                waiting()
                if cancelled():
                    return None
        finally:
            self.meter.wait(-1)

    def release(self, slot):
        slot.lock.release()
        with self.changed:
            self.changed.notify_all()

    # looking at the ring, and what is asked beside the requests

    def busy(self):
        return any(slot.lock.locked() for slot in self.slots)

    def dropped(self):
        """Whether any conversation's connection was closed by the ring with nothing asked."""
        return any(slot.ring.dropped() for slot in self.slots)

    def look_again(self):
        """What each conversation holds, against the ring there is now; those at work are left. Whether any was lost."""
        lost = False
        for slot in self.slots:
            if slot.lock.acquire(blocking=False):
                try:
                    lost = slot.look_again() or lost
                finally:
                    self.release(slot)
        return lost

    def formed_other_than(self, number):
        """Whether a conversation holds what a ring other than `number` read."""
        return any(slot.formed not in (None, number) for slot in self.slots)

    def renumbered(self):
        """Whether a conversation was asked under conversation numbers this PC no longer has (`Numbers`)."""
        return any(getattr(slot.ring, "renumbered", lambda: False)() for slot in self.slots)

    def reconnections(self):
        # the shared connection of the other requests is made anew for each of them, and is not counted
        return sum(max(0, slot.ring.opened - 1) for slot in self.slots)

    def heard(self):
        """When the ring last said a line to any connection (`time.monotonic`); None: never."""
        found = [slot.ring.heard for slot in self.slots if slot.ring.heard is not None]
        return max(found) if found else None

    def holding(self):
        """The tokens of the conversation that holds most, as far as is known; None: no conversation's is."""
        found = [held for held in (slot.holding() for slot in self.slots) if held is not None]
        return max(found) if found else None

    def current_talks(self):
        return {slot.thread[0] for slot in self.slots if slot.thread}

    def hold_all(self, timeout=1.0):
        """Every slot locked, or None if some is at work after `timeout` (none is then held)."""
        until = time.monotonic() + timeout
        held = []
        for slot in self.slots:
            if not slot.lock.acquire(timeout=max(0.0, until - time.monotonic())):
                self.release_all(held)
                return None
            held.append(slot)
        return held

    def release_all(self, held):
        for slot in held:
            slot.lock.release()
        with self.changed:
            self.changed.notify_all()

    def delete_saves(self):
        """The administration's: every conversation is started again, then the saved names are written over. The caller holds all the slots."""
        for slot in self.slots[1:]:
            slot.forget()
        return self.slots[0].delete_saves()
