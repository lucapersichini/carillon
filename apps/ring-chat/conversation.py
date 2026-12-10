"""What the ring holds, so that a request reads only what is new.

A request comes with its whole history. The history is put in the model's ids, with the ring's own earlier answers
as the very ids it wrote (their thought included, even when the caller does not send it back), and compared with what
the ring holds. The ring goes back to the last saved point before the first difference and reads the rest. A point is
saved after the instructions and after every answer.

Those points are in the nodes' memory. With `saves` (`talk_saves.py`) the whole conversation is also written to the
nodes' disks now and then, and before another one takes its place, and taken back from there when a request begins
with it.

A ring can end, and under a supervisor another one takes its place: it has read nothing. Before the ring is asked, what
is believed held is checked against that (`look_again`).

One `Conversation` is one conversation of the ring. `slots.py` puts several of them side by side, each with a ring
connection of its own that asks only turns (`TurnRing`): it then reads what is new in the turn that writes, and the requests
that need the ring alone (a saved point, going back, a save) go through one shared connection, one at a time.
"""

import collections
import hashlib
import sys
import threading
import time

from loop_brake import ANSWER_LEAST_TOKENS, LoopWatch, closing_ids
from qwen_format import ReplyReader, canonical, normalize
from ring_link import RingError, RingRefused
from ring_meter import Meter

# the model's own longest context, and the node program's: it refuses a request whose positions, new ids and `max_new`
# together pass one token less than this
MOST_CONTEXT = 262144
# instructions shorter than this are not worth a saved point of their own
SHORT_INSTRUCTIONS = 64
# the earlier answers whose ids are remembered
ANSWERS_KEPT = 4096
# tokens the ring holds and no save has before a conversation is saved again, after an answer: about 16 s of reading at
# the speed measured, against a save of a few seconds at most
SAVE_EVERY = 2048
# below this many tokens, saving or loading a conversation is not worth the time it takes
WORTH_SAVING = 256


def _common(a, b):
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


class TooLong(Exception):
    """The conversation does not fit in the context."""


class Result:
    def __init__(self):
        self.finish = "stop"
        self.prompt_tokens = self.reused_tokens = self.completion_tokens = 0
        self.reasoning, self.content, self.calls = "", "", []
        # the ids written, with the words of the loop brake where it closed the thinking
        self.tokens = []
        # where the loop brake closed the thinking: (the block's length, the thinking's tokens when it was found); None: it did not
        self.loop = None
        # where it stopped an answer that went round in circles: (the block's length, the answer's tokens when it was found)
        self.cut = None
        self.cancelled = False
        self.seconds = self.first_seconds = 0.0


class Conversation:
    def __init__(self, ring, fmt, context=MOST_CONTEXT, chunk=16, read_chunk=1024, save_instructions=False, log=None, saves=None,
                 save_every=SAVE_EVERY, worth=WORTH_SAVING, meter=None, turns=None, number=None, loop_brake=True):
        """`meter`, `turns` (the ids of the answers) and `saves` are the interface's, shared by its conversations; `number`: which
        of them this is (None: it is the only one); `loop_brake`: whether a thinking that goes round in circles is closed
        (`loop_brake.py`)."""
        self.ring, self.fmt = ring, fmt
        self.loop_brake = loop_brake
        self.meter = meter or Meter()
        self.number = number
        # whether the ring takes this one's requests as turns (`TurnRing`): what is new is then read by the turn that writes
        self.by_turns = bool(getattr(ring, "by_turns", False))
        # the request being answered (what the meter knows it by), when the last one ended, and the other conversations of the interface
        self.work, self.last_used, self.neighbours = None, 0.0, ()
        self.context, self.chunk, self.read_chunk = context, chunk, read_chunk
        self.save_instructions = save_instructions
        self.saves, self.save_every, self.worth = saves, save_every, worth
        self.log = log or (lambda text: print(text, file=sys.stderr, flush=True))
        # the ids the ring holds, the last written one included (it is read with what comes next); None: not known
        self.held = None
        # the length of `held` at each of the ring's saved points
        self.marks = []
        # the number a supervisor gave the ring that holds `held`; None: no supervisor, or not known
        self.formed = None
        # the keys, in `turns`, of the answers in the conversation held; the first one names the conversation
        self.thread = []
        self.turns = turns if turns is not None else collections.OrderedDict(saves.turns() if saves else {})
        self.lock = threading.Lock()

    def prepare(self, messages, tools=None, thinking=True):
        """The request's prompt in ids, and what `answer` needs. It does not touch the ring."""
        messages = normalize(messages)
        units = self.fmt.units(messages, tools, thinking)
        history, start = units[:-1], units[-1]
        # each of the history's answers by what it and everything before it say
        digest, keys = hashlib.sha256(), []
        for message in messages:
            digest.update(canonical(message).encode() + b"\n")
            if message["role"] == "assistant":
                keys.append(digest.hexdigest())
        ids, answers = [], iter(keys)
        for unit in history:
            if self.fmt.is_assistant(unit):
                unit = self.turns.get(next(answers, None), unit)
            ids.extend(unit)
        ids.extend(start)
        # the template's first block, when it holds the system message or the tools
        instructions = len(history[0]) if history and (tools or messages[0]["role"] == "system") else 0
        if len(ids) + 2 > self.context:
            raise TooLong(f"the conversation of {len(ids)} tokens exceeds the context window of {self.context} tokens: at most "
                          f"{self.context - 2} are taken, to leave room for an answer")
        return {"ids": ids, "instructions": instructions, "start": start, "digest": digest, "keys": keys, "tools": tools,
                "thinking": thinking}

    # what the ring holds

    def reusable(self, ids):
        """How many tokens of a request of `ids` this conversation could use as it is now (0: none, or not known)."""
        return self._kept(ids)[0]

    def holding(self):
        """The tokens this conversation holds, as far as the interface knows: those of the request being answered up to now; None: not known."""
        work = self.work
        if work is not None:
            return self.meter.progress(work)
        held = self.held
        return None if held is None else len(held)

    def _reset(self):
        self.ring.reset()
        self.held, self.marks = [], []

    def _mark(self):
        number = self.ring.mark()["mark"]
        if number != len(self.marks):
            raise RingError(f"the ring saved point {number} where {len(self.marks)} was expected")
        self.marks.append(len(self.held))

    def _mark_after_answer(self):
        """A saved point after an answer. Where the ring serves several conversations together one is taken only if the ring can be had
        alone at once: it must wait for every turn under way, and the others' answers are worth more than a point that is not used until
        somebody goes back."""
        if not self.by_turns:
            return self._mark()
        told = self.ring.mark(wait=False)
        if told is None:
            return
        if told["mark"] != len(self.marks):
            raise RingError(f"the ring saved point {told['mark']} where {len(self.marks)} was expected")
        self.marks.append(len(self.held))

    def _kept(self, ids):
        """How much of what the ring holds a request of `ids` can use, and the saved point to go back to for it (None:
        no going back; -1: nothing can be used)."""
        if self.held is None:
            return 0, -1
        common = _common(self.held, ids)
        if common == len(self.held) and common < len(ids):
            return common, None
        usable = [k for k, length in enumerate(self.marks) if length <= common and length < len(ids)]
        if not usable:
            return 0, -1
        return self.marks[usable[-1]], usable[-1]

    def _rewind(self, ids):
        """Leaves the ring holding a beginning of `ids`, shorter than `ids`."""
        _, k = self._kept(ids)
        if k is None:
            return
        if k < 0:
            self._reset()
            return
        self.ring.back(k)
        self.held, self.marks = self.held[: self.marks[k]], self.marks[: k + 1]

    # the nodes' disks

    def save(self, why, keep=None):
        """Writes what the ring holds to the nodes' disks, in a slot other than `keep`. Whether it was written. The
        caller holds `self.lock`."""
        if self.saves is None or not self.held:
            return False
        # the names are shared with the interface's other conversations: one is chosen and written at a time
        with self.saves.guard:
            return self._save(why, keep)

    def _save(self, why, keep):
        self.look_again()
        if not self.held:
            return False
        talk = self.thread[0] if self.thread else None
        started = time.monotonic()
        try:
            with self.meter.on_disk("saving"):
                slot = self.saves.choose(talk, keep, self._others_saves())
                answer = self.ring.save(self.saves.begin(slot))
                positions = answer["positions"]
                # the last token written is held and not yet read
                if len(self.held) - positions not in (0, 1):
                    raise RingError(f"the ring saved {positions} positions of {len(self.held)} tokens: out of step")
                self.saves.commit(slot, talk, positions, self.held, self._answers_of_thread(), answer.get("bytes_here"))
        except RingRefused as why_not:
            self._not_saved(why_not)
            return False
        except RingError as why_not:
            # what the ring holds is no longer known
            self._not_saved(why_not)
            self.meter.fault(str(why_not))
            self.held, self.marks = None, []
            return False
        except OSError as why_not:
            self._not_saved(why_not)
            return False
        seconds = time.monotonic() - started
        self.meter.saved(len(self.held), seconds, answer.get("bytes_here"))
        self.log(f"conversation of {len(self.held)} tokens saved to the nodes' disks ({why}), {seconds:.1f} s")
        return True

    def _answers_of_thread(self):
        found = {}
        for key in list(self.thread):
            ids = self.turns.get(key)
            if ids is not None:
                found[key] = ids
        return found

    def _others_saves(self):
        """The names holding the latest save of each conversation that the interface's other conversations hold: another conversation's save
        is not written over while a name that is not another's can be had."""
        talks = [s.thread[0] for s in self.neighbours if s.thread and s.held]
        return self.saves.latest(talks) if talks else ()

    def _not_saved(self, why):
        self.meter.not_saved()
        self.log(f"conversation not saved: {why}")

    def checkpoint(self, stopping=False):
        """Saves the conversation if enough of it is in no save: after an answer, or when the interface stops. The caller
        holds `self.lock`."""
        if self.saves is None or not self.held:
            return False
        if self.saves.unsaved(self.held) < (self.worth if stopping else self.save_every):
            return False
        return self.save("stopping" if stopping else "enough since the last save")

    def _take_back(self, ids):
        """Loads the longest save that `ids` begins with, if it gives enough more than what the ring holds."""
        with self.saves.guard:
            return self._load_best(ids)

    def _load_best(self, ids):
        for slot in self.saves.usable(ids):
            saved = self.saves.slots[slot]
            if len(saved["held"]) - self._kept(ids)[0] < self.worth:
                return False
            started = time.monotonic()
            try:
                with self.meter.on_disk("loading"):
                    positions = self.ring.load(self.saves.name(slot))["positions"]
            except RingRefused as why:
                self.log(f"saved conversation of {len(saved['held'])} tokens not taken back: {why}")
                continue
            except RingError as why:
                self.log(f"saved conversation of {len(saved['held'])} tokens not taken back: {why}")
                self.meter.fault(str(why))
                self.held, self.marks = None, []
                return False
            if positions != saved["positions"]:
                self.log(f"the nodes' files hold {positions} positions where {saved['positions']} were saved: not used again")
                self.saves.forget(slot)
                self._reset()
                continue
            # the nodes forget their saved points with a load: one right here
            self.held, self.marks = list(saved["held"]), []
            self._mark()
            self.turns.update(saved["turns"])
            self.saves.used(slot)
            self.meter.taken_back()
            self.log(f"conversation of {len(self.held)} tokens taken back from the nodes' disks, {time.monotonic() - started:.1f} s")
            return True
        return False

    def _make_room(self, ids):
        """Before a request: if it would throw away much of what the ring holds and no save has, that is saved; if a
        save gives more of the request than the ring does, it is taken back."""
        with self.saves.guard:
            self._make_room_of(ids)

    def _make_room_of(self, ids):
        kept = self._kept(ids)[0]
        better = next((n for n in self.saves.usable(ids) if len(self.saves.slots[n]["held"]) - kept >= self.worth), None)
        if self.held:
            stays = kept if better is None else _common(self.held, self.saves.slots[better]["held"])
            if len(self.held) - stays >= self.worth and self.saves.unsaved(self.held) >= self.worth:
                self.save("before the ring leaves it", keep=better)
        if better is not None:
            self._take_back(ids)

    def _instructions(self, ids, on_event):
        """Reads the instructions, or takes them back from the nodes' disks, and saves a point after them. Whether they
        were taken back."""
        name = "instr-" + hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()[:32]
        if self.save_instructions:
            try:
                with self.meter.on_disk("loading"):
                    answer = self.ring.load(name)
                if answer["positions"] == len(ids):
                    self.held = list(ids)
                    self._mark()
                    self.log(f"instructions of {len(ids)} tokens loaded from the nodes' disks")
                    return True
                self.log("the saved instructions are not these: reading them")
                self._reset()
            except RingError as why:
                self.log(f"instructions not loaded: {why}")
        # in pieces, with news of each: a caller gives up on a request that is silent for long
        self.held = []
        while len(self.held) < len(ids):
            piece = ids[len(self.held): len(self.held) + self.read_chunk]
            self.ring.read(piece)
            self.held.extend(piece)
            self.meter.read(len(piece), self.work)
            on_event("reading", len(self.held))
        self._mark()
        if self.save_instructions:
            try:
                with self.meter.on_disk("saving"):
                    self.ring.save(name)
                self.log(f"instructions of {len(ids)} tokens saved to the nodes' disks")
            except RingError as why:
                self.log(f"instructions not saved: {why}")
        return False

    # the ring's end

    def look_again(self):
        """Before the ring is asked, and when it is looked at: if the connection ended with nothing asked, or a supervisor
        has another ring now, what was held went with it. Whether so. The caller holds `self.lock`."""
        # whether the ring's number is asked below: it tells this PC's conversation numbers too, else they are asked
        asked = self.formed is not None and bool(self.held)
        if self.ring.dropped():
            why = "the ring closed the connection while nothing was asked of it"
        elif asked and self.ring.ring_number() not in (None, self.formed):
            why = "another ring was formed while nothing was asked of it"
        elif getattr(self.ring, "renumbered", lambda look=False: False)(look=not asked):
            # a supervisor gave this PC other conversation numbers (another PC had the same): what was held is under the old ones
            if not self.held:
                self.ring.close()
                return False
            why = "this PC's conversations were given other numbers on the ring"
        else:
            return False
        self.lost(why)
        return True

    def lost(self, why):
        """The ring was found gone with nothing asked of it: what it holds is no longer known."""
        self.ring.close()
        self.held, self.marks, self.formed = None, [], None
        self.meter.fault(why)

    # asked by the administration screen; the caller holds `self.lock`

    def forget(self):
        """The ring's conversation is started again, empty: the next request reads from the beginning, or takes a save
        back. The tokens it held (None: not known)."""
        self.look_again()
        held = None if self.held is None else len(self.held)
        try:
            self._reset()
        except RingError as why:
            self.held, self.marks = None, []
            self.meter.fault(str(why))
            raise
        self.thread = []
        return held

    def delete_saves(self):
        """Every saved conversation of this interface's folder: on every node of this ring the file of its name is written
        over with an empty conversation, then this PC's list of it is removed. What the ring holds, and what the interface
        remembers of earlier answers, is forgotten first. (names deleted, names left, why some were left)."""
        numbers = self.saves.recorded()
        self.forget()
        self.turns.clear()
        deleted, why_left = 0, None
        for number in numbers:
            try:
                with self.meter.on_disk("deleting"):
                    positions = self.ring.save(self.saves.begin(number))["positions"]
                if positions:
                    raise RingError(f"the ring wrote {positions} positions where it holds nothing: out of step")
                self.saves.remove(number)
                deleted += 1
            except (RingRefused, OSError) as why:
                why_left = str(why)
            except RingError as why:
                why_left = str(why)
                self.meter.fault(why_left)
                self.held, self.marks = None, []
                break
        self.log(f"saved conversations deleted: {deleted} of {len(numbers)}" + (f"; {why_left}" if why_left else ""))
        return deleted, len(numbers) - deleted, why_left

    # a request

    def answer(self, request, max_tokens, on_event=None, cancelled=None):
        """Reads what is new of the request and writes the answer. `on_event(kind, value)` gets the answer's pieces as
        they come, ("reading", ids read) while a long addition is read and ("writing", ids written) for an id with
        nothing to show yet; `cancelled()` is asked between pieces. The caller holds `self.lock`."""
        on_event = on_event or (lambda kind, value: None)
        cancelled = cancelled or (lambda: False)
        self.look_again()
        # no answer goes past the context
        max_tokens = max(1, min(max_tokens, self.context - len(request["ids"]) - 1))
        self.work = self.meter.begin(len(request["ids"]), max_tokens, self.number)
        try:
            result = self._answer(request, max_tokens, on_event, cancelled)
        except BaseException as why:
            self.held, self.marks = None, []
            self.meter.failed(why, self.work)
            self.work = None
            raise
        finally:
            self.last_used = time.monotonic()
        self.meter.end(result.cancelled, result.finish, self.work)
        self.work = None
        self.formed = self.ring.ring_number()
        return result

    def _answer(self, request, max_tokens, on_event, cancelled):
        started = time.monotonic()
        ids, result = request["ids"], Result()
        result.prompt_tokens = len(ids)
        max_tokens = max(1, min(max_tokens, self.context - len(ids) - 1))
        if self.saves is not None:
            self._make_room(ids)
        self._rewind(ids)
        self.thread = list(request["keys"])
        result.reused_tokens = len(self.held)
        self.meter.reading(result.reused_tokens, self.work)
        # where turns are asked the instructions are read with the rest, unless they are kept on the nodes' disks: a point after them
        # would be a request of its own that has the ring alone for as long as they take to read
        if not self.held and SHORT_INSTRUCTIONS <= request["instructions"] < len(ids) and (self.save_instructions or not self.by_turns):
            if self._instructions(ids[: request["instructions"]], on_event):
                result.reused_tokens = len(self.held)
                self.meter.reading(result.reused_tokens, self.work)
        # where turns are asked what is new is read by the first turn: the ring reads it beside the others' writing, in pieces of its own
        while not self.by_turns and len(ids) - len(self.held) > self.read_chunk:
            if cancelled():
                result.finish, result.cancelled = "length", True
                return result
            piece = ids[len(self.held): len(self.held) + self.read_chunk]
            self.ring.read(piece)
            self.held.extend(piece)
            self.meter.read(len(piece), self.work)
            on_event("reading", len(self.held))

        reader = ReplyReader(self.fmt, request["thinking"], request["tools"])
        # the ids of the answer: those the ring wrote, and the loop brake's words if it closed the thinking (the ring read them)
        written = []
        # the thought, watched for a loop while it is written; and the answer after it, with a higher bar (`loop_brake.py`)
        watch = LoopWatch() if request["thinking"] and self.loop_brake else None
        answer_watch = LoopWatch(least=ANSWER_LEAST_TOKENS) if self.loop_brake else None

        def token(value):
            if not written:
                result.first_seconds = time.monotonic() - started
            written.append(value)
            self.meter.token(self.work)
            events = reader.feed(value)
            for kind, piece in events:
                on_event(kind, piece)
            if not events:
                # nothing to show yet: a tool call is given whole
                on_event("writing", len(written))
            if reader.state == "reasoning":
                if watch is not None and watch.found is None:
                    watch.push(value)
            elif answer_watch is not None and answer_watch.found is None:
                answer_watch.push(value)

        new = ids[len(self.held):]
        stopped = False
        while True:
            # a drawn token depends on its position, not on the pieces the answer is asked in (`sampling.py`)
            done = self.ring.append(new, min(self.chunk, max_tokens - len(written)), self.fmt.stop, token, sample=request.get("sample"))
            new, stopped = [], done["stopped"]
            if done["positions"] != len(ids) + len(written) - 1:
                raise RingError(f"the ring is at position {done['positions']}, not {len(ids) + len(written) - 1}: out of step")
            if stopped or len(written) >= max_tokens:
                break
            if cancelled():
                result.cancelled = True
                break
            if answer_watch is not None and answer_watch.found is not None:
                # the answer goes round in circles: it ends here, as an answer cut at a limit
                result.cut = answer_watch.found
                self.meter.loop_cut()
                break
            if watch is not None and watch.found is not None and result.loop is None and reader.state == "reasoning":
                new = self._close_thinking(written, max_tokens, reader, on_event)
                if new:
                    result.loop = watch.found
        for kind, piece in reader.end():
            on_event(kind, piece)
        self.held = ids + written
        self._mark_after_answer()

        # the answer's block as the history will have it: the ids written, closed if the writing was cut
        turn = request["start"] + written
        if written[-1] not in self.fmt.stop:
            turn = turn + [self.fmt.im_end]
        digest = request["digest"].copy()
        digest.update(canonical(reader.message()).encode() + b"\n")
        self.turns[digest.hexdigest()] = turn + self.fmt.newline
        self.thread.append(digest.hexdigest())
        while len(self.turns) > ANSWERS_KEPT:
            self.turns.popitem(last=False)

        result.completion_tokens, result.tokens = len(written), written
        result.reasoning, result.content, result.calls = reader.reasoning, reader.content, reader.calls
        result.finish = "tool_calls" if stopped and reader.calls else "stop" if stopped else "length"
        result.seconds = time.monotonic() - started
        return result

    def _close_thinking(self, written, max_tokens, reader, on_event):
        """The loop brake (`loop_brake.py`): the words that close the thinking, put after what was written as part of the
        answer and given to the caller as thought, for the ring to read before it writes on; an empty list if the answer's
        limit leaves no room for them and a token more."""
        closing = closing_ids(self.fmt)
        if max_tokens - len(written) <= len(closing):
            return []
        written.extend(closing)
        for value in closing:
            for kind, piece in reader.feed(value):
                on_event(kind, piece)
        self.meter.read(len(closing), self.work)
        self.meter.loop_closed()
        return closing
