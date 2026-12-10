"""What the first node's PC keeps beside the conversations the nodes save on their disks (`ring_chat.py --save-talks`).

A node's file holds what the ring needs to go on and, once loaded, says only its position. To know whether a request
begins with it, the interface needs the ids it holds; and to render the history as the ring wrote it, the ids of the
answers, their thought included. Both are kept here, so a restarted interface has them.

A fixed number of names is reused and nothing is deleted. A name is marked as not usable BEFORE the nodes are asked to
write it, and usable again only when the ring said that all of them did. The nodes themselves never load files of
different savings (since commit acfb55d); the mark is for a save whose answer is lost, after which this list could
describe what the name held before and not what it holds.

Where the interface keeps several conversations at once (`--slots`) they share these names. A name belongs to a conversation, not
to a place: a conversation that moves to another slot, or comes back from the disks, keeps writing its own two. A conversation that
is held in memory has its latest save protected from the others' saves while another name can be had. A name is chosen, marked
and written by one conversation at a time (`guard`): two that chose together would write one name twice.

The files hold the conversations: they are as readable as their text.
"""

import hashlib
import json
import os
import pathlib
import secrets
import threading
import time

STATE = "being saved"
GOOD = "good"


def fingerprint(model_folder):
    """Of the tokenizer and the chat template: ids saved with others mean nothing."""
    digest = hashlib.sha256()
    for name in ("tokenizer.json", "chat_template.jinja"):
        digest.update((pathlib.Path(model_folder) / name).read_bytes())
    return digest.hexdigest()[:16]


def _write(path, values):
    """The whole file or none of it."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as out:
        json.dump(values, out, separators=(",", ":"))
        out.flush()
        os.fsync(out.fileno())
    # on Windows a program scanning the old file can hold it for a moment
    for attempt in range(20):
        try:
            return os.replace(partial, path)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _read(path):
    try:
        with open(path, encoding="utf-8") as file:
            values = json.load(file)
        return values if isinstance(values, dict) else {}
    except (OSError, ValueError):
        return {}


def _lock(path):
    """One interface a folder: two would overwrite each other's names and believe their own lists."""
    file = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        raise OSError(f"another ring_chat is using {path.parent}") from None
    return file


class TalkSaves:
    def __init__(self, folder, model, slots=4):
        if slots < 2:
            raise ValueError("at least two names are needed")
        self.folder = pathlib.Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model, self.count = model, slots
        # one save, load or choice of a name at a time: the conversations of the interface share the names (the caller takes it)
        self.guard = threading.RLock()
        self.lock = _lock(self.folder / "ring-chat.lock")
        # the nodes' files carry a tag of this folder's, so that another folder cannot overwrite them unseen
        about = _read(self.folder / "ring-chat.json")
        self.tag = about.get("tag")
        if not isinstance(self.tag, str) or not self.tag.isalnum():
            self.tag = secrets.token_hex(4)
            _write(self.folder / "ring-chat.json", {"tag": self.tag})
        # the usable saves: slot number -> what its file holds
        self.slots = {}
        for number in range(slots):
            held = _read(self._file(number))
            if held.get("state") == GOOD and held.get("model") == model:
                self.slots[number] = held
        self.order = max((s["order"] for s in self.slots.values()), default=0)

    def close(self):
        self.lock.close()

    def _file(self, number):
        return self.folder / f"talk-{number}.json"

    def name(self, number):
        """The name the nodes' files take."""
        return f"talk-{self.tag}-{number}"

    def turns(self):
        """The ids of the answers in every save."""
        return {key: ids for s in sorted(list(self.slots.values()), key=lambda s: s["order"]) for key, ids in s["turns"].items()}

    def usable(self, ids):
        """The saves a request of these ids begins with and goes beyond, the longest first."""
        found = [(n, s) for n, s in list(self.slots.items()) if len(s["held"]) < len(ids) and ids[: len(s["held"])] == s["held"]]
        return [n for n, s in sorted(found, key=lambda item: (-len(item[1]["held"]), -item[1]["order"]))]

    def unsaved(self, held):
        """How many of the ids the ring holds no save would give back."""
        covered = max((len(s["held"]) for s in list(self.slots.values()) if held[: len(s["held"])] == s["held"]), default=0)
        return len(held) - covered

    def choose(self, talk, keep=None, protect=()):
        """The slot to write the conversation `talk` to, never `keep` (a number, or several). Of one conversation the latest two
        saves are kept, so that a save cut short leaves the one before; then an empty slot; then the least recently used, not
        one in `protect` (the latest saves of the conversations held in memory by others) unless every one is."""
        kept = {keep} if isinstance(keep, int) else set(keep or ())
        order = lambda n: self.slots[n]["order"]
        own = sorted((n for n, s in self.slots.items() if talk and s["talk"] == talk and n not in kept), key=order)
        if len(own) >= 2:
            return own[0]
        for number in range(self.count):
            if number not in self.slots and number not in kept:
                return number
        others = sorted((n for n in self.slots if n not in kept and n not in own and n not in protect), key=order)
        if others:
            return others[0]
        if own:
            return own[0]
        return sorted((n for n in self.slots if n not in kept), key=order)[0]

    def latest(self, talks):
        """The numbers of the latest save of each of the conversations `talks`."""
        found = set()
        for talk in set(talks):
            mine = [n for n, s in list(self.slots.items()) if s["talk"] == talk]
            if mine:
                found.add(max(mine, key=lambda n: self.slots[n]["order"]))
        return found

    def begin(self, number):
        """Before the nodes write: the slot is not usable until `commit`. The nodes' name."""
        self.slots.pop(number, None)
        _write(self._file(number), {"state": STATE})
        return self.name(number)

    def commit(self, number, talk, positions, held, turns, node_bytes=None):
        """Every node wrote its file (`node_bytes`: what the first one says it wrote)."""
        self.order += 1
        values = {"state": GOOD, "model": self.model, "order": self.order, "talk": talk, "positions": positions, "held": list(held), "turns": turns,
                  "saved_at": time.time(), "node_bytes": node_bytes}
        _write(self._file(number), values)
        self.slots[number] = values

    def used(self, number):
        self.order += 1
        self.slots[number]["order"] = self.order

    def recorded(self):
        """The numbers of every name this folder lists, usable or not, also beyond today's number of names."""
        found = (path.name[len("talk-"):].split(".")[0] for path in self.folder.glob("talk-*.json*"))
        return sorted({int(number) for number in found if number.isdigit()})

    def remove(self, number):
        """This PC's list of a name, which holds the conversation's ids, taken away."""
        self.slots.pop(number, None)
        file = self._file(number)
        for path in (file, file.with_name(file.name + ".partial")):
            path.unlink(missing_ok=True)

    def listing(self, talk=None):
        """The usable saves as numbers, the latest used first; `current`: of the conversation `talk` (or of one of them, if given
        several). No ids."""
        talks = {talk} if isinstance(talk, str) else set(talk or ())
        # copied first: a save may be under way
        slots = list(self.slots.items())
        return [{"name_number": number, "tokens": len(s["held"]), "current": bool(s["talk"]) and s["talk"] in talks,
                 "seconds_ago": None if s.get("saved_at") is None else max(0, round(time.time() - s["saved_at"])),
                 "node_bytes": s.get("node_bytes")}
                for number, s in sorted(slots, key=lambda item: -item[1]["order"])]

    def forget(self, number):
        """What the nodes hold under this name is not what was saved here."""
        try:
            self.begin(number)
        except OSError:
            # not used in this run; a later one finds the same difference again
            pass
