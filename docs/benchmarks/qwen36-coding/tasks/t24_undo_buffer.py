ID = "t24-undo-buffer"
TIER = 3
ENTRY = ["TextBuffer"]
PROMPT = """Write a Python class `TextBuffer`, a text buffer with undo and redo.

`TextBuffer(text: str = "", max_undo: int = 100)`: starts with `text` (not undoable). max_undo < 0 raises ValueError.

- `text` (a read-only property): the current text.
- `insert(pos: int, s: str) -> None`: inserts s before index pos; 0 <= pos <= len(text), else IndexError.
- `delete(pos: int, length: int) -> str`: removes and returns text[pos:pos+length]. length < 0 raises ValueError; pos < 0 or pos + length > len(text) raises IndexError.
- `undo() -> bool`: reverts the most recent undo step and returns True; returns False (changing nothing) if there is none.
- `redo() -> bool`: re-applies the most recently undone step and returns True; False if there is none.
- `seal() -> None`: the next insert will not be merged into the current step.

Rules:
1. Every insert or delete that changes the text is recorded as an undo step and empties the redo list. An insert of "" and a delete of length 0 change nothing: they are not recorded, do not empty the redo list and do not affect merging (a 0-length delete returns "").
2. Merging (typing): an insert is merged into the previous step instead of making a new one when that step is an insert, the new insert starts exactly where that insert's text now ends (pos == its pos + len of its merged text), and since that step was recorded there has been no other recorded edit, no undo, no redo and no seal(). One undo then removes the whole merged text. Deletes never merge.
3. Only the most recent max_undo steps are kept (a merged step counts once); older ones are forgotten. max_undo = 0 keeps none.
4. A step undone and then redone is the same step again; invalid calls (those that raise) change nothing.

Example: b = TextBuffer(); b.insert(0, "a"); b.insert(1, "b"); b.insert(2, "c") gives "abc" as one step, so b.undo() leaves "". After b.insert(0, "ab"); b.seal(); b.insert(2, "c"), one undo leaves "ab"."""

REFERENCE = '''
class TextBuffer:
    def __init__(self, text="", max_undo=100):
        if max_undo < 0:
            raise ValueError("max_undo must be >= 0")
        self._text = text
        self._max = max_undo
        self._undo = []  # [kind, pos, text]
        self._redo = []
        self._open = False

    @property
    def text(self):
        return self._text

    def _record(self, step):
        self._undo.append(step)
        if len(self._undo) > self._max:
            del self._undo[: len(self._undo) - self._max]
        self._redo.clear()

    def insert(self, pos, s):
        if not 0 <= pos <= len(self._text):
            raise IndexError("pos out of range")
        if not s:
            return
        self._text = self._text[:pos] + s + self._text[pos:]
        last = self._undo[-1] if self._undo else None
        if self._open and last is not None and last[0] == "ins" and pos == last[1] + len(last[2]):
            last[2] += s
            self._redo.clear()
        else:
            self._record(["ins", pos, s])
        self._open = True

    def delete(self, pos, length):
        if length < 0:
            raise ValueError("negative length")
        if pos < 0 or pos + length > len(self._text):
            raise IndexError("range out of the text")
        if length == 0:
            return ""
        gone = self._text[pos:pos + length]
        self._text = self._text[:pos] + self._text[pos + length:]
        self._record(["del", pos, gone])
        self._open = False
        return gone

    def _apply(self, step, forward):
        kind, pos, s = step
        if (kind == "ins") == forward:
            self._text = self._text[:pos] + s + self._text[pos:]
        else:
            self._text = self._text[:pos] + self._text[pos + len(s):]

    def undo(self):
        if not self._undo:
            return False
        step = self._undo.pop()
        self._apply(step, False)
        self._redo.append(step)
        self._open = False
        return True

    def redo(self):
        if not self._redo:
            return False
        step = self._redo.pop()
        self._apply(step, True)
        self._undo.append(step)
        self._open = False
        return True

    def seal(self):
        self._open = False
'''

MUTANTS = [
    # a new edit keeps the redo list
    REFERENCE.replace('''            del self._undo[: len(self._undo) - self._max]
        self._redo.clear()''', '''            del self._undo[: len(self._undo) - self._max]''').replace('''            last[2] += s
            self._redo.clear()''', '''            last[2] += s'''),
    # no merging at all
    REFERENCE.replace("if self._open and last is not None", "if False and last is not None"),
    # undo/redo do not end merging
    REFERENCE.replace('''        self._apply(step, False)
        self._redo.append(step)
        self._open = False''', '''        self._apply(step, False)
        self._redo.append(step)''').replace('''        self._apply(step, True)
        self._undo.append(step)
        self._open = False''', '''        self._apply(step, True)
        self._undo.append(step)'''),
    # merges any insert that follows an insert, wherever it is
    REFERENCE.replace('''last[0] == "ins" and pos == last[1] + len(last[2]):''', '''last[0] == "ins":'''),
    # max_undo ignored
    REFERENCE.replace('''        if len(self._undo) > self._max:''', '''        if False:'''),
    # empty insert empties the redo list
    REFERENCE.replace('''        if not s:
            return
        self._text''', '''        if not s:
            self._redo.clear()
            return
        self._text'''),
    # delete past the end is clipped instead of raising
    REFERENCE.replace('''        if pos < 0 or pos + length > len(self._text):''', '''        if pos < 0 or pos > len(self._text):
            raise IndexError("pos")
        length = min(length, len(self._text) - pos)
        if False:'''),
]


def check(ns):
    import random
    TextBuffer = ns["TextBuffer"]

    def raises(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of %s" % (args, type(e).__name__, exc.__name__))
        raise AssertionError("%r must raise %s" % (args, exc.__name__))

    b = TextBuffer()
    assert b.text == "" and b.undo() is False and b.redo() is False
    b.insert(0, "a"); b.insert(1, "b"); b.insert(2, "c")
    assert b.text == "abc"
    assert b.undo() is True and b.text == "", "typing merges"
    assert b.redo() is True and b.text == "abc"
    assert b.redo() is False
    b.insert(0, "ab"); b.seal(); b.insert(2, "c")
    assert b.text == "abcabc"
    assert b.undo() and b.text == "ababc"
    b = TextBuffer()
    b.insert(0, "ab"); b.seal(); b.insert(2, "c")
    assert b.undo() and b.text == "ab", "seal splits"
    assert b.undo() and b.text == ""

    b = TextBuffer("hello world")
    assert b.delete(5, 6) == " world" and b.text == "hello"
    assert b.undo() and b.text == "hello world"
    assert b.undo() is False, "initial text is not undoable"
    assert b.redo() and b.text == "hello"
    b.undo()
    b.insert(5, ",")
    assert b.redo() is False, "new edit empties redo"
    assert b.text == "hello, world"

    b = TextBuffer("xyz")
    b.insert(1, "a"); b.insert(0, "b")
    assert b.text == "bxayz"
    assert b.undo() and b.text == "xayz", "non-contiguous inserts are separate"
    b = TextBuffer("xyz")
    b.insert(1, "a"); b.delete(0, 1); b.insert(1, "b")
    assert b.text == "abyz"
    assert b.undo() and b.text == "ayz", "a delete ends merging"
    b = TextBuffer()
    b.insert(0, "ab"); b.undo(); b.redo(); b.insert(2, "c")
    assert b.undo() and b.text == "ab", "redo ends merging"
    b = TextBuffer()
    b.insert(0, "ab"); b.insert(0, "x"); b.undo(); b.insert(2, "c")
    assert b.text == "abc" and b.undo() and b.text == "ab", "undo ends merging"
    b = TextBuffer()
    b.insert(0, "ab"); b.delete(0, 1); b.delete(0, 1)
    assert b.text == ""
    assert b.undo() and b.text == "b", "deletes never merge"

    b = TextBuffer("abc")
    b.insert(3, "d"); b.undo()
    b.insert(1, ""); assert b.delete(2, 0) == ""
    assert b.redo() and b.text == "abcd", "no-ops keep redo"
    b = TextBuffer()
    b.insert(0, "a"); b.insert(1, ""); b.delete(0, 0); b.insert(1, "b")
    assert b.undo() and b.text == "", "no-ops do not break merging"

    b = TextBuffer("", max_undo=2)
    b.insert(0, "a"); b.seal(); b.insert(1, "b"); b.seal(); b.insert(2, "c")
    assert b.undo() and b.undo() and b.text == "a"
    assert b.undo() is False and b.text == "a", "only 2 steps kept"
    b = TextBuffer("q", max_undo=0)
    b.insert(1, "r")
    assert b.undo() is False and b.text == "qr"
    b = TextBuffer("", max_undo=1)
    b.insert(0, "a"); b.insert(1, "b"); b.insert(2, "c")
    assert b.undo() and b.text == "", "merged step counts once"

    b = TextBuffer("abc")
    raises(IndexError, b.insert, 4, "x")
    raises(IndexError, b.insert, -1, "x")
    raises(ValueError, b.delete, 0, -1)
    raises(IndexError, b.delete, 2, 2)
    raises(IndexError, b.delete, -1, 1)
    raises(IndexError, b.delete, 4, 0)
    raises(ValueError, TextBuffer, "x", -1)
    assert b.text == "abc" and b.undo() is False
    b.insert(3, "d")
    raises(IndexError, b.insert, 9, "e")
    b.insert(4, "e")
    assert b.undo() and b.text == "abc", "a failed call does not break merging"

    rng = random.Random(24)
    for _ in range(60):
        max_undo = rng.choice([0, 1, 2, 3, 5, 100])
        text = rng.choice(["", "ab", "hello"])
        b = TextBuffer(text, max_undo)
        undo, redo, opened = [], [], False
        for _ in range(60):
            op = rng.choice(["ins", "ins", "ins", "type", "del", "undo", "redo", "seal"])
            if op in ("ins", "type"):
                if op == "type" and undo and undo[-1][0] == "ins":
                    pos = undo[-1][1] + len(undo[-1][2])
                    pos = min(pos, len(text))
                else:
                    pos = rng.randint(0, len(text))
                s = rng.choice(["", "x", "y", "zz"])
                b.insert(pos, s)
                if s:
                    text = text[:pos] + s + text[pos:]
                    if opened and undo and undo[-1][0] == "ins" and pos == undo[-1][1] + len(undo[-1][2]):
                        undo[-1][2] += s
                    else:
                        undo.append(["ins", pos, s])
                        undo = undo[max(0, len(undo) - max_undo):]
                    redo = []
                    opened = True
            elif op == "del":
                pos = rng.randint(0, len(text))
                length = rng.randint(0, len(text) - pos)
                gone = text[pos:pos + length]
                assert b.delete(pos, length) == gone
                if length:
                    text = text[:pos] + text[pos + length:]
                    undo.append(["del", pos, gone])
                    undo = undo[max(0, len(undo) - max_undo):]
                    redo = []
                    opened = False
            elif op == "undo":
                assert b.undo() is bool(undo)
                if undo:
                    kind, pos, s = step = undo.pop()
                    text = text[:pos] + text[pos + len(s):] if kind == "ins" else text[:pos] + s + text[pos:]
                    redo.append(step)
                    opened = False
            elif op == "redo":
                assert b.redo() is bool(redo)
                if redo:
                    kind, pos, s = step = redo.pop()
                    text = text[:pos] + s + text[pos:] if kind == "ins" else text[:pos] + text[pos + len(s):]
                    undo.append(step)
                    opened = False
            else:
                b.seal()
                opened = False
            assert b.text == text, (op, b.text, text)
