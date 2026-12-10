ID = "t20-word-wrap"
TIER = 2
ENTRY = ["wrap"]
PROMPT = """Write a Python function `wrap(text: str, width: int) -> list[str]` that fills text into lines of at most width characters, following exactly these rules (they differ from the textwrap module's, so do not use it).

- Words are the maximal runs of non-whitespace characters. The text is split into lines at "\\n"; a line that is empty or holds only whitespace is blank. Paragraphs are separated by one or more blank lines; inside a paragraph, the line breaks are just whitespace between words.
- Each paragraph is filled greedily, word by word: a word goes on the current line, after a single space, if the line then still has at most width characters; otherwise the current line is finished and the word starts a new line. Output lines never start or end with a space.
- A word longer than width finishes the current line (if it is not empty) and is then cut into pieces from its start: every piece except the last has exactly width characters and is a line of its own; the last piece (1 to width characters) becomes the current line, and the following words may join it.
- Between two paragraphs the result holds one empty string "". A text without any word gives [].
- Raise ValueError if width < 1.

Examples: wrap("The quick brown fox", 10) == ["The quick", "brown fox"]; wrap("a abcdefghij b", 4) == ["a", "abcd", "efgh", "ij b"]; wrap("one\\ntwo\\n\\n\\nthree", 20) == ["one two", "", "three"]."""

REFERENCE = '''
def wrap(text, width):
    if width < 1:
        raise ValueError("width must be at least 1")
    paragraphs, current = [], []
    for line in text.split("\\n"):
        words = line.split()
        if words:
            current.extend(words)
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)
    out = []
    for words in paragraphs:
        if out:
            out.append("")
        line = ""
        for word in words:
            if len(word) > width:
                if line:
                    out.append(line)
                while len(word) > width:
                    out.append(word[:width])
                    word = word[width:]
                line = word
            elif not line:
                line = word
            elif len(line) + 1 + len(word) <= width:
                line += " " + word
            else:
                out.append(line)
                line = word
        if line:
            out.append(line)
    return out
'''

MUTANTS = [
    # the textwrap module, one paragraph at a time
    '''
import textwrap


def wrap(text, width):
    if width < 1:
        raise ValueError("width must be at least 1")
    paragraphs, current = [], []
    for line in text.split("\\n"):
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    out = []
    for p in paragraphs:
        if out:
            out.append("")
        out.extend(textwrap.wrap(p, width))
    return out
''',
    # a line may only reach width - 1 characters
    REFERENCE.replace("elif len(line) + 1 + len(word) <= width:", "elif len(line) + 1 + len(word) < width:"),
    # one empty string per blank line
    REFERENCE.replace("        elif current:\n", "        elif current or paragraphs:\n").replace(
        "    if current:\n        paragraphs.append(current)\n",
        "    if current:\n        paragraphs.append(current)\n    while paragraphs and not paragraphs[-1]:\n        paragraphs.pop()\n"),
    # paragraphs ignored
    '''
def wrap(text, width):
    if width < 1:
        raise ValueError("width must be at least 1")
    out, line = [], ""
    for word in text.split():
        if len(word) > width:
            if line:
                out.append(line)
            while len(word) > width:
                out.append(word[:width])
                word = word[width:]
            line = word
        elif not line:
            line = word
        elif len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            out.append(line)
            line = word
    if line:
        out.append(line)
    return out
''',
    # the last piece of a long word is a line of its own
    REFERENCE.replace('''                while len(word) > width:
                    out.append(word[:width])
                    word = word[width:]
                line = word''', '''                while len(word) > width:
                    out.append(word[:width])
                    word = word[width:]
                out.append(word)
                line = ""'''),
]


def check(ns):
    import random

    wrap = ns["wrap"]

    cases = [
        (("The quick brown fox", 10), ["The quick", "brown fox"]),
        (("a abcdefghij b", 4), ["a", "abcd", "efgh", "ij b"]),
        (("one\ntwo\n\n\nthree", 20), ["one two", "", "three"]),
        (("", 5), []),
        (("   \n \t \n", 5), []),
        (("word", 4), ["word"]),
        (("word", 3), ["wor", "d"]),
        (("abcdefgh", 4), ["abcd", "efgh"]),
        (("abcdefgh x", 4), ["abcd", "efgh", "x"]),
        (("abcdefg x", 4), ["abcd", "efg", "x"]),
        (("abcdefg xy z", 5), ["abcde", "fg xy", "z"]),
        (("ab abcdefg", 5), ["ab", "abcde", "fg"]),
        (("aa bb cc", 5), ["aa bb", "cc"]),
        (("aa bb cc", 4), ["aa", "bb", "cc"]),
        (("a b c d e", 1), ["a", "b", "c", "d", "e"]),
        (("abc", 1), ["a", "b", "c"]),
        (("  lots   of\tspace \t here  ", 8), ["lots of", "space", "here"]),
        (("\n\npara one\n  \npara two\n\n", 40), ["para one", "", "para two"]),
        (("x\n\ny\n\nz", 3), ["x", "", "y", "", "z"]),
        (("x\n \n\t\n\ny", 3), ["x", "", "y"]),
        (("first line\nsecond line", 11), ["first line", "second line"]),
        (("first line\nsecond line", 22), ["first line second line"]),
        (("well-known co-operation", 10), ["well-known", "co-operati", "on"]),
        (("Hi. There.", 20), ["Hi. There."]),
        (("supercalifragilistic is long", 6), ["superc", "alifra", "gilist", "ic is", "long"]),
        (("a\n\nbbbbbbb", 3), ["a", "", "bbb", "bbb", "b"]),
    ]
    for args, want in cases:
        got = wrap(*args)
        assert got == want, "wrap%r gave %r, expected %r" % (args, got, want)
    for w in (0, -2):
        try:
            wrap("some words", w)
        except ValueError:
            pass
        else:
            raise AssertionError("width %d must raise ValueError" % w)

    def model(text, width):
        # an independent model: cut the words into pieces first, then fill
        paras = [[]]
        for line in text.split("\n"):
            ws = line.split()
            if ws:
                paras[-1].extend(ws)
            elif paras[-1]:
                paras.append([])
        paras = [p for p in paras if p]
        result = []
        for k, p in enumerate(paras):
            if k:
                result.append("")
            tokens = []  # (piece, stands alone, must start a line)
            for word in p:
                pieces = [word[i:i + width] for i in range(0, len(word), width)]
                for j, piece in enumerate(pieces):
                    tokens.append((piece, j < len(pieces) - 1, len(pieces) > 1 and j == 0))
            lines = []
            for piece, alone, fresh in tokens:
                if lines and not fresh and not lines[-1][1] and len(lines[-1][0]) + 1 + len(piece) <= width:
                    lines[-1][0] += " " + piece
                else:
                    lines.append([piece, alone])
            result.extend(l[0] for l in lines)
        return result

    rng = random.Random(20)
    alphabet = ["a", "bb", "ccc", "dddd", "eeeee", "ffffffffff", "gggggggggggggggggg", "\n", "\n\n", " \n \n", "\t"]
    for trial in range(400):
        parts = [rng.choice(alphabet) for _ in range(rng.randint(0, 14))]
        text = "".join(p + rng.choice([" ", "  ", "", "\n"]) for p in parts)
        width = rng.randint(1, 12)
        got, want = wrap(text, width), model(text, width)
        assert got == want, "wrap(%r, %d) gave %r, expected %r" % (text, width, got, want)
        assert all(len(l) <= width and l == l.strip() for l in got)


