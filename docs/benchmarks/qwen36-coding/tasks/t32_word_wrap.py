ID = "t32-word-wrap"
TIER = 4
ENTRY = ["wrap", "wrap_paragraphs", "center"]

BUGGY = '''
def wrap(text, width):
    """Greedy word wrap. The words are the pieces of `text` between runs of whitespace. Each
    line takes as many of the following words as fit, joined by single spaces, so that no line
    is longer than `width`; a word longer than `width` stands alone on its own line, unbroken.
    Returns the list of lines ([] when the text has no words). ValueError if width < 1."""
    if width < 1:
        raise ValueError("width must be at least 1")
    lines = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) < width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def wrap_paragraphs(text, width):
    """Wraps each paragraph of `text` (paragraphs are separated by a blank line, "\\n\\n") on its
    own with wrap(paragraph, width), and puts one empty line between the paragraphs' lines.
    Returns (lines, block_width): the list of lines, and the length of the longest of them
    (0 when there are none)."""
    lines = []
    for number, paragraph in enumerate(text.split("\\n\\n")):
        if number:
            lines.append("")
        for line in wrap(paragraph, width):
            lines.append(line)
            width = max(width, len(line))
    return lines, width


def center(line, width):
    """Pads `line` with spaces to `width` characters, half on each side; when the padding is odd,
    the extra space goes on the right. A line `width` long or longer is returned unchanged."""
    padding = width - len(line)
    if padding <= 0:
        return line
    left = padding // 2
    return " " * left + line + " " * (padding - left)
'''

REPORT = ('Lines are broken too early: wrap("abc de fgh", 6) gives ["abc", "de fgh"] although "abc de" is '
          "exactly 6 characters. And in wrap_paragraphs, once a paragraph contains a long URL, every "
          "following paragraph is wrapped wider than the width I asked for.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


FIT = ("len(current) + 1 + len(word) < width:", "len(current) + 1 + len(word) <= width:")


def _shadow(start):
    return (("    lines = []\n    for number", "    lines = []\n    block_width = %s\n    for number" % start),
            ("width = max(width, len(line))", "block_width = max(block_width, len(line))"),
            ("return lines, width", "return lines, block_width"))


REFERENCE = _edit(BUGGY, FIT, *_shadow("0"))

MUTANTS = [
    BUGGY,
    # only the fit fixed: the requested width still grows
    _edit(BUGGY, FIT),
    # only the shadowed width fixed: lines still broken one character early
    _edit(BUGGY, *_shadow("0")),
    # the block width starts from the requested width instead of 0
    _edit(BUGGY, FIT, *_shadow("width")),
    # the block width taken afterwards, without a value for no lines
    _edit(BUGGY, FIT, ("            width = max(width, len(line))\n", ""),
          ("return lines, width", "return lines, max(len(line) for line in lines)")),
]


def check(ns):
    wrap, wrap_paragraphs = ns["wrap"], ns["wrap_paragraphs"]
    assert wrap("abc de fgh", 6) == ["abc de", "fgh"], "a line of exactly width characters must stay whole"
    assert wrap("aa bb", 5) == ["aa bb"]
    assert wrap("aa bb", 4) == ["aa", "bb"]
    assert wrap("the quick brown fox jumps", 10) == ["the quick", "brown fox", "jumps"]
    assert wrap("a b c", 3) == ["a b", "c"]
    assert wrap("a b c", 1) == ["a", "b", "c"]
    assert wrap("x", 1) == ["x"]
    assert wrap("a verylongword b", 5) == ["a", "verylongword", "b"]
    assert wrap("  one\ttwo\n three  ", 7) == ["one two", "three"]
    assert wrap("", 3) == [] and wrap("   \n ", 3) == []
    for bad in (0, -1):
        try:
            wrap("a b", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("width < 1 must raise ValueError")
    assert wrap_paragraphs("aaa bbb\n\nccc", 7) == (["aaa bbb", "", "ccc"], 7)
    url = "https://example.org/a/b"
    assert wrap_paragraphs("x " + url + "\n\none two three", 9) == (["x", url, "", "one two", "three"], len(url)), \
        "a long word must not widen the following paragraphs"
    assert wrap_paragraphs("ab cd", 10) == (["ab cd"], 5), "block width is the longest line"
    assert wrap_paragraphs("", 5) == ([], 0)
    assert wrap_paragraphs("one two three four\n\nfive", 9) == (["one two", "three", "four", "", "five"], 7)
    center = ns["center"]
    assert center("ab", 5) == " ab  " and center("abc", 5) == " abc " and center("", 2) == "  "
    assert center("abcdef", 3) == "abcdef" and center("abc", 3) == "abc"
    assert [center(line, 9) for line in wrap("one two three", 9)] == [" one two ", "  three  "]
