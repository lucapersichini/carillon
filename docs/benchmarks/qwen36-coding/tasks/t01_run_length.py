ID = "t01-run-length"
TIER = 1
ENTRY = ["encode", "decode"]
PROMPT = """Write two Python functions for run-length encoding of strings.

`encode(text: str) -> str` replaces every run of the same character by the run's length followed by the character, e.g. encode("aaabcc") == "3a1b2c". The empty string encodes to "".
`decode(code: str) -> str` is the inverse: decode("3a1b2c") == "aaabcc", and lengths may have several digits (decode("12x") is twelve "x"). The text to encode never contains digits.
decode raises ValueError if the code is malformed: a character without a length before it, or a length at the end with no character after it."""

REFERENCE = '''
def encode(text):
    out = []
    i = 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i]:
            j += 1
        out.append("%d%s" % (j - i, text[i]))
        i = j
    return "".join(out)


def decode(code):
    out = []
    digits = ""
    for ch in code:
        if ch.isdigit():
            digits += ch
        else:
            if not digits:
                raise ValueError("no length before " + ch)
            out.append(ch * int(digits))
            digits = ""
    if digits:
        raise ValueError("length at the end")
    return "".join(out)
'''

MUTANTS = [
    # one digit only
    '''
def encode(text):
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i]:
            j += 1
        out.append("%d%s" % (j - i, text[i]))
        i = j
    return "".join(out)


def decode(code):
    if len(code) % 2:
        raise ValueError("odd")
    return "".join(code[i + 1] * int(code[i]) for i in range(0, len(code), 2))
''',
    # no error on a trailing length
    '''
def encode(text):
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i]:
            j += 1
        out.append("%d%s" % (j - i, text[i]))
        i = j
    return "".join(out)


def decode(code):
    out, digits = [], ""
    for ch in code:
        if ch.isdigit():
            digits += ch
        else:
            out.append(ch * int(digits or "1"))
            digits = ""
    return "".join(out)
''',
]


def check(ns):
    encode, decode = ns["encode"], ns["decode"]
    assert encode("") == ""
    assert encode("aaabcc") == "3a1b2c"
    assert encode("abc") == "1a1b1c"
    assert encode("z" * 15) == "15z"
    assert encode("aAaa") == "1a1A2a"
    assert encode("  ..") == "2 2."
    assert decode("") == ""
    assert decode("3a1b2c") == "aaabcc"
    assert decode("12x") == "x" * 12
    assert decode("1 2.") == " .."
    for text in ["", "a", "abba", "x" * 101 + "y" * 9, "héé!!", "\n\n\t"]:
        assert decode(encode(text)) == text, text
    for bad in ["a", "3", "2ab", "12", "3a4"]:
        try:
            decode(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("decode(%r) must raise ValueError" % bad)
