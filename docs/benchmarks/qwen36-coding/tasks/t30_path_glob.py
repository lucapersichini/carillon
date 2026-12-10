ID = "t30-path-glob"
TIER = 3
ENTRY = ["glob_match"]
PROMPT = """Write a Python function `glob_match(pattern: str, path: str) -> bool` that tells whether the whole path matches a glob pattern. Do not use fnmatch, glob or pathlib (their rules differ).

The pattern and the path are first split into segments at every "/" (nothing can hide a "/": not a backslash, not brackets). Matching is case-sensitive and dot files are not special.

Segments: a pattern segment that is exactly "**" matches zero or more whole path segments ("a/**/b" matches "a/b", "a/x/b" and "a/x/y/b"; "a/**" matches "a" and "a/x/y"; "**" matches every path). Any other pattern segment matches exactly one path segment, character by character:
- "?" matches any one character;
- "*" matches any run of characters, including none;
- a backslash makes the next character literal ("\\*" matches only "*", "\\\\" matches one backslash);
- "[...]" matches one character from a class; "[!...]" one character NOT in the class. In a class: a "]" right after "[" or "[!" is a literal "]", a later "]" closes the class; "x-y" is the range of characters from x to y inclusive; a "-" first or last in the class is literal; a backslash makes the next character literal (it can also be a range end);
- any other character matches itself.

ValueError, raised for a malformed pattern whatever the path is:
- two wildcard "*" next to each other anywhere except a whole "**" segment ("a**", "**.py", "x/***"); a "*" after a backslash or inside brackets is a literal character, not a wildcard, so "\\**" (a literal "*" then a wildcard) is valid;
- a backslash at the end of a segment (so also "\\/" and a pattern ending in a backslash);
- a "[" with no closing "]" in its segment ("[a", "[]", "[!]", "[a/b]");
- a range whose first character is greater than its last ("[z-a]").

Examples: glob_match("src/**/*.py", "src/a/b/c.py") is True; glob_match("*.py", "a/b.py") is False; glob_match("[!a-c]?.txt", "d1.txt") is True."""

REFERENCE = '''
import functools


def _escaped(seg, i):
    if i >= len(seg):
        raise ValueError("backslash at the end of a segment")
    return seg[i]


def _parse_class(seg, i):
    negate = False
    if i < len(seg) and seg[i] == "!":
        negate = True
        i += 1
    ranges = []
    first = True
    while True:
        if i >= len(seg):
            raise ValueError("unclosed [")
        c = seg[i]
        if c == "]" and not first:
            return i + 1, ("class", negate, ranges)
        first = False
        if c == "\\\\":
            c = _escaped(seg, i + 1)
            i += 2
        else:
            i += 1
        if i + 1 < len(seg) and seg[i] == "-" and seg[i + 1] != "]":
            if seg[i + 1] == "\\\\":
                hi = _escaped(seg, i + 2)
                i += 3
            else:
                hi = seg[i + 1]
                i += 2
            if c > hi:
                raise ValueError("bad range")
            ranges.append((c, hi))
        else:
            ranges.append((c, c))


def _parse_segment(seg):
    if seg == "**":
        return "**"
    tokens = []
    i = 0
    while i < len(seg):
        c = seg[i]
        if c == "\\\\":
            tokens.append(("lit", _escaped(seg, i + 1)))
            i += 2
        elif c == "*":
            if i + 1 < len(seg) and seg[i + 1] == "*":
                raise ValueError("** inside a segment")
            tokens.append(("star",))
            i += 1
        elif c == "?":
            tokens.append(("one",))
            i += 1
        elif c == "[":
            i, token = _parse_class(seg, i + 1)
            tokens.append(token)
        else:
            tokens.append(("lit", c))
            i += 1
    return tokens


def _one(token, ch):
    if token[0] == "one":
        return True
    if token[0] == "lit":
        return token[1] == ch
    inside = any(lo <= ch <= hi for lo, hi in token[2])
    return inside != token[1]


def _match_segment(tokens, text):
    states = {0}
    for token in tokens:
        if token[0] == "star":
            states = set(range(min(states), len(text) + 1))
        else:
            states = {p + 1 for p in states if p < len(text) and _one(token, text[p])}
        if not states:
            return False
    return len(text) in states


def glob_match(pattern, path):
    pats = [_parse_segment(seg) for seg in pattern.split("/")]
    segs = path.split("/")

    @functools.lru_cache(maxsize=None)
    def go(i, j):
        if i == len(pats):
            return j == len(segs)
        if pats[i] == "**":
            return any(go(i + 1, k) for k in range(j, len(segs) + 1))
        return j < len(segs) and _match_segment(pats[i], segs[j]) and go(i + 1, j + 1)

    return go(0, 0)
'''

MUTANTS = [
    # "**" must match at least one segment
    REFERENCE.replace("return any(go(i + 1, k) for k in range(j, len(segs) + 1))", "return any(go(i + 1, k) for k in range(j + 1, len(segs) + 1))"),
    # "[!...]" negation ignored
    REFERENCE.replace("    return inside != token[1]", "    return inside"),
    # "]" right after "[" closes the class
    REFERENCE.replace('''        if c == "]" and not first:''', '''        if c == "]":'''),
    # "**" inside a segment behaves like "*"
    REFERENCE.replace('''            if i + 1 < len(seg) and seg[i + 1] == "*":
                raise ValueError("** inside a segment")
''', ""),
    # no backslash escapes outside classes
    REFERENCE.replace('''        if c == "\\\\":
            tokens.append(("lit", _escaped(seg, i + 1)))
            i += 2
        elif c == "*":''', '''        if c == "*":'''),
    # a reversed range is just empty
    REFERENCE.replace('''            if c > hi:
                raise ValueError("bad range")
''', ""),
    # "*" crosses "/" (matching on the whole path)
    REFERENCE.replace('''def glob_match(pattern, path):
    pats = [_parse_segment(seg) for seg in pattern.split("/")]''', '''def glob_match(pattern, path):
    if "**" not in pattern.split("/"):
        tokens = []
        for k, seg in enumerate(pattern.split("/")):
            if k:
                tokens.append(("lit", "/"))
            tokens += _parse_segment(seg)
        return _match_segment(tokens, path)
    pats = [_parse_segment(seg) for seg in pattern.split("/")]'''),
    # the pattern is checked lazily, segment by segment
    REFERENCE.replace('''    pats = [_parse_segment(seg) for seg in pattern.split("/")]
    segs = path.split("/")''', '''    raw = pattern.split("/")
    segs = path.split("/")

    class Lazy:
        def __len__(self):
            return len(raw)

        def __getitem__(self, i):
            return _parse_segment(raw[i])

    pats = Lazy()'''),
]


def check(ns):
    import random
    import re
    glob_match = ns["glob_match"]

    def raises(pattern, path="x"):
        try:
            glob_match(pattern, path)
        except ValueError:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of ValueError" % (pattern, type(e).__name__))
        raise AssertionError("%r must raise ValueError" % pattern)

    def to_regex(pattern):  # independent translation, for valid patterns only
        out = []
        for seg in pattern.split("/"):
            if seg == "**":
                out.append("(?:/[^/]*)*")
                continue
            out.append("/")
            i = 0
            while i < len(seg):
                c = seg[i]
                if c == "\\":
                    out.append(re.escape(seg[i + 1])); i += 2
                elif c == "*":
                    out.append("[^/]*"); i += 1
                elif c == "?":
                    out.append("[^/]"); i += 1
                elif c == "[":
                    j = i + 1
                    neg = j < len(seg) and seg[j] == "!"
                    j += neg
                    items, first = [], True
                    while seg[j] != "]" or first:
                        first = False
                        ch = seg[j + 1] if seg[j] == "\\" else seg[j]
                        j += 2 if seg[j] == "\\" else 1
                        if seg[j] == "-" and seg[j + 1] != "]":
                            hi = seg[j + 2] if seg[j + 1] == "\\" else seg[j + 1]
                            j += 3 if seg[j + 1] == "\\" else 2
                            items.append(re.escape(ch) + "-" + re.escape(hi))
                        else:
                            items.append(re.escape(ch))
                    out.append("[" + ("^/" if neg else "") + "".join(items) + "]")
                    i = j + 1
                else:
                    out.append(re.escape(c)); i += 1
        return re.compile("".join(out))

    yes = [("src/**/*.py", "src/a/b/c.py"), ("src/**/*.py", "src/c.py"), ("a/**/b", "a/b"), ("a/**/b", "a/x/b"),
           ("a/**/b", "a/x/y/b"), ("a/**", "a"), ("a/**", "a/x/y"), ("**", ""), ("**", "a/b/c"), ("**/b", "b"),
           ("**/b", "x/y/b"), ("[!a-c]?.txt", "d1.txt"), ("*", ""), ("*", "abc"), ("a*c", "ac"), ("a*c", "abbbc"),
           ("?", "x"), ("\\*", "*"), ("\\\\", "\\"), ("a\\?", "a?"), ("[]a]", "]"), ("[]a]", "a"), ("[!]a]", "b"),
           ("[a-]", "-"), ("[-a]", "-"), ("[a-c]", "b"), ("[\\]]", "]"), ("[a\\-z]", "-"), ("[\\!a]", "!"),
           ("[a-\\z]", "m"), (".*", ".hidden"), ("*.tar.gz", "x.tar.gz"), ("a/*/c", "a/b/c"), ("a/*/c", "a//c"),
           ("/a", "/a"), ("a/", "a/"), ("**/**", "x"), ("a/**/**/b", "a/b"), ("*a*b*", "xaybz"), ("[!!]", "x"),
           ("a\\\\/b", "a\\/b"), ("A", "A"), ("[*?]", "?"), ("\\[a]", "[a]")]
    no = [("*.py", "a/b.py"), ("a/**/b", "a/xb"), ("a/**", "ab"), ("**/b", "ab"), ("?", ""), ("?", "ab"), ("a?c", "a/c"),
          ("a*c", "a/c"), ("[!a-c]?.txt", "b1.txt"), ("\\*", "x"), ("a", "A"), ("[a-c]", "d"), ("[]a]", "b"),
          ("[!]a]", "]"), ("[a-]", "b"), ("a/*/c", "a/b/x/c"), ("a/*", "a"), ("*", "a/b"), ("a", "a/"), ("/a", "a"),
          ("[a\\-z]", "m"), ("a\\?", "ab"), ("src/**/*.py", "src/a/b/c.pyc"), ("[!!]", "!"), ("**/a/**", "b"),
          ("a/**/b/**/c", "a/c")]
    for pattern, path in yes:
        assert glob_match(pattern, path) is True, (pattern, path)
        assert to_regex(pattern).fullmatch("/" + path), ("self-test", pattern, path)
    for pattern, path in no:
        assert glob_match(pattern, path) is False, (pattern, path)
        assert not to_regex(pattern).fullmatch("/" + path), ("self-test", pattern, path)

    for bad in ["a**", "**.py", "x/***", "**b/c", "a/b**", "a\\", "a\\/b", "\\", "[a", "[]", "[!]", "[a/b]", "[!",
                "[z-a]", "[b-a]x", "ok/[c-a]", "x/[", "[\\", "a/**x/b", "*\\"]:
        raises(bad)
        raises(bad, "a/b/c")
    raises("nomatch/[", "other/path")
    raises("q/**/z**", "x")

    rng = random.Random(30)
    seg_tokens = ["a", "b", "c", "?", "*", "[ab]", "[!a]", "[a-c]", "[]a]", "[!]b]", "\\*", "\\?", "\\\\", "[a-]", "*"]
    for _ in range(600):
        segments = []
        for _ in range(rng.randint(1, 4)):
            if rng.random() < 0.2:
                segments.append("**")
                continue
            seg, last_star = "", False
            for _ in range(rng.randint(0, 3)):
                tok = rng.choice(seg_tokens)
                if tok == "*" and last_star:
                    continue
                seg += tok
                last_star = tok == "*"
            segments.append(seg)
        pattern = "/".join(segments)
        path = "/".join("".join(rng.choice("abc*?]-\\") for _ in range(rng.randint(0, 3))) for _ in range(rng.randint(1, 4)))
        want = bool(to_regex(pattern).fullmatch("/" + path))
        assert glob_match(pattern, path) is want, (pattern, path, want)
    deep = "/".join(["x"] * 30)
    assert glob_match("**/**/**/**/y", deep) is False
    assert glob_match("**/x/**/x/**", deep) is True
