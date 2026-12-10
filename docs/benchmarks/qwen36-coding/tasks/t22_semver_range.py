ID = "t22-semver-range"
TIER = 3
ENTRY = ["compare", "satisfies"]
PROMPT = """Write two Python functions for semantic versions.

A full version is "MAJOR.MINOR.PATCH" or "MAJOR.MINOR.PATCH-PRERELEASE". MAJOR, MINOR, PATCH are integers without leading zeros ("0" is fine, "01" is not). PRERELEASE is one or more identifiers separated by "."; an identifier is a non-empty string of ASCII letters, digits and "-"; an all-digit identifier is numeric and must not have leading zeros. Nothing else (no spaces, no "v", no "+build") is allowed.

`compare(a: str, b: str) -> int` returns -1, 0 or 1 as a is lower than, equal to, or higher than b:
- MAJOR, then MINOR, then PATCH numerically ("1.10.0" > "1.9.0");
- if equal, a version with a prerelease is lower than one without;
- prereleases are compared identifier by identifier: numeric ones numerically, others as strings (ASCII order), numeric lower than non-numeric; if one list is a prefix of the other, the shorter is lower. E.g. 1.0.0-alpha < 1.0.0-alpha.1 < 1.0.0-alpha.beta < 1.0.0-beta.2 < 1.0.0-beta.11 < 1.0.0-rc.1 < 1.0.0.

`satisfies(version: str, range_expr: str) -> bool`. A range is alternatives separated by "||", satisfied if any alternative is. An alternative is comparators separated by one or more spaces (extra spaces anywhere are ignored); all must hold. A comparator is:
- an operator >=, <=, >, < or = immediately followed by a full version;
- a full version alone: same as "=";
- "^V" with a full version V: >=V and below the version that bumps V's first non-zero part among MAJOR, MINOR, PATCH: ^1.2.3 is <2.0.0, ^0.2.3 is <0.3.0, ^0.0.3 is <0.0.4, ^0.0.0 is <0.0.1;
- a partial version: one to three "."-separated parts, each a number (no leading zeros) or a wildcard x, X or *, with only wildcards after a wildcard: "*", "x", "x.x.x" match any version; "1", "1.x", "1.x.x" mean >=1.0.0 <2.0.0; "1.2", "1.2.x" mean >=1.2.0 <1.3.0.
The bounds a partial version or "^" computes (like 2.0.0 for "1.x" or "^1.2.3") have no prerelease, while a version written in the range keeps its own (">=1.0.0-beta" and "^1.0.0-beta" start at 1.0.0-beta), and prereleases get no special treatment: 2.0.0-rc.1 satisfies "1.x" (it is below 2.0.0), 1.0.0-alpha does not.

Both functions raise ValueError for a malformed version; satisfies also for a malformed range, whatever the version is (the whole range is checked, even when an earlier alternative already holds): an empty alternative, an unknown comparator, an operator or "^" not immediately followed by a full version (">= 1.2.3", ">=1.2", "^1.x"), a number after a wildcard ("1.x.3")."""

REFERENCE = '''
import re

_NUM = r"(?:0|[1-9][0-9]*)"
_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_FULL = re.compile(r"(%s)\\.(%s)\\.(%s)(?:-(%s(?:\\.%s)*))?" % (_NUM, _NUM, _NUM, _IDENT, _IDENT))
_WILD = ("x", "X", "*")


def _parse(v):
    m = _FULL.fullmatch(v) if isinstance(v, str) else None
    if not m:
        raise ValueError("malformed version %r" % (v,))
    pre = m.group(4)
    ids = []
    if pre is not None:
        for ident in pre.split("."):
            ids.append((0, int(ident), "") if ident.isdigit() else (1, 0, ident))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0 if ids else 1, ids)


def compare(a, b):
    ka, kb = _parse(a), _parse(b)
    return (ka > kb) - (ka < kb)


def _comparators(token):
    for op in (">=", "<=", ">", "<", "="):
        if token.startswith(op):
            return [(op, _parse(token[len(op):]))]
    if token.startswith("^"):
        low = _parse(token[1:])
        major, minor, patch = low[:3]
        if major:
            high = (major + 1, 0, 0)
        elif minor:
            high = (0, minor + 1, 0)
        else:
            high = (0, 0, patch + 1)
        return [(">=", low), ("<", high + (1, []))]
    if _FULL.fullmatch(token):
        return [("=", _parse(token))]
    parts = token.split(".")
    if not 1 <= len(parts) <= 3:
        raise ValueError("bad comparator %r" % token)
    numbers = []
    for part in parts:
        if part in _WILD:
            numbers.append(None)
        elif re.fullmatch(_NUM, part):
            if numbers and numbers[-1] is None:
                raise ValueError("number after a wildcard")
            numbers.append(int(part))
        else:
            raise ValueError("bad comparator %r" % token)
    numbers = [n for n in numbers if n is not None]
    if not numbers:
        return []
    if len(numbers) == 1:
        return [(">=", (numbers[0], 0, 0, 1, [])), ("<", (numbers[0] + 1, 0, 0, 1, []))]
    if len(numbers) == 2:
        return [(">=", (numbers[0], numbers[1], 0, 1, [])), ("<", (numbers[0], numbers[1] + 1, 0, 1, []))]
    raise ValueError("bad comparator %r" % token)


def _holds(key, op, bound):
    return {">=": key >= bound, "<=": key <= bound, ">": key > bound, "<": key < bound, "=": key == bound}[op]


def satisfies(version, range_expr):
    key = _parse(version)
    alternatives = []
    for alternative in range_expr.split("||"):
        tokens = alternative.split()
        if not tokens:
            raise ValueError("empty alternative")
        comps = []
        for token in tokens:
            comps.extend(_comparators(token))
        alternatives.append(comps)
    return any(all(_holds(key, op, bound) for op, bound in comps) for comps in alternatives)
'''

MUTANTS = [
    # prerelease identifiers always compared as strings
    REFERENCE.replace('''ids.append((0, int(ident), "") if ident.isdigit() else (1, 0, ident))''', '''ids.append((1, 0, ident))'''),
    # a prerelease is ignored when comparing
    REFERENCE.replace('''return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0 if ids else 1, ids)''', '''return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 1, [])'''),
    # caret always bumps MAJOR
    REFERENCE.replace('''        if major:
            high = (major + 1, 0, 0)''', '''        if True:
            high = (major + 1, 0, 0)'''),
    # "1.2" partial treated as malformed (only x-ranges with a wildcard)
    REFERENCE.replace('''    numbers = [n for n in numbers if n is not None]''', '''    if None not in numbers and len(numbers) < 3:
        raise ValueError("partial")
    numbers = [n for n in numbers if n is not None]'''),
    # numeric parts compared as strings
    REFERENCE.replace('''    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0 if ids else 1, ids)''', '''    return (m.group(1), m.group(2), m.group(3), 0 if ids else 1, ids)''').replace('''        major, minor, patch = low[:3]''', '''        major, minor, patch = map(int, low[:3])''').replace('''            high = (major + 1, 0, 0)
        elif minor:
            high = (0, minor + 1, 0)
        else:
            high = (0, 0, patch + 1)''', '''            high = (str(major + 1), "0", "0")
        elif minor:
            high = ("0", str(minor + 1), "0")
        else:
            high = ("0", "0", str(patch + 1))''').replace('''        return [(">=", (numbers[0], 0, 0, 1, [])), ("<", (numbers[0] + 1, 0, 0, 1, []))]''', '''        return [(">=", (str(numbers[0]), "0", "0", 1, [])), ("<", (str(numbers[0] + 1), "0", "0", 1, []))]''').replace('''        return [(">=", (numbers[0], numbers[1], 0, 1, [])), ("<", (numbers[0], numbers[1] + 1, 0, 1, []))]''', '''        return [(">=", (str(numbers[0]), str(numbers[1]), "0", 1, [])), ("<", (str(numbers[0]), str(numbers[1] + 1), "0", 1, []))]'''),
    # leading zeros accepted
    REFERENCE.replace('''_NUM = r"(?:0|[1-9][0-9]*)"
_IDENT = r"(?:0|[1-9][0-9]*|''', '''_NUM = r"(?:[0-9]+)"
_IDENT = r"(?:[0-9]+|'''),
    # space after an operator tolerated: the operator alone is skipped
    REFERENCE.replace('''    for op in (">=", "<=", ">", "<", "="):
        if token.startswith(op):''', '''    if token in (">=", "<=", ">", "<", "="):
        return []
    for op in (">=", "<=", ">", "<", "="):
        if token.startswith(op):'''),
]


def check(ns):
    import itertools
    compare, satisfies = ns["compare"], ns["satisfies"]

    def raises(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of ValueError" % (args, type(e).__name__))
        raise AssertionError("%r must raise ValueError" % (args,))

    order = ["0.0.0", "0.0.1", "0.1.0", "0.9.9", "0.10.0", "1.0.0-0", "1.0.0-1", "1.0.0-2", "1.0.0-10", "1.0.0-a-b",
             "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
             "1.0.0-rc.1", "1.0.0", "1.0.1", "1.2.3", "1.9.0", "1.10.0", "1.10.1", "2.0.0-rc.1", "2.0.0", "10.0.0"]
    for i, j in itertools.product(range(len(order)), repeat=2):
        want = (i > j) - (i < j)
        assert compare(order[i], order[j]) == want, (order[i], order[j], want)
    assert compare("1.0.0-alpha.10", "1.0.0-alpha.9") == 1
    assert compare("1.0.0-9z", "1.0.0-10") == 1, "9z is not numeric"
    assert compare("1.0.0-alpha", "1.0.0-Alpha") == 1, "ASCII order"
    assert compare("1.0.0-x.1.2", "1.0.0-x.1") == 1
    for bad in ["1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "1.2.3-", "1.2.3-a..b", "1.2.3-01", "1.2.3-a.",
                "v1.2.3", "1.2.3 ", " 1.2.3", "1.2.x", "a.b.c", "1.2.3-a_b", "", "-1.2.3", "1.2.3+build"]:
        raises(compare, bad, "1.0.0")
        raises(compare, "1.0.0", bad)
        raises(satisfies, bad, "*")
    assert compare("1.2.3-0a", "1.2.3-0a") == 0

    def key(text):  # an independent precedence key for the versions used below
        core, _, pre = text.partition("-")
        ids = [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split(".")] if pre else []
        return tuple(int(p) for p in core.split(".")) + (0 if pre else 1, ids)

    def between(lo, hi, lo_incl=True, hi_incl=False):
        def pred(k):
            above = lo is None or (k >= key(lo) if lo_incl else k > key(lo))
            below = hi is None or (k <= key(hi) if hi_incl else k < key(hi))
            return above and below
        return pred

    def any_of(*preds):
        return lambda k: any(p(k) for p in preds)

    cases = [
        ("1.2.3", between("1.2.3", "1.2.3", True, True)),
        ("=1.2.3", between("1.2.3", "1.2.3", True, True)),
        (">=1.2.0 <2.0.0", between("1.2.0", "2.0.0")),
        (">1.2.3", between("1.2.3", None, False)),
        ("<=1.2.3", between(None, "1.2.3", True, True)),
        ("<1.0.0 || >=3.0.0", any_of(between(None, "1.0.0"), between("3.0.0", None))),
        ("1.x", between("1.0.0", "2.0.0")),
        ("1", between("1.0.0", "2.0.0")),
        ("1.X.*", between("1.0.0", "2.0.0")),
        ("1.2", between("1.2.0", "1.3.0")),
        ("1.2.x", between("1.2.0", "1.3.0")),
        ("*", between(None, None)),
        ("x || 1.2.3", between(None, None)),
        ("X", between(None, None)),
        ("x.x.x", between(None, None)),
        ("^1.2.3", between("1.2.3", "2.0.0")),
        ("^0.2.3", between("0.2.3", "0.3.0")),
        ("^0.0.3", between("0.0.3", "0.0.4")),
        ("^0.0.0", between("0.0.0", "0.0.1")),
        ("^1.0.0-beta", between("1.0.0-beta", "2.0.0")),
        ("  >=0.2.0   <=0.10.0  ||  2.x  ", any_of(between("0.2.0", "0.10.0", True, True), between("2.0.0", "3.0.0"))),
        (">=1.0.0-beta <1.0.0", between("1.0.0-beta", "1.0.0")),
        ("1.x <1.2.0 || ^3.1.0", any_of(between("1.0.0", "1.2.0"), between("3.1.0", "4.0.0"))),
        (">0.1.0 <=0.3.1 >=0.2.0 || 4", any_of(between("0.2.0", "0.3.1", True, True), between("4.0.0", "5.0.0"))),
    ]
    versions = []
    for major, minor, patch in itertools.product([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 10], [0, 1, 3, 4]):
        for pre in ["", "-beta", "-rc.1"]:
            versions.append("%d.%d.%d%s" % (major, minor, patch, pre))
    versions += ["1.0.0-beta.2", "1.0.0-alpha", "1.0.0-0", "0.10.0-9", "1.2.3-beta.11"]
    for expr, pred in cases:
        for text in versions:
            want = pred(key(text))
            got = satisfies(text, expr)
            assert got is want, (text, expr, want)
    assert satisfies("1.0.0-beta.11", ">=1.0.0-beta.2")
    assert not satisfies("1.0.0-beta.11", "<1.0.0-beta.2")
    assert satisfies("2.0.0-rc.1", "1.x") and not satisfies("1.0.0-alpha", "1.x")
    for bad in ["", "   ", "1.2.3 ||", "|| 1.2.3", "1.2.3 || || 2.0.0", ">= 1.2.3", ">=1.2", ">=1.x", "^1.2", "^1.x",
                "1.x.3", "x.1", "*.1.x", "~1.2.3", "!1.2.3", "1.2.3.4", "01", "1.02", "=>1.2.3", "1.2.3 | 2.0.0", "a"]:
        raises(satisfies, "1.2.3", bad)
