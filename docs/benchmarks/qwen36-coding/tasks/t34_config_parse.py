ID = "t34-config-parse"
TIER = 4
ENTRY = ["parse_config", "get_int", "get_bool"]

BUGGY = '''
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            key, value = line.split("=")
        except ValueError:
            continue
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        result[key] = value.strip()
    return result


def get_int(config, key, default=0):
    """The value of `key` (any case) in a parsed config as an int, or `default` when the key is
    absent. ValueError if the value is not a base-10 integer."""
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)


def get_bool(config, key, default=False):
    """The value of `key` (any case) as a bool: 1/yes/true/on are True and 0/no/false/off are
    False, in any letter case; `default` when the key is absent; ValueError for other values."""
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
'''

REPORT = ("A line like `url = https://example.org/?a=1&b=2` simply vanishes from the result. And when I made "
          "a typo, `timeout 30` without the '=', nothing told me: the setting was silently ignored.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


SPLIT_BLOCK = '''        try:
            key, value = line.split("=")
        except ValueError:
            continue
'''

REFERENCE = _edit(BUGGY, (SPLIT_BLOCK, '''        if "=" not in line:
            raise ValueError("line %d: no '='" % number)
        key, value = line.split("=", 1)
'''))

MUTANTS = [
    BUGGY,
    # only the first '=' split: a line without '=' is still silently dropped
    _edit(BUGGY, ('line.split("=")', 'line.split("=", 1)')),
    # the exception no longer swallowed, but a value with '=' now raises
    _edit(BUGGY, (SPLIT_BLOCK, '''        key, value = line.split("=")
''')),
    # partition without a check: "timeout 30" becomes a key with an empty value
    _edit(BUGGY, (SPLIT_BLOCK, '''        key, _, value = line.partition("=")
''')),
]


def check(ns):
    parse_config, get_int, get_bool = ns["parse_config"], ns["get_int"], ns["get_bool"]
    text = ("# settings\n\nName = Demo\nURL = https://example.org/?a=1&b=2\n  debug=ON  \n"
            "   # note = x\nname= Other \nempty =\nformula = a==b\n")
    assert parse_config(text) == {"name": "Other", "url": "https://example.org/?a=1&b=2", "debug": "ON",
                                  "empty": "", "formula": "a==b"}, "values may contain '='"
    assert parse_config("") == {}
    assert parse_config("\n   \n# only = a comment\n") == {}
    assert parse_config("a==b") == {"a": "=b"}
    for bad, number in (("a = 1\ntimeout 30\n", 2), (" = 5", 1), ("x=1\n\n# c\n= 2", 4), ("ok = 1\n\n[section]\n", 3)):
        try:
            parse_config(bad)
        except ValueError as e:
            assert "line %d" % number in str(e), "the message must name line %d: %r" % (number, str(e))
        else:
            raise AssertionError("a bad line must raise ValueError: %r" % bad)
    cfg = parse_config("Port = 8080\nRetries=-3\nname = x\nA=Yes\nb=off\nc=1\nd=maybe\nE = FALSE")
    assert get_int(cfg, "PORT") == 8080 and get_int(cfg, "retries", 5) == -3
    assert get_int(cfg, "missing", 7) == 7 and get_int(cfg, "missing") == 0
    assert get_bool(cfg, "a") is True and get_bool(cfg, "B") is False and get_bool(cfg, "c") is True
    assert get_bool(cfg, "e", True) is False
    assert get_bool(cfg, "missing") is False and get_bool(cfg, "missing", True) is True
    for call in (lambda: get_int(cfg, "name"), lambda: get_bool(cfg, "d")):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected")
