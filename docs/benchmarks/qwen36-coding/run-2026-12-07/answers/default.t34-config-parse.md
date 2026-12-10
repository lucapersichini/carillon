```python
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
        if "=" not in line:
            raise ValueError("line %d: no '=' found" % number)
        key, value = line.split("=", 1)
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
```