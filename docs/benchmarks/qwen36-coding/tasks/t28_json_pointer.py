ID = "t28-json-pointer"
TIER = 3
ENTRY = ["pointer_get", "pointer_set", "pointer_remove"]
PROMPT = """Write three Python functions that use JSON Pointers (RFC 6901) on a document made of dicts, lists and scalars.

- `pointer_get(doc, pointer: str)` returns the value the pointer refers to.
- `pointer_set(doc, pointer: str, value)` stores value there, modifying doc in place, and returns doc; for the pointer "" it returns value and leaves doc unchanged.
- `pointer_remove(doc, pointer: str)` deletes the value from its parent and returns it; the pointer "" raises ValueError.

Syntax: "" refers to the whole document. Any other pointer must start with "/" (else ValueError) and is split at every "/" into tokens: "/a/b" has tokens "a" and "b", "/" has the single token "", "/a//b" has "a", "", "b". In a token "~1" stands for "/" and "~0" for "~", decoded so that "~01" becomes "~1" (not "/"). A "~" not followed by 0 or 1 raises ValueError. The whole pointer's syntax is checked before the document is used.

Walking: each token selects a child of the current value:
- a dict: the token is the key; a missing key raises KeyError;
- a list: the token must be "0", digits without a leading zero, or "-"; anything else ("01", "-1", "x", "") raises ValueError. "-" means the position after the last element. An index >= len(list), or "-", raises IndexError;
- any other value (str, int, None, ...) raises TypeError.

pointer_set and pointer_remove walk to the parent (all tokens but the last, same rules) and use the last token on it, with the same ValueError rule for list tokens and TypeError for a parent that is neither dict nor list:
- set on a dict adds or replaces the key; on a list it replaces the element at an index < len, appends for index == len or "-", and raises IndexError for an index > len;
- remove on a dict deletes the key (KeyError if missing); on a list it deletes the element at the index, shifting later ones (IndexError for an index >= len or "-").
A call that raises leaves doc unchanged.

Example: with doc = {"a/b": [1, 2], "m~n": 3}, pointer_get(doc, "/a~1b/1") == 2 and pointer_get(doc, "/m~0n") == 3."""

REFERENCE = '''
import re

_INDEX = re.compile(r"0|[1-9][0-9]*")


def _tokens(pointer):
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError("a pointer starts with /")
    tokens = []
    for raw in pointer[1:].split("/"):
        out, i = [], 0
        while i < len(raw):
            if raw[i] == "~":
                nxt = raw[i + 1:i + 2]
                if nxt == "0":
                    out.append("~")
                elif nxt == "1":
                    out.append("/")
                else:
                    raise ValueError("bad escape")
                i += 2
            else:
                out.append(raw[i])
                i += 1
        tokens.append("".join(out))
    return tokens


def _index(items, token, allow_end):
    if token == "-":
        index = len(items)
    elif _INDEX.fullmatch(token):
        index = int(token)
    else:
        raise ValueError("bad list index %r" % token)
    if index > len(items) or (index == len(items) and not allow_end):
        raise IndexError(token)
    return index


def _step(value, token):
    if isinstance(value, dict):
        if token not in value:
            raise KeyError(token)
        return value[token]
    if isinstance(value, list):
        return value[_index(value, token, False)]
    raise TypeError("cannot walk into %s" % type(value).__name__)


def _walk(doc, tokens):
    for token in tokens:
        doc = _step(doc, token)
    return doc


def pointer_get(doc, pointer):
    return _walk(doc, _tokens(pointer))


def pointer_set(doc, pointer, value):
    tokens = _tokens(pointer)
    if not tokens:
        return value
    parent, last = _walk(doc, tokens[:-1]), tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        index = _index(parent, last, True)
        if index == len(parent):
            parent.append(value)
        else:
            parent[index] = value
    else:
        raise TypeError("cannot set inside %s" % type(parent).__name__)
    return doc


def pointer_remove(doc, pointer):
    tokens = _tokens(pointer)
    if not tokens:
        raise ValueError("cannot remove the whole document")
    parent, last = _walk(doc, tokens[:-1]), tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise KeyError(last)
        return parent.pop(last)
    if isinstance(parent, list):
        return parent.pop(_index(parent, last, False))
    raise TypeError("cannot remove inside %s" % type(parent).__name__)
'''

MUTANTS = [
    # escapes decoded in the wrong order
    REFERENCE.replace('''    for raw in pointer[1:].split("/"):
        out, i = [], 0''', '''    for raw in pointer[1:].split("/"):
        raw = raw.replace("~0", "~")
        out, i = [], 0'''),
    # any int() token accepted as an index
    REFERENCE.replace('''    elif _INDEX.fullmatch(token):
        index = int(token)''', '''    elif token.lstrip("-").isdigit():
        index = int(token)
        if index < 0:
            index += len(items)'''),
    # set cannot append at index == len
    REFERENCE.replace("        index = _index(parent, last, True)", "        index = _index(parent, last, last == \"-\")"),
    # a pointer without a leading slash is accepted
    REFERENCE.replace('''    if not pointer.startswith("/"):
        raise ValueError("a pointer starts with /")
    tokens = []
    for raw in pointer[1:].split("/"):''', '''    if pointer.startswith("/"):
        pointer = pointer[1:]
    tokens = []
    for raw in pointer.split("/"):'''),
    # an unknown escape is kept as it is
    REFERENCE.replace('''                else:
                    raise ValueError("bad escape")
                i += 2''', '''                else:
                    out.append("~")
                    i += 1
                    continue
                i += 2'''),
    # walking into a scalar raises KeyError
    REFERENCE.replace('''    raise TypeError("cannot walk into %s" % type(value).__name__)''', '''    raise KeyError(token)'''),
    # set on "" returns doc
    REFERENCE.replace('''    if not tokens:
        return value
    parent''', '''    if not tokens:
        return doc
    parent'''),
    # syntax checked lazily, token by token
    REFERENCE.replace('''def pointer_get(doc, pointer):
    return _walk(doc, _tokens(pointer))''', '''def pointer_get(doc, pointer):
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise ValueError("a pointer starts with /")
    for raw in pointer[1:].split("/"):
        doc = _step(doc, _tokens("/" + raw)[0])
    return doc'''),
]


def check(ns):
    import copy
    import random
    get, put, remove = ns["pointer_get"], ns["pointer_set"], ns["pointer_remove"]

    def raises(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of %s" % (args[1:], type(e).__name__, exc.__name__))
        raise AssertionError("%r must raise %s" % (args[1:], exc.__name__))

    rfc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "c%d": 2, "e^f": 3, "g|h": 4, "i\\\\j": 5, 'k"l': 6, " ": 7, "m~n": 8}
    assert get(rfc, "") is rfc
    assert get(rfc, "/foo") is rfc["foo"]
    for pointer, want in [("/foo/0", "bar"), ("/foo/1", "baz"), ("/", 0), ("/a~1b", 1), ("/c%d", 2), ("/e^f", 3), ("/g|h", 4),
                          ("/i\\\\j", 5), ('/k"l', 6), ("/ ", 7), ("/m~0n", 8)]:
        assert get(rfc, pointer) == want, pointer
    tilde = {"~1": "tilde-one", "/": "slash", "~": "tilde", "": {"": "deep"}, "~0~1": "both"}
    assert get(tilde, "/~01") == "tilde-one", "~01 is ~1"
    assert get(tilde, "/~1") == "slash" and get(tilde, "/~0") == "tilde"
    assert get(tilde, "//") == "deep" and get(tilde, "/~00~01") == "both"
    nested = {"a": {"b": [10, {"c": None}, [5, 6]]}}
    assert get(nested, "/a/b/1/c") is None
    assert get(nested, "/a/b/2/1") == 6
    assert get(nested, "/a/b/0") == 10

    snapshot = copy.deepcopy(rfc)
    for pointer, exc in [("foo", ValueError), ("a/b", ValueError), ("/foo/01", ValueError), ("/foo/-1", ValueError),
                         ("/foo/x", ValueError), ("/foo/", ValueError), ("/foo/1.0", ValueError), ("/foo/+1", ValueError),
                         ("/foo/2", IndexError), ("/foo/-", IndexError), ("/nope", KeyError), ("/foo/0/x", TypeError),
                         ("/ /x", TypeError), ("/m~2n", ValueError), ("/m~", ValueError), ("/missing/a~2", ValueError),
                         ("/foo/9/~", ValueError), ("/A~1B", KeyError), ("/a~1b/0", TypeError)]:
        raises(exc, get, rfc, pointer)
        raises(exc, remove, rfc, pointer)
    assert rfc == snapshot, "failed calls change nothing"
    assert get({"x": [[1], [2, [3]]]}, "/x/1/1/0") == 3

    doc = {"foo": ["bar", "baz"], "k": {"x": 1}, "s": "text"}
    assert put(doc, "/foo/-", "qux") is doc
    assert doc["foo"] == ["bar", "baz", "qux"]
    put(doc, "/foo/3", "end")
    assert doc["foo"] == ["bar", "baz", "qux", "end"], "index == len appends"
    put(doc, "/foo/0", "BAR")
    assert doc["foo"][0] == "BAR" and len(doc["foo"]) == 4
    put(doc, "/new", [1])
    put(doc, "/k/x", 2)
    put(doc, "/k/a~1b", 3)
    put(doc, "/k/~0", 4)
    put(doc, "/", "empty-key")
    assert doc["new"] == [1] and doc["k"] == {"x": 2, "a/b": 3, "~": 4} and doc[""] == "empty-key"
    before = copy.deepcopy(doc)
    assert put(doc, "", {"other": 1}) == {"other": 1}
    assert doc == before, "set on '' leaves doc"
    for pointer, exc in [("/foo/9", IndexError), ("/foo/01", ValueError), ("/foo/-1", ValueError), ("/foo/x", ValueError),
                         ("/zz/y", KeyError), ("/s/0", TypeError), ("/k/x/y", TypeError), ("k", ValueError),
                         ("/foo/~2", ValueError), ("/foo/9/0", IndexError), ("/foo/-/a", IndexError)]:
        raises(exc, put, doc, pointer, "v")
    assert doc == before, "failed set changes nothing"
    assert put([1, 2], "/-", 3) == [1, 2, 3]
    assert put([], "/0", "a") == ["a"]

    doc = {"foo": ["bar", "baz", "qux"], "a/b": 1, "k": {"~": 2}, "n": None}
    assert remove(doc, "/foo/0") == "bar" and doc["foo"] == ["baz", "qux"]
    assert remove(doc, "/a~1b") == 1 and "a/b" not in doc
    assert remove(doc, "/k/~0") == 2 and doc["k"] == {}
    assert remove(doc, "/n") is None and "n" not in doc
    before = copy.deepcopy(doc)
    for pointer, exc in [("", ValueError), ("/foo/-", IndexError), ("/foo/2", IndexError), ("/foo/01", ValueError),
                         ("/nope", KeyError), ("/k/zz", KeyError), ("/foo/0/1", TypeError), ("foo", ValueError),
                         ("/foo/-1", ValueError), ("/x~", ValueError)]:
        raises(exc, remove, doc, pointer)
    assert doc == before, "failed remove changes nothing"
    lst = [0, 1, 2, 3]
    assert remove(lst, "/3") == 3 and remove(lst, "/1") == 1 and lst == [0, 2]

    def escape(key):
        return key.replace("~", "~0").replace("/", "~1")

    rng = random.Random(28)
    alphabet = ["a", "~", "/", "0", "1", "~1", "~0", "-", ""]

    def build(depth):
        if depth == 0 or rng.random() < 0.3:
            return rng.choice([0, "s", None, 1.5])
        if rng.random() < 0.5:
            return [build(depth - 1) for _ in range(rng.randint(0, 3))]
        return {"".join(rng.choice(alphabet) for _ in range(rng.randint(0, 3))): build(depth - 1) for _ in range(rng.randint(0, 3))}

    for _ in range(40):
        doc = build(4)
        stack = [("", doc)]
        while stack:
            pointer, value = stack.pop()
            assert get(doc, pointer) is value, pointer
            if isinstance(value, dict):
                stack += [(pointer + "/" + escape(k), v) for k, v in value.items()]
            elif isinstance(value, list):
                stack += [(pointer + "/" + str(i), v) for i, v in enumerate(value)]
