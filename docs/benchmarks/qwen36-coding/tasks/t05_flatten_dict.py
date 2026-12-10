ID = "t05-flatten-dict"
TIER = 1
ENTRY = ["flatten", "unflatten"]
PROMPT = """Write two Python functions that convert between nested dictionaries and flat dictionaries with dotted keys.

`flatten(nested: dict) -> dict`: a value that is a non-empty dict is flattened recursively, its keys joined to the parent key with "."; every other value (including an empty dict, a list, None) is kept as it is under its dotted key: flatten({"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}}) == {"a.b": 1, "a.c.d": 2, "e": [3], "f": {}}. flatten raises ValueError if any key at any depth is not a str, is the empty string, or contains ".".

`unflatten(flat: dict) -> dict` is the inverse: each key is split on "." and its value is stored at that path, creating nested dicts as needed: unflatten({"a.b": 1, "a.c.d": 2, "e": 3}) == {"a": {"b": 1, "c": {"d": 2}}, "e": 3}. Values are stored as they are (a dict value is not merged with anything). unflatten raises ValueError if a key is not a str, if a key has an empty part (as in "", "a..b", ".a", "a."), or if two keys conflict, that is, the parts of one key are the first parts of the other: {"a": 1, "a.b": 2} and {"a.b": 2, "a": 1} both raise, as does {"a": {}, "a.b": 2}; but {"a": 1, "ab.c": 2} is fine ("a" is not a part of "ab.c").

Neither function modifies its argument."""

REFERENCE = '''
def flatten(nested):
    out = {}

    def walk(d, prefix):
        for k, v in d.items():
            if not isinstance(k, str) or not k or "." in k:
                raise ValueError("bad key %r" % (k,))
            if isinstance(v, dict) and v:
                walk(v, prefix + k + ".")
            else:
                out[prefix + k] = v

    walk(nested, "")
    return out


def unflatten(flat):
    for k in flat:
        if not isinstance(k, str) or "" in k.split("."):
            raise ValueError("bad key %r" % (k,))
    keys = set(flat)
    for k in flat:
        parts = k.split(".")
        for i in range(1, len(parts)):
            if ".".join(parts[:i]) in keys:
                raise ValueError("%r conflicts with %r" % (".".join(parts[:i]), k))
    out = {}
    for k, v in flat.items():
        parts = k.split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out
'''

_GOOD_FLATTEN = '''
def flatten(nested):
    out = {}

    def walk(d, prefix):
        for k, v in d.items():
            if not isinstance(k, str) or not k or "." in k:
                raise ValueError("bad key")
            if isinstance(v, dict) and v:
                walk(v, prefix + k + ".")
            else:
                out[prefix + k] = v

    walk(nested, "")
    return out
'''

_GOOD_UNFLATTEN = '''
def unflatten(flat):
    for k in flat:
        if not isinstance(k, str) or "" in k.split("."):
            raise ValueError("bad key")
    keys = set(flat)
    for k in flat:
        parts = k.split(".")
        for i in range(1, len(parts)):
            if ".".join(parts[:i]) in keys:
                raise ValueError("conflict")
    out = {}
    for k, v in flat.items():
        parts = k.split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out
'''

MUTANTS = [
    # an empty dict value disappears
    '''
def flatten(nested):
    out = {}

    def walk(d, prefix):
        for k, v in d.items():
            if not isinstance(k, str) or not k or "." in k:
                raise ValueError("bad key")
            if isinstance(v, dict):
                walk(v, prefix + k + ".")
            else:
                out[prefix + k] = v

    walk(nested, "")
    return out
''' + _GOOD_UNFLATTEN,
    # a key with a dot inside is accepted
    '''
def flatten(nested, prefix=""):
    out = {}
    for k, v in nested.items():
        if not isinstance(k, str) or not k:
            raise ValueError("bad key")
        if isinstance(v, dict) and v:
            out.update(flatten(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out
''' + _GOOD_UNFLATTEN,
    # a conflict is seen only when the shorter key comes first
    _GOOD_FLATTEN + '''

def unflatten(flat):
    out = {}
    for k, v in flat.items():
        if not isinstance(k, str):
            raise ValueError("key")
        parts = k.split(".")
        if "" in parts:
            raise ValueError("empty part")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError("conflict")
        node[parts[-1]] = v
    return out
''',
    # conflicts checked on the raw text: "a" wrongly conflicts with "ab.c"
    _GOOD_FLATTEN + '''

def unflatten(flat):
    for k in flat:
        if not isinstance(k, str) or "" in k.split("."):
            raise ValueError("bad key")
    for k1 in flat:
        for k2 in flat:
            if k1 != k2 and k2.startswith(k1):
                raise ValueError("conflict")
    out = {}
    for k, v in flat.items():
        parts = k.split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out
''',
    # empty parts are accepted
    _GOOD_FLATTEN + '''

def unflatten(flat):
    for k in flat:
        if not isinstance(k, str):
            raise ValueError("bad key")
    keys = set(flat)
    for k in flat:
        parts = k.split(".")
        for i in range(1, len(parts)):
            if ".".join(parts[:i]) in keys:
                raise ValueError("conflict")
    out = {}
    for k, v in flat.items():
        parts = k.split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out
''',
]


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def check(ns):
    import copy
    flatten, unflatten = ns["flatten"], ns["unflatten"]
    flats = [
        ({}, {}),
        ({"a": 1}, {"a": 1}),
        ({"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}}, {"a.b": 1, "a.c.d": 2, "e": [3], "f": {}}),
        ({"a": {"b": {"c": {}}}}, {"a.b.c": {}}),
        ({"x": None, "y": {"z": [1, {"k": 2}]}}, {"x": None, "y.z": [1, {"k": 2}]}),
        ({"k": {"k": {"k": 0}}, "kk": 1}, {"k.k.k": 0, "kk": 1}),
        ({"a b": {"c-d": "v"}}, {"a b.c-d": "v"}),
    ]
    for nested, want in flats:
        before = copy.deepcopy(nested)
        got = flatten(nested)
        assert got == want, "flatten(%r) must be %r, not %r" % (nested, want, got)
        assert nested == before, "flatten must not modify its argument"
    deep = {}
    node = deep
    for i in range(50):
        node["n%d" % i] = {}
        node = node["n%d" % i]
    node["leaf"] = 7
    assert flatten(deep) == {".".join("n%d" % i for i in range(50)) + ".leaf": 7}, "flatten of a deep chain"
    for bad in [{1: 2}, {"a": {2: 3}}, {"": 1}, {"a": {"": 1}}, {"a.b": 1}, {"a": {"b.c": 1}}, {"x": 1, "y": {"z": {None: 1}}}]:
        assert _raises(ValueError, flatten, bad), "flatten(%r) must raise ValueError" % bad
    unflats = [
        ({}, {}),
        ({"a": 1}, {"a": 1}),
        ({"a.b": 1, "a.c.d": 2, "e": 3}, {"a": {"b": 1, "c": {"d": 2}}, "e": 3}),
        ({"a": {}}, {"a": {}}),
        ({"a": {"x": 1}, "b.c": None}, {"a": {"x": 1}, "b": {"c": None}}),
        ({"ab": 1, "a.b": 2}, {"ab": 1, "a": {"b": 2}}),
        ({"a": 1, "ab.c": 2}, {"a": 1, "ab": {"c": 2}}),
        ({"ab.c": 2, "a": 1}, {"a": 1, "ab": {"c": 2}}),
        ({"a.b.c": 1, "a.b.d": 2, "a.e": 3}, {"a": {"b": {"c": 1, "d": 2}, "e": 3}}),
        ({"a.bc": 1, "a.b": 2}, {"a": {"bc": 1, "b": 2}}),
    ]
    for flat, want in unflats:
        before = copy.deepcopy(flat)
        got = unflatten(flat)
        assert got == want, "unflatten(%r) must be %r, not %r" % (flat, want, got)
        assert flat == before, "unflatten must not modify its argument"
    for bad in [{"a": 1, "a.b": 2}, {"a.b": 2, "a": 1}, {"a.b": 1, "a.b.c": 2}, {"a.b.c": 2, "a.b": 1}, {"a": {}, "a.b": 1},
                {"x.y": 0, "a.b.c.d": 1, "a.b": 2}, {"": 1}, {"a..b": 1}, {".a": 1}, {"a.": 1}, {".": 1}, {1: 2}, {("a",): 1}]:
        before = copy.deepcopy(bad)
        assert _raises(ValueError, unflatten, bad), "unflatten(%r) must raise ValueError" % bad
        assert bad == before, "unflatten must not modify its argument"
    for nested in [{"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}}, {"p": {"q": {"r": {"s": None}}}, "t": 0}, deep]:
        assert unflatten(flatten(nested)) == nested, "unflatten(flatten(x)) must give x back"
