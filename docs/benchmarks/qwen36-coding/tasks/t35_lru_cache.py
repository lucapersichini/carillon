ID = "t35-lru-cache"
TIER = 4
ENTRY = ["LRUCache"]

BUGGY = '''
from collections import OrderedDict


class LRUCache:
    """A cache of at most `capacity` entries (capacity >= 1, else ValueError) that evicts the
    least recently used entry when it is full.

    get(key, default=None) returns the stored value, or `default` when the key is absent; a get
    that finds the key is a hit and makes the entry the most recently used, one that does not is
    a miss. put(key, value) stores or replaces the value and makes the entry the most recently
    used; if the cache then holds more than `capacity` entries, the least recently used one is
    evicted. `key in cache`, len(cache) and keys() neither count nor change the order.
    stats() returns (hits, misses, evictions) counted since the cache was created or last
    cleared; clear() removes every entry and sets the three counters back to 0.
    """

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._entries = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key, default=None):
        if key in self._entries:
            self._hits += 1
            self._entries.move_to_end(key)
            return self._entries[key]
        self._misses += 1
        return default

    def put(self, key, value):
        self._entries[key] = value
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self._evictions += 1

    def __contains__(self, key):
        return key in self._entries

    def __len__(self):
        return len(self._entries)

    def keys(self):
        """The keys, from the least to the most recently used."""
        return list(self._entries)

    def stats(self):
        return (self._hits, self._misses, self._evictions)

    def clear(self):
        self._entries.clear()
'''

REPORT = ("After I update an entry with put(), it is still the first one thrown out when the cache fills up, "
          "as if I had never touched it. And after clear(), stats() still shows the old numbers.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


PUT = ("        self._entries[key] = value\n",
       "        self._entries[key] = value\n        self._entries.move_to_end(key)\n")
CLEAR = ("        self._entries.clear()\n",
         "        self._entries.clear()\n        self._hits = 0\n        self._misses = 0\n        self._evictions = 0\n")

REFERENCE = _edit(BUGGY, PUT, CLEAR)

MUTANTS = [
    BUGGY,
    # only clear() fixed
    _edit(BUGGY, CLEAR),
    # only put() fixed
    _edit(BUGGY, PUT),
    # move_to_end before the store: a new key raises KeyError
    _edit(BUGGY, ("        self._entries[key] = value\n",
                  "        self._entries.move_to_end(key)\n        self._entries[key] = value\n"), CLEAR),
    # clear() forgets the evictions counter
    _edit(BUGGY, PUT, ("        self._entries.clear()\n",
                       "        self._entries.clear()\n        self._hits = 0\n        self._misses = 0\n")),
]


def check(ns):
    LRUCache = ns["LRUCache"]
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.keys() == ["a", "b"]
    assert c.get("a") == 1
    assert c.keys() == ["b", "a"]
    c.put("c", 3)
    assert c.keys() == ["a", "c"] and "b" not in c
    assert c.get("b") is None and c.get("b", -1) == -1
    assert c.stats() == (1, 2, 1)
    c.put("a", 10)
    assert c.keys() == ["c", "a"], "put must make the entry the most recently used"
    c.put("d", 4)
    assert c.keys() == ["a", "d"], "the least recently used entry must be evicted"
    assert c.get("a") == 10 and c.get("d") == 4
    assert "zzz" not in c and "a" in c and len(c) == 2
    assert c.keys() == ["a", "d"], "`in` and len() must not change the order"
    assert c.stats() == (3, 2, 2)
    c.clear()
    assert len(c) == 0 and c.keys() == [] and c.stats() == (0, 0, 0), "clear() must reset the counters"
    c.put("x", 1)
    assert c.get("x") == 1 and c.get("y") is None and c.stats() == (1, 1, 0)
    one = LRUCache(1)
    one.put("p", 1)
    one.put("p", 2)
    assert one.stats() == (0, 0, 0) and one.get("p") == 2
    one.put("q", 3)
    assert one.keys() == ["q"] and one.stats() == (1, 0, 1)
    full = LRUCache(3)
    for k in "abc":
        full.put(k, k)
    full.put("b", "B")
    full.put("a", "A")
    full.put("e", "e")
    assert full.keys() == ["b", "a", "e"] and full.stats() == (0, 0, 1)
    try:
        LRUCache(0)
    except ValueError:
        pass
    else:
        raise AssertionError("capacity 0 must raise ValueError")
