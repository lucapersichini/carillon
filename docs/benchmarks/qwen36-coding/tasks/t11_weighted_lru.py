ID = "t11-weighted-lru"
TIER = 2
ENTRY = ["WeightedLRU"]
PROMPT = """Write a Python class `WeightedLRU`: a least-recently-used cache whose capacity is a total weight instead of a number of entries.

- `WeightedLRU(capacity: int)` creates an empty cache; it raises ValueError if capacity < 1.
- `put(key, value, weight: int) -> list` stores value under key with the given weight and returns the list of keys this call evicted, in the order they were evicted. The weight must satisfy 1 <= weight <= capacity; otherwise put raises ValueError and leaves the cache completely unchanged. If key is already stored, its old entry is first removed (its old weight no longer counts, and the key is not reported as evicted). Then, while the total weight of the stored entries plus the new weight is greater than the capacity, the least recently used entry is evicted. Finally the new entry is stored as the most recently used one.
- `get(key, default=None)` returns the value stored under key and makes that entry the most recently used; for a key that is not stored it returns default and changes nothing.
- `peek(key, default=None)` is like get but never changes the recency order.
- `total_weight() -> int` is the sum of the weights of the stored entries.
- `keys() -> list` lists the stored keys from the least to the most recently used.
- `len(cache)` is the number of stored entries and `key in cache` tells whether key is stored; neither changes the recency order.

Example: with capacity 10, put("a", 1, 3), put("b", 2, 3), put("c", 3, 4) evict nothing (total 10); then get("a") makes the order b, c, a, and put("d", 4, 5) returns ["b", "c"]."""

REFERENCE = '''
from collections import OrderedDict


class WeightedLRU:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._data = OrderedDict()  # key -> (value, weight), least recently used first
        self._total = 0

    def put(self, key, value, weight):
        if weight < 1 or weight > self.capacity:
            raise ValueError("weight out of range")
        if key in self._data:
            self._total -= self._data.pop(key)[1]
        evicted = []
        while self._total + weight > self.capacity:
            old, (_, w) = self._data.popitem(last=False)
            self._total -= w
            evicted.append(old)
        self._data[key] = (value, weight)
        self._total += weight
        return evicted

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key][0]

    def peek(self, key, default=None):
        if key not in self._data:
            return default
        return self._data[key][0]

    def total_weight(self):
        return self._total

    def keys(self):
        return list(self._data)

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data
'''

_BASE = '''
from collections import OrderedDict


class WeightedLRU:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._data = OrderedDict()
        self._total = 0

%s

    def peek(self, key, default=None):
        if key not in self._data:
            return default
        return self._data[key][0]

    def total_weight(self):
        return self._total

    def keys(self):
        return list(self._data)

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data
'''

_PUT = '''
    def put(self, key, value, weight):
        if weight < 1 or weight > self.capacity:
            raise ValueError("weight out of range")
        if key in self._data:
            self._total -= self._data.pop(key)[1]
        evicted = []
        while self._total + weight > self.capacity:
            old, (_, w) = self._data.popitem(last=False)
            self._total -= w
            evicted.append(old)
        self._data[key] = (value, weight)
        self._total += weight
        return evicted
'''

_GET = '''
    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key][0]
'''

MUTANTS = [
    # evicts before removing the old entry of the same key
    _BASE % ('''
    def put(self, key, value, weight):
        if weight < 1 or weight > self.capacity:
            raise ValueError("weight out of range")
        evicted = []
        while self._total + weight > self.capacity:
            old, (_, w) = self._data.popitem(last=False)
            self._total -= w
            evicted.append(old)
        if key in self._data:
            self._total -= self._data.pop(key)[1]
        self._data[key] = (value, weight)
        self._total += weight
        return evicted
''' + _GET),
    # get does not refresh the recency
    _BASE % (_PUT + '''
    def get(self, key, default=None):
        if key not in self._data:
            return default
        return self._data[key][0]
'''),
    # evicts when the cache would be exactly full
    _BASE % (_PUT.replace("self._total + weight > self.capacity", "self._total + weight >= self.capacity") + _GET),
    # a too heavy entry empties the cache instead of raising
    _BASE % ('''
    def put(self, key, value, weight):
        if weight < 1:
            raise ValueError("weight out of range")
        if key in self._data:
            self._total -= self._data.pop(key)[1]
        evicted = []
        while self._data and self._total + weight > self.capacity:
            old, (_, w) = self._data.popitem(last=False)
            self._total -= w
            evicted.append(old)
        self._data[key] = (value, weight)
        self._total += weight
        return evicted
''' + _GET),
]


def check(ns):
    import random

    C = ns["WeightedLRU"]

    def raises(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return True
        return False

    assert raises(C, 0) and raises(C, -3), "capacity < 1 must raise ValueError"
    c = C(10)
    assert len(c) == 0 and c.total_weight() == 0 and c.keys() == []
    assert c.put("a", 1, 3) == []
    assert c.put("b", 2, 3) == []
    assert c.put("c", 3, 4) == [], "exactly full is allowed"
    assert c.total_weight() == 10 and len(c) == 3
    assert c.keys() == ["a", "b", "c"]
    assert c.get("a") == 1
    assert c.keys() == ["b", "c", "a"], "get refreshes"
    assert c.peek("b") == 2 and c.keys() == ["b", "c", "a"], "peek does not refresh"
    assert c.get("zz") is None and c.get("zz", 7) == 7 and c.peek("zz", 8) == 8
    assert "b" in c and "zz" not in c and c.keys() == ["b", "c", "a"]
    assert c.put("d", 4, 5) == ["b", "c"]
    assert c.keys() == ["a", "d"] and c.total_weight() == 8
    assert c.put("a", 10, 5) == [], "old weight of a replaced key does not count"
    assert c.keys() == ["d", "a"] and c.get("a") == 10 and c.total_weight() == 10
    assert c.put("a", 11, 9) == ["d"], "a replaced key is never reported as evicted"
    assert c.keys() == ["a"] and c.total_weight() == 9 and len(c) == 1
    for w in (0, -1, 11):
        assert raises(c.put, "e", 5, w), "bad weight %d must raise ValueError" % w
    assert raises(c.put, "a", 0, 11), "bad weight on a stored key must raise ValueError"
    assert c.keys() == ["a"] and c.peek("a") == 11 and c.total_weight() == 9, "a failed put changes nothing"
    assert c.put("f", 6, 10) == ["a"]
    assert c.keys() == ["f"] and c.total_weight() == 10
    assert c.put(("t", 1), "tuple", 1) == ["f"]
    assert c.keys() == [("t", 1)] and c.peek(("t", 1)) == "tuple"

    # a stored None value is returned, not mistaken for missing
    c2 = C(3)
    c2.put("x", None, 1)
    assert c2.get("x", 5) is None and c2.peek("x", 5) is None

    # random operations against a plain model
    rng = random.Random(11)
    for trial in range(40):
        cap = rng.randint(1, 12)
        c = C(cap)
        model = []  # [key, value, weight], least recently used first
        for step in range(60):
            op = rng.random()
            key = rng.randint(0, 6)
            if op < 0.5:
                w = rng.randint(-1, cap + 1)
                v = rng.randint(0, 99)
                if w < 1 or w > cap:
                    assert raises(c.put, key, v, w)
                else:
                    model = [e for e in model if e[0] != key]
                    ev = []
                    while sum(e[2] for e in model) + w > cap:
                        ev.append(model.pop(0)[0])
                    model.append([key, v, w])
                    got = c.put(key, v, w)
                    assert got == ev, "put(%r, w=%d) evicted %r, expected %r" % (key, w, got, ev)
            elif op < 0.8:
                hit = [e for e in model if e[0] == key]
                if hit:
                    model.remove(hit[0])
                    model.append(hit[0])
                    assert c.get(key, "miss") == hit[0][1]
                else:
                    assert c.get(key, "miss") == "miss"
            else:
                hit = [e for e in model if e[0] == key]
                assert c.peek(key, "miss") == (hit[0][1] if hit else "miss")
            assert c.keys() == [e[0] for e in model], "order after step %d" % step
            assert c.total_weight() == sum(e[2] for e in model)
            assert len(c) == len(model)
            assert (key in c) == any(e[0] == key for e in model)
