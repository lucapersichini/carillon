ID = "t06-ttl-store"
TIER = 1
ENTRY = ["TTLStore"]
PROMPT = """Write a Python class `TTLStore`: a key-value store whose entries expire. It never reads a clock: every method receives the current time `now` (an int or a float) from the caller, and successive calls never go back in time.

- `TTLStore()` creates an empty store. Separate stores share nothing.
- `put(key, value, now, ttl) -> None` stores `value` (any object, None included) under `key` (any hashable), replacing any earlier entry for that key. The entry is live at the times t with t < now + ttl and expired from time now + ttl on. Raise ValueError if ttl <= 0; then nothing changes (an earlier entry for the key stays as it was).
- `get(key, now)` returns the value of the key's entry if it is live at `now`; otherwise (no entry, or expired) raises KeyError.
- `ttl_left(key, now)` returns the time the key's live entry has left, i.e. its expiry time minus `now`; raises KeyError if the key has no entry live at `now`.
- `live_count(now) -> int` returns the number of entries live at `now`.
- `purge(now) -> int` deletes every entry that is expired at `now` and returns how many it deleted.
Only `put` and `purge` change the store: `get`, `ttl_left` and `live_count` never delete or modify an entry, even an expired one."""

REFERENCE = '''
class TTLStore:
    def __init__(self):
        self._data = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._data[key] = (value, now + ttl)

    def _live(self, key, now):
        if key in self._data:
            value, expiry = self._data[key]
            if now < expiry:
                return value, expiry
        raise KeyError(key)

    def get(self, key, now):
        return self._live(key, now)[0]

    def ttl_left(self, key, now):
        return self._live(key, now)[1] - now

    def live_count(self, now):
        return sum(1 for _, expiry in self._data.values() if now < expiry)

    def purge(self, now):
        dead = [k for k, (_, expiry) in self._data.items() if now >= expiry]
        for k in dead:
            del self._data[k]
        return len(dead)
'''


def _store(put_check="ttl <= 0", live="now < expiry", get_body=None, count_body=None):
    get_body = get_body or "return self._live(key, now)[0]"
    count_body = count_body or "return sum(1 for _, expiry in self._data.values() if %s)" % live
    return '''
class TTLStore:
    def __init__(self):
        self._data = {}

    def put(self, key, value, now, ttl):
        if %s:
            raise ValueError("ttl")
        self._data[key] = (value, now + ttl)

    def _live(self, key, now):
        if key in self._data:
            value, expiry = self._data[key]
            if %s:
                return value, expiry
        raise KeyError(key)

    def get(self, key, now):
        %s

    def ttl_left(self, key, now):
        return self._live(key, now)[1] - now

    def live_count(self, now):
        %s

    def purge(self, now):
        dead = [k for k, (_, expiry) in self._data.items() if not (%s)]
        for k in dead:
            del self._data[k]
        return len(dead)
''' % (put_check, live, get_body, count_body, live)


MUTANTS = [
    # still live at the expiry time itself
    _store(live="now <= expiry"),
    # a ttl of 0 is accepted
    _store(put_check="ttl < 0"),
    # a stored None is taken for a missing key
    _store(get_body='''value = self._data.get(key, (None, 0))[0]
        if value is None or now >= self._data[key][1]:
            raise KeyError(key)
        return value'''),
    # expired entries are counted until purged
    _store(count_body="return len(self._data)"),
    # get drops an expired entry on the way, so purge later counts fewer
    _store(get_body='''if key in self._data and now >= self._data[key][1]:
            del self._data[key]
        return self._live(key, now)[0]'''),
    # all stores share one dict
    '''
class TTLStore:
    _data = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl")
        self._data[key] = (value, now + ttl)

    def _live(self, key, now):
        if key in self._data:
            value, expiry = self._data[key]
            if now < expiry:
                return value, expiry
        raise KeyError(key)

    def get(self, key, now):
        return self._live(key, now)[0]

    def ttl_left(self, key, now):
        return self._live(key, now)[1] - now

    def live_count(self, now):
        return sum(1 for _, expiry in self._data.values() if now < expiry)

    def purge(self, now):
        dead = [k for k, (_, expiry) in self._data.items() if now >= expiry]
        for k in dead:
            del self._data[k]
        return len(dead)
''',
]


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def check(ns):
    S = ns["TTLStore"]
    s = S()
    assert s.live_count(0) == 0, "a new store is empty"
    assert s.purge(0) == 0, "purging a new store deletes nothing"
    assert _raises(KeyError, s.get, "a", 0), "get of a missing key raises KeyError"
    assert _raises(KeyError, s.ttl_left, "a", 0), "ttl_left of a missing key raises KeyError"
    assert s.put("a", 1, 0, 10) is None, "put returns None"
    s.put("b", None, 0, 5)
    s.put(("t", 1), "x", 1, 0.5)
    assert s.get("a", 1) == 1
    assert s.get("b", 1) is None, "a stored None is returned, not taken for a missing key"
    assert s.get(("t", 1), 1) == "x"
    assert s.live_count(1) == 3
    assert s.ttl_left(("t", 1), 1.25) == 0.25, "ttl_left is expiry minus now"
    assert s.ttl_left("b", 1.25) == 3.75
    assert s.live_count(1.25) == 3
    assert _raises(KeyError, s.get, ("t", 1), 1.5), "an entry is expired at exactly now + ttl"
    assert _raises(KeyError, s.ttl_left, ("t", 1), 1.5), "ttl_left of an expired entry raises KeyError"
    assert s.live_count(1.5) == 2, "an entry expired at exactly now + ttl is not live"
    assert s.get("b", 4.75) is None
    assert s.live_count(4.75) == 2
    assert _raises(KeyError, s.get, "b", 5), "expired at exactly now + ttl"
    assert s.live_count(5) == 1
    assert s.get("a", 5) == 1
    assert s.purge(5) == 2, "purge deletes the two expired entries (get, ttl_left, live_count delete nothing)"
    assert s.purge(5) == 0, "a second purge finds nothing"
    assert s.live_count(5) == 1
    s.put("a", 2, 6, 3)
    assert s.get("a", 8) == 2, "put replaces the value"
    assert s.ttl_left("a", 8) == 1, "put replaces the expiry"
    assert _raises(KeyError, s.get, "a", 9), "the new expiry holds"
    s.put("a", 3, 9, 1)
    assert s.get("a", 9) == 3, "put after expiry stores again"
    for ttl in (0, -1, -0.5, 0.0):
        assert _raises(ValueError, s.put, "a", 4, 9, ttl), "put with ttl %r raises ValueError" % ttl
        assert _raises(ValueError, s.put, "new", 4, 9, ttl), "put with ttl %r raises ValueError" % ttl
    assert s.get("a", 9) == 3, "a failed put leaves the old entry"
    assert s.ttl_left("a", 9.5) == 0.5, "a failed put leaves the old expiry"
    assert _raises(KeyError, s.get, "new", 9.5), "a failed put stores nothing"
    assert s.live_count(9.5) == 1
    assert s.purge(20) == 1
    assert s.live_count(20) == 0
    assert s.purge(20) == 0
    assert _raises(KeyError, s.get, "a", 20)

    many = S()
    for i in range(1000):
        many.put(i, i * i, 0, i + 1)
    other = S()
    assert other.live_count(0) == 0, "separate stores share nothing"
    assert _raises(KeyError, other.get, 5, 0), "separate stores share nothing"
    other.put("only", 1, 0, 1)
    assert many.live_count(0) == 1000, "separate stores share nothing"
    assert _raises(KeyError, many.get, "only", 0), "separate stores share nothing"
    assert many.live_count(500) == 500
    assert many.get(500, 500) == 250000
    assert _raises(KeyError, many.get, 499, 500)
    assert many.purge(500) == 500
    assert many.live_count(500) == 500
    assert many.get(999, 999) == 998001
    assert many.purge(1000) == 500
    assert many.live_count(1000) == 0
