ID = "t39-session-expiry"
TIER = 4
ENTRY = ["SessionStore"]

BUGGY = '''
class SessionStore:
    """Login sessions that expire `ttl` seconds after their last use (ttl > 0, else ValueError).
    The caller passes the time as integer seconds `now`, which never decreases.

    A session last used at time T is valid while now < T + ttl, and expired once now >= T + ttl.
    """

    def __init__(self, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self.ttl = ttl
        self._last_used = {}
        self._users = {}

    def open(self, session_id, user, now):
        """Starts session_id for user at time now (replacing any earlier session with that id)."""
        self._last_used[session_id] = now
        self._users[session_id] = user

    def touch(self, session_id, now):
        """Uses a session: returns its user and renews it to `now`. Returns None when the session
        is unknown or expired, and removes it if it was expired."""
        last = self._last_used.get(session_id)
        if last is None:
            return None
        if now > last + self.ttl:
            self._remove(session_id)
            return None
        self._last_used[session_id] = now
        return self._users[session_id]

    def purge(self, now):
        """Removes every session expired at `now` and returns how many were removed."""
        removed = 0
        for session_id, last in self._last_used.items():
            if now >= last + self.ttl:
                self._remove(session_id)
                removed += 1
        return removed

    def active_users(self, now):
        """Sorted list of the distinct users with at least one session valid at `now`.
        It neither renews nor removes sessions."""
        return sorted({self._users[s] for s, last in self._last_used.items() if now < last + self.ttl})

    def __len__(self):
        """Number of sessions stored, expired ones not yet removed included."""
        return len(self._last_used)

    def _remove(self, session_id):
        del self._last_used[session_id]
        del self._users[session_id]
'''

REPORT = ('purge() crashes with "RuntimeError: dictionary changed size during iteration" as soon as a '
          "session has expired. Also a session can still be used at the very second it expires: opened at "
          "time 10 with ttl 30, touch at 40 still returns the user.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


LOOP_OLD = "for session_id, last in self._last_used.items():"
LOOP = (LOOP_OLD, "for session_id, last in list(self._last_used.items()):")
TOUCH = ("if now > last + self.ttl:", "if now >= last + self.ttl:")

REFERENCE = _edit(BUGGY, LOOP, TOUCH)

MUTANTS = [
    BUGGY,
    # only purge fixed
    _edit(BUGGY, LOOP),
    # only the expiry second fixed
    _edit(BUGGY, TOUCH),
    # the RuntimeError swallowed: purge stops after the first removal
    _edit(BUGGY, TOUCH, ('''        removed = 0
        for session_id, last in self._last_used.items():
            if now >= last + self.ttl:
                self._remove(session_id)
                removed += 1
        return removed
''', '''        removed = 0
        try:
            for session_id, last in self._last_used.items():
                if now >= last + self.ttl:
                    self._remove(session_id)
                    removed += 1
        except RuntimeError:
            pass
        return removed
''')),
]


def check(ns):
    SessionStore = ns["SessionStore"]
    s = SessionStore(30)
    s.open("a", "ann", 0)
    s.open("b", "bob", 10)
    s.open("c", "ann", 20)
    assert len(s) == 3
    assert s.active_users(29) == ["ann", "bob"]
    assert s.touch("a", 29) == "ann"
    assert s.touch("b", 40) is None, "a session is expired at last use + ttl"
    assert len(s) == 2, "an expired session found by touch is removed"
    assert s.touch("b", 41) is None
    assert s.active_users(50) == ["ann"]
    assert len(s) == 2, "active_users removes nothing"
    assert s.purge(50) == 1
    assert len(s) == 1 and s.purge(50) == 0
    s.open("d", "dan", 55)
    s.open("e", "eve", 56)
    assert s.active_users(58) == ["ann", "dan", "eve"]
    assert s.purge(86) == 3, "every expired session is removed"
    assert len(s) == 0 and s.active_users(86) == []
    s.open("x", "xavier", 100)
    s.open("x", "xena", 110)
    assert len(s) == 1 and s.touch("x", 139) == "xena"
    assert s.touch("x", 169) is None and len(s) == 0
    s.open("y", "yan", 200)
    assert s.touch("y", 229) == "yan" and s.touch("y", 258) == "yan"
    assert s.active_users(287) == ["yan"] and s.active_users(288) == []
    assert s.touch("y", 288) is None
    t = SessionStore(5)
    for i in range(10):
        t.open("s%d" % i, "u%d" % (i % 3), i)
    assert t.purge(9) == 5 and len(t) == 5
    assert t.active_users(9) == ["u0", "u1", "u2"]
    try:
        SessionStore(0)
    except ValueError:
        pass
    else:
        raise AssertionError("ttl 0 must raise ValueError")
