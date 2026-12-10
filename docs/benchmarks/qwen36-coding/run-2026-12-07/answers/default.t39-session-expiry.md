```python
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
        if now >= last + self.ttl:
            self._remove(session_id)
            return None
        self._last_used[session_id] = now
        return self._users[session_id]

    def purge(self, now):
        """Removes every session expired at `now` and returns how many were removed."""
        removed = 0
        # Collect expired session IDs first to avoid modifying dict during iteration
        expired_ids = [sid for sid, last in self._last_used.items() if now >= last + self.ttl]
        for session_id in expired_ids:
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
```