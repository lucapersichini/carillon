```python
class TTLStore:
    """A key-value store whose entries expire based on a provided current time."""

    def __init__(self):
        self._store = {}  # key -> (value, expiry_time)

    def put(self, key, value, now, ttl):
        """Store value under key, expiring at now + ttl."""
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        expiry = now + ttl
        self._store[key] = (value, expiry)

    def get(self, key, now):
        """Return the value for key if it is live at now, else raise KeyError."""
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        """Return the time left until the key's entry expires at now."""
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        """Return the number of entries that are live at now."""
        count = 0
        for key, (value, expiry) in self._store.items():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        """Delete all expired entries at now and return the number deleted."""
        expired_keys = []
        for key, (value, expiry) in self._store.items():
            if now >= expiry:
                expired_keys.append(key)
        for key in expired_keys:
            del self._store[key]
        return len(expired_keys)
```