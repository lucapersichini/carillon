```python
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
        if key in self._entries:
            # Update existing key: move to end to mark as most recently used
            self._entries.move_to_end(key)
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
        self._hits = 0
        self._misses = 0
        self._evictions = 0
```