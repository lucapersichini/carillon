```python
class WeightedLRU:
    """A least-recently-used cache whose capacity is a total weight instead of a number of entries."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._total_weight = 0
        # OrderedDict to maintain insertion order and recency
        # We'll use collections.OrderedDict for O(1) operations
        from collections import OrderedDict
        self._cache = OrderedDict()  # key -> value
        self._weights = {}  # key -> weight

    def put(self, key, value, weight: int) -> list:
        if weight < 1 or weight > self._capacity:
            raise ValueError("weight must satisfy 1 <= weight <= capacity")
        
        evicted_keys = []
        
        # If key already exists, remove it first
        if key in self._cache:
            old_weight = self._weights[key]
            self._total_weight -= old_weight
            del self._cache[key]
            del self._weights[key]
            # Note: removing an existing key does NOT count as eviction
        
        # Now evict LRU entries until total_weight + weight <= capacity
        while self._total_weight + weight > self._capacity:
            # Pop the least recently used item (first item in OrderedDict)
            if not self._cache:
                break
            lru_key, lru_value = self._cache.popitem(last=False)
            lru_weight = self._weights.pop(lru_key)
            self._total_weight -= lru_weight
            evicted_keys.append(lru_key)
        
        # Insert the new entry
        self._cache[key] = value
        self._weights[key] = weight
        self._total_weight += weight
        # Move to end to mark as most recently used
        self._cache.move_to_end(key)
        
        return evicted_keys

    def get(self, key, default=None):
        if key not in self._cache:
            return default
        # Move to end to mark as most recently used
        self._cache.move_to_end(key)
        return self._cache[key]

    def peek(self, key, default=None):
        if key not in self._cache:
            return default
        return self._cache[key]

    def total_weight(self) -> int:
        return self._total_weight

    def keys(self) -> list:
        # Return keys from least to most recently used
        return list(self._cache.keys())

    def __len__(self):
        return len(self._cache)

    def __contains__(self, key):
        return key in self._cache
```