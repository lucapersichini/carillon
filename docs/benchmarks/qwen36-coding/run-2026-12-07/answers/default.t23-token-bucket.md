```python
import math


class RateLimiter:
    """Per-key token-bucket rate limiter with an optional global bucket."""

    def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
        # Validate capacity and rate
        if capacity <= 0 or rate <= 0:
            raise ValueError("capacity and rate must both be > 0")
        
        # Validate global parameters
        if global_capacity is not None and global_rate is not None:
            if global_capacity <= 0 or global_rate <= 0:
                raise ValueError("global_capacity and global_rate must be both > 0")
        elif global_capacity is not None or global_rate is not None:
            raise ValueError("global_capacity and global_rate must be both None or both > 0")
        
        self._capacity = capacity
        self._rate = rate
        self._clock = clock
        self._global_capacity = global_capacity
        self._global_rate = global_rate
        
        # Per-key buckets: key -> (tokens, last_update_time)
        self._buckets: dict[str, tuple[float, float]] = {}
        
        # Global bucket: (tokens, last_update_time)
        self._global_tokens: float | None = None
        self._global_last_time: float | None = None
        
        if self._global_capacity is not None:
            self._global_tokens = self._global_capacity
            self._global_last_time = self._clock()

    def _refill(self, key: str) -> float:
        """Refill the key's bucket based on elapsed time. Returns current tokens."""
        now = self._clock()
        
        if key not in self._buckets:
            # First use: bucket starts full
            self._buckets[key] = (self._capacity, now)
            return self._capacity
        
        tokens, last_time = self._buckets[key]
        elapsed = now - last_time
        if elapsed > 0:
            tokens = min(self._capacity, tokens + elapsed * self._rate)
            self._buckets[key] = (tokens, now)
        
        return tokens

    def _refill_global(self) -> float:
        """Refill the global bucket based on elapsed time. Returns current tokens."""
        if self._global_capacity is None:
            return float('inf')
        
        now = self._clock()
        
        if self._global_last_time is None:
            self._global_tokens = self._global_capacity
            self._global_last_time = now
            return self._global_capacity
        
        elapsed = now - self._global_last_time
        if elapsed > 0:
            self._global_tokens = min(self._global_capacity, self._global_tokens + elapsed * self._global_rate)
            self._global_last_time = now
        
        return self._global_tokens

    def allow(self, key: str, cost: float = 1) -> bool:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        if cost > self._capacity:
            raise ValueError("cost cannot exceed capacity")
        if self._global_capacity is not None and cost > self._global_capacity:
            raise ValueError("cost cannot exceed global_capacity")
        
        # Refill key bucket
        key_tokens = self._refill(key)
        
        # Refill global bucket
        global_tokens = self._refill_global() if self._global_capacity is not None else float('inf')
        
        if key_tokens >= cost and global_tokens >= cost:
            # Deduct from key bucket
            self._buckets[key] = (key_tokens - cost, self._clock())
            # Deduct from global bucket
            if self._global_capacity is not None:
                self._global_tokens = global_tokens - cost
            return True
        else:
            return False

    def wait_time(self, key: str, cost: float = 1) -> float:
        if cost <= 0:
            raise ValueError("cost must be > 0")
        if cost > self._capacity:
            raise ValueError("cost cannot exceed capacity")
        if self._global_capacity is not None and cost > self._global_capacity:
            raise ValueError("cost cannot exceed global_capacity")
        
        # Refill key bucket
        key_tokens = self._refill(key)
        
        # Refill global bucket
        global_tokens = self._refill_global() if self._global_capacity is not None else float('inf')
        
        # Check if we can allow now
        if key_tokens >= cost and global_tokens >= cost:
            return 0.0
        
        # Calculate how long we need to wait for the key bucket
        key_wait = 0.0
        if key_tokens < cost:
            needed = cost - key_tokens
            key_wait = needed / self._rate
        
        # Calculate how long we need to wait for the global bucket
        global_wait = 0.0
        if self._global_capacity is not None and global_tokens < cost:
            needed = cost - global_tokens
            global_wait = needed / self._global_rate
        
        # We need to wait for both
        return max(key_wait, global_wait)

    def tokens(self, key: str) -> float:
        """Return the tokens the key's bucket holds now."""
        return self._refill(key)
```