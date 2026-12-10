ID = "t23-token-bucket"
TIER = 3
ENTRY = ["RateLimiter"]
PROMPT = """Write a Python class `RateLimiter`, a per-key token-bucket rate limiter with an optional global bucket shared by all keys. It never reads the real time: it calls the injected `clock()`, which returns the current time in seconds as a float and never goes backwards.

`RateLimiter(capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None)`
- capacity and rate must both be > 0, else ValueError.
- global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError.

Buckets:
- every key has its own bucket; it holds `capacity` tokens (full) when the key is first used;
- tokens refill continuously at `rate` tokens per second, never above capacity;
- the global bucket (if any) holds global_capacity tokens at creation and refills the same way at global_rate, never above global_capacity.

Methods:
- `allow(key: str, cost: float = 1) -> bool`: if the key's bucket holds at least `cost` tokens and so does the global bucket (if any), take `cost` from each and return True. Otherwise take nothing from either bucket and return False.
- `wait_time(key: str, cost: float = 1) -> float`: the number of seconds from now after which `allow(key, cost)` would return True if nothing else happened meanwhile (0.0 if it would return True now). It takes no tokens.
- `tokens(key: str) -> float`: the tokens the key's bucket holds now (capacity for a key never used).

allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity.

Example: with capacity 3, rate 1 and the clock at 0, three allow("a") return True and the fourth False; wait_time("a") is then 1.0, and at time 0.5 tokens("a") is 0.5. Results are compared with a tolerance of 1e-9."""

REFERENCE = '''
class _Bucket:
    def __init__(self, capacity, rate, now):
        self.capacity = capacity
        self.rate = rate
        self.level = capacity
        self.last = now

    def refill(self, now):
        if now > self.last:
            self.level = min(self.capacity, self.level + (now - self.last) * self.rate)
            self.last = now

    def wait(self, cost):
        return 0.0 if self.level >= cost else (cost - self.level) / self.rate


class RateLimiter:
    def __init__(self, capacity, rate, clock, global_capacity=None, global_rate=None):
        if not capacity > 0 or not rate > 0:
            raise ValueError("capacity and rate must be positive")
        if (global_capacity is None) != (global_rate is None):
            raise ValueError("global_capacity and global_rate go together")
        if global_capacity is not None and (not global_capacity > 0 or not global_rate > 0):
            raise ValueError("global bucket must be positive")
        self.capacity = capacity
        self.rate = rate
        self.clock = clock
        self.buckets = {}
        self.shared = None if global_capacity is None else _Bucket(global_capacity, global_rate, clock())

    def _check(self, cost):
        if not cost > 0 or cost > self.capacity or (self.shared is not None and cost > self.shared.capacity):
            raise ValueError("bad cost")

    def _buckets(self, key):
        now = self.clock()
        bucket = self.buckets.get(key)
        if bucket is None:
            bucket = self.buckets[key] = _Bucket(self.capacity, self.rate, now)
        bucket.refill(now)
        found = [bucket]
        if self.shared is not None:
            self.shared.refill(now)
            found.append(self.shared)
        return found

    def allow(self, key, cost=1):
        self._check(cost)
        found = self._buckets(key)
        if all(b.level >= cost for b in found):
            for b in found:
                b.level -= cost
            return True
        return False

    def wait_time(self, key, cost=1):
        self._check(cost)
        return max(b.wait(cost) for b in self._buckets(key))

    def tokens(self, key):
        return self._buckets(key)[0].level
'''

MUTANTS = [
    # refill not capped
    REFERENCE.replace("self.level = min(self.capacity, self.level + (now - self.last) * self.rate)",
                      "self.level = self.level + (now - self.last) * self.rate"),
    # the global bucket is charged even when the key's bucket refuses
    REFERENCE.replace('''        if all(b.level >= cost for b in found):
            for b in found:
                b.level -= cost
            return True
        return False''', '''        for b in reversed(found):
            if b.level < cost:
                return False
            b.level -= cost
        return True'''),
    # one bucket for every key
    REFERENCE.replace("bucket = self.buckets.get(key)", "key = None\n        bucket = self.buckets.get(key)"),
    # wait_time ignores the global bucket
    REFERENCE.replace("return max(b.wait(cost) for b in self._buckets(key))", "return self._buckets(key)[0].wait(cost)"),
    # a new key starts empty
    REFERENCE.replace('''            bucket = self.buckets[key] = _Bucket(self.capacity, self.rate, now)''', '''            bucket = self.buckets[key] = _Bucket(self.capacity, self.rate, now)
            bucket.level = 0'''),
    # exactly `cost` tokens are not enough
    REFERENCE.replace("if all(b.level >= cost for b in found):", "if all(b.level > cost for b in found):"),
    # cost above capacity just refused
    REFERENCE.replace('''        if not cost > 0 or cost > self.capacity or (self.shared is not None and cost > self.shared.capacity):''', '''        if not cost > 0:'''),
]


def check(ns):
    import random
    RateLimiter = ns["RateLimiter"]

    class Clock:
        t = 0.0

        def __call__(self):
            return self.t

    def near(a, b, what):
        assert abs(a - b) < 1e-9, (what, a, b)

    def raises(fn, *args, **kw):
        try:
            fn(*args, **kw)
        except ValueError:
            return
        raise AssertionError("must raise ValueError: %r %r" % (args, kw))

    clock = Clock()
    rl = RateLimiter(3, 1.0, clock)
    near(rl.tokens("a"), 3, "fresh key")
    assert [rl.allow("a") for _ in range(4)] == [True, True, True, False]
    near(rl.tokens("a"), 0, "spent")
    near(rl.wait_time("a"), 1.0, "wait 1")
    near(rl.wait_time("a", 3), 3.0, "wait 3")
    assert rl.allow("b") is True, "keys are separate"
    near(rl.wait_time("c"), 0.0, "new key no wait")
    clock.t = 0.5
    near(rl.tokens("a"), 0.5, "half refill")
    assert rl.allow("a") is False
    near(rl.wait_time("a"), 0.5, "wait half")
    near(rl.tokens("a"), 0.5, "failed allow takes nothing")
    clock.t = 1.0
    assert rl.allow("a") is True
    near(rl.tokens("a"), 0.0, "exact cost")
    clock.t = 100.0
    near(rl.tokens("a"), 3, "capped")
    assert rl.allow("a", 3) is True
    clock.t = 102.0
    assert rl.allow("a", 2.5) is False
    near(rl.tokens("a"), 2.0, "refused takes nothing")
    assert rl.allow("a", 0.5) is True
    near(rl.tokens("a"), 1.5, "fractional cost")
    near(rl.wait_time("a", 2.5), 1.0, "wait fractional")
    for bad in (0, -1, 3.5, 4):
        raises(rl.allow, "a", bad)
        raises(rl.wait_time, "a", bad)
    near(rl.tokens("a"), 1.5, "errors take nothing")

    for args in [(0, 1), (1, 0), (-1, 1), (1, -2)]:
        raises(RateLimiter, args[0], args[1], clock)
    raises(RateLimiter, 1, 1, clock, global_capacity=5)
    raises(RateLimiter, 1, 1, clock, global_rate=5)
    raises(RateLimiter, 1, 1, clock, global_capacity=0, global_rate=1)
    raises(RateLimiter, 1, 1, clock, global_capacity=1, global_rate=0)

    clock.t = 10.0
    rl = RateLimiter(5, 1, clock, global_capacity=4, global_rate=2)
    assert rl.allow("x", 3) is True
    assert rl.allow("y", 2) is False, "global bucket has 1"
    near(rl.tokens("y"), 5, "key untouched when global refuses")
    assert rl.allow("y", 1) is True
    near(rl.wait_time("y", 2), 1.0, "global wait")
    near(rl.wait_time("x", 3), 1.5, "max of both waits")
    near(rl.wait_time("x", 1), 0.5, "global decides")
    clock.t = 11.5
    assert rl.allow("x", 3) is True
    near(rl.tokens("x"), 0.5, "x after")
    assert rl.allow("x", 1) is False, "x has 0.5"
    clock.t = 12.0
    assert rl.allow("x", 1) is True, "x has 1, global 1"
    assert rl.allow("z", 1) is False, "global empty"
    near(rl.tokens("z"), 5, "z untouched")
    clock.t = 13.0
    assert rl.allow("z", 2) is True
    clock.t = 20.0
    assert rl.allow("q", 1) is True
    near(rl.wait_time("q", 4), 0.5, "global capped at 4")
    raises(rl.allow, "x", 4.5)
    raises(rl.wait_time, "x", 4.5)
    raises(rl.allow, "x", 6)

    rng = random.Random(23)
    for _ in range(30):
        cap = rng.choice([1, 2, 3, 5, 8])
        rate = rng.choice([0.5, 1, 2, 4])
        use_global = rng.random() < 0.6
        gcap = rng.choice([2, 4, 6, 10]) if use_global else None
        grate = rng.choice([0.5, 1, 2]) if use_global else None
        clock.t = 0.0
        rl = RateLimiter(cap, rate, clock, gcap, grate)
        levels, last = {}, {}
        glevel, glast = gcap, 0.0
        for _ in range(120):
            clock.t += rng.choice([0, 0, 0.25, 0.5, 1, 3])
            key = rng.choice("abc")
            cost = rng.choice([0.5, 1, 1, 2, 3])
            limit = min(cap, gcap) if use_global else cap
            if key in levels:
                levels[key] = min(cap, levels[key] + (clock.t - last[key]) * rate)
            else:
                levels[key] = cap
            last[key] = clock.t
            if use_global:
                glevel = min(gcap, glevel + (clock.t - glast) * grate)
                glast = clock.t
            op = rng.choice(["allow", "allow", "wait", "tokens"])
            if op == "tokens":
                near(rl.tokens(key), levels[key], "tokens")
            elif cost > limit:
                raises(rl.allow if op == "allow" else rl.wait_time, key, cost)
            elif op == "allow":
                want = levels[key] >= cost and (not use_global or glevel >= cost)
                assert rl.allow(key, cost) is want, ("allow", key, cost, clock.t)
                if want:
                    levels[key] -= cost
                    if use_global:
                        glevel -= cost
            else:
                want = max(0.0, (cost - levels[key]) / rate)
                if use_global:
                    want = max(want, (cost - glevel) / grate)
                near(rl.wait_time(key, cost), want, "wait_time")
