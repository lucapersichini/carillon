ID = "t14-build-order"
TIER = 2
ENTRY = ["build_order"]
PROMPT = """Write a Python function `build_order(deps: dict[str, list[str]]) -> list[str]`.

Each key of deps is a task, and its list names the tasks it depends on: those must come before it. A task that appears only inside some list is a task too, with no dependencies. A dependency listed twice counts once.

Return a list with every task exactly once, in an order where each task comes after all of its dependencies. When several tasks are ready (all their dependencies are already placed), the next one placed is always the ready task with the smallest name by ordinary string comparison, so the answer is unique. Examples: build_order({"b": ["a"], "a": [], "c": []}) == ["a", "b", "c"]; build_order({"z": [], "a": ["z"]}) == ["z", "a"]; build_order({}) == [].

If the tasks cannot all be ordered (there is a cycle; a task that depends on itself is a cycle too), raise ValueError with exactly one argument: the sorted list of the tasks that cannot be placed, i.e. the tasks on a cycle and every task that depends on one of them directly or indirectly. Example: build_order({"a": ["b"], "b": ["a"], "c": ["a"], "d": []}) raises ValueError(["a", "b", "c"])."""

REFERENCE = '''
import heapq


def build_order(deps):
    tasks = set(deps)
    for ds in deps.values():
        tasks.update(ds)
    need = {t: set() for t in tasks}
    users = {t: set() for t in tasks}
    for t, ds in deps.items():
        for d in ds:
            need[t].add(d)
            users[d].add(t)
    count = {t: len(need[t]) for t in tasks}
    ready = [t for t in tasks if count[t] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        t = heapq.heappop(ready)
        order.append(t)
        for u in users[t]:
            count[u] -= 1
            if count[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(tasks):
        raise ValueError(sorted(tasks - set(order)))
    return order
'''

MUTANTS = [
    # sorted once, then first come first served
    '''
from collections import deque


def build_order(deps):
    tasks = set(deps)
    for ds in deps.values():
        tasks.update(ds)
    need = {t: set() for t in tasks}
    users = {t: set() for t in tasks}
    for t, ds in deps.items():
        for d in ds:
            need[t].add(d)
            users[d].add(t)
    count = {t: len(need[t]) for t in tasks}
    ready = deque(sorted(t for t in tasks if count[t] == 0))
    order = []
    while ready:
        t = ready.popleft()
        order.append(t)
        for u in sorted(users[t]):
            count[u] -= 1
            if count[u] == 0:
                ready.append(u)
    if len(order) != len(tasks):
        raise ValueError(sorted(tasks - set(order)))
    return order
''',
    # a dependency listed twice is counted twice
    '''
import heapq


def build_order(deps):
    tasks = set(deps)
    for ds in deps.values():
        tasks.update(ds)
    users = {t: set() for t in tasks}
    count = {t: 0 for t in tasks}
    for t, ds in deps.items():
        for d in ds:
            count[t] += 1
            users[d].add(t)
    ready = [t for t in tasks if count[t] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        t = heapq.heappop(ready)
        order.append(t)
        for u in users[t]:
            count[u] -= 1
            if count[u] == 0:
                heapq.heappush(ready, u)
    if len(order) != len(tasks):
        raise ValueError(sorted(tasks - set(order)))
    return order
''',
    # a message instead of the list of unplaced tasks
    '''
import heapq


def build_order(deps):
    tasks = set(deps)
    for ds in deps.values():
        tasks.update(ds)
    need = {t: set(deps.get(t, ())) for t in tasks}
    order = []
    placed = set()
    while len(order) < len(tasks):
        ready = sorted(t for t in tasks if t not in placed and need[t] <= placed)
        if not ready:
            raise ValueError("cycle among the tasks")
        order.append(ready[0])
        placed.add(ready[0])
    return order
''',
    # reports only the tasks on a cycle, not the ones that depend on them
    '''
import heapq


def build_order(deps):
    tasks = set(deps)
    for ds in deps.values():
        tasks.update(ds)
    need = {t: set(deps.get(t, ())) for t in tasks}
    order = []
    placed = set()
    while len(order) < len(tasks):
        ready = sorted(t for t in tasks if t not in placed and need[t] <= placed)
        if not ready:
            left = {t for t in tasks if t not in placed}
            changed = True
            while changed:
                changed = False
                for t in list(left):
                    if not any(t in need[u] for u in left):
                        left.discard(t)
                        changed = True
            raise ValueError(sorted(left))
        order.append(ready[0])
        placed.add(ready[0])
    return order
''',
]


def check(ns):
    import random

    build_order = ns["build_order"]

    def expected(deps):
        tasks = set(deps)
        for ds in deps.values():
            tasks.update(ds)
        need = {t: set(deps.get(t, ())) for t in tasks}
        order, placed = [], set()
        while len(order) < len(tasks):
            ready = [t for t in tasks if t not in placed and need[t] <= placed]
            if not ready:
                return ("error", sorted(tasks - placed))
            t = min(ready)
            order.append(t)
            placed.add(t)
        return ("ok", order)

    def run(deps):
        try:
            return ("ok", build_order(deps))
        except ValueError as e:
            assert len(e.args) == 1, "ValueError must have exactly one argument"
            return ("error", e.args[0])

    cases = [
        ({"b": ["a"], "a": [], "c": []}, ("ok", ["a", "b", "c"])),
        ({"z": [], "a": ["z"]}, ("ok", ["z", "a"])),
        ({}, ("ok", [])),
        ({"x": []}, ("ok", ["x"])),
        ({"app": ["lib", "util"], "lib": ["util"]}, ("ok", ["util", "lib", "app"])),
        ({"d": ["b", "b", "c"], "b": ["a"]}, ("ok", ["a", "b", "c", "d"])),
        ({"B": [], "a": [], "_": []}, ("ok", ["B", "_", "a"])),
        ({"a": ["b"], "b": ["a"], "c": ["a"], "d": []}, ("error", ["a", "b", "c"])),
        ({"s": ["s"]}, ("error", ["s"])),
        ({"s": ["s"], "t": ["s"], "u": []}, ("error", ["s", "t"])),
        ({"a": ["b"], "b": ["c"], "c": ["a"], "e": ["d"], "f": ["e", "c"]}, ("error", ["a", "b", "c", "f"])),
        ({"m": ["n", "o"], "n": ["p"], "o": ["p"], "p": [], "q": ["m"]}, ("ok", ["p", "n", "o", "m", "q"])),
        ({"c": ["a"], "b": ["a"], "a": []}, ("ok", ["a", "b", "c"])),
        ({"e": ["a"], "b": ["a"], "a": [], "c": []}, ("ok", ["a", "b", "c", "e"])),
    ]
    for deps, want in cases:
        got = run(deps)
        assert got == want, "build_order(%r) gave %r, expected %r" % (deps, got, want)
    assert isinstance(build_order({"b": ["a"]}), list)

    rng = random.Random(14)
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "ab", "ba", "Z"]
    for trial in range(300):
        pool = rng.sample(names, rng.randint(1, len(names)))
        deps = {}
        rank = {t: i for i, t in enumerate(rng.sample(pool, len(pool)))}
        cyclic = rng.random() < 0.3
        for t in pool:
            if rng.random() < 0.8:
                ds = []
                for _ in range(rng.randint(0, 3)):
                    d = rng.choice(pool)
                    if cyclic or rank[d] < rank[t]:
                        ds.append(d)
                deps[t] = ds
        got, want = run(deps), expected(deps)
        assert got == want, "build_order(%r) gave %r, expected %r" % (deps, got, want)
