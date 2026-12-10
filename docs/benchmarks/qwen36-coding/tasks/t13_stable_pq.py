ID = "t13-stable-pq"
TIER = 2
ENTRY = ["StablePQ"]
PROMPT = """Write a Python class `StablePQ`: a min-priority queue of distinct items whose priorities can be changed, with stable ties.

Items are hashable but need NOT be comparable with each other (one queue may hold strings, numbers, tuples and None together); priorities are numbers. Each item in the queue has a current priority and the moment that priority was set; among items with equal priorities, the one whose priority was set earliest comes first.

- `StablePQ()` creates an empty queue.
- `push(item, priority) -> None` adds item, its priority set now. Raises ValueError if item is already in the queue. An item that was popped or removed earlier may be pushed again (it counts as set at that new moment).
- `pop() -> tuple` removes and returns `(item, priority)` for the first item (smallest priority, ties by earliest set). Raises IndexError if the queue is empty.
- `peek() -> tuple` returns the same pair as pop() would, without removing it. Raises IndexError if the queue is empty.
- `update(item, priority) -> None` changes the priority of an item in the queue (it may go up or down); raises KeyError if item is not in the queue. If the new priority is equal to the current one, nothing changes at all (the item keeps its place among its ties). Otherwise the new priority counts as set now: the item goes behind the items already holding that priority.
- `remove(item)` removes item from the queue and returns its priority; raises KeyError if item is not in the queue.
- `priority(item)` returns the current priority of item; raises KeyError if item is not in the queue.
- `len(q)` is the number of items in the queue, and `item in q` tells whether item is in it.

Example: push("a", 2), push("b", 1), push("c", 2), update("b", 2): pop() gives ("a", 2), then ("c", 2), then ("b", 2)."""

REFERENCE = '''
import heapq
import itertools


class StablePQ:
    def __init__(self):
        self._heap = []  # [priority, sequence, item, alive]
        self._entries = {}
        self._seq = itertools.count()

    def _add(self, item, priority):
        entry = [priority, next(self._seq), item, True]
        self._entries[item] = entry
        heapq.heappush(self._heap, entry)

    def push(self, item, priority):
        if item in self._entries:
            raise ValueError("item already in the queue")
        self._add(item, priority)

    def _top(self):
        while self._heap and not self._heap[0][3]:
            heapq.heappop(self._heap)
        if not self._heap:
            raise IndexError("empty queue")
        return self._heap[0]

    def peek(self):
        entry = self._top()
        return (entry[2], entry[0])

    def pop(self):
        entry = self._top()
        heapq.heappop(self._heap)
        del self._entries[entry[2]]
        return (entry[2], entry[0])

    def update(self, item, priority):
        entry = self._entries[item]
        if entry[0] == priority:
            return
        entry[3] = False
        self._add(item, priority)

    def remove(self, item):
        entry = self._entries.pop(item)
        entry[3] = False
        return entry[0]

    def priority(self, item):
        return self._entries[item][0]

    def __len__(self):
        return len(self._entries)

    def __contains__(self, item):
        return item in self._entries
'''

MUTANTS = [
    # heap of (priority, item): ties compare the items
    '''
import heapq


class StablePQ:
    def __init__(self):
        self._heap = []
        self._prio = {}

    def push(self, item, priority):
        if item in self._prio:
            raise ValueError("item already in the queue")
        self._prio[item] = priority
        heapq.heappush(self._heap, (priority, item))

    def _clean(self):
        while self._heap and self._prio.get(self._heap[0][1], object()) != self._heap[0][0]:
            heapq.heappop(self._heap)
        if not self._heap:
            raise IndexError("empty queue")

    def peek(self):
        self._clean()
        p, item = self._heap[0]
        return (item, p)

    def pop(self):
        self._clean()
        p, item = heapq.heappop(self._heap)
        del self._prio[item]
        return (item, p)

    def update(self, item, priority):
        if item not in self._prio:
            raise KeyError(item)
        if self._prio[item] == priority:
            return
        self._prio[item] = priority
        heapq.heappush(self._heap, (priority, item))

    def remove(self, item):
        return self._prio.pop(item)

    def priority(self, item):
        return self._prio[item]

    def __len__(self):
        return len(self._prio)

    def __contains__(self, item):
        return item in self._prio
''',
    # an update to the same priority moves the item behind its ties
    REFERENCE.replace('''        entry = self._entries[item]
        if entry[0] == priority:
            return
        entry[3] = False''', '''        entry = self._entries[item]
        entry[3] = False'''),
    # an update keeps the moment the item was first pushed
    REFERENCE.replace('''        entry[3] = False
        self._add(item, priority)

    def remove''', '''        entry[3] = False
        new = [priority, entry[1], item, True]
        self._entries[item] = new
        heapq.heappush(self._heap, new)

    def remove'''),
    # peek does not skip removed entries
    REFERENCE.replace('''    def peek(self):
        entry = self._top()''', '''    def peek(self):
        if not self._heap:
            raise IndexError("empty queue")
        entry = self._heap[0]'''),
    # pushing an item already in the queue silently changes its priority
    REFERENCE.replace('''        if item in self._entries:
            raise ValueError("item already in the queue")
        self._add(item, priority)''', '''        if item in self._entries:
            self.update(item, priority)
            return
        self._add(item, priority)'''),
    # a plain list: an empty pop raises the wrong error
    '''
class StablePQ:
    def __init__(self):
        self._items = []  # [item, priority, sequence]
        self._seq = 0

    def _find(self, item):
        for e in self._items:
            if e[0] == item:
                return e
        raise KeyError(item)

    def push(self, item, priority):
        if any(e[0] == item for e in self._items):
            raise ValueError("item already in the queue")
        self._seq += 1
        self._items.append([item, priority, self._seq])

    def _first(self):
        return min(self._items, key=lambda e: (e[1], e[2]))

    def peek(self):
        e = self._first()
        return (e[0], e[1])

    def pop(self):
        e = self._first()
        self._items.remove(e)
        return (e[0], e[1])

    def update(self, item, priority):
        e = self._find(item)
        if e[1] != priority:
            self._seq += 1
            e[1], e[2] = priority, self._seq

    def remove(self, item):
        e = self._find(item)
        self._items.remove(e)
        return e[1]

    def priority(self, item):
        return self._find(item)[1]

    def __len__(self):
        return len(self._items)

    def __contains__(self, item):
        return any(e[0] == item for e in self._items)
''',
]


def check(ns):
    import random

    Q = ns["StablePQ"]

    def raises(exc, fn, *args):
        try:
            fn(*args)
        except exc:
            return True
        return False

    q = Q()
    assert len(q) == 0 and "a" not in q
    assert raises(IndexError, q.pop) and raises(IndexError, q.peek), "empty queue: IndexError"
    assert raises(KeyError, q.update, "a", 1) and raises(KeyError, q.remove, "a") and raises(KeyError, q.priority, "a")
    q.push("a", 2)
    q.push("b", 1)
    q.push("c", 2)
    q.update("b", 2)
    assert q.peek() == ("a", 2) and len(q) == 3
    assert q.pop() == ("a", 2)
    assert q.pop() == ("c", 2)
    assert q.pop() == ("b", 2)
    assert len(q) == 0 and raises(IndexError, q.pop)

    # items that cannot be compared with each other
    q = Q()
    for item in ["x", 3, ("t", 1), None, frozenset({1}), 2.5]:
        q.push(item, 7)
    assert [q.pop() for _ in range(6)] == [("x", 7), (3, 7), (("t", 1), 7), (None, 7), (frozenset({1}), 7), (2.5, 7)]

    q = Q()
    q.push("a", 5)
    assert raises(ValueError, q.push, "a", 1), "a second push of an item in the queue must raise ValueError"
    assert q.priority("a") == 5 and len(q) == 1
    q.push("b", 5)
    q.push("c", 5)
    q.update("a", 5)
    assert q.peek() == ("a", 5), "an update to the same priority keeps the place"
    q.update("a", 6)
    q.update("a", 5)
    assert [q.pop()[0] for _ in range(3)] == ["b", "c", "a"], "a changed priority counts as set now"

    q = Q()
    q.push("a", 3)
    q.push("b", 4)
    q.push("c", 5)
    q.update("c", 1)
    assert q.peek() == ("c", 1) and q.priority("c") == 1
    q.update("c", 9)
    assert q.peek() == ("a", 3)
    assert q.remove("a") == 3 and "a" not in q and len(q) == 2
    assert q.peek() == ("b", 4), "peek skips removed items"
    assert q.pop() == ("b", 4)
    q.push("a", 9)
    assert q.pop() == ("c", 9) and q.pop() == ("a", 9), "a pushed-again item counts as set at its new push"
    assert raises(IndexError, q.peek)
    q.push("z", -1.5)
    q.push("y", -2)
    assert q.pop() == ("y", -2) and q.pop() == ("z", -1.5)
    q.push("p", 1)
    assert q.remove("p") == 1 and raises(IndexError, q.pop) and raises(KeyError, q.remove, "p")

    # random operations against a plain model
    rng = random.Random(13)
    pool = ["a", "b", "c", 1, 2, ("t", 1), None, frozenset({2}), 3.5]
    for trial in range(80):
        q = Q()
        model = {}  # item -> (priority, sequence)
        seq = 0
        for step in range(70):
            op = rng.random()
            item = rng.choice(pool)
            p = rng.randint(0, 4)
            if op < 0.35:
                if item in model:
                    assert raises(ValueError, q.push, item, p)
                else:
                    q.push(item, p)
                    seq += 1
                    model[item] = (p, seq)
            elif op < 0.55:
                if item in model:
                    q.update(item, p)
                    if model[item][0] != p:
                        seq += 1
                        model[item] = (p, seq)
                else:
                    assert raises(KeyError, q.update, item, p)
            elif op < 0.65:
                if item in model:
                    assert q.remove(item) == model.pop(item)[0]
                else:
                    assert raises(KeyError, q.remove, item)
            elif op < 0.9:
                if model:
                    first = min(model, key=lambda k: model[k])
                    want = (first, model[first][0])
                    assert q.peek() == want, "peek gave %r, expected %r" % (q.peek(), want)
                    assert q.pop() == want
                    del model[first]
                else:
                    assert raises(IndexError, q.pop) and raises(IndexError, q.peek)
            else:
                if item in model:
                    assert q.priority(item) == model[item][0]
                else:
                    assert raises(KeyError, q.priority, item)
            assert len(q) == len(model)
            assert all((k in q) == (k in model) for k in pool)
