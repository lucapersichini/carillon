ID = "t07-windows"
TIER = 1
ENTRY = ["windows"]
PROMPT = """Write a Python function `windows(iterable, size: int, step: int = 1)` that returns an iterator over windows of the items of `iterable`; each window is a tuple of `size` consecutive items. Windows start at item positions 0, step, 2*step, ...; when step > size the items between two windows are skipped. Only complete windows are produced: a window that would run past the end is not produced, so fewer than `size` items give no window at all.
Examples: list(windows([1, 2, 3, 4, 5], 2)) == [(1, 2), (2, 3), (3, 4), (4, 5)]; list(windows(range(7), 3, 2)) == [(0, 1, 2), (2, 3, 4), (4, 5, 6)]; list(windows("abcdefg", 2, 3)) == [("a", "b"), ("d", "e")]; list(windows([1, 2], 3)) == [].
`iterable` may be any iterable, including a one-shot iterator or an endless generator, so the result must be lazy: calling windows(...) reads no item, and taking a window reads items only up to that window's last item (taking the first window of size 3 reads exactly 3 items).
Raise ValueError if size < 1 or step < 1, and raise it when windows(...) is called, not later when iteration starts."""

REFERENCE = '''
from collections import deque


def windows(iterable, size, step=1):
    if size < 1 or step < 1:
        raise ValueError("size and step must be at least 1")
    return _windows(iter(iterable), size, step)


def _windows(it, size, step):
    window = deque(maxlen=size)
    skip = 0
    for x in it:
        if skip:
            skip -= 1
            continue
        window.append(x)
        if len(window) == size:
            yield tuple(window)
            if step >= size:
                skip = step - size
                window.clear()
            else:
                for _ in range(step):
                    window.popleft()
'''

MUTANTS = [
    # a generator function: the ValueError only comes when iteration starts
    '''
from collections import deque


def windows(iterable, size, step=1):
    if size < 1 or step < 1:
        raise ValueError("size and step must be at least 1")
    window = deque(maxlen=size)
    skip = 0
    for x in iterable:
        if skip:
            skip -= 1
            continue
        window.append(x)
        if len(window) == size:
            yield tuple(window)
            if step >= size:
                skip = step - size
                window.clear()
            else:
                for _ in range(step):
                    window.popleft()
''',
    # reads everything first
    '''
def windows(iterable, size, step=1):
    if size < 1 or step < 1:
        raise ValueError("bad size or step")
    items = list(iterable)
    return iter([tuple(items[i:i + size]) for i in range(0, len(items) - size + 1, step)])
''',
    # the items between windows are not skipped when step > size
    '''
from collections import deque


def windows(iterable, size, step=1):
    if size < 1 or step < 1:
        raise ValueError("bad size or step")
    return _gen(iter(iterable), size, step)


def _gen(it, size, step):
    window = deque()
    for x in it:
        window.append(x)
        if len(window) == size:
            yield tuple(window)
            for _ in range(min(step, size)):
                window.popleft()
''',
    # a short first window is produced
    '''
from collections import deque
from itertools import islice


def windows(iterable, size, step=1):
    if size < 1 or step < 1:
        raise ValueError("bad size or step")
    return _gen(iter(iterable), size, step)


def _gen(it, size, step):
    window = tuple(islice(it, size))
    if not window:
        return
    yield window
    while True:
        if step >= size:
            deque(islice(it, step - size), maxlen=0)
            new = tuple(islice(it, size))
            if len(new) < size:
                return
            window = new
        else:
            new = tuple(islice(it, step))
            if len(new) < step:
                return
            window = window[step:] + new
        yield window
''',
]


class _Source:
    """An iterator 0, 1, 2, ... (endless unless `stop` is given) that counts the items read and refuses to go far."""

    def __init__(self, stop=None):
        self.read = 0
        self.stop = stop

    def __iter__(self):
        return self

    def __next__(self):
        if self.stop is not None and self.read >= self.stop:
            raise StopIteration
        if self.read >= 10000:
            raise AssertionError("read 10000 items of an endless source")
        self.read += 1
        return self.read - 1


def check(ns):
    from itertools import islice
    w = ns["windows"]
    cases = [
        (([1, 2, 3, 4, 5], 2), [(1, 2), (2, 3), (3, 4), (4, 5)]),
        (([1, 2, 3, 4, 5], 2, 1), [(1, 2), (2, 3), (3, 4), (4, 5)]),
        ((range(7), 3, 2), [(0, 1, 2), (2, 3, 4), (4, 5, 6)]),
        (("abcdefg", 2, 3), [("a", "b"), ("d", "e")]),
        (([], 1), []),
        (([], 3, 2), []),
        (([1], 1), [(1,)]),
        (([1, 2], 3), []),
        (([1, 2, 3], 3), [(1, 2, 3)]),
        ((range(3), 1), [(0,), (1,), (2,)]),
        ((range(5), 1, 2), [(0,), (2,), (4,)]),
        ((range(10), 3, 3), [(0, 1, 2), (3, 4, 5), (6, 7, 8)]),
        ((range(10), 2, 4), [(0, 1), (4, 5), (8, 9)]),
        ((range(9), 2, 4), [(0, 1), (4, 5)]),
        ((range(6), 4), [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]),
        ((range(7), 4, 3), [(0, 1, 2, 3), (3, 4, 5, 6)]),
        ((iter([1, 2, 3]), 2), [(1, 2), (2, 3)]),
        (((x * x for x in range(5)), 2, 2), [(0, 1), (4, 9)]),
    ]
    for args, want in cases:
        got = list(w(*args))
        assert got == want, "windows(*%r) must give %r, not %r" % (args, want, got)
    big = list(w(range(100000), 1000, 1000))
    assert len(big) == 100 and big[-1] == tuple(range(99000, 100000)), "windows(range(100000), 1000, 1000)"
    s = _Source()
    it = w(s, 3)
    assert s.read == 0, "calling windows must read no item"
    assert next(it) == (0, 1, 2)
    assert s.read == 3, "the first window of size 3 must read exactly 3 items, not %d" % s.read
    assert next(it) == (1, 2, 3)
    assert s.read == 4, "the second window (step 1) must read one more item"
    s = _Source()
    it = w(s, 2, 5)
    assert next(it) == (0, 1) and s.read == 2
    assert next(it) == (5, 6) and s.read == 7, "a window must read only up to its last item"
    s = _Source()
    taken = list(islice(w(s, 4, 2), 100))
    assert taken[0] == (0, 1, 2, 3) and taken[99] == (198, 199, 200, 201), "windows of an endless source"
    assert s.read == 202
    s = _Source(stop=5)
    assert list(w(s, 2, 2)) == [(0, 1), (2, 3)]
    for args in [([1, 2], 0), ([1, 2], 2, 0), ([1, 2], -1), ([1, 2], 1, -2), ([], 0, 0), (_Source(), 0)]:
        try:
            w(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("windows(*%r) must raise ValueError when called" % (args,))
