ID = "t27-task-schedule"
TIER = 3
ENTRY = ["schedule"]
PROMPT = """Write a Python function `schedule(tasks: dict[str, tuple[int, list[str]]], workers: int) -> dict[str, int]` that simulates running tasks with dependencies on a limited number of workers and returns each task's start time.

`tasks` maps a task name to (duration, dependencies): the duration is an int time span and the dependencies are names of tasks that must have finished before this one starts. A task started at time s finishes at s + duration.

Simulation rules (time starts at 0, all times are ints):
1. At most `workers` tasks run at the same time; each task runs once, without interruption.
2. A task is ready at time t when it has not started and every one of its dependencies has finished at or before t (a task finishing at t frees its worker at t, and tasks depending on it may start at t).
3. Whenever there is a free worker and a ready task, a ready task starts immediately. When several ready tasks compete for fewer free workers, they are started in priority order.
4. Priority: a task's path length is its duration plus the largest path length among the tasks that directly depend on it (just its duration if none does). A larger path length goes first; on equal path lengths the alphabetically smaller name goes first.

Return a dict mapping every task name to its start time ({} for no tasks).

Errors:
- ValueError if workers < 1 or any duration < 1;
- KeyError if a dependency names a task that is not in `tasks`;
- ValueError if the dependencies contain a cycle (including a task depending on itself).

Example: schedule({"a": (3, []), "b": (2, []), "c": (1, ["a", "b"])}, 1) == {"a": 0, "b": 3, "c": 5}, because a's path length is 4 and b's is 3; with 2 workers the result is {"a": 0, "b": 0, "c": 3}."""

REFERENCE = '''
import heapq


def schedule(tasks, workers):
    if workers < 1:
        raise ValueError("workers must be >= 1")
    deps = {}
    for name, (duration, needs) in tasks.items():
        if duration < 1:
            raise ValueError("duration must be >= 1")
        for need in needs:
            if need not in tasks:
                raise KeyError(need)
        deps[name] = set(needs)
    dependents = {name: [] for name in tasks}
    for name, needs in deps.items():
        for need in needs:
            dependents[need].append(name)
    waiting = {name: len(needs) for name, needs in deps.items()}
    order = [name for name in tasks if waiting[name] == 0]
    for name in order:
        for child in dependents[name]:
            waiting[child] -= 1
            if waiting[child] == 0:
                order.append(child)
    if len(order) != len(tasks):
        raise ValueError("dependency cycle")
    path = {}
    for name in reversed(order):
        path[name] = tasks[name][0] + max((path[c] for c in dependents[name]), default=0)
    start, done, running, t = {}, set(), [], 0
    while len(start) < len(tasks):
        ready = sorted((n for n in tasks if n not in start and deps[n] <= done), key=lambda n: (-path[n], n))
        for name in ready[: workers - len(running)]:
            start[name] = t
            heapq.heappush(running, (t + tasks[name][0], name))
        if len(start) == len(tasks):
            break
        t = running[0][0]
        while running and running[0][0] == t:
            done.add(heapq.heappop(running)[1])
    return start
'''

MUTANTS = [
    # priority by name only
    REFERENCE.replace("key=lambda n: (-path[n], n))", "key=lambda n: n)"),
    # priority by own duration only
    REFERENCE.replace("key=lambda n: (-path[n], n))", "key=lambda n: (-tasks[n][0], n))"),
    # dependents start one time unit after the finish
    REFERENCE.replace("heapq.heappush(running, (t + tasks[name][0], name))", "heapq.heappush(running, (t + tasks[name][0] + 1, name))"),
    # unknown dependencies ignored
    REFERENCE.replace('''        for need in needs:
            if need not in tasks:
                raise KeyError(need)
        deps[name] = set(needs)''', '''        deps[name] = set(n for n in needs if n in tasks)'''),
    # the worker limit is ignored
    REFERENCE.replace("for name in ready[: workers - len(running)]:", "for name in ready:"),
    # path length sums every downstream task instead of the longest chain
    REFERENCE.replace("path[name] = tasks[name][0] + max((path[c] for c in dependents[name]), default=0)",
                      "path[name] = tasks[name][0] + sum(path[c] for c in dependents[name])"),
    # equal path lengths: larger name first
    REFERENCE.replace("key=lambda n: (-path[n], n))", "key=lambda n: (-path[n], [-ord(ch) for ch in n]))"),
    # no cycle check: the cycle's tasks are silently never scheduled
    REFERENCE.replace('''    if len(order) != len(tasks):
        raise ValueError("dependency cycle")''', '''    if len(order) != len(tasks):
        return {}'''),
]


def check(ns):
    import random
    schedule = ns["schedule"]

    def raises(exc, *args):
        try:
            schedule(*args)
        except exc:
            return
        except Exception as e:
            raise AssertionError("%s instead of %s" % (type(e).__name__, exc.__name__))
        raise AssertionError("must raise %s: %r" % (exc.__name__, args))

    def simulate(tasks, workers):  # step one time unit at a time
        memo = {}

        def path(n):
            if n not in memo:
                memo[n] = tasks[n][0] + max([path(c) for c in tasks if n in tasks[c][1]] or [0])
            return memo[n]

        start, t = {}, 0
        while len(start) < len(tasks):
            finished = {n for n in start if start[n] + tasks[n][0] <= t}
            running = len(start) - len(finished)
            ready = sorted((n for n in tasks if n not in start and all(d in finished for d in tasks[n][1])), key=lambda n: (-path(n), n))
            for n in ready[: workers - running]:
                start[n] = t
            t += 1
        return start

    assert schedule({}, 1) == {}
    ex = {"a": (3, []), "b": (2, []), "c": (1, ["a", "b"])}
    assert schedule(ex, 1) == {"a": 0, "b": 3, "c": 5}
    assert schedule(ex, 2) == {"a": 0, "b": 0, "c": 3}
    assert schedule({"x": (5, [])}, 3) == {"x": 0}
    # path length beats duration and name
    t1 = {"a": (2, []), "b": (1, []), "z": (1, ["b"]), "y": (5, ["z"])}
    assert schedule(t1, 1) == {"b": 0, "z": 1, "y": 2, "a": 7}
    # ties broken by name
    assert schedule({"b": (2, []), "a": (2, []), "c": (2, [])}, 2) == {"a": 0, "b": 0, "c": 2}
    # longest chain, not total downstream work
    t2 = {"p": (1, []), "q": (1, []), "p1": (2, ["p"]), "p2": (2, ["p"]), "p3": (2, ["p"]), "q1": (5, ["q"])}
    got = schedule(t2, 1)
    assert got["q"] == 0 and got["q1"] == 1 and got["p"] == 6, got
    # a dependent may start exactly when its dependency finishes
    assert schedule({"a": (2, []), "b": (3, ["a"]), "c": (1, ["b"])}, 4) == {"a": 0, "b": 2, "c": 5}
    # a freed worker takes the best task ready at that moment
    t3 = {"long": (4, []), "s1": (1, []), "s2": (1, ["s1"]), "after": (3, ["s1"]), "tail": (1, ["long"])}
    assert schedule(t3, 2) == simulate(t3, 2)

    raises(ValueError, {"a": (1, [])}, 0)
    raises(ValueError, {"a": (1, [])}, -2)
    raises(ValueError, {"a": (0, [])}, 1)
    raises(ValueError, {"a": (2, []), "b": (-1, ["a"])}, 1)
    raises(KeyError, {"a": (1, ["ghost"])}, 1)
    raises(KeyError, {"a": (1, []), "b": (1, ["a", "nope"])}, 2)
    raises(ValueError, {"a": (1, ["a"])}, 1)
    raises(ValueError, {"a": (1, ["b"]), "b": (1, ["a"])}, 1)
    raises(ValueError, {"s": (1, []), "a": (1, ["s", "c"]), "b": (1, ["a"]), "c": (1, ["b"]), "t": (1, ["s"])}, 2)

    rng = random.Random(27)
    letters = "abcdefghijklmnop"
    for _ in range(150):
        n = rng.randint(1, 10)
        names = rng.sample(letters, n)
        tasks = {}
        for i, name in enumerate(names):
            earlier = names[:i]
            deps = rng.sample(earlier, min(len(earlier), rng.choice([0, 0, 1, 1, 2, 3])))
            tasks[name] = (rng.randint(1, 5), deps)
        workers = rng.randint(1, 3)
        got = schedule(tasks, workers)
        want = simulate(tasks, workers)
        assert got == want, (tasks, workers, got, want)
