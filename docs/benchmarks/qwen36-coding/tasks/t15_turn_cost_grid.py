ID = "t15-turn-cost-grid"
TIER = 2
ENTRY = ["cheapest_route"]
PROMPT = """Write a Python function `cheapest_route(grid: list[str], turn_cost: int = 0) -> int | None`.

The grid is a list of strings of equal length; grid[r][c] is the cell in row r, column c. 'S' is the start, 'E' the end, '#' a wall, '.' a cell that costs 1 to enter, and a digit '1'..'9' a cell that costs that digit to enter; entering 'S' or 'E' costs 1. Each step moves to the next cell up, down, left or right, never onto a wall and never off the grid; a route may visit cells more than once.

The cost of a route is the sum of the entry costs of the cells it steps into (the start cell is not entered at the beginning), plus turn_cost for every step whose direction differs from the direction of the step just before it. The first step is never a turn, and reversing direction counts as one turn. turn_cost is a non-negative int.

Return the minimum cost of a route from S to E, or None if E cannot be reached.

Raise ValueError if the grid has no rows, the rows do not all have the same length, a character is not one of 'S', 'E', '#', '.', '1'..'9' (so '0' is invalid), or there is not exactly one 'S' and exactly one 'E'.

Example: for ["S..", ".#.", "..E"] the cost is 4 with turn_cost 0 and 9 with turn_cost 5 (right, right, down, down: one turn)."""

REFERENCE = '''
import heapq


def cheapest_route(grid, turn_cost=0):
    if not grid:
        raise ValueError("empty grid")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError("rows of different length")
    start = end = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch not in "SE#.123456789":
                raise ValueError("bad character %r" % ch)
            if ch == "S":
                if start is not None:
                    raise ValueError("two starts")
                start = (r, c)
            elif ch == "E":
                if end is not None:
                    raise ValueError("two ends")
                end = (r, c)
    if start is None or end is None:
        raise ValueError("no start or no end")
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    best = {(start, -1): 0}
    heap = [(0, start, -1)]
    while heap:
        d, pos, last = heapq.heappop(heap)
        if pos == end:
            return d
        if d > best[(pos, last)]:
            continue
        r, c = pos
        for k, (dr, dc) in enumerate(moves):
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(grid) and 0 <= nc < width and grid[nr][nc] != "#":
                ch = grid[nr][nc]
                nd = d + (int(ch) if ch.isdigit() else 1)
                if last != -1 and last != k:
                    nd += turn_cost
                key = ((nr, nc), k)
                if nd < best.get(key, float("inf")):
                    best[key] = nd
                    heapq.heappush(heap, (nd, (nr, nc), k))
    return None
'''

_CHECKS = '''
import heapq


def _parse(grid):
    if not grid:
        raise ValueError("empty grid")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError("rows of different length")
    start = end = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch not in "SE#.123456789":
                raise ValueError("bad character %r" % ch)
            if ch == "S":
                if start is not None:
                    raise ValueError("two starts")
                start = (r, c)
            elif ch == "E":
                if end is not None:
                    raise ValueError("two ends")
                end = (r, c)
    if start is None or end is None:
        raise ValueError("no start or no end")
    return width, start, end
'''

MUTANTS = [
    # keeps one best cost per cell, forgetting the direction it came from
    _CHECKS + '''

def cheapest_route(grid, turn_cost=0):
    width, start, end = _parse(grid)
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    best = {start: 0}
    heap = [(0, start, -1)]
    while heap:
        d, pos, last = heapq.heappop(heap)
        if pos == end:
            return d
        if d > best[pos]:
            continue
        r, c = pos
        for k, (dr, dc) in enumerate(moves):
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(grid) and 0 <= nc < width and grid[nr][nc] != "#":
                ch = grid[nr][nc]
                nd = d + (int(ch) if ch.isdigit() else 1)
                if last != -1 and last != k:
                    nd += turn_cost
                if nd < best.get((nr, nc), float("inf")):
                    best[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, (nr, nc), k))
    return None
''',
    # the first step is charged as a turn unless it goes up
    REFERENCE.replace("best = {(start, -1): 0}\n    heap = [(0, start, -1)]", "best = {(start, 0): 0}\n    heap = [(0, start, 0)]"),
    # fewest steps (breadth first) instead of the cheapest route
    _CHECKS + '''
from collections import deque


def cheapest_route(grid, turn_cost=0):
    width, start, end = _parse(grid)
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    seen = {(start, -1): 0}
    queue = deque([(start, -1, 0)])
    best = None
    while queue:
        pos, last, d = queue.popleft()
        if pos == end:
            best = d if best is None else min(best, d)
            continue
        r, c = pos
        for k, (dr, dc) in enumerate(moves):
            nr, nc = r + dr, c + dc
            if 0 <= nr < len(grid) and 0 <= nc < width and grid[nr][nc] != "#" and ((nr, nc), k) not in seen:
                ch = grid[nr][nc]
                nd = d + (int(ch) if ch.isdigit() else 1) + (turn_cost if last not in (-1, k) else 0)
                seen[((nr, nc), k)] = nd
                queue.append(((nr, nc), k, nd))
    return best
''',
    # '0' accepted as a free cell
    REFERENCE.replace('if ch not in "SE#.123456789":', 'if ch not in "SE#.0123456789":'),
    # the end cell costs nothing to enter
    REFERENCE.replace("nd = d + (int(ch) if ch.isdigit() else 1)", "nd = d + (int(ch) if ch.isdigit() else 0 if ch == 'E' else 1)"),
]


def check(ns):
    import random

    route = ns["cheapest_route"]

    def raises(grid, turn=0):
        try:
            route(grid, turn)
        except ValueError:
            return True
        return False

    assert route(["S..", ".#.", "..E"]) == 4
    assert route(["S..", ".#.", "..E"], 5) == 9
    assert route(["S..", ".#.", "..E"], turn_cost=5) == 9
    assert route(["SE"]) == 1 and route(["ES"], 7) == 1
    assert route(["S", "E"]) == 1
    assert route(["S#E"]) is None
    assert route(["S.#", "##.", "..E"]) is None
    assert route(["S9E"]) == 10
    assert route(["S9E", "..."]) == 4, "around the 9: down, right, right, up"
    assert route(["S9E", "..."], 1) == 6
    assert route(["S9E", "..."], 3) == 10, "straight through the 9 when turns cost 3"
    assert route(["S...", "###.", "E..."], 0) == 8
    assert route(["S...", "###.", "E..."], 2) == 12
    assert route(["S.3", "1#.", "..E"]) == 4
    assert route(["S.....", ".####.", ".####.", "....2E"]) == 8
    assert route(["S.....", ".####.", ".####.", "....2E"], 1) == 9
    assert route(["S9E", "..."], 4) == 10, "the straight route through the 9 wins when turns cost 4"
    # a costly straight corridor against a cheap detour with two turns
    detour = ["S55555E", ".#.#.#.", "......."]
    assert route(detour, 0) == 10 and route(detour, 5) == 20 and route(detour, 8) == 26 and route(detour, 10) == 26
    # zigzag versus going around
    zig = ["S.##", "#..#", "##.E"]
    assert route(zig, 0) == 5 and route(zig, 1) == 9 and route(zig, 10) == 45

    for bad in ([], ["S.", "E"], ["S0E"], ["S.x.E"], ["S..", "..."], ["...", "..E"], ["SS", "E."], ["SE", "E."], ["S E"], [""]):
        assert raises(bad), "%r must raise ValueError" % (bad,)
    assert raises(["S.0", "..E"], 3)

    def brute(grid, turn):
        # relax states (cell, last direction) until nothing changes
        h, w = len(grid), len(grid[0])
        s = next((r, c) for r in range(h) for c in range(w) if grid[r][c] == "S")
        e = next((r, c) for r in range(h) for c in range(w) if grid[r][c] == "E")
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        inf = float("inf")
        dist = {(s, -1): 0}
        changed = True
        while changed:
            changed = False
            for (pos, last), d in list(dist.items()):
                for k, (dr, dc) in enumerate(moves):
                    r, c = pos[0] + dr, pos[1] + dc
                    if 0 <= r < h and 0 <= c < w and grid[r][c] != "#":
                        ch = grid[r][c]
                        nd = d + (int(ch) if ch.isdigit() else 1) + (turn if last not in (-1, k) else 0)
                        if nd < dist.get(((r, c), k), inf):
                            dist[((r, c), k)] = nd
                            changed = True
        ends = [d for (pos, _), d in dist.items() if pos == e]
        return min(ends) if ends else None

    rng = random.Random(15)
    for trial in range(150):
        h, w = rng.randint(1, 5), rng.randint(2, 6)
        cells = [[rng.choice("....#123456789##") for _ in range(w)] for _ in range(h)]
        spots = rng.sample([(r, c) for r in range(h) for c in range(w)], 2)
        cells[spots[0][0]][spots[0][1]] = "S"
        cells[spots[1][0]][spots[1][1]] = "E"
        grid = ["".join(row) for row in cells]
        turn = rng.choice([0, 0, 1, 2, 3, 7])
        want = brute(grid, turn)
        got = route(grid, turn)
        assert got == want, "cheapest_route(%r, %d) gave %r, expected %r" % (grid, turn, got, want)
