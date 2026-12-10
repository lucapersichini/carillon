The problem asks us to find the minimum cost of a route from 'S' to 'E' in a grid.
The grid contains characters: 'S', 'E', '#', '.', '1'-'9'.
Movement is up, down, left, right.
Entering a cell has a cost: '.' costs 1, '1'-'9' costs that digit, 'S' and 'E' cost 1. Walls '#' are impassable.
The start cell 'S' is not entered at the beginning, so its cost is not counted initially. But if we revisit 'S', entering it costs 1.
Turn cost: `turn_cost` is added for every step whose direction differs from the previous step's direction. The first step has no previous direction, so no turn cost. Reversing direction counts as a turn.
We need to return the minimum cost, or None if unreachable.
We must raise ValueError for invalid grids.

This is a shortest path problem on a graph. The state needs to include position (r, c) and the direction we arrived from (or the direction we are currently facing).
Since turn cost depends on the previous direction, the state should be `(r, c, prev_dir)`.
Directions can be represented as integers: 0: up, 1: down, 2: left, 3: right. Or None for the start.
Number of rows R, columns C. R, C <= ? Not specified, but typically up to maybe 100 or 1000. Dijkstra's algorithm is suitable.
State space size: R * C * 5 (4 directions + start state).
Transitions: from `(r, c, prev_dir)`, try moving to `(nr, nc)` in direction `dir`.
Cost = cell_cost(nr, nc) + (turn_cost if prev_dir is not None and dir != prev_dir else 0).
We want to reach any state `(Er, Ec, _)` with minimum cost.

Let's formalize:
Grid validation:
- Check if grid is empty -> ValueError
- Check if all rows have same length -> ValueError
- Check characters: only 'S', 'E', '#', '.', '1'-'9' allowed. '0' invalid.
- Count 'S' and 'E': exactly one each.

Cell costs:
- '.' -> 1
- '1'-'9' -> int(c)
- 'S', 'E' -> 1
- '#' -> impassable

Directions:
Let's map directions to (dr, dc):
0: (-1, 0) up
1: (1, 0) down
2: (0, -1) left
3: (0, 1) right

State: `(r, c, dir_idx)` where `dir_idx` in 0..3, or a special value for start (e.g., -1 or 4).
Actually, we can just use `dir_idx` in 0..3, and handle start separately, or use 4 for start.
Let's use `dir_idx` in 0..3, and a separate initial state or just push initial moves to the priority queue.
Alternatively, state can be `(r, c, prev_dir)` where `prev_dir` is 0..3 or None.
Dijkstra's:
`dist[r][c][prev_dir]` stores min cost to reach `(r, c)` arriving from `prev_dir`.
Initialize `dist` with infinity.
Start at `S`. We haven't moved yet, so `prev_dir` is None.
We can push `(0, Sr, Sc, None)` to PQ. Or just push initial neighbors.
Actually, it's easier to treat the start state as `(Sr, Sc, None)` with cost 0.
When expanding `(r, c, prev_dir)` with cost `d`:
  For each `dir` in 0..3:
    `nr, nc = r + dr[dir], c + dc[dir]`
    Check bounds and not wall.
    `move_cost = cell_cost(grid[nr][nc])`
    `turn_cost = turn_cost_val if prev_dir is not None and dir != prev_dir else 0`
    `new_cost = d + move_cost + turn_cost`
    If `new_cost < dist[nr][nc][dir]`:
      `dist[nr][nc][dir] = new_cost`
      Push `(new_cost, nr, nc, dir)` to PQ.

Wait, do we need to store `dist[r][c][dir]`? Yes, because arriving at `(r, c)` from different directions might have different future costs due to turn costs.
Actually, if we arrive at `(r, c)` with a higher cost but same direction, it's worse. If we arrive with lower cost but different direction, it might be better or worse depending on future turns. So we need `dist[r][c][dir]`.
State space: R*C*4.
PQ size: up to R*C*4.
Complexity: O(R*C*4 log(R*C*4)) which is fine.

Let's handle the start carefully.
Find S and E coordinates.
Initialize `dist` as a 3D array or dict. `dist[r][c][dir]` = infinity.
PQ: `[(0, Sr, Sc, -1)]` where -1 represents no previous direction.
When popping `(cost, r, c, prev_dir)`:
  If `(r, c) == (Er, Ec)`, return `cost`. (Since Dijkstra guarantees first time we pop E is optimal)
  For each `dir` in 0..3:
    `nr, nc = r + dr[dir], c + dc[dir]`
    if valid and not wall:
      `turn = turn_cost if prev_dir != -1 and dir != prev_dir else 0`
      `new_cost = cost + cell_cost(grid[nr][nc]) + turn`
      if `new_cost < dist[nr][nc][dir]`:
        `dist[nr][nc][dir] = new_cost`
        push `(new_cost, nr, nc, dir)`

Wait, is it possible that we reach E with a higher cost but different direction, and later find a cheaper path to E? Dijkstra handles this correctly because we check `new_cost < dist`.
But we should only return when we pop E from PQ.
One detail: `dist` array initialization. R, C up to maybe 100? We can use a list of lists of lists or a dict. List is faster.
`dist = [[[float('inf')] * 4 for _ in range(C)] for _ in range(R)]`
But we also need to handle `prev_dir = -1` for start. We can just not push start to PQ with direction, or handle it separately.
Actually, we can just push initial moves from S to PQ.
Find S: `(Sr, Sc)`.
For each `dir` in 0..3:
  `nr, nc = Sr + dr[dir], Sc + dc[dir]`
  if valid and not wall:
    `cost = cell_cost(grid[nr][nc])` (no turn cost for first step)
    `dist[nr][nc][dir] = cost`
    push `(cost, nr, nc, dir)`
This avoids dealing with `prev_dir = -1` in the loop.
But wait, what if S is surrounded by walls? Then PQ is empty, returns None. Correct.
What if S == E? The problem says "from S to E", usually implies at least one step, but if S==E, cost is 0? The problem says "entering 'S' or 'E' costs 1", and "start cell is not entered at the beginning". If S==E, we are already there, cost 0. But typically S and E are different. We'll assume they are different, or handle S==E by returning 0. The problem says "exactly one 'S' and exactly one 'E'", doesn't say they are distinct, but usually they are. I'll add a check: if S==E, return 0.

Let's refine cell cost function:
```python
def cell_cost(ch):
    if ch == '.': return 1
    if ch == 'S' or ch == 'E': return 1
    if '1' <= ch <= '9': return int(ch)
    return 0 # should not happen
```

Grid validation:
```python
if not grid: raise ValueError("Grid has no rows")
R = len(grid)
C = len(grid[0])
if any(len(row) != C for row in grid): raise ValueError("Rows not equal length")
valid_chars = set("SE.#123456789")
for row in grid:
    for ch in row:
        if ch not in valid_chars: raise ValueError("Invalid character")
count_S = sum(row.count('S') for row in grid)
count_E = sum(row.count('E') for row in grid)
if count_S != 1 or count_E != 1: raise ValueError("Not exactly one S and one E")
```

Wait, `turn_cost` parameter is `turn_cost: int = 0`.
The problem says: "turn_cost for every step whose direction differs from the direction of the step just before it."
My logic: `turn = turn_cost if prev_dir != -1 and dir != prev_dir else 0`. This matches.
"reversing direction counts as one turn" -> `dir != prev_dir` covers this.
"first step is never a turn" -> handled by initial pushes.

One edge case: visiting cells more than once is allowed. Dijkstra handles this naturally because we only relax if we find a strictly lower cost. Since costs are non-negative, it terminates.

Wait, is it possible that a path with higher cost to a cell is better because it arrives with a direction that avoids future turns?
Yes. That's why we keep `dist[r][c][dir]`. If we arrive at `(r,c)` with direction `d1` with cost `c1`, and later arrive with `d2` with cost `c2`, we keep both if `c1 < dist[r][c][d1]` and `c2 < dist[r][c][d2]`. This is standard.

Let's consider state representation carefully.
`dist[r][c][dir]` stores min cost to reach `(r,c)` arriving from `dir`.
When we pop `(cost, r, c, prev_dir)`, we try moving in `dir`.
If `dir != prev_dir`, we add `turn_cost`.
This is correct.

What about memory/time limits? Not specified, but typical competitive programming limits apply. R, C up to ~100 or 500. R*C*4 is fine.

Let's write out the algorithm structure:
```python
import heapq

def cheapest_route(grid: list[str], turn_cost: int = 0) -> int | None:
    if not grid:
        raise ValueError("Grid has no rows")
    R = len(grid)
    C = len(grid[0])
    if any(len(row) != C for row in grid):
        raise ValueError("Rows do not all have the same length")
    
    valid_chars = set("SE.#123456789")
    for row in grid:
        for ch in row:
            if ch not in valid_chars:
                raise ValueError("Invalid character in grid")
                
    sr, sc, er, ec = -1, -1, -1, -1
    s_count = 0
    e_count = 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] == 'S':
                sr, sc = r, c
                s_count += 1
            elif grid[r][c] == 'E':
                er, ec = r, c
                e_count += 1
                
    if s_count != 1 or e_count != 1:
        raise ValueError("Grid must contain exactly one 'S' and one 'E'")
        
    if sr == er and sc == ec:
        return 0
        
    # Directions: 0: up, 1: down, 2: left, 3: right
    dr = [-1, 1, 0, 0]
    dc = [0, 0, -1, 1]
    
    def get_cost(ch):
        if ch == '.': return 1
        if ch == 'S' or ch == 'E': return 1
        return int(ch) # '1'-'9'
        
    # dist[r][c][dir]
    dist = [[[float('inf')] * 4 for _ in range(C)] for _ in range(R)]
    pq = []
    
    # Initial moves from S
    for d in range(4):
        nr, nc = sr + dr[d], sc + dc[d]
        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '#':
            cost = get_cost(grid[nr][nc])
            dist[nr][nc][d] = cost
            heapq.heappush(pq, (cost, nr, nc, d))
            
    while pq:
        cost, r, c, prev_dir = heapq.heappop(pq)
        
        if cost > dist[r][c][prev_dir]:
            continue
            
        if r == er and c == ec:
            return cost
            
        for d in range(4):
            nr, nc = r + dr[d], c + dc[d]
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '#':
                turn = turn_cost if d != prev_dir else 0
                new_cost = cost + get_cost(grid[nr][nc]) + turn
                if new_cost < dist[nr][nc][d]:
                    dist[nr][nc][d] = new_cost
                    heapq.heappush(pq, (new_cost, nr, nc, d))
                    
    return None
```

Wait, should check `if r == er and c == ec: return cost` inside the loop. This is correct for Dijkstra.
But what if we reach E multiple times? The first time we pop E from PQ, it's guaranteed to be the minimum cost. So returning immediately is correct.

Let's double check the turn cost logic.
"turn_cost for every step whose direction differs from the direction of the step just before it."
My code: `turn = turn_cost if d != prev_dir else 0`. This matches.
"reversing direction counts as one turn" -> `d != prev_dir` covers it.
"first step is never a turn" -> handled by initial pushes where we don't add turn cost.
Is there any case where `prev_dir` is not set correctly? No, we push `(cost, nr, nc, d)` where `d` is the direction we just moved. So when we pop, `prev_dir` is indeed the direction of the step that brought us to `(r,c)`.

One minor point: `get_cost` for 'S' and 'E' is 1. The problem says "entering 'S' or 'E' costs 1". My code does `get_cost(grid[nr][nc])`, which correctly handles 'S' and 'E' as 1.
What about revisiting 'S'? If we move back to 'S', `grid[nr][nc]` is 'S', cost is 1. Correct.
What about revisiting 'E'? If we pass through 'E' and come back, cost is 1. Correct.

Check constraints/edge cases:
- Grid with no rows: handled.
- Rows unequal length: handled.
- Invalid chars: handled. '0' is invalid, handled.
- Exactly one S and E: handled.
- turn_cost = 0: works.
- turn_cost > 0: works.
- Unreachable E: returns None.
- S and E adjacent: initial push will push E with cost 1, pop it, return 1. Correct.
- S and E same: handled, returns 0. Though problem says "exactly one S and exactly one E", they could be same cell? Unlikely, but safe.

Wait, `dist` initialization: `dist = [[[float('inf')] * 4 for _ in range(C)] for _ in range(R)]`
This is correct.

Let's test mentally with the example:
`["S..", ".#.", "..E"]`, `turn_cost = 0`
S at (0,0), E at (2,2).
Initial pushes:
(0,1) '.' cost 1, dir right (3)
(1,0) '.' cost 1, dir down (1)
PQ: `[(1, 0, 1, 3), (1, 1, 0, 1)]`
Pop `(1, 0, 1, 3)` (right). Neighbors:
(0,2) '.' cost 1, dir right. new_cost = 1+1+0 = 2. dist[0][2][3]=2. push.
(1,1) '#' skip.
(0,0) 'S' cost 1, dir down. new_cost = 1+1+0 = 2. dist[0][0][1]=2. push.
Pop `(1, 1, 0, 1)` (down). Neighbors:
(2,0) '.' cost 1, dir down. new_cost = 1+1+0 = 2. dist[2][0][1]=2. push.
(1,-1) out.
(0,0) 'S' cost 1, dir up. new_cost = 1+1+0 = 2. dist[0][0][0]=2. push.
(1,1) '#' skip.
PQ now has costs 2.
Eventually reaches E at (2,2) with cost 4. Correct.

Example 2: `turn_cost = 5`
Initial pushes same.
Pop `(1, 0, 1, 3)`. Move right to (0,2): dir same, turn 0. cost 2.
Pop `(1, 1, 0, 1)`. Move down to (2,0): dir same, turn 0. cost 2.
Pop `(2, 0, 2, 3)` (from first path). Move down to (1,2): dir changes (3->1), turn 5. cost 2+1+5=8. dist[1][2][1]=8.
Pop `(2, 2, 0, 1)` (from second path). Move right to (2,1): dir changes (1->3), turn 5. cost 2+1+5=8. dist[2][1][3]=8.
Pop `(8, 1, 2, 1)`. Move down to (2,2): dir same. cost 8+1=9. dist[2][2][1]=9.
Pop `(8, 2, 1, 3)`. Move right to (2,2): dir same. cost 8+1=9. dist[2][2][3]=9.
Pop `(9, 2, 2, 1)` or `(9, 2, 2, 3)`. Returns 9. Correct.

Wait, the example says: "right, right, down, down: one turn".
Path: (0,0)->(0,1)->(0,2)->(1,2)->(2,2).
Directions: R, R, D, D.
Turns: R->R (0), R->D (1 turn), D->D (0). Total 1 turn. Cost: 1+1+1+1 (cells) + 5 (turn) = 9. Matches.

What about path: (0,0)->(1,0)->(2,0)->(2,1)->(2,2).
Directions: D, D, R, R.
Turns: D->D (0), D->R (1 turn), R->R (0). Total 1 turn. Cost 9. Matches.

Is there any case where `dist[r][c][dir]` should be updated even if `new_cost == dist`? No, strictly less is fine for Dijkstra.

One detail: `turn_cost` is non-negative. If `turn_cost` is 0, it works.
What if `turn_cost` is large? Works.

Check validation again:
"Raise ValueError if the grid has no rows, the rows do not all have the same length, a character is not one of 'S', 'E', '#', '.', '1'..'9' (so '0' is invalid), or there is not exactly one 'S' and exactly one 'E'."
My validation covers all these.
One thing: `valid_chars = set("SE.#123456789")` is correct.
But wait, what about lowercase? The problem says 'S', 'E', etc. I'll assume case-sensitive as given.
The problem statement says: "a character is not one of 'S', 'E', '#', '.', '1'..'9' (so '0' is invalid)". So my check is correct.

One minor point: `dist` array size. If R or C is large, `dist` might be large. But Python handles it. We could use a dictionary for `dist` to save space if needed, but list of lists is faster and fine for typical constraints. I'll stick with list of lists.

Wait, should I consider that `turn_cost` applies to the step *entering* the new cell? Yes, "turn_cost for every step whose direction differs from the direction of the step just before it." This means when we take a step in direction `d`, if `d != prev_dir`, we add `turn_cost`. My code does exactly this.

Let's verify the "first step is never a turn" condition.
My code initializes PQ with moves from S. These moves have `prev_dir` set to the direction of the move itself. When we pop them, `prev_dir` is that direction. The next move will compare `d` with `prev_dir`. So the first step (from S) doesn't incur turn cost because we don't compare it with anything. Correct.

What about revisiting S? If we go S -> A -> S, the step into S has cost 1. If direction changes, turn cost applies. Correct.

One potential issue: `dist` initialization and checking `cost > dist[r][c][prev_dir]` is standard lazy Dijkstra. It's correct.

Is there any case where `grid` contains only S and E? e.g., `["SE"]`.
S at (0,0), E at (0,1).
Initial push: (0,1) cost 1, dir right. PQ: `[(1, 0, 1, 3)]`.
Pop: returns 1. Correct.

What if `grid` is `["S", "E"]`?
S at (0,0), E at (1,0).
Initial push: (1,0) cost 1, dir down. PQ: `[(1, 1, 0, 1)]`.
Pop: returns 1. Correct.

What if `turn_cost` is 0 and we have a straight line? Cost is just sum of cell costs. Correct.

One thing: `dist` array might be large. Using `float('inf')` is fine.
Could use `sys.maxsize` but `float('inf')` is standard.

Let's consider performance. `heapq` operations are O(log N). N = R*C*4.
Complexity O(R*C log(R*C)). Fine.

Check validation order: The problem says "Raise ValueError if...". Order doesn't strictly matter unless specified, but I'll keep it logical.
One detail: `if not grid:` covers empty list.
`any(len(row) != C for row in grid)` covers unequal lengths.
Character check covers invalid chars.
S/E count check covers exactly one each.

Wait, should I check for `turn_cost` type? The signature says `turn_cost: int = 0`. I'll assume it's int.
The problem says "turn_cost is a non-negative int." I won't validate it unless necessary, but it's fine.

One minor point: `get_cost` function inside `cheapest_route` is fine.
I'll inline it or keep it as a nested function.

Let's write out the full code carefully.

```python
import heapq

def cheapest_route(grid: list[str], turn_cost: int = 0) -> int | None:
    if not grid:
        raise ValueError("Grid has no rows")
    R = len(grid)
    C = len(grid[0])
    if any(len(row) != C for row in grid):
        raise ValueError("Rows do not all have the same length")
        
    valid_chars = set("SE.#123456789")
    for row in grid:
        for ch in row:
            if ch not in valid_chars:
                raise ValueError("Invalid character in grid")
                
    sr, sc, er, ec = -1, -1, -1, -1
    s_count = 0
    e_count = 0
    for r in range(R):
        for c in range(C):
            if grid[r][c] == 'S':
                sr, sc = r, c
                s_count += 1
            elif grid[r][c] == 'E':
                er, ec = r, c
                e_count += 1
                
    if s_count != 1 or e_count != 1:
        raise ValueError("Grid must contain exactly one 'S' and one 'E'")
        
    if sr == er and sc == ec:
        return 0
        
    dr = [-1, 1, 0, 0]
    dc = [0, 0, -1, 1]
    
    def get_cost(ch):
        if ch == '.': return 1
        if ch == 'S' or ch == 'E': return 1
        return int(ch)
        
    dist = [[[float('inf')] * 4 for _ in range(C)] for _ in range(R)]
    pq = []
    
    for d in range(4):
        nr, nc = sr + dr[d], sc + dc[d]
        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '#':
            cost = get_cost(grid[nr][nc])
            dist[nr][nc][d] = cost
            heapq.heappush(pq, (cost, nr, nc, d))
            
    while pq:
        cost, r, c, prev_dir = heapq.heappop(pq)
        
        if cost > dist[r][c][prev_dir]:
            continue
            
        if r == er and c == ec:
            return cost
            
        for d in range(4):
            nr, nc = r + dr[d], c + dc[d]
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != '#':
                turn = turn_cost if d != prev_dir else 0
                new_cost = cost + get_cost(grid[nr][nc]) + turn
                if new_cost < dist[nr][nc][d]:
                    dist[nr][nc][d] = new_cost
                    heapq.heappush(pq, (new_cost, nr, nc, d))
                    
    return None
```

Wait, should I check `turn_cost` type or value? The problem says it's a non-negative int, so I'll trust the type hint.
One thing: `valid_chars` check might be slow if grid is huge, but it's O(R*C). Fine.
Could optimize by checking chars during the S/E scan, but separate is clearer.
Actually, I can combine validation and scanning:
```python
    valid_chars = set("SE.#123456789")
    sr, sc, er, ec = -1, -1, -1, -1
    s_count = 0
    e_count = 0
    for r in range(R):
        for c in range(C):
            ch = grid[r][c]
            if ch not in valid_chars:
                raise ValueError("Invalid character in grid")
            if ch == 'S':
                sr, sc = r, c
                s_count += 1
            elif ch == 'E':
                er, ec = r, c
                e_count += 1
```
This is cleaner.

One detail: `turn_cost` might be passed as 0 by default. The problem says `turn_cost: int = 0`.
The code looks solid.

Let's double check the turn cost logic again.
"turn_cost for every step whose direction differs from the direction of the step just before it."
My code: `turn = turn_cost if d != prev_dir else 0`.
This means when moving from `(r,c)` to `(nr,nc)` in direction `d`, if `d` differs from `prev_dir` (the direction we arrived at `(r,c)`), we add `turn_cost`.
This matches exactly.
What about the first step? `prev_dir` is set to `d` when we push initial moves. So when we pop an initial move, `prev_dir` is the direction of that first step. The next step will compare its direction to `prev_dir`. So the first step itself never incurs a turn cost. Correct.

What if `turn_cost` is 0? `turn` becomes 0. Correct.
What if we reverse direction? `d != prev_dir` is true, so `turn = turn_cost`. Correct.

One edge case: `grid` contains only walls and S/E? Handled.
What if `S` is at boundary and all neighbors are walls? `pq` remains empty, returns `None`. Correct.

Is there any case where `dist[r][c][prev_dir]` check fails? Standard Dijkstra lazy deletion handles it.
The code seems correct.

Wait, should I consider that `turn_cost` applies to the step *entering* the new cell, or the step *leaving* the current cell? It's the same thing. "every step whose direction differs..."
My implementation adds it when moving to `(nr, nc)`. This is correct.

One minor point: `get_cost` for '1'-'9' uses `int(ch)`. This works.
What about `grid` being a list of strings? Yes.
Type hints: `list[str]`, `int`, `int | None`. Python 3.10+ supports `int | None`. The prompt uses it, so I'll keep it.

Let's verify the example again carefully.
`["S..", ".#.", "..E"]`, `turn_cost = 5`
Path: S(0,0) -> R -> (0,1) -> R -> (0,2) -> D -> (1,2) -> D -> E(2,2)
Steps:
1. S to (0,1): dir R. cost 1. prev_dir = R.
2. (0,1) to (0,2): dir R. cost 1. turn 0. total 2. prev_dir = R.
3. (0,2) to (1,2): dir D. cost 1. turn 5. total 8. prev_dir = D.
4. (1,2) to E: dir D. cost 1. turn 0. total 9. prev_dir = D.
Returns 9. Matches example.

Another path: S -> D -> (1,0) -> D -> (2,0) -> R -> (2,1) -> R -> E
1. S to (1,0): dir D. cost 1.
2. (1,0) to (2,0): dir D. cost 1. turn 0. total 2.
3. (2,0) to (2,1): dir R. cost 1. turn 5. total 8.
4. (2,1) to E: dir R. cost 1. turn 0. total 9.
Returns 9. Matches.

What if `turn_cost` is large, say 100?
Path with 1 turn costs 4 + 100 = 104.
Path with 0 turns? Not possible here because grid is 3x3 with a wall in center, forcing a turn. Actually, any path from (0,0) to (2,2) in this grid must turn at least once. So min cost is 104.
My code would find it.

One thing: `dist` array initialization uses `float('inf')`. This is fine.
Could there be a case where `new_cost` equals `dist`? We only update if strictly less. This is fine for Dijkstra.

Wait, should I consider that `turn_cost` might be applied even if `d == prev_dir`? No, problem says "differs".
"reversing direction counts as one turn" -> `d != prev_dir` covers it.

All good.

Let's consider potential pitfalls:
- `grid` might be `["S"]`? But it says exactly one S and one E, so grid must have at least 2 cells or S and E same. If S and E same, returns 0. If grid is `["SE"]`, works.
- `turn_cost` type: `int`.
- `list[str]` type hint.
- `int | None` return type.
- Standard library only: `heapq` is used.
- No example usage, no tests, no input/print.
- One code block.

I will structure the code carefully.
One minor improvement: `valid_chars` check can be done efficiently.
I'll keep it as is.

Wait, `grid` validation: "a character is not one of 'S', 'E', '#', '.', '1'..'9' (so '0' is invalid)".
My `valid_chars` set includes exactly these.
What about newline characters? The problem says list of strings, so no newlines inside strings.
All good.

One detail: `dist` array size. If R and C are up to 1000, `dist` is 4*10^6 elements, which is fine in Python (~32MB).
If R, C are larger, dict might be better, but list is faster. I'll stick with list.

Final check of the code:
```python
import heapq

def cheapest_route(grid: list[str], turn_cost: int = 0) -> int | None:
    if not grid:
        raise ValueError("Grid has no rows")
    R = len(grid)
    C = len(grid[0])
    if any(len(row) != C for row in grid):
        raise ValueError("Rows do not all have the same length")
        
    valid_chars = set("SE.#123456789")
    sr, sc, er, ec = -1, -1, -1, -1
    s_count = 0
    e_count = 0
    
    for r in range(R):
        for c in range(C):
            ch = grid[r][c]
            if ch not in valid_chars:
                raise ValueError("Invalid character in grid")
            if ch == 'S':
                sr, sc = r, c
                s_count += 1
            elif ch == 'E':
                er, ec = r, c
                e_count += 1
                
    if s_count != 1 or e_count != 1:
        raise ValueError("Grid must contain exactly one 'S' and one 'E'")
        
    if sr == er and sc == ec:
        return 0
        
    dr = [-1, 1, 0, 0]
    dc = [0, 0, -1, 1]
    
    def get_cost(ch):
        if ch == '.': return 1
        if ch == 'S' or ch == 'E': return 1
        return int(ch)
        
    dist = [[[float('inf')] * 4 for _ in range(C)] for _ in range(R)]
    pq = []
    
    for d in range(4):
        nr, nc = sr + dr[d], sc + dc[d]
        if 0 <= nr <