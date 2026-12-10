The user wants a Python function `cheapest_route` that finds the minimum cost of a path from 'S' to 'E' in a grid.
The grid contains characters 'S', 'E', '#', '.', and '1'-'9'.
Movement is allowed in 4 cardinal directions (up, down, left, right).
Costs are associated with entering a cell.
'S' and '.' cost 1.
'1'-'9' cost the digit value.
Walls '#' are impassable.
Start 'S' is not entered at the beginning, so its cost is not counted initially.
Turning costs extra: `turn_cost` is added if the direction of the current step differs from the previous step.
The first step is never a turn.
Reversing direction counts as a turn.
The grid dimensions are $R \times C$.
We need to return the minimum cost or `None` if unreachable.
We need to raise `ValueError` for invalid inputs.

Let's break down the problem.
This is a shortest path problem on a graph.
The state needs to capture position and direction to handle turn costs.
State: `(r, c, direction)`.
`direction` can be None (start), or 0, 1, 2, 3 (up, down, left, right).
Actually, since we move *into* a cell, the state at a cell is defined by where we came from (or the direction we arrived in).
Wait, the cost is incurred when entering a cell.
Let's formalize the state.
A state is defined by `(r, c, dir_in)`, where `dir_in` is the direction from which we entered cell `(r, c)`.
If we are at the start 'S', we haven't entered it yet. We are just standing at 'S'.
From 'S', we can move to any neighbor.
Moving from `(r, c)` to `(r', c')` implies a direction `dir_out` from `(r, c)`.
If we are at `(r, c)` having arrived from direction `dir_in` (meaning we moved `dir_in` to get here), then moving to `(r', c')` in direction `dir_out` incurs a turn cost if `dir_out != dir_in`.
Wait, if `dir_in` is None (start), there is no turn cost for the first step.

Let's refine the state representation.
Nodes in the graph are cells. But since turn cost depends on previous direction, the nodes should be `(r, c, incoming_direction)`.
However, at the start 'S', we don't have an incoming direction.
Maybe we can model it as edges having costs, or states having costs.
Standard Dijkstra's algorithm approach.

State: `(r, c, last_direction)`.
`last_direction` indicates the direction of the step that brought us to `(r, c)`.
Possible values for `last_direction`: `None` (at start), 0 (up), 1 (down), 2 (left), 3 (right).
Actually, if we are at `(r, c)` and came from `up` (meaning we moved down to get here), the incoming direction is "down" (index 1).
Let's stick to indices:
0: Up (r-1, c)
1: Down (r+1, c)
2: Left (r, c-1)
3: Right (r, c+1)

If we are at `(r, c)` with `last_direction` = $d$, it means we moved in direction $d$ to enter `(r, c)`.
From here, we can move in direction $d'$ to a neighbor.
The cost of this move is:
1. Entry cost of the neighbor cell.
2. Turn cost: `turn_cost` if $d' \neq d$.
Exception: If `last_direction` is `None` (we are at 'S'), turn cost is 0.

Wait, if we reverse direction? E.g., came from Up (moved Down), now move Up.
$d = 1$ (Down), $d' = 0$ (Up). They are different, so turn cost applies. The problem says "reversing direction counts as one turn". So yes, $d' \neq d$ check covers this.

Initial State:
We are at 'S'. `last_direction` = `None`.
Cost = 0.
Neighbors of 'S':
For each neighbor `(nr, nc)` in 4 directions:
  Check if valid (not wall, inside grid).
  New direction $d_{new}$ is the direction of movement.
  Cost to enter `(nr, nc)` = `cell_cost(nr, nc)`.
  Turn cost = 0 (since `last_direction` was None).
  Total cost = `cell_cost(nr, nc)`.
  Push to priority queue.

Wait, the state needs to track `last_direction` to calculate future turn costs.
So when we move from `(r, c)` (arrived via $d$) to `(nr, nc)` via $d'$, the new state is `(nr, nc, d')`.
The cost added is `cell_cost(nr, nc)` + (`turn_cost` if $d' \neq d$ else 0).
Wait, if $d$ is `None`, cost added is `cell_cost(nr, nc)`.

Wait, what if we revisit a cell?
If we arrive at `(r, c)` with direction $d_1$ at cost $C_1$, and later arrive at `(r, c)` with direction $d_2$ at cost $C_2$.
If $C_2 < C_1$, we might want to process this state.
Even if $C_2 \ge C_1$, if $d_2$ is "better" for future turns (e.g. coming from a direction that aligns with the path to E), it might be useful.
Actually, Dijkstra handles this. If we reach `(r, c)` with direction $d$ at a lower cost, we process it.
But we might reach `(r, c)` with direction $d$ multiple times with different costs? No, Dijkstra guarantees the first time we pop a state `(r, c, d)` from the PQ, it is the minimum cost for that specific state.
However, we might reach `(r, c)` with different directions.
Is it possible that reaching `(r, c)` with direction $d_1$ at cost $C$ is worse than reaching it with $d_2$ at cost $C' < C$, but $d_1$ is better for turning?
Maybe. But since we track direction in the state, `(r, c, d1)` and `(r, c, d2)` are distinct states.
Wait, if we are at `(r, c)` having arrived from $d$, the future costs depend on the current direction $d$.
So yes, distinct states `(r, c, d)` are necessary.

Number of states: $R \times C \times 4$. (Plus start state).
Grid size? Not specified, but usually reasonable. If $R, C \le 1000$, $4 \times 10^6$ states is fine for Dijkstra.
If grid is huge, might be an issue, but usually these problems fit in memory/time.

Let's refine the validation requirements.
1. Grid has no rows: `ValueError`.
2. Rows not equal length: `ValueError`.
3. Invalid characters: `ValueError`. Valid: 'S', 'E', '#', '.', '1'-'9'. '0' invalid.
4. Exactly one 'S' and one 'E': `ValueError`.

Let's parse the grid first.
Find 'S' and 'E' coordinates.
Check dimensions.

Algorithm details:
1. Validate grid.
2. Parse grid into a 2D array or access directly.
3. Locate 'S' (start_r, start_c) and 'E' (end_r, end_c).
4. Dijkstra:
   Priority Queue stores tuples `(cost, r, c, last_direction)`.
   `last_direction` can be 0..3 or -1 for start.
   Distance map `dist[r][c][dir]` stores min cost to reach `(r, c)` arriving from `dir`.
   Initialize `dist` with infinity.
   Push start:
     Neighbors of S.
     For each neighbor `(nr, nc)` with direction `d`:
       cost = entry_cost(nr, nc)
       if cost < dist[nr][nc][d]:
         dist[nr][nc][d] = cost
         push (cost, nr, nc, d)
   
   Wait, the start state is effectively `(start_r, start_c, None)`.
   But we don't store it in `dist` necessarily, or we can.
   Actually, we can just push the neighbors of S into the PQ.
   Wait, if we push neighbors, we are in state `(nr, nc, d)`.
   Is it possible to reach a neighbor with a different direction? No, from S we only move to neighbors.
   Wait, if we move S -> (r, c), we arrive at (r, c) from direction `d` (direction of move).
   So yes.
   
   Wait, is it possible to return to S?
   Yes. If we move away from S and come back.
   If we move back to S, we enter S. Cost of entering S is 1.
   State would be `(start_r, start_c, d_in)`.
   From S, we can move again.
   
   So we should treat 'S' as a normal cell with cost 1, except we start there.
   Actually, "entering 'S' or 'E' costs 1".
   So if we loop back to S, we pay 1.
   
   Let's refine the initialization.
   Start at `(start_r, start_c)`.
   Current cost 0.
   Last direction `None`.
   
   PQ: `[(0, start_r, start_c, None)]` ?
   But `None` is not a valid direction index for neighbors?
   Maybe use -1 for `None`.
   
   When popping `(cost, r, c, last_dir)`:
     If `(r, c) == (end_r, end_c)`, return `cost`.
     Wait, Dijkstra finds shortest path to a node. If we pop the target, is it optimal?
     Yes, because edge weights are non-negative.
     Wait, if we pop `(cost, end_r, end_c, last_dir)`, that is a valid path reaching E.
     Is it the minimum cost? Yes.
     Wait, there might be multiple ways to reach E (different last_dir).
     But since we use a PQ, the first time we pop *any* state corresponding to E, it must be the minimal cost to reach E with *some* direction.
     Wait, could a path with higher cost reach E with a "better" direction? No, we are done once we reach E. We don't need to continue from E.
     So yes, first time we pop a state with `r, c` at E, that's the answer.
     
     Wait, checking `r, c == E` upon popping is correct.
     
     Neighbors expansion:
     Directions: `[(dr, dc, dir_index)]`
     0: (-1, 0, 0) Up
     1: (1, 0, 1) Down
     2: (0, -1, 2) Left
     3: (0, 1, 3) Right
     
     For each direction `nd` (0..3):
       `nr, nc = r + dr, c + dc`
       Check bounds.
       Check if `grid[nr][nc]` is not '#'.
       
       Entry cost `entry`:
         char = grid[nr][nc]
         if char == '.': 1
         elif char == 'S' or char == 'E': 1
         elif char.isdigit(): int(char)
         else: error (should be caught by validation)
       
       Turn cost:
         if `last_dir` is not None and `nd` != `last_dir`:
           turn = turn_cost
         else:
           turn = 0
           
       new_cost = cost + entry + turn
       
       If new_cost < dist[nr][nc][nd]:
         dist[nr][nc][nd] = new_cost
         push (new_cost, nr, nc, nd)

   Wait, what about the start cell?
   If we move S -> neighbor, we set `last_dir` to the direction of movement.
   If we move back to S, we enter S.
   The state at S would be `(start_r, start_c, last_dir)`.
   We need to allow revisiting S.
   The `dist` array should cover S as well.
   Dimensions of `dist`: `R x C x 4`.
   Initialize with infinity.
   
   Initial step:
   We are at S.
   We haven't entered S.
   So we don't pay cost 1 for S initially.
   But if we return to S later, we pay 1.
   
   How to handle this in the loop?
   The loop processes a state `(r, c, last_dir)`.
   This state implies we are currently at `(r, c)` and arrived from `last_dir`.
   The cost stored is the cost to reach this state (including entry cost of `(r, c)`).
   Wait.
   If `last_dir` is None (start), cost is 0.
   But if we are at `(r, c)` with `last_dir` != None, cost includes entry cost of `(r, c)`.
   
   Let's trace:
   Start: `(0, start_r, start_c, None)`. Cost 0.
   Pop `(0, start_r, start_c, None)`.
   Neighbors of S.
   Move to `(nr, nc)` in direction `nd`.
   Entry cost of `(nr, nc)` is added.
   Turn cost is 0 (since last_dir is None).
   New state: `(cost, nr, nc, nd)`.
   This state means we are at `(nr, nc)` having arrived from `nd` (which is opposite of move? No).
   Wait, `nd` is the direction of the move.
   If I move Right (index 3), I am at `(r, c+1)`. The direction I moved was Right.
   So `last_dir` should be 3.
   Wait, if I am at `(r, c)` and came from Up, that means I moved Down.
   So `last_dir` represents the direction of the step *taken* to arrive at `(r, c)`.
   So if I move Right, `last_dir` is Right (3).
   
   Wait, if I am at `(r, c)` and I want to move Right again.
   Current `last_dir` is 3 (Right).
   Next move direction `nd` is 3 (Right).
   `nd == last_dir`, so turn cost 0.
   Correct.
   
   If I am at `(r, c)` and came from Up (moved Down, `last_dir`=1).
   Now I move Right (`nd`=3).
   `nd != last_dir`, turn cost added.
   Correct.
   
   Wait, if I am at `(r, c)` and came from Up (moved Down, `last_dir`=1).
   Now I move Up (`nd`=0).
   `nd != last_dir`, turn cost added.
   Correct.
   
   Wait, checking bounds and walls.
   
   One detail: "entering 'S' or 'E' costs 1".
   If we move into E, we add 1.
   If we move into S, we add 1.
   
   Is it possible to have a path that goes S -> ... -> S -> ... -> E?
   Yes.
   In that case, when moving into S, we pay 1.
   The state at S will be `(cost, start_r, start_c, dir_in)`.
   From there, we can move out again.
   
   Wait, if we revisit S, do we need to distinguish direction?
   Yes, because turning cost depends on previous direction.
   So `dist[start_r][start_c][dir]` is needed.
   
   Wait, is it possible to enter S from different directions? Yes.
   So we need to track direction at S too.
   
   Wait, the start state `(0, start_r, start_c, None)` is special.
   We shouldn't initialize `dist` for `None` direction at S, or handle it separately.
   Actually, we can just push neighbors of S into PQ.
   Wait, if we push neighbors, we are effectively starting the search from the edges connected to S.
   But we need to handle the case where we return to S.
   If we return to S, we arrive at `(start_r, start_c)` with some direction `d`.
   We update `dist[start_r][start_c][d]`.
   Then we can expand from S again.
   
   So, initialization:
   Find S.
   For each neighbor `(nr, nc)` of S:
     Check valid.
     Entry cost = cost of `(nr, nc)`.
     Turn cost = 0.
     New cost = Entry cost.
     Direction `nd` = direction of move.
     Update `dist[nr][nc][nd]`.
     Push to PQ.
   
   Wait, what if S has no valid neighbors?
   Then PQ is empty.
   If E is S? No, S and E are distinct?
   Problem doesn't explicitly say S != E.
   "exactly one 'S' and exactly one 'E'".
   If S and E are at same location?
   Grid characters are unique per cell?
   "grid[r][c] is the cell". A cell has one character.
   So S and E cannot be at same location unless the character is both S and E, which is impossible.
   So S != E.
   
   Wait, if S has no neighbors, we can't leave S.
   If E is not reachable, return None.
   
   Wait, what if S is surrounded by walls?
   Then no neighbors pushed. PQ empty.
   Loop doesn't run.
   Return None.
   Correct.
   
   Wait, if E is adjacent to S?
   Move S -> E.
   Cost = 1 (entry E).
   Push (1, E_r, E_c, dir).
   Pop (1, ...).
   Return 1.
   Correct.
   
   Wait, is it possible to have a path of length 0?
   No, S != E.
   
   Wait, validation of characters.
   '0' is invalid.
   Digits '1'..'9'.
   
   Let's check the constraints on grid size.
   "list of strings".
   If grid is empty list -> ValueError.
   If rows have different lengths -> ValueError.
   
   Implementation details:
   - Parse grid.
   - Validate chars.
   - Find S, E.
   - Run Dijkstra.
   
   Data structures:
   - `dist[r][c][d]` : integer.
   - `heapq` for PQ.
   
   Directions mapping:
   0: (-1, 0) Up
   1: (1, 0) Down
   2: (0, -1) Left
   3: (0, 1) Right
   
   Wait, usually Up is -1 row.
   Let's be consistent.
   
   Let's write the code structure.

```python
import heapq

def cheapest_route(grid: list[str], turn_cost: int = 0) -> int | None:
    # Validation
    if not grid:
        raise ValueError("Grid has no rows")
    
    row_len = len(grid[0])
    for r, row in enumerate(grid):
        if len(row) != row_len:
            raise ValueError("Rows do not have equal length")
        for c, char in enumerate(row):
            if char not in ('S', 'E', '#', '.') and not ('1' <= char <= '9'):
                raise ValueError(f"Invalid character '{char}' at ({r}, {c})")
    
    # Find S and E
    start_pos = None
    end_pos = None
    s_count = 0
    e_count = 0
    
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            char = grid[r][c]
            if char == 'S':
                start_pos = (r, c)
                s_count += 1
            elif char == 'E':
                end_pos = (r, c)
                e_count += 1
    
    if s_count != 1 or e_count != 1:
        raise ValueError("Must have exactly one 'S' and one 'E'")
    
    if start_pos is None or end_pos is None:
        # Should be covered by counts, but safe check
        raise ValueError("Missing S or E")

    R = len(grid)
    C = row_len
    
    # Dijkstra
    # dist[r][c][dir]
    # dir: 0=Up, 1=Down, 2=Left, 3=Right
    # Initialize with infinity
    # Using a dictionary or 3D list. 3D list is faster.
    # Dimensions R x C x 4
    
    # However, R and C can be large?
    # If R, C up to 1000, R*C*4 is 4 million ints. ~16MB. Fine.
    
    # But if R, C are very large (e.g. 10^5), we can't allocate 2D array.
    # But grid is list of strings, so it fits in memory.
    # Usually grid problems have R, C <= 1000.
    # Let's use a dict for sparse storage if needed, or just list of lists of lists.
    # Given "list of strings", it's likely dense.
    # But to be safe against memory limits on huge grids, maybe dict?
    # But dict overhead is high.
    # Let's assume standard constraints.
    # Actually, we can just use a dict for `dist` mapping (r, c, dir) -> cost.
    # Or just store visited states in a set? No, need to track min cost.
    # Dijkstra needs to know if we found a shorter path to a state.
    
    # Let's use a dict for `dist` to be safe and simple, or 3D array if R, C reasonable.
    # The problem doesn't specify constraints, but Python lists are dynamic.
    # Let's use a dictionary `min_cost` mapping (r, c, last_dir) -> cost.
    # last_dir can be 0..3.
    
    # Wait, if we revisit a cell with a worse cost for the same direction, we ignore.
    # If better, we update.
    
    # Priority Queue: (cost, r, c, last_dir)
    
    pq = []
    
    # Initial expansion from S
    sr, sc = start_pos
    er, ec = end_pos
    
    # Directions: (dr, dc, dir_index)
    dirs = [(-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3)]
    
    # We start at S. We haven't entered any cell yet.
    # But to move, we pick a neighbor.
    # The state after moving is (neighbor_r, neighbor_c, dir_index).
    # Cost is entry cost of neighbor.
    
    # Wait, what if S is adjacent to E?
    # We move to E. Cost 1.
    # State (er, ec, dir).
    # Pop -> return 1.
    
    # What if S has no neighbors?
    # pq empty.
    # Loop doesn't run.
    # Return None.
    
    # Wait, if S is surrounded by walls, we can't move.
    # But maybe E is S? No, distinct.
    # So return None.
    
    # Wait, check if S == E?
    # Characters are distinct, so S != E.
    
    # Optimization:
    # We can store `dist` as a dict.
    # dist[(r, c, last_dir)] = cost
    
    dist = {}
    
    # Initial moves
    for dr, dc, d_idx in dirs:
        nr, nc = sr + dr, sc + dc
        if 0 <= nr < R and 0 <= nc < C:
            char = grid[nr][nc]
            if char == '#':
                continue
            
            # Entry cost
            if char == 'S' or char == 'E' or char == '.':
                cost = 1
            else:
                cost = int(char)
            
            # Turn cost: 0 for first step
            total_cost = cost
            
            state = (nr, nc, d_idx)
            if state not in dist or total_cost < dist[state]:
                dist[state] = total_cost
                heapq.heappush(pq, (total_cost, nr, nc, d_idx))
    
    while pq:
        cost, r, c, last_dir = heapq.heappop(pq)
        
        # If we reached E, is this the optimal cost?
        # Since edge weights are non-negative, yes.
        # But wait, we might reach E with different directions.
        # The first time we pop E, it is the minimum cost to reach E with *that* direction.
        # Is it possible to reach E with a different direction at a lower cost?
        # No, because if there was a lower cost path to E (any direction), it would have been popped earlier.
        # Wait.
        # Suppose path 1 reaches E with dir A at cost 10.
        # Path 2 reaches E with dir B at cost 5.
        # Path 2 would be popped first.
        # So yes, first time we pop E, it's the global minimum.
        
        if r == er and c == ec:
            return cost
        
        # If we found a shorter path to this state already, skip
        # Note: Since we update dist before pushing, and Dijkstra guarantees non-decreasing costs,
        # checking dist here is redundant if we don't push duplicates, but good for safety.
        # Actually, standard Dijkstra check:
        if dist.get((r, c, last_dir), float('inf')) < cost:
            continue
            
        # Expand neighbors
        for dr, dc, nd_idx in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                char = grid[nr][nc]
                if char == '#':
                    continue
                
                # Entry cost
                if char == 'S' or char == 'E' or char == '.':
                    entry = 1
                else:
                    entry = int(char)
                
                # Turn cost
                turn = 0
                if nd_idx != last_dir:
                    turn = turn_cost
                
                new_cost = cost + entry + turn
                
                state = (nr, nc, nd_idx)
                if state not in dist or new_cost < dist[state]:
                    dist[state] = new_cost
                    heapq.heappush(pq, (new_cost, nr, nc, nd_idx))
                    
    return None
```

Wait, there is a subtle issue.
When we pop `(cost, r, c, last_dir)`, we check if `r == er`.
But what if `r, c` is E, but we arrived with `last_dir`?
Is it possible that we reached E earlier with a different `last_dir` but higher cost?
Yes.
But if we reached E earlier, we would have returned that cost.
Wait, if we reached E earlier, we would have returned *that* cost.
Since Dijkstra pops in increasing order of cost, the first time we pop *any* state at E, it must be the minimal cost among all paths to E.
Wait.
Let's verify.
Suppose there are two paths to E.
Path 1: Cost 10, arrives at E with dir 0.
Path 2: Cost 5, arrives at E with dir 1.
PQ will pop Path 2 state first (cost 5).
We check `r == er`, return 5.
Correct.
Suppose Path 1 cost 5, Path 2 cost 5.
Order doesn't matter.
So yes, checking upon pop is correct.

Wait, check the "turn cost" logic again.
"The cost of a route is the sum of the entry costs ... plus turn_cost for every step whose direction differs from the direction of the step just before it."
"The first step is never a turn".
My logic:
Initial expansion from S:
- Move S -> neighbor.
- `last_dir` is None (conceptually).
- Turn cost 0.
- Push state `(neighbor, neighbor, dir_of_move)`.
- Cost = entry cost.

Inside loop:
- Pop `(cost, r, c, last_dir)`.
- `last_dir` is the direction of the step that brought us to `(r, c)`.
- We consider moving to `(nr, nc)` in direction `nd`.
- This is a new step.
- If `nd != last_dir`, add turn cost.
- Cost accumulates.
This matches the spec.

One edge case: "reversing direction counts as one turn".
If `last_dir` is 0 (Up, meaning we moved Down to get here? Wait.)
Let's re-verify direction indexing.
My code:
`dirs = [(-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3)]`
Index 0: (-1, 0) -> Up.
Index 1: (1, 0) -> Down.
Index 2: (0, -1) -> Left.
Index 3: (0, 1) -> Right.

If I am at `(r, c)` and `last_dir` is 0 (Up).
This means I moved Up to get to `(r, c)`?
Wait. `dirs` tuple is `(dr, dc, d_idx)`.
If I move in direction `d_idx`, I add `dr, dc` to position.
So if `last_dir` is 0, I moved Up to get here.
Wait, if I moved Up, I came from `(r+1, c)`.
So I am at `(r, c)`.
If I now move Up again (direction 0), `nd_idx` = 0.
`nd_idx == last_dir` -> No turn cost.
If I move Down (direction 1), `nd_idx` = 1.
`nd_idx != last_dir` -> Turn cost.
Reversing direction:
If I came from Up (moved Up, `last_dir`=0), and now move Down (moved Down, `nd_idx`=1).
They are different. Turn cost applies.
Is this correct?
"reversing direction counts as one turn".
Yes.
Wait, "reversing direction" usually means going back the way you came.
If I moved Up to get here, I came from below.
If I move Down, I am going back to where I came from.
Yes, that is reversing.
So logic holds.

Wait, check the direction definition again.
If I move Up, `dr` is -1.
So I go from `r` to `r-1`.
So I am at `r-1`.
The direction of the step was Up.
So `last_dir` should be 0.
If I am at `r-1` and move Down (`dr`=1), I go to `r`.
Direction of step is Down (1).
Previous direction was Up (0).
Different. Turn cost.
Correct.

Wait, what about the start?
Start at S.
Move Right (3).
Arrive at neighbor. `last_dir` = 3.
Next move Right (3).
`last_dir` = 3, `nd` = 3. No turn.
Next move Up (0).
`last_dir` = 3, `nd` = 0. Turn.
Correct.

Wait, what if I move S -> neighbor (Right).
Then move neighbor -> neighbor's neighbor (Left).
This is reversing.
`last_dir` = 3 (Right).
`nd` = 2 (Left).
Turn cost applied.
Correct.

Wait, checking the cost of entering cells.
"entering 'S' or 'E' costs 1".
My code:
`if char == 'S' or char == 'E' or char == '.': cost = 1`
Correct.
"digit '1'..'9' ... costs that digit".
`else: cost = int(char)`
Correct.

Wait, "entering 'S' ... costs 1".
But at start, we are at S. We don't enter it.
My code:
Initial expansion from S.
We move to neighbor.
We pay entry cost of neighbor.
We do NOT pay entry cost of S.
Correct.
If we return to S later.
We move into S.
We pay entry cost of S (1).
Correct.

Wait, what if grid is 1x1?
"S" or "E"?
Must have exactly one S and one E.
So 1x1 grid cannot have both.
Min grid size 1x2 or 2x1?
"S E" -> 1x3? No, "SE" is 1x2?
Wait, "S" and "E" are characters.
If grid is `["SE"]`, length 2.
S at (0,0), E at (0,1).
Move Right.
Cost 1.
Return 1.
Correct.

Validation checks:
1. `if not grid`: `ValueError`.
2. `len(row) != row_len`: `ValueError`.
3. Invalid chars: `ValueError`.
4. Count S and E: `ValueError`.

Wait, checking characters loop.
`if char not in ('S', 'E', '#', '.') and not ('1' <= char <= '9'):`
This covers '0' as invalid.
Correct.

Wait, what about uppercase/lowercase?
Problem says 'S', 'E', '#', '.', '1'..'9'.
Assume case sensitive.

Complexity:
States: $O(R \cdot C \cdot 4)$.
Edges: 4 per state.
Dijkstra: $O(E \log V) = O(R \cdot C \log(R \cdot C))$.
With $R, C$ up to maybe 1000, $10^6$ states.
$\log(10^6) \approx 20$.
$2 \cdot 10^7$ ops.
Python might be slow but should pass within typical limits (1-2 sec).
If grid is larger, might TLE.
But usually these problems are reasonable.

Optimization:
Using `dist` dict might be slower than 3D list due to hashing.
But 3D list initialization `[[[inf]*4 for _ in range(C)] for _ in range(R)]` takes time and memory.
If R, C are large (e.g. 2000), $4 \cdot 10^6$ ints is fine.
But if R, C are 10000? $4 \cdot 10^8$ ints -> 1.6GB RAM. Too much.
But grid size would be $10^8$ chars -> 100MB.
So grid size limits memory.
If grid fits in memory, 3D list of ints might be too much?
Actually, if grid is $1000 \times 1000$, 1