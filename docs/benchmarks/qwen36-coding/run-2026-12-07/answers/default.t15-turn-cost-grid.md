```python
import heapq
from typing import Optional


def cheapest_route(grid: list[str], turn_cost: int = 0) -> Optional[int]:
    # Validate grid
    if not grid:
        raise ValueError("Grid has no rows")
    
    row_len = len(grid[0])
    if row_len == 0:
        raise ValueError("Rows have zero length")
    
    for r, row in enumerate(grid):
        if len(row) != row_len:
            raise ValueError("Rows do not all have the same length")
        for c, ch in enumerate(row):
            if ch not in ('S', 'E', '#', '.') and not ch.isdigit() or ch == '0':
                raise ValueError(f"Invalid character '{ch}' at ({r}, {c})")
    
    # Find S and E
    start = None
    end = None
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch == 'S':
                if start is not None:
                    raise ValueError("More than one 'S'")
                start = (r, c)
            elif ch == 'E':
                if end is not None:
                    raise ValueError("More than one 'E'")
                end = (r, c)
    
    if start is None:
        raise ValueError("No 'S' found")
    if end is None:
        raise ValueError("No 'E' found")
    
    rows = len(grid)
    cols = row_len
    
    # Directions: (dr, dc) for up, down, left, right
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    dir_index = {d: i for i, d in enumerate(directions)}
    
    # State: (row, col, last_direction_index)
    # last_direction_index: 0-3 for the four directions, or -1 if no previous direction (first step)
    
    # Cost to enter a cell
    def cell_cost(ch):
        if ch == 'S' or ch == 'E':
            return 1
        if ch == '.':
            return 1
        if ch.isdigit():
            return int(ch)
        return 0  # Should not happen for valid chars
    
    # Dijkstra's algorithm
    # Priority queue: (cost, row, col, last_dir_idx)
    # last_dir_idx: -1 means no previous direction (first step)
    
    INF = float('inf')
    
    # dist[row][col][last_dir_idx] = minimum cost to reach (row, col) with last direction being last_dir_idx
    # last_dir_idx ranges from -1 to 3
    dist = {}
    
    start_r, start_c = start
    
    # Initial state: at start, no previous direction, cost 0
    # We haven't entered any cell yet, so cost is 0
    initial_state = (start_r, start_c, -1)
    dist[initial_state] = 0
    
    pq = [(0, start_r, start_c, -1)]
    
    while pq:
        cost, r, c, last_dir = heapq.heappop(pq)
        
        state = (r, c, last_dir)
        if cost > dist.get(state, INF):
            continue
        
        # Check if we're at the end
        if (r, c) == end:
            return cost
        
        # Try all four directions
        for d_idx, (dr, dc) in enumerate(directions):
            nr, nc = r + dr, c + dc
            
            # Check bounds
            if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                continue
            
            ch = grid[nr][nc]
            if ch == '#':
                continue
            
            # Calculate cost
            entry_cost = cell_cost(ch)
            
            # Turn cost
            if last_dir == -1:
                # First step, no turn cost
                turn_cost_here = 0
            elif d_idx == last_dir:
                # Same direction, no turn cost
                turn_cost_here = 0
            else:
                # Different direction, turn cost
                turn_cost_here = turn_cost
            
            new_cost = cost + entry_cost + turn_cost_here
            new_state = (nr, nc, d_idx)
            
            if new_cost < dist.get(new_state, INF):
                dist[new_state] = new_cost
                heapq.heappush(pq, (new_cost, nr, nc, d_idx))
    
    return None
```