The user wants a Python function `build_order` that takes a dictionary `deps` where keys are tasks and values are lists of dependencies.
The function should return a topological sort of the tasks.
The ordering must be deterministic: among tasks with no remaining dependencies (in-degree 0), pick the one with the lexicographically smallest name.
If there is a cycle, raise a `ValueError` containing a sorted list of tasks involved in cycles or dependent on cycles.

**Input format:**
`deps: dict[str, list[str]]`
- Keys: tasks.
- Values: list of dependencies.
- Implicit tasks: tasks appearing only in dependency lists are also tasks with no dependencies.

**Output format:**
`list[str]`: Topological order.

**Constraints:**
- Standard library only.
- No example usage or tests in the code.
- No input/printing at import time.
- Deterministic order based on lexicographical comparison of task names.
- Cycle detection: raise `ValueError` with a sorted list of affected tasks.

**Algorithm:**
1.  **Graph Construction**:
    -   Identify all tasks. This includes keys in `deps` and all elements in the dependency lists.
    -   Build an adjacency list or in-degree map.
    -   Since the input gives dependencies *for* a task, let's say `task -> [dep1, dep2]`. This means `dep1` must come before `task`.
    -   For topological sort (Kahn's algorithm), we usually look at edges `u -> v` meaning `u` comes before `v`. Here, `dep` comes before `task`. So edges are `dep -> task`.
    -   We need to track in-degrees. The in-degree of a task is the number of its dependencies.

2.  **Handling Duplicate Dependencies**:
    -   The problem statement says "A dependency listed twice counts once". So we should use sets or unique lists for dependencies.

3.  **Kahn's Algorithm with Priority Queue**:
    -   Initialize a min-heap (priority queue) with all tasks that have in-degree 0.
    -   Initialize a list `result` to store the order.
    -   While the heap is not empty:
        -   Pop the smallest task `u`.
        -   Append `u` to `result`.
        -   For each neighbor `v` of `u` (tasks that depend on `u`):
            -   Decrement `v`'s in-degree.
            -   If `v`'s in-degree becomes 0, push `v` to the heap.
    -   If `len(result) < total_tasks`, there is a cycle.

4.  **Cycle Detection Details**:
    -   If a cycle exists, the tasks involved in the cycle and tasks depending on them will never reach in-degree 0.
    -   We need to identify these tasks.
    -   The tasks that are *not* added to `result` are the ones involved in cycles or dependent on cycles.
    -   Let `all_tasks` be the set of all tasks found.
    -   Let `placed_tasks` be the set of tasks in `result`.
    -   `cycle_tasks` = `all_tasks` - `placed_tasks`.
    -   Return `ValueError(sorted(cycle_tasks))`.

**Refining Graph Construction:**
-   Input: `{"b": ["a"], "a": [], "c": []}`
-   Tasks: `a`, `b`, `c`.
-   Dependencies: `b` depends on `a`. Edge `a -> b`.
-   In-degrees: `a`: 0, `b`: 1, `c`: 0.
-   Heap: `["a", "c"]`.
-   Pop `a`. Result: `["a"]`. Neighbors of `a`: `b`. Decrement `b`'s in-degree to 0. Push `b`. Heap: `["b", "c"]`.
-   Pop `b`. Result: `["a", "b"]`. Neighbors of `b`: none. Heap: `["c"]`.
-   Pop `c`. Result: `["a", "b", "c"]`.
-   Done.

**Example 2:** `{"z": [], "a": ["z"]}`
-   Tasks: `z`, `a`.
-   Dependencies: `a` depends on `z`. Edge `z -> a`.
-   In-degrees: `z`: 0, `a`: 1.
-   Heap: `["z"]`.
-   Pop `z`. Result: `["z"]`. Neighbors of `z`: `a`. Decrement `a` to 0. Push `a`. Heap: `["a"]`.
-   Pop `a`. Result: `["z", "a"]`.
-   Done.

**Example 3:** Cycle `{"a": ["b"], "b": ["a"], "c": ["a"], "d": []}`
-   Tasks: `a`, `b`, `c`, `d`.
-   Edges: `b -> a` (since `a` depends on `b`), `a -> b` (since `b` depends on `a`), `a -> c` (since `c` depends on `a`).
-   In-degrees:
    -   `a`: depends on `b` -> 1.
    -   `b`: depends on `a` -> 1.
    -   `c`: depends on `a` -> 1.
    -   `d`: depends on nothing -> 0.
-   Heap: `["d"]`.
-   Pop `d`. Result: `["d"]`. Neighbors of `d`: none (nobody depends on `d` based on input, wait, `d` is a key with empty list, so no one lists `d` as dependency).
    -   Wait, does anyone depend on `d`? No.
-   Heap empty.
-   Result: `["d"]`.
-   Total tasks: 4. Result size: 1.
-   Cycle tasks: `all_tasks` - `result` = `{a, b, c, d}` - `{d}` = `{a, b, c}`.
-   Sorted: `["a", "b", "c"]`.
-   Raises `ValueError(["a", "b", "c"])`. Correct.

**Data Structures:**
-   `all_tasks`: Set of strings.
-   `in_degree`: Dictionary mapping task -> int.
-   `adj`: Dictionary mapping task -> list of tasks (reverse edges). If `u` depends on `v`, edge is `v -> u`. So `adj[v]` contains `u`.
    -   Wait, standard adjacency list for `u -> v` is `adj[u] = [v]`.
    -   If `deps` says `u` depends on `v` (i.e., `u` is key, `v` is in list), then `v` must come before `u`. Edge `v -> u`.
    -   So `adj[v].append(u)`.
    -   In-degree of `u` increases.

**Implementation Steps:**
1.  Parse `deps` to find all tasks.
    -   Iterate keys.
    -   Iterate values.
    -   Collect into a set `all_tasks`.
2.  Initialize `in_degree` dict with 0 for all tasks.
3.  Initialize `adj` dict (or defaultdict(list)) for reverse edges.
4.  Iterate through `deps` items:
    -   `task` (key), `dependencies` (list).
    -   For each `dep` in `dependencies`:
        -   Ensure `dep` is in `all_tasks` (already done).
        -   Increment `in_degree[task]`.
        -   Add edge `dep -> task` in `adj`.
    -   Note: "A dependency listed twice counts once". The input might have duplicates in the list? "A dependency listed twice counts once". I should handle this. `set(dependencies)` or check if already added. Since the list is small, maybe just process unique deps.
5.  Initialize `heap` with tasks having `in_degree` 0.
    -   Use `heapq`.
    -   Push all tasks with 0 in-degree.
6.  Process heap:
    -   Pop `u`.
    -   Add to `result`.
    -   For `v` in `adj[u]`:
        -   `in_degree[v] -= 1`
        -   If 0, push `v`.
7.  Check result length vs total tasks.
    -   If less, find missing tasks.
    -   Missing tasks are those in `all_tasks` but not in `result`.
    -   Sort missing tasks.
    -   Raise `ValueError`.

**Corner cases:**
-   Empty dict: `deps = {}`. `all_tasks` empty. Result `[]`. Correct.
-   Task with no dependencies listed in keys but appears in values: handled by collecting from values.
-   Task with no dependencies (empty list in keys): handled.
-   Self loop: `{"a": ["a"]}`. `in_degree["a"]` becomes 1. Never pushed to heap. `all_tasks`={"a"}. Result []. Missing={"a"}. ValueError(["a"]). Correct.
-   Disconnected components: handled by heap initialization.

**Code Structure:**

```python
import heapq

def build_order(deps: dict[str, list[str]]) -> list[str]:
    # 1. Collect all tasks
    all_tasks = set()
    for task in deps:
        all_tasks.add(task)
        for dep in deps[task]:
            all_tasks.add(dep)
    
    # 2. Build graph and in-degrees
    # Edge direction: dependency -> task
    # in_degree[task] counts how many dependencies it has
    in_degree = {task: 0 for task in all_tasks}
    adj = {task: [] for task in all_tasks} # adjacency list for reverse edges
    
    # Actually, using a defaultdict might be cleaner, but explicit dict is fine.
    # We need to handle duplicate dependencies in the input list.
    
    for task, dependencies in deps.items():
        # Use a set to handle duplicates within the list for this task
        unique_deps = set(dependencies)
        for dep in unique_deps:
            # Edge dep -> task
            adj[dep].append(task)
            in_degree[task] += 1
            
    # 3. Initialize heap with tasks having 0 in-degree
    heap = []
    for task in all_tasks:
        if in_degree[task] == 0:
            heapq.heappush(heap, task)
            
    result = []
    
    # 4. Process
    while heap:
        u = heapq.heappop(heap)
        result.append(u)
        
        # Decrement in-degree for neighbors
        # Neighbors are tasks that depend on u
        # Wait, adj[u] should contain tasks that depend on u?
        # Yes, edge dep -> task. If u is dep, task is in adj[u].
        # So adj[u] contains tasks v such that u -> v.
        
        if u in adj:
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    heapq.heappush(heap, v)
                    
    # 5. Check for cycles
    if len(result) < len(all_tasks):
        # Tasks not in result are involved in cycles or depend on them
        # Note: The problem asks for "tasks on a cycle and every task that depends on one of them directly or indirectly"
        # In a DAG, if a node is not reachable from the start (in-degree 0 nodes), it's part of a cycle or downstream of a cycle.
        # Actually, in a graph with cycles, nodes in the cycle have in-degree > 0 (at least 1 from the cycle).
        # Nodes depending on the cycle also have in-degree > 0 (from the cycle node).
        # So simply taking `all_tasks - set(result)` gives exactly the set of nodes that never reached in-degree 0.
        # These are exactly the nodes in cycles or reachable from cycles.
        
        cycle_tasks = sorted([t for t in all_tasks if t not in result])
        raise ValueError(cycle_tasks)
        
    return result
```

**Refining logic for `adj` initialization:**
If `dep` is a task that appears only in lists (not in keys), it won't be in `deps` keys.
When initializing `adj` with `all_tasks`, it will exist.
However, `adj` is initialized as `{task: [] for task in all_tasks}`.
Wait, if `dep` is not a key in `deps`, it is still a task.
Is it possible for `adj` to be accessed with a key not in `all_tasks`? No, because we iterate `unique_deps` which are in `all_tasks`.
Is it possible for `adj` to be accessed with a key that is not in `all_tasks` during the processing? No, we pop `u` from heap, which comes from `all_tasks`.
So `adj` initialization is safe.

Wait, `adj` initialization loop: `adj = {task: [] for task in all_tasks}`.
If `all_tasks` is large, this is fine.
However, if `dep` is a string not in `deps` keys, it is added to `all_tasks` in step 1.
So `adj` will have an entry for it.
Correct.

**Handling duplicates in input lists:**
"A dependency listed twice counts once".
My code: `unique_deps = set(dependencies)`. This handles it.

**One edge case:**
Input: `{"a": ["a"]}`.
`all_tasks` = `{"a"}`.
`in_degree` = `{"a": 1}`.
`adj` = `{"a": ["a"]}`.
Heap empty.
Result `[]`.
Cycle tasks `["a"]`.
ValueError `["a"]`. Correct.

Input: `{"a": ["b"], "b": ["a"]}`.
`all_tasks` = `{"a", "b"}`.
`in_degree`: `a` depends on `b` -> 1. `b` depends on `a` -> 1.
`adj`: `b` -> `a`, `a` -> `b`.
Heap empty.
Result `[]`.
Cycle tasks `["a", "b"]`. Sorted. Correct.

Input: `{"a": ["b"], "b": ["a"], "c": ["a"]}`.
`all_tasks` = `{"a", "b", "c"}`.
`in_degree`:
`a`: depends on `b` -> 1.
`b`: depends on `a` -> 1.
`c`: depends on `a` -> 1.
`adj`:
`b` -> `a`
`a` -> `b`
`a` -> `c`
Heap empty.
Result `[]`.
Cycle tasks `["a", "b", "c"]`. Correct.

Input: `{"a": ["b"], "b": [], "c": []}`.
`all_tasks` = `{"a", "b", "c"}`.
`in_degree`:
`a`: depends on `b` -> 1.
`b`: 0.
`c`: 0.
`adj`:
`b` -> `a`.
Heap: `["b", "c"]` (sorted order).
Pop `b`. Result `["b"]`.
`adj["b"]` is `["a"]`. `in_degree["a"]` becomes 0. Push `a`. Heap `["a", "c"]`.
Pop `a`. Result `["b", "a"]`.
Pop `c`. Result `["b", "a", "c"]`.
Wait, `c` was in heap.
Is `c` before `a`?
Heap state:
Initially: `b` (0), `c` (0).
Heap order: `b`, `c` (since 'b' < 'c' is False? 'b' > 'c'? 'b' is 98, 'c' is 99. 'b' < 'c').
Wait, 'a' < 'b' < 'c'.
So 'b' comes before 'c'.
Wait, 'a' is 97, 'b' is 98, 'c' is 99.
So heap order: `b`, `c`.
Pop `b`.
Push `a`.
Heap: `a`, `c`.
Pop `a`.
Pop `c`.
Result: `["b", "a", "c"]`.
Is this correct?
Dependencies: `a` needs `b`.
Order must have `b` before `a`.
`c` is independent.
Lexicographical tie-breaking:
Available: `b`, `c`.
Smallest is `b`.
Pick `b`.
Available: `a` (now free), `c`.
Smallest is `a`.
Pick `a`.
Available: `c`.
Pick `c`.
Order: `b, a, c`.
Wait, example 1: `{"b": ["a"], "a": [], "c": []}`.
Dependencies: `b` needs `a`.
Tasks: `a`, `b`, `c`.
In-degrees: `a`:0, `b`:1, `c`:0.
Heap: `a`, `c`.
Pop `a`. Result `a`.
Neighbors of `a`: `b`. In-degree `b` -> 0. Push `b`.
Heap: `b`, `c`.
Pop `b`. Result `b`.
Pop `c`. Result `c`.
Order `a, b, c`.
Matches example.

My trace for `{"a": ["b"], "b": [], "c": []}`:
`a` needs `b`.
In-degrees: `a`:1, `b`:0, `c`:0.
Heap: `b`, `c`.
Pop `b`. Result `b`.
Neighbors of `b`: `a`. In-degree `a` -> 0. Push `a`.
Heap: `a`, `c`.
Pop `a`. Result `a`.
Pop `c`. Result `c`.
Order `b, a, c`.
Is `b` < `c`? Yes.
Is `a` < `c`? Yes.
So `b, a, c` is correct.

Wait, check string comparison.
'a' < 'b' < 'c'.
In `{"a": ["b"], "b": [], "c": []}`:
Initially available: `b`, `c`.
`b` vs `c`. `b` is smaller.
So `b` is picked first.
Then `a` becomes available.
`a` vs `c`. `a` is smaller.
So `a` is picked second.
Then `c`.
Order: `b, a, c`.
Wait, if `a` was available initially, it would be picked first. But `a` is blocked by `b`.
So `b` must be picked.
Seems correct.

**Check constraints and types:**
Input `deps` keys are strings, values are lists of strings.
Return list of strings.
Raise ValueError with list of strings.

**One detail:**
"A task that appears only inside some list is a task too, with no dependencies."
My code handles this by adding elements of lists to `all_tasks`.
And `in_degree` is initialized to 0 for all.
If a task is only in a list (dependency), it has no key in `deps`?
Wait, if a task `x` is only in a list (dependency of `y`), it means `y` depends on `x`.
Does `x` have any dependencies?
If `x` is not a key in `deps`, it has no dependencies defined.
If `x` is a key in `deps`, it has dependencies defined.
My code iterates `deps.items()`. If `x` is not a key, it doesn't get processed in the loop for setting in-degrees of `x`.
Wait, `in_degree` initialization: `in_degree = {task: 0 for task in all_tasks}`.
Then loop `for task, dependencies in deps.items()`:
  `in_degree[task] += len(unique_deps)`.
If `x` is not a key, `in_degree[x]` remains 0.
This is correct. A task with no dependencies has in-degree 0.

**Wait, what if `deps` has a key `x` but `x` is not in `all_tasks`?**
Impossible, `all_tasks` collects keys.

**What if `deps` is empty?**
`all_tasks` empty.
Loop over `deps` doesn't run.
Heap empty.
Result empty.
Length check passes.
Returns `[]`. Correct.

**What if `deps` has `{"a": []}`?**
`all_tasks` = `{"a"}`.
`in_degree` = `{"a": 0}`.
Heap = `["a"]`.
Pop `a`. Result `["a"]`.
Returns `["a"]`. Correct.

**Complexity:**
$O(N \log N)$ or $O(N + E)$?
Heap operations: push/pop $N$ times. $O(N \log N)$.
Graph construction: $O(E)$ where $E$ is total number of dependency edges (sum of lengths of lists).
Total: $O(N \log N + E)$.
Given constraints aren't specified, but this is optimal for topological sort.

**Code refinement:**
Using `heapq` is good.
The logic for finding cycle tasks: `sorted([t for t in all_tasks if t not in result])`.
Since `result` is a list, checking membership is $O(N)$. Doing it for all tasks is $O(N^2)$.
Better to convert `result` to a set for $O(1)$ lookup.
`placed = set(result)`.
`cycle_tasks = sorted([t for t in all_tasks if t not in placed])`.

Let's double check the `adj` initialization.
`adj = {task: [] for task in all_tasks}`.
If `all_tasks` is large, this is fine.
However, `adj` is accessed as `adj[u]`.
If `u` is a task that was never a key in `deps` (only appeared in values), it is in `all_tasks` and thus in `adj`.
But wait, if `u` is only in values, it means it's a dependency for someone.
It might not have any outgoing edges (no one depends on it? No, if it's in values, someone depends on it).
Wait, `adj` stores outgoing edges.
If `u` is a dependency for `v` (i.e., `v` depends on `u`), then edge is `u -> v`.
So `adj[u]` should contain `v`.
In my code:
`for task, dependencies in deps.items():`
  `for dep in unique_deps:`
    `adj[dep].append(task)`
Here `dep` is `u`, `task` is `v`.
So `adj[u]` gets `v`.
This is correct.
But what if `dep` (u) is not in `deps` keys?
It is in `all_tasks`.
`adj` is initialized for all `all_tasks`.
So `adj[u]` exists.
Correct.

**Wait, what if `dep` is not in `all_tasks`?**
`all_tasks` collects all keys and all values.
So `dep` is always in `all_tasks`.
So `adj` will have the key.

**Potential issue:**
If `deps` is huge, creating `adj` dict with empty lists for all tasks might be memory heavy?
But we need to store the graph anyway.
Actually, we only need `adj` for tasks that have outgoing edges.
But since we iterate `all_tasks` to initialize heap, and we need `adj` for those tasks, it's fine.
Actually, we only need `adj` for tasks that are popped from heap.
But we don't know which ones those are until we run.
Initializing all is safe.

**Alternative approach for memory:**
Don't pre-initialize `adj` for all tasks.
Use `defaultdict(list)`.
But we need to ensure keys exist?
Actually, if `adj` is defaultdict, accessing `adj[u]` creates an empty list.
But we need to know if `u` has neighbors.
If `adj[u]` is empty, loop doesn't run.
So `defaultdict(list)` works.
But `adj` keys are tasks that are dependencies.
If a task has no dependencies (in-degree 0), it might still be a dependency for someone else?
No, if it has no dependencies, it's a source.
Wait, `adj` stores edges *from* dependency *to* dependent.
So if `u` is a dependency for `v`, `adj[u]` contains `v`.
If `u` is never a dependency for anyone, `adj[u]` is empty.
If `u` is never a dependency (never in any value list), it won't be in `adj` keys if using defaultdict?
Wait, `adj` is built by iterating `deps` values.
If `u` never appears in any value list, it won't be added to `adj` keys.
But `u` might be in `all_tasks` (if it's a key in `deps` with empty list, or just a key).
If `u` is in `all_tasks` but not in `adj` keys, `adj[u]` access with defaultdict creates empty list.
This is fine.
However, standard dict initialization is safer/clearer.
Given constraints usually imply reasonable size, dict is fine.

**One logic check:**
"A dependency listed twice counts once".
Example: `{"a": ["b", "b"]}`.
`unique_deps` = `{"b"}`.
`adj["b"].append("a")`.
`in_degree["a"]` increments by 1.
Correct.

**ValueError message:**
"raise ValueError with exactly one argument: the sorted list of the tasks that cannot be placed".
My code: `raise ValueError(cycle_tasks)`.
`cycle_tasks` is a list.
Correct.

**Imports:**
`import heapq`.

**Final Code Structure:**
```python
import heapq

def build_order(deps: dict[str, list[str]]) -> list[str]:
    # Collect all tasks
    all_tasks = set()
    for task in deps:
        all_tasks.add(task)
        for dep in deps[task]:
            all_tasks.add(dep)
    
    # If no tasks, return empty list
    if not all_tasks:
        return []

    # Initialize in-degree and adjacency list
    # in_degree[task] = number of dependencies
    # adj[dep] = list of tasks that depend on dep
    in_degree = {task: 0 for task in all_tasks}
    adj = {task: [] for task in all_tasks}
    
    for task, dependencies in deps.items():
        # Use set to handle duplicate dependencies in the list
        unique_deps = set(dependencies)
        for dep in unique_deps:
            adj[dep].append(task)
            in_degree[task] += 1
            
    # Priority queue for tasks with 0 in-degree
    heap = []
    for task in all_tasks:
        if in_degree[task] == 0:
            heapq.heappush(heap, task)
            
    result = []
    
    while heap:
        u = heapq.heappop(heap)
        result.append(u)
        
        # Process neighbors
        # Neighbors are tasks that depend on u
        # Since adj[u] contains tasks v such that u -> v
        for v in adj[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                heapq.heappush(heap, v)
                
    # Check for cycles
    if len(result) < len(all_tasks):
        # Identify tasks not in result
        placed = set(result)
        cycle_tasks = sorted([t for t in all_tasks if t not in placed])
        raise ValueError(cycle_tasks)
        
    return result
```

**Wait, `adj` initialization optimization:**
If `all_tasks` is very large, `adj = {task: [] for task in all_tasks}` iterates `all_tasks`.
But `adj` is only needed for tasks that are dependencies.
However, we iterate `adj[u]` where `u` is popped from heap.
`u` is a task.
If `u` is a task that has no dependencies (in-degree 0), it might still be a dependency for other tasks.
So `adj[u]` might be non-empty.
If `u` is a task that is not a dependency for anyone, `adj[u]` is empty.
Is it possible `u` is not in `adj` keys if we used defaultdict?
Yes.
But with explicit dict, `adj[u]` exists.
Is it possible `adj` initialization is too slow?
Iterating `all_tasks` is $O(N)$. It's fine.

**One detail about `adj` keys:**
If `all_tasks` contains a task `x` that is a key in `deps` but never appears in any dependency list (never a dependency for anyone), `adj[x]` will be `[]`.
This is correct.
If `x` appears in dependency lists, `adj[x]` will have entries.
Correct.

**Wait, what if `deps` has a key that is not in `all_tasks`?**
Impossible, `all_tasks` collects keys.
What if `deps` has a value that is not in `all_tasks`?
Impossible, `all_tasks` collects values.

**Wait, `adj` initialization:**
`adj = {task: [] for task in all_tasks}`
This creates a list object for every task.
If `all_tasks` is huge, this is memory.
But standard for graph problems.
Is there a case where `adj` access fails?
`for v in adj[u]:`
`u` comes from `heap`.
`heap` contains elements from `all_tasks`.
So `u` is in `all_tasks`.
`adj` has keys `all_tasks`.
So `adj[u]` is safe.

**Double check cycle detection logic:**
If there is a cycle, nodes in the cycle will never have in-degree 0.
Nodes depending on cycle nodes will also never have in-degree 0 (because the cycle node never gets processed to decrement their in-degree).
So they will never be pushed to heap.
So they will not be in `result`.
So `all_tasks - result` contains exactly the nodes involved in cycles or downstream of cycles.
Wait, "downstream" in terms of dependency?
If `A` depends on `B`, edge `B -> A`.
If `B` is in a cycle, `B` never processed.
`A`'s in-degree never decremented.
`A` never processed.
So `A` is in `cycle_tasks`.
Is `A` "depending on a cycle"? Yes.
Is `A` "on a cycle"? No.
But the requirement says: "tasks on a cycle and every task that depends on one of them directly or indirectly".
So `A` should be included.
My logic includes `A`.
Correct.

**What about tasks upstream of cycle?**
If `C` depends on `B` (cycle), `C` is downstream.
If `D` depends on `C`, `D` is downstream.
If `E` depends on `D`...
Wait, dependency direction: `task` depends on `dep`.
Edge `dep -> task`.
So `dep` is upstream (comes before). `task` is downstream (comes after).
Wait, in graph terms for topological sort:
Edges go from prerequisite to dependent.
So `dep -> task`.
If `B` is in cycle, it has incoming edge from `A` (part of cycle) and outgoing to `A`.
Also `B` might have outgoing edge to `C` (if `C` depends on `B`).
So `C` is downstream of `B`.
If `B` is stuck, `C` stays stuck.
So `C` is included.
What about `E` such that `B` depends on `E`?
Edge `E -> B`.
`E` has in-degree 0 (maybe).
`E` gets processed.
`E` is added to result.
`E` is NOT in `cycle_tasks`.
Is `E` "depending on a cycle"? No, `E` is a prerequisite for cycle.
Wait, "depends on" means `task` is in list of `E`?
No, `E` is in list of `B`?
If `B` depends on `E`, then `E` is in `deps["B"]`.
So `E` must come before `B`.
If `B` is in cycle, `B` never placed.
But `E` can be placed before `B`?
Wait, topological sort order: `E` comes before `B`.
But if `B` is never placed, can `E` be placed?
Yes, if `E` has no other dependencies.
But wait, if `B` is never placed, does that affect `E`?
No. `E` is a dependency *for* `B`.
`E`'s in-degree is determined by its own dependencies.
If `E` has no dependencies, it is placed.
But wait, if `E` is placed, it is in `result`.
If `B` is not placed, `B` is in `cycle_tasks`.
Is `E` in `cycle_tasks`?
`E` is in `result`, so `E` is not in `cycle_tasks`.
Is this correct?
The requirement: "tasks on a cycle and every task that depends on one of them".
`E` does not depend on `B`. `B` depends on `E`.
So `E` is not affected by the cycle in terms of ordering?
Well, `E` can be placed. But `B` cannot.
So the order is valid for `E`, but invalid for `B`.
So `E` should NOT be in the error list.
My logic: `E` is in `result` (if valid), so not in error list.
Correct.

**Wait, check the example:**
`{"a": ["b"], "b": ["a"], "c": ["a"], "d": []}`
Cycle `a-b`.
`c` depends on `a`.
`d` is independent.
`d` is placed.
`a`, `b`, `c` are not placed.
Error list `["a", "b", "c"]`.
Matches example.

**Another case:**
`{"a": ["b"], "b": ["c"], "c": ["a"]}`.
Cycle `a-b-c`.
All in cycle.
Error `["a", "b", "c"]`.
Correct.

**Another case:**
`{"a": ["b"], "b": ["c"], "c": ["d"], "d": ["c"]}`.
Cycle `c-d`.
`b` depends on `c` (downstream).
`a` depends on `b` (downstream).
`a`, `b` should be in error list.
`c`, `d` in cycle.
Total error `["a", "b", "c", "d"]`.
My logic:
In-degrees:
`a`: 1 (from `b`)
`b`: 1 (from `c`)
`c`: 2 (from `a`, `d`) -- Wait, `c` depends on `d`? No `c` depends on `d` in list?
Input: `{"a": ["b"], "b": ["c"], "c": ["d"], "d": ["c"]