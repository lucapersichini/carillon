The user wants a Python function `build_order(deps: dict[str, list[str]]) -> list[str]` that performs a topological sort on a set of tasks with dependencies.

**Input:**
- `deps`: A dictionary where keys are task names (strings) and values are lists of task names (strings) representing dependencies.
- If a task is only in a dependency list but not a key, it has no dependencies.
- Dependencies are unique (duplicates in lists count once).

**Output:**
- A list of task names in a valid topological order.
- Tie-breaking rule: If multiple tasks are ready (dependencies satisfied), pick the one with the lexicographically smallest name.

**Error Handling:**
- If there is a cycle, raise `ValueError` with a specific argument: a sorted list of tasks involved in cycles or depending on them.

**Algorithm:**
1.  **Graph Construction**:
    - Identify all tasks. Tasks are keys in `deps` and any string appearing in the value lists.
    - Build an adjacency list or in-degree map.
    - Since we need to handle tasks that appear only in dependency lists, we must ensure they are added to the graph structure.

2.  **Topological Sort (Kahn's Algorithm)**:
    - Calculate in-degrees for all tasks.
    - Initialize a priority queue (min-heap) or a sorted list to store tasks with in-degree 0.
    - Since the tie-breaking rule requires picking the smallest name, a min-heap is appropriate.
    - While the heap is not empty:
        - Pop the smallest task `u`.
        - Add `u` to the result list.
        - For each neighbor `v` of `u` (tasks that depend on `u`):
            - Decrement in-degree of `v`.
            - If in-degree becomes 0, push `v` to the heap.
    - If the result list length is less than the total number of tasks, a cycle exists.

3.  **Cycle Detection and Error Message**:
    - If a cycle exists, we need to identify the specific tasks to include in the error message.
    - The requirement says: "the sorted list of the tasks that cannot be placed, i.e. the tasks on a cycle and every task that depends on one of them directly or indirectly."
    - This means we need to find all nodes that are part of a cycle or reachable from a cycle.
    - Actually, in a directed graph, if a node is part of a cycle or can reach a cycle (wait, no, if a node depends on a cycle, it can never be placed).
    - Let's re-read carefully: "tasks that cannot be placed".
    - In Kahn's algorithm, tasks that are never added to the result list are the ones involved in cycles or depending on them.
    - So, if `len(result) < total_tasks`, we identify the missing tasks.
    - The missing tasks are exactly those that were never added to the result list.
    - We need to return these missing tasks sorted.

**Refining the Graph Construction:**
- `deps` maps `task -> [dependencies]`.
- This is a reverse adjacency list compared to standard graph traversal (usually `adj[u]` contains `v` if `u -> v`). Here, `deps[u]` contains `v` means `v` must come before `u` (edge `v -> u`).
- Let's build the forward graph (dependencies -> dependent tasks) to easily decrement in-degrees.
- Let `adj` be a dictionary mapping `task -> list of tasks that depend on it`.
- Let `in_degree` be a dictionary mapping `task -> count of dependencies`.

**Steps:**
1.  Collect all task names.
    - Iterate over keys of `deps`.
    - Iterate over values (lists) of `deps`.
    - Store in a set `all_tasks`.
2.  Initialize `in_degree` for all tasks to 0.
3.  Initialize `adj` (forward edges) for all tasks to empty lists.
4.  Iterate over `deps`:
    - For each `task` in `deps`:
        - For each `dep` in `deps[task]`:
            - Increment `in_degree[task]`.
            - Add edge `dep -> task` in `adj`. (i.e., `adj[dep].append(task)`).
            - Note: `dep` might not be a key in `deps`, but it is in `all_tasks`. We need to ensure `adj` handles keys that might not be in `deps` initially, or just initialize `adj` for all tasks found.
5.  Initialize a min-heap `pq` with all tasks having `in_degree` 0.
6.  Initialize `result` list.
7.  While `pq` is not empty:
    - Pop `u` (smallest string).
    - Append `u` to `result`.
    - For each `v` in `adj[u]`:
        - Decrement `in_degree[v]`.
        - If `in_degree[v] == 0`, push `v` to `pq`.
8.  Check if `len(result) == len(all_tasks)`.
    - If yes, return `result`.
    - If no, find tasks not in `result`.
    - Sort them.
    - Raise `ValueError` with that list.

**Edge Cases:**
- Empty input `{}`: `all_tasks` is empty, loop doesn't run, returns `[]`. Correct.
- Task with no dependencies listed in keys but appears in values: Handled by `all_tasks` set.
- Task with no dependencies listed in keys and not in values: Not in graph, ignored.
- Self-loop: `a` depends on `a`. `in_degree[a]` becomes 1. Never added to heap. Correct.
- Cycle: `a`->`b`, `b`->`a`. Both have in-degree 1. Neither added to heap. Correct.
- Task depending on cycle: `c` depends on `a` (where `a` is in cycle). `in_degree[c]` starts at 1 (from `a`). `a` never processed, so `c`'s in-degree never drops to 0. `c` not added. Correct.

**Data Structures Details:**
- `all_tasks`: Set of strings.
- `in_degree`: Dict[str, int].
- `adj`: Dict[str, list[str]].
- `heapq` module for priority queue.

**Implementation Details:**
- Input `deps` is `dict[str, list[str]]`.
- Need to handle potential duplicates in dependency lists? "A dependency listed twice counts once."
  - When building `adj` and `in_degree`, we should be careful not to double count.
  - Using a set for neighbors or checking before adding?
  - Actually, if `deps` has duplicates, say `{"a": ["b", "b"]}`, `in_degree["a"]` would increment twice if we just iterate.
  - The problem statement says "A dependency listed twice counts once". This implies the input might have duplicates, or we should treat the set of dependencies as unique.
  - It's safer to convert the dependency list to a set or unique list before processing.

**Refining Step 4 (Building Graph):**
- `all_tasks` set.
- `in_degree` dict.
- `adj` dict.
- Iterate `task, dependencies` in `deps.items()`.
- `unique_deps = set(dependencies)`.
- `all_tasks.update(unique_deps)`.
- `all_tasks.add(task)`.
- `in_degree[task] = len(unique_deps)`.
- For `dep` in `unique_deps`:
    - `adj.setdefault(dep, []).append(task)`.
    - Note: `dep` might not be in `deps` keys, but it's in `all_tasks`. `adj` needs to handle it. `setdefault` works.
    - Wait, if `dep` is not in `deps`, it has no dependencies, so `in_degree` for `dep` should be 0.
    - We need to initialize `in_degree` for all tasks in `all_tasks` to 0 first? Or just handle it.
    - Better: Initialize `in_degree` for all tasks in `all_tasks` to 0. Then iterate `deps` to increment.

**Revised Algorithm:**
1.  `all_tasks` = set()
2.  `in_degree` = {}
3.  `adj` = {}
4.  For `task` in `deps`:
    - `all_tasks.add(task)`
    - `deps[task]` is a list. Convert to set to handle duplicates.
    - `unique_deps = set(deps[task])`
    - `all_tasks.update(unique_deps)`
    - `in_degree[task] = len(unique_deps)`
    - For `dep` in `unique_deps`:
        - `adj.setdefault(dep, []).append(task)`
5.  Initialize `in_degree` for tasks that are only in dependency lists (not keys) to 0.
    - Actually, `in_degree` dict might not have entries for these tasks yet.
    - We can iterate `all_tasks` and ensure `in_degree` has 0.
    - Or just: `in_degree` initialized with 0 for all tasks in `all_tasks`.
    - Wait, if a task is in `deps` keys, we set its degree. If it's not, it stays 0.
    - So:
        - `in_degree` = {t: 0 for t in all_tasks}
        - Iterate `deps` again? Or do it in one pass?
        - Let's do it cleanly.
        - `in_degree` = {}
        - `adj` = {}
        - `all_tasks` = set()
        - For `task`, `deps_list` in `deps.items()`:
            - `all_tasks.add(task)`
            - `unique_deps = set(deps_list)`
            - `all_tasks.update(unique_deps)`
            - `in_degree[task] = len(unique_deps)`
            - For `dep` in `unique_deps`:
                - `adj.setdefault(dep, []).append(task)`
        - For `t` in `all_tasks`:
            - if `t` not in `in_degree`:
                - `in_degree[t] = 0`
6.  Heap initialization:
    - `pq = []`
    - For `t` in `all_tasks`:
        - if `in_degree[t] == 0`:
            - `heapq.heappush(pq, t)`
7.  Processing:
    - `result = []`
    - While `pq`:
        - `u = heapq.heappop(pq)`
        - `result.append(u)`
        - For `v` in `adj.get(u, [])`:
            - `in_degree[v] -= 1`
            - if `in_degree[v] == 0`:
                - `heapq.heappush(pq, v)`
8.  Check result:
    - If `len(result) != len(all_tasks)`:
        - `missing = sorted([t for t in all_tasks if t not in result])`
        - `raise ValueError(missing)`
    - Else:
        - return `result`

**Wait, checking `t not in result`**:
- `result` is a list. Checking membership is O(N).
- Better to track visited or just compare lengths?
- If length matches, it's fine.
- If length doesn't match, we need the missing tasks.
- Since `all_tasks` is a set, and `result` is a list, we can compute `missing = sorted(list(all_tasks - set(result)))`.
- Wait, `all_tasks` contains all tasks. `result` contains processed tasks.
- If cycle exists, `result` will be a subset.
- `all_tasks - set(result)` gives the tasks that were never popped from the heap.
- These are exactly the tasks involved in cycles or depending on them.
- Sort this list and raise ValueError.

**Complexity:**
- Building graph: O(V + E) where V is number of tasks, E is number of dependency edges.
- Heap operations: Each task pushed/popped once. O(V log V).
- Edge processing: Each edge processed once. O(E).
- Total: O(V log V + E).
- Constraints: Not specified, but standard topological sort is efficient enough.

**Example 1:**
`{"b": ["a"], "a": [], "c": []}`
- Tasks: a, b, c.
- `in_degree`: a:0, b:1, c:0.
- `adj`: a -> [b].
- Heap: [a, c] (sorted: a, c).
- Pop a. Result: [a]. Neighbors of a: b. `in_degree[b]` becomes 0. Push b. Heap: [b, c].
- Pop b (b < c). Result: [a, b]. Neighbors of b: []. Heap: [c].
- Pop c. Result: [a, b, c].
- Return [a, b, c].
- Wait, example output says `["a", "b", "c"]`.
- My trace: Heap had [a, c]. Pop a. Push b. Heap has [b, c]. b < c? 'b' < 'c' is True. So pop b. Then c.
- Result: a, b, c. Correct.

**Example 2:**
`{"z": [], "a": ["z"]}`
- Tasks: z, a.
- `in_degree`: z:0, a:1.
- `adj`: z -> [a].
- Heap: [z].
- Pop z. Result: [z]. Neighbors of z: a. `in_degree[a]` becomes 0. Push a. Heap: [a].
- Pop a. Result: [z, a].
- Return [z, a]. Correct.

**Example 3:**
`{"a": ["b"], "b": ["a"], "c": ["a"], "d": []}`
- Tasks: a, b, c, d.
- `in_degree`: a:1 (from b), b:1 (from a), c:1 (from a), d:0.
- `adj`: b->a, a->b, a->c.
- Heap: [d].
- Pop d. Result: [d]. Neighbors of d: [].
- Heap empty.
- Result length 1 != 4.
- Missing tasks: {a, b, c, d} - {d} = {a, b, c}.
- Sorted missing: [a, b, c].
- Raise ValueError([a, b, c]).
- Wait, example says `ValueError(["a", "b", "c"])`.
- My trace matches. Note that `c` depends on `a`, which is in a cycle. So `c` is also "stuck".

**Corner Case: Duplicates in dependency list**
`{"a": ["b", "b"]}`
- `unique_deps` = {"b"}.
- `in_degree["a"]` = 1.
- `adj["b"]` = ["a"].
- Works correctly.

**Corner Case: Task appearing only in values**
`{"a": ["b"]}`
- `deps` keys: "a".
- Values: "b".
- `all_tasks` = {"a", "b"}.
- `in_degree` init: a:1, b:0.
- `adj`: b -> [a].
- Heap: [b].
- Pop b. Result [b]. `in_degree[a]` -> 0. Push a.
- Pop a. Result [b, a].
- Correct.

**Corner Case: Empty dict**
`{}`
- `all_tasks` empty.
- Heap empty.
- Result empty.
- Return []. Correct.

**Corner Case: Self dependency**
`{"a": ["a"]}`
- `all_tasks` = {"a"}.
- `in_degree` = {"a": 1}.
- Heap empty.
- Result empty.
- Missing ["a"].
- Raise ValueError(["a"]). Correct.

**Corner Case: Multiple cycles**
`{"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}`
- Tasks: a, b, c, d.
- `in_degree`: a:1, b:1, c:1, d:1.
- Heap empty.
- Result empty.
- Missing [a, b, c, d].
- Raise ValueError([a, b, c, d]). Correct.

**Corner Case: Task depending on missing task**
`{"a": ["b"]}` where "b" is not in keys and not in any other value list?
Wait, if "b" is not in keys, it's a task with no dependencies.
If "b" is not in any value list, it's an isolated task.
If `deps` = `{"a": ["b"]}`, "b" is in value list.
If `deps` = `{"a": []}`, "b" is not in graph.
If `deps` = `{}`, no tasks.

What if `deps` = `{"a": ["b"]}` and "b" is not a key?
Handled correctly (b has in-degree 0).

What if `deps` = `{"a": ["b"]}` and "b" is a key with dependency on "a"?
Cycle. Handled.

**Implementation details:**
- Import `heapq`.
- Function signature `def build_order(deps: dict[str, list[str]]) -> list[str]:`.
- Type hints are good.

**Code Structure:**
```python
import heapq

def build_order(deps: dict[str, list[str]]) -> list[str]:
    # 1. Identify all tasks and build graph
    all_tasks = set()
    in_degree = {}
    adj = {} # adj[u] contains list of v such that u -> v (u is dependency of v)
    
    # First pass: collect tasks and build adjacency
    for task, dependencies in deps.items():
        all_tasks.add(task)
        # Handle duplicates in dependencies list
        unique_deps = set(dependencies)
        all_tasks.update(unique_deps)
        
        # Initialize in_degree for task if not present (though it should be present as key)
        if task not in in_degree:
            in_degree[task] = 0
        
        # Count dependencies
        in_degree[task] = len(unique_deps)
        
        # Build forward edges
        for dep in unique_deps:
            if dep not in adj:
                adj[dep] = []
            adj[dep].append(task)
            
    # Initialize in_degree for tasks that are only in dependency lists (not keys)
    for task in all_tasks:
        if task not in in_degree:
            in_degree[task] = 0
            
    # 2. Initialize priority queue with tasks having 0 in-degree
    pq = []
    for task in all_tasks:
        if in_degree[task] == 0:
            heapq.heappush(pq, task)
            
    # 3. Process
    result = []
    while pq:
        u = heapq.heappop(pq)
        result.append(u)
        
        if u in adj:
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    heapq.heappush(pq, v)
                    
    # 4. Check for cycles
    if len(result) != len(all_tasks):
        # Find tasks that were not processed
        # These are tasks in all_tasks but not in result
        # Since result is a list, converting to set for O(1) lookup or just set difference
        processed_set = set(result)
        missing_tasks = sorted(list(all_tasks - processed_set))
        raise ValueError(missing_tasks)
        
    return result
```

**Refining Logic for `in_degree` initialization:**
In the loop `for task, dependencies in deps.items()`:
- `task` is a key.
- `in_degree[task]` is set to `len(unique_deps)`.
- If `task` was already in `in_degree` (impossible since keys are unique), it would overwrite.
- But what if a task appears as a dependency for multiple tasks?
  - e.g. `a` depends on `c`, `b` depends on `c`.
  - `deps` = `{"a": ["c"], "b": ["c"]}`.
  - Loop 1: `task`="a". `unique_deps`={"c"}. `in_degree["a"]` = 1. `adj["c"]` appends "a".
  - Loop 2: `task`="b". `unique_deps`={"c"}. `in_degree["b"]` = 1. `adj["c"]` appends "b".
  - `all_tasks` has "a", "b", "c".
  - `in_degree` has "a": 1, "b": 1.
  - After loop, `in_degree` check: "c" is in `all_tasks` but not in `in_degree`. Set `in_degree["c"]` = 0.
  - Correct.

**Refining Logic for `adj` initialization:**
- `adj` is a dict.
- `adj.setdefault(dep, []).append(task)` is cleaner.

**Refining Logic for `all_tasks` collection:**
- `all_tasks` needs to contain every task.
- Keys of `deps` are tasks.
- Values of `deps` are tasks.
- My code does `all_tasks.add(task)` and `all_tasks.update(unique_deps)`. This covers both.

**Refining Logic for `in_degree` initialization for non-key tasks:**
- The loop `for task in all_tasks: if task not in in_degree: in_degree[task] = 0` handles tasks that are only dependencies (leaves in dependency graph, roots in execution graph).
- Wait, "leaves in dependency graph" means they have no dependencies?
- If `a` depends on `b`, `b` is a dependency. `b` might not be a key in `deps`.
- `b` has no dependencies listed in `deps` (since it's not a key). So `in_degree` should be 0.
- My code sets it to 0. Correct.

**Refining Logic for Cycle Detection:**
- If `len(result) < len(all_tasks)`, there is a cycle.
- The tasks not in `result` are exactly those that couldn't be placed.
- Is it possible for a task to be in `result` but still be part of a cycle?
- No, because to be added to `result`, it must be popped from `pq`, which requires `in_degree` to be 0.
- In a cycle, nodes have `in_degree` >= 1 (specifically, at least 1 incoming edge from within the cycle).
- Unless the cycle is broken by external nodes? No, in-degree counts incoming edges.
- If a node is in a cycle, it has at least one incoming edge from another node in the cycle.
- That node also has an incoming edge, etc.
- None of them will ever reach in-degree 0 unless the cycle is broken, which it isn't.
- So nodes in cycles (and nodes depending on them) will never reach in-degree 0.
- Thus, they will never be added to `result`.
- So `all_tasks - set(result)` is correct.

**One detail:**
"A dependency listed twice counts once."
My code uses `set(dependencies)` to handle this.

**Another detail:**
"Return a list with every task exactly once".
My code does this.

**Another detail:**
"smallest name by ordinary string comparison".
`heapq` uses standard comparison, which for strings is lexicographical. Correct.

**Another detail:**
"raise ValueError with exactly one argument: the sorted list".
`raise ValueError(missing_tasks)` where `missing_tasks` is a list. Correct.

**Potential Issue:**
What if `deps` contains a task name that is not a string? Type hint says `str`, assume valid input.
What if `deps` values are not lists? Type hint says `list[str]`.

**Optimization:**
- `all_tasks` set construction.
- `in_degree` dict.
- `adj` dict.
- Heap.
- Everything seems optimal.

**Checking imports:**
`import heapq` is standard library.

**Checking function signature:**
`def build_order(deps: dict[str, list[str]]) -> list[str]:`
Matches request.

**Checking return type:**
`list[str]`.

**Checking error type:**
`ValueError`.

**Checking error argument:**
Sorted list of tasks.

**Let's double check the cycle detection logic with an example.**
`deps = {"a": ["b"], "b": ["a"]}`
- `all_tasks` = {a, b}
- `in_degree` = {a: 1, b: 1}
- `adj` = {b: [a], a: [b]}
- `pq` = [] (no 0 in-degree)
- Loop doesn't run.
- `result` = []
- `len(result)` (0) != `len(all_tasks)` (2).
- `processed_set` = {}
- `missing_tasks` = sorted([a, b]) = [a, b].
- Raise ValueError([a, b]).
- Wait, example output for cycle `a`->`b`, `b`->`a` with `c` depending on `a` was `["a", "b", "c"]`.
- My logic: `c` depends on `a`. `in_degree[c]` = 1. `adj[a]` has `c`.
- `a` and `b` never processed. `c` never processed because `a` never processed.
- `missing_tasks` = {a, b, c}. Sorted [a, b, c].
- Correct.

**Wait, what if `c` depends on `a`, but `a` is not in a cycle?**
`deps = {"a": [], "c": ["a"]}`
- `all_tasks` = {a, c}
- `in_degree` = {a: 0, c: 1}
- `adj` = {a: [c]}
- `pq` = [a]
- Pop a. `result` = [a].
- Decrement `in_degree[c]` to 0. Push c.
- Pop c. `result` = [a, c].
- Length matches. Return [a, c].
- Correct.

**What if `c` depends on `a`, and `a` depends on `b`, `b` depends on `a`?**
`deps = {"a": ["b"], "b": ["a"], "c": ["a"]}`
- `all_tasks` = {a, b, c}
- `in_degree` = {a: 1, b: 1, c: 1}
- `adj` = {b: [a], a: [b, c]}
- `pq` = []
- `result` = []
- Missing = {a, b, c}. Sorted [a, b, c].
- Correct.

**What if `c` depends on `b` (which is in cycle), but `c` is not directly connected to cycle nodes in `adj`?**
Wait, `c` depends on `b`. `b` is in cycle.
`deps = {"a": ["b"], "b": ["a"], "c": ["b"]}`
- `all_tasks` = {a, b, c}
- `in_degree` = {a: 1, b: 1, c: 1}
- `adj` = {b: [a, c], a: [b]}
- `pq` = []
- `result` = []
- Missing = {a, b, c}.
- Correct.

**What if `c` depends on `d`, and `d` is not in cycle, but `d` depends on `a` (cycle)?**
`deps = {"a": ["b"], "b": ["a"], "d": ["a"], "c": ["d"]}`
- `all_tasks` = {a, b, c, d}
- `in_degree` = {a: 1, b: 1, d: 1, c: 1}
- `adj` = {b: [a], a: [b, d], d: [c]}
- `pq` = []
- `result` = []
- Missing = {a, b, c, d}.
- Correct.

**Wait, is it possible for a task to be "ready" but not picked?**
No, heap picks smallest.
Is it possible for a task to be ready but not added to result?
Only if it's never reached in-degree 0.
Which happens if it depends on a cycle.

**One edge case:**
Task names are strings. Comparison is standard.
`"10"` vs `"2"`. `"10" < "2"` is True.
Python string comparison is lexicographical.
The problem says "smallest name by ordinary string comparison".
So `"10"` comes before `"2"`.
`heapq` does this.

**Code refinement:**
The logic `if task not in in_degree: in_degree[task] = 0` is slightly redundant if we initialize `in_degree` properly, but safe.
Actually, if a task is a key in `deps`, it is added to `in_degree` in the loop.
If a task is NOT a key in `deps` (only appears in values), it is NOT added to `in_degree` in the loop.
So the second loop is necessary.

Wait, inside the loop:
`in_degree[task] = len(unique_deps)`
This sets the degree for keys.
For non-keys, `in_degree` entry is missing.
So the check `if task not in in_degree` is correct.

However, `all_tasks` is built before the second loop.
Wait, `all_tasks` is built inside the first loop.
So `all_tasks` is fully populated after the first loop finishes.
Then the second loop iterates `all_tasks`.
This is correct.

**Wait, `adj` initialization:**
`adj.setdefault(dep, []).append(task)`
If `dep` is not in `adj`, it creates a list.
If `dep` is in `adj`, it appends.
This is correct.

**Wait, `in_degree` update:**
`in_degree[v] -= 1`
This assumes `v` is in `in_degree`.
`v` comes from `adj[u]`.
`adj[u]` contains tasks that depend on `u`.
These tasks `v` must be keys in `deps` (since they have dependencies).
Wait, if `v` is a key in `deps`, it was added to `in_degree` in the first loop.
So `v` is guaranteed to be in `in_degree`.
What if `v` is not a key?
If `v` is not a key, it has no dependencies.
But if `v` is in `adj[u]`, it means `u` is a dependency of `v`.
So `v` has a dependency.
So `v` MUST be a key in `deps`.
Exception: If `deps` has `v` as a key with empty list?
If `v` is a key, it's in `in_degree`.
If `v` is not a key, it cannot have dependencies.
So `v` cannot be in `adj[u]` if `v` is not a key.
Wait, `adj` is built from `deps`.
`deps` maps `task` -> `dependencies`.
We iterate `task` (key) and `dep` (value).
We add edge `dep -> task`.
So `task` is the destination. `task` is a key.
So `v` (destination) is always a key in `deps`.
So `v` is always in `in_degree`.
Safe.

**Wait, what if `deps` has a key `v` but `v` is not in `all_tasks`?**
Impossible, `all_tasks` adds all keys.

**Wait, what if `deps` has a key `v` but `v` is not in `in_degree`?**
Impossible, `in_degree` is populated for all keys.

**Wait, what if `deps` has a key `v` but `v` is not in `adj`?**
`adj` stores outgoing edges. `v` might not have outgoing edges (no one depends on `v`).
But `in_degree[v]` exists.
When we process `u` (predecessor of `v`), we look at `adj[u]`.
If `v` is in `adj[u]`, we decrement `in_degree[v]`.
This is safe.

**One logic check:**
`in_degree` initialization.
If `deps` = `{"a": []}`.
Loop: `task`="a", `deps`=[]. `unique_deps`={}.
`all_tasks`={"a"}.
`in_degree`["a"] = 0.
`adj` empty.
Second loop: `task`="a". `in_degree` has "a". No change.
`pq` push "a".
Pop "a". Result ["a"].
Correct.

If `deps` = `{"a": ["b"]}`.
Loop: `task`="a", `deps`=["b"]. `unique_deps`={"b"}.
`all_tasks`={"a", "b"}.
`in_degree`["a"] = 1.
`adj`["b"] = ["a"].
Second loop:
`task`="a": in `in_degree`.
`task`="b": NOT in `in_degree`. Set `in_degree`["b"] = 0.
`pq` push "b".
Pop "b". Result ["b"].
`adj`["b"] has "a". `in_degree`["a"] becomes 0. Push "a".
Pop "a". Result ["b", "a"].
Correct.

**Wait, `adj` key `b`**:
`b` was not a key in `deps`.
`adj` is a dict. `adj["b"]` exists.
When processing `b`, we access `adj["b"]`.
It works.

**Wait, `adj` initialization:**
`adj` is initialized as `{}`.
`adj.setdefault(dep, []).append(task)`
If `dep` is "b", `adj["b"]` becomes `["a"]`.
Later, when popping "b", we check `if u in adj`.
"b" is in `adj`.
We iterate `adj["b"]` -> ["a"].
Decrement `in_degree["a"]`.
Correct.

**Wait, `if u in adj` check:**
If `u` is not in `adj` (no outgoing edges), loop doesn't run.
Correct.

**Wait, `in_degree` update:**
`in_degree[v] -= 1`.
`v` is "a". `in_degree`["a"] was 1. Becomes 0.
Push "a".
Correct.

**Wait, duplicate dependencies handling:**
`deps` = `{"a": ["b", "b"]}`.
`unique_deps` = {"b"}.
`in_degree`["a"] = 1.
`adj`["b"] = ["a"].
Correct.

**Wait, duplicate tasks in `all_tasks`?**
Set handles it.

**Wait, `all_tasks` order?**
Set is unordered, but we iterate it to build `pq`.
Order of pushing to `pq` doesn't matter, `heapq` sorts.

**Wait, `all_tasks` iteration order for `pq` initialization:**
Doesn't matter.

**Wait, `all_tasks` iteration order for `in_degree` initialization:**
Doesn't matter.

**Wait, `all_tasks` iteration order for `missing_tasks` calculation:**
We sort the result list, so order doesn't matter.

