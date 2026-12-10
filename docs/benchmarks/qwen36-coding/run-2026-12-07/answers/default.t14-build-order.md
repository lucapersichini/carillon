```python
def build_order(deps: dict[str, list[str]]) -> list[str]:
    """
    Build a topological ordering of tasks, breaking ties by lexicographic order.
    
    Args:
        deps: A dictionary where each key is a task and its value is a list of tasks it depends on.
    
    Returns:
        A list of tasks in valid topological order, with ties broken by lexicographic order.
    
    Raises:
        ValueError: If there is a cycle in the dependency graph, with the sorted list of
                    tasks involved in or depending on cycles.
    """
    # Collect all tasks (keys and tasks that appear only in dependency lists)
    all_tasks = set(deps.keys())
    for task, dependencies in deps.items():
        for dep in dependencies:
            all_tasks.add(dep)
    
    # Build adjacency list and in-degree count
    # For each task, we need to know which tasks depend on it (to update in-degrees)
    # and how many dependencies each task has.
    
    # Initialize in-degrees for all tasks
    in_degree = {task: 0 for task in all_tasks}
    
    # Build the graph: for each task, its dependencies are edges from dep -> task
    # So if task B depends on A, then A -> B in the dependency graph (A must come before B)
    # in_degree[B] += 1 for each dependency A of B
    
    # We also need to know, for each task, what tasks depend on it (to process when it's placed)
    dependents = {task: [] for task in all_tasks}
    
    for task, dependencies in deps.items():
        for dep in dependencies:
            # dep must come before task
            in_degree[task] += 1
            dependents[dep].append(task)
    
    # Use a min-heap (priority queue) to always pick the lexicographically smallest ready task
    import heapq
    
    # Initialize the heap with all tasks that have no dependencies (in_degree == 0)
    heap = []
    for task in all_tasks:
        if in_degree[task] == 0:
            heapq.heappush(heap, task)
    
    result = []
    
    while heap:
        # Get the lexicographically smallest task with no remaining dependencies
        task = heapq.heappop(heap)
        result.append(task)
        
        # For each task that depends on this task, decrease their in-degree
        for dependent in dependents[task]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                heapq.heappush(heap, dependent)
    
    # Check if all tasks were placed
    if len(result) != len(all_tasks):
        # There's a cycle. Find all tasks that couldn't be placed.
        # These are tasks with in_degree > 0, plus any task that depends on them.
        # Actually, the tasks that couldn't be placed are exactly those with in_degree > 0
        # after the algorithm completes, because if a task has in_degree > 0, it means
        # some of its dependencies were never placed (due to cycle).
        # But we need to include all tasks that depend on cyclic tasks directly or indirectly.
        # The tasks with in_degree > 0 are exactly the ones involved in or depending on cycles.
        unplaced = sorted([task for task in all_tasks if in_degree[task] > 0])
        raise ValueError(unplaced)
    
    return result
```