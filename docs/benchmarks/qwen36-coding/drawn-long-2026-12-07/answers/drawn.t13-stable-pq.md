The user wants a Python class `StablePQ` implementing a min-priority queue with the following characteristics:
1.  **Items**: Hashable, but not necessarily comparable to each other (e.g., mixed types).
2.  **Priorities**: Numbers.
3.  **Stable Ties**: Items with the same priority are ordered by the time their priority was last set (FIFO for same priority).
4.  **Operations**:
    *   `__init__()`: Empty queue.
    *   `push(item, priority)`: Add item. Raises `ValueError` if item exists.
    *   `pop()`: Remove and return `(item, priority)` of the min element. Raises `IndexError` if empty.
    *   `peek()`: Return `(item, priority)` without removing. Raises `IndexError` if empty.
    *   `update(item, priority)`: Change priority. Raises `KeyError` if missing. If priority unchanged, no change. If changed, timestamp updates (item goes to end of current priority bucket).
    *   `remove(item)`: Remove item, return priority. Raises `KeyError` if missing.
    *   `priority(item)`: Get priority. Raises `KeyError` if missing.
    *   `__len__()`: Size.
    *   `__contains__(item)`: Membership test.

**Constraints**:
*   Standard library only.
*   No example usage, tests, or printing.
*   One code block.

**Data Structure Design**:
To support efficient operations, especially `pop` (min), `update` (change priority), and `remove`, and stable ordering, a simple list or heap might not be sufficient on its own, or might require lazy deletion/complexity.

Let's look at the requirements:
*   `pop`: needs O(log N) or O(1) access to min.
*   `update`: needs to find item, remove it, and re-insert with new priority.
*   `remove`: needs to find item and remove it.
*   `priority`: needs to find item.
*   `push`: add.
*   `__contains__`: check existence.

Since items are hashable, we can use a dictionary (`dict`) to map `item` -> `priority` and `item` -> `timestamp` (or insertion time).
However, to efficiently find the minimum priority item among potentially many items, a heap is the standard choice. But standard heaps in Python (`heapq`) don't support arbitrary removal or priority updates efficiently (they are designed for immutable priorities or lazy deletion).

Wait, the requirement says "stable ties". This implies an ordering.
If we use a heap, we store `(priority, timestamp, item)` tuples.
*   `push`: append to heap, update dict. O(log N).
*   `pop`: pop from heap. But wait, `pop` needs to return the *current* state. If we use lazy deletion (marking items as removed in the dict), `pop` might return stale entries.
    *   However, `update` and `remove` need to be efficient. With lazy deletion, `remove` just updates the dict to mark it deleted, but the heap still contains the old entry. `pop` would have to skip deleted entries.
    *   But `update` changes the priority. If we just update the dict, the heap still has the old entry. We would need to add a new entry to the heap with the new priority.
    *   So, `update` becomes: update dict (new priority, new timestamp), push new tuple to heap.
    *   `remove`: update dict (mark deleted or remove key), push a "tombstone" or just rely on checking dict in `pop`?
    *   Actually, `remove` needs to return the priority. If we just remove from dict, we lose the info unless we stored it.
    *   But wait, `pop` needs to return the item and its *current* priority. If we use lazy deletion, the heap might contain an old priority for an item that was updated. We must ignore that.

Let's refine the "Lazy Deletion" approach with a Heap.
State:
1.  `heap`: list of `(priority, timestamp, item)`.
2.  `items`: dict mapping `item` -> `(priority, timestamp, is_active)`. Or just `is_active` flag?
    *   Actually, if we store `(priority, timestamp, item)` in the heap, we need to know if that specific entry is valid.
    *   When `update` happens, we change the priority and timestamp. The old entry in the heap is now stale.
    *   When `remove` happens, the item is gone. The old entry in the heap is stale.
    *   So, for each item, we need to track its *current* `(priority, timestamp)`.
    *   When `pop` retrieves `(p, t, item)` from heap, it checks if the item's current state matches `(p, t)`. If yes, it's valid. If no, it's stale, discard and pop next.

Let's check the constraints and operations again.
*   `push(item, priority)`:
    *   Check if item in `items`. If yes -> `ValueError`.
    *   Increment global counter for timestamp (or use `time.time()`).
    *   Store in `items`: `items[item] = (priority, timestamp)`.
    *   Push `(priority, timestamp, item)` to `heap`.
*   `pop()`:
    *   While heap not empty:
        *   Pop `(p, t, item)`.
        *   Check if `items` has `item` and `items[item] == (p, t)`.
        *   If match:
            *   Remove `item` from `items`.
            *   Return `(item, p)`.
        *   Else:
            *   Stale entry, continue loop.
    *   If heap empty -> `IndexError`.
*   `peek()`:
    *   Similar to `pop`, but don't remove from heap or dict.
    *   Need to find the first valid top.
    *   Wait, peeking might require scanning the heap? No, peeking usually looks at the top. But the top might be stale.
    *   If we scan the heap to find a valid top, we might disturb the heap order if we pop and push back? No, we just peek.
    *   Actually, `peek` can just look at `heap[0]`. If it's stale, we have a problem. We can't peek at a stale item.
    *   However, with lazy deletion, the heap top might be stale. To peek correctly, we might need to clean the heap top until we find a valid one.
    *   But `peek` shouldn't modify state.
    *   Is it allowed to clean the heap during `peek`? Usually, peeking is read-only. But if the data structure is internal, maybe.
    *   Wait, if we clean the heap during `pop`, we are modifying the heap. `peek` shouldn't do that? Or maybe it's acceptable to clean it?
    *   Actually, if we don't clean it, `peek` might return a stale item.
    *   Alternative: Don't use lazy deletion. Use a structure that supports efficient updates and removals.
    *   A balanced BST or a specialized structure? Python doesn't have a built-in balanced BST with order statistics or efficient updates (like `SortedList` from `sortedcontainers`, but that's external).
    *   We must use standard library. `heapq` is the best bet, but it doesn't support removal of arbitrary elements.
    *   However, maybe the number of operations isn't huge, or O(N) is acceptable? The prompt doesn't specify complexity constraints, but usually, PQ implies efficiency.
    *   Let's check the operations again. `update` changes priority. `remove` deletes.
    *   If we use a simple list, `pop` is O(N) (scan for min), `update` is O(N) (find item, update, re-sort or find min), `remove` is O(N).
    *   If N is small, list is fine. If N is large, list is bad.
    *   But with `heapq`, we have O(log N) push/pop, but O(N) update/remove (since we can't find arbitrary items in heap efficiently without an index).
    *   We have an index (`items` dict).
    *   So, with `heapq` + dict:
        *   `push`: O(log N).
        *   `pop`: O(log N) amortized (due to lazy deletion).
        *   `update`: We need to remove the old entry from heap. We can't do that easily. So we add a new entry and mark old as invalid. O(log N).
        *   `remove`: Mark as invalid. O(1).
        *   `priority`: O(1).
        *   `len`: O(1) (size of dict).
        *   `in`: O(1).
    *   The only issue is `peek`. If `peek` must be O(1) or efficient, we need to handle stale tops.
    *   If `peek` cleans the heap, it's effectively doing `pop` work but without removing.
    *   Is there a way to avoid stale tops?
    *   Maybe we can store the item's *position* in the heap? No, `heapq` doesn't support that.
    *   Maybe we can use a different structure?
    *   Since items are not comparable, we can't sort a list of items directly. But we can sort based on `(priority, timestamp)`.
    *   If we keep a sorted list of `(priority, timestamp, item)`, insertion is O(N) (bisect), update is O(N) (find, remove, insert), pop is O(1) (pop first).
    *   Given Python's `bisect` module, a sorted list is a viable option if N isn't massive. But usually PQ implies O(log N).
    *   Let's stick to the heap with lazy deletion. It's the standard way to implement PQ with updates in Python using standard lib.
    *   Handling `peek` with lazy deletion:
        *   We can't easily peek without potentially cleaning.
        *   But maybe we can store the "current" valid entry at the top?
        *   Actually, if we use lazy deletion, the top of the heap might be a stale entry.
        *   To implement `peek`, we can look at `heap[0]`. If it's valid, return it. If not, we have a problem because we can't just look deeper without popping.
        *   However, we can peek by popping, checking, and pushing back? No, that changes order if we push back? Actually, if we pop a stale item, we discard it. We don't push it back. So the heap changes. Is that allowed for `peek`? Usually `peek` is read-only.
        *   But if the internal state is dirty, maybe it's acceptable?
        *   Let's look at the requirements again. "StablePQ".
        *   Maybe we don't need lazy deletion?
        *   If we use a list and re-sort?
        *   `push`: append, sort? O(N log N) or O(N) if insertion sort.
        *   `pop`: pop first. O(1).
        *   `update`: find item, update priority/timestamp, resort. O(N).
        *   `remove`: find item, remove, resort. O(N).
        *   This is simple and robust. With `heapq`, we rely on the heap property.
        *   Let's consider the "Stable" requirement carefully.
        *   Ties broken by timestamp.
        *   Timestamps are strictly increasing.
        *   So `(priority, timestamp)` is a unique key for an item's state at a specific moment.
        *   Actually, if we just store `(priority, timestamp, item)` in the heap, the heap property holds.
        *   The issue is consistency.
        *   Let's refine the lazy deletion approach.
        *   We need to handle `peek` correctly.
        *   If `peek` is allowed to modify the heap (by discarding stale items), it's easier. But strictly speaking, `peek` shouldn't change the queue state.
        *   However, discarding a stale item (which was already logically removed or updated) doesn't change the *logical* state of the queue (the set of valid items). It just cleans up the data structure.
        *   Let's assume `peek` can clean stale items.
        *   Wait, `peek` returns `(item, priority)`.
        *   If `heap[0]` is `(p_old, t_old, item)`, and `items[item]` has `(p_new, t_new)`, then `heap[0]` is invalid.
        *   We pop it. It's gone. The heap top is now something else.
        *   We repeat until we find a valid one.
        *   This modifies the heap list. Is that a side effect? Yes.
        *   Is it acceptable? In a standard library context, maybe not.
        *   Is there a way to peek without popping?
        *   We can't search the heap efficiently.
        *   Maybe we don't use lazy deletion?
        *   How to implement `update` and `remove` efficiently without lazy deletion?
        *   We need to find the item in the heap.
        *   We have a dict `items` mapping `item` -> index in heap?
        *   `heapq` doesn't support index tracking. We would have to implement a heap with index tracking (like a standard binary heap implementation with a `pos` array).
        *   That's a lot of code.
        *   Is there a simpler way?
        *   Maybe just use a list and `sort`?
        *   If the queue is small, it's fast. If large, it's slow.
        *   But the prompt doesn't specify performance constraints. "Write a Python class".
        *   Usually, for interview-style questions or general coding tasks, O(N) operations might be acceptable if N is small, but O(log N) is preferred.
        *   However, implementing a custom heap with index tracking is error-prone and verbose.
        *   Let's look at the constraints again. "Items are hashable".
        *   Maybe we can use the fact that priorities are numbers.
        *   But items are mixed types.
        *   Let's reconsider the `pop` logic with lazy deletion.
        *   If we implement `peek` by cleaning the heap, we are effectively performing a `pop` of invalid items.
        *   Does `pop` of invalid items count as changing the queue?
        *   No, because those items are not in the queue (logically). They are garbage.
        *   So, `peek` cleaning the heap is safe logically.
        *   Let's verify.
        *   Queue state = set of valid items.
        *   Heap state = set of valid items + garbage.
        *   `peek` removes garbage. Queue state remains same.
        *   This seems acceptable.

    *   Wait, `update` behavior: "If the new priority is equal to the current one, nothing changes at all".
    *   This is important. If we update with same priority, timestamp should *not* change?
    *   Prompt: "If the new priority is equal to the current one, nothing changes at all (the item keeps its place among its ties)."
    *   This implies we shouldn't push a new entry to the heap if priority is same.
    *   So `update` needs to check current priority.
    *   `items` dict stores current priority.

    *   `remove` behavior: "returns its priority".
    *   If we use lazy deletion, `remove` just marks item as removed (or deletes key from `items`).
    *   But we need to return the priority. So we must read it from `items` before deleting.

    *   `priority` behavior: returns current priority.
    *   Read from `items`.

    *   `len` behavior: number of items.
    *   `len(items)`.

    *   `__contains__`: `item in items`.

    *   `push`:
        *   Check `item` in `items`. If so, `ValueError`.
        *   Set timestamp.
        *   `items[item] = (priority, timestamp)`.
        *   `heapq.heappush(heap, (priority, timestamp, item))`.

    *   `pop`:
        *   Loop:
            *   Pop `(p, t, item)` from heap.
            *   Check if `items` has `item` and `items[item] == (p, t)`.
            *   Note: `items[item]` stores `(priority, timestamp)`.
            *   If match:
                *   Delete `item` from `items`.
                *   Return `(item, p)`.
            *   Else:
                *   Continue (stale).
        *   If heap empty -> `IndexError`.

    *   `peek`:
        *   We need to find the top valid item without removing it.
        *   Since `heap[0]` might be stale, we might need to clean.
        *   But `peek` shouldn't remove items from `items` (logically).
        *   It should only remove stale entries from `heap`.
        *   So:
            *   While heap:
                *   Peek `heap[0]` (without popping? `heapq` doesn't support peeking index 0 easily without popping, but `heap[0]` is valid list access).
                *   Let `(p, t, item) = heap[0]`.
                *   Check validity: `item` in `items` and `items[item] == (p, t)`.
                *   If valid:
                    *   Return `(item, p)`.
                *   If invalid:
                    *   Pop `heap[0]` (remove stale entry).
                    *   Continue loop.
            *   If heap empty -> `IndexError`.
        *   Wait, popping from `heap` list is O(1) if we just pop last? No, we need to pop the root (index 0).
        *   `heapq.heappop` pops index 0.
        *   So yes, we can use `heappop` to discard stale items.
        *   This modifies the heap, but logically it's just cleanup.

    *   `update`:
        *   Check `item` in `items`. If not, `KeyError`.
        *   Get current `(p_curr, t_curr)`.
        *   If `priority == p_curr`:
            *   Do nothing.
        *   Else:
            *   Increment timestamp.
            *   Update `items[item] = (priority, timestamp)`.
            *   Push `(priority, timestamp, item)` to heap.
            *   (Old entry remains in heap but will be ignored by pop/peek).

    *   `remove`:
        *   Check `item` in `items`. If not, `KeyError`.
        *   Get priority `p = items[item][0]`.
        *   Delete `item` from `items`.
        *   (Old entry remains in heap, will be ignored).
        *   Return `p`.

    *   `priority`:
        *   Check `item` in `items`. If not, `KeyError`.
        *   Return `items[item][0]`.

    *   `__len__`:
        *   Return `len(items)`.

    *   `__contains__`:
        *   Return `item in items`.

    *   **Timestamps**:
        *   We need strictly increasing timestamps to ensure stability.
        *   Can use a counter or `time.time()`. A counter is safer for deterministic behavior and distinctness.
        *   Global counter or instance counter.

    *   **Edge Cases**:
        *   Empty queue.
        *   Pushing duplicate.
        *   Updating non-existent.
        *   Removing non-existent.
        *   Popping empty.
        *   Updating with same priority.
        *   Mixed types (hashable check handled by dict).

    *   **Complexity**:
        *   `push`: O(log N).
        *   `pop`: O(log N) amortized (each item pushed once, popped once).
        *   `peek`: O(log N) worst case (might clean multiple stale items), but amortized O(log N) or O(1) if heap is clean.
        *   `update`: O(log N).
        *   `remove`: O(1) (dict delete). Note: heap still has stale entry, but that's fine.
        *   `priority`: O(1).
        *   `len`: O(1).
        *   `in`: O(1).

    *   **Wait, `remove` complexity**:
        *   We mark it removed in dict. O(1).
        *   The heap entry is left behind.
        *   This is fine.

    *   **Wait, `pop` complexity with lazy deletion**:
        *   In worst case, heap could be full of stale items.
        *   But total pushes = total items ever added.
        *   Each item added once per update.
        *   Total heap operations proportional to total updates.
        *   So amortized cost is fine.

    *   **Wait, `peek` implementation detail**:
        *   `heap[0]` access is O(1).
        *   Checking validity is O(1).
        *   If invalid, `heappop` is O(log N).
        *   We might do this multiple times.
        *   But each pop removes a stale item. Stale items are created by `update` or `remove`.
        *   So total work is bounded by total updates.

    *   **One detail**: `update` with same priority.
        *   Prompt: "If the new priority is equal to the current one, nothing changes at all".
        *   My logic: check `items[item][0] == priority`. If equal, return.
        *   Correct.

    *   **One detail**: `pop` returns `(item, priority)`.
        *   My logic: returns `(item, p)` where `p` is from heap entry.
        *   Since heap entry is validated against `items[item]`, `p` is correct.
        *   Correct.

    *   **One detail**: `remove` returns priority.
        *   My logic: reads from `items` before deleting.
        *   Correct.

    *   **One detail**: `priority` method.
        *   Returns current priority.
        *   Correct.

    *   **One detail**: `StablePQ()` creates empty.
        *   `self.heap = []`, `self.items = {}`, `self.counter = 0`.
        *   Correct.

    *   **Timestamps**:
        *   Need to handle distinctness.
        *   Counter works.
        *   Wait, if we use a counter, we need to make sure it's an instance variable or passed around.
        *   Just `self._timestamp = 0` or similar.
        *   Or just use `time.time()`?
        *   Counter is safer for "moment" logic (discrete steps).
        *   Actually, `time.time()` returns float, might have precision issues? Unlikely to collide.
        *   Counter is integer, strictly increasing. Better.

    *   **Refining `peek`**:
        *   Accessing `heap[0]` is safe if heap not empty.
        *   If empty, `IndexError`.
        *   If not empty, check top.
        *   If valid, return.
        *   If invalid, pop top and repeat.
        *   Wait, if we pop top in `peek`, we are modifying the heap.
        *   Is this allowed?
        *   Technically, `peek` is a read operation.
        *   However, the heap contains garbage. Cleaning garbage is maintenance.
        *   If I strictly cannot modify state, I would have to scan the heap? But scanning heap is O(N) and doesn't respect heap property (need to find min).
        *   Scanning heap for valid min is hard.
        *   So lazy deletion + cleaning in peek is the standard solution.
        *   But wait, if I pop a stale item in `peek`, I am removing it from the heap.
        *   Does `pop` from heap count as changing the queue?
        *   The queue is defined by `items` dict (logically).
        *   The heap is just a cache/index.
        *   Removing a stale item from the cache doesn't change the logical queue.
        *   So it should be fine.

    *   **Alternative**: Don't use lazy deletion.
        *   Use a list of items?
        *   But `pop` needs min.
        *   If we keep a sorted list of `(priority, timestamp, item)`.
        *   `push`: insert into sorted list. `bisect.insort`. O(N).
        *   `pop`: pop first element. O(1).
        *   `update`: find item (O(N)), remove it, update priority/timestamp, insert back. O(N).
        *   `remove`: find item (O(N)), remove. O(N).
        *   `priority`: find item (O(N)).
        *   `peek`: look at first element. O(1).
        *   This is simpler to implement and guarantees no stale data issues.
        *   Performance: O(N) for updates/removes.
        *   Given "standard library only", implementing a balanced tree is hard.
        *   `bisect` is standard.
        *   Is O(N) acceptable?
        *   Usually priority queues are expected to be faster.
        *   But maybe for this specific problem, it's fine.
        *   However, the heap solution is O(log N) for most ops.
        *   Let's stick to heap solution, it's more "professional".
        *   But I need to be careful with `peek`.
        *   Actually, if I implement `peek` by cleaning, it's fine.
        *   But wait, if `peek` cleans, it might remove an item that was just updated?
        *   No, if it was updated, the old entry is stale. The new entry is at a different position (or same if priority same, but timestamp changed).
        *   Wait, if priority same, timestamp changed -> new entry is "larger" (later).
        *   So old entry is "smaller" (earlier).
        *   If old entry is at top, and we peek, we see it's stale. We pop it.
        *   Then we see the new entry (or another valid one).
        *   This works.

    *   **One potential issue**: `update` with same priority.
        *   Prompt: "If the new priority is equal to the current one, nothing changes at all".
        *   So we don't push to heap.
        *   So no stale entries created.
        *   Good.

    *   **One potential issue**: `remove`.
        *   We delete from `items`.
        *   Heap still has `(p, t, item)`.
        *   Next `pop` or `peek` will encounter it.
        *   Check `items` -> key missing -> stale.
        *   Pop it.
        *   Works.

    *   **One potential issue**: `pop` returns `(item, priority)`.
        *   If we pop a valid entry, we return `p` from heap.
        *   Is `p` guaranteed to be the current priority?
        *   Yes, because we validated `items[item] == (p, t)`.
        *   So `p` matches current.

    *   **One potential issue**: `update` priority change.
        *   Old entry `(p_old, t_old, item)` stays in heap.
        *   New entry `(p_new, t_new, item)` pushed.
        *   If `p_new < p_old`, new entry might be above old entry in heap.
        *   If `p_new > p_old`, new entry might be below.
        *   When `pop` comes, it might encounter `p_old` entry first if it's at top?
        *   If `p_old` is at top, `pop` sees `(p_old, t_old, item)`.
        *   Checks `items[item]`. Current is `(p_new, t_new)`.
        *   Mismatch. Stale.
        *   Discards.
        *   Next pop gets `p_new` entry (or something else).
        *   Correct.

    *   **Timestamps**:
        *   Need a monotonically increasing value.
        *   `self._counter` starting at 0.
        *   Increment on every push or update.

    *   **Code Structure**:
        *   Class `StablePQ`.
        *   `__init__`.
        *   `push`.
        *   `pop`.
        *   `peek`.
        *   `update`.
        *   `remove`.
        *   `priority`.
        *   `__len__`.
        *   `__contains__`.
        *   Helper `_clean_heap`? Or inline in `pop`/`peek`.

    *   **Refining `peek` logic**:
        *   If heap is empty -> IndexError.
        *   Loop:
            *   Check `heap[0]`.
            *   `(p, t, item) = heap[0]`.
            *   Check validity.
            *   If valid: return `(item, p)`.
            *   If invalid: `heapq.heappop(heap)` (remove stale).
            *   If heap becomes empty during loop -> IndexError.
        *   Wait, if I pop inside `peek`, I am modifying the list.
        *   Is this strictly allowed?
        *   The prompt says "returns the same pair as pop() would, without removing it".
        *   It doesn't explicitly forbid internal maintenance.
        *   But strictly, `peek` is observation.
        *   However, if the internal structure is dirty, observation is impossible without cleaning (since we can't search the heap).
        *   So cleaning is necessary.
        *   Is there a way to peek without popping?
        *   Maybe store a separate "valid top" pointer? No, heap order changes.
        *   Maybe just scan the heap?
        *   Scanning the heap list (which is a list) is O(N).
        *   If N is small, this is acceptable and avoids modifying state.
        *   But `heapq` list is not sorted, it's a heap structure. Scanning it to find min is O(N).
        *   But we need the min.
        *   If we scan, we find the valid item with min priority.
        *   But `heap[0]` is the min of *all* items (including stale).
        *   If `heap[0]` is stale, the true min might be deeper.
        *   So scanning is needed.
        *   But scanning O(N) is slower than heap pop O(log N).
        *   Given Python's `heapq`, the heap list is not sorted. `heap[0]` is min.
        *   If `heap[0]` is stale, we don't know where the next valid min is.
        *   So we *must* pop stale items to expose the next min.
        *   Therefore, `peek` *must* modify the heap (by removing stale items) to work correctly and efficiently.
        *   Unless we accept O(N) scan.
        *   But O(N) scan is not "Priority Queue" behavior usually.
        *   I will stick to cleaning the heap in `peek`. It's the standard lazy deletion pattern.

    *   **Wait, `pop` logic**:
        *   `pop` removes the item from the queue.
        *   It also removes the item from `items`.
        *   So `pop` is definitely modifying state.
        *   `peek` is just reading.
        *   But to read correctly, we clean.
        *   It's a side effect, but necessary.

    *   **Let's double check the `update` logic for "stable ties"**.
        *   "among items with equal priorities, the one whose priority was set earliest comes first."
        *   My logic: `(priority, timestamp, item)`.
        *   Tuple comparison in Python compares element by element.
        *   So `(2, 10, "a")` vs `(2, 12, "b")`.
        *   2 == 2. 10 < 12. So "a" comes before "b".
        *   Correct.
        *   What if priorities equal and timestamps equal?
        *   Timestamps are strictly increasing (counter). So timestamps distinct.
        *   So order is deterministic.

    *   **Implementation Details**:
        *   `import heapq`.
        *   `class StablePQ:`
        *   `def __init__(self):`
            *   `self._heap = []`
            *   `self._items = {}` # item -> (priority, timestamp)
            *   `self._counter = 0`
        *   `def push(self, item, priority):`
            *   `if item in self._items: raise ValueError(...)`
            *   `self._counter += 1`
            *   `ts = self._counter`
            *   `self._items[item] = (priority, ts)`
            *   `heapq.heappush(self._heap, (priority, ts, item))`
        *   `def pop(self):`
            *   `while self._heap:`
                *   `p, ts, item = heapq.heappop(self._heap)`
                *   `if item in self._items and self._items[item] == (p, ts):`
                    *   `del self._items[item]`
                    *   `return (item, p)`
            *   `raise IndexError("pop from empty queue")`
        *   `def peek(self):`
            *   `while self._heap:`
                *   `p, ts, item = self._heap[0]` # peek top
                *   `if item in self._items and self._items[item] == (p, ts):`
                    *   `return (item, p)`
                *   `heapq.heappop(self._heap)` # discard stale
            *   `raise IndexError("peek from empty queue")`
            *   *Self-correction*: Accessing `self._heap[0]` is O(1). `heappop` is O(log N).
            *   Wait, `heappop` removes the root.
            *   In `peek`, if top is stale, we remove it.
            *   This modifies `self._heap`.
            *   Is this okay? Yes, as discussed.
        *   `def update(self, item, priority):`
            *   `if item not in self._items: raise KeyError(...)`
            *   `curr_p, curr_ts = self._items[item]`
            *   `if priority == curr_p:`
                *   `return` # Nothing changes
            *   `self._counter += 1`
            *   `new_ts = self._counter`
            *   `self._items[item] = (priority, new_ts)`
            *   `heapq.heappush(self._heap, (priority, new_ts, item))`
        *   `def remove(self, item):`
            *   `if item not in self._items: raise KeyError(...)`
            *   `p, ts = self._items[item]`
            *   `del self._items[item]`
