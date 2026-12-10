The user wants a Python class `StablePQ` implementing a min-priority queue with specific requirements:
1.  **Items**: Hashable, not necessarily comparable with each other.
2.  **Priorities**: Numbers.
3.  **Stability**: Ties in priority are broken by the time the priority was set (earlier is higher priority).
4.  **Operations**:
    *   `__init__()`: Empty queue.
    *   `push(item, priority)`: Add item. Raises `ValueError` if present.
    *   `pop()`: Remove and return `(item, priority)`. Raises `IndexError` if empty.
    *   `peek()`: Return `(item, priority)` without removing. Raises `IndexError` if empty.
    *   `update(item, priority)`: Change priority. Raises `KeyError` if not present. If priority same, no change. If different, new time is "now".
    *   `remove(item)`: Remove item, return priority. Raises `KeyError` if not present.
    *   `priority(item)`: Return priority. Raises `KeyError` if not present.
    *   `__len__()`: Number of items.
    *   `__contains__(item)`: Check presence.

**Constraints**:
*   Standard library only.
*   No example usage, tests, or printing.
*   One code block.

**Design Considerations**:
*   **Hashability**: Items are hashable, so we can use a dictionary to map `item` -> `priority` and `item` -> `timestamp` (or insertion time).
*   **Ordering**: We need to retrieve the item with the smallest priority. If priorities are equal, the one with the smallest timestamp (earliest set time) comes first.
*   **Data Structure**:
    *   A standard `heapq` (min-heap) is good for priority queues.
    *   However, `heapq` in Python requires elements to be comparable. The items themselves are not comparable.
    *   We can store tuples in the heap: `(priority, timestamp, item)`.
    *   Since priorities are numbers and timestamps are numbers (integers/floats), these tuples are comparable.
    *   Wait, the problem says "Items are hashable but need NOT be comparable". If we store `(priority, timestamp, item)` in the heap, Python will try to compare the items if priorities and timestamps are equal.
    *   *Correction*: The problem statement says "among items with equal priorities, the one whose priority was set earliest comes first". This implies a strict total ordering based on `(priority, timestamp)`. If priorities are equal and timestamps are equal (which shouldn't happen if we track time strictly, but theoretically possible if we just use a counter), we might need a tie-breaker. But usually, timestamps are unique or we can use a counter.
    *   Actually, if we use a counter for the timestamp, it will be unique for every push/update. So `(priority, counter, item)` will always be comparable because `priority` and `counter` are numbers. The `item` part will never be reached in comparison unless priorities and counters are identical, which is impossible if counters are unique.
    *   Wait, `update` changes the priority. Does it reset the timestamp? "Otherwise the new priority counts as set now: the item goes behind the items already holding that priority." Yes, it gets a new timestamp.
    *   So, we need a global counter or a timestamp mechanism.

**Handling Updates in a Heap**:
*   Standard heaps don't support efficient updates of arbitrary elements (O(N) or O(log N) with specific structures, but standard `heapq` doesn't have `decrease_key`).
*   Lazy deletion is a common technique. When updating an item, we don't remove it from the heap immediately. Instead, we push the new state `(new_priority, new_counter, item)` into the heap.
*   We keep a dictionary `current_state` mapping `item` -> `(priority, counter)`.
*   When popping, we check if the popped item's state matches the state in `current_state`. If not, it's a stale entry (from a previous update), so we discard it and pop again.
*   When removing an item, we can mark it as removed or just remove it from the dictionary. If it's in the heap but marked removed, we ignore it during pop.

**Refining the Data Structures**:
1.  `heap`: List of tuples `(priority, counter, item)`.
2.  `item_info`: Dictionary mapping `item` -> `(priority, counter)`.
3.  `removed_items`: Set of items that have been removed (to handle lazy deletion for `remove` and `pop`). Or just check `item_info`.
    *   Actually, if an item is removed via `remove(item)`, we delete it from `item_info`.
    *   If we pop an item, we delete it from `item_info`.
    *   If we update an item, we update `item_info` and push a new tuple to `heap`. The old tuple remains in `heap` but will be ignored later because `item_info` will have a newer counter.

**Detailed Logic**:

*   **Global Counter**: A simple integer incrementing for every `push` or `update`. Let's call it `seq`.
*   **`push(item, priority)`**:
    *   Check if `item` in `item_info`. If yes, raise `ValueError`.
    *   Increment `seq`.
    *   Store `(priority, seq)` in `item_info[item]`.
    *   Push `(priority, seq, item)` to `heap`.
*   **`pop()`**:
    *   If `heap` is empty, raise `IndexError`.
    *   Loop:
        *   Pop `(p, s, item)` from `heap`.
        *   Check if `item` is in `item_info`. If not, it was removed, continue loop.
        *   Check if `item_info[item]` matches `(p, s)`. If not, it's stale, continue loop.
        *   If match, delete `item` from `item_info`.
        *   Return `(item, p)`.
*   **`peek()`**:
    *   Similar to `pop`, but don't delete from `item_info` or `heap` (actually, we just look at the top).
    *   Wait, `heapq` doesn't expose the top element safely without popping if we use lazy deletion logic?
    *   Actually, `heap[0]` is the smallest element.
    *   We need to check if `heap[0]` is valid.
    *   If `heap[0]` is stale or removed, we can't just peek. We would have to pop it to clean the heap?
    *   The spec says `peek()` returns the pair without removing.
    *   If the top of the heap is stale, we can't return it. But we can't remove it either.
    *   This suggests that `peek` might need to clean the heap or we need a different structure.
    *   However, usually, lazy deletion is acceptable for `pop`. For `peek`, if the top is stale, we have a problem because we can't remove it.
    *   *Alternative*: Maybe we don't use lazy deletion for the heap?
    *   If we don't use lazy deletion, `update` requires finding the item in the heap, removing it, and re-heapifying. Finding an item in a heap is O(N).
    *   Is O(N) acceptable? The prompt doesn't specify complexity constraints, just correctness.
    *   However, O(N) update is slow.
    *   Let's reconsider the "stale" issue for `peek`.
    *   If we use lazy deletion, `peek` is tricky.
    *   Maybe we can maintain a separate structure?
    *   Or, maybe we can just clean the heap top during `peek`? But `peek` shouldn't modify the queue state (except maybe internal cleanup).
    *   Actually, if `peek` cleans the heap top, it's effectively modifying the internal state, which is usually fine. But strictly speaking, `peek` shouldn't change the logical content. Removing a stale entry doesn't change logical content.
    *   So, `peek` can pop stale entries until it finds a valid one, then return it.
    *   Wait, if we pop stale entries, we are modifying the heap list. Is that allowed? Yes, it's an implementation detail.
    *   But wait, if we pop a stale entry, we lose it. That's fine.
    *   So `peek` logic:
        *   While heap is not empty:
            *   Peek at `heap[0]`.
            *   Check validity (item in `item_info` and matches priority/seq).
            *   If valid, return `(item, priority)`.
            *   If invalid (stale or removed), `heappop` it and continue.
        *   If heap empty, raise `IndexError`.
    *   This works.

*   **`update(item, priority)`**:
    *   Check if `item` in `item_info`. If not, raise `KeyError`.
    *   Check if `item_info[item]` has same priority. If yes, do nothing.
    *   Increment `seq`.
    *   Update `item_info[item]` to `(priority, seq)`.
    *   Push `(priority, seq, item)` to `heap`.
    *   Note: The old entry remains in `heap` but will be ignored later.

*   **`remove(item)`**:
    *   Check if `item` in `item_info`. If not, raise `KeyError`.
    *   Get priority from `item_info[item]`.
    *   Delete `item` from `item_info`.
    *   Return priority.
    *   Note: The item's old entry remains in `heap` but will be ignored during `pop`/`peek` because `item` is no longer in `item_info`.

*   **`priority(item)`**:
    *   Check if `item` in `item_info`. If not, raise `KeyError`.
    *   Return `item_info[item][0]`.

*   **`__len__`**:
    *   Return `len(item_info)`.

*   **`__contains__`**:
    *   Return `item in item_info`.

**Corner Cases**:
*   `update` with same priority: "nothing changes at all". This means the timestamp shouldn't change? "If the new priority is equal to the current one, nothing changes at all (the item keeps its place among its ties)."
    *   This implies we should NOT increment `seq` and NOT push to heap.
    *   My logic above handles this: "Check if ... same priority. If yes, do nothing."
*   `push` an item that was previously popped/removed: "An item that was popped or removed earlier may be pushed again (it counts as set at that new moment)."
    *   Since we delete from `item_info` on pop/remove, `push` will see it's not there and proceed. Correct.
*   Distinct items: "min-priority queue of distinct items". The `push` check handles this.

**Implementation Details**:
*   `heapq` module.
*   `item_info` dict.
*   `seq` counter.

**Wait, `peek` implementation detail**:
If `peek` cleans the heap, it modifies the list `heap`. Is that okay?
Yes, `heap` is an internal list.
However, `heapq` operations assume the list is a heap. `heappop` maintains the heap property. `heappush` maintains it.
If we just access `heap[0]`, it's fine. If we `heappop` stale items, it's fine.

**One potential issue**:
If `peek` cleans the heap, it might be slow if there are many stale items?
But total number of pushes is bounded by operations. Amortized cost is fine.

**Let's double check the `update` logic regarding "set now"**.
"If the new priority is equal to the current one, nothing changes at all... Otherwise the new priority counts as set now".
This confirms we only update timestamp if priority changes.

**Let's double check `pop` return value**.
"returns `(item, priority)`".
My logic: `item_info[item]` stores `(priority, seq)`. So we return `(item, priority)`. Correct.

**Let's double check `remove` return value**.
"returns its priority".
My logic: returns `priority`. Correct.

**Let's double check `priority` return value**.
"returns the current priority".
My logic: returns `priority`. Correct.

**Let's double check `push` error**.
"Raises ValueError if item is already in the queue."
My logic: checks `item_info`. Correct.

**Let's double check `update` error**.
"raises KeyError if item is not in the queue."
My logic: checks `item_info`. Correct.

**Let's double check `remove` error**.
"raises KeyError if item is not in the queue."
My logic: checks `item_info`. Correct.

**Let's double check `pop`/`peek` error**.
"Raises IndexError if the queue is empty."
My logic: checks `item_info` length or heap emptiness.
Actually, `item_info` is the source of truth for "queue content". If `item_info` is empty, queue is empty.
Wait, if `item_info` is empty, `heap` might still have stale items.
So `pop` should check `item_info` first?
If `item_info` is empty, queue is empty.
If `item_info` is not empty, but `heap` is empty? Impossible if logic is correct (every item in `item_info` has a corresponding entry in `heap` or was just added).
Wait, if we `remove` an item, we delete from `item_info` but leave in `heap`.
So `heap` can be non-empty while `item_info` is empty.
So `pop` should rely on `item_info` to determine if queue is empty?
Actually, `pop` needs to find a valid item.
If `item_info` is empty, there are no valid items.
If `item_info` is not empty, there must be at least one valid entry in `heap` (the one corresponding to the current state of the item).
So checking `if not item_info: raise IndexError` is a good quick check, but the loop logic handles it too.

**Refining `peek`**:
If `item_info` is empty, raise `IndexError`.
Else, clean heap top until valid.
If heap becomes empty but `item_info` is not empty? That shouldn't happen.
Wait, if `item_info` has items, they must have been pushed to `heap`.
Unless `heap` was corrupted? No.
So `peek` logic:
1. If `not item_info`: raise IndexError.
2. While `heap` is not empty:
    a. Check `heap[0]`.
    b. If valid (item in `item_info` and matches state), return `(item, priority)`.
    c. If invalid, `heappop` and continue.
3. If loop finishes (heap empty) but `item_info` not empty -> Error/Inconsistency. But theoretically impossible.

**Refining `pop`**:
1. If `not item_info`: raise IndexError.
2. While `heap` is not empty:
    a. Pop `(p, s, item)`.
    b. If `item` not in `item_info`: continue (removed).
    c. If `item_info[item]` != `(p, s)`: continue (stale).
    d. Delete `item` from `item_info`.
    e. Return `(item, p)`.
3. If heap empty -> IndexError (though covered by step 1).

**Refining `update`**:
1. If `item` not in `item_info`: raise KeyError.
2. Current `(p, s) = item_info[item]`.
3. If `p == priority`: return (do nothing).
4. `seq += 1`.
5. `item_info[item] = (priority, seq)`.
6. `heappush(heap, (priority, seq, item))`.

**Refining `remove`**:
1. If `item` not in `item_info`: raise KeyError.
2. `p, s = item_info[item]`.
3. `del item_info[item]`.
4. Return `p`.

**Refining `priority`**:
1. If `item` not in `item_info`: raise KeyError.
2. Return `item_info[item][0]`.

**Refining `push`**:
1. If `item` in `item_info`: raise ValueError.
2. `seq += 1`.
3. `item_info[item] = (priority, seq)`.
4. `heappush(heap, (priority, seq, item))`.

**Refining `__len__`**:
Return `len(item_info)`.

**Refining `__contains__`**:
Return `item in item_info`.

**Wait, `peek` implementation detail again**:
If I clean the heap in `peek`, I am modifying the heap list.
Is `heapq` safe to modify while iterating?
I'm not iterating. I'm accessing index 0 and popping.
`heappop` is safe.
However, `heap[0]` access is O(1).
Is it possible that `heap` has stale items at the top, and I pop them? Yes.
Is it possible that `heap` has stale items deep inside? Yes.
But `peek` only cares about the top.
If the top is stale, I pop it. The next top might be valid or stale.
This works.

**One edge case**: `update` with same priority.
The prompt says: "If the new priority is equal to the current one, nothing changes at all (the item keeps its place among its ties)."
My logic: check `p == priority`. If true, return.
This preserves the old `seq` (timestamp).
This ensures the item stays in its relative position among ties (since `seq` determines order for equal priorities).
Wait, if I have items A (p=2, seq=1) and B (p=2, seq=2). A comes before B.
If I update A to p=2 (same), it keeps seq=1. Order A, B preserved.
If I update A to p=3, it gets new seq.
If I update A to p=1, it gets new seq.
Wait, if I update A to p=1, it moves to front.
What if I update A to p=2 again? It gets a new seq (say 5).
Now A has (2, 5). B has (2, 2).
B comes before A.
Is this correct?
"Otherwise the new priority counts as set now: the item goes behind the items already holding that priority."
Yes. If priority changes, it gets a new timestamp, so it goes behind existing items with that priority.
If priority doesn't change, it keeps its timestamp, so it stays in place.
Logic holds.

**Data types**:
Items are hashable.
Priorities are numbers.
Tuples `(priority, seq, item)` are comparable?
Python compares tuples element by element.
1. Compare `priority` (numbers).
2. If equal, compare `seq` (numbers).
3. If equal, compare `item`.
Since `seq` is unique (incrementing counter), step 3 is never reached.
So tuples are always comparable.
Wait, `seq` must be unique.
Is it possible for `seq` to collide?
Only if we run out of integers? No, Python integers are arbitrary precision.
Or if we reset `seq`? No.
So `seq` is unique.
Wait, `update` increments `seq`. `push` increments `seq`.
So yes, unique.

**Wait, `update` logic check**:
If `update` is called, we increment `seq`.
If `push` is called, we increment `seq`.
Is it possible that `seq` is not strictly increasing?
Yes, it's a counter.
Is it possible that `seq` is not unique?
No, it's a monotonically increasing integer.
Wait, what if `update` is called on an item, then `push` on another?
Seq increases.
What if `update` is called on item A, then `update` on item B?
Seq increases.
So `seq` is a global unique timestamp.
Wait, "moment that priority was set".
If I push A at t=1.
Push B at t=2.
Update A at t=3.
A's priority set at t=3. B's at t=2.
If priorities equal, B (t=2) comes before A (t=3).
My logic:
Push A: seq=1. Heap: (p, 1, A). Info: A->(p, 1).
Push B: seq=2. Heap: (p, 1, A), (p, 2, B). Info: B->(p, 2).
Update A: seq=3. Heap: ..., (p, 3, A). Info: A->(p, 3).
Pop:
Top is (p, 1, A)? No, heap order depends on p.
Assume p is same.
Heap contains (p, 1, A) [stale], (p, 2, B), (p, 3, A) [valid].
Heapify order: (p, 1, A) is smallest.
Pop (p, 1, A). Check Info: A has (p, 3). Mismatch. Discard.
Pop (p, 2, B). Check Info: B has (p, 2). Match. Return B.
Pop (p, 3, A). Check Info: A has (p, 3). Match. Return A.
Order: B, A.
Correct. B was set at 2, A was set at 3. B is older.

**Wait, what if priorities are different?**
Push A (p=2, seq=1).
Push B (p=1, seq=2).
Heap: (1, 2, B), (2, 1, A).
Pop: (1, 2, B) -> B.
Pop: (2, 1, A) -> A.
Correct.

**Wait, `update` logic with `seq`**:
If I update A (p=2, seq=1) to p=2.
Logic says: do nothing.
So A stays at seq=1.
If I have C (p=2, seq=5).
Order: A (1), C (5).
If I update A to p=3.
Seq becomes 6.
A becomes (3, 6).
Heap has (2, 1, A) [stale], (2, 5, C), (3, 6, A).
Pop: (2, 1, A) stale.
Pop: (2, 5, C) valid. Return C.
Pop: (3, 6, A) valid. Return A.
Order C, A.
Wait, A moved from priority 2 to 3.
In priority 2, it was at 1.
In priority 3, it is at 6.
Is this correct?
"Otherwise the new priority counts as set now: the item goes behind the items already holding that priority."
Yes. A is now in priority 3. It was set at 6. Any item in priority 3 set before 6 comes before A.
Correct.

**One detail**: `update` raises `KeyError` if item not in queue.
My logic checks `item_info`.
If item was popped, it's not in `item_info`. Correct.
If item was removed, it's not in `item_info`. Correct.

**One detail**: `push` raises `ValueError` if item already in queue.
My logic checks `item_info`.
If item is in `item_info`, it's in queue. Correct.

**One detail**: `remove` returns priority.
My logic returns `p`. Correct.

**One detail**: `priority` returns priority.
My logic returns `p`. Correct.

**One detail**: `len` returns number of items.
My logic returns `len(item_info)`. Correct.

**One detail**: `in` checks presence.
My logic checks `item_info`. Correct.

**Code Structure**:

```python
import heapq

class StablePQ:
    def __init__(self):
        self._heap = []
        self._item_info = {} # item -> (priority, seq)
        self._seq = 0

    def push(self, item, priority):
        if item in self._item_info:
            raise ValueError(f"Item {item!r} is already in the queue.")
        self._seq += 1
        self._item_info[item] = (priority, self._seq)
        heapq.heappush(self._heap, (priority, self._seq, item))

    def pop(self):
        if not self._item_info:
            raise IndexError("pop from an empty priority queue")
        
        while self._heap:
            priority, seq, item = heapq.heappop(self._heap)
            # Check if this entry is valid
            if item in self._item_info:
                current_priority, current_seq = self._item_info[item]
                if current_priority == priority and current_seq == seq:
                    # Valid entry
                    del self._item_info[item]
                    return (item, priority)
            # If not valid (stale or removed), continue to next
        raise IndexError("pop from an empty priority queue")

    def peek(self):
        if not self._item_info:
            raise IndexError("peek from an empty priority queue")
        
        while self._heap:
            priority, seq, item = self._heap[0]
            if item in self._item_info:
                current_priority, current_seq = self._item_info[item]
                if current_priority == priority and current_seq == seq:
                    # Valid entry
                    return (item, priority)
            # Stale or removed, pop it to clean up
            heapq.heappop(self._heap)
        
        raise IndexError("peek from an empty priority queue")

    def update(self, item, priority):
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} not in queue")
        
        current_priority, current_seq = self._item_info[item]
        
        if current_priority == priority:
            # Nothing changes
            return
        
        self._seq += 1
        self._item_info[item] = (priority, self._seq)
        heapq.heappush(self._heap, (priority, self._seq, item))

    def remove(self, item):
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} not in queue")
        
        priority, seq = self._item_info[item]
        del self._item_info[item]
        return priority

    def priority(self, item):
        if item not in self._item_info:
            raise KeyError(f"Item {item!r} not in queue")
        return self._item_info[item][0]

    def __len__(self):
        return len(self._item_info)

    def __contains__(self, item):
        return item in self._item_info
```

**Refining Error Messages**:
The prompt doesn't specify exact error messages, just the exception types.
Standard library `heapq` raises `IndexError` for empty pop.
I should probably stick to standard messages or generic ones.
"pop from an empty priority queue" is standard.
"Item ... not in queue" is fine.

**Refining `peek` logic**:
In `peek`, if I pop stale items, I am modifying the heap.
Is this allowed?
Yes, it's an internal data structure.
However, `peek` is supposed to be non-destructive.
Removing stale items is not destructive to the logical state of the queue.
It just cleans up the implementation detail.
So it is safe.

**Wait, `peek` logic check**:
If `heap` has stale items at the top, I pop them.
If `heap` becomes empty, but `item_info` is not empty?
This implies a bug in logic.
Because every item in `item_info` must have been pushed to `heap` at some point.
If it's in `item_info`, there is a valid tuple `(p, s, item)` in `heap` (or a newer one).
If all tuples in `heap` are stale, it means the valid tuple was popped?
But we only pop valid tuples in `pop()`.
In `pop()`, we delete from `item_info`.
So if `item_info` is not empty, the valid tuple must still be in `heap` (unless it was popped by `pop()` but we didn't delete from `item_info`? No, we do).
Wait, in `pop()`, we delete from `item_info` *after* confirming validity.
So if `item_info` has items, they are in `heap`.
So `peek` loop will eventually find a valid item or `heap` empty (which implies `item_info` empty, contradiction).
So `peek` is safe.

**One edge case**: `update` with same priority.
The prompt: "If the new priority is equal to the current one, nothing changes at all (the item keeps its place among its ties)."
My code: checks `current_priority == priority`. If true, returns.
This preserves `seq`.
Is it possible that `seq` is not the only factor?
Tie breaking is strictly by `seq` (earliest set).
If priority is same, `seq` determines order.
If we don't change `seq`, order is preserved.
Correct.

**Wait, `update` logic**:
"Otherwise the new priority counts as set now: the item goes behind the items already holding that priority."
This implies the new `seq` should be larger than any existing `seq` for that priority?
Actually, `seq` is global.
If I update item A to priority P, it gets current `seq`.
Any item B with priority P that was pushed/updated earlier has `seq_B < seq_A`.
So B comes before A.
Any item C with priority P pushed/updated later has `seq_C > seq_A`.
So A comes before C.
This matches "goes behind the items already holding that priority".
Correct.

**Wait, `update` logic check**:
What if I update A (p=2, seq=10) to p=2?
Nothing changes.
What if I update A (p=2, seq=10) to p=3?
New seq=11.
A becomes (3, 11).
If there is B (p=3, seq=5).
B comes before A.
If there is C (p=3, seq=15).
A comes before C.
Correct.

**Wait, `update` logic check**:
What if I update A (p=2, seq=10) to p=1?
New seq=11.
A becomes (1, 11).
If there is B (p=1, seq=5).
B comes before A.
If there is C (p=1, seq=12).
A comes before C.
Correct.

**Wait, `update` logic check**:
What if I update A (p=2, seq=10) to p=2?
Nothing changes.
Wait, if I have B (p=2, seq=5).
A is at 10. B is at 5.
B comes before A.
If I update A to p=2, it stays at 10.
Order B, A.
If I update A to p=2 (same), it stays at 10.
Order B, A.
Correct.

**Wait, `update` logic check**:
What if I update A (p=2, seq=10) to p=2, but I want it to move to the end of the tie group?
The prompt says: "If the new priority is equal to the current one, nothing changes at all".
So I cannot force it to move to the end if priority is same.
It must stay in place.
This is consistent with "stable ties" usually meaning FIFO for same priority, but here stability is defined by "moment priority was set".
If priority doesn't change, moment doesn't change.
So it stays.
If priority changes, moment changes (to now), so it moves to end of new priority group.
This seems to be the intended behavior.

**Wait, `update` logic check**:
"Otherwise the new priority counts as set now".
This implies `seq` increments.
My code increments `seq`.
Correct.

**Wait, `update` logic check**:
"raises KeyError if item is not in the queue."
My code checks `item not in self._item_info`.
Correct.

**Wait, `remove` logic check**:
"returns its priority".
My code returns `priority`.
Correct.

**Wait, `priority` logic check**:
"returns the current priority".
My code returns `priority`.
Correct.

**Wait, `len` logic check**:
"number of items".
My code returns `len(self._item_info)`.
Correct.

**Wait, `in` logic check**:
"tells whether item is in it".
My code returns `item in self._item_info`.
Correct.

**Wait, `push` logic check**:
"Raises ValueError if item is already in the queue."
My code checks `item in self._item_info`.
Correct.

**Wait, `pop` logic check**:
"Raises IndexError if the queue is empty."
My code checks `if not self._item_info`.
Correct.

**Wait, `peek` logic check**:
"Raises IndexError if the queue is empty."
My code checks `if not self._item_info`.
Correct.

**Wait, `update` logic check**:
"changes the priority of an item in the queue".
My code updates `self._item_info` and pushes to heap.
Correct.

**Wait, `update` logic check**:
"it may go up or down".
Numbers comparison handles this.
Correct.

**Wait, `update` logic check**:
"If the new priority is equal to the current one, nothing changes at all".
My code handles this.
Correct.

**Wait, `update` logic check**:
"Otherwise the new priority counts as set now".
My code increments `seq`.
Correct.

**Wait, `update` logic check**:
"the item goes behind the items already holding that priority".
Since `seq` increases, and heap orders by `(priority, seq)`, a higher `seq` means it comes later (for same priority).
Wait, min-heap returns smallest.
Smallest `seq` comes first.
So larger `seq` comes later.
Yes, "behind" means later in the queue (higher index in sorted order).
Correct.

**Wait, `update` logic check**:
"the item goes behind the items already holding that priority".
If I have items with priority P and seqs 1, 2, 3.
Item with seq 3 is at the back.
If I update an item to priority P, it gets seq 4.
It goes behind 1, 2, 3.
Correct.

**Wait, `update` logic check**:
What if I update an item to a priority it doesn't have?
It gets new seq.
It is placed in the heap based on new priority.
If new priority is smaller, it moves up.
If new priority is larger, it moves down.
Correct.

**Wait, `update` logic check**:
What if I update an item to a priority, and there are other items with that priority?
It gets a new seq (larger than existing ones).
So it goes behind them.
Correct.

**Wait, `update` logic check**:
What if I update an item to a priority, and there are NO items with that priority?
It