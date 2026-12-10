The user wants a Python class `WeightedLRU` that implements a cache based on total weight rather than entry count.

**Requirements:**
1.  **Capacity**: `capacity` is an integer $\ge 1$.
2.  **`put(key, value, weight)`**:
    *   Validates `weight` ($1 \le weight \le capacity$).
    *   If `key` exists:
        *   Remove old entry (subtract weight from total).
        *   Do *not* report old key as evicted.
        *   Treat as a new insertion (or update).
    *   If `key` doesn't exist:
        *   Check if adding `weight` exceeds capacity.
        *   While `total_weight + weight > capacity`:
            *   Evict LRU entry.
            *   Record evicted keys.
    *   Insert new entry (key, value, weight) as Most Recently Used (MRU).
    *   Return list of evicted keys in order of eviction (first evicted first? Or last? "in the order they were evicted" usually implies chronological order: the first one removed is at the start of the list).
3.  **`get(key, default)`**:
    *   Returns value if found.
    *   Updates recency (moves to MRU).
    *   Returns `default` if not found.
4.  **`peek(key, default)`**:
    *   Returns value if found.
    *   Does *not* update recency.
    *   Returns `default` if not found.
5.  **`total_weight()`**: Returns sum of weights of current entries.
6.  **`keys()`**: Returns list of keys ordered LRU to MRU.
7.  **`len(cache)`**: Number of entries.
8.  **`key in cache`**: Check existence.
9.  **Constraints**: Standard library only.

**Data Structure Choice:**
To efficiently handle LRU eviction and recency updates, a doubly linked list combined with a hash map (dictionary) is the standard approach for LRU caches.
- **Map**: `key -> Node` for $O(1)$ lookup and access.
- **Doubly Linked List**: Maintains order. Head is LRU (or MRU, need to decide), Tail is MRU (or LRU).
  - Let's say Head is LRU, Tail is MRU.
  - Moving a node to MRU means moving it to Tail.
  - Evicting LRU means removing Head.

**Node Structure:**
```python
class Node:
    def __init__(self, key, value, weight):
        self.key = key
        self.value = value
        self.weight = weight
        self.prev = None
        self.next = None
```

**Class Structure:**
```python
class WeightedLRU:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Capacity must be at least 1")
        self.capacity = capacity
        self.cache = {} # key -> Node
        self.total_weight = 0
        
        # Dummy nodes for linked list to simplify edge cases
        # Head (LRU side), Tail (MRU side)
        self.head = Node(None, None, 0) # Sentinel
        self.tail = Node(None, None, 0) # Sentinel
        self.head.next = self.tail
        self.tail.prev = self.head
        
    # Helper methods for linked list manipulation
    def _remove(self, node):
        # Remove node from list
        prev = node.prev
        nxt = node.next
        prev.next = nxt
        nxt.prev = prev
        
    def _append(self, node):
        # Add node to the end (MRU side, just before tail)
        # Current tail prev is the new last real node
        last = self.tail.prev
        last.next = node
        node.prev = last
        node.next = self.tail
        self.tail.prev = node
```

**Implementation Details:**

1.  **`put(key, value, weight)`**:
    *   Validate `weight`.
    *   Check if `key` in `cache`.
    *   If yes:
        *   Retrieve node `old_node`.
        *   Remove `old_node` from list (`_remove`).
        *   `self.total_weight -= old_node.weight`.
        *   Delete from `cache`.
    *   If no:
        *   Check if `self.total_weight + weight > self.capacity`.
        *   While true:
            *   If `self.head.next == self.tail` (empty), break loop (though weight check should handle this, but if capacity is small and weight is large, we might need to check if we can even fit it? Actually, if `weight <= capacity`, and list is empty, it fits. If list not empty, we evict).
            *   Identify LRU node: `lru = self.head.next`.
            *   Remove `lru` (`_remove`).
            *   `self.total_weight -= lru.weight`.
            *   `evicted_keys.append(lru.key)`.
            *   Delete `lru.key` from `cache`.
    *   Create new node.
    *   `_append(new_node)`.
    *   `self.cache[key] = new_node`.
    *   `self.total_weight += weight`.
    *   Return `evicted_keys`.

    *Wait, edge case*: If `weight > capacity`, raise ValueError. The prompt says `1 <= weight <= capacity`.
    *Wait, edge case*: What if `weight` is valid, but even after evicting everything, the weight is too high?
    The prompt says `weight <= capacity`. So it will always fit if the cache is empty.
    However, if `key` is being updated, we remove the old weight first. Then we check if `total_weight + weight > capacity`. If so, evict. Since `weight <= capacity`, eventually `total_weight` will be 0 (empty cache) and it will fit.

2.  **`get(key, default)`**:
    *   If `key` not in `cache`, return `default`.
    *   Retrieve `node`.
    *   Move `node` to MRU (Tail).
        *   `_remove(node)`
        *   `_append(node)`
    *   Return `node.value`.

3.  **`peek(key, default)`**:
    *   If `key` not in `cache`, return `default`.
    *   Return `cache[key].value`.

4.  **`total_weight()`**:
    *   Return `self.total_weight`.

5.  **`keys()`**:
    *   Traverse list from `head.next` to `tail.prev`.
    *   Collect keys.
    *   Return list.

6.  **`__len__`**:
    *   Return `len(self.cache)`.

7.  **`__contains__`**:
    *   Return `key in self.cache`.

**Refining `put` logic**:
The prompt says: "If key is already stored, its old entry is first removed... Then, while the total weight of the stored entries plus the new weight is greater than the capacity, the least recently used entry is evicted."
This implies the order of operations:
1. Remove old (if exists).
2. Evict LRU entries until space is available.
3. Insert new.

Let's trace the example:
Capacity 10.
`put("a", 1, 3)`: Cache empty. Add "a" (w=3). List: a. Total: 3.
`put("b", 2, 3)`: Cache has "a". Add "b" (w=3). List: a, b. Total: 6.
`put("c", 3, 4)`: Cache has "a", "b". Add "c" (w=4). List: a, b, c. Total: 10.
`get("a")`: Move "a" to MRU. List: b, c, a. Total: 10.
`put("d", 4, 5)`:
1. "d" not in cache.
2. Current total = 10. New weight = 5. 10 + 5 = 15 > 10.
3. Evict LRU ("b"). List: c, a. Total: 7. Evicted: ["b"].
4. 7 + 5 = 12 > 10.
5. Evict LRU ("c"). List: a. Total: 3. Evicted: ["b", "c"].
6. 3 + 5 = 8 <= 10. Stop evicting.
7. Insert "d". List: a, d. Total: 8.
Return ["b", "c"].
Matches example output.

**Refining `put` with key update**:
Example: Capacity 10.
`put("a", 1, 3)` -> List: a, Total 3.
`put("a", 2, 5)` -> Key exists.
1. Remove "a" (w=3). List: empty. Total 0.
2. Check space. 0 + 5 <= 10. No eviction.
3. Insert "a" (w=5). List: a, Total 5.
Wait, "a" is now MRU. Since it was the only item, it stays at end.
What if list was `a, b`? `put("a", 2, 5)`.
1. Remove "a". List: b. Total: weight(b).
2. Check space. If weight(b) + 5 > cap, evict b.
3. Insert "a" (new weight) at MRU.
Result: List: a. (If b was evicted).

**Corner Case: `weight` check**
`put` raises ValueError if `weight` is out of bounds.
If `weight` is valid, but cache is full and we can't fit it?
Since `weight <= capacity`, and we can evict everything (total weight becomes 0), it will always fit.

**Corner Case: `key` in `put`**
"If key is already stored... old weight no longer counts... key is not reported as evicted".
This is handled by removing it from cache and list before the eviction loop.

**Data Structures**:
Doubly linked list implementation needs to be robust.
Sentinel nodes `head` and `tail` are good.

**Code Structure**:

```python
class WeightedLRU:
    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Capacity must be a positive integer")
        self.capacity = capacity
        self.cache = {}
        self.total_weight = 0
        
        # Doubly Linked List Sentinels
        self.head = _Node(None, None, 0)
        self.tail = _Node(None, None, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node
        # Optional: clean up node references to help GC
        node.prev = None
        node.next = None

    def _append(self, node):
        # Append to the right of the last real node (before tail)
        last_real = self.tail.prev
        last_real.next = node
        node.prev = last_real
        node.next = self.tail
        self.tail.prev = node

    def put(self, key, value, weight: int):
        if not isinstance(weight, int) or weight < 1 or weight > self.capacity:
            raise ValueError("Weight must be between 1 and capacity inclusive")
        
        evicted_keys = []
        
        # If key exists, remove it first
        if key in self.cache:
            old_node = self.cache[key]
            self._remove(old_node)
            self.total_weight -= old_node.weight
            del self.cache[key]
        
        # Evict LRU entries until space is available
        while self.total_weight + weight > self.capacity:
            # LRU is right after head
            lru_node = self.head.next
            if lru_node is self.tail:
                # Should not happen if weight <= capacity and logic is correct
                # Unless capacity < 1, but checked in init.
                break 
            
            # Evict
            self._remove(lru_node)
            self.total_weight -= lru_node.weight
            evicted_keys.append(lru_node.key)
            del self.cache[lru_node.key]
        
        # Insert new node
        new_node = _Node(key, value, weight)
        self._append(new_node)
        self.cache[key] = new_node
        self.total_weight += weight
        
        return evicted_keys

    def get(self, key, default=None):
        if key not in self.cache:
            return default
        
        node = self.cache[key]
        # Move to MRU (Tail)
        self._remove(node)
        self._append(node)
        return node.value

    def peek(self, key, default=None):
        if key not in self.cache:
            return default
        return self.cache[key].value

    def total_weight(self):
        return self.total_weight

    def keys(self):
        # LRU to MRU
        res = []
        curr = self.head.next
        while curr is not self.tail:
            res.append(curr.key)
            curr = curr.next
        return res

    def __len__(self):
        return len(self.cache)

    def __contains__(self, key):
        return key in self.cache

class _Node:
    def __init__(self, key, value, weight):
        self.key = key
        self.value = value
        self.weight = weight
        self.prev = None
        self.next = None
```

**Checking Constraints & Details**:
- `WeightedLRU(capacity: int)`: checks `< 1`. OK.
- `put(key, value, weight: int)`:
    - `weight` validation: `1 <= weight <= capacity`. OK.
    - If key exists: remove old, don't report evicted. OK.
    - Eviction loop: `while total + weight > capacity`. OK.
    - Return list of evicted keys. OK.
- `get(key, default)`: returns value, updates recency. OK.
- `peek(key, default)`: returns value, no update. OK.
- `total_weight()`: sum. OK.
- `keys()`: LRU to MRU. OK.
- `len`: count. OK.
- `in`: check. OK.

**One detail on `keys()`**:
The prompt says "lists the stored keys from the least to the most recently used".
My list structure: `head` -> [LRU ... MRU] -> `tail`.
Iterating `head.next` to `tail.prev` yields LRU first. Correct.

**One detail on `put` return value**:
"returns the list of keys this call evicted, in the order they were evicted".
My code appends to `evicted_keys` as it goes. The first one removed is added first. Correct.

**One detail on `put` with existing key**:
"If key is already stored, its old entry is first removed (its old weight no longer counts, and the key is not reported as evicted)."
My code: checks `if key in self.cache`, removes it, updates total, deletes from map. Then proceeds to eviction loop.
Wait, if I remove the old key, I am essentially treating it as a new insertion into an empty slot (conceptually).
Is it possible that the old key was the LRU?
Yes.
Example: Cache `a` (weight 5), capacity 10.
`put("a", new_val, 6)`.
1. Remove `a`. Total = 0. Cache empty.
2. Check space: 0 + 6 <= 10. No eviction.
3. Insert `a` (weight 6).
Result: Cache has `a` (weight 6).
Wait, if `a` was the only item, it was both LRU and MRU.
If cache was `a` (5), `b` (5), capacity 10.
`put("a", new_val, 6)`.
1. Remove `a`. List: `b`. Total 5.
2. Check space: 5 + 6 = 11 > 10.
3. Evict LRU (`b`). List empty. Total 0. Evicted: `["b"]`.
4. Insert `a` (6). List: `a`. Total 6.
Result: `b` is evicted. `a` is updated.
Is this correct?
Prompt: "If key is already stored, its old entry is first removed... Then, while the total weight of the stored entries plus the new weight is greater than the capacity, the least recently used entry is evicted."
Yes, this logic holds. The old entry is gone, so it doesn't count towards weight, and it's not "evicted" in the sense of the return list (it's a replacement). The eviction loop runs on the *remaining* entries.

**Refining `__init__` validation**:
"raises ValueError if capacity < 1".
Code: `if capacity < 1: raise ValueError`.
Should I check type? The type hint says `int`, but Python doesn't enforce it. Usually good practice to check or rely on duck typing, but explicit check doesn't hurt. The prompt specifies `capacity: int`.

**Refining `put` validation**:
"weight must satisfy 1 <= weight <= capacity; otherwise put raises ValueError".
Code checks `weight < 1 or weight > self.capacity`.

**Refining `put` return type**:
"returns the list of keys".
If no evictions, returns `[]`.

**Refining `keys()`**:
"lists the stored keys".
If empty, returns `[]`.

**Refining `len` and `in`**:
Standard dunder methods.

**Refining `total_weight`**:
Method or property? Prompt says `total_weight() -> int`. So it's a method.

**Refining `get` and `peek`**:
Arguments `key, default=None`.

**Refining `put` arguments**:
`put(key, value, weight: int)`. Note `value` has no type hint in prompt, but implied.

**Implementation of `_Node`**:
Can be a nested class or just a simple class inside the module scope. Nested might be cleaner to hide, but top level is fine. Since it's a single file solution, top level or inside `WeightedLRU` works. I'll put it inside to keep it encapsulated, or just a simple class. Actually, putting it inside `WeightedLRU` as a private class or just a helper function? A class is better for the linked list nodes.

Let's double check the eviction order logic.
"returns the list of keys this call evicted, in the order they were evicted"
If I evict `b` then `c`, list is `['b', 'c']`.
My code:
```python
            evicted_keys.append(lru_node.key)
```
This appends in order of removal. Correct.

**Performance**:
`put`: $O(K)$ where $K$ is number of evictions. In worst case (evicting all), it's proportional to number of items.
`get`: $O(1)$ (dict lookup + list ops).
`peek`: $O(1)$.
`keys()`: $O(N)$ traversal.
`total_weight()`: $O(1)$.
`len`: $O(1)$.
`in`: $O(1)$.
This is optimal for LRU.

**Code Skeleton**:

```python
class WeightedLRU:
    class _Node:
        __slots__ = 'key', 'value', 'weight', 'prev', 'next'
        def __init__(self, key, value, weight):
            self.key = key
            self.value = value
            self.weight = weight
            self.prev = None
            self.next = None

    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Capacity must be a positive integer")
        self.capacity = capacity
        self.cache = {}
        self.total_weight = 0
        
        # Sentinel nodes
        self.head = self._Node(None, None, 0)
        self.tail = self._Node(None, None, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        # Clean up
        node.prev = None
        node.next = None

    def _append(self, node):
        # Insert before tail
        last = self.tail.prev
        last.next = node
        node.prev = last
        node.next = self.tail
        self.tail.prev = node

    def put(self, key, value, weight: int):
        if not isinstance(weight, int) or weight < 1 or weight > self.capacity:
            raise ValueError("Weight must be between 1 and capacity")
        
        evicted_keys = []
        
        # If key exists, remove it
        if key in self.cache:
            old_node = self.cache[key]
            self._remove(old_node)
            self.total_weight -= old_node.weight
            del self.cache[key]
        
        # Evict LRU until capacity allows
        while self.total_weight + weight > self.capacity:
            # LRU is head.next
            lru_node = self.head.next
            if lru_node is self.tail:
                # Empty cache, but weight > capacity? 
                # Impossible if weight <= capacity and total_weight >= 0
                break
            
            self._remove(lru_node)
            self.total_weight -= lru_node.weight
            evicted_keys.append(lru_node.key)
            del self.cache[lru_node.key]
            
        # Insert new
        new_node = self._Node(key, value, weight)
        self._append(new_node)
        self.cache[key] = new_node
        self.total_weight += weight
        
        return evicted_keys

    def get(self, key, default=None):
        if key not in self.cache:
            return default
        node = self.cache[key]
        self._remove(node)
        self._append(node)
        return node.value

    def peek(self, key, default=None):
        if key not in self.cache:
            return default
        return self.cache[key].value

    def total_weight(self):
        return self.total_weight

    def keys(self):
        res = []
        curr = self.head.next
        while curr is not self.tail:
            res.append(curr.key)
            curr = curr.next
        return res

    def __len__(self):
        return len(self.cache)

    def __contains__(self, key):
        return key in self.cache
```

**Self-Correction / Verification**:
1.  **Type checking**: `isinstance` checks are good practice but strictly speaking not required by Python unless specified. The prompt uses type hints. I will keep them or just rely on logic. `capacity < 1` check is required.
2.  **`_Node` definition**: Using `__slots__` is a nice touch for memory but not strictly required. I'll stick to standard attributes.
3.  **`put` logic with existing key**:
    *   Prompt: "If key is already stored, its old entry is first removed (its old weight no longer counts, and the key is not reported as evicted)."
    *   My code: Removes old node, subtracts weight, deletes from cache. Then enters `while` loop.
    *   The `while` loop checks `self.total_weight + weight > self.capacity`.
    *   Since `weight <= capacity`, and `total_weight` is reduced, it's safe.
    *   Wait, if `key` was in cache, we removed it. `total_weight` decreased.
    *   Is it possible that `total_weight` (after removal) + `weight` is still > `capacity`?
    *   Yes. Example: Cap 10. Cache `a`(5), `b`(5). Total 10.
    *   `put("a", val, 6)`.
    *   Remove `a`. Total 5. Cache `b`.
    *   Check: 5 + 6 = 11 > 10.
    *   Evict LRU (`b`). Total 0. Evicted `["b"]`.
    *   Check: 0 + 6 = 6 <= 10. Stop.
    *   Insert `a` (6). Total 6.
    *   Result: Cache `a`(6). Evicted `["b"]`.
    *   This seems correct behavior. The prompt doesn't forbid evicting other keys when updating an existing key.
4.  **`put` logic with new key**:
    *   Cache `a`(5), `b`(5). Total 10.
    *   `put("c", val, 6)`.
    *   Key not in cache.
    *   Check: 10 + 6 = 16 > 10.
    *   Evict LRU (`a`). Total 5. Evicted `["a"]`.
    *   Check: 5 + 6 = 11 > 10.
    *   Evict LRU (`b`). Total 0. Evicted `["a", "b"]`.
    *   Check: 0 + 6 = 6 <= 10. Stop.
    *   Insert `c` (6). Total 6.
    *   Result: Cache `c`. Evicted `["a", "b"]`.
    *   Seems correct.

**Edge Case: Capacity 1, Weight 1.**
*   `put("a", 1, 1)`. Cache `a`.
*   `put("b", 2, 1)`.
    *   Key `b` not in cache.
    *   Total 1 + 1 = 2 > 1.
    *   Evict LRU (`a`). Total 0.
    *   Insert `b`.
    *   Evicted `["a"]`.
*   `put("a", 3, 1)`.
    *   Key `a` not in cache.
    *   Total 1 + 1 = 2 > 1.
    *   Evict LRU (`b`). Total 0.
    *   Insert `a`.
    *   Evicted `["b"]`.
*   `put("a", 4, 1)` (Update `a`).
    *   Key `a` in cache. Remove `a` (w=1). Total 0.
    *   Check: 0 + 1 <= 1. No eviction.
    *   Insert `a` (w=1). Total 1.
    *   Evicted `[]`.
    *   Correct.

**Edge Case: Capacity 1, Weight 1. `put` with weight > capacity.**
*   `put("a", 1, 2)`.
*   Check `weight <= capacity` (2 <= 1) -> False.
*   Raises ValueError.
*   Cache unchanged. Correct.

**Edge Case: `put` with weight < 1.**
*   `put("a", 1, 0)`.
*   Raises ValueError. Correct.

**Edge Case: `get` on missing key.**
*   `get("x")` -> `None` (default).
*   Cache unchanged. Correct.

**Edge Case: `peek` on missing key.**
*   `peek("x")` -> `None`.
*   Cache unchanged. Correct.

**Edge Case: `keys()` order.**
*   List is `head` <-> `node1` <-> `node2` <-> `tail`.
*   `head.next` is LRU. `tail.prev` is MRU.
*   Iteration `head.next` -> `tail` collects LRU first. Correct.

**Edge Case: `len` and `in`.**
*   Standard dict behavior. Correct.

**Imports**:
Only standard library. No imports needed really, but `typing` might be nice for hints, though not strictly required by prompt. I'll stick to basic python.

**Final check on "value" type**:
Prompt doesn't specify type for `value`. It's just stored.

**Final check on "key" type**:
Prompt doesn't specify type. Hashable is implied for dict keys.

**One minor thing**: `put` signature in prompt: `put(key, value, weight: int)`.
My code: `def put(self, key, value, weight: int):`. Matches.

**One minor thing**: `get` signature: `get(key, default=None)`.
My code: `def get(self, key, default=None):`. Matches.

**One minor thing**: `peek` signature: `peek(key, default=None)`.
My code: `def peek(self, key, default=None):`. Matches.

**One minor thing**: `total_weight` signature: `total_weight() -> int`.
My code: `def total_weight(self):`. Matches.

**One minor thing**: `keys` signature: `keys() -> list`.
My code: `def keys(self):`. Matches.

**One minor thing**: `len` and `in`.
My code implements `__len__` and `__contains__`. Matches.

**One minor thing**: `WeightedLRU(capacity: int)`.
My code implements `__init__`. Matches.

**Code Formatting**:
Clean, standard indentation.

**Potential Issue**: `self.total_weight` tracking.
Is it redundant? We could sum weights on demand, but maintaining it is $O(1)$ and requested by method. It must be accurate.
Updates:
- Init: 0.
- Remove node: `-= node.weight`.
- Evict node: `-= node.weight`.
- Insert node: `+= weight`.
Logic seems sound.

**Potential Issue**: `put` validation order.
Should we check weight validity before checking if key exists?
"If key is already stored, its old entry is first removed... Then... put raises ValueError... and leaves the cache completely unchanged."
Wait, the prompt says: "The weight must satisfy 1 <= weight <= capacity; otherwise put raises ValueError and leaves the cache completely unchanged."
This implies that if weight is invalid, we raise error immediately.
If weight is valid, we proceed.
If key exists, we remove old entry.
If key doesn't exist, we proceed.
So checking weight validity first is safer/cleaner, but checking after removal is also fine as long as we don't modify state if invalid.
However, if I check validity *after* removing old entry, and it turns out invalid, the cache is already modified (old entry removed). That would violate "leaves the cache completely unchanged".
So, **Weight validation must happen before any modification to the cache**.

Let's re-read carefully: "The weight must satisfy 1 <= weight <= capacity; otherwise put raises ValueError and leaves the cache completely unchanged."
This is a strict contract. If I remove the old node first, and then find weight is invalid, the cache is changed.
So I must validate `weight` at the very beginning of `put`.

Corrected `put` logic:
1. Validate `weight` ($1 \le w \le cap$). If fail, raise ValueError immediately.
2. Check if `key` in cache.
3. If yes, remove old node, update total, delete from dict.
4. Eviction loop.
5. Insert new node.

Wait, if `key` is in cache, removing it changes the cache. Is that allowed before weight check?
The prompt says: "If key is already stored, its old entry is first removed... Then, while the total weight...".
This describes the logic flow *assuming valid weight*.
The constraint about ValueError and "leaves cache unchanged" applies to the *weight check*.
So yes, validate weight first.

Let's check the wording again.
"The weight must satisfy 1 <= weight <= capacity; otherwise put raises ValueError and leaves the cache completely unchanged."
This is a condition on the `weight` argument.
"If key is already stored..." describes behavior when the call is valid (or at least weight is valid).
Actually, usually in these problems, argument validation happens first.
If I have `put("a", 1, 11)` with capacity 10.
If I remove "a" first, then check weight, I've mutated state.
So, validate weight first.

**Refined `put`**:
```python
    def put(self, key, value, weight: int):
        # 1. Validate weight first to ensure cache remains unchanged on error
        if not isinstance(weight, int) or weight < 1 or weight > self.capacity:
            raise ValueError("Weight must be between 1 and capacity inclusive")
        
        evicted_keys = []
        
        # 2. Handle existing key
        if key in self.cache:
            old_node = self.cache[key]
            self._remove(old_node)
            self.total_weight -= old_node.weight
            del self.cache[key]
        
        # 3. Evict LRU entries
        while self.total_weight + weight > self.capacity:
            lru_node = self.head.next
            if lru_node is self.tail:
                break # Should not happen given weight <= capacity check
            
            self._remove(lru_node)
            self.total_weight -= lru_node.weight
            evicted_keys.append(lru_node.key)
            del self.cache[lru_node.key]
            
        # 4. Insert new entry
        new_node = self._Node(key, value, weight)
        self._append(new_node)
        self.cache[key] = new_node
        self.total_weight += weight
        
        return evicted_keys
```
Wait, if `key` is in cache, we remove it. Then we check `total_weight + weight`.
If `key` was the only item and had weight 10 (capacity 10).
`put("a", val, 1)`.
1. Validate weight (1 <= 10). OK.
2. Remove "a". Total 0.
3. Loop: 0 + 1 <= 10. No eviction.
4. Insert "a" (w=1). Total 1.
Cache has "a" with weight 1.
This seems correct.

What if `key` is in cache, but weight is invalid?
`put("a", val, 11)` (cap 10).
1. Validate weight. Fails. Raises ValueError.
2. Cache unchanged.
Correct.

**Refined `__init__`**:
```python
    def __init__(self, capacity: int):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("Capacity must be a positive integer")
        # ...
```
Is `isinstance` check necessary? The prompt says `capacity: int`. In Python, type hints are not enforced. But raising ValueError for non-int or < 1 is safer. I'll include it.

**Refined `Node`**:
Using a nested class or just a standard class. I'll use a standard class inside the file scope or nested. Nested is slightly cleaner for encapsulation.

**Refined `keys`**:
Returns list. Order LRU to MRU.
My linked list: Head -> [LRU ... MRU] -> Tail.
Iterating `head.next` to `tail` gives LRU first.
Wait.
If I have items `a`, `b`.
`put(a)` -> `a` is MRU. List: `a`.
`put(b)` -> `b` is MRU. List: `a` (LRU), `b` (MRU).
`keys()` should return `['a', 'b']`.
My traversal: `head.next` is `a`. `a.next` is `b`. `b.next` is `tail