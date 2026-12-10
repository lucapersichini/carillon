Here's a thinking process:

1.  **Understand the Goal**: The user wants a Python class `IntervalSet` that manages a set of integers represented as sorted, disjoint half-open intervals `[start, end)`. It needs to support `add`, `remove`, `gaps`, `__contains__`, `intervals`, and `total` methods. All intervals are half-open `[start, end)`, meaning `start` is inclusive, `end` is exclusive. Intervals that touch or overlap should be merged.

2.  **Key Requirements**:
   - `IntervalSet()`: empty set
   - `add(start, end)`: adds integers in `[start, end)`, merges overlapping/touching intervals
   - `remove(start, end)`: removes integers in `[start, end)`, may split intervals
   - `gaps(start, end)`: returns list of intervals in `[start, end)` NOT in the set, sorted by start
   - `__contains__(x)`: checks if `x` is in the set
   - `intervals()`: returns list of `(start, end)` tuples, sorted, disjoint, no empty intervals
   - `total()`: returns count of integers in the set
   - Validation: `start > end` raises `ValueError`; `start == end` is allowed (no-op for add/remove, empty list for gaps)
   - Half-open intervals: `[start, end)`
   - Standard library only
   - No example usage, tests, or printing at import time

3.  **Data Structure Choice**:
   - A sorted list of tuples `(start, end)` is appropriate.
   - Since operations involve merging and splitting, maintaining the list in sorted order is necessary.
   - For efficiency, we can use `bisect` module to find insertion/deletion points, but given the constraints and typical use cases, a simple linear scan or `bisect` with list manipulation is fine. I'll stick to a sorted list of intervals.

4.  **Method Implementations**:

   *`__init__`*: Initialize with an empty list `self._intervals = []`.

   *`_validate(start, end)`*: Helper to check `start > end` and raise `ValueError`.

   *`add(start, end)`*:
   - If `start == end`, return.
   - Validate.
   - We need to insert `[start, end)` into the sorted list, merging with any overlapping or touching intervals.
   - Touching means `end == next_start` or `prev_end == start`.
   - Algorithm:
     1. Find the range of intervals that overlap or touch `[start, end)`.
     2. Compute the new merged interval: `new_start = min(start, first_interval.start)`, `new_end = max(end, last_interval.end)`.
     3. Remove those intervals from the list.
     4. Insert the new interval in the correct position.
   - Using `bisect` on the start values:
     - `idx = bisect.bisect_left(self._intervals, (start,))`
     - Check intervals before `idx` for touching/overlap: while `idx > 0` and `self._intervals[idx-1][1] >= start`: `idx -= 1`
     - Check intervals from `idx` for overlap/touching: while `idx < len(self._intervals)` and `self._intervals[idx][0] <= end`: `idx += 1`
     - Actually, a cleaner way: find all intervals that intersect or touch `[start, end)`.
     - Let's iterate carefully:
       ```python
       new_start = start
       new_end = end
       i = 0
       while i < len(self._intervals):
           s, e = self._intervals[i]
           if e <= start: # interval is completely before
               i += 1
               continue
           if s >= end: # interval is completely after
               break
           # Overlap or touch
           new_start = min(new_start, s)
           new_end = max(new_end, e)
           self._intervals.pop(i)
       self._intervals.insert(i, (new_start, new_end))
       ```
     - Wait, `pop(i)` shifts elements, so `i` stays correct for the next iteration. But `insert(i, ...)` after the loop might be wrong if we popped everything. Actually, after the loop, `i` points to the first interval that is completely after the merged range. So inserting at `i` is correct.
     - Let's trace: `self._intervals = [(1, 3), (6, 9)]`, add `(3, 4)`.
       - i=0: (1,3), e=3 <= start=3? Yes, i=1.
       - i=1: (6,9), s=6 >= end=4? Yes, break.
       - Wait, (1,3) and (3,4) touch. `e <= start` means `3 <= 3` is true, so it skips merging? But they should merge! The condition for merging/touching is `e >= start` and `s <= end`.
       - Let's fix the condition:
         ```python
         new_start = start
         new_end = end
         i = 0
         while i < len(self._intervals):
             s, e = self._intervals[i]
             if e <= start: # strictly before, no touch/overlap
                 i += 1
                 continue
             if s >= end: # strictly after, no touch/overlap
                 break
             # Overlap or touch
             new_start = min(new_start, s)
             new_end = max(new_end, e)
             self._intervals.pop(i)
         self._intervals.insert(i, (new_start, new_end))
         ```
       - Trace again: `[(1, 3), (6, 9)]`, add `(3, 4)`.
         - i=0: (1,3), e=3 <= start=3? True. i=1.
         - i=1: (6,9), s=6 >= end=4? True. break.
         - Inserts (3,4) at i=1. Result: `[(1, 3), (3, 4), (6, 9)]`. Not merged!
       - The issue: `e <= start` should be `e < start` to allow touching. Because `[1, 3)` and `[3, 4)` touch at 3, so they should merge. Half-open intervals `[a, b)` and `[b, c)` are contiguous and should be merged into `[a, c)`.
       - So condition: `if e < start: i += 1; continue`
       - Let's re-trace: `e=3 < start=3`? False. So it goes to overlap/touch block. `new_start = min(3, 1) = 1`, `new_end = max(4, 3) = 4`. Pops (1,3). i=0.
       - Next i=0: (6,9), s=6 >= end=4? True. break.
       - Inserts (1,4) at i=0. Result: `[(1, 4), (6, 9)]`. Correct.
       - What about `[(1, 5), (3, 7)]`? Overlap.
         - i=0: (1,5), e=5 < start=3? False. Overlap. new_start=1, new_end=7. Pop. i=0.
         - i=0: (3,7), e=7 < start=3? False. Overlap. new_start=1, new_end=7. Pop. i=0.
         - Wait, popping shifts, so next interval moves to i=0. But we already processed it? Actually, after popping, the list shrinks. The next interval is now at index i. We should not increment i. But we need to be careful not to process the same interval twice if we don't increment. Actually, `pop(i)` removes the current element, and the next element shifts to `i`. So we should NOT increment `i` when we pop. My loop does `continue` only when `e < start`. When overlapping, it pops and continues the while loop without incrementing `i`. That's correct.
       - Let's trace `[(1, 5), (3, 7)]` again carefully:
         - i=0: (1,5), e=5 < 3? False. Overlap. new_start=1, new_end=7. pop(0). List: `[(3, 7)]`. i stays 0.
         - i=0: (3,7), e=7 < 3? False. Overlap. new_start=1, new_end=7. pop(0). List: `[]`. i stays 0.
         - Loop ends. Insert (1,7) at 0. Correct.
       - What about `[(1, 2), (4, 5)]`, add `(2, 4)`? Touching at 2 and 4.
         - i=0: (1,2), e=2 < 2? False. Overlap/touch. new_start=1, new_end=4. pop(0). List: `[(4,5)]`. i=0.
         - i=0: (4,5), e=5 < 2? False. s=4 >= end=4? True. break.
         - Insert (1,4) at 0. List: `[(1,4), (4,5)]`. Wait, they touch at 4! Should merge to `(1,5)`.
         - The break condition `s >= end` is too strict. It should be `s > end`. Because if `s == end`, they touch and should merge.
         - Change break to: `if s > end: break`
         - Let's re-trace `[(1, 2), (4, 5)]`, add `(2, 4)`:
         - i=0: (1,2), e=2 < 2? False. Overlap. new_start=1, new_end=4. pop(0). List: `[(4,5)]`. i=0.
         - i=0: (4,5), e=5 < 2? False. s=4 > 4? False. Overlap/touch. new_start=1, new_end=5. pop(0). List: `[]`. i=0.
         - Loop ends. Insert (1,5). Correct.
       - So conditions:
         - `if e < start: i += 1; continue`
         - `if s > end: break`
         - Else: merge, pop, don't increment i.
       - This looks solid.

   *`remove(start, end)`*:
   - If `start == end`, return.
   - Validate.
   - We need to remove `[start, end)` from the set. This may split intervals.
   - Algorithm:
     - Iterate through intervals.
     - For each interval `(s, e)`:
       - If `e <= start` or `s >= end`: no overlap, keep.
       - If `s >= start` and `e <= end`: completely inside, remove entirely.
       - If `s < start` and `e > end`: split into `(s, start)` and `(end, e)`.
       - If `s < start` and `e <= end`: left part `(s, start)`.
       - If `s >= start` and `e > end`: right part `(end, e)`.
     - Since we're modifying the list while iterating, it's safer to build a new list or iterate carefully.
     - Let's use a new list `new_intervals = []`.
     - For each `(s, e)` in `self._intervals`:
       - if `e <= start` or `s >= end`: `new_intervals.append((s, e))`
       - elif `s >= start` and `e <= end`: pass (remove)
       - elif `s < start` and `e > end`: `new_intervals.append((s, start))`, `new_intervals.append((end, e))`
       - elif `s < start` and `e <= end`: `new_intervals.append((s, start))`
       - elif `s >= start` and `e > end`: `new_intervals.append((end, e))`
     - Replace `self._intervals = new_intervals`.
     - This is clean and O(N).

   *`gaps(start, end)`*:
   - If `start == end`, return `[]`.
   - Validate.
   - We need to find intervals in `[start, end)` that are NOT in the set.
   - The set holds intervals `[(s1, e1), (s2, e2), ...]`.
   - We can iterate through the set's intervals and find the gaps between them within `[start, end)`.
   - Also consider gaps before the first interval and after the last interval within the range.
   - Algorithm:
     - `current = start`
     - `result = []`
     - For each `(s, e)` in `self._intervals`:
       - If `e <= start`: continue (interval is before range)
       - If `s >= end`: break (interval is after range)
       - If `s > current`: gap found from `current` to `min(s, end)`
         - `result.append((current, min(s, end)))`
       - `current = max(current, e)`
     - After loop, if `current < end`: `result.append((current, end))`
     - Return `result`.
   - Let's trace with example: `intervals = [(1, 4), (6, 9)]`, `gaps(0, 10)`
     - current = 0
     - i=0: (1,4). e=4 <= 0? No. s=1 >= 10? No. s=1 > current=0? Yes. gap (0, min(1,10)) -> (0,1). result=[(0,1)]. current = max(0,4)=4.
     - i=1: (6,9). e=9 <= 0? No. s=6 >= 10? No. s=6 > current=4? Yes. gap (4, min(6,10)) -> (4,6). result=[(0,1), (4,6)]. current = max(4,9)=9.
     - Loop ends. current=9 < 10? Yes. gap (9, 10). result=[(0,1), (4,6), (9,10)]. Correct.
   - Another trace: `intervals = [(2, 5)]`, `gaps(0, 10)`
     - current=0
     - i=0: (2,5). s=2 > 0? Yes. gap (0,2). current=5.
     - Loop ends. current=5 < 10? Yes. gap (5,10). result=[(0,2), (5,10)]. Correct.
   - Edge case: `intervals = [(0, 10)]`, `gaps(0, 10)` -> current=0, s=0 > 0? No. current=10. Loop ends. current < 10? No. result=[]. Correct.
   - This works perfectly.

   *`__contains__(x)`*:
   - Check if `x` is in any interval.
   - Since intervals are sorted and disjoint, we can use `bisect` or linear scan.
   - `bisect_right` on start values gives index `i`. Check if `i > 0` and `self._intervals[i-1][0] <= x < self._intervals[i-1][1]`.
   - Or just linear scan since it's simple. But `bisect` is O(log N).
   - Let's use `bisect`:
     ```python
     import bisect
     idx = bisect.bisect_right(self._intervals, (x,))
     if idx > 0:
         s, e = self._intervals[idx-1]
         return s <= x < e
     return False
     ```
   - Wait, `bisect_right` on tuples compares element-wise. `(x,)` vs `(s, e)`. If `x == s`, `bisect_right` puts it after. So `idx-1` will have `s <= x`. If `x < s`, `idx` will be 0 or point to an interval with `s > x`. So `idx-1` will have `s > x`, so `s <= x` fails. Correct.
   - Example: intervals `[(1, 3), (6, 9)]`, x=3. `bisect_right` of `(3,)` in `[(1,3), (6,9)]` -> index 1 (since (3,) > (1,3) and (3,) < (6,9)? Wait, tuple comparison: (3,) vs (1,3) -> 3>1, so (3,) > (1,3). (3,) vs (6,9) -> 3<6, so (3,) < (6,9). So idx=1. `idx-1`=0. `s=1, e=3`. `1 <= 3 < 3` -> False. Correct.
   - x=2: `bisect_right` of (2,) -> idx=1. `s=1, e=3`. `1 <= 2 < 3` -> True. Correct.
   - x=0: `bisect_right` of (0,) -> idx=0. `idx>0` False. Correct.
   - x=6: `bisect_right` of (6,) -> idx=2. `idx-1`=1. `s=6, e=9`. `6 <= 6 < 9` -> True. Correct.
   - x=9: `bisect_right` of (9,) -> idx=2. `idx-1`=1. `s=6, e=9`. `6 <= 9 < 9` -> False. Correct.
   - Works.

   *`intervals()`*:
   - Return a copy of `self._intervals`. Since it's a list of tuples, `list(self._intervals)` is fine. Or `self._intervals[:]`.

   *`total()`*:
   - Sum of `end - start` for each interval.
   - `sum(e - s for s, e in self._intervals)`

5.  **Refine & Check Edge Cases**:
   - `start > end` raises `ValueError`. I'll add a helper `_check(start, end)`.
   - `start == end` allowed. `add` and `remove` do nothing. `gaps` returns `[]`. My implementations handle this naturally if I add early returns or let them run. I'll add explicit checks for clarity and efficiency.
   - Merging logic in `add`: I'll double-check the loop logic.
     ```python
     def add(self, start, end):
         if start == end:
             return
         if start > end:
             raise ValueError("start must be <= end")
         new_start, new_end = start, end
         i = 0
         while i < len(self._intervals):
             s, e = self._intervals[i]
             if e < start:
                 i += 1
                 continue
             if s > end:
                 break
             new_start = min(new_start, s)
             new_end = max(new_end, e)
             self._intervals.pop(i)
         self._intervals.insert(i, (new_start, new_end))
     ```
     Wait, what if `self._intervals` is empty? `while i < len(...)` -> 0 < 0 False. Loop doesn't run. `insert(0, (start, end))`. Correct.
     What if intervals are `[(1, 2), (4, 5)]` and we add `(2, 4)`?
     - i=0: (1,2), e=2 < 2? False. s=1 > 4? False. new_start=1, new_end=4. pop(0). List: `[(4,5)]`. i=0.
     - i=0: (4,5), e=5 < 2? False. s=4 > 4? False. new_start=1, new_end=5. pop(0). List: `[]`. i=0.
     - Loop ends. insert(0, (1,5)). Correct.
     - What if `[(1, 5)]` and add `(2, 3)`?
     - i=0: (1,5), e=5 < 2? False. s=1 > 3? False. new_start=1, new_end=5. pop(0). List: `[]`. i=0.
     - insert(0, (1,5)). Correct.
     - What if `[(1, 2), (3, 4)]` and add `(2, 3)`?
     - i=0: (1,2), e=2 < 2? False. s=1 > 3? False. new_start=1, new_end=3. pop(0). List: `[(3,4)]`. i=0.
     - i=0: (3,4), e=4 < 2? False. s=3 > 3? False. new_start=1, new_end=4. pop(0). List: `[]`. i=0.
     - insert(0, (1,4)). Correct.
     - Logic seems robust.

   - `remove` logic:
     ```python
     def remove(self, start, end):
         if start == end:
             return
         if start > end:
             raise ValueError("start must be <= end")
         new_intervals = []
         for s, e in self._intervals:
             if e <= start or s >= end:
                 new_intervals.append((s, e))
             elif s >= start and e <= end:
                 pass
             elif s < start and e > end:
                 new_intervals.append((s, start))
                 new_intervals.append((end, e))
             elif s < start and e <= end:
                 new_intervals.append((s, start))
             elif s >= start and e > end:
                 new_intervals.append((end, e))
         self._intervals = new_intervals
     ```
     This is O(N) and correct. Handles all cases.

   - `gaps` logic:
     ```python
     def gaps(self, start, end):
         if start == end:
             return []
         if start > end:
             raise ValueError("start must be <= end")
         result = []
         current = start
         for s, e in self._intervals:
             if e <= start:
                 continue
             if s >= end:
                 break
             if s > current:
                 result.append((current, min(s, end)))
             current = max(current, e)
         if current < end:
             result.append((current, end))
         return result
     ```
     Correct.

   - `__contains__`:
     ```python
     def __contains__(self, x):
         idx = bisect.bisect_right(self._intervals, (x,))
         if idx > 0:
             s, e = self._intervals[idx-1]
             return s <= x < e
         return False
     ```
     Correct.

   - `intervals`:
     ```python
     def intervals(self):
         return list(self._intervals)
     ```
     Correct.

   - `total`:
     ```python
     def total(self):
         return sum(e - s for s, e in self._intervals)
     ```
     Correct.

6.  **Imports & Structure**:
   - Need `import bisect` at the top.
   - Class definition.
   - All methods as specified.
   - No extra code.

   Let's assemble and double-check everything.
   One minor thing: `bisect` module is standard library.
   The problem says "standard library only".
   I'll put `import bisect` inside the class or at module level. Module level is fine.

   Check `add` again for potential infinite loop or index error? No, `pop(i)` reduces length, `i` stays same, loop condition `i < len` handles it.
   Check `remove` for potential empty list? Yes, works.
   Check `gaps` for empty list? `current=start`, loop doesn't run, `current < end` -> appends `(start, end)`. Correct.
   Check `__contains__` for empty list? `idx=0`, returns False. Correct.
   Check `total` for empty list? `sum` of empty is 0. Correct.
   Check `intervals` for empty list? Returns `[]`. Correct.

   One detail: `add` and `remove` raise `ValueError` if `start > end`. I'll add a helper `_validate(start, end)` to avoid repetition.
   Actually, I'll just inline it or use a helper. Helper is cleaner.

   Let's write it out carefully.

   ```python
   import bisect

   class IntervalSet:
       def __init__(self):
           self._intervals = []

       def _validate(self, start, end):
           if start > end:
               raise ValueError("start must be <= end")

       def add(self, start, end):
           if start == end:
               return
           self._validate(start, end)
           new_start, new_end = start, end
           i = 0
           while i < len(self._intervals):
               s, e = self._intervals[i]
               if e < start:
                   i += 1
                   continue
               if s > end:
                   break
               new_start = min(new_start, s)
               new_end = max(new_end, e)
               self._intervals.pop(i)
           self._intervals.insert(i, (new_start, new_end))

       def remove(self, start, end):
           if start == end:
               return
           self._validate(start, end)
           new_intervals = []
           for s, e in self._intervals:
               if e <= start or s >= end:
                   new_intervals.append((s, e))
               elif s >= start and e <= end:
                   pass
               elif s < start and e > end:
                   new_intervals.append((s, start))
                   new_intervals.append((end, e))
               elif s < start and e <= end:
                   new_intervals.append((s, start))
               elif s >= start and e > end:
                   new_intervals.append((end, e))
           self._intervals = new_intervals

       def gaps(self, start, end):
           if start == end:
               return []
           self._validate(start, end)
           result = []
           current = start
           for s, e in self._intervals:
               if e <= start:
                   continue
               if s >= end:
                   break
               if s > current:
                   result.append((current, min(s, end)))
               current = max(current, e)
           if current < end:
               result.append((current, end))
           return result

       def __contains__(self, x):
           idx = bisect.bisect_right(self._intervals, (x,))
           if idx > 0:
               s, e = self._intervals[idx-1]
               return s <= x < e
           return False

       def intervals(self):
           return list(self._intervals)

       def total(self):
           return sum(e - s for s, e in self._intervals)
   ```

   Let's test mentally with the example:
   `s = IntervalSet()`
   `s.add(1, 3)` -> `[(1, 3)]`
   `s.add(6, 9)` -> `[(1, 3), (6, 9)]`
   `s.add(3, 4)` -> merges (1,3) and (3,4) -> `[(1, 4), (6, 9)]`
   `s.intervals()` -> `[(1, 4), (6, 9)]`
   `s.total()` -> `(4-1) + (9-6) = 3 + 3 = 6`
   `s.gaps(0, 10)` -> `[(0, 1), (4, 6), (9, 10)]`
   Matches example exactly.

   Check `remove` example: `remove(3, 5)` from `(1, 8)` -> `(1, 3)` and `(5, 8)`.
   `s._intervals = [(1, 8)]`
   `s.remove(3, 5)`
   - s=1, e=8. e<=3? F. s>=5? F. s>=3 and e<=5? F. s<3 and e>5? T. -> append (1,3), (5,8).
   - `self._intervals = [(1, 3), (5, 8)]`. Correct.

   Check `__contains__`:
   `s = IntervalSet()`
   `s.add(1, 3)`
   `1 in s` -> True
   `3 in s` -> False
   `0 in s` -> False
   Correct.

   Check `gaps` edge: `gaps(0, 0)` -> returns `[]`. Correct.
   Check `add` with `start > end` -> raises ValueError. Correct.
   Check `add` with `start == end` -> returns. Correct.

   One minor point: `bisect` module import. I'll put it at the top.
   The problem says "standard library only", so `import bisect` is fine.
   Should I use `bisect` inside `__contains__` or just linear scan? Linear scan is O(N), bisect is O(log N). Given it's a set of intervals, bisect is better. I'll keep it.

   Wait, `bisect.bisect_right(self._intervals, (x,))` works because tuples are compared lexicographically. `(x,)` vs `(s, e)`. If `x < s`, `(x,) < (s,)`, so `bisect_right` returns index where `(x,)` would be inserted to keep order. If `x == s`, `(x,) > (s,)` because `(x,)` has length 1 and `(s,)` has length 2? Actually, Python compares element by element. `(3,)` vs `(3, 5)`: first elements equal, then `(3,)` is shorter, so `(3,) < (3, 5)`. Wait, let's verify:
   `(3,) < (3, 5)` -> True in Python.
   So `bisect_right` of `(3,)` in `[(1, 3), (3, 5)]`?
   `(3,)` vs `(1, 3)`: 3 > 1 -> `(3,) > (1, 3)`
   `(3,)` vs `(3, 5)`: 3 == 3, then `(3,)` is shorter -> `(3,) < (3, 5)`
   So `bisect_right` returns index 1. `idx-1` = 0. `s=1, e=3`. `1 <= 3 < 3` -> False. Correct.
   What if `x=2`? `(2,)` vs `(1, 3)`: 2 > 1 -> `(2,) > (1, 3)`. `(2,)` vs `(3, 5)`: 2 < 3 -> `(2,) < (3, 5)`. `bisect_right` returns 1. `idx-1`=0. `s=1, e=3`. `1 <= 2 < 3` -> True. Correct.
   What if `x=0`? `(0,)` vs `(1, 3)`: 0 < 1 -> `(0,) < (1, 3)`. `bisect_right` returns 0. `idx>0` False. Correct.
   So `bisect` works correctly with tuple comparison in Python.

   One thing: `self._intervals` is a list of tuples. `bisect` works on lists of comparable items. Tuples are comparable. So it's fine.

   All methods match signature.
   I'll wrap it in a single code block.
   Check constraints: "never an empty interval, never two intervals that overlap or touch" - maintained by `add` and `remove`.
   "sorted by start" - maintained.
   "standard library only" - yes.
   "no example usage, no tests, no input() or printing at import time" - yes.

   Final check of the code structure:
   ```python
   import bisect

   class IntervalSet:
       def __init__(self):
           self._intervals = []

       def _validate(self, start, end):
           if start > end:
               raise ValueError("start must be <= end")

       def add(self, start, end):
           if start == end:
               return
           self._validate(start, end)
           new_start, new_end = start, end
           i = 0
           while i < len(self._intervals):
               s, e = self._intervals[i]
               if e < start:
                   i += 1
                   continue
               if s > end:
                   break
               new_start = min(new_start, s)
               new_end = max(new_end, e)
               self._intervals.pop(i)
           self._intervals.insert(i, (new_start, new_end))

       def remove(self, start, end):
           if start == end:
               return
           self._validate(start, end)
           new_intervals = []
           for s, e in self._intervals:
               if e <= start or s >= end:
                   new_intervals.append((s, e))
               elif s >= start and e <= end:
                   pass
               elif s < start and e > end:
                   new_intervals.append((s, start))
                   new_intervals.append((end, e))
               elif s < start and e <= end:
                   new_intervals.append((s, start))
               elif s >= start and e > end:
                   new_intervals.append((end, e))
           self._intervals = new_intervals

       def gaps(self, start, end):
           if start == end:
               return []
           self._validate(start, end)
           result = []
           current = start
           for s, e in self._intervals:
               if e <= start:
                   continue
               if s >= end:
                   break
               if s > current:
                   result.append((current, min(s, end)))
               current = max(current, e)
           if current < end:
               result.append((current, end))
           return result

       def __contains__(self, x):
           idx = bisect.bisect_right(self._intervals, (x,))
           if idx > 0:
               s, e = self._intervals[idx-1]
               return s <= x < e
           return False

       def intervals(self):
           return list(self._intervals)

       def total(self):
           return sum(e - s for s, e in self._intervals)
   ```

   One minor consideration: `bisect` might not be strictly necessary, but it's fine. I'll keep it.
   Could `add` be optimized? It's O(N) due to list pop/insert, which is fine for this problem. The problem doesn't