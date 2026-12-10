The user wants a Python function `windows(iterable, size: int, step: int = 1)` that returns an iterator over sliding windows of a given size and step.

Key requirements:
1.  **Input**: `iterable` (any iterable), `size` (int), `step` (int, default 1).
2.  **Output**: An iterator yielding tuples of length `size`.
3.  **Window logic**:
    *   Windows are consecutive items.
    *   Start positions: 0, step, 2*step, ...
    *   If `step > size`, items between windows are skipped.
    *   Only complete windows are produced (must have `size` items).
4.  **Laziness**:
    *   `windows(...)` call must not consume items.
    *   Iteration must be lazy.
    *   Taking the $k$-th window (0-indexed) should consume items up to the end of that window.
    *   Specifically, for the first window (start index 0), it consumes `size` items. For the second window (start index `step`), it consumes `step` more items (total `step + size`), etc.
    *   Wait, the prompt says: "taking a window reads items only up to that window's last item".
    *   Let's check the examples.
    *   `list(windows([1, 2, 3, 4, 5], 2))` -> `[(1, 2), (2, 3), (3, 4), (4, 5)]`.
        *   Window 0: indices 0, 1. Consumes 2 items.
        *   Window 1: indices 1, 2. Consumes 1 more item (index 2).
        *   Window 2: indices 2, 3. Consumes 1 more item (index 3).
        *   Window 3: indices 3, 4. Consumes 1 more item (index 4).
    *   `list(windows(range(7), 3, 2))` -> `[(0, 1, 2), (2, 3, 4), (4, 5, 6)]`.
        *   Window 0: indices 0, 1, 2. Consumes 3 items.
        *   Window 1: indices 2, 3, 4. Start index is 2. Previous window ended at 2. So we need items at 3, 4. Consumes 2 more items.
        *   Window 2: indices 4, 5, 6. Start index is 4. Previous window ended at 4. So we need items at 5, 6. Consumes 2 more items.
    *   `list(windows("abcdefg", 2, 3))` -> `[('a', 'b'), ('d', 'e')]`.
        *   Window 0: indices 0, 1. Consumes 2 items.
        *   Window 1: indices 3, 4. Start index is 3. Previous window ended at 1. We need to skip indices 2, and consume 3, 4.
        *   Wait, "taking a window reads items only up to that window's last item".
        *   If I ask for the second window (start index 3), I need items at 3 and 4. The iterator must advance from index 1 to index 4.
        *   Does it consume index 2? Yes, to get to index 3, it must pass index 2.
        *   So, to get window starting at $k \cdot step$, we need to consume items up to index $k \cdot step + size - 1$.
5.  **Validation**:
    *   Raise `ValueError` if `size < 1` or `step < 1`.
    *   Raise it when `windows(...)` is called, not later.
6.  **Constraints**:
    *   Standard library only.
    *   No example usage, tests, etc.
    *   One code block.

**Implementation Strategy**:

Since `iterable` can be a one-shot iterator or endless generator, we cannot convert it to a list or index it. We must consume it sequentially.

We need to maintain the state of the current window.
A common pattern for sliding windows is using `collections.deque` with `maxlen=size`.
However, `deque` consumes items as we append them.
If we use a deque, we can append items one by one. When the deque is full, we yield it.
But we need to handle the `step` logic.
If `step == 1`, standard sliding window.
If `step > 1`, we need to skip items.

Let's look at the consumption requirement again.
"taking a window reads items only up to that window's last item".
This implies that if we are generating windows sequentially, we just keep consuming from the iterator.
However, if the user iterates through the windows, they are asking for them one by one.
If `step > size`, say `size=2, step=3`.
Window 0: indices 0, 1.
Window 1: indices 3, 4.
To get Window 1, we must consume index 2 (which is skipped) and then indices 3, 4.
So the iterator must advance past index 2.
This is consistent with just consuming items from the underlying iterator.

Let's refine the logic.
We have an iterator `it`.
We need to produce windows starting at indices $0, step, 2*step, \dots$.
Let's track the current index in the iterable (conceptually).
Actually, we don't need to track the index explicitly if we just manage the buffer.

Let's use a buffer (list or deque) to hold the current window elements.
Since we need to yield tuples, a list is fine, or we can just collect items.

Algorithm:
1.  Check `size` and `step` validity. Raise ValueError if needed.
2.  Create an iterator from `iterable`.
3.  We need to fetch items.
    *   To produce the first window (start index 0), we need `size` items.
    *   To produce the next window (start index `step`), we need to advance the iterator by `step` positions relative to the start of the previous window?
    *   Wait, the windows overlap or are disjoint based on `step` vs `size`.
    *   Window $k$ starts at index $k \cdot step$.
    *   Window $k$ ends at index $k \cdot step + size - 1$.
    *   Window $k+1$ starts at index $(k+1) \cdot step = k \cdot step + step$.
    *   Difference in start indices is `step`.
    *   Difference in end indices is `step`.
    *   So, to move from window $k$ to window $k+1$, we need to advance the iterator by `step` items?
    *   Let's check.
    *   Window 0: items at $0, \dots, size-1$.
    *   Window 1: items at $step, \dots, step+size-1$.
    *   If we have consumed up to $size-1$ (end of Window 0), to get to start of Window 1 (index $step$), we need to consume items from index $size$ up to $step-1$ (if $step > size$) or just continue if $step \le size$?
    *   Actually, if we just keep a buffer of the last `size` items, we can slide it.
    *   But if `step > size`, we need to discard items from the buffer or just skip them?
    *   Actually, if `step > size`, the windows are disjoint.
    *   Window 0: $[0, size-1]$.
    *   Window 1: $[step, step+size-1]$.
    *   Items between $size-1$ and $step$ (exclusive) are skipped.
    *   So, if we maintain a buffer of size `size`, when we move to the next window, we might need to discard old items if the window has moved past them.
    *   However, standard sliding window logic (deque with maxlen) keeps the most recent `size` items.
    *   If `step > size`, the new window starts at index `step`. The old window ended at `size-1`.
    *   The items at indices $0, \dots, step-1$ are no longer needed for the *next* window?
    *   Wait, the next window needs items starting at `step`.
    *   If we use a deque of size `size`, it holds items $[i-size+1, \dots, i]$.
    *   When we are at index $size-1$ (end of window 0), deque has $[0, \dots, size-1]$.
    *   We yield it.
    *   Now we want window 1 starting at `step`.
    *   We need to advance iterator to index `step`.
    *   Current iterator position is after $size-1$.
    *   We need to consume items from $size$ to $step-1$ (if $step > size$) or just continue?
    *   Actually, if we just consume items one by one and update the buffer, it's easier.
    *   But we need to yield specific windows.
    *   If we just consume items one by one, we can't easily "jump" to index `step` without consuming intermediate items.
    *   But consuming intermediate items is required anyway to reach index `step` (unless we seek, which iterators don't support).
    *   So, the strategy "consume items one by one, update buffer, yield when buffer is full and position matches window start" seems viable.

Let's trace:
`size=2, step=3`. Iterable: `a, b, c, d, e, f`.
Iterator `it`.
Current index `i` (0-based).
Buffer `buf` (list or deque).

Loop:
1.  Get next item `x` from `it`.
2.  Append `x` to `buf`.
3.  Increment `i`.
4.  Check if we should yield.
    *   We yield a window if `buf` has `size` items AND the current item `x` is the last item of a valid window.
    *   A window ending at index `i` starts at `i - size + 1`.
    *   Is `i - size + 1` a multiple of `step`?
    *   i.e., `(i - size + 1) % step == 0`?
    *   Let's check.
    *   Window 0 ends at `size - 1`. Start index 0. $0 \% step == 0$. Correct.
    *   Window 1 ends at `step + size - 1`. Start index `step`. `(step + size - 1 - size + 1) % step` = `step % step` = 0. Correct.
    *   Window $k$ ends at $k \cdot step + size - 1$. Start index $k \cdot step$.
    *   Condition: `(end_index - size + 1) % step == 0`.
    *   Also need to ensure we only yield if we have enough items (buffer size == size).

Wait, there's a catch.
If `step > size`, say `size=2, step=3`.
Items: `a, b, c, d, e`.
i=0, item=a, buf=[a].
i=1, item=b, buf=[a, b]. Size=2. End index 1. Start index 0. $0 \% 3 == 0$. Yield (a, b).
i=2, item=c, buf=[b, c] (if using deque maxlen=2) or [a, b, c] (if list).
If list: buf=[a, b, c]. Size 3.
End index 2. Start index 1. $1 \% 3 \ne 0$. Don't yield.
i=3, item=d, buf=[a, b, c, d].
End index 3. Start index 2. $2 \% 3 \ne 0$.
i=4, item=e, buf=[a, b, c, d, e].
End index 4. Start index 3. $3 \% 3 == 0$. Yield (d, e)?
Wait, the window should be (d, e).
But if we keep a list of all items, we can slice it.
But keeping all items is not lazy/memory efficient for large iterables?
Actually, we only need the last `size` items.
If we use a deque with `maxlen=size`, it automatically discards old items.
Let's trace with deque maxlen=2.
Items: `a, b, c, d, e`.
i=0, item=a, buf=[a].
i=1, item=b, buf=[a, b]. End index 1. Start index 0. $0 \% 3 == 0$. Yield (a, b).
i=2, item=c, buf=[b, c]. End index 2. Start index 1. $1 \% 3 \ne 0$.
i=3, item=d, buf=[c, d]. End index 3. Start index 2. $2 \% 3 \ne 0$.
i=4, item=e, buf=[d, e]. End index 4. Start index 3. $3 \% 3 == 0$. Yield (d, e).
This works perfectly.

What if `step < size`?
`size=3, step=2`. Iterable `0..6`.
i=0, item=0, buf=[0].
i=1, item=1, buf=[0, 1].
i=2, item=2, buf=[0, 1, 2]. End index 2. Start index 0. $0 \% 2 == 0$. Yield (0, 1, 2).
i=3, item=3, buf=[1, 2, 3]. End index 3. Start index 1. $1 \% 2 \ne 0$.
i=4, item=4, buf=[2, 3, 4]. End index 4. Start index 2. $2 \% 2 == 0$. Yield (2, 3, 4).
i=5, item=5, buf=[3, 4, 5]. End index 5. Start index 3. $3 \% 2 \ne 0$.
i=6, item=6, buf=[4, 5, 6]. End index 6. Start index 4. $4 \% 2 == 0$. Yield (4, 5, 6).
Result: `[(0, 1, 2), (2, 3, 4), (4, 5, 6)]`.
Matches example `list(windows(range(7), 3, 2))`.

What if `step` is large?
`size=2, step=3`.
We saw it works.

What if `size` is large?
`size=3, step=1`.
i=0, buf=[0].
i=1, buf=[0, 1].
i=2, buf=[0, 1, 2]. End 2. Start 0. $0 \% 1 == 0$. Yield.
i=3, buf=[1, 2, 3]. End 3. Start 1. $1 \% 1 == 0$. Yield.
Works.

Is there any case where this logic fails?
The condition `(i - size + 1) % step == 0` checks if the start index is a multiple of `step`.
Since we start at index 0, the first window starts at 0.
Subsequent windows start at `step`, `2*step`, etc.
The end index of a window starting at $k \cdot step$ is $k \cdot step + size - 1$.
So checking `(end_index - size + 1) % step == 0` is equivalent to checking if the start index is a multiple of `step`.
This logic seems sound.

However, there is a constraint: "Only complete windows are produced".
If the iterable ends before a window is complete, we shouldn't yield it.
With the deque approach, the buffer only contains `size` items if we have seen at least `size` items.
If `len(buf) < size`, we can't yield.
So the condition should be: `len(buf) == size` AND `(i - size + 1) % step == 0`.
Wait, `i` is the index of the *current* item (0-based).
If `len(buf) == size`, it means we have processed at least `size` items.
The indices processed are $0, \dots, i$.
The buffer contains items at indices $i-size+1, \dots, i$.
So the start index is indeed $i - size + 1$.
So the check is correct.

Wait, check the "taking a window reads items only up to that window's last item" requirement.
In my logic, to yield a window ending at index $i$, I must have consumed item $i$.
So yes, it reads up to the last item.
Does it read *only* up to the last item?
It reads items sequentially.
If I ask for the first window, it consumes items $0$ to $size-1$.
If I ask for the second window, it consumes items $size$ to $step+size-1$.
Wait, if `step > size`, say `size=2, step=3`.
Window 0 ends at 1. Consumed 0, 1.
Window 1 ends at 4. Consumed 2, 3, 4.
Total consumed 0..4.
Is it possible to optimize?
If `step > size`, we are skipping items.
In the deque approach, we consume items 2 and 3 to update the buffer, even though they are not part of the window (window 1 is items 3, 4).
Wait, window 1 is indices 3, 4.
Item 2 is index 2.
Item 3 is index 3.
Item 4 is index 4.
Deque maxlen=2.
After yielding window 0 (items 0, 1), buffer is `[0, 1]`.
Next item is 2 (index 2).
Append 2. Buffer becomes `[1, 2]` (since maxlen=2, 0 is dropped).
Next item is 3 (index 3).
Append 3. Buffer becomes `[2, 3]`.
Next item is 4 (index 4).
Append 4. Buffer becomes `[3, 4]`.
Check condition: end index 4. Start index $4-2+1 = 3$. $3 \% 3 == 0$. Yield `[3, 4]`.
So we consumed item 2. Item 2 is not in the window.
Is this allowed?
"taking a window reads items only up to that window's last item".
It doesn't say "reads *only* the items in the window". It says "reads items only up to that window's last item".
This implies we cannot read item 5 if we are looking for window ending at 4.
But reading item 2 (which is before item 4) is necessary to reach item 4 in a stream.
So consuming item 2 is fine.
Actually, if `step > size`, we *must* consume the skipped items to get to the next window's start.
Unless we could skip them, but iterators don't support skipping without consuming.
So the deque approach is optimal for lazy consumption.

Wait, is there a case where we consume *more* than necessary?
Suppose `size=2, step=100`.
Window 0: indices 0, 1.
Window 1: indices 100, 101.
To get Window 1, we must consume items 2 through 101.
The deque approach consumes them one by one.
Is there a way to avoid consuming 2..99?
No, because it's an iterator. We have to pull them out to get to 100.
So the deque approach is correct.

One detail: `collections.deque` is in standard library.
Is it faster or better than a list?
List append is O(1). Popping from front is O(N).
Deque append is O(1), popleft is O(1).
So deque is better for sliding window.

Wait, the prompt says "iterable may be ... an endless generator".
If it's endless, the loop will run forever, which is expected for an iterator.
But we need to handle `StopIteration` gracefully.
The `for item in it` loop handles `StopIteration` automatically.

Let's double check the `ValueError` requirement.
"Raise ValueError if size < 1 or step < 1, and raise it when windows(...) is called, not later when iteration starts."
So validation must happen inside `windows` function body, before returning the iterator.

Let's refine the implementation details.
Function signature: `def windows(iterable, size: int, step: int = 1):`

```python
from collections import deque

def windows(iterable, size: int, step: int = 1):
    if size < 1 or step < 1:
        raise ValueError("size and step must be >= 1")
    
    it = iter(iterable)
    buf = deque(maxlen=size)
    
    # We need to track the index of the current item to check window start position.
    # However, tracking index explicitly might be slightly overhead, but necessary.
    # Or we can track how many items we've seen.
    
    # Let's use a counter for the index.
    # Actually, we don't need the absolute index if we track the position relative to window starts?
    # No, because step might not divide size.
    # We need to know if (current_index - size + 1) is divisible by step.
    
    # Let's just keep a counter.
    index = 0
    
    for item in it:
        buf.append(item)
        index += 1
        
        # Check if we have a full window
        if len(buf) == size:
            # Current item is at index (index - 1)
            # Window start index is (index - 1) - size + 1 = index - size
            start_index = index - size
            if start_index % step == 0:
                yield tuple(buf)
```

Let's trace `size=2, step=3`, items `a, b, c, d, e`.
`index` starts 0.
1. item `a`. `buf`=[`a`]. `index`=1. `len`=1 != 2.
2. item `b`. `buf`=[`a`, `b`]. `index`=2. `len`=2. `start_index` = 2 - 2 = 0. $0 \% 3 == 0$. Yield (`a`, `b`).
3. item `c`. `buf`=[`b`, `c`]. `index`=3. `len`=2. `start_index` = 3 - 2 = 1. $1 \% 3 \ne 0$.
4. item `d`. `buf`=[`c`, `d`]. `index`=4. `len`=2. `start_index` = 4 - 2 = 2. $2 \% 3 \ne 0$.
5. item `e`. `buf`=[`d`, `e`]. `index`=5. `len`=2. `start_index` = 5 - 2 = 3. $3 \% 3 == 0$. Yield (`d`, `e`).
Result: `[('a', 'b'), ('d', 'e')]`. Correct.

Trace `size=3, step=2`, items `0..6`.
1. `0`. `buf`=[0]. `idx`=1.
2. `1`. `buf`=[0, 1]. `idx`=2.
3. `2`. `buf`=[0, 1, 2]. `idx`=3. `len`=3. `start`=3-3=0. $0\%2==0$. Yield (0,1,2).
4. `3`. `buf`=[1, 2, 3]. `idx`=4. `len`=3. `start`=4-3=1. $1\%2!=0$.
5. `4`. `buf`=[2, 3, 4]. `idx`=5. `len`=3. `start`=5-3=2. $2\%2==0$. Yield (2,3,4).
6. `5`. `buf`=[3, 4, 5]. `idx`=6. `len`=3. `start`=6-3=3. $3\%2!=0$.
7. `6`. `buf`=[4, 5, 6]. `idx`=7. `len`=3. `start`=7-3=4. $4\%2==0$. Yield (4,5,6).
Result: `[(0, 1, 2), (2, 3, 4), (4, 5, 6)]`. Correct.

Trace `size=2, step=1`, items `1..5`.
1. `1`. `buf`=[1]. `idx`=1.
2. `2`. `buf`=[1, 2]. `idx`=2. `len`=2. `start`=0. $0\%1==0$. Yield (1, 2).
3. `3`. `buf`=[2, 3]. `idx`=3. `len`=2. `start`=1. $1\%1==0$. Yield (2, 3).
...
Result: `[(1, 2), (2, 3), (3, 4), (4, 5)]`. Correct.

Trace `size=3, step=1`, items `1, 2`.
1. `1`. `buf`=[1]. `idx`=1.
2. `2`. `buf`=[1, 2]. `idx`=2.
End of iterable.
No yield.
Result: `[]`. Correct.

Trace `size=1, step=1`.
Items `a, b`.
1. `a`. `buf`=[a]. `idx`=1. `len`=1. `start`=0. Yield (a).
2. `b`. `buf`=[b]. `idx`=2. `len`=1. `start`=1. Yield (b).
Result: `[(a), (b)]`. Correct.

Trace `size=1, step=2`.
Items `a, b, c, d`.
1. `a`. `buf`=[a]. `idx`=1. `len`=1. `start`=0. $0\%2==0$. Yield (a).
2. `b`. `buf`=[b]. `idx`=2. `len`=1. `start`=1. $1\%2!=0$.
3. `c`. `buf`=[c]. `idx`=3. `len`=1. `start`=2. $2\%2==0$. Yield (c).
4. `d`. `buf`=[d]. `idx`=4. `len`=1. `start`=3. $3\%2!=0$.
Result: `[(a), (c)]`.
Wait, windows of size 1 starting at 0, 2, 4...
Indices: 0, 2, 4...
Items at 0 is 'a'. Item at 2 is 'c'.
Correct.

Wait, check the "skipped items" logic again.
If `step > size`, items between windows are skipped.
Example `size=2, step=3`.
Window 0: indices 0, 1.
Window 1: indices 3, 4.
Item at index 2 is skipped.
In my trace:
Item 2 (index 2) was consumed.
It updated the buffer.
But it was not yielded.
Is this "skipping"?
The prompt says: "when step > size the items between two windows are skipped."
This usually means they are not part of the output.
But physically, in an iterator, they must be consumed to reach the next window.
The phrasing "skipped" likely refers to the logical view (they are not included in any window tuple).
However, there is a potential interpretation: "skipped" might mean we don't even look at them?
But with an iterator, you can't look at item 4 without passing item 2.
Unless the iterable supports seeking, but it doesn't.
So "skipped" must mean "not included in the result".
Wait, maybe there's a trick?
"iterable may be ... an endless generator".
If it's a generator, you can't skip items without consuming them.
So the interpretation holds.

Wait, is there any ambiguity about "taking a window reads items only up to that window's last item"?
If I have `size=2, step=3`.
I call `next()` on the iterator returned by `windows`.
It yields `(a, b)`.
I called `next()` again.
It yields `(d, e)`.
To do this, the internal iterator must have consumed `c` (index 2).
So the "window" `(d, e)` was produced after consuming `c`.
Is `c` part of the window? No.
But it was read.
The requirement "taking a window reads items only up to that window's last item" is satisfied because we didn't read `f` (index 5) before yielding `(d, e)`.
We read up to index 4.
So it's fine.

One edge case: `size` is very large, `step` is small.
We just buffer items.
Memory usage is O(size).
This is acceptable.

Another edge case: `iterable` is empty.
Loop doesn't run. Returns empty iterator. Correct.

Another edge case: `iterable` has fewer than `size` items.
Loop runs, `len(buf)` never reaches `size`. No yields. Correct.

What about `step` validation?
If `step < 1`, raise ValueError.
If `size < 1`, raise ValueError.
The prompt says "raise it when windows(...) is called".
So:
```python
def windows(iterable, size: int, step: int = 1):
    if size < 1 or step < 1:
        raise ValueError("...")
    ...
```
This is correct.

Wait, `collections.deque` import.
Standard library only. `collections` is standard.

Is there any performance concern?
Using `deque` is efficient.
Using `tuple(buf)` creates a new tuple each time.
Since `buf` is a deque, `tuple(buf)` iterates over it. O(size).
Total complexity: O(N) where N is number of items consumed.
Actually, if `step` is large, we consume N items but yield N/step windows.
Complexity is linear in terms of items consumed.
Seems optimal.

Let's double check the `step` logic for `step > size`.
Example `size=2, step=3`.
Items `a, b, c, d, e`.
Window 0: `a, b`.
Window 1: `d, e`.
Item `c` is at index 2.
Window 0 ends at index 1.
Window 1 starts at index 3.
So item `c` is strictly between the windows.
In my code:
Item `c` is processed. `buf` becomes `[b, c]`.
Then item `d` processed. `buf` becomes `[c, d]`.
Then item `e` processed. `buf` becomes `[d, e]`.
Yield.
So `c` was in the buffer for a moment.
Is this a problem?
No, it's just internal state.
The output is correct.

Wait, what if `step` is a multiple of `size`?
`size=2, step=4`.
Items `a, b, c, d, e, f`.
Window 0: `a, b` (indices 0, 1).
Window 1: `e, f` (indices 4, 5).
Items `c, d` (indices 2, 3) are skipped.
Trace:
1. `a`. `buf`=[a].
2. `b`. `buf`=[a, b]. `idx`=2. `start`=0. Yield (a, b).
3. `c`. `buf`=[b, c]. `idx`=3. `start`=1.
4. `d`. `buf`=[c, d]. `idx`=4. `start`=2.
5. `e`. `buf`=[d, e]. `idx`=5. `start`=3.
6. `f`. `buf`=[e, f]. `idx`=6. `start`=4. $4\%4==0$. Yield (e, f).
Correct.

Wait, check the condition `start_index % step == 0`.
For `size=2, step=4`.
Window 1 starts at index 4.
`start_index` calculated as `index - size`.
When yielding (e, f), `index` is 6 (after processing f).
`start_index` = 6 - 2 = 4.
$4 \% 4 == 0$. Correct.

What if `step` does not divide `size`?
`size=3, step=2`.
Window 0 starts 0.
Window 1 starts 2.
Window 2 starts 4.
Trace:
...
Yield at index 2 (end of window 0). `start`=0.
Next yield at index 4 (end of window 1). `start`=2.
Next yield at index 6 (end of window 2). `start`=4.
Wait, indices of items:
0, 1, 2 -> yield.
3, 4 -> next item is 4 (index 4).
Wait, item indices:
0: 0
1: 1
2: 2 (yield)
3: 3
4: 4 (yield)
5: 5
6: 6 (yield)
Wait, window 1 is indices 2, 3, 4.
End index 4.
Start index 2.
$2 \% 2 == 0$.
Window 2 is indices 4, 5, 6.
End index 6.
Start index 4.
$4 \% 2 == 0$.
Wait, window 1 ends at 4. Window 2 starts at 4.
They overlap at index 4.
Is that allowed?
"consecutive items".
Window 1: items at 2, 3, 4.
Window 2: items at 4, 5, 6.
Yes, they share item at 4.
Is this correct?
Prompt: "Windows start at item positions 0, step, 2*step, ...".
If `step=2`, starts are 0, 2, 4.
Window at 0: [0, 1, 2].
Window at 2: [2, 3, 4].
Window at 4: [4, 5, 6].
Yes, they overlap.
My code yields at end indices 2, 4, 6.
Correct.

Wait, check `size=3, step=2` example from prompt.
`list(w