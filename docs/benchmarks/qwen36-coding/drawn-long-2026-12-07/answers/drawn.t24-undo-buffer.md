The user wants a Python class `TextBuffer` that implements a text buffer with undo and redo functionality.

Let's break down the requirements:

1. **Constructor**: `TextBuffer(text: str = "", max_undo: int = 100)`
   - Starts with `text` (not undoable)
   - `max_undo < 0` raises `ValueError`

2. **Properties/Methods**:
   - `text` (read-only property): current text
   - `insert(pos: int, s: str) -> None`: inserts `s` before index `pos`
   - `delete(pos: int, length: int) -> str`: removes and returns text[pos:pos+length]
   - `undo() -> bool`: reverts most recent step, returns True if successful, False otherwise
   - `redo() -> bool`: re-applies most recently undone step, returns True if successful, False otherwise
   - `seal() -> None`: next insert won't be merged into current step

3. **Rules**:
   - Every insert/delete that changes text is recorded as an undo step and empties redo list
   - Insert of "" and delete of length 0 change nothing, not recorded, don't empty redo list, don't affect merging
   - Merging: insert merges into previous step if:
     - Previous step is an insert
     - New insert starts exactly where previous insert's text ends (pos == its pos + len of its merged text)
     - Since that step was recorded, there has been no other recorded edit, no undo, no redo, no seal()
     - One undo removes whole merged text
   - Deletes never merge
   - Only most recent max_undo steps kept (merged step counts once); max_undo = 0 keeps none
   - Undone then redone step is same step again; invalid calls change nothing

Let's design the data structure:
- We need to store undo steps and redo steps
- Each step should record what operation was performed and the state needed to reverse it
- Actually, for undo/redo, it's easier to store the operation itself and the position, or store the state before/after

Actually, a common approach for undo/redo in text editors:
- Store operations: (type, pos, length, text)
- For insert: type='insert', pos, text inserted
- For delete: type='delete', pos, length, text deleted

When undoing an insert: delete the inserted text
When undoing a delete: insert the deleted text

Let's think about merging:
- We need to track if we can merge
- `seal()` prevents merging for the next insert
- We need to track the "current" step if it's mergeable
- Actually, the rule says: "an insert is merged into the previous step instead of making a new one when that step is an insert, the new insert starts exactly where that insert's text now ends (pos == its pos + len of its merged text), and since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()."

So we need to keep track of the last step if it's an insert and mergeable.
Let's store steps as a list of operations.
Each operation: `{'type': 'insert'|'delete', 'pos': int, 'text': str, 'length': int}`
Actually, for delete, we need to know what text was deleted to redo it.
For insert, we need to know what text was inserted to undo it.

Wait, the rule says "merged step counts once". So if we merge multiple inserts into one step, it's still one step in the undo list.

Let's track:
- `undo_stack`: list of steps
- `redo_stack`: list of steps
- `last_step`: the most recent step if it's mergeable (insert), else None
- `seal_next`: boolean, True if next insert should not merge

Actually, we can just store the steps in `undo_stack`, and when we need to merge, we modify the last step in `undo_stack` instead of appending a new one.

Let's refine:
`undo_stack` stores operations that can be undone.
Each operation: `{'op': 'insert'|'delete', 'pos': int, 'text': str, 'length': int}`
Wait, for delete, `text` is what was deleted. For insert, `text` is what was inserted.
When undoing insert: delete `text` at `pos`
When undoing delete: insert `text` at `pos`

Actually, it's easier to store the operation and the state change.
Let's define a step as:
- `type`: 'insert' or 'delete'
- `pos`: position
- `text`: the text involved
- `length`: for delete, length of deleted text; for insert, len(text)

When we perform an insert or delete:
1. Check if it changes text (insert of "" or delete of 0 doesn't change)
2. If it changes text, it's a valid operation
3. Check if it can merge with previous step
   - Previous step must be in undo_stack
   - Previous step must be 'insert'
   - New pos must equal previous pos + previous text length
   - seal_next must be False
   - If mergeable, update previous step: pos stays same, text += new text, length += new length
   - Else, push new step to undo_stack
4. Empty redo_stack
5. If undo_stack length > max_undo, pop from front (oldest)

Wait, the rule says "Only the most recent max_undo steps are kept". So if max_undo is 100, we keep at most 100 steps. If we add a new step and have 100, we remove the oldest.

Let's handle merging carefully:
```python
def _can_merge(self, pos, text):
    if not self.undo_stack:
        return False
    last = self.undo_stack[-1]
    if last['type'] != 'insert':
        return False
    if self.seal_next:
        return False
    if pos == last['pos'] + len(last['text']):
        return True
    return False
```

If mergeable:
```python
last['text'] += text
last['length'] = len(last['text'])
# seal_next is already checked, but do we reset it? The rule says "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()." So seal() only affects the immediate next insert. If we merge, we consumed the seal check. Actually, seal() says "the next insert will not be merged". So if we merge, we don't need to reset seal_next because it was already False (otherwise we wouldn't merge). Wait, if seal_next is True, we return False from _can_merge. So if we merge, seal_next remains False. Actually, seal_next should be reset after an insert that doesn't merge? Or after any insert? The rule says "the next insert will not be merged". So after any insert (whether merged or not), seal_next should be reset to False? Actually, seal() sets seal_next = True. The next insert checks it. If it merges, seal_next is still False (it was checked and was False). If it doesn't merge, seal_next is still False. So we can just set seal_next = False after any insert operation. Wait, what if seal() is called, then we do a delete? The rule says "no other recorded edit, no undo, no redo and no seal()". So if we do a delete, merging is broken anyway. So seal_next only matters for the immediate next insert. We can reset it to False after any insert (whether merged or not) or just leave it as is since it's only checked for inserts. Actually, it's safer to reset seal_next = False after any insert operation.

Wait, the rule says: "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()." This implies that if seal() was called after the last step, merging is prevented. So seal_next should be checked, and if True, merging is prevented. After an insert, regardless of merge, we should probably reset seal_next? Actually, seal() sets a flag. The next insert checks it. If we merge, we used the opportunity. If we don't merge, the flag is still there? But the rule says "the next insert will not be merged". So after that next insert, the flag should be cleared. So yes, set seal_next = False after any insert.

Actually, let's think about `seal()`: it just sets a flag. The next insert checks the flag. If flag is True, don't merge. Then clear flag. So:
```python
def seal(self):
    self.seal_next = True

def insert(self, pos, s):
    if s == "":
        return
    if pos < 0 or pos > len(self.text):
        raise IndexError
    # Check merge
    can_merge = (not self.seal_next and 
                 self.undo_stack and 
                 self.undo_stack[-1]['type'] == 'insert' and
                 pos == self.undo_stack[-1]['pos'] + len(self.undo_stack[-1]['text']))
    
    if can_merge:
        self.undo_stack[-1]['text'] += s
        self.undo_stack[-1]['length'] = len(self.undo_stack[-1]['text'])
    else:
        self.undo_stack.append({'type': 'insert', 'pos': pos, 'text': s, 'length': len(s)})
    
    self.seal_next = False
    self.redo_stack.clear()
    self._enforce_max_undo()
    # Apply to text
    self._current_text = self._current_text[:pos] + s + self._current_text[pos:]
```

Wait, I'm maintaining `_current_text` separately. That's fine, but I need to keep it in sync. Actually, I can just compute `text` from operations, but that's O(N) for each operation. Maintaining `_current_text` is better.

Let's reconsider `delete`:
```python
def delete(self, pos, length):
    if length < 0:
        raise ValueError
    if pos < 0 or pos + length > len(self.text):
        raise IndexError
    if length == 0:
        return ""
    
    deleted_text = self._current_text[pos:pos+length]
    self._current_text = self._current_text[:pos] + self._current_text[pos+length:]
    
    self.undo_stack.append({'type': 'delete', 'pos': pos, 'text': deleted_text, 'length': length})
    self.redo_stack.clear()
    self._enforce_max_undo()
    
    return deleted_text
```

Wait, `delete` never merges. So we just append.

Now `undo`:
```python
def undo(self):
    if not self.undo_stack:
        return False
    step = self.undo_stack.pop()
    if step['type'] == 'insert':
        # Undo insert: delete the inserted text
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.redo_stack.append(step)
    elif step['type'] == 'delete':
        # Undo delete: insert the deleted text
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + text + self._current_text[pos:]
        self.redo_stack.append(step)
    return True
```

Wait, when we undo, does it affect merging for future operations? The rule says: "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". So if we undo, the condition for merging is broken. That's handled because `undo()` pops from `undo_stack`, so `self.undo_stack` might become empty or have a different last step. Also, `seal_next` is already handled. But what about the "no undo" condition? It means if we undo, we can't merge with the new last step? Actually, the rule says merging checks if "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". This implies that if an undo or redo happened after the last step, merging is disabled. But we clear `redo_stack` on every edit, and `undo()` pops. So if we undo, the last step is gone. If we then do an insert, it will check against the new last step. But does the rule mean that if we undo, we break the merge chain for subsequent inserts? Yes, because "no undo" condition fails. But in our implementation, `undo()` just pops the step. If we then insert, it checks against the new last step. That's correct.

Wait, what about `redo()`?
```python
def redo(self):
    if not self.redo_stack:
        return False
    step = self.redo_stack.pop()
    if step['type'] == 'insert':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + text + self._current_text[pos:]
        self.undo_stack.append(step)
    elif step['type'] == 'delete':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + self._current_text[pos+step['length']:]
        # Wait, redoing a delete means applying the delete again
        self._current_text = self._current_text[:pos] + self._current_text[pos+step['length']:]
        # Actually, we need to know what to delete. The step stores 'text' (deleted text) and 'length'.
        # But when redoning, we are in the state after undo, so the text is already there.
        # We need to delete the same text that was deleted originally.
        # But how do we know what text to delete? We stored it in 'text'.
        # So:
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.undo_stack.append(step)
    return True
```

Wait, when redoning a delete, we need to delete the text that was originally deleted. But in the current state (after undo), that text is present. So we can just use `step['text']` to find and delete it? Or we stored `step['length']` and `step['pos']`. Since we deleted exactly `length` chars at `pos` originally, and we haven't changed that region since undo, we can just delete `length` chars at `pos`.
Actually, it's safer to store what was deleted and delete it. But `step['text']` is exactly what was deleted. So:
```python
def redo(self):
    if not self.redo_stack:
        return False
    step = self.redo_stack.pop()
    if step['type'] == 'insert':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + text + self._current_text[pos:]
        self.undo_stack.append(step)
    elif step['type'] == 'delete':
        pos = step['pos']
        text = step['text']
        # The text to delete is exactly what was stored
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.undo_stack.append(step)
    return True
```

Wait, is `step['text']` sufficient for delete? Yes, because we stored the exact text that was deleted. When redoning, we delete that exact text at the same position. Since no other edits happened between undo and redo, the text at `pos` is exactly what was deleted originally. So it works.

But wait, what about merging after redo? If we redo, we append to `undo_stack`. The next insert might merge with it. That's fine.

Let's check `_enforce_max_undo`:
```python
def _enforce_max_undo(self):
    if self.max_undo <= 0:
        self.undo_stack.clear()
        return
    while len(self.undo_stack) > self.max_undo:
        self.undo_stack.pop(0)
```

Wait, `pop(0)` is O(N). For max_undo=100, it's fine. But we can use `collections.deque` for efficiency, or just keep a list and slice. Since max_undo is small (default 100), list is fine. Or we can just do:
```python
if len(self.undo_stack) > self.max_undo:
    self.undo_stack = self.undo_stack[-self.max_undo:]
```
This is cleaner.

Now, let's verify the `insert` method with merging logic:
```python
def insert(self, pos, s):
    if s == "":
        return
    if pos < 0 or pos > len(self.text):
        raise IndexError
    
    can_merge = (not self.seal_next and 
                 self.undo_stack and 
                 self.undo_stack[-1]['type'] == 'insert' and
                 pos == self.undo_stack[-1]['pos'] + len(self.undo_stack[-1]['text']))
    
    if can_merge:
        self.undo_stack[-1]['text'] += s
        self.undo_stack[-1]['length'] = len(self.undo_stack[-1]['text'])
    else:
        self.undo_stack.append({'type': 'insert', 'pos': pos, 'text': s, 'length': len(s)})
    
    self.seal_next = False
    self.redo_stack.clear()
    self._enforce_max_undo()
    self._current_text = self._current_text[:pos] + s + self._current_text[pos:]
```

Wait, `self.seal_next` should be reset to False after any insert, whether merged or not. Because seal() says "the next insert will not be merged". So after that next insert, the flag is consumed. So `self.seal_next = False` is correct.

What about `delete`? Does it reset `seal_next`? The rule says "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". A delete is a recorded edit, so it breaks merging anyway. So `seal_next` doesn't matter for delete. But for consistency, maybe we don't need to reset it, or we can. It doesn't hurt.

Let's check `delete` implementation:
```python
def delete(self, pos, length):
    if length < 0:
        raise ValueError
    if pos < 0 or pos + length > len(self.text):
        raise IndexError
    if length == 0:
        return ""
    
    deleted_text = self._current_text[pos:pos+length]
    self._current_text = self._current_text[:pos] + self._current_text[pos+length:]
    
    self.undo_stack.append({'type': 'delete', 'pos': pos, 'text': deleted_text, 'length': length})
    self.redo_stack.clear()
    self._enforce_max_undo()
    
    return deleted_text
```

Wait, `self.undo_stack` might be cleared if `max_undo == 0`. That's handled in `_enforce_max_undo`.

Now, `text` property:
```python
@property
def text(self):
    return self._current_text
```

Constructor:
```python
def __init__(self, text: str = "", max_undo: int = 100):
    if max_undo < 0:
        raise ValueError
    self._current_text = text
    self.max_undo = max_undo
    self.undo_stack = []
    self.redo_stack = []
    self.seal_next = False
```

Wait, the rule says: "max_undo < 0 raises ValueError." Handled.
"starts with text (not undoable)." Handled, `undo_stack` starts empty.

Let's test the example mentally:
`b = TextBuffer()`
`b.insert(0, "a")` -> stack: [{'insert', 0, 'a', 1}], text: "a"
`b.insert(1, "b")` -> pos=1, last pos+len=0+1=1. Merges! stack: [{'insert', 0, 'ab', 2}], text: "ab"
`b.insert(2, "c")` -> pos=2, last pos+len=0+2=2. Merges! stack: [{'insert', 0, 'abc', 3}], text: "abc"
`b.undo()` -> pops step, text becomes "", returns True.
Matches example: "gives "abc" as one step, so b.undo() leaves ""."

Second example:
`b.insert(0, "ab")` -> stack: [{'insert', 0, 'ab', 2}], text: "ab"
`b.seal()` -> seal_next = True
`b.insert(2, "c")` -> pos=2, seal_next=True -> can_merge=False. stack: [{'insert', 0, 'ab', 2}, {'insert', 2, 'c', 1}], text: "abc"
`b.undo()` -> pops last, text becomes "ab", returns True.
Matches example: "After b.insert(0, "ab"); b.seal(); b.insert(2, "c"), one undo leaves "ab"."

Looks good.

Wait, what about `redo()` after `undo()`?
If we undo, `redo_stack` gets the step. `redo()` pops it, applies it, pushes to `undo_stack`.
Does it affect merging? The rule says "A step undone and then redone is the same step again". So redoing should restore the exact state. Our implementation does that.

One detail: `max_undo = 0` keeps none. Our `_enforce_max_undo` clears stack if `max_undo <= 0`. But wait, if `max_undo == 0`, we should still apply the operation to text, but not record it. So `undo()` should return False. Our implementation: if `max_undo == 0`, `undo_stack` is cleared immediately after append. So `undo()` will see empty stack and return False. Correct.

Wait, `_enforce_max_undo` is called after every insert/delete. If `max_undo == 0`, it clears the stack. So `undo()` returns False. Correct.

What about `seal()`? It sets `seal_next = True`. Does it affect anything else? No.

What about `delete` merging? Rule 2 says "Deletes never merge." So we don't check merge for delete. Correct.

What about `insert` of `""`? Rule 1 says "An insert of "" ... change nothing: they are not recorded, do not empty the redo list and do not affect merging". Our code returns early if `s == ""`. Correct.

What about `delete` of length 0? Rule 1 says "a delete of length 0 change nothing: they are not recorded, do not empty the redo list and do not affect merging (a 0-length delete returns "")". Our code returns `""` early if `length == 0`. Correct.

Wait, should `seal_next` be reset on `delete`? The rule says merging checks "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". A delete is a recorded edit, so it breaks merging anyway. So `seal_next` doesn't matter. But for safety, maybe we should reset it? Actually, it doesn't matter because `delete` doesn't check `seal_next`. And if we do an insert after a delete, `seal_next` would be checked, but the delete already broke the merge condition because it's not an insert. So it's fine.

Let's double check the merging condition:
"an insert is merged into the previous step instead of making a new one when that step is an insert, the new insert starts exactly where that insert's text now ends (pos == its pos + len of its merged text), and since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()."

This means if we do: insert, seal, insert -> no merge.
If we do: insert, delete, insert -> no merge (because previous step is delete).
If we do: insert, undo, insert -> no merge (because undo happened).
Our code handles these:
- `seal_next` prevents merge.
- `undo_stack[-1]['type'] == 'insert'` prevents merge after delete.
- `undo()` pops from stack, so if we undo, the last step is gone. If we then insert, it checks against the new last step. But wait, what if we undo, and the new last step is an insert? Can we merge with it? The rule says "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". If we just did an undo, then "no undo" condition fails. So we shouldn't merge.
Ah! This is important. If we undo, we shouldn't be able to merge with the step that was just revealed (or the one before it).
How to enforce "no undo" condition?
We can track whether an undo/redo has occurred since the last recorded edit.
Or simpler: when `undo()` or `redo()` is called, we can set a flag `merge_disabled = True`. Or we can just clear `seal_next` and add a flag.
Actually, the rule says "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()". This implies that if an undo or redo happened, merging is disabled until a new edit is made? Or merging is disabled for the immediate next insert?
Let's re-read carefully: "an insert is merged into the previous step instead of making a new one when that step is an insert, the new insert starts exactly where that insert's text now ends (pos == its pos + len of its merged text), and since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()."
This means: if there was an undo or redo after the last step was recorded, merging is not allowed.
So we need a flag that tracks if an undo/redo occurred since the last insert/delete.
Let's add `self._merge_allowed = True`.
Initialize to True.
On any insert/delete that records a step, set `_merge_allowed = True`.
On undo/redo, set `_merge_allowed = False`.
Then in `insert`, check `self._merge_allowed`.

Wait, but `seal()` also sets `_merge_allowed = False`? Or `seal()` just sets a flag that prevents merge for the next insert. The rule says "no seal()". So if seal() was called, merge is disabled.
So `_merge_allowed` covers "no undo, no redo, no seal()".
Let's refine:
```python
def __init__(self, text: str = "", max_undo: int = 100):
    if max_undo < 0:
        raise ValueError
    self._current_text = text
    self.max_undo = max_undo
    self.undo_stack = []
    self.redo_stack = []
    self.seal_next = False
    self._merge_allowed = True

def seal(self):
    self.seal_next = True
    self._merge_allowed = False

def insert(self, pos, s):
    if s == "":
        return
    if pos < 0 or pos > len(self.text):
        raise IndexError
    
    can_merge = (self._merge_allowed and 
                 self.undo_stack and 
                 self.undo_stack[-1]['type'] == 'insert' and
                 pos == self.undo_stack[-1]['pos'] + len(self.undo_stack[-1]['text']))
    
    if can_merge:
        self.undo_stack[-1]['text'] += s
        self.undo_stack[-1]['length'] = len(self.undo_stack[-1]['text'])
    else:
        self.undo_stack.append({'type': 'insert', 'pos': pos, 'text': s, 'length': len(s)})
    
    self.seal_next = False
    self._merge_allowed = True
    self.redo_stack.clear()
    self._enforce_max_undo()
    self._current_text = self._current_text[:pos] + s + self._current_text[pos:]

def delete(self, pos, length):
    if length < 0:
        raise ValueError
    if pos < 0 or pos + length > len(self.text):
        raise IndexError
    if length == 0:
        return ""
    
    deleted_text = self._current_text[pos:pos+length]
    self._current_text = self._current_text[:pos] + self._current_text[pos+length:]
    
    self.undo_stack.append({'type': 'delete', 'pos': pos, 'text': deleted_text, 'length': length})
    self._merge_allowed = True
    self.redo_stack.clear()
    self._enforce_max_undo()
    
    return deleted_text

def undo(self):
    if not self.undo_stack:
        return False
    step = self.undo_stack.pop()
    self._merge_allowed = False
    if step['type'] == 'insert':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.redo_stack.append(step)
    elif step['type'] == 'delete':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.redo_stack.append(step)
    return True

def redo(self):
    if not self.redo_stack:
        return False
    step = self.redo_stack.pop()
    self._merge_allowed = False
    if step['type'] == 'insert':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + text + self._current_text[pos:]
        self.undo_stack.append(step)
    elif step['type'] == 'delete':
        pos = step['pos']
        text = step['text']
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
        self.undo_stack.append(step)
    return True
```

Wait, `_merge_allowed = False` on undo/redo means that if we undo, then do an insert, it won't merge. That matches "no undo" condition.
But what if we undo, then redo, then insert? The redo sets `_merge_allowed = False`, so insert won't merge. That also matches "no redo" condition.
What if we do an insert, then another insert? `_merge_allowed` is True, so it merges. Correct.
What if we do an insert, then delete, then insert? Delete sets `_merge_allowed = True`. Insert checks `_merge_allowed`, but `undo_stack[-1]['type']` is 'delete', so it doesn't merge. Correct.

One edge case: `max_undo = 0`. `_enforce_max_undo` clears `undo_stack`. So `undo()` returns False. `_merge_allowed` is set to True after insert/delete, but stack is empty, so `can_merge` is False. Correct.

Wait, should `_merge_allowed` be reset to True on `seal()`? No, `seal()` just prevents merge for the next insert. It doesn't affect `_merge_allowed` for future operations after the next insert. Actually, `seal()` sets `seal_next = True`. The next insert checks `seal_next` (via `_merge_allowed`). After the next insert, `_merge_allowed` is set to True. So `seal()` only affects one insert. That's correct.

Let's trace `seal()` carefully:
`seal()` -> `seal_next = True`, `_merge_allowed = False`
`insert()` -> checks `_merge_allowed` (False), so `can_merge = False`. Appends new step. Sets `seal_next = False`, `_merge_allowed = True`.
Next `insert()` -> `_merge_allowed` is True, checks stack. Works normally.
This matches "the next insert will not be merged".

What about `delete()`? It sets `_merge_allowed = True`. So after a delete, merging is allowed again (if conditions met). But delete never merges anyway. So it's fine.

One thing: `redo()` applies the step. Does it change `_current_text` correctly?
For `redo()` on `delete`: we delete `text` at `pos`. But wait, after `undo()`, the text was restored. So `self._current_text[pos:pos+len(text)]` should equal `text`. Yes.
But what if the user modified text manually? They can't, only via insert/delete. So it's safe.

Wait, `redo()` on `delete`:
```python
        self._current_text = self._current_text[:pos] + self._current_text[pos+len(text):]
```
This is correct.

Let's check `undo()` on `delete`:
```python
        self._current_text = self._current_text[:pos] + text + self._current_text[pos:]
```
Correct.

One detail: `max_undo` handling.
```python
def _enforce_max_undo(self):
    if self.max_undo <= 0:
        self.undo_stack.clear()
        return
    while len(self.undo_stack) > self.max_undo:
        self.undo_stack.pop(0)
```
Using `pop(0)` is fine. Or `self.undo_stack = self.undo_stack[-self.max_undo:]` is more Pythonic.

Let's use slicing:
```python
def _enforce_max_undo(self):
    if self.max_undo <= 0:
        self.undo_stack.clear()
    elif len(self.undo_stack) > self.max_undo:
        self.undo_stack = self.undo_stack[-self.max_undo:]
```

Wait, `self.undo_stack.clear()` is fine. But if `max_undo == 0`, we clear it. But we already appended to it before calling `_enforce_max_undo`. So it will be empty. Correct.

Now, let's consider `text` property. It should return `self._current_text`.
Is there any case where `_current_text` gets out of sync? Only if we modify it directly, which we don't.

What about `insert` with `pos` out of bounds? Raises `IndexError`. Handled.
What about `delete` with `pos` out of bounds? Raises `IndexError`. Handled.
What about `delete` with `length < 0`? Raises `ValueError`. Handled.
What about `max_undo < 0`? Raises `ValueError`. Handled.

One subtle point: `seal()` says "the next insert will not be merged into the current step."
Does `seal()` affect `delete`? No, `delete` never merges.
Does `seal()` affect `undo`/`redo`? No.

What about `redo()` emptying redo list? Rule 1 says "Every insert or delete that changes the text is recorded as an undo step and empties the redo list." It doesn't mention undo/redo emptying redo list. Usually, redo doesn't empty redo list. Our code doesn't clear redo_stack on undo/redo, which is correct.

Wait, rule 1 says "empties the redo list" for insert/delete. We do `self.redo_stack.clear()` on insert/delete. Correct.

Let's double check rule 4: "A step undone and then redone is the same step again; invalid calls (those that raise) change nothing."
Our `undo()` and `redo()` don't clear redo/undo stacks on invalid calls (they return False early). So invalid calls change nothing. Correct.

What about `insert` raising IndexError? It raises before modifying anything. Correct.
What about `delete` raising? Raises before modifying. Correct.

One thing: `self._merge_allowed` initialization. In `__init__`, it's True. But initially, `undo_stack` is empty, so `can_merge` is False anyway. So it's fine.

Let's test a scenario:
`b = TextBuffer()`
`b.insert(0, "a")` -> stack: [ins 0 "a"], text: "a", _merge_allowed: True
`b.undo()` -> pops, text: "", redo: [ins 0 "a"], _merge_allowed: False
`b.insert(0, "b")` -> _merge_allowed is False, so can_merge=False. stack: [ins 0 "b"], text: "b". Correct. (Because undo happened, so no merge).

What if:
`b = TextBuffer()`
`b.insert(0, "a")`
`b.insert