The user wants a Python class `TextBuffer` that implements a text buffer with undo and redo functionality.

**Key Requirements:**
1.  **Initialization**:
    *   `__init__(self, text: str = "", max_undo: int = 100)`
    *   `text` is the initial state.
    *   `max_undo` limits the history size.
    *   `max_undo < 0` raises `ValueError`.
    *   Initial state is *not* undoable (it's the starting point).

2.  **Properties**:
    *   `text` (read-only): returns current text.

3.  **Methods**:
    *   `insert(pos: int, s: str) -> None`:
        *   Inserts string `s` at index `pos`.
        *   Bounds check: `0 <= pos <= len(text)`. Else `IndexError`.
    *   `delete(pos: int, length: int) -> str`:
        *   Removes `length` characters starting at `pos`.
        *   Returns the removed text.
        *   Bounds check: `length < 0` -> `ValueError`. `pos < 0` or `pos + length > len(text)` -> `IndexError`.
    *   `undo() -> bool`:
        *   Reverts the most recent step.
        *   Returns `True` if successful, `False` if empty history.
    *   `redo() -> bool`:
        *   Re-applies the most recently undone step.
        *   Returns `True` if successful, `False` if empty redo stack.
    *   `seal() -> None`:
        *   Prevents the next insert from merging with the previous step.

4.  **Rules**:
    *   **Recording**: Every valid insert or delete that changes text is a step. Empty insert or 0-length delete do nothing and don't affect history.
    *   **Merging**:
        *   An insert merges into the previous step if:
            1.  Previous step was an insert.
            2.  New insert position matches the end of the previous insert's text (current position).
            3.  No intervening operations (undo, redo, seal, or another edit) occurred since the previous step was recorded.
        *   Deletes never merge.
        *   One undo removes the whole merged block.
    *   **History Limit**: Keep at most `max_undo` steps. If limit reached, drop oldest. `max_undo = 0` means no history.
    *   **Redo**: Redoing a step restores it. Invalid calls (exceptions) change nothing.

**Data Structures**:
*   We need to store the history of operations.
*   A list of operations seems appropriate.
*   Each operation needs to store enough info to reverse or apply it.
*   Since merging is involved, maybe storing the *state* (text) at each step is easier?
    *   If we store the full text string at each step, merging is implicit.
    *   However, storing full strings might be memory inefficient if text is huge, but for a coding interview/problem context, usually acceptable unless specified otherwise.
    *   Let's check the constraints. No specific constraints on text length.
    *   Storing full text snapshots:
        *   `history`: list of strings. `history[0]` is initial state? Or `history` stores states *after* operations?
        *   If `history` stores states:
            *   `history = [initial_text]`
            *   `insert` creates new state, appends to `history`, truncates if needed.
            *   `undo` pops from `history` (or moves a pointer).
            *   `redo` moves pointer forward.
    *   Wait, the "seal" and "merging" logic suggests we need to track the *last operation* specifically to decide if merging is allowed.
    *   If we just store snapshots, we lose the information about *how* we got there (was it a merge?).
    *   Actually, if we store snapshots, we don't need to know if it was a merge to undo. We just go back to the previous snapshot.
    *   But the rule says: "One undo then removes the whole merged text." This is consistent with snapshot logic.
    *   However, the rule "an insert is merged into the previous step... if... since that step was recorded there has been no other recorded edit" implies we need to know if the *immediate previous step* was an insert and if it was "open" for merging.
    *   Actually, if we store snapshots, the "merging" logic is just an optimization or a specific behavior of the `insert` method.
    *   Let's re-read carefully: "an insert is merged into the previous step instead of making a new one".
    *   This implies that if we store snapshots, we might not create a new snapshot if we merge.
    *   If we don't create a new snapshot, the history size doesn't increase.
    *   So, we need to track the "current step" or "last operation details" to decide whether to append a new snapshot or update the last snapshot.

**Refined Data Structure**:
*   `self._text`: current text string.
*   `self._history`: list of text snapshots.
    *   `history[0]` = initial text.
    *   `history[-1]` = current text.
*   `self._history_index`: index in history representing current state.
*   `self._max_undo`: limit.
*   `self._last_op`: to track merging.
    *   Maybe store `(type, pos, length)`?
    *   Actually, for merging, we specifically need to know if the last operation was an `insert` and if it was "sealed" or not.
    *   Wait, `seal()` affects the *next* insert.
    *   So we need a flag `self._sealed` (or similar) which is reset after an insert (if not merged) or kept?
    *   Let's trace the state.

**State Tracking**:
*   `self._text`: current content.
*   `self._history`: list of strings. `history[0]` is initial.
*   `self._history_ptr`: index of current state in `history`.
*   `self._max_undo`: integer.
*   `self._sealed`: boolean. If True, next insert cannot merge.
*   `self._last_was_insert`: boolean. If True, next insert might merge.
*   `self._last_insert_pos`: int. Position where last insert happened.
*   `self._last_insert_len`: int. Length of text added by last insert.

**Logic for `insert(pos, s)`**:
1.  Check bounds.
2.  If `s` is empty, return (no change).
3.  Check if we can merge:
    *   Condition 1: `self._last_was_insert` is True.
    *   Condition 2: `self._sealed` is False.
    *   Condition 3: `pos` == `self._last_insert_pos` + `self._last_insert_len` (which is effectively `len(self._text)` before insertion? No, `pos` is the insertion point. If we are appending to the end of the previous insert, `pos` must be equal to the end of the previous insert's text).
    *   Wait, the text changes.
    *   Let's look at the example: `b.insert(0, "a")` -> text "a". Last insert: pos 0, len 1.
    *   `b.insert(1, "b")` -> text "ab". Pos 1. Previous insert ended at 0+1=1. Matches. Merge.
    *   Text becomes "ab". The "merged text" is "ab".
    *   If we merge, we update the last snapshot in history instead of appending a new one.
    *   If we don't merge, we append a new snapshot.
    *   Also, if we merge, we update `self._last_insert_pos` and `self._last_insert_len`?
    *   Actually, if we merge, the "step" is the combined insert.
    *   If we merge "b" into "a" (at pos 1), the step is now inserting "ab" at pos 0.
    *   Wait, the rule says "One undo then removes the whole merged text."
    *   If we store snapshots, undoing just goes back to the state before the first insert of the chain.
    *   So, if we merge, we modify the last element of `history`.
    *   If we don't merge, we append to `history`.
    *   Also, if we merge, we must clear the redo stack (which is implicit if we modify the current state and history structure, but let's be precise).
    *   Rule 1: "Every insert or delete ... empties the redo list."
    *   So any valid edit clears redo.

**Logic for `delete(pos, length)`**:
1.  Check bounds.
2.  If `length` == 0, return "" (no change).
3.  Perform deletion on `self._text`.
4.  Record step:
    *   Deletes never merge.
    *   So always append new snapshot.
    *   Update `self._last_was_insert` = False.
    *   Update `self._sealed` = False (reset seal? Or seal only affects inserts? "seal() ... next insert will not be merged". It doesn't say seal affects deletes. But usually seal is a state flag. If I seal, then delete, then insert, does the insert merge?
    *   Rule: "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()."
    *   So if a delete happens, the condition "no other recorded edit" is violated. So merging is impossible after a delete anyway.
    *   So `seal()` is redundant if a delete happened, but explicit `seal()` sets a flag.
    *   Actually, if `seal()` is called, it sets a flag. If a delete happens, the flag might still be set, but the "no other edit" rule kills merging.
    *   So we just need to track if the *immediate previous step* was an insert and if it was sealed.

**Detailed State Variables**:
*   `self._text`: current string.
*   `self._history`: list of strings. `history[0]` is initial.
*   `self._history_idx`: current index in history (points to `self._text`).
*   `self._max_undo`: int.
*   `self._sealed`: bool.
*   `self._last_op_type`: 'insert' or 'delete' or None.
*   `self._last_op_pos`: int.
*   `self._last_op_len`: int (length of text added/removed).

**Initialization**:
*   `self._text = text`
*   `self._history = [text]`
*   `self._history_idx = 0`
*   `self._max_undo = max_undo`
*   `self._sealed = False`
*   `self._last_op_type = None` (No previous op, so no merging possible initially).

**`insert(pos, s)`**:
1.  Validate `pos`.
2.  If `s` is empty, return.
3.  Check merge conditions:
    *   `self._last_op_type == 'insert'`
    *   `not self._sealed`
    *   `pos == self._last_op_pos + self._last_op_len` (Wait, `self._last_op_len` is length of text *added*. If we merged, the text in history is updated. The position `pos` is relative to current text.
    *   Let's trace:
        *   Start: text "a", history ["a"].
        *   Insert "b" at 1.
        *   Last op: type 'insert', pos 0, len 1 (text "a" was inserted? No, text "a" is initial).
        *   Wait, initial text is not a step.
        *   First insert: `insert(0, "a")`.
            *   Text becomes "a".
            *   History: ["", "a"]? Or ["a"]?
            *   If history stores states *after* ops.
            *   Initial state is state 0.
            *   After `insert(0, "a")`, state is "a".
            *   If we store snapshots: `history` = ["", "a"].
            *   Wait, initial text is passed to constructor. Let's say `text=""`.
            *   `history` = [""].
            *   `insert(0, "a")`. Text -> "a".
            *   Is this a merge? No, `last_op_type` is None.
            *   Append "a" to history. `history` = ["", "a"].
            *   `last_op_type` = 'insert', `last_op_pos` = 0, `last_op_len` = 1.
            *   `sealed` = False.
        *   `insert(1, "b")`.
            *   Text "a". Pos 1.
            *   Merge check:
                *   `last_op_type` == 'insert' (True).
                *   `sealed` == False (True).
                *   `pos` (1) == `last_op_pos` (0) + `last_op_len` (1). (True).
            *   Merge!
            *   Update last history entry.
            *   Current text "a" -> "ab".
            *   `history[-1]` becomes "ab".
            *   Update `last_op_len`?
            *   The merged step is now inserting "ab" at 0.
            *   So `last_op_len` should become 2?
            *   Wait, if we undo, we go back to state before the merged step.
            *   State before merged step was "a" (index 0 in history).
            *   Wait, if we merged, we didn't add a new index.
            *   So history is still ["", "ab"].
            *   Undo goes to index 0 -> "".
            *   This matches "One undo then removes the whole merged text".
            *   So yes, we update `history[-1]` and update `last_op_len` to reflect total length of the merged block.
            *   Wait, `last_op_len` tracks the length of text *added* by the step.
            *   If we merge "b" (len 1) into "a" (len 1), total added is 2.
            *   So `last_op_len` += len(s).
            *   `last_op_pos` stays 0.
            *   `sealed` stays False (unless seal was called, but seal prevents merge).
            *   Wait, if we merge, does `sealed` reset?
            *   Rule: "since that step was recorded there has been no ... seal()".
            *   If we merge, we are effectively extending the step. The step is still "open" for merging?
            *   Example: `insert(0, "a")`, `insert(1, "b")`, `insert(2, "c")`.
            *   1. Insert "a" at 0. History ["", "a"]. Last: ins, pos 0, len 1.
            *   2. Insert "b" at 1. Merge. History ["", "ab"]. Last: ins, pos 0, len 2.
            *   3. Insert "c" at 2. Merge?
                *   Last op type 'insert'.
                *   Sealed False.
                *   Pos 2 == 0 + 2. Yes.
                *   Merge. History ["", "abc"]. Last: ins, pos 0, len 3.
            *   Undo -> "".
            *   This works.
            *   What if `seal()` is called?
            *   `b.seal()`. `sealed` = True.
            *   `b.insert(2, "c")`.
            *   Merge check: `sealed` is True. No merge.
            *   New step.
            *   Text "ab" -> "abc".
            *   History ["", "ab", "abc"].
            *   Last op: ins, pos 2, len 1.
            *   Undo -> "ab".
            *   This matches example.

    *   Wait, what if `pos` is not at the end?
    *   `insert(0, "a")` -> "a". Last: ins, pos 0, len 1.
    *   `insert(0, "x")` -> "xa".
    *   Merge check: `pos` (0) == 0 + 1? No.
    *   No merge.
    *   History ["", "a", "xa"].
    *   Last op: ins, pos 0, len 1.
    *   Undo -> "a".
    *   Correct.

    *   Wait, if we merge, we update `last_op_len`.
    *   If we don't merge, we set `last_op_len` = len(s).
    *   Also, if we don't merge, we append to history.
    *   If we merge, we modify `history[-1]`.

    *   Wait, if we merge, we are modifying the *current* state.
    *   But `history` stores states.
    *   If we modify `history[-1]`, we are changing the state that `self._text` points to?
    *   Yes, `self._text` is derived from `history[self._history_idx]`.
    *   Actually, maybe it's better to keep `self._text` separate and sync it, or just use `history` as the source of truth.
    *   If `history` is the source of truth:
        *   `self._text` is just `history[self._history_idx]`.
        *   But `insert` modifies text.
        *   If we merge, we modify `history[-1]`.
        *   If we don't merge, we append to `history` and update `self._history_idx`.
    *   Wait, if we merge, we don't change `self._history_idx`. We just update the string at that index.
    *   But wait, if we merge, we are essentially saying "the previous step was actually longer".
    *   So `history[-1]` changes.
    *   But `self._text` must reflect this.
    *   So `self._text` should be kept in sync or just accessed via history.
    *   Let's keep `self._text` as a cached value or just compute it?
    *   Computing it every time might be slow if text is huge? But Python strings are immutable, slicing is fast.
    *   However, `insert` and `delete` modify `self._text`.
    *   If we use `history` as the single source of truth, we need to be careful.
    *   Let's stick to `self._text` being the current state, and `history` storing snapshots.
    *   When merging, we update `history[-1]` to match `self._text`.
    *   When not merging, we append `self._text` to `history`.

    *   Wait, if we merge, we update `history[-1]`.
    *   But `history[-1]` was the state *before* the last insert?
    *   No, `history` stores states *after* operations.
    *   Let's trace carefully.
    *   Initial: `history` = [""], `idx` = 0. `text` = "".
    *   `insert(0, "a")`.
        *   `text` becomes "a".
        *   Merge check fails (no last op).
        *   Append "a" to `history`. `history` = ["", "a"].
        *   `idx` = 1.
        *   `last_op` = ('insert', 0, 1).
    *   `insert(1, "b")`.
        *   `text` becomes "ab".
        *   Merge check passes.
        *   Update `history[-1]` ("a") to "ab".
        *   `history` = ["", "ab"].
        *   `idx` remains 1.
        *   `last_op` = ('insert', 0, 2).
    *   `undo()`.
        *   `idx` becomes 0.
        *   `text` = `history[0]` = "".
        *   `last_op`?
        *   If we undo, we go back to a state where the last op didn't happen.
        *   So `last_op` should probably be reset or set to the op that led to the new state?
        *   Actually, `last_op` tracks the *most recent recorded edit*.
        *   If we undo, the most recent recorded edit is the one before the current state.
        *   If we are at state 0 (""), there is no recorded edit.
        *   So `last_op` should be None.
        *   Wait, if we redo?
        *   `redo()` moves `idx` to 1. `text` = "ab".
        *   The most recent edit was the merge of "b" into "a".
        *   So `last_op` should be restored to ('insert', 0, 2).
    *   This suggests `history` should store not just text, but maybe metadata?
    *   Or we just re-evaluate `last_op` based on history?
    *   Actually, if we store the operation details in the history list, it's easier.
    *   `history` could be a list of tuples: `(text_snapshot, op_type, op_pos, op_len)`.
    *   But `text_snapshot` is redundant if we have the op? No, we need the text to display.
    *   Actually, if we store `(text, op_info)`, we can reconstruct.
    *   But merging modifies the text.
    *   Let's refine the history structure.
    *   `history` stores the state of the text.
    *   We also need to know *how* we got there to support merging logic for future ops.
    *   But merging logic depends on the *last operation performed*.
    *   If we undo, the last operation performed is the one that created the state we are returning to?
    *   No. `undo()` reverts the most recent undo step.
    *   Wait, the prompt says: "reverts the most recent undo step".
    *   Actually, standard undo/redo:
        *   `undo()`: goes back to previous state.
        *   `redo()`: goes forward to next state.
    *   The prompt phrasing "reverts the most recent undo step" is slightly ambiguous.
    *   Usually "undo" means "undo the last action".
    *   "reverts the most recent undo step" might mean "undo the undo"? i.e. redo?
    *   Let's check the text: "undo() -> bool: reverts the most recent undo step".
    *   This sounds like "undo the action of undoing". Which is Redo.
    *   BUT, the next line says: "redo() -> bool: re-applies the most recently undone step".
    *   This is standard Redo.
    *   So "undo() ... reverts the most recent undo step" must be a typo in the prompt or I am misinterpreting.
    *   "reverts the most recent undo step" -> if I just did an undo, reverting it brings me back?
    *   Or maybe it means "undoes the most recent step"?
    *   Let's look at the example.
    *   `b.insert(0, "a"); b.insert(1, "b"); b.insert(2, "c")` -> "abc" (one step).
    *   `b.undo()` leaves "".
    *   So `undo()` removed the text. It reverted the insert.
    *   So `undo()` means "undo the last action".
    *   The phrasing "reverts the most recent undo step" is likely a mistake in the prompt description, or "undo step" refers to the action of undoing? No, that would be weird.
    *   Maybe it means "undoes the most recent step".
    *   Let's assume standard behavior: `undo()` goes back, `redo()` goes forward.
    *   Wait, "reverts the most recent undo step" could mean "undoes the last change".
    *   Let's assume standard behavior.

    *   Back to `last_op` tracking.
    *   If we store `(text, op_type, op_pos, op_len)` in history?
    *   History:
        *   Index 0: ("", None, None, None)  <-- Initial state
        *   Index 1: ("ab", 'insert', 0, 2) <-- After merged inserts
    *   When we are at Index 1, `last_op` is ('insert', 0, 2).
    *   If we `undo()`, we go to Index 0. `last_op` becomes None.
    *   If we `redo()`, we go to Index 1. `last_op` becomes ('insert', 0, 2).
    *   This seems consistent.
    *   What if we have multiple steps?
    *   `insert(0, "a")` -> ("a", 'insert', 0, 1).
    *   `insert(2, "b")` (pos 2 is end) -> ("ab", 'insert', 2, 1).
    *   History:
        *   0: ("", None...)
        *   1: ("a", 'insert', 0, 1)
        *   2: ("ab", 'insert', 2, 1)
    *   Wait, if we are at 2, `last_op` is ('insert', 2, 1).
    *   If we `undo()` to 1. `last_op` is ('insert', 0, 1).
    *   If we `insert(1, "x")` at state 1 ("a").
    *   Pos 1. Last op was insert at 0, len 1. End of insert was 1.
    *   Pos 1 matches.
    *   Merge?
    *   Yes.
    *   New text "ax".
    *   Update history entry 1?
    *   Wait, if we are at index 1, and we modify it, we are modifying the state we just returned to.
    *   But `history` usually implies a stack.
    *   If we modify `history[1]`, we are changing the past?
    *   But in a text buffer, if you undo and then type, you are creating a new branch or modifying the current state.
    *   Standard behavior: Undo goes back. Typing creates a new state *after* the current one, discarding the redo history.
    *   So if we are at index 1, and we type, we should append to history at index 2 (overwriting any future states if we had them, but here we are at 1).
    *   Wait, if we are at 1, `history` has length 2 (indices 0, 1).
    *   If we type, we create a new state.
    *   If we merge, we might update the *current* state's metadata?
    *   No, merging is about combining the *new* insert with the *previous* recorded step.
    *   The "previous recorded step" is the one at `history[history_idx - 1]`.
    *   Wait, if we are at index 1 (state "a"), the previous step is index 0 (state "").
    *   Wait, index 0 has no op.
    *   So merging is impossible?
    *   But in the example `insert(0, "a"); insert(1, "b")`, we merged.
    *   After first insert, we are at index 1. `history` = ["", "a"].
    *   `last_op` is stored in `history[1]`.
    *   When we do second insert, we look at `history[1]` (current state) to see if it was an insert?
    *   No, we look at the *operation that created the current state*.
    *   Which is stored in `history[1]`.
    *   So yes, we check the metadata of the current state (or the step that led to it).
    *   Actually, `history` stores the state *after* the step.
    *   So `history[i]` contains `(text, op_info)`.
    *   `op_info` describes the step that transformed `history[i-1]` to `history[i]`.
    *   So to check mergeability for a new insert, we look at `op_info` of `history[history_idx]`.
    *   Wait, if we are at `history_idx`, we are at a state.
    *   The last operation performed was the one that brought us here.
    *   So yes, check `history[history_idx].op_info`.
    *   If it's an insert, and we are at the end, and not sealed, we merge.
    *   Merging means:
        *   We perform the new insert on `self._text`.
        *   We update `history[history_idx]` to the new text.
        *   We update `op_info` in `history[history_idx]` to reflect the merged operation (pos stays same, len increases).
        *   We do *not* increment `history_idx` or append to list.
    *   If we don't merge:
        *   Perform insert on `self._text`.
        *   Create new entry `(new_text, new_op_info)`.
        *   Append to `history`.
        *   Increment `history_idx`.
        *   Truncate history if needed (keep max_undo steps? Wait, max_undo is number of steps kept. History size = steps + 1 (initial)? Or just steps?)
        *   Prompt: "Only the most recent max_undo steps are kept".
        *   If `max_undo` = 100.
        *   Does it mean 100 entries in history?
        *   If I have 100 steps, history has 101 entries (including initial).
        *   If I do 101st step, I drop the oldest.
        *   Wait, "older ones are forgotten".
        *   So if history size > max_undo + 1? Or just > max_undo?
        *   Usually history size tracks steps.
        *   Let's say `max_undo` is the capacity of the undo stack.
        *   If `max_undo` = 0, no history.
        *   If `max_undo` = 1, keep 1 step.
        *   So `len(history) - 1` should be <= `max_undo`.
        *   If `len(history) - 1 > max_undo`, pop index 0?
        *   Wait, if we pop index 0, we lose the initial state.
        *   But if we are at index 0, we can't undo.
        *   If we are at index 1, we can undo to 0.
        *   If we drop index 0, we can't undo to 0.
        *   But maybe we don't need to keep index 0 if we can't undo?
        *   Actually, if `max_undo` = 0, we shouldn't store anything?
        *   Or we store it but ignore?
        *   Let's check `max_undo` = 0 case.
        *   "max_undo = 0 keeps none."
        *   So if `max_undo` = 0, `undo()` should always return False.
        *   So we shouldn't store steps.
        *   So `history` should only store steps that are undoable.
        *   Maybe `history` stores the states *after* each undoable step.
        *   Initial state is not in `history`?
        *   Or `history` is a list of states. `history[0]` is initial.
        *   If `max_undo` = 0, we don't append to history?
        *   Let's refine.

**History Management**:
*   `self._history`: list of text strings.
*   `self._history_idx`: index of current text in `self._history`.
*   `self._max_undo`: int.
*   `self._sealed`: bool.
*   `self._last_op`: tuple or None. `(type, pos, len)`.
    *   Actually, we need to store `last_op` for the *current* state to allow merging.
    *   But if we merge, we update the current state's `last_op`.
    *   So `last_op` is associated with the current state.
    *   We can store it in a separate variable `self._current_op_info`.
    *   When we move (undo/redo), we need to retrieve the `op_info` associated with the state we are moving to?
    *   Wait, `op_info` describes the transition *to* the state.
    *   So if we are at state `S_i`, the `op_info` is the transition `S_{i-1} -> S_i`.
    *   If we are at `S_0` (initial), there is no `op_info`.
    *   So we need to store `op_info` alongside the text in history?
    *   Or just store `op_info` in a variable that updates when we move?
    *   If we move back (undo), we go to `S_{i-1}`. The `op_info` for `S_{i-1}` is the transition `S_{i-2} -> S_{i-1}`.
    *   So yes, we need to store `op_info` with each state.
    *   Let's store `history` as a list of objects or tuples: `(text, op_info)`.
    *   `op_info` = `(type, pos, len)` or `None`.
    *   Initial state: `("", None)`.

**Algorithm Details**:

**Init**:
*   `self._text = text`
*   `self._history = [(text, None)]`
*   `self._history_idx = 0`
*   `self._max_undo = max_undo`
*   `self._sealed = False`
*   `self._last_op = None` (Wait, if we store in history, we can access `self._history[self._history_idx][1]`).
    *   But `self._history` might be truncated.
    *   If we truncate, we lose old states.
    *   But we only need the *current* state's op info for merging.
    *   So accessing `self._history[self._history_idx][1]` is safe.

**`insert(pos, s)`**:
1.  Check `pos` bounds.
2.  If `s` is empty, return.
3.  Check merge conditions:
    *   `self._history_idx > 0` (must have a previous state to merge into? Or just check current state's op info).
    *   Actually, merging is about combining with the *previous step*.
    *   The previous step is the one that created the current state.
    *   So check `self._history[self._history_idx][1]`.
    *   Let `prev_op = self._history[self._history_idx][1]`.
    *   Conditions:
        *