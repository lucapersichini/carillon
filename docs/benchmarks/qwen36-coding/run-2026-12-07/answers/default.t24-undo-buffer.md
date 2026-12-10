```python
class TextBuffer:
    def __init__(self, text: str = "", max_undo: int = 100):
        if max_undo < 0:
            raise ValueError("max_undo must be non-negative")
        self._text = text
        self._max_undo = max_undo
        # Each step is a dict with keys: 'type' ('insert' or 'delete'), 'pos', 'text' (inserted or deleted text), 'original_text' (text before the operation)
        self._undo_stack = []
        self._redo_stack = []
        self._seal = False

    @property
    def text(self) -> str:
        return self._text

    def insert(self, pos: int, s: str) -> None:
        if pos < 0 or pos > len(self._text):
            raise IndexError("pos out of range")
        if not s:
            # Inserting empty string changes nothing
            return
        # Check if we can merge with the last undo step
        if not self._seal and self._can_merge_insert(pos, s):
            self._merge_insert(pos, s)
        else:
            # Create a new step
            step = {
                'type': 'insert',
                'pos': pos,
                'text': s,
                'original_text': self._text
            }
            self._add_step(step)

    def delete(self, pos: int, length: int) -> str:
        if length < 0:
            raise ValueError("length must be non-negative")
        if pos < 0 or pos + length > len(self._text):
            raise IndexError("pos or pos+length out of range")
        if length == 0:
            return ""
        # Deletes never merge
        deleted_text = self._text[pos:pos + length]
        step = {
            'type': 'delete',
            'pos': pos,
            'text': deleted_text,
            'original_text': self._text
        }
        self._add_step(step)
        return deleted_text

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        step = self._undo_stack.pop()
        self._redo_stack.append(step)
        self._apply_step(step, undo=True)
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        step = self._redo_stack.pop()
        self._undo_stack.append(step)
        self._apply_step(step, undo=False)
        return True

    def seal(self) -> None:
        self._seal = True

    def _can_merge_insert(self, pos: int, s: str) -> bool:
        """Check if the current insert can be merged with the last undo step."""
        if not self._undo_stack:
            return False
        last_step = self._undo_stack[-1]
        if last_step['type'] != 'insert':
            return False
        # The new insert must start exactly where the previous merged insert ends
        # The previous insert's effective end position is last_step['pos'] + len of text that was inserted (including merged parts)
        # We need to compute the current end position of the last merged insert
        # The last step's original_text is the text before any merges. We need to find how much text was added by that step.
        # Actually, we stored original_text which is the text before the first insert in the merge chain.
        # The current text has the merged inserts applied. So the end position of the merged insert is:
        # last_step['pos'] + (len(self._text) - len(last_step['original_text']) - other changes?) 
        # This is tricky. Let's think differently.
        # When we merge, we update the step's 'text' to include the new text, and the 'original_text' stays the same.
        # So the total inserted text for that step is stored in step['text'] (which grows with merges).
        # The end position in the current text is last_step['pos'] + len(last_step['text'])
        end_pos = last_step['pos'] + len(last_step['text'])
        if pos != end_pos:
            return False
        # Also, since that step was recorded, there has been no other recorded edit, no undo, no redo and no seal()
        # We already check seal above. The condition about no other edits is maintained by our logic:
        # if there was another edit, it would have been a separate step or caused a seal.
        # Actually, we need to ensure that no undo/redo happened after the last step was added.
        # But since we clear redo on any edit, and undo/redo manipulate the stacks, we need to track if the last step is "active".
        # Let's add a flag to track if the last step is still mergeable.
        # Actually, the problem says "since that step was recorded there has been no other recorded edit, no undo, no redo and no seal()"
        # So if undo or redo was called, we should not merge. Let's add a flag.
        if not last_step.get('mergeable', True):
            return False
        return True

    def _merge_insert(self, pos: int, s: str) -> None:
        """Merge the insert into the last undo step."""
        last_step = self._undo_stack[-1]
        # Insert s at pos in the current text
        self._text = self._text[:pos] + s + self._text[pos:]
        # Update the step's text to include the new merged text
        last_step['text'] += s
        # The step remains mergeable until seal, undo, redo, or another non-mergeable edit
        # Actually, after merging, the step is still mergeable for future inserts if conditions are met
        # But we need to ensure that subsequent operations don't break the mergeability incorrectly
        # Let's keep mergeable as True for now, but we'll set it to False on seal, undo, redo

    def _add_step(self, step: dict) -> None:
        """Add a step to the undo stack, enforcing max_undo limit, and clearing redo."""
        # Clear redo stack on any new edit
        self._redo_stack.clear()
        # Set mergeable to True for the new step
        step['mergeable'] = True
        self._undo_stack.append(step)
        # Enforce max_undo limit
        if self._max_undo >= 0 and len(self._undo_stack) > self._max_undo:
            # Remove oldest steps
            self._undo_stack = self._undo_stack[-self._max_undo:]
        # Reset seal after a non-sealed edit? No, seal only affects the next insert
        # Actually, seal should be reset after the next insert if it was used for merging or not
        # Let's reset seal after any insert or delete
        self._seal = False

    def _apply_step(self, step: dict, undo: bool) -> None:
        """Apply a step in undo or redo direction."""
        if step['type'] == 'insert':
            if undo:
                # Remove the inserted text
                pos = step['pos']
                text_to_remove = step['text']
                self._text = self._text[:pos] + self._text[pos + len(text_to_remove):]
            else:
                # Re-insert the text
                pos = step['pos']
                text_to_insert = step['text']
                self._text = self._text[:pos] + text_to_insert + self._text[pos:]
        elif step['type'] == 'delete':
            if undo:
                # Re-insert the deleted text
                pos = step['pos']
                text_to_insert = step['text']
                self._text = self._text[:pos] + text_to_insert + self._text[pos:]
            else:
                # Delete the text again
                pos = step['pos']
                text_to_delete = step['text']
                self._text = self._text[:pos] + self._text[pos + len(text_to_delete):]
        
        # After applying, the step is no longer mergeable (since it's been undone/redone)
        step['mergeable'] = False
```