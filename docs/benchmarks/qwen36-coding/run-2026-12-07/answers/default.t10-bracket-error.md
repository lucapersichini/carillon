```python
def first_bracket_error(text: str) -> int:
    """
    Check brackets (), [], {} in text, ignoring other characters except backslash.
    A backslash escapes the next character, making it ordinary (not a bracket).
    Returns the index of the first error, or -1 if no error.
    """
    stack = []  # Stack of (bracket_char, index) tuples
    i = 0
    n = len(text)
    
    while i < n:
        ch = text[i]
        
        # Check if this character is escaped by a preceding backslash
        # We need to check if the previous character was a backslash that wasn't itself escaped
        is_escaped = False
        if i > 0 and text[i - 1] == '\\':
            # Check if the backslash itself is escaped
            # Count consecutive backslashes before position i
            backslash_count = 0
            j = i - 1
            while j >= 0 and text[j] == '\\':
                backslash_count += 1
                j -= 1
            # If odd number of backslashes, the current char is escaped
            if backslash_count % 2 == 1:
                is_escaped = True
        
        if is_escaped:
            # This character is ordinary, skip it
            i += 1
            continue
        
        if ch == '\\':
            # Backslash: it escapes the next character, but we handle escaping
            # by checking ahead. Just move forward; the next iteration will check
            # if the next char is escaped.
            i += 1
            continue
        
        if ch in '([{':
            # Opening bracket: push onto stack
            stack.append((ch, i))
            i += 1
        elif ch in ')]}':
            # Closing bracket
            if not stack:
                # No open bracket
                return i
            top_char, top_idx = stack[-1]
            # Check if it matches
            if (top_char == '(' and ch == ')') or \
               (top_char == '[' and ch == ']') or \
               (top_char == '{' and ch == '}'):
                stack.pop()
                i += 1
            else:
                # Mismatch
                return i
        else:
            # Other character, ignore
            i += 1
    
    # If stack is not empty, return the index of the earliest open bracket
    if stack:
        # The earliest open bracket is the one at the bottom of the stack
        return stack[0][1]
    
    return -1
```