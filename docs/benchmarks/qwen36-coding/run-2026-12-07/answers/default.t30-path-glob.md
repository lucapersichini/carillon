```python
def glob_match(pattern: str, path: str) -> bool:
    """
    Match a path against a glob pattern.
    
    The pattern and path are split by '/' into segments.
    - "**" matches zero or more whole segments.
    - Other segments match exactly one path segment using character-level matching.
    """
    # Split pattern and path into segments by '/'
    pattern_segments = pattern.split('/')
    path_segments = path.split('/')
    
    # Validate and parse pattern segments
    parsed_segments = []
    for seg in pattern_segments:
        parsed = _parse_segment(seg)
        parsed_segments.append(parsed)
    
    # Now match parsed_segments against path_segments
    return _match_segments(parsed_segments, 0, path_segments, 0)


def _parse_segment(seg: str) -> list:
    """
    Parse a single pattern segment into a list of tokens.
    Each token is either:
    - ('literal', char)
    - ('wildcard',)  # for ?
    - ('star',)      # for *
    - ('class', chars, negated)  # for [...] or [!...]
    
    Raises ValueError on malformed patterns.
    """
    tokens = []
    i = 0
    n = len(seg)
    
    while i < n:
        c = seg[i]
        
        if c == '\\':
            # Backslash: next char is literal
            if i + 1 >= n:
                raise ValueError("Backslash at end of segment")
            i += 1
            tokens.append(('literal', seg[i]))
            i += 1
            
        elif c == '?':
            tokens.append(('wildcard',))
            i += 1
            
        elif c == '*':
            # Check for **
            if i + 1 < n and seg[i + 1] == '*':
                # It's a ** segment - but we need to check if it's exactly "**" as a whole segment
                # Since we're parsing a single segment, if we see **, it should be the entire segment
                # But let's verify: the segment must be exactly "**"
                # Check that this is the only thing in the segment
                if i != 0 or i + 2 != n:
                    raise ValueError("Two wildcards next to each other not forming **")
                tokens.append(('star_star',))
                i += 2
            else:
                # Single *
                tokens.append(('star',))
                i += 1
                
        elif c == '[':
            # Parse character class
            i += 1
            negated = False
            if i < n and seg[i] == '!':
                negated = True
                i += 1
            elif i < n and seg[i] == '^':
                negated = True
                i += 1
            
            # Collect characters in the class
            chars = []
            if i < n and seg[i] == ']':
                # ] right after [ or [! is literal
                chars.append(']')
                i += 1
            
            while i < n and seg[i] != ']':
                if seg[i] == '\\':
                    if i + 1 >= n:
                        raise ValueError("Backslash at end of segment")
                    i += 1
                    chars.append(seg[i])
                    i += 1
                elif i + 2 < n and seg[i + 1] == '-' and seg[i + 2] != ']':
                    # Range
                    start_char = seg[i]
                    i += 2  # skip to the end char
                    end_char = seg[i]
                    if ord(start_char) > ord(end_char):
                        raise ValueError(f"Range from '{start_char}' to '{end_char}' is invalid")
                    # Add all chars in range
                    for ch in range(ord(start_char), ord(end_char) + 1):
                        chars.append(chr(ch))
                    i += 1
                else:
                    chars.append(seg[i])
                    i += 1
            
            if i >= n:
                raise ValueError("Unclosed bracket")
            # i points to ']', skip it
            i += 1
            
            tokens.append(('class', chars, negated))
            
        else:
            tokens.append(('literal', c))
            i += 1
    
    return tokens


def _match_segments(parsed_segments: list, pi: int, path_segments: list, si: int) -> bool:
    """
    Recursively match parsed pattern segments against path segments.
    
    pi: current index in parsed_segments
    si: current index in path_segments
    """
    n_pat = len(parsed_segments)
    n_path = len(path_segments)
    
    while pi < n_pat and si < n_path:
        seg = parsed_segments[pi]
        
        # Check if this segment is a "**" segment
        if len(seg) == 1 and seg[0][0] == 'star_star':
            # "**" matches zero or more whole segments
            # Try matching zero segments, then one, then two, etc.
            for k in range(si, n_path + 1):
                # Try matching the rest of the pattern against path_segments[k:]
                if _match_segments(parsed_segments, pi + 1, path_segments, k):
                    return True
            return False
        
        # Otherwise, this segment matches exactly one path segment
        if not _match_segment(seg, path_segments[si]):
            return False
        
        pi += 1
        si += 1
    
    # After consuming path segments, check if there are remaining pattern segments
    if pi < n_pat:
        # All remaining pattern segments must be "**" to match zero remaining path segments
        while pi < n_pat:
            seg = parsed_segments[pi]
            if len(seg) == 1 and seg[0][0] == 'star_star':
                pi += 1
            else:
                return False
        return True
    else:
        # No more pattern segments; if there are remaining path segments, no match
        return si == n_path


def _match_segment(tokens: list, path_seg: str) -> bool:
    """
    Match a single pattern segment (list of tokens) against a path segment string.
    """
    i = 0
    n = len(path_seg)
    ti = 0
    nt = len(tokens)
    
    while ti < nt and i < n:
        token = tokens[ti]
        kind = token[0]
        
        if kind == 'literal':
            if path_seg[i] != token[1]:
                return False
            i += 1
            ti += 1
            
        elif kind == 'wildcard':
            # ? matches any one character
            i += 1
            ti += 1
            
        elif kind == 'star':
            # * matches any run of characters (including none)
            # Try matching zero or more characters
            ti += 1
            # For each possible length matched by *
            for j in range(i, n + 1):
                if _match_segment(tokens, path_seg[j:]):
                    return True
            return False
            
        elif kind == 'class':
            chars, negated = token[1], token[2]
            if i >= n:
                return False
            ch = path_seg[i]
            in_class = ch in chars
            if negated:
                if in_class:
                    return False
            else:
                if not in_class:
                    return False
            i += 1
            ti += 1
            
        elif kind == 'star_star':
            # This shouldn't appear here since ** is handled at segment level
            return False
    
    # If we've consumed all tokens, check if we've also consumed the entire path segment
    if ti == nt:
        return i == n
    else:
        # Remaining tokens must match remaining characters
        # But we already handled the while loop above
        return False
```