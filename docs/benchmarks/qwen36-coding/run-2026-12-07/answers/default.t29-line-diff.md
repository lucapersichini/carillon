```python
def diff_lines(a: list[str], b: list[str], context: int = 3) -> list[str]:
    if context < 0:
        raise ValueError("context must be non-negative")
    
    n = len(a)
    m = len(b)
    
    # Compute LCS lengths using dynamic programming
    # L[i][j] = length of LCS of a[i:] and b[j:]
    # We need L[i][j] for i from 0..n, j from 0..m
    # L[n][j] = 0 for all j, L[i][m] = 0 for all i
    
    # Create a 2D array for LCS lengths
    # L[i][j] = LCS length of a[i:] and b[j:]
    L = [[0] * (m + 1) for _ in range(n + 1)]
    
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                L[i][j] = 1 + L[i + 1][j + 1]
            else:
                L[i][j] = max(L[i + 1][j], L[i][j + 1])
    
    # Generate edit script
    # Edit script is a list of tuples: ('equal', line_a, line_b), ('delete', line_a, None), ('insert', None, line_b)
    edit_script = []
    i = 0
    j = 0
    
    while i < n or j < m:
        if i < n and j < m and a[i] == b[j]:
            edit_script.append(('equal', a[i], b[j]))
            i += 1
            j += 1
        elif j == m or (i < n and L[i + 1][j] >= L[i][j + 1]):
            # Delete a[i]
            edit_script.append(('delete', a[i], None))
            i += 1
        else:
            # Insert b[j]
            edit_script.append(('insert', None, b[j]))
            j += 1
    
    # Now group edit script into hunks
    # A hunk is a maximal group of changes where consecutive changes are separated by at most 2*context common lines
    # Each hunk includes up to context common lines before the first change and after the last change
    
    # First, identify which edit script entries are changes (delete or insert)
    # Then group them into hunks
    
    # Find indices of changes
    change_indices = [idx for idx, (op, _, _) in enumerate(edit_script) if op != 'equal']
    
    if not change_indices:
        return []
    
    # Group changes into hunks
    # Two changes are in the same hunk if they are separated by at most 2*context common lines
    # We need to count the number of common lines between two consecutive changes
    
    hunks = []  # Each hunk is a list of indices into edit_script
    
    current_hunk = [change_indices[0]]
    
    for k in range(1, len(change_indices)):
        prev_change_idx = change_indices[k - 1]
        curr_change_idx = change_indices[k]
        
        # Count common lines between prev_change_idx and curr_change_idx
        # Common lines are those with op == 'equal' between these indices
        common_count = 0
        for idx in range(prev_change_idx + 1, curr_change_idx):
            if edit_script[idx][0] == 'equal':
                common_count += 1
        
        if common_count <= 2 * context:
            current_hunk.append(curr_change_idx)
        else:
            hunks.append(current_hunk)
            current_hunk = [curr_change_idx]
    
    hunks.append(current_hunk)
    
    # Now, for each hunk, expand to include context lines before and after
    result = []
    
    for hunk in hunks:
        first_change_idx = hunk[0]
        last_change_idx = hunk[-1]
        
        # Find the start of the hunk: include up to context common lines before first_change_idx
        hunk_start = first_change_idx
        # Go backwards to include context common lines
        common_count = 0
        idx = first_change_idx - 1
        while idx >= 0 and common_count < context:
            if edit_script[idx][0] == 'equal':
                common_count += 1
                hunk_start = idx
            idx -= 1
        
        # Find the end of the hunk: include up to context common lines after last_change_idx
        hunk_end = last_change_idx
        common_count = 0
        idx = last_change_idx + 1
        while idx < len(edit_script) and common_count < context:
            if edit_script[idx][0] == 'equal':
                common_count += 1
                hunk_end = idx
            idx += 1
        
        # Extract the hunk lines
        hunk_lines = edit_script[hunk_start:hunk_end + 1]
        
        # Calculate S1, N1, S2, N2
        # S1: 1-based index in a of the hunk's first line from a
        # N1: count of common and deleted lines in the hunk
        # S2: 1-based index in b of the hunk's first line from b
        # N2: count of common and inserted lines in the hunk
        
        # We need to track which lines from a and b are in this hunk
        # Let's compute S1 and S2 by counting lines from a and b before the hunk
        
        # Count lines from a before hunk_start
        lines_a_before = 0
        for idx in range(hunk_start):
            if edit_script[idx][0] in ('equal', 'delete'):
                lines_a_before += 1
        
        # Count lines from b before hunk_start
        lines_b_before = 0
        for idx in range(hunk_start):
            if edit_script[idx][0] in ('equal', 'insert'):
                lines_b_before += 1
        
        S1 = lines_a_before + 1
        S2 = lines_b_before + 1
        
        # Count N1 and N2 in the hunk
        N1 = 0
        N2 = 0
        for op, line_a, line_b in hunk_lines:
            if op == 'equal':
                N1 += 1
                N2 += 1
            elif op == 'delete':
                N1 += 1
            elif op == 'insert':
                N2 += 1
        
        # Format header
        header = f"@@ -{S1},{N1} +{S2},{N2} @@"
        result.append(header)
        
        # Format lines
        for op, line_a, line_b in hunk_lines:
            if op == 'equal':
                result.append(" " + line_a)
            elif op == 'delete':
                result.append("-" + line_a)
            elif op == 'insert':
                result.append("+" + line_b)
    
    return result
```