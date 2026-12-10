```python
def parse_line(line: str, sep: str = ",") -> list[str]:
    """
    Split one line of a CSV-like format into its fields.
    
    Rules:
    - Fields are separated by sep.
    - Backslash escapes the next character anywhere.
    - Quoted fields start with an unescaped double quote.
    - Inside quotes, sep is ordinary, "" is a literal quote.
    - After closing quote, next char must be sep or end of line.
    - sep must be a single character other than '"' and '\\'.
    """
    # Validate sep
    if len(sep) != 1:
        raise ValueError("sep must be a single character")
    if sep == '"' or sep == '\\':
        raise ValueError("sep must not be '\"' or '\\'")
    
    # Check for backslash at the very end of the line
    if line.endswith('\\'):
        raise ValueError("Backslash at the end of the line")
    
    # Process the line character by character
    fields = []
    i = 0
    n = len(line)
    
    while True:
        # Start of a new field
        field_chars = []
        
        # Check if the field is quoted
        if i < n and line[i] == '"':
            # Check if this quote is unescaped
            # Count preceding backslashes to determine if the quote is escaped
            num_backslashes = 0
            j = i - 1
            while j >= 0 and line[j] == '\\':
                num_backslashes += 1
                j -= 1
            # If even number of backslashes (including 0), the quote is unescaped
            if num_backslashes % 2 == 0:
                # This is a quoted field
                i += 1  # Skip the opening quote
                while i < n:
                    if line[i] == '\\':
                        # Escape sequence: next character is literal
                        if i + 1 >= n:
                            raise ValueError("Backslash at the end of the line")
                        field_chars.append(line[i + 1])
                        i += 2
                    elif line[i] == '"':
                        # Check if this quote is unescaped
                        num_backslashes = 0
                        j = i - 1
                        while j >= 0 and line[j] == '\\':
                            num_backslashes += 1
                            j -= 1
                        if num_backslashes % 2 == 0:
                            # Unescaped quote - check if it's a closing quote
                            # A closing quote is an unescaped quote that is not part of a pair
                            # Actually, inside quotes, "" is a literal quote
                            # So we need to check if the next character is also an unescaped quote
                            if i + 1 < n and line[i + 1] == '"':
                                # Check if the next quote is also unescaped
                                num_backslashes2 = 0
                                k = i  # position of the second quote
                                j2 = k - 1
                                while j2 >= 0 and line[j2] == '\\':
                                    num_backslashes2 += 1
                                    j2 -= 1
                                if num_backslashes2 % 2 == 0:
                                    # This is "" -> literal quote
                                    field_chars.append('"')
                                    i += 2
                                    continue
                            # Otherwise, this is the closing quote
                            i += 1  # Skip the closing quote
                            break
                        else:
                            # Escaped quote, treat as literal
                            field_chars.append('"')
                            i += 1
                    else:
                        field_chars.append(line[i])
                        i += 1
                else:
                    # Reached end of line without closing quote
                    raise ValueError("No closing quote for quoted field")
                
                # After closing quote, next character must be sep or end of line
                if i < n and line[i] != sep:
                    raise ValueError("After closing quote, next character must be sep or end of line")
                
                # Skip the separator if present
                if i < n:
                    i += 1  # Skip sep
                
                fields.append(''.join(field_chars))
            else:
                # The quote is escaped, treat it as a literal quote character
                field_chars.append('"')
                i += 1
        else:
            # Unquoted field: read until sep or end of line
            while i < n and line[i] != sep:
                if line[i] == '\\':
                    if i + 1 >= n:
                        raise ValueError("Backslash at the end of the line")
                    field_chars.append(line[i + 1])
                    i += 2
                else:
                    field_chars.append(line[i])
                    i += 1
            
            # Skip the separator if present
            if i < n:
                i += 1  # Skip sep
            
            fields.append(''.join(field_chars))
        
        # Check if we've reached the end
        if i >= n:
            break
    
    return fields
```