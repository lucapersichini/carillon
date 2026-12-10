```python
import re


def render(template: str, context: dict) -> str:
    """
    Render a template string with a given context dictionary.
    
    The template language supports:
    - Text outside tags is copied unchanged.
    - Tags start with {{ and end at the first }} after them.
    - \{{ outputs {{ without starting a tag.
    - Tags contain a name (dot-separated identifiers) and optional filters separated by |.
    - Filters: upper, lower, strip, len.
    """
    result = []
    i = 0
    n = len(template)
    
    while i < n:
        # Check for escaped {{
        if i < n - 1 and template[i] == '\\' and template[i + 1] == '{':
            # Output {{ and skip the backslash and the first {
            result.append('{{')
            i += 2
            continue
        
        # Check for start of tag {{
        if i < n - 1 and template[i] == '{' and template[i + 1] == '{':
            # Find the closing }}
            close_idx = template.find('}}', i + 2)
            if close_idx == -1:
                raise ValueError("Unclosed tag: {{ with no matching }}")
            
            # Extract the tag content between {{ and }}
            tag_content = template[i + 2:close_idx]
            
            # Parse the tag content: name and optional filters
            parts = tag_content.split('|')
            
            # The first part is the name
            name_str = parts[0].strip()
            
            if not name_str:
                raise ValueError("Empty name in tag")
            
            # Validate and parse the name parts
            name_parts = name_str.split('.')
            for part in name_parts:
                if not part:
                    raise ValueError(f"Empty part in name: {name_str}")
                # Each part must be a non-empty run of ASCII letters, digits, and underscores
                if not re.match(r'^[A-Za-z0-9_]+$', part):
                    raise ValueError(f"Invalid part in name: {part}")
            
            # Look up the value in context
            value = context
            for part in name_parts:
                if not isinstance(value, dict):
                    raise KeyError(f"Cannot access '{part}' on non-dict value")
                if part not in value:
                    raise KeyError(f"Missing key '{part}'")
                value = value[part]
            
            # Convert value to string
            str_value = str(value)
            
            # Apply filters
            filters = parts[1:]
            for filter_str in filters:
                filter_str = filter_str.strip()
                if not filter_str:
                    raise ValueError("Empty filter")
                
                if filter_str == 'upper':
                    str_value = str_value.upper()
                elif filter_str == 'lower':
                    str_value = str_value.lower()
                elif filter_str == 'strip':
                    str_value = str_value.strip()
                elif filter_str == 'len':
                    str_value = str(len(str_value))
                else:
                    raise ValueError(f"Unknown filter: {filter_str}")
            
            result.append(str_value)
            i = close_idx + 2
            continue
        
        # Ordinary character
        result.append(template[i])
        i += 1
    
    return ''.join(result)
```