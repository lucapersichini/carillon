```python
def flatten(nested: dict) -> dict:
    """Flatten a nested dictionary into a flat dictionary with dotted keys."""
    result = {}
    
    def _flatten(d, prefix=""):
        for key, value in d.items():
            # Validate key
            if not isinstance(key, str):
                raise ValueError(f"Key must be a string, got {type(key)}")
            if key == "":
                raise ValueError("Key cannot be empty string")
            if "." in key:
                raise ValueError(f"Key cannot contain '.': {key}")
            
            new_key = f"{prefix}.{key}" if prefix else key
            
            if isinstance(value, dict):
                if len(value) == 0:
                    # Empty dict is kept as-is
                    result[new_key] = value
                else:
                    # Recursively flatten non-empty dicts
                    _flatten(value, new_key)
            else:
                # Keep other values as-is
                result[new_key] = value
    
    _flatten(nested)
    return result


def unflatten(flat: dict) -> dict:
    """Unflatten a flat dictionary with dotted keys into a nested dictionary."""
    result = {}
    
    for key, value in flat.items():
        # Validate key
        if not isinstance(key, str):
            raise ValueError(f"Key must be a string, got {type(key)}")
        
        parts = key.split(".")
        
        # Check for empty parts
        for part in parts:
            if part == "":
                raise ValueError(f"Key has empty part: {key}")
        
        # Navigate/create the nested structure
        current = result
        for i, part in enumerate(parts[:-1]):
            if part in current:
                existing = current[part]
                # If existing value is not a dict, conflict
                if not isinstance(existing, dict):
                    raise ValueError(f"Key conflict: '{key}' conflicts with existing key")
                current = existing
            else:
                # Create new dict
                current[part] = {}
                current = current[part]
        
        # Set the final value
        last_part = parts[-1]
        if last_part in current:
            existing = current[last_part]
            # Conflict: existing value is not a dict (or is a dict but we're setting a leaf)
            # Actually, if last_part exists and is not a dict, it's a conflict
            # If last_part exists and is a dict, we're overwriting a dict with a non-dict value
            if isinstance(existing, dict):
                raise ValueError(f"Key conflict: '{key}' conflicts with existing key")
            else:
                raise ValueError(f"Key conflict: '{key}' conflicts with existing key")
        else:
            current[last_part] = value
    
    return result
```