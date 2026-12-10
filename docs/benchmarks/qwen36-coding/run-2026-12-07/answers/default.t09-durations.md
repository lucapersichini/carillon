```python
def parse_duration(text: str) -> int:
    if not text:
        raise ValueError("Empty text")
    
    # Valid units in order
    units = ['d', 'h', 'm', 's']
    unit_seconds = {'d': 86400, 'h': 3600, 'm': 60, 's': 1}
    
    total = 0
    i = 0
    n = len(text)
    last_unit_index = -1
    
    while i < n:
        # Parse number
        if i >= n or not text[i].isdigit():
            raise ValueError(f"Expected digit at position {i}")
        
        num_start = i
        while i < n and text[i].isdigit():
            i += 1
        
        number = int(text[num_start:i])
        
        # Parse unit
        if i >= n:
            raise ValueError("Number has no unit")
        
        unit = text[i]
        if unit not in unit_seconds:
            raise ValueError(f"Unknown unit: {unit}")
        
        unit_idx = units.index(unit)
        
        # Check unit order
        if unit_idx <= last_unit_index:
            raise ValueError(f"Unit out of order or repeated: {unit}")
        
        last_unit_index = unit_idx
        
        total += number * unit_seconds[unit]
        i += 1
    
    return total


def format_duration(seconds: int) -> str:
    if seconds < 0:
        raise ValueError("Seconds cannot be negative")
    
    if seconds == 0:
        return "0s"
    
    days = seconds // 86400
    seconds %= 86400
    
    hours = seconds // 3600
    seconds %= 3600
    
    minutes = seconds // 60
    seconds %= 60
    
    parts = []
    if days > 0:
        parts.append(f"{days}d")
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if seconds > 0:
        parts.append(f"{seconds}s")
    
    return "".join(parts)
```