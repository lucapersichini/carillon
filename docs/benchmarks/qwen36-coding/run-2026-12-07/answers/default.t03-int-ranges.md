```python
def compress(nums: list[int]) -> str:
    """
    Takes integers in any order, possibly repeated and possibly negative,
    and returns the distinct values in increasing order, separated by commas
    with no spaces. A run of three or more consecutive integers is written
    'first-last'; runs of one or two integers are written as single numbers.
    """
    if not nums:
        return ""
    
    distinct_sorted = sorted(set(nums))
    
    if not distinct_sorted:
        return ""
    
    # Group consecutive runs
    runs = []
    start = distinct_sorted[0]
    prev = distinct_sorted[0]
    
    for i in range(1, len(distinct_sorted)):
        num = distinct_sorted[i]
        if num == prev + 1:
            prev = num
        else:
            runs.append((start, prev))
            start = num
            prev = num
    runs.append((start, prev))
    
    # Format each run
    parts = []
    for start, end in runs:
        if end - start >= 2:
            parts.append(f"{start}-{end}")
        else:
            parts.append(str(start))
    
    return ",".join(parts)


def expand(text: str) -> list[int]:
    """
    Returns the sorted list of the distinct integers that the text names.
    The text is "" (no integers) or comma-separated items, each either an
    integer or a range 'a-b' of two such integers with a <= b.
    Raises ValueError for malformed items or ranges with a > b.
    """
    if text == "":
        return []
    
    # Check for spaces anywhere in the text
    if " " in text:
        raise ValueError("Spaces are not allowed")
    
    items = text.split(",")
    
    # Check for empty items (which would indicate double commas or trailing/leading commas)
    for item in items:
        if item == "":
            raise ValueError("Empty item found")
    
    result = set()
    
    for item in items:
        # Check if it's a range (contains exactly one '-')
        if "-" in item:
            # Split on '-'
            parts = item.split("-")
            # Must have exactly two parts
            if len(parts) != 2:
                raise ValueError(f"Malformed range: {item}")
            
            a_str, b_str = parts
            
            # Validate a_str and b_str are valid integers
            try:
                a = int(a_str)
            except ValueError:
                raise ValueError(f"Malformed integer: {a_str}")
            
            try:
                b = int(b_str)
            except ValueError:
                raise ValueError(f"Malformed integer: {b_str}")
            
            # Check that a <= b
            if a > b:
                raise ValueError(f"Range with a > b: {a}-{b}")
            
            for num in range(a, b + 1):
                result.add(num)
        else:
            # It should be a plain integer
            try:
                num = int(item)
            except ValueError:
                raise ValueError(f"Malformed integer: {item}")
            result.add(num)
    
    return sorted(result)
```