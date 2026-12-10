```python
def to_bt(n: int) -> str:
    """Convert an integer to balanced ternary string."""
    if n == 0:
        return "0"
    
    digits = []
    num = n
    
    while num != 0:
        remainder = num % 3
        if remainder == 0:
            digits.append('0')
            num = num // 3
        elif remainder == 1:
            digits.append('+')
            num = (num - 1) // 3
        else:  # remainder == 2
            digits.append('-')
            num = (num + 1) // 3
    
    # Reverse to get most significant digit first
    return ''.join(reversed(digits))


def from_bt(s: str) -> int:
    """Convert a balanced ternary string to an integer."""
    if not s:
        raise ValueError("Empty string")
    
    for c in s:
        if c not in ('-', '0', '+'):
            raise ValueError(f"Invalid character: {c}")
    
    result = 0
    for c in s:
        result *= 3
        if c == '+':
            result += 1
        elif c == '-':
            result -= 1
        # '0' adds nothing
    
    return result
```