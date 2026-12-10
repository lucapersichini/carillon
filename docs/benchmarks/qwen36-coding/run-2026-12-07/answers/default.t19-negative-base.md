```python
def to_base(n: int, base: int) -> str:
    if base < -36 or base > 36 or base == 0:
        raise ValueError("base must be in 2..36 or -36..-2")
    if base == 0 or abs(base) < 2:
        raise ValueError("base must be in 2..36 or -36..-2")
    
    if base > 0:
        if n == 0:
            return "0"
        digits = []
        neg = False
        if n < 0:
            neg = True
            n = -n
        while n > 0:
            n, rem = divmod(n, base)
            digits.append(rem)
        if neg:
            return "-" + "".join(_digit_to_char(d) for d in reversed(digits))
        else:
            return "".join(_digit_to_char(d) for d in reversed(digits))
    else:
        # Negative base
        if n == 0:
            return "0"
        digits = []
        while n != 0:
            n, rem = divmod(n, base)
            # In negative base, divmod may give negative remainder
            # We need rem to be in [0, |base|-1]
            if rem < 0:
                rem += abs(base)
                n += 1
            digits.append(rem)
        return "".join(_digit_to_char(d) for d in reversed(digits))


def from_base(text: str, base: int) -> int:
    if base < -36 or base > 36 or base == 0:
        raise ValueError("base must be in 2..36 or -36..-2")
    if base == 0 or abs(base) < 2:
        raise ValueError("base must be in 2..36 or -36..-2")
    
    if not text:
        raise ValueError("empty string")
    
    # Handle sign for positive base
    neg = False
    if base > 0:
        if text.startswith("-"):
            neg = True
            text = text[1:]
        elif text.startswith("+"):
            text = text[1:]
        if not text:
            raise ValueError("lone '-' or '+'")
    else:
        # Negative base: no sign allowed
        if text.startswith("-") or text.startswith("+"):
            raise ValueError("sign not allowed in negative base")
    
    # Validate and convert digits
    abs_base = abs(base)
    result = 0
    for ch in text:
        val = _char_to_digit(ch)
        if val is None or val >= abs_base:
            raise ValueError(f"invalid character '{ch}' for base {base}")
        result = result * base + val
    
    if neg:
        result = -result
    return result


def _digit_to_char(d: int) -> str:
    if 0 <= d <= 9:
        return str(d)
    elif 10 <= d <= 35:
        return chr(ord('a') + d - 10)
    else:
        raise ValueError("digit out of range")


def _char_to_digit(ch: str) -> int | None:
    if '0' <= ch <= '9':
        return ord(ch) - ord('0')
    elif 'a' <= ch <= 'z':
        return ord(ch) - ord('a') + 10
    elif 'A' <= ch <= 'Z':
        return ord(ch) - ord('A') + 10
    else:
        return None
```