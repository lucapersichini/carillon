```python
def encode(text: str) -> str:
    if not text:
        return ""
    
    result = []
    current_char = text[0]
    count = 1
    
    for i in range(1, len(text)):
        if text[i] == current_char:
            count += 1
        else:
            result.append(f"{count}{current_char}")
            current_char = text[i]
            count = 1
    
    result.append(f"{count}{current_char}")
    return "".join(result)


def decode(code: str) -> str:
    if not code:
        return ""
    
    result = []
    i = 0
    n = len(code)
    
    while i < n:
        # Parse the length (digits)
        if i >= n or not code[i].isdigit():
            raise ValueError("Malformed code: character without a length before it")
        
        length_str = ""
        while i < n and code[i].isdigit():
            length_str += code[i]
            i += 1
        
        # Now we should have a character
        if i >= n:
            raise ValueError("Malformed code: length at the end with no character after it")
        
        char = code[i]
        i += 1
        
        result.append(char * int(length_str))
    
    return "".join(result)
```