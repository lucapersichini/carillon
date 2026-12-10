def encode(text: str) -> str:
    if not text:
        return ""
    result = []
    count = 1
    for i in range(1, len(text)):
        if text[i] == text[i-1]:
            count += 1
        else:
            result.append(f"{count}{text[i-1]}")
            count = 1
    result.append(f"{count}{text[-1]}")
    return "".join(result)

def decode(code: str) -> str:
    result = []
    num = 0
    has_num = False
    for ch in code:
        if ch.isdigit():
            num = num * 10 + int(ch)
            has_num = True
        else:
            if not has_num:
                raise ValueError("Malformed code: character without a length")
            result.append(ch * num)
            num = 0
            has_num = False
    if has_num:
        raise ValueError("Malformed code: trailing length without character")
    return "".join(result)
