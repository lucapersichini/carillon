ID = "t10-bracket-error"
TIER = 1
ENTRY = ["first_bracket_error"]
PROMPT = r"""Write a Python function `first_bracket_error(text: str) -> int` that checks the brackets (), [] and {} of `text`; all other characters are ignored, except the backslash.
A backslash makes the character right after it an ordinary character, whatever that character is: in \( the parenthesis is not a bracket; in \\( the second backslash is the ordinary character and the parenthesis is a bracket. A backslash that is the last character of the text does nothing.

Read the text from left to right. Return the index (in `text`) of the first problem:
- a closing bracket when no bracket is open, or one that does not match the most recently opened bracket still open: return the index of that closing bracket;
- if the text ends while brackets are still open: return the index of the earliest of the opening brackets still open.
Return -1 if there is no problem.
Examples: first_bracket_error("a(b[c]d)e") == -1, first_bracket_error("([)]") == 2, first_bracket_error("x)") == 1, first_bracket_error("{[(") == 0, first_bracket_error("(()]") == 3, first_bracket_error(r"\(") == -1."""

REFERENCE = r'''
def first_bracket_error(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch in "([{":
            stack.append(i)
        elif ch in pairs:
            if not stack or text[stack[-1]] != pairs[ch]:
                return i
            stack.pop()
        i += 1
    return stack[0] if stack else -1
'''

MUTANTS = [
    # returns the innermost unclosed bracket
    r'''
def first_bracket_error(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch in "([{":
            stack.append(i)
        elif ch in pairs:
            if not stack or text[stack[-1]] != pairs[ch]:
                return i
            stack.pop()
        i += 1
    return stack[-1] if stack else -1
''',
    # an escape is recognised by looking at the previous character only
    r'''
def first_bracket_error(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for i, ch in enumerate(text):
        if i > 0 and text[i - 1] == "\\":
            continue
        if ch in "([{":
            stack.append(i)
        elif ch in pairs:
            if not stack or text[stack[-1]] != pairs[ch]:
                return i
            stack.pop()
    return stack[0] if stack else -1
''',
    # one counter per kind: crossed brackets are not seen
    r'''
def first_bracket_error(text):
    opens = {"(": 0, "[": 0, "{": 0}
    first = {"(": [], "[": [], "{": []}
    pairs = {")": "(", "]": "[", "}": "{"}
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch in opens:
            opens[ch] += 1
            first[ch].append(i)
        elif ch in pairs:
            if not opens[pairs[ch]]:
                return i
            opens[pairs[ch]] -= 1
            first[pairs[ch]].pop()
        i += 1
    left = [p for v in first.values() for p in v]
    return min(left) if left else -1
''',
    # the end of the text is reported instead of the unclosed bracket
    r'''
def first_bracket_error(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch in "([{":
            stack.append(i)
        elif ch in pairs:
            if not stack or text[stack[-1]] != pairs[ch]:
                return i
            stack.pop()
        i += 1
    return len(text) if stack else -1
''',
]


def check(ns):
    f = ns["first_bracket_error"]
    cases = [
        ("", -1), ("abc", -1), ("()", -1), ("([]{})", -1), ("a(b[c]d)e", -1), ("a(b)c[d{e}f]g", -1), ("(((" + ")))", -1),
        ("(]", 1), (")", 0), ("x)", 1), ("([)]", 2), ("(()))", 4), ("((", 0), ("{[(", 0), ("(()", 0), ("[{}](", 4),
        ("a(b[c]d", 1), ("}{", 0), ("(}", 1), ("([]", 0), ("()(", 2), ("(a)[b", 3), ("(()]", 3), ("{(})", 2),
        ("[(])", 2), ("a]b(", 1), ("((a)", 0), ("x{y[z(w)v]u", 1), ("<>", -1), ("<(>)", -1),
        (r"\(", -1), (r"(\)", 0), (r"\\(", 2), (r"a\\\)", -1), ("(\\", 0), ("\\", -1), (r"\)(", 2), (r"[\]]", -1),
        (r"\\)", 2), (r"(\\)", -1), (r"\\\\(", 4), (r"\a(", 2), (r"(\]", 0), (r"x\\]", 3), (r"{\\\\}", -1),
        ("(" * 5000 + ")" * 5000, -1), ("(" * 5000 + ")" * 4999, 0), ("([" * 3000 + "])" * 3000, -1),
        ("[" + "()" * 3000 + "}", 6001), ("()" * 3000 + "(" + "[]" * 10, 6000),
    ]
    for text, want in cases:
        got = f(text)
        assert got == want, "first_bracket_error(%r) must be %d, not %r" % (text[:40], want, got)
