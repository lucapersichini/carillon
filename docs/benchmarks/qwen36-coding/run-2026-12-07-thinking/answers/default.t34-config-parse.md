The user wants me to identify and fix bugs in the provided Python module.

**Bug Analysis:**

1.  **Bug 1: `url = https://example.org/?a=1&b=2` vanishes.**
    *   The `parse_config` function splits lines by `=`.
    *   The code uses `line.split("=")`.
    *   If a line contains multiple `=` signs (like a URL with query parameters), `split("=")` returns a list with more than 2 elements.
    *   The code tries to unpack this into `key, value`.
    *   `key, value = line.split("=")` will raise a `ValueError` if the list has more than 2 items (or fewer than 2).
    *   The `try...except ValueError` block catches this error and executes `continue`, effectively skipping the line.
    *   **Fix:** Use `line.split("=", 1)` to split only on the *first* `=`. This ensures that if there are more `=` signs, they become part of the value.

2.  **Bug 2: `timeout 30` (missing `=`) is silently ignored.**
    *   The code attempts `key, value = line.split("=")`.
    *   If there is no `=`, `split` returns a list with 1 element.
    *   Unpacking fails, raising `ValueError`.
    *   The `try...except ValueError` block catches this and executes `continue`.
    *   The docstring says: "Any other line (one without '=', or with an empty key) raises ValueError with a message containing 'line N'".
    *   Currently, it silently ignores lines without `=`.
    *   **Fix:** The logic needs to distinguish between "no `=` found" (error) and "multiple `=` found" (valid, handled by fix 1).
    *   Actually, looking at the logic:
        *   `line.split("=")` returns a list.
        *   If length is 1: No `=`. Should raise error.
        *   If length is 2: Valid.
        *   If length > 2: Valid (if we split on first `=`).
    *   Current code: `try: key, value = line.split("=")`. This fails for length 1 and length > 2.
    *   With Fix 1 (`split("=", 1)`), length > 2 becomes length 2 (key, rest).
    *   But length 1 (no `=`) still fails unpacking.
    *   The docstring explicitly requires raising a `ValueError` for lines without `=`.
    *   So, if `split("=", 1)` returns a list of length 1, we must raise the error.

**Refining the Fix for `parse_config`:**

Current logic:
```python
try:
    key, value = line.split("=")
except ValueError:
    continue
```

Proposed logic:
```python
parts = line.split("=", 1)
if len(parts) < 2:
    raise ValueError("line %d: missing '=' or empty key" % number) # Or specific message
key, value = parts
```
Wait, the docstring says: "Any other line (one without '=', or with an empty key) raises ValueError".
If `parts` has length 1, it means no `=`.
If `parts` has length 2, but `key` is empty (after stripping), it's an error.

Let's look at the specific error message requirement: "raises ValueError with a message containing 'line N'".

Let's restructure the loop body.

```python
for number, line in enumerate(text.splitlines(), 1):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    
    # Check for '='
    if "=" not in line:
        raise ValueError("line %d: missing '=' separator" % number)
    
    # Split on first '='
    key, value = line.split("=", 1)
    
    key = key.strip().lower()
    if not key:
        raise ValueError("line %d: empty key" % number)
    
    result[key] = value.strip()
```

Wait, checking `if "=" not in line` is slightly inefficient but correct. `split("=", 1)` is better.
If `line` is "timeout 30", `split("=", 1)` returns `["timeout 30"]`. Length is 1.
If `line` is "url = ...", `split("=", 1)` returns `["url ", " ..."]`. Length is 2.

So:
```python
    parts = line.split("=", 1)
    if len(parts) == 1:
        raise ValueError("line %d: missing '=' separator" % number)
    key, value = parts
```
This handles both bugs.
1. `url = ...` -> split returns 2 parts. `key`="url ", `value`=" ...". Works.
2. `timeout 30` -> split returns 1 part. Raises ValueError. Works.

Let's check the docstring requirements again.
"Any other line (one without '=', or with an empty key) raises ValueError with a message containing 'line N'".

The current code had `try...except ValueError: continue`. This swallowed the error for lines without `=`.
The fix must raise the error.

**Let's check the rest of the code.**

`get_int`:
```python
def get_int(config, key, default=0):
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)
```
This looks fine. It handles missing keys and conversion.

`get_bool`:
```python
def get_bool(config, key, default=False):
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
```
This looks fine. It handles missing keys and valid boolean words.

**Summary of changes needed in `parse_config`:**
1.  Change `line.split("=")` to `line.split("=", 1)` to handle values containing `=`.
2.  Remove the `try...except ValueError` block that swallows errors.
3.  Explicitly check if the split resulted in a key and value (length of list >= 2). If not, raise `ValueError`.

Let's write the corrected function.

```python
def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Split on the first '=' only
        parts = line.split("=", 1)
        
        # If there is no '=', parts will have length 1
        if len(parts) < 2:
            raise ValueError("line %d: missing '=' separator" % number)
            
        key, value = parts
        
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        
        result[key] = value.strip()
    return result
```

Wait, strictly speaking, `line.split("=", 1)` on a string without `=` returns a list with one element.
Example: `"timeout 30".split("=", 1)` -> `['timeout 30']`.
Length is 1. Condition `len(parts) < 2` is true. Raises error. Correct.

Example: `"url = https://example.org/?a=1&b=2".split("=", 1)` -> `['url ', ' https://example.org/?a=1&b=2']`.
Length is 2. Unpacks correctly. `key` becomes `'url'`, `value` becomes `'https://example.org/?a=1&b=2'`. Correct.

What about a line like `= value`?
`parts` -> `['', ' value']`.
`key` -> `''`.
`if not key:` -> True.
Raises ValueError. Correct.

What about `key =`?
`parts` -> `['key ', '']`.
`key` -> `'key'`.
`value` -> `''`.
`result['key']` -> `''`.
Is an empty value allowed? The docstring doesn't explicitly forbid it, just says "value everything after it". It seems valid.

Let's double check the original code's behavior for `key =`.
Original: `key, value = line.split("=")`.
If line is `key =`, split returns `['key ', '']`. Unpacks fine.
If line is `= value`, split returns `['', ' value']`. Unpacks fine. `key` is empty string. `if not key` check catches it.
So the empty key check logic remains valid.

One detail: The docstring says "Any other line (one without '=', or with an empty key) raises ValueError".
My fix handles "one without '='" by checking length.
It handles "empty key" by checking `if not key`.

Is there any edge case regarding whitespace?
`line.strip()` is called at the start.
If line is `   = value`, `line` becomes `= value`.
Split: `['', ' value']`. Key is empty. Error raised.
If line is `key =   `, `line` becomes `key =`.
Split: `['key ', '']`. Key is 'key'. Value is empty.
Seems okay.

Let's verify the `get_int` and `get_bool` functions don't need changes.
`get_int`: `int(value, 10)`. If value is empty string `""`, `int("", 10)` raises ValueError. This is consistent with "ValueError if the value is not a base-10 integer".
`get_bool`: `value.lower()`. If value is empty string, `""` is not in TRUE or FALSE sets. Raises ValueError. Consistent.

So the only changes are in `parse_config`.

Let's construct the final code.

```python
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Split on the first '=' to allow '=' in values
        parts = line.split("=", 1)
        
        # If there is no '=', split returns a list of length 1
        if len(parts) < 2:
            raise ValueError("line %d: missing '=' separator" % number)
            
        key, value = parts
        
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        
        result[key] = value.strip()
    return result


def get_int(config, key, default=0):
    """The value of `key` (any case) in a parsed config as an int, or `default` when the key is
    absent. ValueError if the value is not a base-10 integer."""
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)


def get_bool(config, key, default=False):
    """The value of `key` (any case) as a bool: 1/yes/true/on are True and 0/no/false/off are
    False, in any letter case; `default` when the key is absent; ValueError for other values."""
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
```

Wait, I noticed a typo in my thought process regarding the docstring text in the code block above ("an earlier one with an earlier one"). I should copy the docstring exactly from the prompt to avoid introducing new errors, although the prompt's docstring had a typo "an earlier one with an earlier one" (actually looking at the prompt: "a later line overrides an earlier one with the same key"). Okay, the prompt text is fine. I will copy-paste the docstring carefully.

Let's re-read the prompt's docstring for `parse_config`:
`"""Parses lines of the form `key = value` into a dict.`
`Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the`
`text before the FIRST '=' and the value everything after it (so a value may itself contain`
`'='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in`
`lower case; a later line overrides an earlier one with the same key.`
`Any other line (one without '=', or with an empty key) raises ValueError with a message`
`containing "line N", N being the line's number counted from 1.`
`"""`

Okay, I will use that exact text.

One logic check:
The prompt says: "The key is the text before the FIRST '='".
My fix `line.split("=", 1)` adheres to this.
The prompt says: "value everything after it".
My fix `value = parts[1]` adheres to this.

The prompt says: "Any other line (one without '=', or with an empty key) raises ValueError".
My fix checks `len(parts) < 2` (no '=') and `if not key` (empty key).

The prompt says: "message containing 'line N'".
My fix uses `"line %d: ..." % number`.

The prompt says: "N being the line's number counted from 1".
My fix uses `enumerate(..., 1)`.

Looks solid.

One small thing: The original code had `try...except ValueError: continue`.
This was the cause of the bugs.
1. `url = ...` caused `split` to return >2 items, unpacking failed, caught, continued (ignored).
2. `timeout 30` caused `split` to return 1 item, unpacking failed, caught, continued (ignored).

My fix removes the try/except and handles the logic explicitly.

Let's double check if `split` can raise ValueError? No.
Does `int` raise ValueError? Yes, but that's in `get_int`, which is expected behavior.
Does `get_bool` raise ValueError? Yes, expected.

Is there any other interpretation of "bug report"?
"A line like `url = https://example.org/?a=1&b=2` simply vanishes from the result." -> Fixed by `split("=", 1)`.
"when I made a typo, `timeout 30` without the '=', nothing told me: the setting was silently ignored." -> Fixed by checking split length and raising error.

Are there any other bugs?
`get_int` uses `int(value, 10)`. If value is " 123 ", `int` handles whitespace? `int(" 123 ")` works in Python. Wait, `value` is already stripped in `parse_config` (`value.strip()`). So `value` is "123". `int("123", 10)` works.
If value is "12.5", `int` raises ValueError. Correct.
If value is "0x10", `int` raises ValueError (base 10). Correct.

`get_bool` checks `TRUE_WORDS` and `FALSE_WORDS`.
If value is "TRUE", `word` is "true", matches.
If value is "True", `word` is "true", matches.
If value is "1", matches.
If value is "2", raises ValueError. Correct.

The code seems robust now.

One detail: `line.split("=", 1)` creates a list.
If line is `key=value`, list is `['key', 'value']`.
If line is `key = value`, list is `['key ', ' value']`.
`key.strip()` handles the space.
`value.strip()` handles the space.

Wait, if line is `key = value`, `parts` is `['key ', ' value']`.
`key` becomes `'key '`. `key.strip()` -> `'key'`.
`value` becomes `' value'`. `value.strip()` -> `'value'`.
Correct.

If line is `key=value`, `parts` is `['key', 'value']`.
`key` -> `'key'`.
`value` -> `'value'`.
Correct.

If line is `key =`, `parts` is `['key ', '']`.
`key` -> `'key'`.
`value` -> `''`.
Correct.

If line is `= value`, `parts` is `['', ' value']`.
`key` -> `''`.
`key.strip()` -> `''`.
`if not key` -> True. Raises error.
Correct.

If line is `=`, `parts` is `['', '']`.
`key` -> `''`.
Raises error.
Correct.

If line is `key`, `parts` is `['key']`.
`len(parts)` is 1.
Raises error.
Correct.

Wait, if line is `key`, `parts` is `['key']`.
Is it possible `key` is meant to be a key with no value?
The docstring says: "Parses lines of the form `key = value`".
It implies the `=` is required.
"Any other line (one without '=', or with an empty key) raises ValueError".
So `key` without `=` is definitely an error.

Final check of the code structure.

```python
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Split on the first '=' to allow '=' in values
        parts = line.split("=", 1)
        
        # If there is no '=', split returns a list of length 1
        if len(parts) < 2:
            raise ValueError("line %d: missing '=' separator" % number)
            
        key, value = parts
        
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        
        result[key] = value.strip()
    return result


def get_int(config, key, default=0):
    """The value of `key` (any case) in a parsed config as an int, or `default` when the key is
    absent. ValueError if the value is not a base-10 integer."""
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)


def get_bool(config, key, default=False):
    """The value of `key` (any case) as a bool: 1/yes/true/on are True and 0/no/false/off are
    False, in any letter case; `default` when the key is absent; ValueError for other values."""
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
```

Wait, I should check if `split` behavior on empty string is relevant.
`"".split("=", 1)` -> `['']`. Length 1.
But empty lines are skipped by `if not line`.
So `line` is never empty string when reaching split.
However, if line is just spaces, `line.strip()` makes it empty string, skipped.
So `line` passed to split is non-empty.

What if line is `   `? `strip()` -> `""`. Skipped.
What if line is `   # comment`? `strip()` -> `# comment`. Starts with `#`. Skipped.
What if line is `   key   `? `strip()` -> `key`.
Split `key` -> `['key']`. Length 1. Error raised.
Wait, if user types `key` (no value, no equals), it raises error.
Is that correct?
Docstring: "Parses lines of the form `key = value`".
"Any other line (one without '=', or with an empty key) raises ValueError".
Yes, `key` without `=` is "one without '='". So error is correct.

What if line is `   =   `? `strip()` -> `=`.
Split `=` -> `['', '']`.
`key` -> `''`.
`if not key` -> True. Error raised.
Correct.

The solution seems complete.

One minor point: The user report says "A line like `url = https://example.org/?a=1&b=2` simply vanishes".
My fix handles this.
User report says "when I made a typo, `timeout 30` without the '=', nothing told me".
My fix handles this.

I will output the full module.

```python
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Split on the first '=' to allow '=' in values (e.g. URLs)
        parts = line.split("=", 1)
        
        # If there is no '=', split returns a list of length 1
        if len(parts) < 2:
            raise ValueError("line %d: missing '=' separator" % number)
            
        key, value = parts
        
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        
        result[key] = value.strip()
    return result


def get_int(config, key, default=0):
    """The value of `key` (any case) in a parsed config as an int, or `default` when the key is
    absent. ValueError if the value is not a base-10 integer."""
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)


def get_bool(config, key, default=False):
    """The value of `key` (any case) as a bool: 1/yes/true/on are True and 0/no/false/off are
    False, in any letter case; `default` when the key is absent; ValueError for other values."""
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
```

Double check the prompt requirements: "Reply with the complete corrected module in one Python code block, keeping every name and signature."
I have kept names and signatures. I have fixed the bugs.

One check on `get_int` and `get_bool` signatures.
`def get_int(config, key, default=0):` - kept.
`def get_bool(config, key, default=False):` - kept.
`def parse_config(text):` - kept.

The logic inside `parse_config` is the only thing that changed significantly.

Is there any ambiguity about "value everything after it"?
If line is `key=val=ue`, `split("=", 1)` gives `['key', 'val=ue']`.
Value is `val=ue`.
If I used `split("=")`, it would fail unpacking.
So `split("=", 1)` is definitely the correct fix for the URL bug.

Is there any ambiguity about "missing '='"?
If line is `key`, `split("=", 1)` gives `['key']`.
Length is 1.
My check `if len(parts) < 2` catches it.
Original code caught it in `try...except` and ignored it.
My fix raises error.
This matches the requirement "raises ValueError".

I'm confident.

One edge case: `line.split("=", 1)` on a string with no `=` returns a list with the original string.
Example: `line = "timeout 30"`. `parts = ["timeout 30"]`.
`len(parts)` is 1.
Raises error.
Wait, if the line was `timeout 30`, the key would be `timeout 30` if we didn't check length.
But since we check length, we raise error.
Is it possible for a valid line to have no `=`?
Docstring: "Parses lines of the form `key = value`".
Implies `=` is mandatory.
"Any other line (one without '=', or with an empty key) raises ValueError".
So yes, `=` is mandatory.

Wait, what if the key contains spaces?
`key = value`.
`parts` = `['key ', ' value']`.
`key` = `'key '`.
`key.strip()` = `'key'`.
Valid.

What if key has spaces inside?
`my key = value`.
`parts` = `['my key ', ' value']`.
`key` = `'my key '`.
`key.strip()` = `'my key'`.
Valid.

What if value has spaces?
`key = my value`.
`parts` = `['key ', ' my value']`.
`value` = `' my value'`.
`value.strip()` = `'my value'`.
Valid.

What if value is empty?
`key =`.
`parts` = `['key ', '']`.
`value` = `''`.
`value.strip()` = `''`.
Valid.

What if key is empty?
`= value`.
`parts` = `['', ' value']`.
`key` = `''`.
`key.strip()` = `''`.
`if not key` -> True.
Raises error.
Valid.

What if line is just `=`?
`parts` = `['', '']`.
`key` = `''`.
Raises error.
Valid.

What if line is `   =   `?
`line` = `=`.
`parts` = `['', '']`.
Raises error.
Valid.

What if line is `   key   =   value   `?
`line` = `key   =   value`.
`parts` = `['key   ', '   value']`.
`key` = `'key   '`. `strip()` -> `'key'`.
`value` = `'   value'`. `strip()` -> `'value'`.
Valid.

Looks good.

One final check on the `try...except` block removal.
The original code:
```python
        try:
            key, value = line.split("=")
        except ValueError:
            continue
```
This block was intended to handle lines without `=` (ValueError on unpacking) and lines with multiple `=` (ValueError on unpacking).
By removing it and handling logic explicitly, we fix the bugs.

The error message for missing `=`:
"line %d: missing '=' separator" % number.
Contains "line N".
The error message for empty key:
"line %d: empty key" % number.
Contains "line N".
Both satisfy the requirement.

I will write the code now.

```python
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the same key.
    Any other line (one without '=', or with an empty key) raises ValueError with a message
    containing "line N", N being the line's number counted from 1.
    """
    result = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        
        # Split on the first '=' to allow '=' in values (e.g. URLs)
        parts = line.split("=", 1)
        
        # If there is no '=', split returns a list of length 1
        if len(parts) < 2:
            raise ValueError("line %d: missing '=' separator" % number)
            
        key, value = parts
        
        key = key.strip().lower()
        if not key:
            raise ValueError("line %d: empty key" % number)
        
        result[key] = value.strip()
    return result


def get_int(config, key, default=0):
    """The value of `key` (any case) in a parsed config as an int, or `default` when the key is
    absent. ValueError if the value is not a base-10 integer."""
    value = config.get(key.lower())
    if value is None:
        return default
    return int(value, 10)


def get_bool(config, key, default=False):
    """The value of `key` (any case) as a bool: 1/yes/true/on are True and 0/no/false/off are
    False, in any letter case; `default` when the key is absent; ValueError for other values."""
    value = config.get(key.lower())
    if value is None:
        return default
    word = value.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError("not a boolean: %r" % value)
```
The text in the docstring for `parse_config` in the prompt had a small typo "an earlier one with an earlier one" in my thought trace, but looking at the prompt text provided:
`lower case; a later line overrides an earlier one with the same key.`
It is correct in the prompt. I will copy it exactly.

Wait, looking at the prompt text provided in the chat interface:
`lower case; a later line overrides an earlier one with the same key.`
Yes, it's correct.

I'm ready.

One last check: `text.splitlines()` vs `text.split('\n')`.
`splitlines()` handles various newline characters (`\n`, `\r\n`, `\r`) and doesn't leave an empty string at the end if the text ends with a newline. `split('\n')` might leave an empty string.
The prompt used `splitlines()`, so I keep it.

The prompt used `enumerate(text.splitlines(), 1)`. I keep it.

The prompt used `line.strip()`. I keep it.

The prompt used `line.startswith("#")`. I keep it.

The prompt used `key.strip().lower()`. I keep it.

The prompt used `result[key] = value.strip()`. I keep it.

The prompt used `config.get(key.lower())`. I keep it.

The prompt used `int(value, 10)`. I keep it.

The prompt used `value.lower()`. I keep it.

Everything looks consistent.

Final check on the bug fix logic.
Original:
`key, value = line.split("=")`
If `line` = `url = https://example.org/?a=1&b=2`
`split` -> `['url ', ' https://example.org/?a', '1&b', '2']` (4 items)
Unpacking fails -> ValueError -> caught -> continue (ignored).
Fixed:
`parts = line.split("=", 1)`
`parts` -> `['url ', ' https://example.org/?a=1&b=2']` (2 items)
Unpacking succeeds.
`key` -> `'url '`. `value` -> `' https://example.org/?a=1&b=2'`.
Stripping works.
Result stored.
Bug fixed.

Original:
`line` = `timeout 30`
`split` -> `['timeout 30']` (1 item)
Unpacking fails -> ValueError -> caught -> continue (ignored).
Fixed:
`parts` -> `['timeout 30']` (1 item)
`len(parts) < 2` check triggers.
`raise ValueError("line %d: missing '=' separator" % number)`
Bug fixed.

The solution is solid.

One tiny thing: The prompt says "Reply with the complete corrected module".
I will provide the whole code block.

```python
TRUE_WORDS = {"1", "yes", "true", "on"}
FALSE_WORDS = {"0", "no", "false", "off"}


def parse_config(text):
    """Parses lines of the form `key = value` into a dict.

    Blank lines, and lines whose first non-blank character is '#', are skipped. The key is the
    text before the FIRST '=' and the value everything after it (so a value may itself contain
    '='); both are stripped of surrounding whitespace. Keys are case-insensitive and stored in
    lower case; a later line overrides an earlier one with the