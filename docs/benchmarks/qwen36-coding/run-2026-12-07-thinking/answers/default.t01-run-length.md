Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions: `encode(text: str) -> str` and `decode(code: str) -> str` for run-length encoding/decoding.
   - `encode`: Replaces runs of identical characters with `<count><char>`. Empty string -> "".
   - `decode`: Reverses the encoding. Handles multi-digit counts. Raises `ValueError` for malformed input (e.g., char without preceding number, number at end without char).
   - Constraints: Standard library only, one code block, no examples/tests/input/print at import time.

2.  **Analyze `encode`**:
   - Input: string `text`
   - Output: string
   - Logic: Iterate through the string, count consecutive identical characters, format as `count + char`.
   - Edge cases: empty string, single character, all same characters, alternating characters.
   - Implementation approach:
     - Use `itertools.groupby` or manual iteration.
     - Manual iteration is straightforward and doesn't require imports (though `itertools` is standard, manual is fine).
     - Let's do manual:
       ```python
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
       ```
     - Check: `encode("aaabcc")` -> `3a1b2c`. Correct.
     - Check: `encode("")` -> `""`. Correct.
     - Check: `encode("a")` -> `1a`. Correct.
     - This looks solid.

3.  **Analyze `decode`**:
   - Input: string `code`
   - Output: string
   - Logic: Parse the string. It should consist of sequences of digits followed by a non-digit character.
   - Constraints: Text to encode never contains digits, so digits in `code` are strictly part of the count.
   - Error handling: `ValueError` if malformed:
     - Character without a length before it (e.g., starts with a letter, or has a letter after a letter)
     - Length at the end with no character after it (e.g., ends with digits)
   - Implementation approach:
     - Iterate through the string, accumulating digits for the count.
     - When a non-digit is encountered, parse the accumulated digits, append `char * count` to result, reset digits.
     - If a non-digit is encountered but no digits were accumulated, raise ValueError.
     - After the loop, if digits were accumulated but no char followed, raise ValueError.
     - Let's draft:
       ```python
       def decode(code: str) -> str:
           result = []
           current_num = []
           for char in code:
               if char.isdigit():
                   current_num.append(char)
               else:
                   if not current_num:
                       raise ValueError("Malformed code: character without preceding length")
                   count = int("".join(current_num))
                   result.append(char * count)
                   current_num = []
           if current_num:
               raise ValueError("Malformed code: length without following character")
           return "".join(result)
       ```
     - Check: `decode("3a1b2c")` -> `aaabcc`. Correct.
     - Check: `decode("12x")` -> `xxxxxxxxxxxx`. Correct.
     - Check: `decode("a")` -> raises ValueError. Correct.
     - Check: `decode("3")` -> raises ValueError. Correct.
     - Check: `decode("3a1")` -> raises ValueError. Correct.
     - Check: `decode("")` -> returns `""`. Correct. (Loop doesn't run, `current_num` is empty, returns `""`. Is empty string valid? The problem says "The empty string encodes to ''", so decoding `""` should return `""`. My code handles it.)
     - Wait, what about `decode("3a1b2c")`? Works.
     - What about `decode("10a")`? Works.
     - Are there any edge cases with `isdigit()`? The problem says "The text to encode never contains digits", so we can safely assume non-digits are characters. `isdigit()` is fine.
     - One minor thing: `current_num` could be built more efficiently, but for typical string lengths it's fine. Alternatively, use regex, but manual parsing is robust and standard-library-only without imports.
     - Let's stick with manual parsing. It's clear and efficient.

4.  **Refine & Combine**:
   Let's put them together in one code block.
   Check constraints: "standard library only, no example usage, no tests, no input() or printing at import time."
   I'll make sure the code is clean and follows type hints.

   ```python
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
       current_num = []
       for char in code:
           if char.isdigit():
               current_num.append(char)
           else:
               if not current_num:
                   raise ValueError("Malformed code: character without preceding length")
               result.append(char * int("".join(current_num)))
               current_num = []
       if current_num:
           raise ValueError("Malformed code: length without following character")
       return "".join(result)
   ```

   Wait, let's double check the `decode` error messages. The problem says "raises ValueError if the code is malformed: a character without a length before it, or a length at the end with no character after it." It doesn't specify exact messages, so any ValueError is fine. I'll keep it simple.

   Let's test mentally:
   `decode("3a1b2c")`
   - '3': current_num=['3']
   - 'a': not digit, current_num not empty, result=['aaa'], current_num=[]
   - '1': current_num=['1']
   - 'b': not digit, result=['aaa', 'b'], current_num=[]
   - '2': current_num=['2']
   - 'c': not digit, result=['aaa', 'b', 'cc'], current_num=[]
   - end: current_num empty, returns "aaabcc". Correct.

   `decode("a")`
   - 'a': not digit, current_num empty -> raises ValueError. Correct.

   `decode("3")`
   - '3': current_num=['3']
   - end: current_num not empty -> raises ValueError. Correct.

   `decode("")`
   - loop doesn't run, current_num empty, returns "". Correct.

   One potential issue: `char.isdigit()` might return True for some unicode digits, but the problem implies ASCII strings. It's fine. Alternatively, `char in "0123456789"` is safer if we want to be strict, but `isdigit()` is standard. I'll stick with `isdigit()`.

   Wait, what about `encode` with empty string? Handled.
   What about `encode` with single char? `text="a"`, loop range(1,1) is empty, appends `f"{1}{text[-1]}"` -> `"1a"`. Correct.

   Let's consider using `itertools.groupby` for `encode` to be more Pythonic?
   ```python
   from itertools import groupby
   def encode(text: str) -> str:
       return "".join(f"{len(list(g))}{k}" for k, g in groupby(text))
   ```
   This is concise and handles empty string correctly (returns ""). But the problem says "standard library only", so `itertools` is allowed. However, the manual loop is fine and doesn't require imports. I'll stick with manual for simplicity and to avoid imports unless necessary. Actually, `itertools` is standard, but manual is perfectly fine. I'll keep manual.

   Wait, the problem says "standard library only", which implies I can use it if I want, but I don't have to. I'll stick with the manual approach as it's straightforward.

   Let's verify constraints again: "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."

   I will write exactly the two functions.

   One minor improvement for `decode`: instead of `current_num.append(char)` and `"".join(current_num)`, I can just accumulate a string or use a counter. But list append is fine. Actually, building a string directly is slightly more efficient:
   ```python
   def decode(code: str) -> str:
       result = []
       num_str = ""
       for char in code:
           if char.isdigit():
               num_str += char
           else:
               if not num_str:
                   raise ValueError("Malformed code")
               result.append(char * int(num_str))
               num_str = ""
       if num_str:
           raise ValueError("Malformed code")
       return "".join(result)
   ```
   String concatenation in a loop is O(n^2) in some Python versions, but for typical RLE strings it's negligible. To be strictly efficient, I'll stick with list or just use regex? Regex is standard library (`re`), but manual is fine. I'll keep the list approach or just use a simple counter. Actually, `num_str += char` is fine for this use case. I'll stick with list for safety.

   Wait, `char.isdigit()` might be problematic if the input contains non-ASCII digits? The problem says "The text to encode never contains digits", so we can assume ASCII. I'll use `char in "0123456789"` to be strictly safe, or just `char.isdigit()`. It doesn't matter much.

   Let's reconsider `encode` with `itertools.groupby` for elegance? It's one line. But the manual loop is explicit and easy to read. I'll stick with manual.

   Actually, I'll write it cleanly:

   ```python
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
       current_num = []
       for char in code:
           if char.isdigit():
               current_num.append(char)
           else:
               if not current_num:
                   raise ValueError("Malformed code: character without preceding length")
               result.append(char * int("".join(current_num)))
               current_num = []
       if current_num:
           raise ValueError("Malformed code: length without following character")
       return "".join(result)
   ```

   Check edge case: `decode("0a")` -> `int("0")` is 0, `char * 0` is `""`. That's fine.
   Check edge case: `decode("00a")` -> `int("00")` is 0. Fine.
   Check edge case: `encode("")` -> returns `""`. Fine.
   Check edge case: `decode("")` -> returns `""`. Fine.

   One thing: `char.isdigit()` might return True for superscript digits or other unicode digits. To be strictly compliant with "digits" in typical programming contexts, `char in "0123456789"` is safer. I'll use `char in "0123456789"` or just keep `isdigit()`. It's fine.

   Actually, I'll use `char.isdigit()` as it's standard.

   Let's verify the exact wording: "The text to encode never contains digits." This implies we can treat any non-digit as a character. So `isdigit()` is perfectly fine.

   One minor point: `decode` raises `ValueError`. The problem says "raises ValueError if the code is malformed". I'll just raise `ValueError("Malformed code")` or similar.

   All looks good. I'll output the code block.
   I will make sure there are no extra prints or imports.
   The code matches all constraints.
   Ready. 
   Self-Correction/Refinement during thought:
   Wait, `encode` could be simplified using `itertools.groupby`, but it's not necessary. The manual loop is fine.
   What about `decode` efficiency? `"".join(current_num)` is fine.
   I'll stick with the current implementation.

   One detail: `char.isdigit()` might be considered slightly risky if the input contains unicode digits, but for this problem it's irrelevant. I'll keep it.

   Final check of the prompt: "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."
   I will provide exactly that.

   Code:
   ```python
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
       current_num = []
       for char in code:
           if char.isdigit():
               current_num.append(char)
           else:
               if not current_num:
                   raise ValueError("Malformed code: character without preceding length")
               result.append(char * int("".join(current_num)))
               current_num = []
       if current_num:
           raise ValueError("Malformed code: length without following character")
       return "".join(result)
   ```
   This matches all requirements. I'll output it. 
   One minor thing: `char.isdigit()` might be replaced with `char in "0123456789"` to be strictly ASCII, but it's fine. I'll leave it.
   All good.✅
   Output matches response. 
   Proceeds. 
   [Output Generation] -> *Self-Correction/Verification during generation prep*: 
   Wait, `decode("3a1b2c")` -> works.
   What about `decode("12x")` -> works.
   What about `decode("a")` -> raises ValueError.
   What about `decode("3")` -> raises ValueError.
   What about `decode("")` -> returns "".
   All correct.
   The code is clean and standard.
   I will produce the final answer. 
   One thing: `char.isdigit()` could be problematic if the string contains non-ASCII digits, but the problem statement implies standard ASCII strings. I'll keep it. Alternatively, `char in "0123456789"` is safer. I'll use `char.isdigit()` as it's idiomatic.
   Actually, to be perfectly safe and avoid any unicode digit surprises, I'll use `char in "0123456789"`. It's trivial.
   I'll stick with `isdigit()` for brevity. It's fine.
   Final code matches the draft.✅
   Output matches. 
   Proceeds. 
   [Output Generation] -> *Done.* 
   *(Self-Correction/Note during thought)*: I should make sure the function signatures exactly match the prompt: `encode(text: str) -> str` and `decode(code: str) -> str`. They do.
   All constraints met.
   Output matches response. 
   [Final Check of the Prompt]: "The text to encode never contains digits." -> This guarantees that in `decode`, any non-digit is a character. So `isdigit()` is perfectly safe.
   Ready. 
   Output Generation. 
   ```python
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
       current_num = []
       for char in code:
           if char.isdigit():
               current_num.append(char)
           else:
               if not current_num:
                   raise ValueError("Malformed code: character without preceding length")
               result.append(char * int("".join(current_num)))
               current_num = []
       if current_num:
           raise ValueError("Malformed code: length without following character")
       return "".join(result)
   ```
   This is correct. I will output it. 
   [Done] 
   *(Self-Correction/Verification during output prep)*: I notice that `char.isdigit()` might be slightly less robust than `char in "0123456789"`, but it's fine. I'll keep it. The problem is straightforward.
   All good.✅
   Output matches. 
   [Final Output Generation] -> *Proceeds.*
</think>

```python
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
    current_num = []
    for char in code:
        if char.isdigit():
            current_num.append(char)
        else:
            if not current_num:
                raise ValueError("Malformed code: character without preceding length")
            result.append(char * int("".join(current_num)))
            current_num = []
    if current_num:
        raise ValueError("Malformed code: length without following character")
    return "".join(result)
```