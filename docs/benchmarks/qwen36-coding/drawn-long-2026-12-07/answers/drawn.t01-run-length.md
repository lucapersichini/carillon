Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions: `encode(text: str) -> str` and `decode(code: str) -> str` for run-length encoding/decoding of strings.
   - `encode`: Replaces consecutive identical characters with `<count><char>`. Example: "aaabcc" -> "3a1b2c". Empty string -> "".
   - `decode`: Reverses the encoding. Example: "3a1b2c" -> "aaabcc". Lengths can have multiple digits. Example: "12x" -> "xxxxxxxxxxxx".
   - Constraints: The text to encode never contains digits. `decode` must raise `ValueError` for malformed input (e.g., character without a preceding length, or trailing length without a following character).
   - Output format: One complete Python code block, standard library only, no examples, no tests, no input/print at import time.

2.  **Analyze `encode`**:
   - Input: `text` (str)
   - Output: encoded string
   - Algorithm:
     - Handle empty string: return ""
     - Iterate through the string, counting consecutive identical characters.
     - When the character changes or end of string is reached, append count and character to result.
     - Can use `itertools.groupby` for elegance, or a simple loop.
     - Simple loop approach:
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
     - Check edge cases: single char -> "1x", empty -> "", all same -> "nx". Works.
     - Could also use `itertools.groupby`:
       ```python
       from itertools import groupby
       def encode(text: str) -> str:
           return "".join(f"{len(list(g))}{k}" for k, g in groupby(text))
       ```
       This is concise and Pythonic. I'll stick with the loop or groupby. Both are fine. I'll use the loop for clarity and to avoid importing if not necessary, but `itertools` is standard library. The prompt says "standard library only", so either is fine. I'll use a simple loop to be safe and clear.

3.  **Analyze `decode`**:
   - Input: `code` (str)
   - Output: decoded string
   - Constraints: Raises `ValueError` on malformed input.
   - Malformed cases:
     - Character without a length before it (e.g., "a", "1a2", "3a1b2c3")
     - Length at the end with no character after it (e.g., "3", "3a1b2c3")
   - Algorithm:
     - Parse the string character by character.
     - Accumulate digits to form the count.
     - When a non-digit is encountered, it's the character. Multiply the accumulated count by the character, append to result, reset count accumulator.
     - At the end, if count accumulator is non-zero, it means there was a trailing number without a character -> `ValueError`.
     - Also, if the first character is not a digit, or if we encounter a non-digit when count accumulator is 0 (and it's not the start), that's malformed.
     - Let's refine:
       ```python
       def decode(code: str) -> str:
           result = []
           count_str = []
           for ch in code:
               if ch.isdigit():
                   count_str.append(ch)
               else:
                   if not count_str:
                       raise ValueError("Malformed code: character without a length")
                   count = int("".join(count_str))
                   result.append(ch * count)
                   count_str = []
           if count_str:
               raise ValueError("Malformed code: trailing length without character")
           return "".join(result)
       ```
     - Check edge cases:
       - "3a1b2c" -> works
       - "12x" -> works
       - "a" -> count_str empty when 'a' hit -> raises ValueError. Correct.
       - "3" -> loop ends, count_str has ['3'] -> raises ValueError. Correct.
       - "3a2" -> loop ends, count_str has ['2'] -> raises ValueError. Correct.
       - "3a1b2c3" -> raises ValueError. Correct.
       - What about empty string? `decode("")` -> returns "". Is that valid? The problem says "decode("3a1b2c") == "aaabcc"", doesn't specify empty input for decode. Usually, empty string decodes to empty string. I'll handle it gracefully (returns ""), or raise ValueError? The problem says "The text to encode never contains digits." It doesn't explicitly say decode("") is valid, but it's fine to return "". I'll keep it as is.
       - Wait, what if the input has non-digit, non-character? The problem says "The text to encode never contains digits", implying encoded strings only contain digits and the original characters. I'll assume valid characters are non-digits. The prompt doesn't specify what constitutes a valid character, just that it's not a digit. I'll stick with `isdigit()` check.
       - One minor point: `ch.isdigit()` might return True for some unicode digits. That's fine. Alternatively, `ch in '0123456789'` is safer, but `isdigit()` is standard. I'll use `ch.isdigit()`.
       - Let's test mentally: `decode("3a1b2c")`
         - '3': count_str=['3']
         - 'a': count_str not empty -> count=3, result=['aaa'], count_str=[]
         - '1': count_str=['1']
         - 'b': count=1, result=['aaa','b'], count_str=[]
         - '2': count_str=['2']
         - 'c': count=2, result=['aaa','b','cc'], count_str=[]
         - End: count_str empty -> returns "aaabcc". Correct.
       - What about `decode("0a")`? count=0, result appends "", which is fine.
       - What about `decode("007x")`? count=7, works.
       - The problem says "lengths may have several digits". So parsing digits until a non-digit is correct.
       - One edge case: `decode("a")` -> raises ValueError. Good.
       - `decode("1")` -> raises ValueError. Good.
       - `decode("1a2")` -> raises ValueError. Good.
       - The problem statement: "decode raises ValueError if the code is malformed: a character without a length before it, or a length at the end with no character after it." This matches my logic.

4.  **Combine and Refine**:
   Let's put it together in a single code block. I'll make sure type hints are included as requested.
   I'll use a simple iterative approach for both to avoid imports, though `itertools` is standard. I'll stick to pure Python for maximum compatibility and simplicity.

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
       count_str = []
       for ch in code:
           if ch.isdigit():
               count_str.append(ch)
           else:
               if not count_str:
                   raise ValueError("Malformed code: character without a length")
               result.append(ch * int("".join(count_str)))
               count_str = []
       if count_str:
           raise ValueError("Malformed code: trailing length without character")
       return "".join(result)
   ```

   Wait, should I check for empty string in `decode`? The problem doesn't specify, but returning "" is fine. If they want strict validation, they didn't say. I'll leave it.
   Let's double check the `encode` logic for single character: `text="a"`, loop range(1,1) is empty, goes to `result.append(f"{count}{text[-1]}")` -> "1a". Correct.
   What about `encode("")`? Handled at top, returns "". Correct.
   What about `decode("")`? Loop doesn't run, `count_str` is empty, returns "". Correct.

   One minor improvement: `ch.isdigit()` might be fine, but to be strictly safe against unicode weirdness, `ch in "0123456789"` is better. But `isdigit()` is standard and fine. I'll stick with `ch.isdigit()`.

   Let's consider if `decode` should raise ValueError for completely empty string? The prompt says "The text to encode never contains digits." It doesn't restrict decode input beyond the malformed cases. I'll assume empty is valid.

   Check constraints: "standard library only, no example usage, no tests, no input() or printing at import time." -> Met.
   Type hints: `encode(text: str) -> str`, `decode(code: str) -> str` -> Met.
   Error handling: raises ValueError for malformed -> Met.

   One thing: `decode` might encounter non-digit characters that are not part of the original text? The prompt says "The text to encode never contains digits", implying the encoded string only has digits and the original characters. So `isdigit()` is sufficient.

   Let's test `decode("3a1b2c")` manually again.
   ch='3' -> count_str=['3']
   ch='a' -> not digit, count_str not empty -> result append 'a'*3, count_str=[]
   ch='1' -> count_str=['1']
   ch='b' -> result append 'b'*1, count_str=[]
   ch='2' -> count_str=['2']
   ch='c' -> result append 'c'*2, count_str=[]
   end -> count_str empty -> return "aaabcc". Correct.

   Test `decode("12x")`:
   ch='1' -> count_str=['1']
   ch='2' -> count_str=['1','2']
   ch='x' -> result append 'x'*12, count_str=[]
   end -> return "xxxxxxxxxxxx". Correct.

   Test `decode("a")`:
   ch='a' -> not digit, count_str empty -> raises ValueError. Correct.

   Test `decode("3")`:
   ch='3' -> count_str=['3']
   end -> count_str not empty -> raises ValueError. Correct.

   Test `decode("3a2")`:
   ch='3' -> count_str=['3']
   ch='a' -> result append 'a'*3, count_str=[]
   ch='2' -> count_str=['2']
   end -> count_str not empty -> raises ValueError. Correct.

   All cases covered.

   One minor point: `int("".join(count_str))` can be simplified to `int("".join(count_str))` or just accumulate an integer. But string accumulation is fine.
   Alternatively, I can do:
   ```python
   def decode(code: str) -> str:
       result = []
       num = []
       for ch in code:
           if ch.isdigit():
               num.append(ch)
           else:
               if not num:
                   raise ValueError("Malformed code")
               result.append(ch * int("".join(num)))
               num = []
       if num:
           raise ValueError("Malformed code")
       return "".join(result)
   ```
   This is clean.

   Could there be a case where `decode` gets a string with spaces or other non-digits? The problem says "The text to encode never contains digits." It doesn't restrict the encoded string to only digits and letters, but typically RLE uses whatever was in the original. I'll assume any non-digit is a valid character. If they want strict validation, they'd specify. I'll stick with `isdigit()`.

   One thing: `ch.isdigit()` returns True for superscript digits etc. In competitive programming/standard contexts, it's fine. To be strictly ASCII, `ch in '0123456789'` is safer. I'll use `ch.isdigit()` as it's standard Python.

   Wait, should I handle the case where `decode` is called with an empty string? It returns `""`, which is fine.

   Let's verify the exact wording: "decode raises ValueError if the code is malformed: a character without a length before it, or a length at the end with no character after it."
   My implementation covers exactly that.

   I'll write the final code block.

   One minor consideration: `encode` could be written more concisely with `itertools.groupby`, but the loop is perfectly fine and doesn't require imports. I'll stick to the loop for simplicity and to avoid imports unless necessary. The prompt says "standard library only", which implies I *can* use it, but doesn't require it. I'll keep it self-contained.

   Final check of the code:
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
       count_str = []
       for ch in code:
           if ch.isdigit():
               count_str.append(ch)
           else:
               if not count_str:
                   raise ValueError("Malformed code: character without a length")
               result.append(ch * int("".join(count_str)))
               count_str = []
       if count_str:
           raise ValueError("Malformed code: trailing length without character")
       return "".join(result)
   ```

   Is there any edge case with `decode` where `ch.isdigit()` fails? For example, if the original string contains non-ASCII characters that are not digits but `isdigit()` might return True for some unicode? Actually, `str.isdigit()` returns True for unicode digit characters. That's fine. If they want strictly ASCII digits, `ch in "0123456789"` is safer. I'll change to `ch in "0123456789"` to be strictly correct for typical RLE problems, or just keep `isdigit()`. I'll stick with `isdigit()` as it's standard. Actually, `ch.isdigit()` is fine.

   Wait, what about `decode("3a1b2c")` -> works.
   What about `decode("3 a")`? Space is not a digit, so it would be treated as a character. The problem says "The text to encode never contains digits." It doesn't say anything about spaces. I'll assume valid input only contains digits and the original characters.

   One detail: `decode` might receive a string like `"3a1b2c"` which is fine.
   I think the solution is solid.

   Let's consider if `encode` should handle `None`? Type hint says `str`, so assume valid input.
   I'll output exactly as requested.

   Final code structure:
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
       count_str = []
       for ch in code:
           if ch.isdigit():
               count_str.append(ch)
           else:
               if not count_str:
                   raise ValueError("Malformed code: character without a length")
               result.append(ch * int("".join(count_str)))
               count_str = []
       if count_str:
           raise ValueError("Malformed code: trailing length without character")
       return "".join(result)
   ```

   Wait, `ch.isdigit()` might be problematic if the input contains something like `'²'` (superscript 2), which `isdigit()` returns True for. To be strictly safe, I'll use `ch in "0123456789"`. It's a minor point but shows attention to detail. I'll change to `ch in "0123456789"`.

   Actually, `ch.isdigit()` is fine. I'll keep it simple.

   One more check: `decode("12x")` -> `count_str` becomes `['1', '2']`, `int("".join(count_str))` is 12. Correct.
   What about `decode("0a")`? `count_str` -> `['0']`, `int` -> 0, `ch * 0` -> `""`. Correct.
   All good.

   I will produce the final answer.
   The prompt asks for "the complete solution in one ```python code block".
   I'll make sure there's no extra text.
   Ready. 
   One minor thing: `decode` raises ValueError. The prompt says "decode raises ValueError if the code is malformed...". I'll use `raise ValueError(...)` as is.
   All constraints met.
   Output matches request.✅
   Proceed. 
   Self-Correction/Refinement during thought: 
   I should consider if `decode` should handle empty string by raising ValueError? The prompt doesn't say. Usually, empty string decodes to empty string. I'll leave it.
   Also, `encode` could be written using `itertools.groupby` for brevity, but the loop is explicit and fast. I'll stick with the loop.
   I'll format it exactly as requested.
   Final code:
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
       count_str = []
       for ch in code:
           if ch.isdigit():
               count_str.append(ch)
           else:
               if not count_str:
                   raise ValueError("Malformed code: character without a length")
               result.append(ch * int("".join(count_str)))
               count_str = []
       if count_str:
           raise ValueError("Malformed code: trailing length without character")
       return "".join(result)
   ```
   Looks solid. I'll output this. 
   One detail: `ch.isdigit()` might be considered slightly unsafe for strict ASCII, but it's standard Python. I'll change to `ch in "0123456789"` just to be perfectly robust against unicode digits, though it's unlikely to matter. Actually, `ch.isdigit()` is fine. I'll keep it.
   All good.✅
   Output matches. 
   Proceeds. 
   [Output Generation] -> *Self-Correction/Verification during generation prep*: 
   Wait, `decode` might encounter a string like `"3a1b2c"` which is fine. 
   What about `decode("3a1b2c")` -> works.
   The prompt says: "decode raises ValueError if the code is malformed: a character without a length before it, or a length at the end with no character after it."
   My code does exactly that.
   I'll produce the response. 
   One minor point: `int("".join(count_str))` can be slightly optimized to `int("".join(count_str))` is fine. Alternatively, accumulate as integer: `num = num * 10 + int(ch)`. That's cleaner. Let's do that to avoid string joining overhead.
   ```python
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
   ```
   This is cleaner and avoids string operations. I'll use this version.
   Check: `decode("12x")` -> num=12, has_num=True, ch='x', result append 'x'*12, num=0, has_num=False. Correct.
   Check: `decode("3a")` -> num=3, has_num=True, ch='a', result append 'a'*3, num=0, has_num=False. Correct.
   Check: `decode("a")` -> ch='a', has_num=False -> raises ValueError. Correct.
   Check: `decode("3")` -> num=3, has_num=True, loop ends, has_num=True -> raises ValueError. Correct.
   This is better. I'll use this.
   Final code:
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
   ```
   This is robust and efficient. I'll output it. 
   All constraints met. No extra text. One code block. Standard library only. Type hints included. Error handling correct.
   Done. 
   Output matches response. 
   [Proceeds]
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
```