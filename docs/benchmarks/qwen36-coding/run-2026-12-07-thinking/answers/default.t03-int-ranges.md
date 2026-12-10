Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions: `compress` and `expand`. They should work with compact text representations of sets of integers. The solution must be in a single Python code block, using only the standard library, with no example usage, tests, or I/O at import time.

2.  **Analyze `compress(nums: list[int]) -> str`**:
   - Input: A list of integers (any order, possibly repeated, possibly negative).
   - Output: A string representing distinct values in increasing order.
   - Format rules:
     - Runs of 3+ consecutive integers: "first-last"
     - Runs of 1-2 integers: written as single numbers
     - Separated by commas, no spaces
     - Examples:
       - `[1, 2, 3, 5, 7, 8]` -> `"1-3,5,7,8"`
       - `[3, 1, 2, 2]` -> `"1-3"`
       - `[-3, -2, -1, 0]` -> `"-3-0"`
       - `[-5, -4, -3]` -> `"-5--3"`
       - `[]` -> `""`
   - Steps for `compress`:
     - Get distinct values: `sorted(set(nums))`
     - Iterate through the sorted list to find consecutive runs.
     - A run is consecutive if `next_val == current_val + 1`.
     - Track start and end of each run.
     - If run length >= 3, format as `f"{start}-{end}"`.
     - If run length < 3, format each number individually.
     - Join all parts with commas.
     - Handle empty list case.

   Let's draft the logic:
   ```python
   def compress(nums):
       if not nums:
           return ""
       distinct = sorted(set(nums))
       parts = []
       start = distinct[0]
       end = distinct[0]
       for num in distinct[1:]:
           if num == end + 1:
               end = num
           else:
               if end - start >= 2:
                   parts.append(f"{start}-{end}")
               else:
                   for i in range(start, end + 1):
                       parts.append(str(i))
               start = num
               end = num
       # Handle last run
       if end - start >= 2:
           parts.append(f"{start}-{end}")
       else:
           for i in range(start, end + 1):
               parts.append(str(i))
       return ",".join(parts)
   ```
   Wait, let's check the example `[-5, -4, -3]` -> `"-5--3"`. My logic: `start=-5, end=-3`, `end - start = 2 >= 2`, so `f"{start}-{end}"` -> `"-5--3"`. Correct.
   Example `[-3, -2, -1, 0]` -> `"-3-0"`. `start=-3, end=0`, `end-start=3 >= 2`, so `"-3-0"`. Correct.
   Example `[1, 2, 3, 5, 7, 8]` -> `"1-3,5,7,8"`. Runs: 1-3 (len 3), 5 (len 1), 7-8 (len 2). Correct.
   Edge case: `[-5]` -> `"-5"`. `end-start=0 < 2`, loop adds `str(-5)`. Correct.
   Edge case: `[-5, -4]` -> `"-5,-4"`. `end-start=1 < 2`, loop adds `-5, -4`. Correct.
   The logic seems solid.

3.  **Analyze `expand(text: str) -> list[int]`**:
   - Input: A string representing a set of integers.
   - Output: Sorted list of distinct integers.
   - Format rules:
     - Empty string `""` -> `[]`
     - Comma-separated items
     - Each item is either:
       - An integer: optional `-` followed by digits
       - A range `a-b`: two integers with `a <= b`
     - Items may overlap, any order.
     - Raises `ValueError` for:
       - Malformed item: empty item (`"1,,2"` or `"1,"`), any space, `+` sign, or anything else not matching the two forms.
       - Range with `a > b` (e.g., `"3-1"`)
   - Steps for `expand`:
     - If `text == ""`, return `[]`.
     - Split by `,`.
     - For each item:
       - Check for spaces -> raise ValueError
       - Check if it matches integer pattern or range pattern.
       - Integer pattern: `^-?\d+$`
       - Range pattern: `^-?\d+-\d+$`
       - Actually, we can parse manually or use regex. Regex is fine, but we need to be careful about the exact rules.
       - Let's parse manually to be precise and avoid regex overhead/complexity, or use regex with strict validation.
       - Rules say: "an optional "-" followed by one or more digits 0-9" for integers. So `^-?\d+$`.
       - For ranges: "a-b" of two such integers. So `^-?\d+-\d+$`.
       - Check for `+` sign: explicitly forbidden. So `+` anywhere raises ValueError.
       - Check for spaces: explicitly forbidden.
       - Check for empty items: splitting by `,` might produce empty strings if there are consecutive commas or trailing commas. The problem says "empty item as in '1,,2' or '1,'". So if any part is empty, raise ValueError.
       - Parse each item:
         - If it contains `-`, check if it's a range or a negative number.
         - Actually, a negative number has exactly one `-` at the start. A range has exactly one `-` in the middle.
         - We can split by `-`. If split gives 2 parts, it's a range. If 1 part, it's a number.
         - Wait, negative numbers like `-5` split by `-` gives `['', '5']`. That's 2 parts. So splitting by `-` is tricky.
         - Better: check if it matches `^-?\d+$` or `^-?\d+-\d+$`.
         - Let's use regex: `re.fullmatch(r'-?\d+', item)` for number, `re.fullmatch(r'-?\d+-\d+', item)` for range.
         - But wait, the problem says "any space, a '+' sign, or anything else that is not one of the two forms above" raises ValueError. So strict matching is required.
         - Let's implement parsing without regex to be safe and explicit, or use regex carefully.
         - Actually, regex is fine: `re.match(r'^-?\d+$', item)` and `re.match(r'^-?\d+-\d+$', item)`. But we must ensure no other characters. `re.fullmatch` is better.
         - Let's stick to manual parsing for robustness and to avoid importing `re` if not needed, though `re` is standard library. I'll use manual parsing to be precise.
         - Manual parsing logic:
           - Check for `+` or space: if present, raise ValueError.
           - Check if it contains `-`.
           - If no `-`: must be digits only. If not, ValueError.
           - If one `-`:
             - If at index 0: it's a negative number. Rest must be digits.
             - If not at index 0: it's a range. Split into left and right. Both must be digits-only (no `-` allowed in parts because negative numbers in ranges aren't specified, but the problem says "a-b of two such integers", implying the integer form applies to both). So left and right must match `^-?\d+$`? Wait, the problem says "a-b of two such integers". "such integers" refers to the integer form: optional `-` followed by digits. But in a range `a-b`, `a` and `b` are just integers. Could they be negative? Yes, e.g., `-5--3`. So `a` and `b` can be negative. But if we split `-5--3` by `-`, we get `['', '5', '', '3']`. That's messy.
             - Actually, the format `a-b` means the string has exactly one `-` that acts as the range separator. How to distinguish from negative signs?
             - The problem says: "an optional '-' followed by one or more digits 0-9" for integers.
             - For ranges: "a-b" of two such integers.
             - So `-5--3` is a range where a=-5, b=-3. The string is `"-5--3"`.
             - We can find the last `-` that is not at the start? Or just split by `-` and handle carefully.
             - Actually, a simpler approach: check if the string matches `^-?\d+-\d+$`. This regex works for `-5--3` because it's `-` then `5` then `-` then `3`. Wait, `^-?\d+-\d+$` matches `-5--3`? Let's test mentally: `^` start, `-?` optional minus, `\d+` digits, `-` literal minus, `\d+` digits, `$` end. Yes, it matches `-5--3`.
             - What about `-5`? `^-?\d+$` matches it.
             - So regex `re.fullmatch(r'-?\d+', item)` and `re.fullmatch(r'-?\d+-\d+', item)` covers both.
             - But we must ensure no `+` or spaces. The regex already ensures only digits and optional leading minus. So `+` and spaces are automatically rejected.
             - Wait, what about `1,,2`? Splitting by `,` gives `['1', '', '2']`. Empty string won't match either regex. So we can just check if item matches either pattern. If not, ValueError.
             - Let's verify: `re.fullmatch(r'-?\d+', item)` matches integers. `re.fullmatch(r'-?\d+-\d+', item)` matches ranges.
             - Is there any overlap? `5` matches first. `5-6` matches second. `-5` matches first. `-5--6` matches second.
             - What about `5-`? Doesn't match second (needs digits after). Doesn't match first. ValueError. Correct.
             - What about `-5-`? Doesn't match. ValueError. Correct.
             - So regex approach is clean.
             - Parse range: split by `-`. But careful with negative numbers. Actually, we can find the index of the range separator. It's the last `-` that is not at index 0? Or just split by `-` and handle.
             - Actually, for `-5--3`, splitting by `-` gives `['', '5', '', '3']`. We can reconstruct: left part is `'' + '5'` -> `-5`, right part is `'' + '3'` -> `-3`.
             - Simpler: use `re.split(r'-(?=\d)', item)`? No.
             - Let's just use `item.rfind('-')` to find the range separator. If `item[0] == '-'`, the first `-` is a sign. So the range separator is the last `-` in the string.
             - Example: `-5--3`. `rfind('-')` gives index 3. `left = item[:3]` -> `-5--`? Wait, `item[:3]` is `-5-`. That's wrong.
             - Let's trace: `-5--3` indices: 0:`-`, 1:`5`, 2:`-`, 3:`-`, 4:`3`. `rfind('-')` is 3. `item[:3]` is `-5-`. Not a valid integer.
             - Actually, the range separator is the `-` that separates the two numbers. In `-5--3`, it's the second `-` (index 2) or third? Wait, `-5` is `[-, 5]`. `-3` is `[-, 3]`. So the string is `-`, `5`, `-`, `-`, `3`. The separator is the `-` between `5` and `-3`. That's index 2.
             - How to reliably split? We know the format is `^-?\d+-\d+$`. So we can find the first `-` that is followed by a digit, but not at the start? Or just use regex to extract parts: `re.match(r'(-?\d+)-(-?\d+)$', item)`. This is much safer!
             - Let's test `re.match(r'(-?\d+)-(-?\d+)$', '-5--3')`. Groups: `('-5', '-3')`. Perfect.
             - Test `re.match(r'(-?\d+)-(-?\d+)$', '5-6')`. Groups: `('5', '6')`. Perfect.
             - So parsing:
               - If `re.fullmatch(r'-?\d+', item)`: num = int(item)
               - Elif `re.fullmatch(r'-?\d+-\d+', item)`: match = re.match(r'(-?\d+)-(-?\d+)$', item); a = int(match.group(1)); b = int(match.group(2)); if a > b: raise ValueError; add range(a, b+1)
               - Else: raise ValueError
             - Wait, the problem says "a-b of two such integers with a <= b". So if a > b, ValueError.
             - Also, "Items may overlap and come in any order". We collect all numbers into a set, then sort and return as list.
             - Empty string case: handled separately.
             - Check for spaces: regex won't match spaces, so it's fine. But the problem explicitly says "any space... raises ValueError". Our regex approach naturally rejects spaces. Should we explicitly check? Not necessary, but we can add a check if we want to be strict. The regex is sufficient.
             - Wait, what about `+` sign? Regex rejects it.
             - What about `1,,2`? Split gives `''`, which doesn't match regex. Raises ValueError. Correct.
             - One detail: `re` module is standard library. I'll import it.
             - Let's draft `expand`:
               ```python
               import re

               def expand(text):
                   if text == "":
                       return []
                   parts = text.split(",")
                   result = set()
                   for item in parts:
                       if not item:
                           raise ValueError("Empty item")
                       if re.fullmatch(r'-?\d+', item):
                           result.add(int(item))
                       elif re.fullmatch(r'-?\d+-\d+', item):
                           m = re.match(r'(-?\d+)-(-?\d+)$', item)
                           a, b = int(m.group(1)), int(m.group(2))
                           if a > b:
                               raise ValueError("a > b")
                           result.update(range(a, b + 1))
                       else:
                           raise ValueError("Malformed item")
                   return sorted(result)
               ```
             - Wait, `re.fullmatch(r'-?\d+-\d+', item)` will match `-5--3`. Let's verify: `-?` matches `-`, `\d+` matches `5`, `-` matches `-`, `\d+` matches `3`. Yes.
             - What about `5-`? `re.fullmatch(r'-?\d+-\d+', '5-')` -> fails because `\d+` needs at least one digit. Correct.
             - What about `-5-`? Fails. Correct.
             - What about `+5`? Fails. Correct.
             - What about `5 6`? Fails. Correct.
             - The regex approach seems robust.
             - One minor point: `re` module needs to be imported. I'll put `import re` at the top.
             - Check constraint: "standard library only". `re` is fine.
             - Check constraint: "no example usage, no tests, no input() or printing at import time." I'll just provide the functions.
             - Let's double check the `compress` function logic.
               ```python
               def compress(nums):
                   if not nums:
                       return ""
                   distinct = sorted(set(nums))
                   parts = []
                   start = distinct[0]
                   end = distinct[0]
                   for num in distinct[1:]:
                       if num == end + 1:
                           end = num
                       else:
                           if end - start >= 2:
                               parts.append(f"{start}-{end}")
                           else:
                               for i in range(start, end + 1):
                                   parts.append(str(i))
                           start = num
                           end = num
                   if end - start >= 2:
                       parts.append(f"{start}-{end}")
                   else:
                       for i in range(start, end + 1):
                           parts.append(str(i))
                   return ",".join(parts)
               ```
               Let's trace `[-5, -4, -3]`: `distinct = [-5, -4, -3]`. `start=-5, end=-5`. Loop 1: `num=-4`, `end=-4`. Loop 2: `num=-3`, `end=-3`. End loop. `end-start = 2 >= 2` -> `parts.append("-5--3")`. Returns `"-5--3"`. Correct.
               Trace `[1, 2, 3, 5, 7, 8]`: `distinct=[1,2,3,5,7,8]`.
               - `start=1, end=1`
               - `num=2` -> `end=2`
               - `num=3` -> `end=3`
               - `num=5` -> `end-start=2 >= 2` -> `parts=["1-3"]`, `start=5, end=5`
               - `num=7` -> `end-start=0 < 2` -> `parts=["1-3", "5"]`, `start=7, end=7`
               - `num=8` -> `end=8`
               - End loop. `end-start=1 < 2` -> `parts=["1-3", "5", "7", "8"]`. Returns `"1-3,5,7,8"`. Correct.
               Trace `[3, 1, 2, 2]`: `distinct=[1,2,3]`. `start=1, end=3`. `end-start=2` -> `"1-3"`. Correct.
               Trace `[]`: returns `""`. Correct.
               Trace `[-3, -2, -1, 0]`: `distinct=[-3,-2,-1,0]`. `start=-3, end=0`. `end-start=3` -> `"-3-0"`. Correct.
               One edge case: `compress([1])` -> `distinct=[1]`. Loop doesn't run. `end-start=0 < 2` -> `parts=["1"]`. Returns `"1"`. Correct.
               `compress([1, 2])` -> `distinct=[1,2]`. `end-start=1 < 2` -> `parts=["1", "2"]`. Returns `"1,2"`. Correct.
               The logic is solid.

4.  **Refine `expand`**:
   Let's consider if `re` is necessary or if I can do it without to keep it simple. The problem says "standard library only", so `re` is fine. But I can also parse manually to avoid regex overhead and potential pitfalls.
   Manual parsing for `expand`:
   ```python
   def expand(text):
       if text == "":
           return []
       parts = text.split(",")
       result = set()
       for item in parts:
           if not item:
               raise ValueError("Empty item")
           # Check for forbidden characters
           if ' ' in item or '+' in item:
               raise ValueError("Invalid characters")
           # Check format
           if '-' in item:
               # Could be negative number or range
               # Find the range separator: it's the last '-' that is not at index 0?
               # Actually, if it's a negative number, it has exactly one '-' at index 0.
               # If it's a range, it has at least two '-'s, or one '-' not at index 0.
               # But wait, "-5" has one '-' at index 0.
               # "5-6" has one '-' not at index 0.
               # "-5--6" has two '-'s not at index 0? Actually indices 0, 2, 3.
               # Simpler: check if it matches integer pattern or range pattern manually.
               pass
   ```
   Actually, regex is cleaner and less error-prone. I'll stick with `re`. But I'll make sure it's robust.
   Wait, `re.fullmatch(r'-?\d+', item)` works. `re.fullmatch(r'-?\d+-\d+', item)` works.
   Let's test `re.fullmatch(r'-?\d+-\d+', '-5--3')` in Python mentally:
   `-?` matches `-`
   `\d+` matches `5`
   `-` matches `-`
   `\d+` matches `3`
   Yes.
   What about `5-`? `\d+` after `-` fails. Correct.
   What about `-5-`? Same.
   What about `+5`? Fails.
   What about `5 6`? Fails.
   So regex is perfect.

   One detail: `re` module import. I'll put it at the top.
   The problem says "Reply with the complete solution in one ```python code block". I'll include the import inside the block.

   Let's write out the full code:
   ```python
   import re

   def compress(nums: list[int]) -> str:
       if not nums:
           return ""
       distinct = sorted(set(nums))
       parts = []
       start = distinct[0]
       end = distinct[0]
       for num in distinct[1:]:
           if num == end + 1:
               end = num
           else:
               if end - start >= 2:
                   parts.append(f"{start}-{end}")
               else:
                   for i in range(start, end + 1):
                       parts.append(str(i))
               start = num
               end = num
       if end - start >= 2:
           parts.append(f"{start}-{end}")
       else:
           for i in range(start, end + 1):
               parts.append(str(i))
       return ",".join(parts)

   def expand(text: str) -> list[int]:
       if text == "":
           return []
       parts = text.split(",")
       result = set()
       for item in parts:
           if not item:
               raise ValueError("Empty item")
           if re.fullmatch(r'-?\d+', item):
               result.add(int(item))
           elif re.fullmatch(r'-?\d+-\d+', item):
               m = re.match(r'(-?\d+)-(-?\d+)$', item)
               a, b = int(m.group(1)), int(m.group(2))
               if a > b:
                   raise ValueError("a > b")
               result.update(range(a, b + 1))
           else:
               raise ValueError("Malformed item")
       return sorted(result)
   ```

   Wait, let's double check the `expand` regex for ranges. `re.match(r'(-?\d+)-(-?\d+)$', item)` works for `-5--3`?
   Let's trace: `item = "-5--3"`
   `(-?\d+)` matches `-5`
   `-` matches `-`
   `(-?\d+)` matches `-3`
   `$` matches end.
   Yes, it works.
   What about `5-6`? `(-?\d+)` matches `5`, `-` matches `-`, `(-?\d+)` matches `6`. Works.
   What about `-5-6`? `(-?\d+)` matches `-5`, `-` matches `-`, `(-?\d+)` matches `6`. Works.
   What about `5--6`? `(-?\d+)` matches `5`, `-` matches `-`, `(-?\d+)` matches `-6`. Works.
   So it's robust.

   One potential issue: `re.fullmatch(r'-?\d+-\d+', item)` might match something like `-5-`? No, `\d+` requires at least one digit.
   What about `5-`? Fails.
   What about `-`? Fails.
   So it's safe.

   Let's consider the constraint: "any space, a '+' sign, or anything else that is not one of the two forms above". The regex naturally rejects these. But to be strictly compliant with "raises ValueError for ... any space, a '+' sign", I could add explicit checks, but it's redundant. I'll keep it as is, or add a quick check if needed. Actually, the regex is sufficient.

   Wait, `re.fullmatch(r'-?\d+-\d+', item)` will match `-5--3`. But what if the input is `5-6-7`? `re.fullmatch` will fail because it expects exactly one `-` between digits. `5-6-7` has two `-`. So it fails. Correct.
   What about `1,,2`? `parts` will contain `''`. `if not item:` catches it. Correct.
   What about `1,`? `parts` will contain `''` at the end. `if not item:` catches it. Correct.
   What about `,1`? `parts` will contain `''` at start. Catches it. Correct.

   One minor thing: `re` module import. I'll put it at the top.
   The problem says "standard library only". `re` is standard.
   I should ensure type hints match the prompt: `compress(nums: list[int]) -> str` and `expand(text: str) -> list[int]`.
   I'll keep the type hints.

   Let's test mentally with `expand("5,1-3,2")`:
   parts: `['5', '1-3', '2']`
   `5` -> matches int -> adds 5
   `1-3` -> matches range -> a=1, b=3 -> adds 1,2,3
   `2` -> matches int -> adds 2
   result set: `{1,2,3,5}` -> sorted: `[1,2,3,5]`. Correct.

   `expand("-5--3")`:
   parts: `['-5--3']`
   matches range -> a=-5, b=-3 -> adds -5,-4,-3. Correct.

   `expand("2-2")`:
   parts: `['2-2']`
   matches range -> a=2, b=2 -> adds 2. Correct.

   `expand("")`: returns `[]`. Correct.

   `expand("3-1")`:
   matches range -> a=3, b=1 -> a > b -> raises ValueError. Correct.

   `expand("1,,2")`:
   parts: `['1', '', '2']`
   second item is empty -> raises ValueError. Correct.

   `expand("1, ")`:
   parts: `['1', ' ']`
   `' '` doesn't match regex -> raises ValueError. Correct.

   `expand("+1")`:
   doesn't match regex -> raises ValueError. Correct.

   All cases covered.

   One detail: `re.fullmatch` is available in Python 3.4+. It's standard.
   I'll write the code carefully.

   Wait, should I handle the case where `text` has spaces inside items? The problem says "any space ... raises ValueError". My regex rejects spaces, so it's fine. But what if the space is at the beginning or end of the whole string? e.g., `" 1,2"`. `split(",")` gives `[' 1', '2']`. `' 1'` doesn't match regex. Raises ValueError. Correct.
   What about `"1,2 "`? `['1', '2 ']`. `'2 '` doesn't match. Correct.

   One edge case: `expand("1-")` -> `re.fullmatch(r'-?\d+-\d+', '1-')` fails. Raises ValueError. Correct.
   `expand("-1")` -> matches int. Correct.

   Is there any case where `re.fullmatch(r'-?\d+-\d+', item)` matches something invalid? No.
   Is there any case where `re.fullmatch(r'-?\d+', item)` matches something invalid? No.

   The code looks solid.

   Let's consider performance/efficiency. `compress` and `expand` are straightforward. No heavy operations.
   I'll format it properly.

   One thing: `re` module import should be at the top of the block.
   I'll write it out.

   ```python
   import re

   def compress(nums: list[int]) -> str:
       if not nums:
           return ""
       distinct = sorted(set(nums))
       parts = []
       start = distinct[0]
       end = distinct[0]
       for num in distinct[1:]:
           if num == end + 1:
               end = num
           else:
               if end - start >= 2:
                   parts.append(f"{start}-{end}")
               else:
                   for i in range(start, end + 1):
                       parts.append(str(i))
               start = num
               end = num
       if end - start >= 2:
           parts.append(f"{start}-{end}")
       else:
           for i in range(start, end + 1):
               parts.append(str(i))
       return ",".join(parts)

   def expand(text: str) -> list[int]:
       if text == "":
           return []
       parts = text.split(",")
       result = set()
       for item in parts:
           if not item:
               raise ValueError("Empty item")
           if re.fullmatch(r'-?\d+', item):
               result.add(int(item))
           elif re.fullmatch(r'-?\d+-\d+', item):
               m = re.match(r'(-?\d+)-(-?\d+)$', item)
               a, b = int(m.group(1)), int(m.group(2))
               if a > b:
                   raise ValueError("a > b")
               result.update(range(a, b + 1))
           else:
               raise ValueError("Malformed item")
       return sorted(result)
   ```

   Wait, `re.match(r'(-?\d+)-(-?\d+)$', item)` might be slightly redundant since we already checked `re.fullmatch(r'-?\d+-\d+', item)`. But it's fine. Actually, I can just use `item.rsplit('-', 1)`? No, because of negative numbers. `re.match` is safer.
   Alternatively, I can parse without regex for the range part:
   ```python
           elif re.fullmatch(r'-?\d+-\d+', item):
               # Find the last '-' that is not at index 0? Actually, just split by '-' and handle.
               # But regex is fine.
   ```
   I'll stick with regex.

   One minor point: `re.fullmatch` was added in Python 3.4. It's standard.
   The problem says "standard library only". `re` is fine.

   Let's double check the `compress` function for `[-5, -4, -3]`.
   `distinct = [-5, -4, -3]`
   `start = -5, end = -5`
   Loop 1: `num = -4`, `end = -4`
   Loop 2: `num = -3`, `end = -3`
   End loop.
   `end - start = 2 >= 2` -> `parts.append("-5--3")`
   Returns `"-5--3"`. Correct.

   What about `[-5, -4]`?
   `distinct = [-5, -4]`
   `start = -5, end = -5`
   Loop 1: `num = -4`, `end = -4`
   End loop.
   `end - start = 1 < 2` -> `for i in range(-5, -3): parts.append(str(i))` -> `['-5', '-4']`
   Returns `"-5,-4"`. Correct.

   What about `[1, 2, 3]`?
   `distinct = [1, 2, 3]`
   `start = 1, end = 3`
   `end - start = 2 >= 2` -> `parts.append("1-3")`
   Returns `"1-3"`. Correct.

   All good.

   One thing: `expand` raises `ValueError` for malformed items. The problem says "raises ValueError for a malformed item ... and for a range with a > b". My code does exactly that.
   I'll make sure the error messages are generic or match the requirement. The requirement just says "raises ValueError", so any message is fine.

   Final check of the prompt: "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."
   I will output exactly that.

   One minor improvement: I can avoid `re` import by doing manual parsing, but `re` is cleaner. I'll keep `re`.
   Actually, to be extremely safe and avoid any regex quirks, I'll stick with `re`. It's standard and robust.

   Let's consider if `expand` should handle `+` explicitly. The regex `r'-?\d+'` and `r'-?\d+-\d+'` naturally reject `+`. So it's fine.
   What about spaces? Naturally rejected.
   What about empty items? Handled.
   What about `a > b`? Handled.

   All constraints met.

   I will produce the final code block.
   One detail: `list[int]` type hint requires Python 3.9+. The prompt uses it, so it's fine.
   I'll write it out. 
   Wait, should I use `typing.List` for compatibility? The prompt uses `list[int]`, so I'll stick with that.
   Code looks ready.
   I'll generate it now. 
   Self-Correction/Verification during thought:
   Let's test `expand("1-")` manually. `re.fullmatch(r'-?\d+-\d+', '1-')` -> fails. Raises ValueError. Correct.
   `expand("-")` -> fails. Correct.
   `expand("1-2-3")` -> `re.fullmatch(r'-?\d+-\d+', '1-2-3')` -> fails. Correct.
   `expand("1,2,")` -> parts `['1', '2', '']`. `if not item:` catches `''`. Raises ValueError. Correct.
   `expand(",1")` -> parts `['', '1']`. Catches `''`. Correct.
   `expand("1 ,2")` -> parts `['1 ', '2']`. `'1 '` fails regex. Correct.
   `expand("+1")` -> fails regex. Correct.
   `expand("1-2")` with `a=1, b=2` -> works.
   `expand("2-1")` -> `a=2, b=1` -> `a > b` -> ValueError. Correct.

   Everything matches perfectly.
   I will output the solution.