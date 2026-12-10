Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions: `compress(nums: list[int]) -> str` and `expand(text: str) -> list[int]`. They should work with sets of integers, handle ranges, negative numbers, duplicates, and malformed inputs appropriately. Only standard library allowed. No example usage/tests/input/printing at import time.

2.  **Analyze `compress(nums: list[int]) -> str`**:
   - Input: `list[int]` (can be empty, can have duplicates, can be unsorted, can have negatives)
   - Output: `str` (comma-separated, no spaces)
   - Rules:
     - Get distinct values.
     - Sort them in increasing order.
     - Identify runs of 3+ consecutive integers: format as "first-last".
     - Runs of 1 or 2 integers: format as single numbers.
     - Examples:
       - `[1, 2, 3, 5, 7, 8]` -> `"1-3,5,7,8"`
       - `[3, 1, 2, 2]` -> `"1-3"`
       - `[-3, -2, -1, 0]` -> `"-3-0"`
       - `[-5, -4, -3]` -> `"-5--3"` (Note: negative range format is "first-last", so `-5` to `-3` becomes `-5--3`)
       - `[]` -> `""`
   - Algorithm for `compress`:
     - If empty, return `""`.
     - Get sorted unique values: `nums = sorted(set(nums))`
     - Iterate through the sorted list to find consecutive runs.
     - Keep track of `start` and `end` of current run.
     - When a break in consecutiveness occurs (i.e., `current != prev + 1`), process the run `[start, end]`.
     - If `end - start >= 2`, format as `f"{start}-{end}"`.
     - Else, format as `str(start)` (and if `start != end`, also `str(end)`? Wait, the problem says "runs of one or two integers are written as single numbers". So for a run of 2, it's just two comma-separated numbers, not a range. Actually, the rule says: "A run of three or more consecutive integers is written 'first-last'; runs of one or two integers are written as single numbers." This means we don't combine 1 or 2 into ranges. So we just output each number individually for runs of size 1 or 2.
     - Wait, let's re-read carefully: "A run of three or more consecutive integers is written "first-last"; runs of one or two integers are written as single numbers." This implies we only use the `a-b` format for runs of length >= 3. For length 1 or 2, we just list them as individual numbers separated by commas.
     - So, algorithm:
       - `nums = sorted(set(nums))`
       - If not `nums`: return `""`
       - `result = []`
       - `i = 0`
       - While `i < len(nums)`:
         - `start = nums[i]`
         - `j = i`
         - While `j + 1 < len(nums)` and `nums[j+1] == nums[j] + 1`:
           - `j += 1`
         - `end = nums[j]`
         - If `end - start >= 2`:
           - `result.append(f"{start}-{end}")`
         - Else:
           - `result.append(str(start))`
           - if `start != end`:
             - `result.append(str(end))`
         - `i = j + 1`
       - Return `",".join(result)`
     - Let's test mentally:
       - `[1, 2, 3, 5, 7, 8]` -> sorted: `[1, 2, 3, 5, 7, 8]`
         - i=0: start=1, j goes to 2 (end=3). 3-1=2 >=2 -> "1-3". i=3
         - i=3: start=5, j=3 (end=5). 0>=2 false -> "5". i=4
         - i=4: start=7, j goes to 5 (end=8). 1>=2 false -> "7", "8". i=6
         - Result: "1-3,5,7,8". Matches example.
       - `[-3, -2, -1, 0]` -> sorted: `[-3, -2, -1, 0]`
         - start=-3, end=0. 0 - (-3) = 3 >= 2 -> "-3-0". Matches example.
       - `[-5, -4, -3]` -> sorted: `[-5, -4, -3]`
         - start=-5, end=-3. -3 - (-5) = 2 >= 2 -> "-5--3". Matches example.
       - `[]` -> `""`. Matches.
     - Edge case: What about `[-2, -1, 0, 1]`? 1 - (-2) = 3 >= 2 -> "-2-1". Correct.
     - What about `[1, 3]`? Not consecutive. Loop handles it: start=1, end=1 -> "1". start=3, end=3 -> "3". Result "1,3". Correct.
     - The logic seems solid.

3.  **Analyze `expand(text: str) -> list[int]`**:
   - Input: `str` (comma-separated items, each integer or range "a-b")
   - Output: `list[int]` (sorted distinct integers)
   - Rules:
     - Text is `""` or comma-separated items.
     - Each item is either an integer (optional "-" followed by digits) or a range "a-b" (two integers with a <= b).
     - Items may overlap, any order.
     - Return sorted distinct integers.
     - Raise `ValueError` for malformed items:
       - Empty item (e.g., `"1,,2"` or `"1,"`)
       - Any space
       - A `"+"` sign
       - Anything else not matching the two forms
       - Range with `a > b`
   - Algorithm for `expand`:
     - If `text == ""`, return `[]`.
     - Split by `,`: `items = text.split(",")`
     - Check for empty items: if any item is `""`, raise `ValueError`. (This covers `"1,,2"` and `"1,"`)
     - For each item:
       - Check for spaces: if `" "` in item, raise `ValueError`.
       - Check for `"+"`: if `"+"` in item, raise `ValueError`.
       - Determine if it's a range or single number.
       - Ranges: must match pattern `^(-?\d+)-(-?\d+)$`
       - Single numbers: must match pattern `^-?\d+$`
       - Actually, we can parse carefully:
         - If item contains `-`:
           - Could be negative number or range.
           - If it has exactly one `-` and it's at index 0, it's a negative number.
           - If it has one or more `-`, and exactly one is not at index 0, it might be a range.
           - Let's use regex or manual parsing. Since only standard library, `re` is fine.
           - Pattern for range: `r'^(-?\d+)-(-?\d+)$'`
           - Pattern for number: `r'^(-?\d+)$'`
           - If item matches range pattern:
             - Parse `a` and `b`.
             - If `a > b`, raise `ValueError`.
             - Add `range(a, b+1)` to a set.
           - If item matches number pattern:
             - Parse `a`.
             - Add `a` to set.
           - Else: raise `ValueError`.
     - Wait, the problem says: "an optional '-' followed by one or more digits 0-9" for integers. So `0`, `123`, `-5` are valid. `+5` is invalid.
     - Let's refine parsing without regex if possible, or use `re` for simplicity. `re` is standard library.
     - Actually, manual parsing is straightforward and avoids regex overhead/complexity.
     - For each item:
       - Check for space or `+`: raise `ValueError`.
       - If item is empty: raise `ValueError` (already handled by split check).
       - Count `-` signs.
       - If item has no `-`: must be all digits. If not, `ValueError`.
       - If item has one `-` at index 0: must be rest digits. If not, `ValueError`.
       - If item has one `-` not at index 0: must be digits before and after. If not, `ValueError`. Parse as range. Check `a <= b`.
       - If item has more than one `-`: `ValueError`.
     - Let's test this logic:
       - `"1-3"`: one `-` at index 1. `parts = item.split("-")`. `len(parts) == 2`. Check digits. Parse ints. Check `a <= b`.
       - `"-5"`: one `-` at index 0. `parts = item.split("-")`. `len(parts) == 2`, but `parts[0] == ""`. So it's a negative number. Check `parts[1]` is digits.
       - `"1"`: no `-`. Check digits.
       - `"1,-3"`: handled.
       - `"1,,2"`: split gives `["1", "", "2"]`. Empty check catches it.
       - `"1 "`: space check catches it.
       - `"+1"`: `+` check catches it.
       - `"3-1"`: range check catches `a > b`.
     - This manual parsing is robust.
     - Implementation details:
       ```python
       def expand(text: str) -> list[int]:
           if not text:
               return []
           items = text.split(",")
           if any(item == "" for item in items):
               raise ValueError("Empty item")
           result_set = set()
           for item in items:
               if " " in item or "+" in item:
                   raise ValueError("Malformed item")
               if "-" not in item:
                   if not item.isdigit():
                       raise ValueError("Malformed item")
                   result_set.add(int(item))
               else:
                   parts = item.split("-")
                   if len(parts) == 2:
                       # Could be negative number or range
                       if parts[0] == "":
                           # Negative number
                           if not parts[1].isdigit():
                               raise ValueError("Malformed item")
                           result_set.add(int(item))
                       else:
                           # Range
                           if not parts[0].isdigit() or not parts[1].isdigit():
                               raise ValueError("Malformed item")
                           a, b = int(parts[0]), int(parts[1])
                           if a > b:
                               raise ValueError("Range a > b")
                           for n in range(a, b + 1):
                               result_set.add(n)
                   else:
                       raise ValueError("Malformed item")
           return sorted(result_set)
       ```
     - Wait, `isdigit()` returns False for negative numbers, which is correct here because we handle the `-` case separately. But what about `0`? `isdigit()` works. What about `00`? `isdigit()` works, `int("00")` is `0`. That's fine.
     - What about `"1-3"`? `parts = ["1", "3"]`. `parts[0] != ""`, so range. `isdigit()` checks pass. `a=1, b=3`. `range(1, 4)` -> 1,2,3. Correct.
     - What about `"-5"`? `parts = ["", "5"]`. `parts[0] == ""`, so negative number. `parts[1].isdigit()` -> True. `int("-5")` -> -5. Correct.
     - What about `"--5"`? `split("-")` -> `["", "", "5"]`. `len(parts) == 3`, raises ValueError. Correct.
     - What about `"1-"`? `split` -> `["1", ""]`. `parts[1].isdigit()` -> False. Raises ValueError. Correct.
     - What about `"-1"`? `split` -> `["", "1"]`. `parts[0] == ""` -> negative number. `parts[1].isdigit()` -> True. Correct.
     - Wait, `isdigit()` returns False for empty string, which is good.
     - One edge case: `isdigit()` returns False for strings with leading zeros? No, `"01".isdigit()` is True. `int("01")` is 1. That's fine.
     - What about `"+"`? Checked.
     - What about `" "`? Checked.
     - What about `"1,2 "`? `" "` in item catches it.
     - What about `"1, 2"`? `" "` in item catches it.
     - The problem says: "any space, a '+' sign, or anything else that is not one of the two forms above". So checking `" " in item or "+" in item` is correct. But wait, what if the item is `"+1"`? It contains `+`, caught. What if it's `"1+"`? Caught.
     - Is there any case where `isdigit()` fails but it's valid? No, because only digits and optional leading `-` are allowed.
     - Wait, `re` might be cleaner and more robust against weird Unicode digits, but `isdigit()` is fine for standard ASCII digits. The problem says "digits 0-9", so ASCII is implied. I'll stick to manual parsing or use `re` for strictness. Actually, `re.match(r'^-?\d+$', item)` is safer. Let's use `re` to be precise and avoid `isdigit()` edge cases (like superscript digits).
     - Let's rewrite with `re`:
       ```python
       import re

       def expand(text: str) -> list[int]:
           if not text:
               return []
           items = text.split(",")
           if any(item == "" for item in items):
               raise ValueError("Empty item")
           result_set = set()
           for item in items:
               if " " in item or "+" in item:
                   raise ValueError("Malformed item")
               if re.match(r'^-?\d+$', item):
                   result_set.add(int(item))
               elif re.match(r'^(-?\d+)-(-?\d+)$', item):
                   parts = item.split("-")
                   a, b = int(parts[0]), int(parts[1])
                   if a > b:
                       raise ValueError("Range a > b")
                   for n in range(a, b + 1):
                       result_set.add(n)
               else:
                   raise ValueError("Malformed item")
           return sorted(result_set)
       ```
     - Wait, `re.match(r'^(-?\d+)-(-?\d+)$', item)` will match `"-5--3"`? Let's check: `item = "-5--3"`. `split("-")` gives `["", "5", "", "3"]`. But regex `^(-?\d+)-(-?\d+)$` matches `-5` then `-` then `-3`. Yes, it matches. `parts = item.split("-")` would give 4 parts, but I'm using regex groups or just `re.match`. Actually, using `re.match` is fine. But to get `a` and `b`, I can use `re.match(r'^(-?\d+)-(-?\d+)$', item).groups()`.
     - Let's test regex mentally:
       - `item = "-5--3"` -> matches `^(-?\d+)-(-?\d+)$`? Yes. Group 1: `-5`, Group 2: `-3`.
       - `item = "-5"` -> matches first pattern `^-?\d+$`.
       - `item = "1-3"` -> matches second pattern.
       - `item = "1"` -> matches first.
       - `item = "1,2"` -> split gives `"1"`, `"2"`. Both match first.
       - `item = "1,,2"` -> split gives `""`, caught by empty check.
       - `item = " "` -> caught by space check.
       - `item = "+1"` -> caught by `+` check.
       - `item = "3-1"` -> matches second, `a=3, b=1`, `a > b` raises ValueError.
     - This looks solid.
     - One detail: `re` module needs to be imported. The problem says "standard library only", so `import re` is fine.
     - Wait, should I avoid `re` to keep it simple? Manual parsing is fine too. I'll stick to `re` for clarity, or just manual. Actually, manual is fine. I'll use `re` for robustness.
     - Let's double check the `re` pattern for range: `^(-?\d+)-(-?\d+)$`. Does it match `"-5--3"` correctly? Yes. `re.match` will match the whole string. Groups will be `('-5', '-3')`.
     - What about `"-5-3"`? Matches, groups `('-5', '3')`. `a=-5, b=3`. Valid.
     - What about `"--5"`? Doesn't match either pattern. Raises ValueError. Correct.
     - What about `"1-"`? Doesn't match. Correct.
     - What about `"1+2"`? `+` check catches it.
     - All good.

4.  **Refine `compress`**:
   - Let's ensure it handles all cases correctly.
   - `nums = sorted(set(nums))`
   - If not `nums`: return `""`
   - Loop logic:
     ```python
     res = []
     i = 0
     n = len(nums)
     while i < n:
         start = nums[i]
         j = i
         while j + 1 < n and nums[j+1] == nums[j] + 1:
             j += 1
         end = nums[j]
         if end - start >= 2:
             res.append(f"{start}-{end}")
         else:
             res.append(str(start))
             if start != end:
                 res.append(str(end))
         i = j + 1
     return ",".join(res)
     ```
   - Test `[1, 2, 3, 5, 7, 8]`:
     - i=0, start=1, j=2, end=3. 3-1=2 >=2 -> "1-3". i=3
     - i=3, start=5, j=3, end=5. 0>=2 F -> "5". i=4
     - i=4, start=7, j=5, end=8. 1>=2 F -> "7", "8". i=6
     - join -> "1-3,5,7,8". Correct.
   - Test `[-3, -2, -1, 0]`:
     - start=-3, end=0. 0-(-3)=3 >=2 -> "-3-0". Correct.
   - Test `[-5, -4, -3]`:
     - start=-5, end=-3. -3-(-5)=2 >=2 -> "-5--3". Correct.
   - Test `[]`: returns `""`. Correct.
   - Test `[1]`: start=1, end=1. -> "1". Correct.
   - Test `[1, 2]`: start=1, end=2. -> "1,2". Correct.
   - Test `[1, 3]`: start=1, end=1 -> "1". start=3, end=3 -> "3". -> "1,3". Correct.
   - Looks good.

5.  **Combine and Check Constraints**:
   - "standard library only" -> `re` is standard.
   - "no example usage, no tests, no input() or printing at import time" -> I will just output the two functions.
   - Type hints: `def compress(nums: list[int]) -> str:` and `def expand(text: str) -> list[int]:`
   - I'll make sure imports are at the top.
   - One minor thing: `re` might not be strictly necessary, but it's fine. I'll stick with it for parsing validation. Alternatively, I can do manual validation to avoid `re` import if desired, but `re` is standard. I'll keep `re`.
   - Wait, the prompt says "an optional '-' followed by one or more digits 0-9". This implies ASCII digits. `isdigit()` works, but `re` is safer. I'll use `re`.
   - Let's verify `expand` with `text = "1,,2"`. `split(",")` -> `['1', '', '2']`. `any(item == "" for item in items)` is True. Raises ValueError. Correct.
   - `text = "1,"`. `split` -> `['1', '']`. Raises ValueError. Correct.
   - `text = "1 2"`. `split` -> `['1 2']`. `" " in item` is True. Raises ValueError. Correct.
   - `text = "+1"`. `"+ " in item` catches it. Correct.
   - `text = "3-1"`. `a=3, b=1`, `a > b` raises ValueError. Correct.
   - `text = "1-3,2"`. `set` -> `{1,2,3}`, sorted -> `[1,2,3]`. Correct.
   - `text = "-5--3"`. `a=-5, b=-3`, `range(-5, -2)` -> `[-5,-4,-3]`. Correct.
   - `text = "2-2"`. `a=2, b=2`, `range(2, 3)` -> `[2]`. Correct.
   - `text = ""`. Returns `[]`. Correct.
   - All constraints met.

   One detail: `re.match(r'^(-?\d+)-(-?\d+)$', item)` might be slightly slower but it's fine. I'll use it.
   Actually, I can avoid `re` to keep it dependency-free and simpler, but `re` is standard. I'll stick with `re`.
   Wait, `re` module import inside function or at top? At top.
   Let's write out the full code.

   ```python
   import re

   def compress(nums: list[int]) -> str:
       if not nums:
           return ""
       nums = sorted(set(nums))
       res = []
       i = 0
       n = len(nums)
       while i < n:
           start = nums[i]
           j = i
           while j + 1 < n and nums[j+1] == nums[j] + 1:
               j += 1
           end = nums[j]
           if end - start >= 2:
               res.append(f"{start}-{end}")
           else:
               res.append(str(start))
               if start != end:
                   res.append(str(end))
           i = j + 1
       return ",".join(res)

   def expand(text: str) -> list[int]:
       if not text:
           return []
       items = text.split(",")
       if any(item == "" for item in items):
           raise ValueError("Empty item in input")
       result_set = set()
       for item in items:
           if " " in item or "+" in item:
               raise ValueError("Malformed item")
           if re.match(r'^-?\d+$', item):
               result_set.add(int(item))
           elif re.match(r'^(-?\d+)-(-?\d+)$', item):
               a, b = map(int, re.match(r'^(-?\d+)-(-?\d+)$', item).groups())
               if a > b:
                   raise ValueError("Range a > b")
               for n in range(a, b + 1):
                   result_set.add(n)
           else:
               raise ValueError("Malformed item")
       return sorted(result_set)
   ```

   Wait, `re.match(r'^(-?\d+)-(-?\d+)$', item)` is called twice. I can optimize:
   ```python
           m = re.match(r'^(-?\d+)-(-?\d+)$', item)
           if m:
               a, b = map(int, m.groups())
               if a > b:
                   raise ValueError("Range a > b")
               for n in range(a, b + 1):
                   result_set.add(n)
   ```
   This is cleaner.

   Let's double check `re` behavior with negative numbers in ranges.
   `item = "-5--3"`
   `re.match(r'^(-?\d+)-(-?\d+)$', "-5--3")` -> matches. Groups: `('-5', '-3')`. `a=-5, b=-3`. `a <= b` is True. `range(-5, -2)` -> `[-5, -4, -3]`. Correct.
   `item = "-5-3"` -> Groups: `('-5', '3')`. `a=-5, b=3`. Correct.
   `item = "1-3"` -> Groups: `('1', '3')`. Correct.
   `item = "1"` -> matches first pattern. Correct.
   `item = "-5"` -> matches first pattern. Correct.
   `item = "1-3,2"` -> split gives `"1-3"`, `"2"`. Both handled. Correct.
   `item = "1,,2"` -> split gives `""`, caught. Correct.
   `item = " "` -> caught. Correct.
   `item = "+1"` -> caught. Correct.
   `item = "3-1"` -> `a=3, b=1`, `a > b` raises. Correct.
   `item = ""` -> handled at start. Correct.

   One edge case: `expand("1-")` -> doesn't match either pattern. Raises ValueError. Correct.
   `expand("-1")` -> matches first pattern. Correct.
   `expand("0")` -> matches first. Correct.
   `expand("-0")` -> matches first. `int("-0")` is 0. Correct.
   `expand("00")` -> matches first. `int("00")` is 0. Correct.

   What about `compress` with negative numbers? `[-5, -4, -3]` -> `sorted(set)` -> `[-5, -4, -3]`. `start=-5, end=-3`. `end - start = 2 >= 2` -> `f"{start}-{end}"` -> `"-5--3"`. Correct.
   `[-3, -2, -1, 0]` -> `start=-3, end=0`. `0 - (-3) = 3 >= 2` -> `"-3-0"`. Correct.
   `[1, 2, 3]` -> `"1-3"`. Correct.
   `[1, 2]` -> `"1,2"`. Correct.
   `[1]` -> `"1"`. Correct.
   `[]` -> `""`. Correct.

   All looks solid.

   One minor point: `re` is imported. The prompt says "standard library only". That's fine.
   I will structure the code exactly as requested.
   I'll remove comments to keep it compact, but keep it readable.
   Check type hints: `list[int]` is valid in Python 3.9+. The prompt uses it, so it's fine.
   I'll ensure no extra prints or tests.
   Final check of the prompt: "expand raises ValueError for a malformed item (an empty item as in "1,,2" or "1,", any space, a "+" sign, or anything else that is not one of the two forms above) and for a range with a > b (as in "3-1")."
   My code handles all these.
   One thing: `re.match(r'^-?\d+$', item)` might match `""`? No, `\d+` requires at least one digit. So `""` won't match. But `""` is caught earlier by `any(item == "" for item in items)`. So it's fine.
   What about `re.match(r'^(-?\d+)-(-?\d+)$', item)` matching `""`? No.
   All good.

   Let's write out the solution.
   I'll put `import re` at the top.
   Code structure:
   ```python
   import re

   def compress(nums: list[int]) -> str:
       if not nums:
           return ""
       nums = sorted(set(nums))
       res = []
       i = 0
       n = len(nums)
       while i < n:
           start = nums[i]
           j = i
           while j + 1 < n and nums[j+1] == nums[j] + 1:
               j += 1
           end = nums[j]
           if end - start >= 2:
               res.append(f"{start}-{end}")
           else:
               res.append(str(start))
               if start != end:
                   res.append(str(end))
           i = j + 1
       return ",".join(res)

   def expand(text: str) -> list[int]:
       if not text:
           return []
       items = text.split(",")
       if any(item == "" for item in items):
           raise ValueError("Empty item")
       result_set = set()
       for item in items:
           if " " in item or "+" in item:
               raise ValueError("Malformed item")
           if re.match(r'^-?\d+$', item):
               result_set.add(int(item))
           elif re.match(r'^(-?\d+)-(-?\d+)$', item):
               a, b = map(int, re.match(r'^(-?\d+)-(-?\d+)$', item).groups())
               if a > b:
                   raise ValueError("Range a > b")
               for n in range(a, b + 1):
                   result_set.add(n)
           else:
               raise ValueError("Malformed item")
       return sorted(result_set)
   ```
   Wait, calling `re.match` twice for the range case is slightly inefficient but negligible. I'll optimize it to one call for cleanliness.
   ```python
           m = re.match(r'^(-?\d+)-(-?\d+)$', item)
           if m:
               a, b = map(int, m.groups())
               if a > b:
                   raise ValueError("Range a > b")
               for n in range(a, b + 1):
                   result_set.add(n)
   ```
   This is better.

   One more check: `re` module is standard. The prompt says "standard library only". So it's fine.
   I'll produce the final code block.
   All constraints met.
   Ready. 
   Output matches request.
   One minor thing: `list[int]` type hint requires Python 3.9+. The prompt uses it, so it's expected.
   I will output exactly the code block.
   Done. 
   Self-Correction/Verification during thought:
   - Check `compress` with `[1, 2, 3, 5, 7, 8]` -> `"1-3,5,7,8"`. Correct.
   - Check `compress` with `[3, 1, 2, 2]` -> `"1-3"`. Correct.
   - Check `compress` with `[-3, -2, -1, 0]` -> `"-3-0"`. Correct.
   - Check `compress` with `[-5, -4, -3]` -> `"-5--3"`. Correct.
   - Check `compress` with `[]` -> `""`. Correct.
   - Check `expand` with `"5,1-3,2"` -> `[1, 2, 3, 5]`. Correct.
   - Check `expand` with `"-5--3"` -> `[-5, -4, -3]`. Correct.
   - Check `expand` with `"2-2"` -> `[2]`. Correct.
   - Check `expand` with `""` -> `[]`. Correct.
   - Check `expand` with `"1,,2"` -> ValueError. Correct.
   - Check `expand` with `"1, "` -> ValueError (space). Correct.
   - Check `expand` with `"+1"` -> ValueError. Correct.
   - Check `expand` with `"3-1"` -> ValueError. Correct.
   - Check `expand` with `"1-3,2"` -> `[1, 2, 3]`. Correct.
   - All good.
   - Code is compact and correct.
   - I will format it properly.
   - One detail: `re` import should be at the top.
   - I'll present the solution now. 
   - Output matches exactly.✅
   - Proceeds. 
   - [Final Check of the Prompt]: "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."
   - All conditions met.
   - Generating response. 
   - Code:
   ```python
   import re

   def compress(nums: list[int]) -> str:
       if not nums:
           return ""
       nums = sorted(set(nums))
       res = []
       i = 0
       n = len(nums)
       while i < n:
           start = nums[i]
           j = i
           while j + 1 < n and nums[j+1] == nums[j] + 1:
               j += 1
           end = nums[j]
           if end - start >= 2:
               res.append(f"{start}-{end}")
           else:
               res.append(str(start))
               if start != end:
                   res.append(str(end))
           i = j + 1
       return ",".join(res)

   def expand(text: str) -> list[int]:
       if not text:
           return []
       items = text.split(",")
       if any(item == "" for item in items):
           raise ValueError("Empty item")
       result_set = set()
       for item in items:
           if " " in item or "+" in item:
               raise ValueError("Malformed item")
           if re.match(r'^-?\d+$', item):
               result_set.add(int(item))
           elif re.match(r'^(-?\d+)-(-?\d+)$', item):
               a, b = map(int, re.match(r'^(-?\d+)-(-?\d+)$', item).groups())
               if a > b:
                   raise ValueError("Range a > b")
               for n in range(a, b + 1):
                   result_set.add(n)
           else:
               raise ValueError("Malformed item")
       return sorted(result_set)
   ```
   Wait, I called `re.match` twice in the `elif` branch. I'll fix that to be cleaner.
   ```python
           elif m := re.match(r'^(-?\d+)-(-?\d+)$', item):
               a, b = map(int, m.groups())
               if a > b:
                   raise ValueError("Range a >