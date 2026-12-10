The user wants me to identify and fix bugs in a Python module containing three functions: `wrap`, `wrap_paragraphs`, and `center`.

**Bug Report 1: `wrap` function**
Input: `wrap("abc de fgh", 6)`
Expected Output: `["abc de", "fgh"]` (or similar, fitting words within width)
Actual Output: `["abc", "de fgh"]`

Let's trace `wrap("abc de fgh", 6)`:
`width` = 6.
`text.split()` -> `['abc', 'de', 'fgh']`.
`lines` = [], `current` = "".

1.  Word 'abc':
    `current` is empty.
    `current` = "abc".
    Length of "abc" is 3.
2.  Word 'de':
    `current` is "abc".
    Check condition: `len(current) + 1 + len(word) < width`
    `len("abc")` = 3.
    `len("de")` = 2.
    `3 + 1 + 2` = 6.
    Condition: `6 < 6` is False.
    So it goes to `else`.
    `lines.append("abc")`.
    `current` = "de".
3.  Word 'fgh':
    `current` is "de".
    Check condition: `len("de") + 1 + len("fgh") < width`
    `2 + 1 + 3` = 6.
    Condition: `6 < 6` is False.
    Goes to `else`.
    `lines.append("de")`.
    `current` = "fgh".
4.  End of loop.
    `current` is "fgh".
    `lines.append("fgh")`.
    Return `["abc", "de", "fgh"]`? Wait, the user said output is `["abc", "de fgh"]`. Let me re-read the code carefully.

    ```python
    def wrap(text, width):
        # ...
        for word in text.split():
            if not current:
                current = word
            elif len(current) + 1 + len(word) < width:
                current += " " + word
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines
    ```

    Ah, I missed a step in my mental trace or the user's report description implies something specific.
    Let's re-trace carefully.
    `width` = 6.
    Words: 'abc', 'de', 'fgh'.

    1. `word` = 'abc'. `current` is empty. `current` becomes 'abc'.
    2. `word` = 'de'. `current` is 'abc'.
       Check: `len('abc') + 1 + len('de')` = 3 + 1 + 2 = 6.
       Condition: `6 < 6` is False.
       Else block: `lines.append('abc')`. `current` becomes 'de'.
    3. `word` = 'fgh'. `current` is 'de'.
       Check: `len('de') + 1 + len('fgh')` = 2 + 1 + 3 = 6.
       Condition: `6 < 6` is False.
       Else block: `lines.append('de')`. `current` becomes 'fgh'.
    4. Loop ends.
    5. `if current:` -> `lines.append('fgh')`.
    Result: `['abc', 'de', 'fgh']`.

    Wait, the user report says: `wrap("abc de fgh", 6)` gives `["abc", "de fgh"]`.
    Let me check the condition logic again.
    `len(current) + 1 + len(word) < width`
    If `current` is "abc" (len 3) and word is "de" (len 2), sum is 6. 6 is not < 6. So it breaks.
    Wait, maybe I misread the user's report or the code?
    User report: "Lines are broken too early: wrap("abc de fgh", 6) gives ["abc", "de fgh"] although "abc de" is exactly 6 characters."
    If the output is `["abc", "de fgh"]`, that means "de fgh" was kept together.
    Length of "de fgh" is 2 + 1 + 3 = 6.
    If the output is `["abc", "de fgh"]`, then the code decided *not* to break after "abc" but *did* break after "de fgh"?
    Or maybe "de fgh" is 6 chars? Yes.
    If "abc de" is 6 chars, and it was broken, that means the code thought it was too long? No, that would be "broken too late".
    The user says "broken too early". "abc de" fits (6 chars), but it was split into "abc" and "de".
    Wait, if the output is `["abc", "de fgh"]`, then "abc" is a line, and "de fgh" is the next line.
    This implies the break happened *after* "abc".
    If "abc de" fits, why did it break?
    Maybe the condition is `<=`? No, code has `<`.
    Maybe the length calculation is wrong?
    Or maybe the user's example output description is slightly confusing or I am misinterpreting "broken too early".
    "abc de" is 6 chars. Width is 6.
    If the code keeps "abc de" together, it fits.
    If the code splits it, it thinks it doesn't fit.
    Why would `3 + 1 + 2 < 6` be False? It is False.
    So the code breaks.
    Wait, if the code breaks, the line is "abc". The next line starts with "de".
    Then "fgh" comes. "de" (2) + " " (1) + "fgh" (3) = 6.
    `2 + 1 + 3 < 6` is False.
    So it breaks again.
    Result: `["abc", "de", "fgh"]`.
    Why does the user say `["abc", "de fgh"]`?
    Maybe the input text is different? No.
    Maybe I am miscalculating lengths?
    "abc" = 3. "de" = 2. "fgh" = 3.
    3 + 1 + 2 = 6.
    2 + 1 + 3 = 6.
    Both sums equal width. Condition `< width` fails. Breaks.
    Result `["abc", "de", "fgh"]`.
    Maybe the user meant `wrap("abc de fgh", 5)`?
    If width 5:
    1. "abc" (3).
    2. "de" (2). 3+1+2 = 6 > 5. Break. Line "abc". Current "de".
    3. "fgh" (3). 2+1+3 = 6 > 5. Break. Line "de". Current "fgh".
    Result `["abc", "de", "fgh"]`.
    
    Maybe the user meant `wrap("abc de fgh", 7)`?
    1. "abc" (3).
    2. "de" (2). 3+1+2 = 6 < 7. Append. Current "abc de".
    3. "fgh" (3). 6+1+3 = 10 > 7. Break. Line "abc de". Current "fgh".
    Result `["abc de", "fgh"]`.
    This matches the user's expectation ("abc de" is exactly 6 characters, fits in 7, but maybe they meant width 6?).
    Wait, the user says: `wrap("abc de fgh", 6)` gives `["abc", "de fgh"]`.
    This implies that "de fgh" (length 6) was kept together, but "abc de" (length 6) was broken.
    This is inconsistent with the logic derived above where both would be broken.
    UNLESS... `len(current)` logic is flawed?
    `current` accumulates words.
    If `current` is "abc", length is 3.
    If `current` is "abc de", length is 6.
    Wait, if `current` becomes "abc de", then `len(current)` is 6.
    If width is 6.
    Next word "fgh" (3).
    Check: `len("abc de") + 1 + len("fgh")` = 6 + 1 + 3 = 10.
    10 < 6 is False.
    Break. Line "abc de". Current "fgh".
    Result `["abc de", "fgh"]`.
    
    So if the code worked correctly (greedy), it should produce `["abc de", "fgh"]`.
    The user claims it produces `["abc", "de fgh"]`.
    This means the first break happened after "abc".
    This happens if `len("abc") + 1 + len("de") >= 6`.
    3 + 1 + 2 = 6.
    If the condition was `<=`, it would break. But it is `<`.
    Wait, maybe `current` is not just the words, but something else? No.
    Maybe `text.split()` behaves differently? No.
    Maybe the bug is in `wrap_paragraphs` affecting `wrap`? No, `wrap` is called independently.
    
    Let's look at the second bug report.
    **Bug Report 2: `wrap_paragraphs` function**
    "once a paragraph contains a long URL, every following paragraph is wrapped wider than the width I asked for."
    
    Code:
    ```python
    def wrap_paragraphs(text, width):
        lines = []
        for number, paragraph in enumerate(text.split("\n\n")):
            if number:
                lines.append("")
            for line in wrap(paragraph, width):
                lines.append(line)
                width = max(width, len(line)) # <--- BUG HERE
        return lines, width
    ```
    
    The variable `width` is being modified inside the loop!
    `width = max(width, len(line))`
    This updates the `width` parameter (which is a local variable) to be the maximum of the original width and the length of the current line.
    If a line is very long (e.g., a URL that didn't break because it's longer than width, or just a long word), `len(line)` might be larger than `width`.
    Wait, `wrap` handles words longer than `width` by putting them on their own line.
    If a word is longer than `width`, `wrap` puts it on a line. The length of that line will be the length of the word.
    If `len(line) > width`, then `width` gets updated to `len(line)`.
    Subsequent paragraphs will use this new, larger `width`.
    This is definitely a bug. The `width` argument should not be mutated. It should be passed to `wrap` as is, and the calculation of the return value `block_width` (which is the max line length) should be done separately.
    Actually, looking at the docstring: "Returns (lines, block_width): the list of lines, and the length of the longest of them".
    The function calculates `block_width` by tracking `width` (which it is overwriting).
    It should probably track `max_len` separately or just calculate it at the end, or use a different variable name.
    But the immediate bug is `width = max(width, len(line))` modifying the parameter used for subsequent calls to `wrap`.
    
    Okay, back to Bug 1.
    Why does `wrap("abc de fgh", 6)` produce `["abc", "de fgh"]`?
    Let's re-read the code logic very carefully.
    
    ```python
    def wrap(text, width):
        if width < 1:
            raise ValueError("width must be at least 1")
        lines = []
        current = ""
        for word in text.split():
            if not current:
                current = word
            elif len(current) + 1 + len(word) < width:
                current += " " + word
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines
    ```
    
    Trace again.
    Input: "abc de fgh", width 6.
    Words: "abc", "de", "fgh".
    
    1. `word` = "abc". `current` is empty.
       `current` = "abc".
    2. `word` = "de". `current` is "abc" (len 3).
       Check: `len("abc") + 1 + len("de")` = 3 + 1 + 2 = 6.
       Condition: `6 < 6` -> False.
       Else: `lines.append("abc")`. `current` = "de".
    3. `word` = "fgh". `current` is "de" (len 2).
       Check: `len("de") + 1 + len("fgh")` = 2 + 1 + 3 = 6.
       Condition: `6 < 6` -> False.
       Else: `lines.append("de")`. `current` = "fgh".
    4. Loop ends.
    5. `if current`: `lines.append("fgh")`.
    Result: `["abc", "de", "fgh"]`.
    
    This result `["abc", "de", "fgh"]` does not match the user's report `["abc", "de fgh"]`.
    Is it possible the user's report has a typo, or I am missing something subtle?
    Or maybe the bug is actually in `wrap_paragraphs`?
    No, the user explicitly calls `wrap`.
    
    Let's check the condition logic again.
    "Each line takes as many of the following words as fit, joined by single spaces, so that no line is longer than `width`"
    If width is 6.
    "abc de" length is 6. It fits.
    The condition `len(current) + 1 + len(word) < width` checks if adding the word makes the length *strictly less* than width.
    If it equals width, it returns False, causing a break.
    So "abc de" (length 6) is considered "not fitting" by the code because 6 is not < 6.
    Wait, if 6 is not < 6, it breaks. So "abc de" is split.
    But the requirement says "no line is longer than width".
    If a line is exactly `width` long, it is allowed.
    So the condition should be `<=`?
    If `len(current) + 1 + len(word) <= width`, then it fits.
    If it is `<=`, then 6 <= 6 is True.
    So "abc de" would be appended to `current`.
    Then `current` becomes "abc de".
    Next word "fgh".
    Check: `len("abc de") + 1 + len("fgh")` = 6 + 1 + 3 = 10.
    10 <= 6 is False.
    Break. Line "abc de". Current "fgh".
    End of loop. Append "fgh".
    Result: `["abc de", "fgh"]`.
    This matches the user's expectation ("abc de" is exactly 6 characters).
    The user says "Lines are broken too early".
    If the code breaks "abc de" (length 6) when width is 6, it is breaking too early (it should have kept it).
    So the fix for `wrap` is changing `<` to `<=`?
    
    Let's check the user report output again.
    User report: `wrap("abc de fgh", 6)` gives `["abc", "de fgh"]`.
    If I change `<` to `<=`:
    1. "abc" -> current="abc".
    2. "de" -> 3+1+2 = 6 <= 6. True. current="abc de".
    3. "fgh" -> 6+1+3 = 10 <= 6. False. Break. lines=["abc de"]. current="fgh".
    4. Append "fgh".
    Result: `["abc de", "fgh"]`.
    This is `["abc de", "fgh"]`.
    The user reported `["abc", "de fgh"]`.
    Why the discrepancy?
    Maybe the user's output description is just an example of "broken too early" and not the exact output of the buggy code?
    "Lines are broken too early: wrap("abc de fgh", 6) gives ["abc", "de fgh"] although "abc de" is exactly 6 characters."
    Maybe the user meant: "It breaks after 'abc', but 'abc de' would fit."
    If the code produces `["abc", "de fgh"]`, that implies "de fgh" stayed together.
    How could "de fgh" stay together?
    "de" (2) + " " (1) + "fgh" (3) = 6.
    If the condition was `<`, it would break.
    If the condition was `<=`, it would stay together.
    If the code has `<`, it breaks both.
    If the code has `<=`, it keeps both.
    So if the user sees `["abc", "de fgh"]`, that means:
    - "abc" was broken (so condition failed for "de" after "abc").
    - "de fgh" was kept (so condition passed for "fgh" after "de").
    This is impossible with a single comparison logic unless `len(current)` is calculated differently or `len(word)` is different.
    Wait, maybe `len(current)` includes the trailing space?
    No, `current += " " + word`.
    Wait, if `current` is "abc", length is 3.
    If `current` is "abc " (with space)? No.
    
    Let's look at the code again.
    `current += " " + word`
    Wait.
    If `current` is "abc".
    `current += " " + "de"` -> `current` becomes "abc de".
    Length is 6.
    
    Is it possible the user's report is describing a different bug?
    Or maybe I am misreading the string literal?
    "abc de fgh".
    Words: abc, de, fgh.
    
    Let's consider the possibility that the bug report text is slightly loose, but the core issue is the `<` vs `<=`.
    "Lines are broken too early" -> The code breaks lines that could have fit.
    If width is 6, and line is 6, it fits.
    The code breaks it.
    So the fix is definitely `<=`.
    
    Let's double check the `wrap_paragraphs` bug.
    `width = max(width, len(line))`
    This modifies the local variable `width`.
    In Python, arguments are passed by assignment. `width` is a local variable.
    Modifying it affects subsequent iterations of the loop.
    Example:
    Text: "short\n\nverylongword..."
    1. Paragraph "short". wrap("short", 10).
       Lines: ["short"].
       `width` becomes max(10, 5) = 10.
    2. Paragraph "verylongword". wrap("verylongword", 10).
       Since word length > width, it goes on its own line.
       Line: "verylongword" (len 12).
       `width` becomes max(10, 12) = 12.
    3. Next paragraph. wrap(..., 12).
       Width is now 12.
    This matches the bug report: "every following paragraph is wrapped wider than the width I asked for."
    Fix: Use a separate variable for tracking the max width, or just compute it at the end, or don't modify `width`.
    Actually, the function returns `width` as the second value.
    The docstring says: "Returns (lines, block_width): ... length of the longest of them".
    So the function is *intended* to calculate the max width.
    But it's doing it by mutating the input parameter `width` which is also used for wrapping.
    This is the bug.
    Fix: Introduce a variable `max_len = 0` (or similar) and update that, or just calculate max at the end. Or, since `wrap` returns lines, we can compute max length of lines easily.
    However, we need to be careful. `wrap` uses `width` to determine breaks. We must not change `width` used by `wrap`.
    So, keep `width` constant for `wrap` calls. Track `block_width` separately.
    
    Wait, `wrap_paragraphs` calls `wrap(paragraph, width)`.
    If we change `width` inside the loop, the next call to `wrap` gets the new width.
    So yes, mutating `width` is the bug.
    
    Let's refine the fix for `wrap_paragraphs`.
    We need to track the maximum line length encountered.
    The current code does:
    `width = max(width, len(line))`
    This updates the variable `width`.
    Since `width` is also the argument to `wrap`, this is bad.
    We should use a different variable, say `block_width`, initialized to 0 (or width, since lines can't be shorter than width? No, lines can be shorter. But the return value is the max length).
    Wait, the return value is "the length of the longest of them".
    If text is empty, return 0.
    If text has lines, return max length.
    The initial `width` passed in is a constraint, not necessarily the max length of lines (lines can be shorter).
    So initializing `block_width` to 0 is safer, or just `max(len(l) for l in lines)` at the end.
    But we need to calculate it on the fly or at the end.
    The current code tries to do it on the fly.
    Correct logic:
    `block_width = 0`
    Inside loop:
       `block_width = max(block_width, len(line))`
    Return `lines, block_width`.
    Wait, if `lines` is empty, `block_width` should be 0.
    If `lines` is not empty, it's max length.
    The current code initializes `width` (which acts as block_width accumulator) to the input `width`.
    This is also slightly weird. If input width is 80, but all lines are 10 chars, it returns 80?
    Docstring: "length of the longest of them (0 when there are none)".
    It doesn't say "max of input width and lines".
    So initializing `block_width` to 0 is correct.
    However, the code `width = max(width, len(line))` uses the input `width` as the starting point.
    If input width is 80, and lines are short, it returns 80.
    Is that intended?
    "length of the longest of them" refers to the lines in the list.
    If the list is empty, 0.
    If list has lines, max length.
    It does not imply the input width is a lower bound for the return value.
    So `block_width` should be initialized to 0.
    
    But wait, checking the docstring again:
    "Returns (lines, block_width): the list of lines, and the length of the longest of them (0 when there are none)."
    Yes.
    So the fix for `wrap_paragraphs` is to stop mutating `width` and track max length in a separate variable.
    
    Now, back to `wrap` bug.
    The user report: `wrap("abc de fgh", 6)` gives `["abc", "de fgh"]`.
    If I fix `<` to `<=`, I get `["abc de", "fgh"]`.
    Is `["abc de", "fgh"]` correct?
    "abc de" is 6 chars. Width 6. Fits.
    "fgh" is 3 chars. Width 6. Fits.
    Total words "abc", "de", "fgh".
    "abc de" (6) + "fgh" (3).
    Wait, if "abc de" is on one line, and "fgh" is on next.
    Is "abc de fgh" wrapped correctly?
    Yes.
    Why did the user report `["abc", "de fgh"]`?
    Maybe the user made a typo in the report?
    Or maybe there is another bug?
    Let's check the code logic for `wrap` again.
    `current` starts empty.
    1. "abc". `current`="abc".
    2. "de". `len("abc")` + 1 + `len("de")` = 3+1+2 = 6.
       If condition is `< 6`, it is False.
       Break. `lines`=["abc"]. `current`="de".
    3. "fgh". `len("de")` + 1 + `len("fgh")` = 2+1+3 = 6.
       If condition is `< 6`, it is False.
       Break. `lines`=["abc", "de"]. `current`="fgh".
    4. End. `lines`=["abc", "de", "fgh"].
    
    Wait, my trace resulted in `["abc", "de", "fgh"]`.
    User report says `["abc", "de fgh"]`.
    How can "de fgh" be together?
    "de fgh" length is 6.
    If width is 6.
    If the condition was `<=`, it would stay together.
    If the condition was `<`, it would break.
    So for "de fgh" to be together, condition must be `<=` (or logic allowing equality).
    But for "abc de" to be broken, condition must be `<` (or logic disallowing equality).
    This implies inconsistent logic or state.
    But the logic is uniform.
    UNLESS `len(current)` is different.
    Is it possible `current` has a trailing space?
    Code: `current += " " + word`.
    No.
    Is it possible `text.split()` behaves differently?
    "abc de fgh".split() -> ['abc', 'de', 'fgh'].
    
    Maybe the user's report is just "Lines are broken too early" and the example output `["abc", "de fgh"]` is just illustrative of the *concept* (splitting a line that fits) rather than the exact output?
    "Lines are broken too early: wrap("abc de fgh", 6) gives ["abc", "de fgh"] although "abc de" is exactly 6 characters."
    Actually, looking at the string "abc de fgh", if it outputs `["abc", "de fgh"]`, that means "abc" was a line, and "de fgh" was the next line.
    This means "abc de" was NOT a line.
    This means the break happened after "abc".
    This means "de fgh" was kept together?
    Wait. If break happened after "abc", `current` became "de".
    Then "fgh" arrived.
    If "de fgh" was kept together, it means `len("de") + 1 + len("fgh") <= width` (or whatever condition).
    2 + 1 + 3 = 6.
    If width is 6.
    If condition allows 6, then "de fgh" stays.
    If condition requires < 6, it breaks.
    So if "de fgh" stays, condition must allow 6.
    But if "abc de" broke, condition must NOT allow 6 (or 3+1+2=6).
    This is contradictory. 3+1+2=6 and 2+1+3=6.
    Both sums are 6.
    If condition allows 6, both stay.
    If condition disallows 6, both break.
    There is no state change that makes one sum valid and the other invalid, unless `len(current)` changes unexpectedly.
    
    Is it possible `len()` is not length? No.
    Is it possible `width` changes? No.
    
    Maybe the user's report is `wrap("abc de fgh", 5)`?
    If width 5.
    1. "abc" (3).
    2. "de" (2). 3+1+2=6 > 5. Break. Line "abc". Current "de".
    3. "fgh" (3). 2+1+3=6 > 5. Break. Line "de". Current "fgh".
    Result `["abc", "de", "fgh"]`.
    Still not `["abc", "de fgh"]`.
    
    Maybe the input is `wrap("abc de fgh", 7)`?
    1. "abc" (3).
    2. "de" (2). 3+1+2=6 < 7. Keep. Current "abc de".
    3. "fgh" (3). 6+1+3=10 > 7. Break. Line "abc de". Current "fgh".
    Result `["abc de", "fgh"]`.
    This matches the "abc de" part of the user's comment ("although 'abc de' is exactly 6 characters").
    Wait, the user says "wrap("abc de fgh", 6) gives ["abc", "de fgh"]".
    Maybe the user typed the wrong width in the report? Or the wrong output?
    Regardless, the comment "Lines are broken too early" and "although 'abc de' is exactly 6 characters" strongly suggests that a line of length 6 should be allowed in width 6.
    The code uses `< width`, which rejects length 6 when width is 6.
    So the fix `<` -> `<=` addresses the "broken too early" complaint.
    The specific output `["abc", "de fgh"]` might be a typo in the bug report (maybe they meant `["abc", "de", "fgh"]` or `["abc de", "fgh"]` but got confused), or maybe I'm missing a very subtle detail.
    However, `<=` is the standard fix for "off-by-one" errors in fitting items.
    
    Let's check if there's any other interpretation.
    Maybe `text.split()` splits on whitespace, but maybe there are multiple spaces?
    "abc  de  fgh".
    `split()` handles multiple spaces by treating them as single delimiter.
    So words are still abc, de, fgh.
    
    What about `wrap_paragraphs` bug?
    The mutation of `width` is a clear bug.
    Also, the return value logic for `block_width` is flawed because it uses the mutated `width`.
    
    Let's check `center` function.
    "Pads `line` with spaces to `width` characters, half on each side; when the padding is odd, the extra space goes on the right. A line `width` long or longer is returned unchanged."
    Code:
    ```python
    def center(line, width):
        padding = width - len(line)
        if padding <= 0:
            return line
        left = padding // 2
        return " " * left + line + " " * (padding - left)
    ```
    If padding is odd, say 3.
    `left` = 3 // 2 = 1.
    Right padding = 3 - 1 = 2.
    Result: 1 space, line, 2 spaces. Total padding 3.
    Extra space on right.
    Matches description.
    Seems correct.
    
    So the bugs are:
    1. `wrap`: Condition `len(current) + 1 + len(word) < width` should be `<=`.
    2. `wrap_paragraphs`: Variable `width` is mutated. Should use a separate variable for tracking max width.
    
    Let's verify the `wrap` fix again.
    Original: `elif len(current) + 1 + len(word) < width:`
    If `current`="abc" (3), word="de" (2), width=6.
    Sum = 6.
    6 < 6 is False.
    Breaks.
    If fixed to `<=`:
    6 <= 6 is True.
    Appends. `current`="abc de".
    This allows lines to be exactly `width` long.
    The docstring says: "so that no line is longer than `width`".
    "Longer than" means `>`. So `<=` is allowed.
    So `<=` is correct.
    
    Let's verify `wrap_paragraphs` fix.
    Original:
    ```python
    def wrap_paragraphs(text, width):
        lines = []
        for number, paragraph in enumerate(text.split("\n\n")):
            if number:
                lines.append("")
            for line in wrap(paragraph, width):
                lines.append(line)
                width = max(width, len(line))
        return lines, width
    ```
    Bug: `width` is updated.
    Fix:
    ```python
    def wrap_paragraphs(text, width):
        lines = []
        max_line_len = 0 # Initialize max length tracker
        for number, paragraph in enumerate(text.split("\n\n")):
            if number:
                lines.append("")
            for line in wrap(paragraph, width): # Use original width
                lines.append(line)
                if len(line) > max_line_len:
                    max_line_len = len(line)
        return lines, max_line_len
    ```
    Wait, if `lines` is empty, `max_line_len` is 0. Correct.
    If `lines` has content, it tracks max.
    Wait, what if `wrap` returns empty list?
    `wrap` returns `[]` if text has no words.
    If text is empty string, `split` might behave weirdly?
    `"".split()` -> `[]`.
    `wrap("", 6)` -> `[]`.
    `wrap_paragraphs("", 6)`.
    `text.split("\n\n")` -> `[""]`.
    Loop runs once. `paragraph` = "".
    `wrap("", 6)` -> `[]`.
    Loop over lines doesn't run.
    `lines` is `[]`.
    Returns `[], 0`.
    Correct.
    
    What if text is "   "?
    `split()` -> `[]`.
    Same.
    
    What if text is "a\n\nb"?
    Split -> ["a", "b"].
    1. Para "a". wrap("a", w) -> ["a"].
       lines=["a"]. max_len = 1.
    2. Para "b". wrap("