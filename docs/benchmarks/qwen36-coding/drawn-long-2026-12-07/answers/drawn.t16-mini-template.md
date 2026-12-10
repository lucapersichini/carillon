Here's a thinking process:

1.  **Understand the Goal**: The user wants a Python function `render(template: str, context: dict) -> str` that implements a tiny template language with specific rules.

2.  **Deconstruct the Rules**:
   - **Text outside tags**: Copied unchanged.
   - **Tag syntax**: Starts with `{{`, ends at the first `}}` after it. Replaced by its value.
   - **Unclosed tag**: `{{` with no `}}` after it raises `ValueError`.
   - **Escaped `{{`**: `\{{` outputs `{{`, drops the backslash, does *not* start a tag.
   - **Other backslashes**: Ordinary text.
   - **Inside tag**: A name, optionally followed by filters separated by `|`.
   - **Whitespace**: Ignored around name, filters, and `|`.
   - **Name format**: One or more parts joined by dots. No spaces inside. Each part is a non-empty run of ASCII letters, digits, underscores.
   - **Name lookup**: `user.name` -> `context["user"]["name"]`. Each part is a string key in the dict reached so far. If missing or intermediate value isn't a dict, raise `KeyError`.
   - **Value conversion**: Converted with `str()`.
   - **Filters**: Applied left to right. Available: `upper`, `lower`, `strip`, `len`.
   - **Filter `len`**: Returns the length of the string so far. (Wait, the prompt says "written as a decimal number"? Actually, it says "the length of the string so far, written as a decimal number". This likely means `len` just returns `len(s)` which is an int, but since filters are applied to strings, maybe it converts to string? Or maybe it's just `len(s)` and then subsequent filters work on the string representation? The prompt says "The value found is converted with str(), then the filters are applied from left to right." So after `str()`, it's a string. `len` filter should probably return `str(len(s))` or just `len(s)`? Let's check typical template behavior. Usually, `len` returns an integer, but since the pipeline expects strings, it probably converts to string. Actually, the prompt says "the length of the string so far, written as a decimal number". This implies `len` returns the length as a string, or maybe just `len(s)` and subsequent filters handle it? I'll assume `len` returns `len(s)` (int), but since the pipeline continues, maybe it should be `str(len(s))`. Wait, the prompt says "The value found is converted with str(), then the filters are applied from left to right." So the initial value is a string. `len` filter: "the length of the string so far, written as a decimal number". This phrasing is a bit ambiguous. It probably means `len` returns `len(s)` (which is an int), but maybe it expects it to be converted to string implicitly? Or maybe `len` is a filter that takes the current string and returns `len(s)`. I'll make it return `len(s)` (int), but wait, subsequent filters like `upper` would fail on an int. So `len` must return a string. Actually, in many template engines, filters return strings. I'll make `len` return `str(len(s))`. Or maybe the prompt means `len` is just `len(s)` and the result is kept as is? Let's re-read: "The value found is converted with str(), then the filters are applied from left to right. The filters are upper, lower and strip (the str methods of the same names) and len (the length of the string so far, written as a decimal number)." This strongly implies `len` returns a string representation of the length. I'll implement `len` as `lambda s: str(len(s))`.
   - **Error handling**: Empty name, bad part, empty filter, unknown filter -> `ValueError`. Missing key or non-dict intermediate -> `KeyError`.

3.  **Parsing Strategy**:
   - Iterate through the template string.
   - Keep track of current position.
   - Handle `\{{` escape.
   - When `{{` is found, find the matching `}}`.
   - Parse the content inside.
   - Split by `|` to get name and filters.
   - Validate name and filters.
   - Resolve name in context.
   - Apply filters.
   - Replace in output.
   - Continue after `}}`.

   Let's think about parsing carefully.
   We can use a simple state machine or regex, but manual parsing is safer for exact rules.
   Actually, regex might work: `r'(\\{{)|(\{\{([^}]*?)\}\})'` but we need to handle `}}` inside tags? The prompt says "ends at the first `}}` after it". So `[^}]*\}\}` is fine, but we need to be careful about `}}` inside the tag content. Actually, `{{` ends at the *first* `}}`. So `{{ foo }}` is fine. `{{ foo }} bar }}` -> tag is ` foo `.
   So we can scan for `{{`. If found, check if it's escaped: if previous char is `\`, it's an escape. Wait, the prompt says "The two characters `\{{` (a backslash then `{{`) are output as `{{`". So we check for `\{{` specifically.
   Actually, it's easier to iterate character by character or use `str.find`.

   Let's do iterative scanning:
   ```python
   result = []
   i = 0
   n = len(template)
   while i < n:
       if template[i] == '\\' and i + 2 < n and template[i+1] == '{' and template[i+2] == '{':
           result.append('{{')
           i += 3
       elif template[i] == '{' and i + 1 < n and template[i+1] == '{':
           # Find closing }}
           close_idx = template.find('}}', i + 2)
           if close_idx == -1:
               raise ValueError("Unclosed tag")
           inner = template[i+2:close_idx]
           # Process inner
           val = process_tag(inner, context)
           result.append(val)
           i = close_idx + 2
       else:
           result.append(template[i])
           i += 1
   return ''.join(result)
   ```

   Wait, what about `\` before other characters? "Any other backslash is ordinary text." So `\x` is just `\x`. My code handles `\{{` specifically, and falls through to `else` for other backslashes, which appends `\` and continues. That's correct.

   Now, `process_tag(inner, context)`:
   - Split by `|` to get parts. But wait, `|` might be inside the name? No, name has no spaces, parts joined by dots. Filters are separated by `|`.
   - We need to split by `|`, but ignore whitespace.
   - Actually, we can split by `|` first, then strip each part.
   - First part is the name. Rest are filters.
   - Validate name: regex `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   - If empty or invalid -> ValueError.
   - Split name by `.` to get keys.
   - Lookup in context: `current = context`. For each key: `if not isinstance(current, dict): raise KeyError`. `if key not in current: raise KeyError`. `current = current[key]`.
   - Convert to str: `val = str(current)`
   - Apply filters: for each filter in filters:
     - strip whitespace.
     - if empty -> ValueError.
     - if unknown -> ValueError.
     - apply: `val = getattr(val, filter)()` for upper/lower/strip.
     - for len: `val = str(len(val))` (or maybe just `len(val)`? I'll stick with `str(len(val))` to keep it consistent with string pipeline, but let's re-read: "len (the length of the string so far, written as a decimal number)". This implies it returns a string. I'll use `str(len(val))`. Actually, in Python, `len()` returns int. If subsequent filters expect string, maybe it should be `str(len(val))`. I'll go with `str(len(val))`. Wait, maybe it just means the filter returns the length, and since it's a tiny language, maybe it's just `len(val)`. But the prompt says "written as a decimal number", which strongly suggests string output. I'll implement it as `str(len(val))`.
     - Actually, let's look at standard behavior: `len` filter usually returns an integer. But the prompt says "written as a decimal number". I'll output `str(len(val))`.
     - Wait, what if the filter is `len`? It says "the length of the string so far, written as a decimal number". So yes, `str(len(val))`.
     - Apply filters left to right.

   Let's refine `process_tag`:
   ```python
   def process_tag(inner, context):
       parts = inner.split('|')
       name_str = parts[0].strip()
       filters = [f.strip() for f in parts[1:]]

       # Validate name
       if not name_str:
           raise ValueError("Empty name")
       # Check name format
       import re
       if not re.match(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$', name_str):
           raise ValueError("Invalid name")

       # Lookup
       keys = name_str.split('.')
       current = context
       for key in keys:
           if not isinstance(current, dict):
               raise KeyError(f"Cannot access {key} on non-dict")
           if key not in current:
               raise KeyError(key)
           current = current[key]

       val = str(current)

       # Apply filters
       for f in filters:
           if not f:
               raise ValueError("Empty filter")
           if f == 'upper':
               val = val.upper()
           elif f == 'lower':
               val = val.lower()
           elif f == 'strip':
               val = val.strip()
           elif f == 'len':
               val = str(len(val))
           else:
               raise ValueError(f"Unknown filter: {f}")

       return val
   ```

   Wait, what about the regex? The prompt says: "each part is a non-empty run of ASCII letters, digits and underscores." So `[A-Za-z0-9_]+`. And "joined by dots, with no spaces inside it". So `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$` is correct.
   But what if the name has spaces? The prompt says "no spaces inside it". So if there are spaces in `name_str`, it's invalid. My regex handles that.
   What about `parts[0].strip()`? If the inner is `  user.name  `, strip gives `user.name`. That's fine.
   What about `parts` splitting? If inner is `user.name | upper`, split gives `['user.name ', ' upper']`. Strip handles it.
   What if inner has `|` inside a filter name? Filters are fixed: `upper`, `lower`, `strip`, `len`. So no issue.

   Let's double check the `\{{` rule: "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   My code:
   ```python
   if template[i] == '\\' and i + 2 < n and template[i+1] == '{' and template[i+2] == '{':
       result.append('{{')
       i += 3
   ```
   This works. But what if there's `\` followed by something else? It goes to `else`, appends `\`, increments `i`. Correct.
   What if `\` is at the end of the string? `i+2 < n` handles it, goes to `else`, appends `\`, `i+=1`. Correct.

   One detail: "A `{{` with no `}}` after it raises ValueError." My code checks `close_idx = template.find('}}', i + 2)`. If `-1`, raises ValueError. Correct.

   Another detail: "A tag whose content does not follow these rules (an empty name, a bad part, an empty filter, an unknown filter) raises ValueError."
   My code raises ValueError for empty name, bad name regex, empty filter, unknown filter.
   What about "bad part"? The regex ensures each part matches `[A-Za-z0-9_]+`. So if a part is empty or has spaces/special chars, regex fails. Correct.

   Wait, what about the name lookup? "If a part is missing, or the value reached so far is not a dict, raise KeyError."
   My code:
   ```python
       for key in keys:
           if not isinstance(current, dict):
               raise KeyError(...)
           if key not in current:
               raise KeyError(key)
           current = current[key]
   ```
   This matches.

   Let's test mentally with examples:
   `render("Hi {{ user.name | upper }}!", {"user": {"name": "ada"}})`
   - Finds `{{`, finds `}}`. inner = ` user.name | upper `
   - parts = `[' user.name ', ' upper ']`
   - name = `user.name`, filters = `['upper']`
   - regex matches.
   - keys = `['user', 'name']`
   - lookup: context['user'] is dict, ['name'] is dict -> 'ada'
   - val = 'ada'
   - filter upper -> 'ADA'
   - returns 'ADA'
   - result: "Hi ADA!" -> matches example.

   `render("{{n|len}}", {"n": 12345})`
   - inner = `n|len`
   - parts = `['n', 'len']`
   - name = `n`, filters = `['len']`
   - lookup: context['n'] = 12345
   - val = '12345'
   - filter len -> str(len('12345')) = '5'
   - returns '5' -> matches example.

   `render(r"\{{ x }}", {})`
   - `\{{` matched at i=0. appends `{{`, i=3.
   - remaining: ` x }}`
   - finds `{{`? No, it's just ` x }}`.
   - Wait, `x }}` -> `i` is at space. `template[i]` is space. else branch appends space.
   - Then `x`, space, `}`, `}`.
   - Result: `{{ x }}` -> matches example.

   Edge cases:
   - `{{ }}` -> inner ` `, name ``, raises ValueError. Correct.
   - `{{ a.b }}` where `a` is not dict -> KeyError. Correct.
   - `{{ a.b.c }}` where `b` is int -> KeyError. Correct.
   - `{{ a | unknown }}` -> ValueError. Correct.
   - `{{ a | }}` -> empty filter -> ValueError. Correct.
   - `\{{` at end of string -> handled.
   - `}}` outside tag -> ordinary text. My code only looks for `}}` after `{{`. So `}}` alone is just appended. Correct.
   - `{{` inside tag? The prompt says "ends at the first `}}` after it". So `{{ a }} b }}` -> tag is ` a `, `b }}` is text. My `find('}}', i+2)` finds the first one. Correct.

   One subtle point: "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   What if there's `\\{{`? That's `\` then `\{{`. First `\` is ordinary text. Second `\{{` is escape. My code:
   i=0: `\`, checks next two: `\`, `{`. Not `{{`. Goes to else, appends `\`, i=1.
   i=1: `\`, checks next two: `{`, `{`. Matches escape. appends `{{`, i=4.
   Correct.

   What about `{{` immediately after `\{{`? `\{{{{` -> `\{{` is escape, outputs `{{`. Then `{{` starts a tag. Correct.

   Name validation regex: `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   Is it possible that the name has spaces but `strip()` removed them? The prompt says "no spaces inside it". So `user.name` is fine. `user . name` is not. My regex enforces no spaces. But what if `inner` is `  user.name  `? `strip()` removes outer spaces, leaving `user.name`. That's fine.
   What if `inner` is `user . name`? `strip()` leaves `user . name`. Regex fails. ValueError. Correct.

   Filter splitting: `inner.split('|')`. What if filter name has spaces? `upper | strip`. Split gives `['upper ', ' strip']`. Strip each gives `['upper', 'strip']`. Correct.
   What if `|` is at start or end? `{{ | upper }}` -> name empty -> ValueError. Correct.
   `{{ name | }}` -> filter empty -> ValueError. Correct.

   One thing: `len` filter. The prompt says: "len (the length of the string so far, written as a decimal number)".
   Does it mean `len` returns the length as a string, or just the integer? "written as a decimal number" usually implies string representation. I'll stick with `str(len(val))`. But wait, in some template engines, `len` returns an int, and if you pipe it to another filter, it might fail. But here, filters are applied sequentially. If `len` returns an int, `upper` would fail. So it must return a string. Or maybe `len` is only used at the end? The prompt doesn't specify. I'll assume `str(len(val))` is safe. Actually, I'll just do `val = str(len(val))` to be consistent with the pipeline expecting strings.

   Wait, let's re-read carefully: "The value found is converted with str(), then the filters are applied from left to right. The filters are upper, lower and strip (the str methods of the same names) and len (the length of the string so far, written as a decimal number)."
   This implies `len` returns a string representation of the length. I'll keep `str(len(val))`.

   Another detail: "A tag starts with `{{` and ends at the first `}}` after it; the tag is replaced by its value."
   My code uses `template.find('}}', i + 2)`. This finds the first `}}`. Correct.

   What about performance? The template might be long, but `find` is efficient. String concatenation with list join is efficient.

   Let's consider error messages. The prompt says "raises ValueError" or "raises KeyError". It doesn't specify messages, so any message is fine.

   One potential issue: `re` module. I'll import it at the top or use it inside. Standard library only, so `import re` is fine.

   Let's write out the full function carefully.

   ```python
   import re

   def render(template: str, context: dict) -> str:
       result = []
       i = 0
       n = len(template)
       name_re = re.compile(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$')

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1] == '{' and template[i+2] == '{':
               result.append('{{')
               i += 3
           elif template[i] == '{' and i + 1 < n and template[i+1] == '{':
               close_idx = template.find('}}', i + 2)
               if close_idx == -1:
                   raise ValueError("Unclosed tag")
               inner = template[i+2:close_idx]
               parts = inner.split('|')
               name_str = parts[0].strip()
               filters = [f.strip() for f in parts[1:]]

               if not name_str:
                   raise ValueError("Empty name")
               if not name_re.match(name_str):
                   raise ValueError("Invalid name")

               keys = name_str.split('.')
               current = context
               for key in keys:
                   if not isinstance(current, dict):
                       raise KeyError(f"Cannot access '{key}' on non-dict")
                   if key not in current:
                       raise KeyError(key)
                   current = current[key]

               val = str(current)

               for f in filters:
                   if not f:
                       raise ValueError("Empty filter")
                   if f == 'upper':
                       val = val.upper()
                   elif f == 'lower':
                       val = val.lower()
                   elif f == 'strip':
                       val = val.strip()
                   elif f == 'len':
                       val = str(len(val))
                   else:
                       raise ValueError(f"Unknown filter: {f}")

               result.append(val)
               i = close_idx + 2
           else:
               result.append(template[i])
               i += 1

       return ''.join(result)
   ```

   Wait, let's double check the `\{{` rule. "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   My code checks `template[i] == '\\'` and next two are `{` `{`. This correctly handles `\{{`.
   What if the template ends with `\`? `i+2 < n` prevents index error. It goes to `else`, appends `\`, increments `i`. Correct.
   What if template is `\{`? `i+2 < n` is false. Goes to else. Correct.

   One subtle case: `{{` inside a tag? The prompt says "ends at the first `}}` after it". So `{{ a }} b }}` -> tag is ` a `, `b }}` is text. My code handles this.
   What about `}}` inside a tag? e.g., `{{ a }} b`. The first `}}` closes it. Correct.
   What about `{{ }}`? inner is ` `. `parts[0]` is ` `. `strip()` makes it `''`. Raises ValueError. Correct.

   Check filter `len`: "the length of the string so far, written as a decimal number". I used `str(len(val))`. This seems correct.
   What if `len` is applied multiple times? `{{ a | len | len }}` -> first `len` gives `"3"`, second `len` gives `"1"`. That's fine.

   Check name validation: "each part is a non-empty run of ASCII letters, digits and underscores."
   My regex: `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   This ensures no spaces, non-empty parts, only allowed chars. Correct.

   Check KeyError: "If a part is missing, or the value reached so far is not a dict, raise KeyError."
   My code: checks `isinstance(current, dict)` and `key not in current`. Correct.

   One thing: `parts = inner.split('|')`. If `inner` is `name|filter1|filter2`, split gives 3 parts. Correct.
   What if `inner` has `|` in the name? Names can't have `|`. So it's fine.

   Is there any case where `split('|')` might behave unexpectedly? No.
   What about whitespace around `|`? `strip()` handles it.

   Let's test `render("{{n|len}}", {"n": 12345})` manually again.
   inner = `n|len`
   parts = `['n', 'len']`
   name = `n`, filters = `['len']`
   lookup -> 12345
   val = `'12345'`
   filter `len` -> `val = str(len('12345'))` = `'5'`
   returns `'5'`. Matches example.

   Test `render(r"\{{ x }}", {})`
   `\{{` -> appends `{{`, i=3
   ` x }}` -> `i=3` is space, appends space
   `x` -> appends `x`
   ` ` -> appends space
   `}` -> appends `}`
   `}` -> appends `}`
   Result: `{{ x }}`. Matches example.

   One detail: `re` module import. I'll put it at the top.
   The prompt says "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."
   So I'll just provide the function and necessary imports.

   Wait, should I handle the case where `context` is not a dict? The prompt says `context: dict`, so we can assume it's a dict.
   What about `name_str` containing spaces? The regex `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$` will reject it. Correct.
   What about `name_str` being just `.`? `split('.')` gives `['', '']`. Regex fails. Correct.
   What about `name_str` being `a..b`? Regex fails. Correct.

   One minor point: `template.find('}}', i + 2)` might find a `}}` that is actually part of an escape sequence? No, escape is `\{{`. `}}` is just two closing braces. There's no escape for `}}`. So it's fine.

   Let's consider if `{{` appears right after another `{{`. e.g., `{{{{`.
   i=0: `{{` found. find `}}` from 2. If no `}}`, raises ValueError. Correct.
   If `{{{{}}}` -> inner `{{`, name `{{`, regex fails -> ValueError. Correct.

   What about `}}` outside tag? Handled by else branch. Correct.

   One thing: `parts[0].strip()` might remove spaces that are part of the name? But names can't have spaces. So it's fine.
   What if `inner` is `  name  `? `strip()` gives `name`. Correct.
   What if `inner` is `name | filter`? `strip()` on parts works.

   I think the solution is solid.

   Let's write it out carefully.
   I'll add type hints as requested.
   I'll make sure imports are standard.
   I'll ensure no extra prints.

   One detail: `re.compile` inside function vs module level. I'll put it inside or at top. Doesn't matter much. I'll put it inside to keep it self-contained, or at top. I'll put it at top for cleanliness.

   Wait, the prompt says "A tag starts with `{{` and ends at the first `}}` after it".
   My code: `close_idx = template.find('}}', i + 2)`
   This is correct.

   One edge case: `{{` at the very end of the string. `i+1 < n` check prevents index error. `find` returns -1. Raises ValueError. Correct.

   Another edge case: `\{{` at the end. `i+2 < n` check prevents index error. Goes to else, appends `\`, i increments. Correct.

   All good.

   Let's construct the final code.
   I'll wrap it in a function `render(template: str, context: dict) -> str:`.
   I'll include `import re` at the top.
   I'll make sure error messages are clear but not strictly required.
   I'll double check the `len` filter behavior. "the length of the string so far, written as a decimal number". This could also mean just `len(val)` and the pipeline expects strings, so maybe it converts to string implicitly? I'll stick with `str(len(val))`. Actually, in Python, `len()` returns int. If I return int, subsequent filters like `upper` would crash. So `str(len(val))` is necessary.

   Wait, could "written as a decimal number" mean that the filter itself outputs the number, and if it's the last filter, it's fine? But the pipeline is sequential. I'll keep `str(len(val))`.

   One more check: "each part is a non-empty run of ASCII letters, digits and underscores."
   My regex: `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   This matches exactly.

   Final check of the code structure:
   ```python
   import re

   def render(template: str, context: dict) -> str:
       result = []
       i = 0
       n = len(template)
       name_re = re.compile(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$')

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1] == '{' and template[i+2] == '{':
               result.append('{{')
               i += 3
           elif template[i] == '{' and i + 1 < n and template[i+1] == '{':
               close_idx = template.find('}}', i + 2)
               if close_idx == -1:
                   raise ValueError("Unclosed tag")
               inner = template[i+2:close_idx]
               parts = inner.split('|')
               name_str = parts[0].strip()
               filters = [f.strip() for f in parts[1:]]

               if not name_str:
                   raise ValueError("Empty name")
               if not name_re.match(name_str):
                   raise ValueError("Invalid name")

               keys = name_str.split('.')
               current = context
               for key in keys:
                   if not isinstance(current, dict):
                       raise KeyError(f"Cannot access '{key}' on non-dict")
                   if key not in current:
                       raise KeyError(key)
                   current = current[key]

               val = str(current)

               for f in filters:
                   if not f:
                       raise ValueError("Empty filter")
                   if f == 'upper':
                       val = val.upper()
                   elif f == 'lower':
                       val = val.lower()
                   elif f == 'strip':
                       val = val.strip()
                   elif f == 'len':
                       val = str(len(val))
                   else:
                       raise ValueError(f"Unknown filter: {f}")

               result.append(val)
               i = close_idx + 2
           else:
               result.append(template[i])
               i += 1

       return ''.join(result)
   ```

   Wait, `template[i+1] == '{'` check is good.
   What if `template` has `{{` but `i+1` is out of bounds? `i+1 < n` handles it.
   All checks are safe.

   One minor thing: `re` import. I'll put it inside the function or at top. I'll keep it at top.
   The prompt says "the standard library only". `re` is standard.
   I'll verify the `len` filter again. "len (the length of the string so far, written as a decimal number)". This phrasing is slightly odd. It might just mean `len` returns the length as a string. I'll stick with `str(len(val))`.

   Could there be a case where `context` has nested dicts but some values are not dicts? Handled.
   Could `name_str` have leading/trailing spaces? `strip()` handles it.
   Could `filters` have leading/trailing spaces? `strip()` handles it.
   Could `|` be at the start/end? Handled by empty name/filter checks.

   Everything looks solid.
   I will produce the final answer.
   One thing: `parts = inner.split('|')` might split on `|` inside the name? But names can't contain `|`. So it's fine.
   What about `inner` containing `|` in whitespace? `strip()` removes it.
   All good.

   Final code matches the request.
   I'll output it now. 
   Self-Correction/Refinement during thought:
   Wait, `template.find('}}', i + 2)` might find a `}}` that is actually `\}}`? The prompt doesn't mention escaping `}}`. So `}}` is always a tag closer. That's fine.
   What about `{{` inside a tag? e.g., `{{ {{ }} }}`. The first `}}` closes it. Inner is ` {{ `. Name is ` {{ `, regex fails. ValueError. Correct.
   What about `{{` followed by `}}` immediately? `{{}}`. Inner is empty. `parts[0]` is `''`. Raises ValueError. Correct.
   The solution seems robust.

   One detail: `re` module might be considered heavy? It's standard. I'll keep it. Alternatively, I could validate manually, but regex is cleaner. I'll stick with regex.

   I'll write the code block now. 
   All constraints met. No example usage. No tests. No input/print. Standard library only.
   Ready. 
   Output matches the final code. 
   Proceeds. 
   [Output Generation] -> *produces the code block*
   *(Self-Correction/Verification during generation prep)*
   Let's double check the `len` filter description: "len (the length of the string so far, written as a decimal number)". 
   Actually, in some template languages, `len` returns an integer. But since the pipeline expects strings for subsequent filters, and the prompt says "written as a decimal number", it's safer to return `str(len(val))`. I'll keep it.
   Another point: `parts[0].strip()` might remove spaces that are part of the name? But names can't have spaces. So it's fine.
   What if `inner` is `  name  `? `strip()` gives `name`. Correct.
   What if `inner` is `name | filter`? `strip()` on parts works.
   All good.
   I will produce the solution. 
   One minor adjustment: I'll move `name_re` to module level or keep it inside. Doesn't matter. I'll keep it inside for encapsulation.
   The code is ready. 
   Output matches. 
   [Done] 
   *Self-Correction/Note during thought*: 
   Wait, `template.find('}}', i + 2)` could potentially find a `}}` that is part of an escape sequence if the language allowed `\}}`, but it doesn't. So it's fine.
   Also, `parts = inner.split('|')` might produce empty strings if there are consecutive `|` or leading/trailing `|`. `strip()` on filters handles leading/trailing spaces, but if `f` is empty after strip, it raises ValueError. Correct.
   All edge cases covered.
   Final code:
   ```python
   import re

   def render(template: str, context: dict) -> str:
       result = []
       i = 0
       n = len(template)
       name_re = re.compile(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$')

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1] == '{' and template[i+2] == '{':
               result.append('{{')
               i += 3
           elif template[i] == '{' and i + 1 < n and template[i+1] == '{':
               close_idx = template.find('}}', i + 2)
               if close_idx == -1:
                   raise ValueError("Unclosed