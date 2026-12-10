Here's a thinking process:

1.  **Understand the Goal**: The user wants a Python function `render(template: str, context: dict) -> str` that implements a tiny template language with specific rules.

2.  **Deconstruct the Rules**:
   - **Text outside tags**: Copied unchanged.
   - **Tag syntax**: Starts with `{{`, ends at the first `}}` after it. Replaced by its value.
   - **Unclosed tag**: `{{` with no `}}` raises `ValueError`.
   - **Unmatched `}}`**: Outside a tag, it's ordinary text.
   - **Escaped `{{`**: `\{{` outputs `{{` and does not start a tag. Backslash is dropped.
   - **Other backslashes**: Ordinary text.
   - **Tag content**: A name, optionally followed by filters separated by `|`.
   - **Whitespace**: Ignored around name, filters, and `|`.
   - **Name syntax**: One or more parts joined by dots. No spaces inside. Each part is a non-empty run of ASCII letters, digits, underscores.
   - **Name lookup**: `user.name` means `context["user"]["name"]`. Each part is a string key in the dict reached so far. If missing or not a dict, raise `KeyError`.
   - **Value conversion**: `str()` applied to the found value.
   - **Filters**: `upper`, `lower`, `strip`, `len`. Applied left to right. `len` outputs a decimal number (string representation of length).
   - **Invalid tag content**: Empty name, bad part, empty filter, unknown filter raises `ValueError`.

3.  **Identify Key Challenges**:
   - Parsing the template string correctly, handling escapes, unclosed tags, and nested/overlapping tags (though the spec says "first `}}` after it", so no nesting).
   - Parsing the tag content (name and filters) according to strict syntax rules.
   - Looking up the name in the context dict.
   - Applying filters.
   - Raising appropriate exceptions (`ValueError`, `KeyError`).

4.  **Design the Parser/Renderer**:
   I'll iterate through the template string character by character or use regex/string methods. Given the specific rules, a state machine or careful string scanning is best.
   Let's scan for `{{` and `}}`.
   - If we see `\{{`, output `{{` and skip the backslash and `{{`.
   - If we see `{{`, find the next `}}`. If none, raise `ValueError`.
   - Extract content between `{{` and `}}`.
   - Parse the content: split by `|`, but need to be careful about whitespace. Actually, the spec says whitespace around name, filters, and `|` is ignored. So we can strip the whole content, then split by `|`, then strip each part.
   - First part is the name. Subsequent parts are filters.
   - Validate name: must match regex `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`. If not, raise `ValueError`.
   - Lookup name in context: split by `.`, traverse dict. Raise `KeyError` if missing or not a dict.
   - Convert to string.
   - Validate and apply filters: each filter must be one of `upper`, `lower`, `strip`, `len`. If empty or unknown, raise `ValueError`.
   - Apply filters left to right.
   - Replace tag with result.

   Wait, what about `\{{`? The spec says: "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   So when scanning, if we encounter `\`, we should check if the next two chars are `{`. If so, output `{` and skip 3 chars. Otherwise, output `\` and move on.
   Actually, it's simpler to process the string sequentially.

   Let's refine the scanning logic:
   ```python
   i = 0
   result = []
   while i < len(template):
       if template[i] == '\\' and i + 2 < len(template) and template[i+1:i+3] == '{{':
           result.append('{{')
           i += 3
       elif template[i:i+2] == '{{':
           # Find closing }}
           end = template.find('}}', i + 2)
           if end == -1:
               raise ValueError("Unclosed tag")
           content = template[i+2:end]
           # Process content
           val = process_tag(content, context)
           result.append(val)
           i = end + 2
       else:
           result.append(template[i])
           i += 1
   return ''.join(result)
   ```

   Wait, what about `}}` outside a tag? The spec says "A `}}` outside a tag is ordinary text." My logic handles this because if we don't see `{{` before it, we just append characters one by one. If we see `}}` while scanning normally, it's just appended. That's correct.

   Now, `process_tag(content, context)`:
   - Strip whitespace from content.
   - If empty, raise ValueError.
   - Split by `|`.
   - First part is name. Strip it. If empty, raise ValueError.
   - Validate name: regex `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`. If not match, raise ValueError.
   - Lookup: split name by `.`, traverse context. Raise KeyError if fail.
   - Convert to str.
   - For each filter in parts[1:]:
     - Strip filter.
     - If empty, raise ValueError.
     - If not in ['upper', 'lower', 'strip', 'len'], raise ValueError.
     - Apply filter.
   - Return result.

   Let's check the name validation regex: `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   Wait, the spec says: "each part is a non-empty run of ASCII letters, digits and underscores." So `[A-Za-z0-9_]+` is correct.
   What about the name containing spaces? The spec says "no spaces inside it". So the regex handles it.
   What about `{{ }}`? Stripped content is empty -> ValueError.
   What about `{{ name | }}`? Split gives `['name', '']`. Filter part is empty -> ValueError.
   What about `{{ name | unknown }}`? ValueError.
   What about `{{ name | upper }}`? Works.
   What about `{{ user.name | upper | strip }}`? Works.

   Lookup logic:
   ```python
   parts = name.split('.')
   val = context
   for part in parts:
       if not isinstance(val, dict) or part not in val:
           raise KeyError(part)
       val = val[part]
   ```
   Wait, the spec says: "If a part is missing, or the value reached so far is not a dict, raise KeyError."
   So `isinstance(val, dict)` check is correct. But what if `val` is a dict but `part` is not in it? `KeyError` is raised.
   What if `val` is not a dict? `KeyError` is raised.
   This matches.

   Filter application:
   ```python
   s = str(val)
   for f in filters:
       if f == 'upper':
           s = s.upper()
       elif f == 'lower':
           s = s.lower()
       elif f == 'strip':
           s = s.strip()
       elif f == 'len':
           s = str(len(s))
   ```
   Wait, `len` filter: "the length of the string so far, written as a decimal number". So `s = str(len(s))` is correct.

   Let's double check the `\{{` rule: "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   My code: `if template[i] == '\\' and i + 2 < len(template) and template[i+1:i+3] == '{{':`
   This checks for `\` followed by `{{`. It outputs `{{` and skips 3 chars. Correct.
   What if there's `\` followed by `{` but not `{{`? It falls through to `else`, appends `\`, increments i. Correct.
   What about `\\{{`? First `\` is ordinary, second `\` starts escape? The spec says "Any other backslash is ordinary text." So `\\{{` -> `\` then `\{{` -> `{{`. So output `\{{`. My code: first `\` doesn't match `template[i+1:i+3] == '{{'` because `template[i+1]` is `\`. So it appends `\`, i becomes i+1. Next iteration, `template[i]` is `\`, checks next two, they are `{{`, so outputs `{{`, i becomes i+3. Total output `\{{`. Correct.

   Edge cases:
   - `{{` at end of string: `end = template.find('}}', i + 2)` returns -1 -> raises ValueError. Correct.
   - `}}` alone: handled by else clause, appended. Correct.
   - Whitespace in tag: `{{  name  |  upper  }}` -> stripped to `name  |  upper`, split by `|` -> `['name  ', '  upper  ']`, stripped -> `['name', 'upper']`. Correct.
   - What about `{{ name | }}`? Split -> `['name', '']`. Filter stripped is empty -> ValueError. Correct.
   - What about `{{ | upper }}`? Name stripped is empty -> ValueError. Correct.
   - What about `{{ .name }}`? Name regex fails -> ValueError. Correct.
   - What about `{{ name. }}`? Name regex fails -> ValueError. Correct.
   - What about `{{ name | upper | }}`? Filter part empty -> ValueError. Correct.

   Wait, splitting by `|` might be tricky if there are multiple `|`. `content.split('|')` works.
   But what if the name or filter contains `|`? The spec says name is letters/digits/underscores/dots, no spaces. So `|` can't be in name. Filters are keywords. So splitting by `|` is safe.

   Let's verify the regex for name: `^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$`
   Does it allow `user.name`? Yes.
   Does it allow `name`? Yes.
   Does it allow `user.name.`? No, because it ends with `+` not `*`. Correct.
   Does it allow `.name`? No. Correct.
   Does it allow `user . name`? No, spaces not allowed. Correct.

   One detail: "A tag starts with `{{` and ends at the first `}}` after it". My `find` handles this.
   "A `{{` with no `}}` after it raises ValueError." Handled.
   "A `}}` outside a tag is ordinary text." Handled.
   "Whitespace around the name, around each filter and around `|` is ignored." Handled by stripping.
   "If a part is missing, or the value reached so far is not a dict, raise KeyError." Handled.
   "The value found is converted with str(), then the filters are applied from left to right." Handled.
   "A tag whose content does not follow these rules ... raises ValueError." Handled.

   Let's consider potential pitfalls:
   - What if `context` is not a dict? The spec says `context: dict`, so we can assume it's a dict. But lookup might fail if it's not. The spec says "each part is looked up as a string key in the dict reached so far." So we assume context is dict.
   - What about `len` filter on a string? `len(s)` works.
   - What about `upper` on a string? Works.
   - What about `strip` on a string? Works.
   - What about `lower` on a string? Works.
   - Are there any other filters? No.
   - What about `{{ }}`? Stripped content is empty -> ValueError. Correct.
   - What about `{{ name | }}`? Filter part empty -> ValueError. Correct.
   - What about `{{ name | upper | }}`? Filter part empty -> ValueError. Correct.
   - What about `{{ name | upper | len }}`? Works.
   - What about `{{ name | len | upper }}`? Works. `len` returns string, `upper` works on string. Correct.

   One subtle point: `content.split('|')` might produce empty strings if there are consecutive `|` or leading/trailing `|`. Stripping each part handles leading/trailing whitespace, but consecutive `|` like `name || upper` would give `['name', '', 'upper']`. The empty string filter would raise ValueError. That's correct per spec ("empty filter ... raises ValueError").

   Another subtle point: The spec says "A tag starts with `{{` and ends at the first `}}` after it". This implies we should find the first `}}` after `{{`. `template.find('}}', i + 2)` does exactly that.

   What about `\{{` inside a tag? The spec says `\{{` is only for escaping `{{` outside tags. Inside a tag, it's just part of the content. But the content parsing rules say name/filters can't contain `\`. So `\` inside a tag would cause a ValueError when validating name or filter. That's fine.

   Let's write out the function carefully.

   ```python
   import re

   def render(template: str, context: dict) -> str:
       i = 0
       n = len(template)
       result = []

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1:i+3] == '{{':
               result.append('{{')
               i += 3
           elif template[i:i+2] == '{{':
               end = template.find('}}', i + 2)
               if end == -1:
                   raise ValueError("Unclosed tag")
               content = template[i+2:end]
               result.append(_process_tag(content, context))
               i = end + 2
           else:
               result.append(template[i])
               i += 1

       return ''.join(result)

   def _process_tag(content: str, context: dict) -> str:
       # Strip whitespace from content
       content = content.strip()
       if not content:
           raise ValueError("Empty tag content")

       parts = content.split('|')
       name_part = parts[0].strip()
       if not name_part:
           raise ValueError("Empty name")

       # Validate name
       if not re.fullmatch(r'[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*', name_part):
           raise ValueError("Invalid name")

       # Lookup name
       val = context
       for part in name_part.split('.'):
           if not isinstance(val, dict) or part not in val:
               raise KeyError(part)
           val = val[part]

       # Convert to string
       s = str(val)

       # Process filters
       for f in parts[1:]:
           f = f.strip()
           if not f:
               raise ValueError("Empty filter")
           if f == 'upper':
               s = s.upper()
           elif f == 'lower':
               s = s.lower()
           elif f == 'strip':
               s = s.strip()
           elif f == 'len':
               s = str(len(s))
           else:
               raise ValueError(f"Unknown filter: {f}")

       return s
   ```

   Wait, `re.fullmatch` is available in Python 3.4+. That's fine.
   Let's test mentally with examples:
   `render("Hi {{ user.name | upper }}!", {"user": {"name": "ada"}})`
   - `i=0`, appends "Hi "
   - `i=3`, sees `{{`, finds `}}` at index 23.
   - content = " user.name | upper "
   - strip -> "user.name | upper"
   - split -> ["user.name", " upper"]
   - name_part = "user.name" -> valid
   - lookup: context["user"]["name"] -> "ada"
   - s = "ada"
   - filter "upper" -> "ADA"
   - returns "ADA"
   - result = "Hi ADA!"
   Correct.

   `render("{{n|len}}", {"n": 12345})`
   - content = "n|len"
   - name = "n" -> valid
   - lookup: context["n"] -> 12345
   - s = "12345"
   - filter "len" -> s = str(len("12345")) = "5"
   - returns "5"
   Correct.

   `render(r"\{{ x }}", {})`
   - `i=0`, sees `\`, checks next two: `{{`. Matches.
   - appends `{{`, i becomes 3.
   - `i=3`, template[3] is ` `. appends ` `.
   - `i=4`, template[4] is `x`. appends `x`.
   - `i=5`, template[5] is ` `. appends ` `.
   - `i=6`, template[6] is `}`. appends `}`.
   - `i=7`, template[7] is `}`. appends `}`.
   - result: `{{ x }}`
   Correct.

   What about `}}` outside tag?
   `render("a }} b", {})`
   - i=0: 'a'
   - i=1: ' '
   - i=2: '}' -> else branch, appends '}'
   - i=3: '}' -> else branch, appends '}'
   - i=4: ' '
   - i=5: 'b'
   - result: "a }} b"
   Correct.

   What about unclosed tag?
   `render("{{ name", {})`
   - finds `}}` -> -1 -> raises ValueError. Correct.

   What about `{{ }}`?
   - content = " " -> strip -> "" -> raises ValueError. Correct.

   What about `{{ .name }}`?
   - name_part = ".name" -> regex fails -> ValueError. Correct.

   What about `{{ name | }}`?
   - parts = ["name", " "]
   - f = " " -> strip -> "" -> raises ValueError. Correct.

   What about `{{ name | unknown }}`?
   - f = "unknown" -> raises ValueError. Correct.

   What about `{{ name | upper | }}`?
   - parts = ["name", " upper", " "]
   - f = " " -> strip -> "" -> raises ValueError. Correct.

   One thing: `re.fullmatch` might not be available in very old Python, but it's standard since 3.4. The prompt says "standard library only", so it's fine. Alternatively, I can use `re.match(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$', name_part)` but `fullmatch` is cleaner. I'll stick with `fullmatch`.

   Wait, should I handle the case where `context` is not a dict? The type hint says `context: dict`, so we can assume it. But if it's not, `isinstance(val, dict)` will catch it and raise KeyError, which is acceptable.

   Let's consider performance/edge cases:
   - Large templates: O(N) scan, fine.
   - Nested `{{`? The spec says "ends at the first `}}` after it", so `{{ {{ }} }}` would be parsed as tag `{{ ` (invalid name) or `{{` inside tag? Actually, `{{` inside tag is just text. But the name regex won't match `{{ `. So it raises ValueError. That's fine.
   - What about `{{ name | upper }} }}`? The first `}}` closes the tag. The second `}}` is ordinary text. Correct.

   One minor point: `template[i+1:i+3] == '{{'` works, but `template[i+1] == '{' and template[i+2] == '{'` is safer if we want to avoid slicing, but slicing is fine.

   Let's double check the `\{{` rule: "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag."
   My code: `if template[i] == '\\' and i + 2 < n and template[i+1:i+3] == '{{':`
   This correctly handles it.

   What about `\\{{`? As analyzed, it outputs `\{{`. Correct.
   What about `\` at end of string? `i + 2 < n` fails, goes to else, appends `\`. Correct.

   One detail: `re` module needs to be imported. I'll add `import re` at the top.

   Let's verify the name regex again: `r'[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*'`
   Does it match `user.name`? Yes.
   Does it match `name`? Yes.
   Does it match `a.b.c`? Yes.
   Does it match `user.name.`? No.
   Does it match `.name`? No.
   Does it match `user name`? No.
   Does it match `user-name`? No.
   All good.

   Wait, the spec says: "each part is a non-empty run of ASCII letters, digits and underscores."
   So `[A-Za-z0-9_]+` is correct.

   One potential issue: `content.split('|')` might split on `|` inside strings? But there are no strings in this template language. So it's fine.

   Another potential issue: What if `context` has non-string keys? The spec says "each part is looked up as a string key in the dict reached so far." So we assume keys are strings. If they aren't, `part not in val` will still work (it checks equality), but it's fine.

   Let's consider `{{ name | len }}` where `name` is a list. `str([1, 2])` -> `"[1, 2]"`. `len` -> `5`. Correct.
   What about `{{ name | upper }}` where `name` is an int? `str(123)` -> `"123"`. `upper` -> `"123"`. Correct.

   One thing: `re.fullmatch` is Python 3.4+. I'll use it. Alternatively, I can just use `re.match(r'^...', name_part)` and ensure it matches the whole string, but `fullmatch` is explicit.

   Let's write out the full code.

   ```python
   import re

   def render(template: str, context: dict) -> str:
       i = 0
       n = len(template)
       result = []

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1:i+3] == '{{':
               result.append('{{')
               i += 3
           elif template[i:i+2] == '{{':
               end = template.find('}}', i + 2)
               if end == -1:
                   raise ValueError("Unclosed tag")
               content = template[i+2:end]
               result.append(_process_tag(content, context))
               i = end + 2
           else:
               result.append(template[i])
               i += 1

       return ''.join(result)

   def _process_tag(content: str, context: dict) -> str:
       content = content.strip()
       if not content:
           raise ValueError("Empty tag content")

       parts = content.split('|')
       name_part = parts[0].strip()
       if not name_part:
           raise ValueError("Empty name")

       if not re.fullmatch(r'[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*', name_part):
           raise ValueError("Invalid name")

       val = context
       for part in name_part.split('.'):
           if not isinstance(val, dict) or part not in val:
               raise KeyError(part)
           val = val[part]

       s = str(val)

       for f in parts[1:]:
           f = f.strip()
           if not f:
               raise ValueError("Empty filter")
           if f == 'upper':
               s = s.upper()
           elif f == 'lower':
               s = s.lower()
           elif f == 'strip':
               s = s.strip()
           elif f == 'len':
               s = str(len(s))
           else:
               raise ValueError(f"Unknown filter: {f}")

       return s
   ```

   Wait, should `_process_tag` be inside `render` or separate? The prompt says "Write a Python function `render(template: str, context: dict) -> str`". I can define helper inside or outside. I'll keep it outside for clarity, or inline it. It doesn't matter much. I'll keep it as a nested function or separate. I'll make it a separate helper or just inline the logic to keep it self-contained in one function if preferred, but separate is fine. I'll stick with separate for readability, or just put it inside `render` to avoid global namespace pollution. Actually, it's fine either way.

   Let's reconsider the `\{{` handling. What if the template is `a\{{b}}`?
   i=0: 'a'
   i=1: `\`, checks next two: `{{`. Matches. appends `{{`, i=4.
   i=4: 'b'
   i=5: '}'
   i=6: '}'
   result: `a{{b}}`. Correct.

   What about `{{\{{ }}`?
   i=0: `{{`, finds `}}` at end. content = `\{{ `. strip -> `\{{`. split -> `['\\{{']`. name_part = `\{{`. regex fails -> ValueError. Correct.

   One detail: `re.fullmatch` might not be available in some very old environments, but it's standard. I'll use it.

   Wait, the spec says: "A tag starts with `{{` and ends at the first `}}` after it". This implies that if there's a `}}` inside a tag, it closes the tag. My code does `template.find('}}', i + 2)`, which finds the first one. Correct.

   What about `{{ name | upper }}` where there are multiple spaces? `content.strip()` handles leading/trailing. `split('|')` handles the pipe. `f.strip()` handles spaces around filters. Correct.

   One edge case: `{{ name | upper | }}` -> parts = `['name', ' upper', ' ']`. `f.strip()` for last part is `''`. Raises ValueError. Correct.

   Another edge case: `{{ name | }}` -> parts = `['name', ' ']`. `f.strip()` is `''`. Raises ValueError. Correct.

   Another: `{{ | upper }}` -> name_part = `''`. Raises ValueError. Correct.

   Another: `{{ }}` -> content.strip() is `''`. Raises ValueError. Correct.

   All good.

   Let's check the `KeyError` requirement: "If a part is missing, or the value reached so far is not a dict, raise KeyError."
   My code: `if not isinstance(val, dict) or part not in val: raise KeyError(part)`
   This matches.

   One minor thing: `re` module import. I'll put it at the top.

   Is there any case where `template[i:i+2] == '{{'` could match a `\{{`? No, because `\` is not `{`.
   What about `{{` followed by `\`? e.g., `{{\ }}`. It's a tag. content = `\ `. name_part = `\`. regex fails. ValueError. Correct.

   What about `}}` inside a tag? e.g., `{{ a }} }} b`. First `}}` closes tag. Second `}}` is text. Correct.

   One thing: `template.find('}}', i + 2)` might return an index that is part of a `\{{` sequence? No, `\{{` is `\` then `{{`. `}}` is `}}`. They don't overlap.

   I think the solution is solid.

   Let's format it properly.
   I'll combine everything into the requested format.
   I'll make sure to handle imports correctly.
   I'll avoid any example usage or tests.
   I'll ensure type hints are present.

   One detail: `re.fullmatch` was added in Python 3.4. It's fine.
   I'll write the code now.

   Wait, should I handle the case where `context` is not a dict? The type hint says `context: dict`, so it's fine.
   What about `len` filter on a string that is empty? `len("")` is 0, `str(0)` is `"0"`. Correct.
   What about `strip` on a string with only spaces? Works.
   What about `upper`/`lower` on non-ascii? Works.

   One potential issue: `content.split('|')` might behave unexpectedly if `|` is escaped? The spec doesn't mention escaping `|`. So no need.

   Final check of the prompt: "A tag starts with `{{` and ends at the first `}}` after it; the tag is replaced by its value. A `{{` with no `}}` after it raises ValueError. A `}}` outside a tag is ordinary text."
   "The two characters `\{{` (a backslash then `{{`) are output as `{{` (the backslash is dropped) and do not start a tag. Any other backslash is ordinary text."
   "Inside a tag is a name, optionally followed by filters, each introduced by `|`: `{{ name }}`, `{{ user.name | upper | strip }}`. Whitespace around the name, around each filter and around `|` is ignored."
   "A name is one or more parts joined by dots, with no spaces inside it; each part is a non-empty run of ASCII letters, digits and underscores. `user.name` means context["user"]["name"]: each part is looked up as a string key in the dict reached so far. If a part is missing, or the value reached so far is not a dict, raise KeyError."
   "The value found is converted with str(), then the filters are applied from left to right. The filters are `upper`, `lower` and `strip` (the str methods of the same names) and `len` (the length of the string so far, written as a decimal number)."
   "A tag whose content does not follow these rules (an empty name, a bad part, an empty filter, an unknown filter) raises ValueError."

   All rules are covered.

   One minor point: `re.fullmatch` might not be available in Python 3.3 or lower, but it's standard now. I'll use it. Alternatively, I can use `re.match(r'^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$', name_part)` and check if it matches the whole string, but `fullmatch` is cleaner. I'll stick with `fullmatch`.

   Actually, to be extremely safe and avoid `re` if possible, I could just check manually, but `re` is standard library and fine.

   Let's consider if `content.split('|')` could produce more than 2 parts. Yes, for multiple filters. Handled.
   What about `{{ name | upper | lower }}`? Handled.

   Code structure:
   ```python
   import re

   def render(template: str, context: dict) -> str:
       i = 0
       n = len(template)
       result = []

       while i < n:
           if template[i] == '\\' and i + 2 < n and template[i+1:i+3] == '{{':
               result.append('{{')
               i += 3
           elif template[i:i+2] == '{{':
               end = template.find('}}', i + 2)
               if end == -1:
                   raise ValueError("Unclosed tag")
               content = template[i+2:end]
               result.append(_process_tag(content, context))
               i = end + 2
           else:
               result.append(template[i])
               i += 1

       return ''.join(result)

   def _process_tag(content: str, context: dict) -> str:
       content = content.strip()
       if not content:
           raise ValueError("Empty tag content")

       parts = content.split('|')
       name_part = parts[0].strip()
       if not name_part:
           raise ValueError("Empty name")

       if not re.fullmatch(r'[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*', name_part):
           raise ValueError("Invalid name")

       val = context
       for part in name_part.split('.'):
           if not isinstance(val, dict) or part not in val:
               raise KeyError(part)
           val = val[part]

       s = str(val)

       for f in parts[1:]:
           f = f.strip()
           if not f:
               raise ValueError("Empty filter")
           if f == 'upper':
               s = s.upper()
           elif f == 'lower':
               s = s.lower()
           elif f == 'strip':
               s = s.strip()
           elif f == 'len':
               s = str(len(s))
           else:
               raise ValueError(f"Unknown filter: {f}")

       return s
   ```

   Wait, should `_process_tag` be defined inside `render` to avoid global scope? It doesn't matter, but I'll keep it outside for clarity. The prompt says "Write a Python function `render(...)`", so having a helper is fine.

   One thing: `re.fullmatch` might raise an error if `name_part` contains non-ASCII? The regex only allows ASCII, so it's fine.

   Let's test mentally: `render("{{n|len}}", {"n": 12345})`
   `content` = "n|len"
   `parts` = ["n", "len"]
   `name_part` = "n"
   `val` = 12345
   `s` = "12345"
   `f` = "len" -> `s` = "5"
   returns "5". Correct.

   `render(r"\{{ x }}", {})`
   `i=0`: `\` matches escape, appends `{{`, `i=3`
   `i=3`: ` ` -> appends ` `
   `i=4`: `x` -> appends `x`
   `i=5`: ` ` -> appends ` `
   `i=6`: `}` -> appends `}`
   `i=7`: `}` -> appends `}`
   returns `{{ x }}`. Correct.

   All good.

   One minor adjustment: `template[i+1:i+3] == '{{'` works, but `template[i+1] == '{' and template[i+2] == '{'` is slightly faster and avoids slicing. I'll keep slicing for readability, it's fine.

   I'll wrap it in the requested format.
   No extra text, just the code block.
   I'll make sure imports are at the top.
   I'll ensure type hints are correct.
   I'll double check the `KeyError` vs