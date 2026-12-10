Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions for parsing and evaluating 5-field cron expressions using `datetime.datetime` objects. The functions are `matches(expr, when)` and `next_run(expr, after)`. The solution must use only the standard library, handle all the specified cron syntax rules, and raise `ValueError` for malformed expressions.

2.  **Deconstruct the Cron Syntax**:
   - 5 fields: minute (0-59), hour (0-23), day of month (1-31), month (1-12), day of week (0-7, 0/7=Sunday, 1=Monday, ..., 6=Saturday).
   - Fields are separated by whitespace.
   - Each field is a comma-separated list of items.
   - Each item can be:
     - `*`
     - `N` (number)
     - `A-B` (range, A <= B)
     - `*/S` or `A-B/S` (step, S >= 1)
   - Month and day-of-week fields support names (JAN-DEC, SUN-SAT), case-insensitive. Names can be used in ranges.
   - Day matching rule: If neither DOM nor DOW is exactly `*`, match if EITHER matches. If at least one is `*`, match if BOTH match. (Note: `*/2` is NOT exactly `*`).
   - Time matching: minute, hour, month must always match. Seconds/microseconds ignored.

3.  **Key Constraints & Rules**:
   - `matches(expr, when)`: Check if `when` matches. Ignore seconds/microseconds of `when`.
   - `next_run(expr, after)`: Find earliest datetime strictly after `after`, with seconds=0, microseconds=0. Raise `ValueError` if not found within 366 days.
   - Malformed expression raises `ValueError`.
   - Range A-B implies A <= B.
   - Step S >= 1.
   - Names only in month (1-12) and day-of-week (0-7) fields.
   - Unknown names or names in wrong fields raise ValueError.
   - Empty items, missing steps, steps after single values, A > B, etc., raise ValueError.

4.  **Parsing Logic**:
   - Split expression by whitespace into 5 fields.
   - For each field, determine its type (minute, hour, dom, month, dow).
   - Parse each field into a set of valid values for that field's range.
   - Validation rules:
     - Minute: 0-59
     - Hour: 0-23
     - DOM: 1-31
     - Month: 1-12
     - DOW: 0-7
     - Check for empty items, invalid names, A > B, S=0, S missing for step, step after single value, etc.
   - Name mapping:
     - Months: JAN=1, FEB=2, ..., DEC=12
     - DOW: SUN=0, MON=1, ..., SAT=6 (note: 0 and 7 are Sunday, but names usually map to 0-6. I'll map SUN to 0, and handle 7 explicitly if needed, but the spec says 0-7, 0&7 are Sunday. Names SUN..SAT map to 0-6 typically. I'll map SUN->0, MON->1, ..., SAT->6. If someone writes "7", it's valid. If they write "SUN", it's 0. I should probably map SUN to 0, but maybe also allow 7? The spec says "0 and 7 are both Sunday". I'll stick to mapping names to 0-6, and allow 0 and 7 as numbers. Actually, cron typically maps SUN to 0 or 7. I'll map SUN to 0, but maybe also allow 7? The spec says "0 and 7 are both Sunday". I'll just map SUN to 0 for simplicity, or maybe SUN to 0 and MON-SAT to 1-6. Wait, standard cron often uses 0 for Sunday. I'll map SUN to 0. If the spec says 0 and 7 are both Sunday, I'll allow 7 as a number, but names are just SUN..SAT. I'll map SUN->0, MON->1, ..., SAT->6. That should be fine.)
     - Actually, to be safe, I'll map SUN to 0, but maybe also allow 7? The spec says "0 and 7 are both Sunday". I'll just map names to 0-6. If someone passes "7", it's a number. That's fine.
     - Let's define name maps:
       `MONTH_NAMES = {'jan':1, 'feb':2, 'mar':3, 'apr':4, 'may':5, 'jun':6, 'jul':7, 'aug':8, 'sep':9, 'oct':10, 'nov':11, 'dec':12}`
       `DOW_NAMES = {'sun':0, 'mon':1, 'tue':2, 'wed':3, 'thu':4, 'fri':5, 'sat':6}`
     - Wait, what if someone writes "SUN-SAT"? That's 0-6. Fine.
     - What about "7"? It's a number, valid.
     - I'll stick to mapping SUN to 0. If the spec implies 7 is also Sunday, it's just a number. I won't map SUN to 7 unless specified. I'll map SUN to 0.

   - Parsing an item:
     - Check for step `/`. If present, split into base and step.
     - Validate step: must be integer >= 1.
     - If base is `*`, step is valid.
     - If base is `A-B`, validate A <= B, parse A and B (handle names), step applies from A to B inclusive.
     - If base is `N`, step is invalid (raises ValueError).
     - If base is `*`, values are range(start, end+1, step).
     - If base is `A-B`, values are range(A, B+1, step).
     - If base is `N`, values are {N}.
     - Collect all values for the field into a set.
     - Validate all values are within the field's allowed range.
     - Check if the field is exactly `*` (for the day matching rule).

   - Field types and ranges:
     - 0: minute, range 0-59
     - 1: hour, range 0-23
     - 2: dom, range 1-31
     - 3: month, range 1-12
     - 4: dow, range 0-7
     - Names only for 3 and 4.

   - Day matching logic:
     - `dom_exact_star = dom_set == {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31}` (i.e., all values)
     - `dow_exact_star = dow_set == {0,1,2,3,4,5,6,7}`
     - Actually, the spec says "exactly '*'". So if the original field string was `"*"`, it's exact star. If it's `"*/1"` or `"1-31"`, it's not.
     - I'll track a boolean `is_exact_star` for dom and dow during parsing.
     - Day matches if:
       - `(not dom_exact_star and not dow_exact_star)`: `dom_val in dom_set or dow_val in dow_set`
       - `else`: `dom_val in dom_set and dow_val in dow_set`

5.  **Implementation Details - Parsing**:
   Let's write a helper to parse a single field.
   ```python
   def parse_field(field_str, min_val, max_val, allow_names=False):
       # returns (set of values, is_exact_star)
       # but wait, we need to parse the whole expression first to get 5 fields.
       # Let's do it inline or as a nested function.
   ```
   Actually, I'll process the expression string step by step.
   Split by whitespace: `fields = expr.split()`
   Check `len(fields) == 5`.
   Define ranges and name maps for each field index.
   For each field:
     - Split by `,` into items.
     - Check for empty items (if any item is empty string after split, or if field is empty).
     - For each item:
       - Check for `/`. If present, split into `base` and `step_str`.
       - Validate `step_str` is digit, `step >= 1`.
       - If `base` is `*`:
         - `is_star = True`
         - values = range(min_val, max_val+1, step) if step else range(min_val, max_val+1)
       - If `base` contains `-`:
         - split into `a_str`, `b_str`
         - parse a, b (handle names if allow_names)
         - if a > b: raise ValueError
         - is_star = False
         - values = range(a, b+1, step) if step else [a] (wait, step is only valid for ranges or *, not single values)
         - Actually, step is only allowed for `*` or `A-B`. The spec says "*/S or A-B/S". So if base is single value and has `/`, raise ValueError.
       - If `base` is a single number/name:
         - parse it
         - is_star = False
         - if step exists: raise ValueError
         - values = [parsed_value]
     - Combine all values for this field into a set.
     - Check all values in range [min_val, max_val].
     - Track `is_exact_star` for dom and dow fields.

   Wait, the spec says: "A field like '*/2' is not exactly '*'." So `is_exact_star` is only true if the field string is exactly `"*"` (after trimming whitespace). I'll just check `field_str.strip() == "*"`.

   Let's refine parsing logic:
   ```python
   MONTH_NAMES = {'jan':1, 'feb':2, 'mar':3, 'apr':4, 'may':5, 'jun':6, 'jul':7, 'aug':8, 'sep':9, 'oct':10, 'nov':11, 'dec':12}
   DOW_NAMES = {'sun':0, 'mon':1, 'tue':2, 'wed':3, 'thu':4, 'fri':5, 'sat':6}

   def parse_value(val_str, allow_names, min_val, max_val):
       if allow_names and val_str.lower() in (MONTH_NAMES if min_val==1 else DOW_NAMES):
           return MONTH_NAMES.get(val_str.lower(), DOW_NAMES.get(val_str.lower()))
       try:
           v = int(val_str)
       except ValueError:
           raise ValueError(f"Invalid value: {val_str}")
       if v < min_val or v > max_val:
           raise ValueError(f"Value out of range: {v}")
       return v
   ```
   Wait, `MONTH_NAMES` and `DOW_NAMES` mapping: I'll make a single dict or handle per field.
   Actually, it's easier to pass a name map to the parser.

   Let's structure the parsing carefully:
   ```python
   def parse_field(field_str, field_idx):
       # field_idx: 0=min, 1=hr, 2=dom, 3=mon, 4=dow
       ranges = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
       name_maps = [None, None, None, MONTH_NAMES, DOW_NAMES]
       allow_names = field_idx >= 3

       min_v, max_v = ranges[field_idx]
       names = name_maps[field_idx]

       items = field_str.split(',')
       if not items or any(len(i) == 0 for i in items):
           raise ValueError("Empty item")

       values = set()
       is_exact_star = (field_str.strip() == "*")

       for item in items:
           item = item.strip()
           if not item:
               raise ValueError("Empty item")

           step = None
           if '/' in item:
               parts = item.split('/')
               if len(parts) != 2:
                   raise ValueError("Invalid step syntax")
               base, step_str = parts
               try:
                   step = int(step_str)
                   if step < 1:
                       raise ValueError("Step must be >= 1")
               except ValueError:
                   raise ValueError("Invalid step")
           else:
               base = item

           if base == '*':
               if step is None:
                   step = 1
               # range from min_v to max_v inclusive
               for v in range(min_v, max_v + 1, step):
                   values.add(v)
           elif '-' in base:
               if step is None:
                   raise ValueError("Step requires range or *")
               parts = base.split('-')
               if len(parts) != 2:
                   raise ValueError("Invalid range")
               a_str, b_str = parts
               a = parse_value(a_str, allow_names, min_v, max_v, names)
               b = parse_value(b_str, allow_names, min_v, max_v, names)
               if a > b:
                   raise ValueError("A > B in range")
               for v in range(a, b + 1, step):
                   values.add(v)
           else:
               # single value
               if step is not None:
                   raise ValueError("Step after single value")
               v = parse_value(base, allow_names, min_v, max_v, names)
               values.add(v)

       return values, is_exact_star
   ```
   Wait, `parse_value` needs to be defined or inline. I'll inline it or define it outside.
   Also, `MONTH_NAMES` and `DOW_NAMES` should be defined at module level.
   Let's check `parse_value` logic:
   ```python
   def parse_val(s, allow_names, min_v, max_v, names):
       if allow_names and names and s.lower() in names:
           return names[s.lower()]
       try:
           v = int(s)
       except ValueError:
           raise ValueError(f"Invalid token: {s}")
       if v < min_v or v > max_v:
           raise ValueError(f"Value out of range: {v}")
       return v
   ```
   This looks solid.

   One detail: "A field like '*/2' is not exactly '*'." -> `is_exact_star` is correctly handled.
   Another detail: "0 and 7 are both Sunday". My DOW range is 0-7. `DOW_NAMES` maps SUN to 0. That's fine. If someone writes 7, it's in range.
   What about "MON-FRI"? Names are case-insensitive. Handled.
   What about "JAN-DEC"? Handled.
   What about "SUN"? Maps to 0.
   What about "7"? Maps to 7.
   All good.

   Let's assemble the field parsing in `matches` or as a helper. I'll make a class or just parse in both functions. Actually, parsing once is better. I'll parse the expression into a structure:
   ```python
   parsed = []
   fields = expr.split()
   if len(fields) != 5:
       raise ValueError("Not 5 fields")
   for i, f in enumerate(fields):
       vals, is_star = parse_field(f, i)
       parsed.append((vals, is_star))
   ```
   Then `matches` uses this.
   `next_run` also uses this, but needs to iterate through dates.

   Wait, `next_run` needs to find the earliest datetime strictly after `after`.
   Strategy for `next_run`:
   - Start from `after.replace(second=0, microsecond=0) + timedelta(minutes=1)`? Or just iterate minute by minute? That could be slow if 366 days away. 366 * 24 * 60 = ~528k iterations. That's fine in Python. But we can optimize.
   - Better: Iterate month, then day, then hour, then minute.
   - Or just use a while loop with `timedelta(minutes=1)`. 528k is trivial for Python (<0.1s). I'll stick to simple iteration for robustness, or optimize slightly if needed. Actually, 528k iterations is fine. But let's think: `after` can be any datetime. We need to check strictly > `after`.
   - I'll increment by 1 minute at a time. To be safe and fast, I'll use a loop:
     ```python
     current = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
     end = after + timedelta(days=366)
     while current <= end:
         if matches(parsed, current):
             return current
         current += timedelta(minutes=1)
     raise ValueError("No match within 366 days")
     ```
   - Wait, `matches` checks month, day, hour, minute. Iterating minute by minute is O(1) per minute. 528k checks is fine.
   - But `matches` does set lookups, which is fast.
   - I'll optimize `next_run` slightly: jump to next valid month, then next valid day, etc., but that's complex. Given the constraint "at most 366 days", minute-by-minute is acceptable. I'll stick with it for simplicity and correctness, unless performance is critical (not stated). Actually, 366 days * 1440 min/day = 527,040 iterations. Each iteration does 4 set lookups. Python handles ~10^7 ops/sec. This is ~2M ops. Totally fine.

   Let's refine `matches`:
   ```python
   def matches(parsed, when):
       m = when.minute
       h = when.hour
       dom = when.day
       mon = when.month
       # weekday in Python: Monday=0 ... Sunday=6. Cron: Sunday=0, Monday=1 ... Saturday=6.
       # Python's weekday(): Monday is 0. Cron DOW: Monday is 1.
       # So cron_dow = (when.weekday() + 1) % 7
       dow_cron = (when.weekday() + 1) % 7
       # But cron allows 0 and 7 for Sunday.
       # So if dow_cron == 0, it's Sunday. We should check both 0 and 7.
       dow_vals = parsed[4][0]
       if dow_cron in dow_vals or 7 in dow_vals:
           dow_match = True
       else:
           dow_match = False

       dom_vals, dom_star = parsed[2]
       dow_vals, dow_star = parsed[4]

       dom_match = dom in dom_vals
       mon_match = mon in parsed[3][0]
       h_match = h in parsed[1][0]
       m_match = m in parsed[0][0]

       if not (m_match and h_match and mon_match):
           return False

       # Day rule
       if not dom_star and not dow_star:
           return dom_match or dow_match
       else:
           return dom_match and dow_match
   ```
   Wait, `dow_match` logic: `dow_vals` contains the parsed set. If it contains `0` or `7`, Sunday matches. `dow_cron` is 0 for Sunday. So checking `dow_cron in dow_vals` covers Sunday if 0 is in set. If 7 is in set, we should also check `7 in dow_vals`. But `dow_cron` is always 0-6. So `dow_match = (dow_cron in dow_vals) or (7 in dow_vals)`. That's correct.
   Actually, simpler: `dow_match = dow_cron in dow_vals or 7 in dow_vals`. Yes.

   Let's double check the day rule: "If neither the day-of-month field nor the day-of-week field is exactly '*', the day matches when EITHER of them matches; otherwise (at least one of them is exactly "*") the day matches when both match."
   My logic: `if not dom_star and not dow_star: return dom_match or dow_match` else `return dom_match and dow_match`. Correct.

   One edge case: `dom_star` and `dow_star` are booleans from parsing.
   What if `dom_vals` covers all days but wasn't written as `*`? The spec says "exactly '*'". So `is_exact_star` tracks the literal string. Correct.

   Now, `next_run`:
   ```python
   def next_run(expr, after):
       parsed = parse_expression(expr)
       current = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
       limit = after + timedelta(days=366)
       while current <= limit:
           if matches(parsed, current):
               return current
           current += timedelta(minutes=1)
       raise ValueError("No match within 366 days")
   ```
   Wait, `parse_expression` needs to be defined. I'll put parsing logic inside or as a helper.
   Also, `matches` and `next_run` should be standalone functions as requested. I'll define a helper `_parse_expr` or just inline it.

   Let's structure the code properly.
   I'll define `MONTH_NAMES` and `DOW_NAMES` at module level.
   I'll create a `_parse` function that returns the parsed structure.
   Then `matches` and `next_run` use it.

   Check constraints:
   - "Month names JAN..DEC and day names SUN..SAT (case-insensitive) may be used instead of numbers in those two fields only, also as range ends ("MON-FRI")."
   - "A field is a comma-separated list of items; an item is one of: *, N, A-B, */S or A-B/S"
   - "S >= 1"
   - "Both functions raise ValueError for a malformed expression: not 5 fields, an empty item, a value outside the field's range, A > B, a step of 0 or a missing step, a step after a single value ("5/10"), a name in the wrong field or an unknown name, or any other text."

   Let's carefully handle "any other text". This means if parsing fails at any point, raise ValueError.
   My `parse_val` raises ValueError on invalid tokens.
   What about "missing step"? The spec says "a step of 0 or a missing step". I think it means if `/` is present but step is empty, or step is 0. I'll handle that.
   What about "a step after a single value"? Handled.
   What about "A > B"? Handled.
   What about "empty item"? Handled.
   What about "not 5 fields"? Handled.
   What about "name in wrong field"? Handled by `allow_names` flag.
   What about "unknown name"? Handled by `s.lower() in names` check.

   One detail: `*/S` or `A-B/S`. What if `S` is not a number? "step of 0 or a missing step" implies step must be a positive integer. I'll enforce `step_str.isdigit()` or `int(step_str)` with range check.

   Let's refine `parse_field` to be robust:
   ```python
   def _parse_field(field_str, idx):
       ranges = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
       name_maps = [None, None, None, MONTH_NAMES, DOW_NAMES]
       min_v, max_v = ranges[idx]
       names = name_maps[idx]
       allow_names = idx >= 3

       items = field_str.split(',')
       if not items or any(i.strip() == '' for i in items):
           raise ValueError("Empty item")

       values = set()
       is_exact_star = (field_str.strip() == "*")

       for item in items:
           item = item.strip()
           if not item:
               raise ValueError("Empty item")

           step = None
           if '/' in item:
               parts = item.split('/')
               if len(parts) != 2 or not parts[1]:
                   raise ValueError("Missing step")
               try:
                   step = int(parts[1])
                   if step < 1:
                       raise ValueError("Step must be >= 1")
               except ValueError:
                   raise ValueError("Invalid step")
               base = parts[0]
           else:
               base = item

           if base == '*':
               step = step or 1
               for v in range(min_v, max_v + 1, step):
                   values.add(v)
           elif '-' in base:
               if step is None:
                   raise ValueError("Step required for range")
               parts = base.split('-')
               if len(parts) != 2:
                   raise ValueError("Invalid range")
               a_str, b_str = parts
               a = _parse_val(a_str, allow_names, min_v, max_v, names)
               b = _parse_val(b_str, allow_names, min_v, max_v, names)
               if a > b:
                   raise ValueError("A > B")
               for v in range(a, b + 1, step):
                   values.add(v)
           else:
               if step is not None:
                   raise ValueError("Step after single value")
               v = _parse_val(base, allow_names, min_v, max_v, names)
               values.add(v)

       return values, is_exact_star
   ```
   `_parse_val`:
   ```python
   def _parse_val(s, allow_names, min_v, max_v, names):
       if allow_names and names and s.lower() in names:
           return names[s.lower()]
       try:
           v = int(s)
       except ValueError:
           raise ValueError(f"Invalid token: {s}")
       if v < min_v or v > max_v:
           raise ValueError(f"Value out of range: {v}")
       return v
   ```
   Wait, `MONTH_NAMES` and `DOW_NAMES` should be defined. I'll define them as dicts.
   Also, `s.lower() in names` works.
   One thing: `names` could be `None` for minute/hour/dom. `allow_names` is false, so it skips name lookup. Correct.

   Let's test mentally:
   expr: "30 4 1,15 * FRI"
   fields: ["30", "4", "1,15", "*", "FRI"]
   idx 0: "30" -> {30}, star=False
   idx 1: "4" -> {4}, star=False
   idx 2: "1,15" -> {1,15}, star=False
   idx 3: "*" -> {1..12}, star=True
   idx 4: "FRI" -> {5}, star=False
   dom_star=False, dow_star=False -> OR rule. Correct.
   matches 04:30 on 1st -> dom=1 in {1,15} -> True. dow=5 (Friday) in {5} -> True. OR -> True.
   matches 04:30 on Friday -> dom=1 not in {1,15} -> False. dow=5 in {5} -> True. OR -> True.
   Correct.

   Another case: "0 0 1 1 *"
   dom_star=False, dow_star=True -> AND rule. So only Jan 1st matches, regardless of day of week. Correct.

   Another case: "0 0 * * *"
   dom_star=True, dow_star=True -> AND rule. Matches every day. Correct.

   Edge case: "*/2" in dom. `is_exact_star` is False. Correct.

   What about "SUN"? Maps to 0. DOW range 0-7. 0 is valid.
   What about "7"? Maps to 7. Valid.
   What about "MON-SAT"? Maps to 1-6. Valid.
   What about "JAN-DEC"? Maps to 1-12. Valid.
   What about "DEC-JAN"? A > B -> raises ValueError. Correct.

   One detail: "a step of 0 or a missing step". My code checks `step < 1` and `not parts[1]`. Correct.
   "a step after a single value ("5/10")". My code checks `if step is not None` in else branch. Correct.
   "any other text". If `int(s)` fails, raises ValueError. Correct.

   Now, `next_run`:
   I'll use `timedelta` from `datetime`.
   ```python
   from datetime import datetime, timedelta

   def next_run(expr, after):
       parsed = _parse_expr(expr)
       current = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
       limit = after + timedelta(days=366)
       while current <= limit:
           if _matches(parsed, current):
               return current
           current += timedelta(minutes=1)
       raise ValueError("No match within 366 days")
   ```
   Wait, `_matches` uses `parsed`. I'll pass it.
   Actually, I'll combine parsing into a single structure or just parse inside `matches` and `next_run`. But parsing twice is fine, or I can make a helper `_compile(expr)` that returns the parsed structure, and both functions call it. The prompt says "Write two Python functions", so I can define helper functions internally or externally. I'll keep them external but private.

   Let's check performance: 366 days * 1440 min = 527,040 iterations. Each iteration does dict/set lookups. Very fast.
   One optimization: `current.replace(minute=0, second=0, microsecond=0)` when hour changes? Not necessary. The loop is simple and correct.

   Wait, `next_run` says "strictly later than `after`, with second and microsecond 0".
   My code: `current = after.replace(second=0, microsecond=0) + timedelta(minutes=1)`. This ensures second/microsecond are 0, and strictly later.
   What if `after` is `2023-01-01 00:00:00.000000`? `current` becomes `2023-01-01 00:01:00`. Correct.
   What if `after` is `2023-01-01 00:00:00.500000`? `replace` sets to `00:00:00.000000`. Then `+1 min` -> `00:01:00`. Correct.
   What if `after` is `2023-01-01 00:00:59.999999`? `replace` -> `00:00:00`. `+1 min` -> `00:01:00`. Correct.
   So `replace(second=0, microsecond=0)` is safe.

   One thing: `timedelta(days=366)` might cross year boundaries, but `datetime` handles that automatically.
   The loop condition `current <= limit` is correct.

   Let's assemble everything carefully.
   I'll define constants and helpers at module level.
   I'll make sure `ValueError` is raised for all malformed cases.
   I'll ensure `matches` and `next_run` have the exact signatures requested.

   Check: "Month names JAN..DEC and day names SUN..SAT (case-insensitive) may be used instead of numbers in those two fields only, also as range ends ("MON-FRI")."
   My code handles this.
   Check: "A field is a comma-separated list of items; an item is one of: *, N, A-B, */S or A-B/S"
   My code handles this.
   Check: "S >= 1"
   Handled.
   Check: "Day rule: minute, hour and month must match. If neither the day-of-month field nor the day-of-week field is exactly "*", the day matches when EITHER of them matches; otherwise (at least one of them is exactly "*") the day matches when both match."
   Handled.
   Check: "Both functions raise ValueError for a malformed expression..."
   Handled.

   One subtle point: `DOW_NAMES` maps SUN to 0. But cron allows 0 and 7 for Sunday. If someone writes "SUN", it becomes 0. If they write "7", it's 7. That's fine.
   What about "SUN-SAT"? Maps to 0-6. Fine.
   What about "MON-FRI"? Maps to 1-5. Fine.
   What about "SAT-SUN"? A > B -> raises ValueError. Correct. (Cron doesn't allow wrapping ranges like that usually, and spec says A <= B).

   Another subtle point: `MONTH_NAMES` and `DOW_NAMES` should be case-insensitive. I use `.lower()`. Correct.
   What about "JAN-DEC"? `parts[0].lower()` and `parts[1].lower()`. Correct.

   Let's write out the full code.
   I'll structure it cleanly.

   ```python
   from datetime import datetime, timedelta

   MONTH_NAMES = {
       'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
       'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
   }
   DOW_NAMES = {
       'sun': 0, 'mon': 1, 'tue': 2, 'wed': 3, 'thu': 4, 'fri': 5, 'sat': 6
   }

   def _parse_val(s, allow_names, min_v, max_v, names):
       if allow_names and names and s.lower() in names:
           return names[s.lower()]
       try:
           v = int(s)
       except ValueError:
           raise ValueError(f"Invalid token: {s}")
       if v < min_v or v > max_v:
           raise ValueError(f"Value out of range: {v}")
       return v

   def _parse_field(field_str, idx):
       ranges = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
       name_maps = [None, None, None, MONTH_NAMES, DOW_NAMES]
       min_v, max_v = ranges[idx]
       names = name_maps[idx]
       allow_names = idx >= 3

       items = field_str.split(',')
       if not items or any(i.strip() == '' for i in items):
           raise ValueError("Empty item")

       values = set()
       is_exact_star = (field_str.strip() == "*")

       for item in items:
           item = item.strip()
           if not item:
               raise ValueError("Empty item")

           step = None
           if '/' in item:
               parts = item.split('/')
               if len(parts) != 2 or