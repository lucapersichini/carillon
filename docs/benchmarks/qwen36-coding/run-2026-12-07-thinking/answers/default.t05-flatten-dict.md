Here's a thinking process:

1.  **Understand the Goal**: The user wants two Python functions: `flatten(nested: dict) -> dict` and `unflatten(flat: dict) -> dict`. They should convert between nested dictionaries and flat dictionaries with dotted keys. The solution must use only the standard library, be self-contained in one code block, and not include examples/tests or I/O.

2.  **Analyze `flatten`**:
   - Input: `nested: dict`
   - Output: `dict` with dotted keys
   - Rules:
     - Recursively flatten non-empty dicts.
     - Join keys with ".".
     - Keep other values (empty dict, list, None, etc.) as-is under their dotted key.
     - Example: `flatten({"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}}) == {"a.b": 1, "a.c.d": 2, "e": [3], "f": {}}`
     - Validation: Raises `ValueError` if any key at any depth is not a `str`, is empty, or contains ".".
     - Does not modify the input.

   Implementation details for `flatten`:
   - Need a recursive helper or iterative approach.
   - Check key validity at each level.
   - Key validation: must be `str`, not `""`, not contain `"."`.
   - If value is a dict and non-empty, recurse.
   - If value is not a dict or is empty, keep it.
   - Build result dict.
   - Let's draft the recursive function:
     ```python
     def flatten(nested, prefix=""):
         result = {}
         for key, value in nested.items():
             if not isinstance(key, str) or key == "" or "." in key:
                 raise ValueError(f"Invalid key: {key}")
             new_key = f"{prefix}.{key}" if prefix else key
             if isinstance(value, dict) and value:
                 result.update(flatten(value, new_key))
             else:
                 result[new_key] = value
         return result
     ```
   - Wait, the validation says "any key at any depth is not a str, is the empty string, or contains '.'". So I need to check keys at every level. The draft does that.
   - Does it handle empty dicts correctly? Yes, `if isinstance(value, dict) and value:` handles it. Empty dicts are kept as-is.
   - Does it modify input? No, it creates a new dict.
   - One detail: `isinstance(value, dict)` might match subclasses. That's fine.
   - Let's test mentally: `flatten({"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}})`
     - prefix=""
     - key="a", value={"b":1, "c":{"d":2}} -> dict & non-empty -> recurse with prefix="a"
       - key="b", value=1 -> new_key="a.b", result["a.b"]=1
       - key="c", value={"d":2} -> recurse with prefix="a.c"
         - key="d", value=2 -> new_key="a.c.d", result["a.c.d"]=2
     - key="e", value=[3] -> new_key="e", result["e"]=[3]
     - key="f", value={} -> new_key="f", result["f"]={}
     - Returns `{"a.b": 1, "a.c.d": 2, "e": [3], "f": {}}` -> Matches example.
   - Validation check: `flatten({"a.b": 1})` -> key="a.b", contains ".", raises ValueError. Correct.
   - `flatten({"": 1})` -> key="", raises ValueError. Correct.
   - `flatten({1: 1})` -> key=1, not str, raises ValueError. Correct.
   - Looks solid.

3.  **Analyze `unflatten`**:
   - Input: `flat: dict`
   - Output: `dict`
   - Rules:
     - Split keys on ".".
     - Store values at that path, creating nested dicts as needed.
     - Values are stored as-is (dict values are not merged).
     - Example: `unflatten({"a.b": 1, "a.c.d": 2, "e": 3}) == {"a": {"b": 1, "c": {"d": 2}}, "e": 3}`
     - Validation:
       - Key must be `str`.
       - No empty parts (e.g., `""`, `"a..b"`, `".a"`, `"a."`).
       - No conflicts: parts of one key are first parts of another. Examples: `{"a": 1, "a.b": 2}` raises, `{"a.b": 2, "a": 1}` raises, `{"a": {}, "a.b": 2}` raises.
       - `{"a": 1, "ab.c": 2}` is fine.
     - Does not modify input.

   Implementation details for `unflatten`:
   - Need to validate keys first or during processing.
   - Split key by ".". Check for empty strings in parts.
   - Check for conflicts: This is the tricky part. "two keys conflict, that is, the parts of one key are the first parts of the other". This means if we have keys `["a"]` and `["a", "b"]`, they conflict. Also `{"a": {}, "a.b": 2}` conflicts because `a` is a prefix of `a.b`.
   - How to detect conflicts efficiently?
     - We can collect all keys, split them into tuples of parts.
     - For each pair of keys, check if one is a prefix of the other.
     - Since dicts can be large, O(N^2) might be slow, but for typical use it's fine. Alternatively, we can sort keys and check adjacent ones, or use a trie/prefix tree approach.
     - Actually, we can just iterate through the flat dict, split keys, and check for conflicts during insertion. Or validate all keys first.
     - Let's think about validation: "if two keys conflict, that is, the parts of one key are the first parts of the other". This means if key1 parts are a prefix of key2 parts, it's a conflict.
     - We can check this by sorting the keys or just comparing all pairs. Given it's a coding problem, O(N^2) is probably acceptable, but we can do better: sort the keys lexicographically. If key A is a prefix of key B, then A will come immediately before B or nearby in sorted order? Not necessarily. Example: `["a", "b"]` and `["a", "b", "c"]` -> sorted: `"a.b"`, `"a.b.c"`. Yes, prefix comes before. What about `["a"]` and `["a.b"]`? Sorted: `"a"`, `"a.b"`. Yes.
     - Actually, string sorting works: if `k1` is a prefix of `k2`, then `k1 < k2` lexicographically, and they will be adjacent or close? Not strictly adjacent if there are other keys like `"a.c"`. But we can just check each key against all others, or use a set of prefixes.
     - Simpler: collect all keys, split into parts. For each key, generate all its prefixes. If any prefix is also a key in the input dict, raise ValueError.
     - Example: `{"a": 1, "a.b": 2}` -> prefixes of `"a.b"` are `["a.b", "a"]`. `"a"` is in keys. Conflict.
     - Example: `{"a": {}, "a.b": 2}` -> same.
     - Example: `{"a": 1, "ab.c": 2}` -> prefixes of `"ab.c"` are `"ab.c"`, `"ab"`. Neither is `"a"`. No conflict.
     - This prefix check is O(N * L) where L is max key length, which is efficient.
     - Let's implement validation:
       ```python
       keys = list(flat.keys())
       for key in keys:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           # Check prefixes
           for i in range(1, len(parts)):
               prefix = ".".join(parts[:i])
               if prefix in flat:
                   raise ValueError(f"Key conflict: {prefix} is a prefix of {key}")
       ```
     - Wait, what about `{"a.b": 2, "a": 1}`? The loop will check `"a.b"`, find prefix `"a"`, which is in `flat`. Raises. Correct.
     - What about `{"a": 1, "a.b": 2}`? Checks `"a.b"`, finds `"a"`. Raises. Correct.
     - What about `{"a": {}, "a.b": 2}`? Same. Correct.
     - Is there any case where this fails? If `flat` has `{"a.b.c": 1, "a.b": 2}`, checking `"a.b.c"` finds prefix `"a.b"`, raises. Correct.
     - This validation covers all conflict cases described.
     - Now, building the nested dict:
       ```python
       result = {}
       for key, value in flat.items():
           parts = key.split(".")
           current = result
           for part in parts[:-1]:
               if part not in current:
                   current[part] = {}
               current = current[part]
           current[parts[-1]] = value
       return result
       ```
     - Wait, does this handle the case where a value in the flat dict is already a dict? The problem says "Values are stored as they are (a dict value is not merged with anything)". So if `flat = {"a.b": {"x": 1}}`, it should become `{"a": {"b": {"x": 1}}}`. My code does that because it just assigns `current[parts[-1]] = value`. It doesn't try to merge.
     - But what if `flat = {"a": 1, "a.b": 2}`? We already raised ValueError, so we don't need to handle it.
     - What if `flat = {"a": {"b": 1}}`? It's a flat dict with a dict value. `unflatten` should return `{"a": {"b": 1}}`. My code: parts=["a"], current=result, current["a"] = {"b": 1}. Returns `{"a": {"b": 1}}`. Correct.
     - One edge case: `unflatten({})` -> returns `{}`. Correct.
     - Does it modify input? No.
     - Let's double check the conflict validation. The problem says: "if two keys conflict, that is, the parts of one key are the first parts of the other". This exactly matches the prefix check.
     - Wait, what about `{"a.b": 1, "a.b.c": 2}`? Prefix of `"a.b.c"` is `"a.b"`, which is in keys. Raises. Correct.
     - What about `{"a": 1, "a": 2}`? Dict keys are unique, so this can't happen in input.
     - The validation seems solid.

   Let's refine `unflatten`:
   ```python
   def unflatten(flat):
       # Validate keys
       for key in flat:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           # Check for prefix conflicts
           for i in range(1, len(parts)):
               if ".".join(parts[:i]) in flat:
                   raise ValueError("Key conflict")
       # Build nested dict
       result = {}
       for key, value in flat.items():
           parts = key.split(".")
           current = result
           for part in parts[:-1]:
               if part not in current:
                   current[part] = {}
               current = current[part]
           current[parts[-1]] = value
       return result
   ```
   Wait, is there any case where `parts[:-1]` is empty? If key is `"a"`, `parts[:-1]` is `[]`, loop doesn't run, `current["a"] = value`. Correct.
   What about `unflatten({"a.b": 1, "a.c": 2})`?
   - Validate: `"a.b"` -> parts `["a", "b"]`, prefix `"a"` not in flat. OK.
   - `"a.c"` -> parts `["a", "c"]`, prefix `"a"` not in flat. OK.
   - Build:
     - `"a.b"`: current=result, part="a", result["a"]={}, current=result["a"], current["b"]=1
     - `"a.c"`: current=result, part="a", result["a"] exists, current=result["a"], current["c"]=2
   - Returns `{"a": {"b": 1, "c": 2}}`. Correct.

   One subtle point: The problem says "Values are stored as they are (a dict value is not merged with anything)". This implies that if the flat dict has a dict value, it stays a dict. My code does that.
   Also, what if `flat` contains a key like `"a"` and another key like `"a.b"`? We already raise ValueError. So we don't need to worry about overwriting.
   What if `flat` contains `{"a": 1, "a": 2}`? Impossible in Python dicts.
   What if `flat` contains `{"a.b": 1, "a.b": 2}`? Impossible.

   Let's check the validation condition again: "if two keys conflict, that is, the parts of one key are the first parts of the other". This is exactly prefix matching.
   Is there any case where `parts[:i]` join is in `flat` but it's not a conflict? No, because if `prefix` is in `flat`, it means there's a key that ends exactly at that prefix, while the current key continues deeper. That's a conflict.

   One thing: `unflatten` should not modify `flat`. My code creates `result` and builds into it. It doesn't touch `flat`. Good.
   `flatten` should not modify `nested`. My code creates `result` and builds into it. Good.

   Let's consider edge cases for `flatten`:
   - `flatten({"a": {"b": {}}})` -> `{"a.b": {}}`? Wait, the rule says: "a value that is a non-empty dict is flattened recursively, its keys joined to the parent key with "."; every other value (including an empty dict, a list, None) is kept as it is under its dotted key".
   - So `{"a": {"b": {}}}` -> `a` has value `{"b": {}}` (non-empty dict) -> recurse with prefix `"a"`.
     - `b` has value `{}` (empty dict) -> keep as is under `"a.b"`.
     - Result: `{"a.b": {}}`. Correct.
   - What about `flatten({"a": {}})` -> `{"a": {}}`. Correct.
   - What about `flatten({"a": 1, "a.b": 2})`? `flatten` doesn't check for conflicts, only key format. The problem doesn't say `flatten` should check for conflicts, only key format. So it's fine.

   Let's verify `flatten` key validation again: "raises ValueError if any key at any depth is not a str, is the empty string, or contains '.'."
   My code:
   ```python
   if not isinstance(key, str) or key == "" or "." in key:
       raise ValueError(...)
   ```
   This covers it.

   One detail: `isinstance(key, str)` is correct. What about `bytes` or other types? The problem says "not a str", so `isinstance(key, str)` is fine.
   Should I check `isinstance(value, dict)` carefully? Yes, `isinstance(value, dict)` is standard.
   What about `collections.OrderedDict` or `defaultdict`? They are subclasses of `dict`, so `isinstance(value, dict)` returns True. That's usually desired. If they want strictly `dict`, they'd say `type(value) is dict`. I'll stick with `isinstance`.

   Let's write out the full code carefully.

   ```python
   def flatten(nested: dict) -> dict:
       result = {}
       def _flatten(current_nested, prefix=""):
           for key, value in current_nested.items():
               if not isinstance(key, str) or key == "" or "." in key:
                   raise ValueError(f"Invalid key: {key}")
               new_key = f"{prefix}.{key}" if prefix else key
               if isinstance(value, dict) and value:
                   result.update(_flatten(value, new_key))
               else:
                   result[new_key] = value
       _flatten(nested)
       return result

   def unflatten(flat: dict) -> dict:
       # Validate keys
       for key in flat:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           # Check for prefix conflicts
           for i in range(1, len(parts)):
               if ".".join(parts[:i]) in flat:
                   raise ValueError("Key conflict")
       # Build nested dict
       result = {}
       for key, value in flat.items():
           parts = key.split(".")
           current = result
           for part in parts[:-1]:
               if part not in current:
                   current[part] = {}
               current = current[part]
           current[parts[-1]] = value
       return result
   ```

   Wait, let's double check the `unflatten` conflict validation.
   Example: `{"a": 1, "a.b": 2}`
   - key="a", parts=["a"], loop `range(1, 1)` is empty. No check.
   - key="a.b", parts=["a", "b"], i=1, prefix="a". `"a" in flat` -> True. Raises. Correct.
   Example: `{"a.b": 2, "a": 1}`
   - key="a.b", parts=["a", "b"], i=1, prefix="a". `"a" in flat` -> True. Raises. Correct.
   Example: `{"a": {}, "a.b": 2}`
   - Same as above. Raises. Correct.
   Example: `{"a": 1, "ab.c": 2}`
   - key="a", parts=["a"], no check.
   - key="ab.c", parts=["ab", "c"], i=1, prefix="ab". `"ab" in flat` -> False. No raise. Correct.
   Example: `{"a.b.c": 1, "a.b": 2}`
   - key="a.b.c", parts=["a", "b", "c"], i=1 -> "a" not in flat. i=2 -> "a.b" in flat -> True. Raises. Correct.
   Example: `{"a.b": 2, "a.b.c": 1}`
   - key="a.b", parts=["a", "b"], i=1 -> "a" not in flat.
   - key="a.b.c", parts=["a", "b", "c"], i=1 -> "a" not in flat. i=2 -> "a.b" in flat -> True. Raises. Correct.

   All conflict cases are covered.

   One minor thing: `unflatten` validation order. The problem says "unflatten raises ValueError if a key is not a str, if a key has an empty part..., or if two keys conflict". The order doesn't strictly matter, but I'll keep it as is.
   Should I check `isinstance(key, str)` before splitting? Yes, I did.
   What about `flat` being empty? Loop doesn't run, returns `{}`. Correct.

   Let's consider `flatten` again.
   `flatten({"a": {"b": 1, "c": {"d": 2}}, "e": [3], "f": {}})`
   My code:
   `_flatten({"a": ..., "e": ..., "f": ...}, "")`
   - key="a", value={"b":1, "c":{"d":2}} -> dict & non-empty -> `_flatten({"b":1, "c":{"d":2}}, "a")`
     - key="b", value=1 -> new_key="a.b", result["a.b"]=1
     - key="c", value={"d":2} -> `_flatten({"d":2}, "a.c")`
       - key="d", value=2 -> new_key="a.c.d", result["a.c.d"]=2
   - key="e", value=[3] -> new_key="e", result["e"]=[3]
   - key="f", value={} -> new_key="f", result["f"]={}
   Returns `{"a.b": 1, "a.c.d": 2, "e": [3], "f": {}}`. Matches example.

   One detail: `isinstance(value, dict) and value` correctly handles empty dicts.
   What about `collections.UserDict`? It's a dict subclass. `isinstance` works.
   What about `flatten({"a": 1})`? Returns `{"a": 1}`. Correct.
   What about `flatten({"a.b": 1})`? Raises ValueError. Correct.

   Is there any case where `flatten` should raise ValueError for values? The problem says "raises ValueError if any key at any depth is not a str, is the empty string, or contains '.'." It doesn't mention values. So values can be anything.

   One thing: `unflatten` might receive a dict where a key is a prefix of another, but the prefix key's value is a dict that already contains the suffix? The problem says "Values are stored as they are (a dict value is not merged with anything)". And it explicitly says `{"a": {}, "a.b": 2}` raises. So we don't need to handle merging. The validation catches it.

   Wait, what about `unflatten({"a.b": 1, "a": {"b": 2}})`? This is invalid because `"a"` is a prefix of `"a.b"`. It will raise. Correct.
   What about `unflatten({"a": 1, "a": 2})`? Impossible in Python.

   Let's check if `unflatten` needs to handle the case where `flat` has a key that is a prefix of another, but the prefix key's value is not a dict? The problem says `{"a": 1, "a.b": 2}` raises. So yes, any prefix conflict raises.

   One potential issue: `unflatten` validation checks `if ".".join(parts[:i]) in flat:`. This is O(N * L) where L is number of parts. For large dicts, it's fine.
   Could there be a case where `parts[:i]` join is in `flat` but it's not a conflict? No, because `flat` keys are unique. If a prefix exists in `flat`, it's a conflict.

   Let's consider performance: `flat` could have many keys. The validation loop is fine.
   One edge case: `unflatten({"a.b": 1, "a.b.c": 2})` -> raises. Correct.
   What about `unflatten({"a": 1, "a.b": 2, "a.b.c": 3})`?
   - `"a.b"` checks prefix `"a"` -> in flat -> raises. Correct.

   All good.

   Let's write out the complete solution carefully.
   I'll make sure type hints are included as requested.
   I'll avoid any extra prints or tests.
   I'll ensure standard library only.
   I'll double-check the exact wording: "Neither function modifies its argument." -> My functions create new dicts, so they don't modify arguments.
   "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time."

   Code structure:
   ```python
   def flatten(nested: dict) -> dict:
       result = {}
       def _flatten(current, prefix=""):
           for key, value in current.items():
               if not isinstance(key, str) or key == "" or "." in key:
                   raise ValueError(f"Invalid key: {key}")
               new_key = f"{prefix}.{key}" if prefix else key
               if isinstance(value, dict) and value:
                   result.update(_flatten(value, new_key))
               else:
                   result[new_key] = value
       _flatten(nested)
       return result

   def unflatten(flat: dict) -> dict:
       for key in flat:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           for i in range(1, len(parts)):
               if ".".join(parts[:i]) in flat:
                   raise ValueError("Key conflict")
       result = {}
       for key, value in flat.items():
           parts = key.split(".")
           current = result
           for part in parts[:-1]:
               if part not in current:
                   current[part] = {}
               current = current[part]
           current[parts[-1]] = value
       return result
   ```

   Wait, should `unflatten` raise ValueError for non-string keys before checking empty parts? Yes, I did.
   Should it raise for empty parts before checking conflicts? Yes.
   The order of checks doesn't strictly matter as long as all are checked.
   One minor point: `isinstance(key, str)` might be too strict if they pass `bytes`? The problem says "if a key is not a str", so `isinstance(key, str)` is correct.
   What about `unflatten({"a.b": 1, "a.b": 2})`? Dict keys are unique, so impossible.
   What about `unflatten({"a": 1, "a.b": 2})`? Raises. Correct.
   What about `unflatten({"a.b": 2, "a": 1})`? Raises. Correct.
   What about `unflatten({"a": {}, "a.b": 2})`? Raises. Correct.
   What about `unflatten({"a": 1, "ab.c": 2})`? Fine. Correct.

   One thing: `unflatten` validation uses `in flat`, which is O(1) average. The loop runs for each key, checking up to `len(parts)-1` prefixes. Total complexity O(N * L) where L is max key depth. This is efficient.

   Let's test `flatten` with a tricky case: `flatten({"a": {"b": {"c": {}}}})`
   - `a` -> recurse
   - `b` -> recurse
   - `c` -> value `{}` -> `result["a.b.c"] = {}`
   Returns `{"a.b.c": {}}`. Correct.

   What about `flatten({"a": {"b": 1, "b": 2}})`? Impossible in Python.

   One detail: `isinstance(value, dict) and value` correctly identifies non-empty dicts.
   Should I use `type(value) is dict`? The problem says "a value that is a non-empty dict". Usually `isinstance` is preferred. I'll stick with `isinstance`.

   Let's consider if `unflatten` should handle the case where `flat` has a key that is a prefix of another, but the prefix key's value is already a dict containing the rest? The problem explicitly says `{"a": {}, "a.b": 2}` raises, so we don't need to handle merging. The validation catches it.

   One potential issue: `unflatten` might receive a dict where a key is a prefix of another, but the prefix key's value is a dict that already has the suffix as a key? e.g., `{"a": {"b": 1}, "a.b": 2}`. This would raise because `"a"` is a prefix of `"a.b"`. The problem says `{"a": {}, "a.b": 2}` raises, so it's consistent.

   All looks solid.

   Final check of the code:
   ```python
   def flatten(nested: dict) -> dict:
       result = {}
       def _flatten(current, prefix=""):
           for key, value in current.items():
               if not isinstance(key, str) or key == "" or "." in key:
                   raise ValueError(f"Invalid key: {key}")
               new_key = f"{prefix}.{key}" if prefix else key
               if isinstance(value, dict) and value:
                   result.update(_flatten(value, new_key))
               else:
                   result[new_key] = value
       _flatten(nested)
       return result

   def unflatten(flat: dict) -> dict:
       for key in flat:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           for i in range(1, len(parts)):
               if ".".join(parts[:i]) in flat:
                   raise ValueError("Key conflict")
       result = {}
       for key, value in flat.items():
           parts = key.split(".")
           current = result
           for part in parts[:-1]:
               if part not in current:
                   current[part] = {}
               current = current[part]
           current[parts[-1]] = value
       return result
   ```

   Wait, `unflatten` validation: `if ".".join(parts[:i]) in flat:`
   Is it possible that `parts[:i]` join is in `flat`, but it's the same key? No, because `i` starts from 1, so `parts[:i]` is strictly shorter than `parts`. So it's a different key.
   What if `flat` has `{"a.b": 1, "a.b.c": 2}`?
   - key="a.b", parts=["a", "b"], i=1 -> "a" not in flat.
   - key="a.b.c", parts=["a", "b", "c"], i=1 -> "a" not in flat. i=2 -> "a.b" in flat -> raises. Correct.
   What if `flat` has `{"a": 1, "a.b": 2}`?
   - key="a", parts=["a"], loop doesn't run.
   - key="a.b", parts=["a", "b"], i=1 -> "a" in flat -> raises. Correct.
   What if `flat` has `{"a.b": 2, "a": 1}`?
   - key="a.b", parts=["a", "b"], i=1 -> "a" in flat -> raises. Correct.
   All good.

   One minor point: `unflatten` might be called with a dict that has a key like `"a"` and another like `"a.b"`. The validation catches it.
   What about `unflatten({"a.b": 1, "a.b": 2})`? Impossible.
   What about `unflatten({"a": 1, "a": 2})`? Impossible.

   The code looks complete and correct.
   I will format it as requested.
   One thing: `flatten` uses a nested function. That's fine.
   I'll add type hints as requested.
   I'll make sure no extra code is included.
   Ready.
   Output matches request.
   Proceed. 
   Self-Correction/Refinement during thought:
   Wait, `unflatten` validation: `if ".".join(parts[:i]) in flat:`
   Is it possible that `parts[:i]` join is in `flat`, but `flat` is modified during iteration? No, we iterate over `flat` but don't modify it. We check `in flat`, which is safe.
   However, `in flat` checks keys. That's correct.
   One edge case: `unflatten({"a.b": 1, "a.b.c": 2})` -> raises. Correct.
   What about `unflatten({"a": 1, "a.b": 2})` -> raises. Correct.
   What about `unflatten({"a": {}, "a.b": 2})` -> raises. Correct.
   What about `unflatten({"a": 1, "ab.c": 2})` -> fine. Correct.
   All conditions met.

   One detail: `flatten` raises ValueError if any key at any depth is not a str, is the empty string, or contains ".".
   My code: `if not isinstance(key, str) or key == "" or "." in key:`
   This covers it.

   Final check of the prompt: "Neither function modifies its argument." -> Checked.
   "Reply with the complete solution in one ```python code block: the standard library only, no example usage, no tests, no input() or printing at import time." -> Checked.

   I will produce the code now.
   One minor improvement: `unflatten` validation could be slightly more robust by checking `isinstance(key, str)` first, which I did.
   I'll keep it as is.
   All good. 
   Output matches. 
   Proceeds. 
   [Output Generation] -> *Self-Correction/Verification during generation prep*:
   Wait, `unflatten` validation: `if ".".join(parts[:i]) in flat:`
   Is it possible that `parts[:i]` join is in `flat`, but it's not a conflict because the value in `flat` for that prefix is actually a dict that already contains the rest? The problem says `{"a": {}, "a.b": 2}` raises. So we don't need to handle that. The validation is correct per spec.
   Also, `flatten` uses `result.update(_flatten(...))`. This is fine.
   One thing: `isinstance(value, dict) and value` correctly handles empty dicts.
   All good.
   I will output the code. 
   One minor point: `unflatten` might receive a dict where keys are not strings. The check `if not isinstance(key, str):` handles it.
   The code is ready.✅
   Output matches request.
   Proceeds. 
   [Final Code Generation] -> *Output Generation* (matches the refined code)
   ```python
   def flatten(nested: dict) -> dict:
       result = {}
       def _flatten(current, prefix=""):
           for key, value in current.items():
               if not isinstance(key, str) or key == "" or "." in key:
                   raise ValueError(f"Invalid key: {key}")
               new_key = f"{prefix}.{key}" if prefix else key
               if isinstance(value, dict) and value:
                   result.update(_flatten(value, new_key))
               else:
                   result[new_key] = value
       _flatten(nested)
       return result

   def unflatten(flat: dict) -> dict:
       for key in flat:
           if not isinstance(key, str):
               raise ValueError("Key must be a string")
           parts = key.split(".")
           if any(p == "" for p in parts):
               raise ValueError("Empty part in key")
           for i in range(1, len(parts)):
               if ".".join(parts[:i]) in flat:
                   raise ValueError("Key conflict")
       result = {}
       for key, value