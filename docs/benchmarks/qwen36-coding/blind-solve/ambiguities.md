# Ambiguities found while solving the 40 prompts blind

Each section quotes the prompt words that left something open and says what the
solution assumed. "none" means the prompt was complete for everything I needed.

## t01-run-length
- "decode raises ValueError if the code is malformed: a character without a length before it, or a length at the end" lists only two cases. A zero length ("0a") and leading zeros ("03a") are not mentioned. Assumed both are valid: "0a" decodes to "", "03a" to "aaa".
- "lengths may have several digits": assumed ASCII digits 0-9 only.

## t02-add-months
none (minor: the type of `months` is not validated; it is assumed to be an int).

## t03-int-ranges
none (minor: the grammar "an optional "-" followed by one or more digits" allows "-0" and leading zeros such as "007"; both are accepted).

## t04-flip-one-bit
none

## t05-flatten-dict
- "flatten raises ValueError if any key at any depth is not a str": unclear whether dicts nested inside lists (which are kept as plain values) are inspected. Assumed they are not; only the dicts that get flattened are checked.
- "Values are stored as they are": assumed the same object is stored, not a copy.

## t06-ttl-store
none

## t07-windows
- "calling windows(...) reads no item": unclear whether `iter(iterable)` may already be called then. Assumed it is deferred to the first `next()`, so a non-iterable raises TypeError only when iteration starts. Only the ValueError is raised at call time.

## t08-balanced-ternary
none

## t09-durations
none

## t10-bracket-error
none

## t11-weighted-lru
none

## t12-interval-set
- "`x in s` is True when some interval holds the integer x": the result for a non-int x (e.g. 2.5) is not given. Assumed False. A float with an integer value (2.0) is treated as that int.

## t13-stable-pq
none (the priority comparison uses Python's ==, so update("a", 2.0) on priority 2 counts as "equal" and changes nothing).

## t14-build-order
none

## t15-turn-cost-grid
- "turn_cost is a non-negative int" is stated, but the ValueError list does not cover a negative turn_cost. Assumed ValueError for a negative turn_cost, checked after the grid checks.

## t16-mini-template
- The prompt does not say which error wins when a tag has both a syntax error and a missing key. Assumed the tag's syntax (name and filters) is checked first, so ValueError wins. Across the template, errors are raised left to right: an earlier tag's KeyError comes before a later "{{" that never closes. The template is not validated as a whole first.
- "Whitespace around the name ... is ignored": assumed this means any whitespace str.strip() removes, tabs and newlines included.

## t17-csv-escapes
none

## t18-rational-repeating
- "`==` compares by value with Rationals and ints" does not say what == with a float or str gives. Assumed False (NotImplemented falls back to identity). `<`, `<=`, `>`, `>=` with a float raise TypeError.
- The constructor with non-int arguments (e.g. Rational(1.5)) is not specified. Assumed TypeError.
- bool operands are treated as ints. `__hash__` is not mentioned; it is implemented to agree with int hashes when den == 1.

## t19-negative-base
none (minor: a non-int base such as 2.0 raises ValueError).

## t20-word-wrap
- "Words are the maximal runs of non-whitespace characters": the kind of whitespace is not given. Assumed Unicode whitespace as used by str.split(). Lines are split only at "\n", so in "\r\n" text the "\r" is just whitespace.

## t21-expr-eval
- "spaces between tokens are ignored": unclear whether tabs and newlines are ignored or are "unexpected characters". Assumed all whitespace is ignored, which also matches "an empty or blank expression".
- "a letter or "_"": assumed ASCII letters only. Number digits are also ASCII only.
- Error precedence is not given (e.g. "1/0 +", or an undefined name in a malformed expression). Assumed the whole expression is parsed first, so ValueError wins over NameError and ZeroDivisionError.
- "computes exactly what the same Python operator computes" and the return type `int | float` disagree for (-8) ** 0.5, which Python makes complex. The solution returns whatever Python computes.

## t22-semver-range
- "comparators separated by one or more spaces (extra spaces anywhere are ignored)": assumed only " " separates comparators. A tab stays inside a comparator, which then raises ValueError as an unknown comparator.
- The prompt does not say whether a malformed later alternative raises when an earlier one already matches. Assumed the whole range is parsed first, so it always raises.
- ">=V" with a V that has a prerelease compares against V including its prerelease. "Bounds have no prerelease" is read as applying only to the computed upper bounds and to the partial-version bounds.

## t23-token-bucket
- "if the key's bucket holds at least `cost` tokens": with exact float comparison, allow() can fail right after waiting the wait_time() it returned, because of rounding. Assumed a tolerance of 1e-9 tokens, the same as "Results are compared with a tolerance of 1e-9"; a bucket never goes below 0.
- The prompt does not say when clock() is called. Assumed once per allow/wait_time/tokens call, never at construction, and not at all when the cost is rejected with ValueError.
- tokens(key) for a never-used key returns capacity without creating a bucket.

## t24-undo-buffer
- Error precedence for delete with both length < 0 and a bad pos: assumed ValueError, the check listed first.
- insert(pos, "") with an invalid pos: assumed IndexError. The range check comes before the rule that an insert of "" "change[s] nothing".

## t25-cron-match
- Day names as range ends: SUN is taken as 0, so "FRI-SUN" has A > B and raises ValueError. The prompt does not say whether SUN may mean 7 at the end of a range.
- "*" and "*/S" in the day-of-week field run over the whole field range 0-7 (so "*/7" is 0 and 7, both Sunday).
- Numbers with leading zeros ("05") are accepted.
- "If there is none at most 366 days after `after`": read as inclusive (a match exactly at after + 366 days is returned).

## t26-ledger
none (minor: with an unknown src and an unknown dst, the KeyError names src).

## t27-task-schedule
- The prompt does not say whether a dependency listed twice counts once. Assumed it does.
- When several errors apply, the checks run in the listed order: workers, durations, unknown dependency (KeyError), cycle.

## t28-json-pointer
none

## t29-line-diff
none

## t30-path-glob
- "two "*" next to each other anywhere except a whole "**" segment": unclear whether an escaped star ("\**") or stars inside a class ("[**]") count. The prompt says only "/" cannot be hidden by a backslash or brackets, so I assumed only two adjacent wildcard stars count: "\**" and "[**]" are valid.
- A literal "-" first in a class, followed by "-x" ("[--x]"), is treated as a range from "-" to "x".

## t31-inventory-reserve
- "keeping every name and signature": kept the `stock={}` default and fixed the shared-state bug by copying the dict (`dict(stock)`).
- Not in the report, but against the docstrings: release/ship of 0 units for an item with no reservation raised KeyError (`del`/`-=` on a missing key). Made robust.
- report() now leaves out items with 0 units on hand ("for every item with units on hand"), which can come from the initial dict.
- Negative units in release/ship are not covered by any docstring. Left without a new ValueError.

## t32-word-wrap
none (empty paragraphs from "\n\n\n\n" still give two consecutive blank lines, as the docstring's split on "\n\n" implies).

## t33-free-slots
- With min_length <= 0 the original could emit empty (zero-length) slots. Added a guard so only slots of positive length are returned. This is not in the report.

## t34-config-parse
- "ValueError if the value is not a base-10 integer": int(value, 10) also accepts "+5" and "1_000". Left unchanged, since it is not in the report.

## t35-lru-cache
none

## t36-split-cents
- "ValueError for any other input": assumed this covers non-int totals and weights, including floats and bools.
- parse_cents "one or more digits": assumed ASCII digits only. The original isdigit() also accepted other Unicode digits.

## t37-timetable-search
- to_minutes "two digits each": tightened to ASCII digits (the original isdigit() accepted other Unicode digits). This is not in the report.

## t38-discount-rules
none (the round-half-up formula (x + 50) // 100 assumes a non-negative gross).

## t39-session-expiry
none

## t40-polygon-area
none
