The user wants a Python function `add_months(date: str, months: int) -> str`.
The function takes a date string in "YYYY-MM-DD" format and an integer number of months.
It returns a new date string after adding the months.
Key requirements:
1.  **Input validation**:
    *   Format must be strictly "YYYY-MM-DD" (4 digits, hyphen, 2 digits, hyphen, 2 digits).
    *   Must be a valid Gregorian date.
    *   Year range 1 to 9999.
    *   Raise `ValueError` on invalid input.
2.  **Logic**:
    *   Add `months` to the current month.
    *   Handle year boundaries (crossing years).
    *   Handle day overflow: if the target month has fewer days than the source day, clamp to the last day of the target month.
    *   Leap year rules apply.
3.  **Output format**:
    *   "YYYY-MM-DD" with zero-padding for year (4 digits), month (2 digits), day (2 digits).
    *   Year must be 4 digits (e.g., "0999").
4.  **Constraints**:
    *   Standard library only.
    *   No example usage or tests in the output.
    *   One code block.

Let's break down the implementation steps.

**Step 1: Parsing and Validation**
I need to parse the string "YYYY-MM-DD".
Regex is a good candidate for strict format checking.
Pattern: `^\d{4}-\d{2}-\d{2}$`
However, `datetime.strptime` is also very robust for parsing dates and validating them.
Let's check if `datetime.strptime` handles the strict format requirement.
`datetime.strptime("2024-1-05", "%Y-%m-%d")` might parse it, but the prompt says "exactly four digits... nothing before or after".
So, strict regex check is safer or checking the string length and format manually.
Actually, `datetime.strptime` with `%Y-%m-%d` might accept "2024-01-05" but might be lenient?
Let's check Python docs or behavior. `strptime` is generally strict about the format string matching the input, but `%Y` matches 4 digits.
Wait, `strptime` behavior with `%Y` usually matches 4 digits, but sometimes it's lenient?
Actually, the safest way to ensure "exactly four digits" is to check the string structure first.
Regex `^(\d{4})-(\d{2})-(\d{2})$` ensures the format.
Then parse integers.
Then validate the date using `datetime.date(year, month, day)`. This handles leap years and valid ranges (1-9999 for year, 1-12 for month, 1-31 for day).

**Step 2: Adding Months**
Let `y, m, d` be the parsed integers.
We want to add `months` to `m`.
New month `m_new = m + months`.
New year `y_new = y + (m_new - 1) // 12`.
New month `m_new = (m_new - 1) % 12 + 1`.
Wait, integer division logic for negative numbers needs care.
Example: `m=1`, `months=-1`. `m_new = 0`.
`y_new = y + (0 - 1) // 12` = `y + (-1)//12` = `y - 1`.
`m_new = (0 - 1) % 12 + 1` = `(-1) % 12 + 1` = `11 + 1` = 12.
Result: `y-1`, 12. Correct.
Example: `m=1`, `months=-13`. `m_new = -12`.
`y_new = y + (-12 - 1) // 12` = `y + (-13)//12` = `y - 2`.
`m_new = (-12 - 1) % 12 + 1` = `(-13) % 12 + 1` = `11 + 1` = 12.
Wait, `m=1` (Jan), `months=-13` (13 months back).
Jan -> Dec (1 month back) -> Nov (2) ... -> Dec of previous year (12 months back) -> Nov of previous year (13 months back).
Wait, 13 months back from Jan 2024 is Dec 2022?
Jan 2024 - 1 month = Dec 2023.
Jan 2024 - 12 months = Jan 2023.
Jan 2024 - 13 months = Dec 2022.
Let's recheck the formula.
`m_new = m + months`.
If `m_new` is 0 or negative, we need to adjust.
Standard approach:
`total_months = (y - 1) * 12 + m + months`
`new_y = total_months // 12 + 1`
`new_m = total_months % 12 + 1`
Let's test this logic.
Date: 2024-01-31. `y=2024`, `m=1`.
`months = 1`.
`total_months = (2023) * 12 + 1 + 1 = 24276 + 2 = 24278`.
`new_y = 24278 // 12 + 1 = 2023 + 1 = 2024`.
`new_m = 24278 % 12 + 1 = 2 + 1 = 3`.
Result: 2024-03. Correct.

Date: 2024-01-31. `months = -1`.
`total_months = 2023 * 12 + 1 - 1 = 24276`.
`new_y = 24276 // 12 + 1 = 2023 + 1 = 2024`.
`new_m = 24276 % 12 + 1 = 0 + 1 = 1`.
Result: 2024-01. Wait.
Jan - 1 month should be Dec 2023.
Ah, `total_months` calculation logic:
If `m=1` (Jan), `(y-1)*12 + m` gives the count of months elapsed since year 1 month 1?
Year 1, Month 1 -> `(0)*12 + 1 = 1`.
Year 1, Month 12 -> `(0)*12 + 12 = 12`.
Year 2, Month 1 -> `(1)*12 + 1 = 13`.
So `total_months` is 1-based index of months.
If `months = -1` from Jan 2024 (index 24277? No).
Let's trace:
2024-01. `y=2024`, `m=1`.
`total_months = (2024 - 1) * 12 + 1 = 2023 * 12 + 1 = 24276 + 1 = 24277`.
Wait, previously I calculated `2023 * 12 + 1` as `24276`.
`2023 * 12 = 24276`.
So `total_months` = 24277.
Add `months = -1`.
`new_total = 24276`.
`new_y = 24276 // 12 + 1 = 2023 + 1 = 2024`.
`new_m = 24276 % 12 + 1 = 0 + 1 = 1`.
Still getting Jan 2024.
Why?
Because `24276` corresponds to `2023 * 12 + 0`? No.
Let's look at the mapping.
Index 1 -> 2024-01.
Index 0 -> 2023-12?
If `total_months` is 1-based:
Index 12 -> 2023-12.
Index 13 -> 2024-01.
So `24277` is 2024-01.
`24276` should be 2023-12.
Let's check `24276 // 12`.
`24276 / 12 = 2023`.
So `new_y = 2023 + 1 = 2024`.
Wait, if `total_months` is 12, `12 // 12 = 1`, `1 + 1 = 2`.
But 12 should be Year 1, Month 12.
So the formula `new_y = total_months // 12 + 1` is wrong for 1-based indexing.
If `total_months` is 1-based:
Year 1, Month 1 -> 1. `1 // 12 = 0`. `0 + 1 = 1`. Correct.
Year 1, Month 12 -> 12. `12 // 12 = 1`. `1 + 1 = 2`. Incorrect. Should be 1.
Year 2, Month 1 -> 13. `13 // 12 = 1`. `1 + 1 = 2`. Correct.
So the formula `new_y = (total_months - 1) // 12 + 1` works?
Let's check 12. `(12-1)//12 + 1 = 11//12 + 1 = 0 + 1 = 1`. Correct.
Let's check 13. `(13-1)//12 + 1 = 12//12 + 1 = 1 + 1 = 2`. Correct.
Let's check 1. `(1-1)//12 + 1 = 0 + 1 = 1`. Correct.
So `new_y = (total_months - 1) // 12 + 1`.
And `new_m = (total_months - 1) % 12 + 1`.
Let's re-eval `2024-01` minus 1 month.
`total_months` = 24277.
`new_total` = 24276.
`new_y` = `(24276 - 1) // 12 + 1` = `24275 // 12 + 1`.
`24275 / 12 = 2022.916`. Integer division `2022`.
`new_y` = 2023.
`new_m` = `(24276 - 1) % 12 + 1` = `24275 % 12 + 1`.
`24275 % 12`: `24276` is divisible by 12 (since `2023*12`), so `24275` is `11`.
`11 + 1 = 12`.
Result: 2023-12. Correct.

Okay, logic for date arithmetic seems solid.
However, Python's `datetime` module has a `relativedelta` in `dateutil`, but that's not standard library.
Standard library `datetime` doesn't have a direct "add months" function.
So manual calculation is required.

**Step 3: Handling Day Overflow**
Once we have `new_y` and `new_m`, we need to determine the valid day.
The input day `d` might be larger than the max days in `new_m` for `new_y`.
We need to find the max days in `new_m` for `new_y`.
We can use `calendar.monthrange(new_y, new_m)` which returns `(weekday, num_days)`.
Or construct a date for the 1st of the month, add 1 month (or 1 day logic), but `calendar` module is standard.
Actually, `datetime.date(new_y, new_m, 1)` is safe.
To get last day: `datetime.date(new_y, new_m, 1) + timedelta(days=32)`? No, that might overflow to next month.
Better: `datetime.date(new_y, new_m, 1) + timedelta(days=calendar.monthrange(new_y, new_m)[1]) - timedelta(days=1)`?
Or simply check if `d` > `max_days`. If so, set `d = max_days`.
Wait, if `d` is valid in source month, but target month is shorter, we clamp.
Example: 2024-01-31. Target 2024-02. Max days 29. `d` becomes 29.
Example: 2024-01-31. Target 2024-03. Max days 31. `d` stays 31.
Example: 2024-01-31. Target 2024-04. Max days 30. `d` becomes 30.
Wait, `add_months("2024-01-31", 1)` -> Feb.
`add_months("2024-01-31", 2)` -> Mar.
Wait, if I add 2 months to Jan 31, I get Mar 31.
Is that correct?
"moves a date ... by a whole number of months".
Usually, adding 1 month to Jan 31 goes to Feb 29 (clamped).
Adding another month (total 2) to Feb 29 goes to Mar 29?
Or does it go to Mar 31?
The prompt says: "The month moves by `months`, crossing year boundaries as needed; the day of the month stays the same unless the target month is shorter, in which case the result is that month's last day".
This implies a direct mapping from source date to target date based on the *target* month's length, not an iterative process.
"add_months("2024-01-31", 1) == "2024-02-29""
"add_months("2024-03-31", -1) == "2024-02-29""
This confirms it's a direct calculation.
Source: 2024-03-31. Target month: Feb 2024.
Feb 2024 has 29 days.
Day 31 > 29, so result is 29.
So yes, calculate target year/month, check max days of that month, clamp day.

**Step 4: Implementation Details**
Imports: `re`, `datetime`, `calendar`.
Regex for validation: `r'^(\d{4})-(\d{2})-(\d{2})$'`.
Parse groups.
Convert to int.
Validate ranges (1-9999 for year, 1-12 for month, 1-31 for day).
Actually, `datetime.date` constructor validates ranges and leap years.
So:
1. Check regex.
2. Parse `y, m, d`.
3. Try `datetime.date(y, m, d)`. If fails, raise ValueError.
   Note: `datetime.date` raises `ValueError` for invalid dates (like Feb 30).
   Also checks year range? `datetime.date` supports year 1 to 9999.
   Wait, `datetime.date` min year is 1, max is 9999.
   So `datetime.date(y, m, d)` is sufficient for validation of "real date" and year range.
   Wait, does `datetime.date` accept year 0? No, min is 1.
   Does it accept year 10000? No, max is 9999.
   So `datetime.date(y, m, d)` handles the "real date" and "year 1..9999" constraints perfectly.
   Wait, the prompt says "year from 1 to 9999".
   If input is "0000-01-01", `datetime.date(0, 1, 1)` raises ValueError. Good.
   If input is "2024-00-10", `datetime.date(2024, 0, 10)` raises ValueError. Good.
   If input is "2024-05-00", `datetime.date(2024, 5, 0)` raises ValueError. Good.
   If input is "2024-13-01", `datetime.date(2024, 13, 1)` raises ValueError. Good.
   If input is "2024-04-31", `datetime.date(2024, 4, 31)` raises ValueError. Good.
   If input is "2023-02-29", `datetime.date(2023, 2, 29)` raises ValueError. Good.

   Wait, strict format check is still needed. `datetime.date` doesn't check string format.
   Regex check is needed.

4. Calculate target `y_new, m_new`.
   `total_months = (y - 1) * 12 + m + months`
   `y_new = (total_months - 1) // 12 + 1`
   `m_new = (total_months - 1) % 12 + 1`
   
   Check if `y_new` is within 1..9999.
   If not, raise ValueError.
   Wait, `datetime.date` constructor will raise ValueError if `y_new` is out of bounds, but we should probably check explicitly or let it raise?
   The prompt says "Raise ValueError if ... the result's year falls outside 1..9999".
   If `datetime.date` raises ValueError, that's fine, but maybe we want to be explicit?
   Actually, if `y_new` is 0 or 10000, `datetime.date` raises ValueError.
   But `datetime.date` might raise `OverflowError` or something else?
   Actually `datetime.date` raises `ValueError` for year out of range.
   However, calculating `total_months` might result in a very large number if `months` is huge?
   Python handles large integers automatically.
   But `datetime.date` has limits.
   If `y_new` is out of range, `datetime.date(y_new, m_new, d)` will raise ValueError.
   But we need to clamp `d` first?
   Actually, we need to determine the max day for `y_new, m_new`.
   If `y_new` is out of range, we can't determine max day.
   So check `y_new` range before creating date or calendar lookup.

5. Determine max day for `y_new, m_new`.
   Use `calendar.monthrange(y_new, m_new)[1]`.
   If `y_new` is out of range, `calendar.monthrange` might fail or behave unexpectedly?
   `calendar` module usually relies on `datetime` or similar logic.
   Actually `calendar.monthrange` takes year and month.
   If year is out of valid range for Gregorian calendar (1-9999), it might raise ValueError.
   So check `1 <= y_new <= 9999`.

6. Clamp `d`.
   `max_d = calendar.monthrange(y_new, m_new)[1]`
   `d = min(d, max_d)`

7. Format output.
   `f"{y_new:04d}-{m_new:02d}-{d:02d}"`

**Refining the Logic**

Let's write the code structure.

```python
import re
import datetime
import calendar

def add_months(date: str, months: int) -> str:
    # 1. Validate format
    # Regex for YYYY-MM-DD
    match = re.match(r'^(\d{4})-(\d{2})-(\d{2})$', date)
    if not match:
        raise ValueError("Invalid date format")
    
    y_str, m_str, d_str = match.groups()
    y = int(y_str)
    m = int(m_str)
    d = int(d_str)
    
    # 2. Validate date validity (real date, year range)
    # datetime.date handles year 1-9999, month 1-12, day 1-31 (and leap years)
    try:
        datetime.date(y, m, d)
    except ValueError:
        raise ValueError("Invalid date")
        
    # 3. Calculate target month/year
    # Convert to a linear month index (1-based)
    # Year 1, Month 1 -> 1
    # Year 1, Month 12 -> 12
    # Year 2, Month 1 -> 13
    # Formula: (y - 1) * 12 + m
    current_month_index = (y - 1) * 12 + m
    
    target_month_index = current_month_index + months
    
    # Convert back to y, m
    # y = (index - 1) // 12 + 1
    # m = (index - 1) % 12 + 1
    if target_month_index < 1:
        # This shouldn't happen if we handle negative months correctly?
        # Wait, if months is very negative, index could be <= 0.
        # But formula works for negative numbers in Python?
        # Let's check.
        # index = 0.
        # y = (-1)//12 + 1 = -1 + 1 = 0.
        # m = (-1)%12 + 1 = 11 + 1 = 12.
        # Result 0-12. Year 0 is invalid.
        # So we need to check range after calculation.
        pass
    
    y_new = (target_month_index - 1) // 12 + 1
    m_new = (target_month_index - 1) % 12 + 1
    
    # 4. Check result year range
    if not (1 <= y_new <= 9999):
        raise ValueError("Result year out of range")
        
    # 5. Determine max days in target month
    # calendar.monthrange(year, month) returns (weekday, num_days)
    # It validates year/month?
    # If year is valid (1-9999), it should work.
    try:
        _, max_days = calendar.monthrange(y_new, m_new)
    except ValueError:
        # Should not happen if y_new is valid
        raise ValueError("Invalid date calculation")

    # 6. Clamp day
    if d > max_days:
        d = max_days
        
    # 7. Format output
    return f"{y_new:04d}-{m_new:02d}-{d:02d}"
```

Let's double check the negative month logic with the formula.
Date: 2024-01-31. `y=2024`, `m=1`.
`current_month_index` = `(2023)*12 + 1` = 24277.
`months` = -1.
`target_month_index` = 24276.
`y_new` = `(24276 - 1) // 12 + 1` = `24275 // 12 + 1` = 2022 + 1 = 2023.
`m_new` = `(24276 - 1) % 12 + 1` = `24275 % 12 + 1` = 11 + 1 = 12.
Result: 2023-12. Correct.

Date: 2024-01-31. `months` = -13.
`target_month_index` = 24277 - 13 = 24264.
`y_new` = `(24264 - 1) // 12 + 1` = `24263 // 12 + 1`.
`24263 / 12` = 2021.916 -> 2021.
`y_new` = 2022.
`m_new` = `24263 % 12 + 1`.
`24264` is divisible by 12? `2022 * 12 = 24264`. Yes.
So `24263` mod 12 is 11.
`m_new` = 12.
Result: 2022-12.
Wait.
Jan 2024 - 13 months.
Jan 2024 -> Dec 2023 (1) -> Nov 2023 (2) ... -> Dec 2022 (13).
Yes, 2022-12 is correct.

What about `months` = -24?
Jan 2024 - 24 months = Jan 2022.
`target_month_index` = 24277 - 24 = 24253.
`y_new` = `(24253 - 1) // 12 + 1` = `24252 // 12 + 1`.
`24252 / 12` = 2021.
`y_new` = 2022.
`m_new` = `24252 % 12 + 1` = 0 + 1 = 1.
Result: 2022-01. Correct.

What about `months` = -25?
Jan 2024 - 25 months = Dec 2021.
`target_month_index` = 24277 - 25 = 24252.
`y_new` = `(24252 - 1) // 12 + 1` = `24251 // 12 + 1`.
`24251 / 12` = 2020.916 -> 2020.
`y_new` = 2021.
`m_new` = `24251 % 12 + 1`.
`24252` is div by 12. `24251` is 11 mod 12.
`m_new` = 12.
Result: 2021-12. Correct.

Logic seems robust.

**Corner Cases**
1.  **Input Validation**:
    *   "2024-1-05" -> Regex fails. Correct.
    *   "2024/01/05" -> Regex fails. Correct.
    *   "2023-02-29" -> `datetime.date` raises ValueError. Correct.
    *   "2024-13-01" -> `datetime.date` raises ValueError. Correct.
    *   "2024-04-31" -> `datetime.date` raises ValueError. Correct.
    *   "2024-00-10" -> `datetime.date` raises ValueError. Correct.
    *   "2024-05-00" -> `datetime.date` raises ValueError. Correct.
    *   "0000-01-01" -> `datetime.date` raises ValueError (year 0). Correct.
    *   "10000-01-01" -> Regex matches (4 digits? No, 5 digits). Regex `^(\d{4})` matches exactly 4 digits?
        Wait, regex `^(\d{4})` matches start of string with 4 digits.
        If string is "10000-01-01", `^(\d{4})` matches "1000".
        But the regex is `^(\d{4})-(\d{2})-(\d{2})$`.
        The `$` anchor ensures end of string.
        "10000-01-01" length is 11. Pattern length is 10.
        Wait, "10000" is 5 digits.
        Regex `^(\d{4})` consumes 4 chars. Then expects `-`.
        "10000-..." -> "1000" consumed, next char is '0', not '-'.
        So regex fails.
        What about "00001-01-01"? Same.
        What about "2024-01-01 " (trailing space)? Regex fails due to `$`.
        What about " 2024-01-01" (leading space)? Regex fails due to `^`.
        So regex is strict.

2.  **Output Formatting**:
    *   Year 4 digits. `f"{y_new:04d}"`.
    *   If `y_new` is 999, it becomes "0999".
    *   If `y_new` is 1, it becomes "0001".
    *   Prompt example: "0999-12-31".
    *   Wait, prompt says "year always with four digits, e.g. '0999-12-31'".
    *   My format string `:04d` does exactly this.

3.  **Result Year Range**:
    *   If `months` is huge positive, `y_new` might exceed 9999.
    *   Check `if not (1 <= y_new <= 9999): raise ValueError`.
    *   Example: 9999-12-31 + 1 month.
    *   `y=9999`, `m=12`.
    *   `index` = `(9998)*12 + 12` = 119976 + 12 = 119988.
    *   `months` = 1.
    *   `target` = 119989.
    *   `y_new` = `(119989 - 1) // 12 + 1` = `119988 // 12 + 1` = 9999 + 1 = 10000.
    *   Check fails. Raise ValueError. Correct.

    *   Example: 0001-01-01 - 1 month.
    *   `y=1`, `m=1`.
    *   `index` = 1.
    *   `months` = -1.
    *   `target` = 0.
    *   `y_new` = `(0 - 1) // 12 + 1` = `-1 // 12 + 1` = `-1 + 1` = 0.
    *   Check `1 <= 0` fails. Raise ValueError. Correct.

4.  **Day Clamping**:
    *   2024-01-31 + 1 month -> 2024-02-29.
    *   `y_new`=2024, `m_new`=2.
    *   `max_days` = 29.
    *   `d`=31. `d` becomes 29.
    *   Output "2024-02-29". Correct.

    *   2024-01-31 + 2 months -> 2024-03-31.
    *   `y_new`=2024, `m_new`=3.
    *   `max_days` = 31.
    *   `d`=31. `d` stays 31.
    *   Output "2024-03-31". Correct.

    *   2024-01-31 + 3 months -> 2024-04-30.
    *   `y_new`=2024, `m_new`=4.
    *   `max_days` = 30.
    *   `d`=31. `d` becomes 30.
    *   Output "2024-04-30". Correct.

    *   Wait, is "2024-01-31 + 3 months" supposed to be April 30?
    *   Jan 31 -> Feb 29 -> Mar 29 -> Apr 29?
    *   Or Jan 31 -> Feb 29 -> Mar 31 -> Apr 30?
    *   The prompt says: "The month moves by `months`... the day of the month stays the same unless the target month is shorter".
    *   This implies a direct jump.
    *   Source: Jan 31. Target: Apr (3 months later).
    *   Target month is April. April has 30 days.
    *   Source day 31 > 30.
    *   Result day 30.
    *   So yes, direct jump logic holds.
    *   My code does exactly this (calculates target month, checks its length, clamps).

**Potential Issue: `calendar.monthrange` behavior**
`calendar.monthrange(year, month)`
If `year` is valid (1-9999), it works.
If `month` is 1-12, it works.
Is there any edge case?
Maybe `calendar` module uses proleptic Gregorian calendar?
Yes, `datetime` and `calendar` use proleptic Gregorian.
The prompt specifies "Gregorian calendar".
Leap year rules: "divisible by 4, except ... 100 ... not 400".
This is the standard Gregorian rule.
`datetime` and `calendar` follow this.
So it's consistent.

**One detail about `datetime.date` validation**
The prompt says: "Raise ValueError if `date` is not written exactly that way ... if it is not a real date ... or if the result's year falls outside 1..9999".
My code raises ValueError in all these cases.
Is there any case where `datetime.date` accepts something it shouldn't?
No, `datetime.date` is strict.
Is there any case where `datetime.date` rejects something it should accept?
No.

**Regex details**
`r'^(\d{4})-(\d{2})-(\d{2})$'`
Matches "2024-01-05".
Does not match "2024-1-05" (missing zero).
Does not match "2024/01