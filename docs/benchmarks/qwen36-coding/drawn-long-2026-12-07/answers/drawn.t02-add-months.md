The user wants a Python function `add_months(date: str, months: int) -> str`.
The function takes a date string in "YYYY-MM-DD" format and an integer number of months to add.
It needs to handle month arithmetic, including year boundaries and end-of-month adjustments (e.g., Jan 31 + 1 month -> Feb 28/29).
It needs to validate the input date string format and validity.
It needs to validate the output year range (1..9999).
It needs to raise `ValueError` for invalid inputs.

**Input Validation:**
1.  **Format:** "YYYY-MM-DD" strictly.
    *   Regex `^\d{4}-\d{2}-\d{2}$` seems appropriate.
    *   Or checking length and characters.
2.  **Validity:** Must be a real date.
    *   Python's `datetime` module is perfect for this. `datetime.strptime` or `date(year, month, day)` constructor.
    *   The problem statement mentions specific invalid examples like "2023-02-29" (not a leap year), "2024-13-01" (invalid month), "2024-04-31" (April has 30 days), "2024-00-10" (month 0), "2024-05-00" (day 0), "0000-01-01" (year 0).
    *   `datetime.date` constructor raises `ValueError` for invalid dates.
    *   Note: Gregorian calendar rules apply (1582 onwards usually, but Python's `datetime` supports proleptic Gregorian calendar for years 1-9999). The prompt specifies "Gregorian calendar" and year 1-9999.

**Logic for adding months:**
1.  Parse the input string into year, month, day.
2.  Calculate the new month and year.
    *   Total months = `(year - 1) * 12 + (month - 1) + months`?
    *   Or simpler:
        *   `new_month = month + months`
        *   `year_offset = (new_month - 1) // 12` (integer division)
        *   `new_year = year + year_offset`
        *   `new_month = (new_month - 1) % 12 + 1`
    *   Let's check edge cases.
        *   `month` = 12, `months` = 1. `new_month` = 13. `year_offset` = 12//12 = 1. `new_year` = year + 1. `new_month` = 12%12 + 1 = 1. Correct.
        *   `month` = 1, `months` = -1. `new_month` = 0. `year_offset` = -1//12 = -1. `new_year` = year - 1. `new_month` = -1%12 + 1 = 11 + 1 = 12. Correct.
        *   Wait, Python's modulo operator `%` with negative numbers behaves differently than mathematical modulo.
            *   `-1 % 12` is `11`.
            *   `-13 % 12` is `11`.
            *   Let's trace `month` = 1, `months` = -1. `new_month` = 0.
            *   `year_offset` = (0 - 1) // 12 = -1 // 12 = -1.
            *   `new_year` = year - 1.
            *   `new_month` = (0 - 1) % 12 + 1 = -1 % 12 + 1 = 11 + 1 = 12.
            *   Result: Year - 1, Month 12. Correct.
        *   Let's trace `month` = 12, `months` = -12. `new_month` = 0.
            *   `year_offset` = -1.
            *   `new_year` = year - 1.
            *   `new_month` = 12.
            *   Result: Year - 1, Month 12. Correct.
    *   Alternative logic:
        *   Convert date to a `datetime.date` object.
        *   Use `date.replace(year=new_year, month=new_month)`? No, that might fail if day is out of range (e.g., Jan 31 -> Feb 29).
        *   We need to handle the day clamping.
        *   If the day is larger than the max days in the new month, clamp to max days.

**Algorithm:**
1.  Validate input string format.
2.  Parse into `year`, `month`, `day` integers.
3.  Validate date validity (using `datetime.date`).
4.  Compute target `new_year` and `new_month`.
    *   Let's use a robust method.
    *   `m = month + months`
    *   `y = year + (m - 1) // 12`
    *   `m = (m - 1) % 12 + 1`
    *   Wait, if `m` becomes negative, `(m-1)//12` works?
    *   Example: `m`=0. `(0-1)//12` = -1. `y` decreases by 1. `m` = `(-1)%12 + 1` = 11+1 = 12. Correct.
    *   Example: `m`=-1. `(-1-1)//12` = -1. `y` decreases by 1. `m` = `(-2)%12 + 1` = 10+1 = 11. Correct.
    *   Wait, if `month`=1, `months`=-2. `m` = -1.
        *   `y` = `year + (-2)//12` = `year - 1`.
        *   `m` = `(-2)%12 + 1` = 10 + 1 = 11.
        *   Result: Year-1, Month 11.
        *   Wait, Jan 1 - 2 months = Nov 1 of previous year?
            *   Jan (1) -> Dec (12) -> Nov (11). Yes.
    *   Let's check `month`=1, `months`=-12. `m` = -11.
        *   `y` = `year + (-12)//12` = `year - 1`.
        *   `m` = `(-12)%12 + 1` = 0 + 1 = 1.
        *   Result: Year-1, Month 1.
        *   Jan 1 - 12 months = Jan 1 of previous year. Correct.
    *   Wait, `(m-1)//12` logic might be slightly off for negative numbers if not careful, but Python's floor division and modulo are consistent.
    *   Let's re-verify:
        *   `m` = 0. `m-1` = -1. `-1 // 12` = -1. `-1 % 12` = 11. `11+1` = 12.
        *   `m` = -1. `m-1` = -2. `-2 // 12` = -1. `-2 % 12` = 10. `10+1` = 11.
        *   `m` = -12. `m-1` = -13. `-13 // 12` = -2. `-13 % 12` = 11. `11+1` = 12.
            *   Wait. `month`=1, `months`=-12. `m` = -11.
            *   Wait, `month`=1, `months`=-12. `m` = 1 - 12 = -11.
            *   `m-1` = -12.
            *   `-12 // 12` = -1.
            *   `-12 % 12` = 0.
            *   `m` = 0 + 1 = 1.
            *   `y` = `year - 1`.
            *   Result: Year-1, Month 1. Correct.
    *   Wait, if `months` = -13. `m` = 1 - 13 = -12.
        *   `m-1` = -13.
        *   `-13 // 12` = -2.
        *   `-13 % 12` = 11.
        *   `m` = 12.
        *   `y` = `year - 2`.
        *   Result: Year-2, Month 12.
        *   Jan 1 - 13 months = Dec 1 of 2 years ago?
            *   Jan -> Dec (1) -> Nov (2) ... -> Dec (12) -> Nov (13)?
            *   Let's count back.
            *   Jan 2024.
            *   -1: Dec 2023.
            *   -12: Jan 2023.
            *   -13: Dec 2022.
            *   Yes.
    *   So the formula `m = month + months`, `y = year + (m - 1) // 12`, `m = (m - 1) % 12 + 1` seems correct for all integers.

5.  Check if `new_year` is within 1..9999. If not, raise ValueError.
6.  Handle day clamping.
    *   We need the number of days in `new_month` of `new_year`.
    *   We can use `calendar.monthrange(year, month)` or just try to create a date object for the 1st of next month and subtract 1 day? Or check specific days.
    *   `calendar` module is standard library.
    *   `days_in_month = calendar.monthrange(new_year, new_month)[1]`
    *   If `day > days_in_month`, set `day = days_in_month`.
    *   Wait, if `day` was valid in original month, but larger than max days in new month, we clamp.
    *   Example: Jan 31 + 1 month -> Feb. Feb has 28 or 29. Day becomes 28 or 29.
    *   Example: Jan 31 - 1 month -> Dec. Dec has 31. Day stays 31.
    *   Example: Jan 31 + 1 month (to Feb) -> Feb 28/29.
    *   Example: Jan 31 - 1 month (to Dec) -> Dec 31.
    *   Is it possible for the day to be valid in source but invalid in target? Yes (Jan 31 -> Feb).
    *   Is it possible for day to be valid in target but not source? No, because we are moving *from* a valid date.
    *   So we just clamp `day` to `days_in_month`.

7.  Format output as "YYYY-MM-DD".
    *   Pad year to 4 digits? Input says year 1..9999.
    *   "0999-12-31" implies zero padding for year?
    *   Prompt: "the year always with four digits, e.g. '0999-12-31'".
    *   Wait, "0999" has 4 digits. "1" would be "0001"?
    *   "YYYY" usually implies 4 digits.
    *   If year is 1, format is "0001".
    *   If year is 9999, format is "9999".
    *   So `f"{new_year:04d}"`.

**Refining Input Validation:**
The prompt requires strict format "YYYY-MM-DD".
Regex: `r'^\d{4}-\d{2}-\d{2}$'`.
If it matches, parse integers.
Then validate date.
Also check year range 1..9999. `datetime.date` supports years 1..9999.
If year < 1 or > 9999, `datetime` might raise ValueError or we check manually.
Actually `datetime.date(0, 1, 1)` raises ValueError. `datetime.date(10000, 1, 1)` raises ValueError.
So `datetime.date` constructor is a strong validator.

**Refining Output Validation:**
The result year must be 1..9999.
If calculation results in year 0 or negative, or > 9999, raise ValueError.

**Refining Day Clamping Logic:**
We have `new_year`, `new_month`.
We need max days in that month.
Using `calendar.monthrange(new_year, new_month)` returns `(weekday_of_first, number_of_days)`.
We take `number_of_days`.
If `day > number_of_days`, `day = number_of_days`.

**Implementation Details:**
*   Import `datetime`, `re`, `calendar`.
*   Function definition.
*   Regex check.
*   Parse parts.
*   `datetime.date(year, month, day)` to validate.
*   Calculate `new_month`, `new_year`.
*   Check `new_year` bounds.
*   Get max days.
*   Clamp day.
*   Format string.
*   Return.

**Corner Cases:**
*   `months` = 0.
*   `date` at end of month (31st).
*   Leap years.
*   Year boundaries.
*   Negative months.
*   Large positive/negative months.

**Code Structure:**

```python
import re
import datetime
import calendar

def add_months(date: str, months: int) -> str:
    # 1. Validate format
    # "YYYY-MM-DD"
    pattern = re.compile(r'^\d{4}-\d{2}-\d{2}$')
    if not pattern.match(date):
        raise ValueError(f"Invalid date format: {date}")
    
    # 2. Parse and validate date
    try:
        parts = date.split('-')
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        # Validate date object creation
        current_date = datetime.date(y, m, d)
    except ValueError:
        raise ValueError(f"Invalid date: {date}")
    
    # 3. Calculate new month and year
    # Formula derived earlier
    # m_new = m + months
    # y_new = y + (m_new - 1) // 12
    # m_new = (m_new - 1) % 12 + 1
    
    # Let's double check the formula with simple logic to be safe.
    # Just adding months and adjusting year.
    # But the formula is O(1) and correct.
    
    total_months = (y - 1) * 12 + (m - 1) + months
    # Convert back to year/month
    # 0-based index for months: 0=Jan, 11=Dec
    # Year 1 starts at index 0.
    # Total months offset from year 1 Jan.
    # If total_months < 0, it's before year 1.
    
    # Let's verify the formula `y + (m + months - 1) // 12` vs `total_months` approach.
    # Example: 2024-01-31, +1 month.
    # m=1, months=1. m_new = 2.
    # y_new = 2024 + (2-1)//12 = 2024 + 0 = 2024.
    # m_new = (2-1)%12 + 1 = 1 + 1 = 2.
    # Result: 2024-02. Correct.
    
    # Example: 2024-12-15, +1 month.
    # m=12, months=1. m_new = 13.
    # y_new = 2024 + (13-1)//12 = 2024 + 1 = 2025.
    # m_new = (13-1)%12 + 1 = 0 + 1 = 1.
    # Result: 2025-01. Correct.
    
    # Example: 2024-01-31, -1 month.
    # m=1, months=-1. m_new = 0.
    # y_new = 2024 + (0-1)//12 = 2024 - 1 = 2023.
    # m_new = (0-1)%12 + 1 = 11 + 1 = 12.
    # Result: 2023-12. Correct.
    
    # Example: 2024-01-31, -13 months.
    # m=1, months=-13. m_new = -12.
    # y_new = 2024 + (-12-1)//12 = 2024 + (-13//12) = 2024 - 2 = 2022.
    # m_new = (-12-1)%12 + 1 = (-13%12) + 1 = 11 + 1 = 12.
    # Result: 2022-12.
    # Check: Jan 2024 - 13 months.
    # Jan 2024 - 1 = Dec 2023.
    # Jan 2024 - 12 = Jan 2023.
    # Jan 2024 - 13 = Dec 2022.
    # Correct.
    
    # Wait, check logic for m_new = -12.
    # m_new = -12.
    # m_new - 1 = -13.
    # -13 // 12 = -2.
    # -13 % 12 = 11.
    # y_new = y - 2.
    # m_new = 11 + 1 = 12.
    # Correct.
    
    # Wait, if m_new = -12, that means we went back 12 months from Jan?
    # m=1. months=-12. m_new = -11.
    # m_new - 1 = -12.
    # -12 // 12 = -1.
    # -12 % 12 = 0.
    # y_new = y - 1.
    # m_new = 0 + 1 = 1.
    # Result: Jan, y-1. Correct.
    
    # Wait, previously I said m_new = -12 for -13 months.
    # m=1, months=-13 -> m_new = -12.
    # Yes.
    
    # Let's check m_new = -13 (months = -14).
    # m=1, months=-14 -> m_new = -13.
    # m_new - 1 = -14.
    # -14 // 12 = -2.
    # -14 % 12 = 10.
    # y_new = y - 2.
    # m_new = 10 + 1 = 11.
    # Result: Nov, y-2.
    # Check: Jan 2024 - 14 months.
    # -12 -> Jan 2023.
    # -13 -> Dec 2022.
    # -14 -> Nov 2022.
    # Correct.
    
    # The formula holds.
    
    m_new = m + months
    y_new = y + (m_new - 1) // 12
    m_new = (m_new - 1) % 12 + 1
    
    # 4. Check year bounds
    if y_new < 1 or y_new > 9999:
        raise ValueError(f"Resulting year {y_new} out of range 1..9999")
    
    # 5. Determine max days in new month
    # calendar.monthrange returns (weekday, days)
    try:
        _, max_days = calendar.monthrange(y_new, m_new)
    except ValueError:
        # Should not happen if y_new is valid 1-9999
        raise ValueError(f"Invalid calculated date")
        
    # 6. Clamp day
    if d > max_days:
        d = max_days
        
    # 7. Format output
    return f"{y_new:04d}-{m_new:02d}-{d:02d}"
```

**Wait, Input Validation Details:**
The prompt says: "Raise ValueError if `date` is not written exactly that way (e.g. "2024-1-05", "2024/01/05")".
Regex `^\d{4}-\d{2}-\d{2}$` handles "2024-1-05" (fails length check on parts) and "2024/01/05" (fails separator).
Also "2024-00-10" (month 0) -> Regex matches, but `datetime.date` check fails.
"2024-05-00" (day 0) -> Regex matches, `datetime.date` check fails.
"0000-01-01" (year 0) -> Regex matches, `datetime.date` check fails.

Wait, `datetime.date` constructor accepts year 1. Does it accept year 0?
`datetime.date(0, 1, 1)` -> `ValueError: year 0 is out of range`.
So the constructor handles the year 0 check too.
But wait, `datetime.date` supports years 1 to 9999.
If input is "9999-12-31", it's valid.
If input is "10000-01-01", regex fails? No, regex is `\d{4}`.
"10000" is 5 digits. Regex `^\d{4}` will fail.
Wait, `^\d{4}-\d{2}-\d{2}$` matches exactly 4 digits for year.
So "10000-01-01" won't match regex.
But what if the input is "0001-01-01"? Regex matches. `datetime.date(1, 1, 1)` works.
What if input is "0999-12-31"? Regex matches. `datetime.date(999, 12, 31)` works.
Wait, "0999" is interpreted as integer 999.
Is "0999" allowed? "exactly four digits". Yes.
Is "0000" allowed? Regex matches. `datetime.date(0, ...)` fails.
So input validation is solid.

**Output Formatting:**
Prompt: "the year always with four digits, e.g. '0999-12-31'".
If result year is 999, it should be "0999".
If result year is 1, it should be "0001".
Python f-string `:04d` does this.

**One edge case to consider:**
The prompt says "The month moves by `months`, crossing year boundaries as needed; the day of the month stays the same unless the target month is shorter, in which case the result is that month's last day".
My logic: `if d > max_days: d = max_days`.
Is this correct?
Example: Jan 31 + 1 month -> Feb 28/29.
Original d=31. Max days Feb=28/29. 31 > 28 -> d=28. Correct.
Example: Jan 31 - 1 month -> Dec 31.
Original d=31. Max days Dec=31. 31 <= 31 -> d=31. Correct.
Example: Jan 30 + 1 month -> Feb 28/29.
Original d=30. Max days Feb=28/29. 30 > 28 -> d=28. Correct.
Example: Jan 29 + 1 month -> Feb 28/29.
Original d=29. Max days Feb=28/29.
If leap year (2024), max=29. 29 <= 29 -> d=29. Correct.
If non-leap (2023), max=28. 29 > 28 -> d=28. Correct.

Wait, logic check: "unless the target month is shorter".
Does "shorter" mean strictly shorter than the source month?
Or shorter than the day of the month?
Text: "the day of the month stays the same unless the target month is shorter, in which case the result is that month's last day".
This phrasing is slightly ambiguous.
Interpretation A: If `target_month_days < original_day`, clamp. (My logic).
Interpretation B: If `target_month_days < source_month_days`, clamp to `target_month_days`?
No, that would change the day even if the day is valid.
Example: Jan 30 + 1 month -> Feb. Feb is shorter than Jan.
If Interpretation B: Clamp to 28. Result Feb 28.
My logic (A): Clamp to 28 (since 30 > 28). Result Feb 28.
Example: Jan 29 + 1 month -> Feb (non-leap).
Interpretation B: Feb shorter than Jan. Clamp to 28. Result Feb 28.
My logic (A): 29 > 28. Clamp to 28. Result Feb 28.
Example: Jan 28 + 1 month -> Feb (non-leap).
Interpretation B: Feb shorter than Jan. Clamp to 28. Result Feb 28.
My logic (A): 28 <= 28. Result Feb 28.
Example: Jan 28 + 1 month -> Feb (leap).
Interpretation B: Feb shorter than Jan. Clamp to 29. Result Feb 29.
My logic (A): 28 <= 29. Result Feb 28.
Wait.
If I have Jan 28, and add 1 month to Feb (leap year).
The day is 28. Feb has 29 days.
Should it stay 28 or move to 29?
Text: "the day of the month stays the same unless the target month is shorter".
"Target month is shorter" usually implies capacity.
If target month has *more* days (or equal), day stays same.
If target month has *fewer* days, day becomes last day.
In Jan 28 -> Feb 29 (leap):
Target month (Feb) has 29 days. Source month (Jan) has 31.
Target is shorter.
Does "shorter" refer to the length of the month (31 vs 29) or the capacity relative to the current day?
Usually, "shorter" in date arithmetic context means "does not have enough days to accommodate the current day number".
However, the phrasing "unless the target month is shorter" is a bit loose.
Let's look at the examples provided.
`add_months("2024-01-31", 1) == "2024-02-29"`
Source: Jan (31 days), Day 31. Target: Feb (29 days).
Target is shorter. Day becomes 29.
`add_months("2023-01-31", 1) == "2023-02-28"`
Source: Jan (31), Day 31. Target: Feb (28).
Target shorter. Day becomes 28.
`add_months("2024-03-31", -1) == "2024-02-29"`
Source: Mar (31), Day 31. Target: Feb (29).
Target shorter. Day becomes 29.
`add_months("2024-12-15", 1) == "2025-01-15"`
Source: Dec (31), Day 15. Target: Jan (31).
Target not shorter (or equal). Day stays 15.

What about `add_months("2024-01-28", 1)`?
Source Jan 28. Target Feb 29 (leap).
Target month (29 days) is shorter than Source month (31 days).
But 28 is a valid day in Feb.
Should it stay 28 or jump to 29?
Standard behavior for `dateutil.relativedelta` or similar libraries:
Jan 28 + 1 month -> Feb 28.
It preserves the day number if possible.
If the day number is invalid in target month, it clamps to end of month.
It does *not* jump to end of month just because the target month is shorter than source month, unless the day number exceeds target capacity.
The text "unless the target month is shorter" likely is a simplified explanation for "unless the day is invalid".
"Shorter" might be interpreted as "has fewer days than the current day index".
Or it might mean "has fewer days than the source month".
If it meant "fewer days than source month", then Jan 28 -> Feb 29 would become Feb 29.
But that seems counter-intuitive for date arithmetic. Usually, you want to stay on the same day of the month.
Let's re-read carefully: "the day of the month stays the same unless the target month is shorter, in which case the result is that month's last day".
Grammatically, "target month is shorter" compares the length of the target month to something.
Shorter than what?
1. Shorter than the source month?
2. Shorter than the current day of the month? (i.e. capacity < day index).

If it means 1 (Source Month Length):
Jan 28 + 1 -> Feb (29). Feb < Jan. Result Feb 29.
Feb 28 + 1 -> Mar (31). Mar > Feb. Result Mar 28.
This seems weird. Why would Jan 28 become Feb 29?
If it means 2 (Capacity vs Day):
Jan 28 + 1 -> Feb (29). Capacity 29 >= 28. Result Feb 28.
Jan 31 + 1 -> Feb (29). Capacity 29 < 31. Result Feb 29.
This is the standard behavior (e.g. Excel `EDATE`, Python `dateutil`).
The phrasing "target month is shorter" is likely a slightly imprecise way of saying "target month doesn't have enough days".
Actually, "shorter" is an adjective describing the month. A month is shorter if it has fewer days.
But contextually, "unless the target month is shorter [than the day of the month requires?]"
Let's look at the examples again.
All examples involve day 31 moving to a month with 28 or 29 days.
In all cases, the day 31 > max_days of target.
There is no example where day < max_days but month is shorter than source.
However, standard interpretation of "add months" implies preserving the day number.
If I have Jan 15, adding 1 month should be Feb 15.
If I have Jan 30, adding 1 month to Feb (28 days) -> Feb 28.
If I have Jan 30, adding 1 month to Feb (29 days, leap) -> Feb 29? Or Feb 30? Feb 30 doesn't exist. So Feb 29.
If I have Jan 29, adding 1 month to Feb (28 days) -> Feb 28.
If I have Jan 29, adding 1 month to Feb (29 days) -> Feb 29.
This logic (clamping day to max_days) is robust and standard.
I will stick to `if d > max_days: d = max_days`.

Wait, what if `months` is negative?
`add_months("2024-03-31", -1)` -> "2024-02-29".
Source Mar 31. Target Feb 29.
Day 31 > 29. Clamp to 29.
Correct.

What about `add_months("2024-03-30", -1)`?
Source Mar 30. Target Feb 29.
Day 30 > 29. Clamp to 29.
Is this correct?
Mar 30 - 1 month = Feb 28/29?
Mar 30 is the 30th day. Feb doesn't have 30 days.
So it should clamp to 29.
Seems consistent.

Let's check the constraints again.
"Any standard-library module may be used."
"Raise ValueError if ... result's year falls outside 1..9999."

One detail: `datetime.date` validation.
If I parse "2024-01-31", I get `datetime.date(2024, 1, 31)`.
Then I calculate `new_year`, `new_month`.
Then I check bounds.
Then I get `max_days`.
Then I clamp `d`.
Then I format.
Is it possible that `d` was valid in source, but after clamping, the date is valid? Yes.
Is it possible that clamping is not needed? Yes.
Is it possible that the clamped date is invalid? No, because `max_days` is the valid limit.

Wait, input validation: "if it is not a real date (e.g. "2023-02-29", "2024-13-01", "2024-04-31", "2024-00-10", "2024-05-00", "0000-01-01")".
My code uses `datetime.date(y, m, d)` which raises ValueError for all these.
Wait, "2024-00-10" -> month 0. `datetime.date` raises ValueError.
"2024-05-00" -> day 0. `datetime.date` raises ValueError.
"0000-01-01" -> year 0. `datetime.date` raises ValueError.
"2024-