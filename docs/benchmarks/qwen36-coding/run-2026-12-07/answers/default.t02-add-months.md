```python
import re
from datetime import datetime, timedelta


def add_months(date: str, months: int) -> str:
    # Validate the input date format
    if not isinstance(date, str):
        raise ValueError("date must be a string")
    
    # Check exact format: YYYY-MM-DD with exactly 4 digits, dash, 2 digits, dash, 2 digits
    pattern = r'^\d{4}-\d{2}-\d{2}$'
    if not re.match(pattern, date):
        raise ValueError("date must be in YYYY-MM-DD format with exactly 4, 2, and 2 digits")
    
    # Parse the date
    try:
        dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError("date is not a valid date")
    
    # Check year range
    if dt.year < 1 or dt.year > 9999:
        raise ValueError("year must be between 1 and 9999")
    
    # Extract components
    year = dt.year
    month = dt.month
    day = dt.day
    
    # Calculate the new month and year
    # Total months from year 0
    total_months = year * 12 + (month - 1) + months
    
    # Convert back to year and month
    # Handle negative total_months carefully
    if total_months < 0:
        # For negative values, we need to be careful
        # total_months can be negative, so we compute year and month
        # year = total_months // 12, but this rounds toward negative infinity
        # Let's use divmod which also rounds toward negative infinity
        year, month_remainder = divmod(total_months, 12)
        # month_remainder is in range [0, 11] for positive, but for negative it's also in [0, 11]
        # Actually, divmod(-1, 12) = (-1, 11), divmod(-13, 12) = (-2, 11)
        # So month_remainder is always in [0, 11]
        # month = month_remainder + 1
        month = month_remainder + 1
        # year is already computed
    else:
        year, month_remainder = divmod(total_months, 12)
        month = month_remainder + 1
    
    # Now adjust year: since we used divmod, year is correct
    # But we need to ensure year is in range 1..9999
    if year < 1 or year > 9999:
        raise ValueError("result year falls outside 1..9999")
    
    # Now we need to handle the day: if the target month doesn't have enough days, use the last day
    # Find the last day of the target month
    if month == 12:
        next_month = 1
        next_year = year + 1
    else:
        next_month = month + 1
        next_year = year
    
    # Create a date for the first day of the next month, then subtract one day to get last day of current month
    try:
        last_day_of_month = datetime(next_year, next_month, 1) - timedelta(days=1)
    except ValueError:
        raise ValueError("invalid date during calculation")
    
    max_day = last_day_of_month.day
    
    # Clamp the day to the maximum day of the target month
    if day > max_day:
        day = max_day
    
    # Create the final date
    try:
        result_dt = datetime(year, month, day)
    except ValueError:
        raise ValueError("invalid result date")
    
    # Format the result
    return result_dt.strftime("%Y-%m-%d")
```