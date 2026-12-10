```python
import datetime
import re


def _parse_field(expr: str, field_name: str, min_val: int, max_val: int, name_map: dict = None) -> set:
    """
    Parse a single cron field and return a set of matching integer values.
    
    Args:
        expr: The field expression string
        field_name: Name of the field for error messages
        min_val: Minimum valid value
        max_val: Maximum valid value
        name_map: Optional mapping of names to values (e.g., {'JAN': 1, 'FEB': 2, ...})
    
    Returns:
        A set of integers that match the field
    """
    if name_map is None:
        name_map = {}
    
    result = set()
    items = expr.split(',')
    
    for item in items:
        if not item:
            raise ValueError(f"Empty item in {field_name} field")
        
        # Check for step
        if '/' in item:
            parts = item.split('/')
            if len(parts) != 2:
                raise ValueError(f"Invalid step expression in {field_name} field: {item}")
            range_part, step_part = parts
            
            if not step_part:
                raise ValueError(f"Missing step value in {field_name} field: {item}")
            
            try:
                step = int(step_part)
            except ValueError:
                raise ValueError(f"Invalid step value in {field_name} field: {step_part}")
            
            if step <= 0:
                raise ValueError(f"Step must be >= 1 in {field_name} field: {step}")
            
            # Parse the range part
            if range_part == '*':
                start = min_val
                end = max_val
            elif '-' in range_part:
                range_items = range_part.split('-')
                if len(range_items) != 2:
                    raise ValueError(f"Invalid range in {field_name} field: {range_part}")
                start_str, end_str = range_items
                start = _resolve_value(start_str, field_name, min_val, max_val, name_map)
                end = _resolve_value(end_str, field_name, min_val, max_val, name_map)
                if start > end:
                    raise ValueError(f"Start > end in range in {field_name} field: {range_part}")
            else:
                raise ValueError(f"Step requires a range or wildcard in {field_name} field: {item}")
            
            # Generate values
            current = start
            while current <= end:
                result.add(current)
                current += step
        elif item == '*':
            result.update(range(min_val, max_val + 1))
        elif '-' in item:
            range_items = item.split('-')
            if len(range_items) != 2:
                raise ValueError(f"Invalid range in {field_name} field: {item}")
            start_str, end_str = range_items
            start = _resolve_value(start_str, field_name, min_val, max_val, name_map)
            end = _resolve_value(end_str, field_name, min_val, max_val, name_map)
            if start > end:
                raise ValueError(f"Start > end in range in {field_name} field: {item}")
            result.update(range(start, end + 1))
        else:
            val = _resolve_value(item, field_name, min_val, max_val, name_map)
            result.add(val)
    
    return result


def _resolve_value(val_str: str, field_name: str, min_val: int, max_val: int, name_map: dict) -> int:
    """Resolve a single value string to an integer."""
    if not val_str:
        raise ValueError(f"Empty value in {field_name} field")
    
    # Check if it's a name
    if name_map and val_str.upper() in name_map:
        val = name_map[val_str.upper()]
    else:
        try:
            val = int(val_str)
        except ValueError:
            raise ValueError(f"Invalid value in {field_name} field: {val_str}")
    
    if val < min_val or val > max_val:
        raise ValueError(f"Value {val} out of range [{min_val}, {max_val}] in {field_name} field")
    
    return val


def _parse_cron_expr(expr: str):
    """
    Parse a 5-field cron expression and return the parsed fields.
    
    Returns:
        A tuple (minutes, hours, days_of_month, months, days_of_week, dom_is_star, dow_is_star)
        where dom_is_star and dow_is_star indicate if the respective field is exactly "*"
    """
    # Split by whitespace and filter out empty strings
    fields = expr.split()
    
    if len(fields) != 5:
        raise ValueError(f"Cron expression must have exactly 5 fields, got {len(fields)}")
    
    minute_str, hour_str, dom_str, month_str, dow_str = fields
    
    # Define name maps for months and days
    month_names = {
        'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6,
        'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12
    }
    
    day_names = {
        'SUN': 0, 'MON': 1, 'TUE': 2, 'WED': 3, 'THU': 4, 'FRI': 5, 'SAT': 6
    }
    
    # Parse each field
    minutes = _parse_field(minute_str, 'minute', 0, 59)
    hours = _parse_field(hour_str, 'hour', 0, 23)
    days_of_month = _parse_field(dom_str, 'day of month', 1, 31)
    months = _parse_field(month_str, 'month', 1, 12, month_names)
    days_of_week = _parse_field(dow_str, 'day of week', 0, 7, day_names)
    
    # Normalize day of week: 7 -> 0 (both represent Sunday)
    normalized_dow = set()
    for d in days_of_week:
        if d == 7:
            normalized_dow.add(0)
        else:
            normalized_dow.add(d)
    days_of_week = normalized_dow
    
    # Check if dom and dow are exactly "*"
    dom_is_star = (dom_str.strip() == '*')
    dow_is_star = (dow_str.strip() == '*')
    
    return minutes, hours, days_of_month, months, days_of_week, dom_is_star, dow_is_star


def matches(expr: str, when: datetime.datetime) -> bool:
    """
    Check if a datetime matches a 5-field cron expression.
    
    Args:
        expr: A 5-field cron expression
        when: A datetime (seconds and microseconds are ignored)
    
    Returns:
        True if the datetime matches the expression
    """
    minutes, hours, days_of_month, months, days_of_week, dom_is_star, dow_is_star = _parse_cron_expr(expr)
    
    # Ignore seconds and microseconds
    minute = when.minute
    hour = when.hour
    day = when.day
    month = when.month
    # weekday() returns 0 for Monday, 6 for Sunday
    # cron uses 0 for Sunday, 1 for Monday, ..., 6 for Saturday
    # Convert: cron_dow = (when.weekday() + 1) % 7
    cron_dow = (when.weekday() + 1) % 7
    
    # Check minute, hour, month
    if minute not in minutes:
        return False
    if hour not in hours:
        return False
    if month not in months:
        return False
    
    # Check day logic
    dom_matches = day in days_of_month
    dow_matches = cron_dow in days_of_week
    
    if dom_is_star and dow_is_star:
        # Both are *, so any day matches (already checked dom and dow ranges implicitly)
        return True
    elif dom_is_star:
        # Only dow matters
        return dow_matches
    elif dow_is_star:
        # Only dom matters
        return dom_matches
    else:
        # Neither is *, so either must match
        return dom_matches or dow_matches


def next_run(expr: str, after: datetime.datetime) -> datetime.datetime:
    """
    Find the earliest datetime strictly later than `after` that matches the cron expression.
    
    Args:
        expr: A 5-field cron expression
        after: A datetime (seconds and microseconds are ignored)
    
    Returns:
        The earliest matching datetime strictly after `after`, with second and microsecond 0
    
    Raises:
        ValueError: If no matching datetime is found within 366 days
    """
    minutes, hours, days_of_month, months, days_of_week, dom_is_star, dow