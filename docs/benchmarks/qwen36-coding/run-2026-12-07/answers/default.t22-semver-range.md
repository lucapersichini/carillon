```python
import re


def _parse_prerelease_identifier(s: str) -> tuple:
    """
    Parse a single prerelease identifier.
    Returns (is_numeric, value) where value is int if numeric, str otherwise.
    Raises ValueError if invalid.
    """
    if not s:
        raise ValueError("Empty prerelease identifier")
    
    # Check if all digits
    if s.isdigit():
        # Must not have leading zeros unless it's just "0"
        if len(s) > 1 and s[0] == '0':
            raise ValueError(f"Numeric prerelease identifier has leading zero: {s}")
        return (True, int(s))
    else:
        # Must be ASCII letters, digits, and hyphens
        if not re.match(r'^[A-Za-z0-9\-]+$', s):
            raise ValueError(f"Invalid prerelease identifier: {s}")
        return (False, s)


def _parse_full_version(version: str) -> tuple:
    """
    Parse a full semantic version string.
    Returns (major, minor, patch, prerelease_identifiers_or_None)
    where prerelease_identifiers is a list of (is_numeric, value) tuples or None.
    Raises ValueError if malformed.
    """
    if not version:
        raise ValueError("Empty version string")
    
    # Split into version part and prerelease part
    if '-' in version:
        # Find the first hyphen that separates version from prerelease
        # But we need to be careful: the version part is MAJOR.MINOR.PATCH
        # which doesn't contain hyphens. So split on the first hyphen.
        idx = version.index('-')
        version_part = version[:idx]
        prerelease_part = version[idx+1:]
    else:
        version_part = version
        prerelease_part = None
    
    # Parse version part: MAJOR.MINOR.PATCH
    parts = version_part.split('.')
    if len(parts) != 3:
        raise ValueError(f"Version part must have exactly 3 components: {version_part}")
    
    major_str, minor_str, patch_str = parts
    
    # Validate each component: integer without leading zeros
    for name, s in [("MAJOR", major_str), ("MINOR", minor_str), ("PATCH", patch_str)]:
        if not s.isdigit():
            raise ValueError(f"{name} is not a valid integer: {s}")
        if len(s) > 1 and s[0] == '0':
            raise ValueError(f"{name} has leading zero: {s}")
    
    major = int(major_str)
    minor = int(minor_str)
    patch = int(patch_str)
    
    # Parse prerelease
    if prerelease_part is not None:
        if not prerelease_part:
            raise ValueError("Empty prerelease part after hyphen")
        identifiers = prerelease_part.split('.')
        parsed_identifiers = []
        for ident in identifiers:
            is_numeric, value = _parse_prerelease_identifier(ident)
            parsed_identifiers.append((is_numeric, value))
        return (major, minor, patch, parsed_identifiers)
    else:
        return (major, minor, patch, None)


def _compare_prerelease(a_ids: list, b_ids: list) -> int:
    """
    Compare two prerelease identifier lists.
    Returns -1, 0, or 1.
    """
    # Compare identifier by identifier
    for i in range(min(len(a_ids), len(b_ids))):
        a_is_num, a_val = a_ids[i]
        b_is_num, b_val = b_ids[i]
        
        # Numeric identifiers are always lower than non-numeric
        if a_is_num and not b_is_num:
            return -1
        if not a_is_num and b_is_num:
            return 1
        
        # Both numeric: compare numerically
        if a_is_num and b_is_num:
            if a_val < b_val:
                return -1
            elif a_val > b_val:
                return 1
        # Both non-numeric: compare as strings (ASCII order)
        else:
            if a_val < b_val:
                return -1
            elif a_val > b_val:
                return 1
    
    # If one is a prefix of the other, the shorter one is lower
    if len(a_ids) < len(b_ids):
        return -1
    elif len(a_ids) > len(b_ids):
        return 1
    else:
        return 0


def compare(a: str, b: str) -> int:
    """
    Compare two semantic versions.
    Returns -1 if a < b, 0 if a == b, 1 if a > b.
    Raises ValueError if either version is malformed.
    """
    a_parsed = _parse_full_version(a)
    b_parsed = _parse_full_version(b)
    
    a_major, a_minor, a_patch, a_pre = a_parsed
    b_major, b_minor, b_patch, b_pre = b_parsed
    
    # Compare MAJOR, MINOR, PATCH numerically
    for a_val, b_val in [(a_major, b_major), (a_minor, b_minor), (a_patch, b_patch)]:
        if a_val < b_val:
            return -1
        elif a_val > b_val:
            return 1
    
    # If equal, compare prerelease
    # A version with prerelease is lower than one without
    if a_pre is None and b_pre is None:
        return 0
    if a_pre is not None and b_pre is None:
        return -1
    if a_pre is None and b_pre is not None:
        return 1
    
    # Both have prerelease: compare identifier by identifier
    return _compare_prerelease(a_pre, b_pre)


def _parse_range_version(version_str: str) -> tuple:
    """
    Parse a version that may be a full version or a partial version (with wildcards).
    For partial versions, returns (major, minor, patch, is_partial, wildcard_parts)
    where wildcard_parts is a list of booleans indicating which parts are wildcards.
    For full versions, returns (major, minor, patch, False, []).
    """
    parts = version_str.split('.')
    num_parts = len(parts)
    
    if num_parts < 1 or num_parts > 3:
        raise ValueError(f"Invalid version format: {version_str}")
    
    wildcard_parts = []
    numeric_parts = []
    
    for i, part in enumerate(parts):
        if part in ('x', 'X', '*'):
            wildcard_parts.append(True)
            numeric_parts.append(None)
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid version part: {part}")
            if len(part) > 1 and part[0] == '0':
                raise ValueError(f"Version part has leading zero: {part}")
            wildcard_parts.append(False)
            numeric_parts.append(int(part))
    
    # Check that wildcards only appear after wildcards
    seen_wildcard = False
    for wp in wildcard_parts:
        if wp:
            seen_wildcard = True
        elif seen_wildcard:
            raise ValueError(f"Number after wildcard in version: {version_str}")
    
    # Pad to 3 parts
    while len(numeric_parts) < 3:
        numeric_parts.append(0)
        wildcard_parts.append(False)
    
    is_partial = any(wildcard_parts)
    return (numeric_parts[0], numeric_parts[1], numeric_parts[2], is_partial, wildcard_parts)


def _version_from_partial(partial: tuple) -> tuple:
    """
    Given a partial version tuple (major, minor, patch, is_partial, wildcard_parts),
    return a full version tuple (major, minor, patch, None) for the lower bound.
    """
    major, minor, patch, is_partial, wildcard_parts = partial
    return (major, minor, patch, None)


def _upper_bound_from_partial(partial: tuple) -> tuple:
    """
    Given a partial version tuple, compute the upper bound (exclusive).
    For "1.x", upper bound is 2.0.0.
    For "1.2.x", upper bound is 1.3.0.
    For "*", upper bound is None (no upper bound).
    """
    major, minor, patch, is_partial, wildcard_parts = partial
    
    if wildcard_parts[0]:
        # "*" or "x" or "*" -> no upper bound
        return None
    
    if wildcard_parts[1]:
        # "1.x" or "1.x.x" -> bump minor
        return (major, minor + 1, 0, None)
    
    if wildcard_parts[2]:
        # "1.2.x" -> bump patch
        return (major, minor, patch + 1, None)
    
    # No wildcards, this is a full version
    return (major, minor, patch + 1, None)


def _upper_bound_from_caret(version: tuple) -> tuple:
   