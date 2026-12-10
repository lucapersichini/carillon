```python
import json
import re


def _decode_token(token: str) -> str:
    """Decode a JSON Pointer token according to RFC 6901."""
    if not token:
        return ""
    # Check for invalid tilde sequences
    i = 0
    while i < len(token):
        if token[i] == '~':
            if i + 1 >= len(token):
                raise ValueError(f"Invalid tilde at end of token: {token}")
            if token[i + 1] not in ('0', '1'):
                raise ValueError(f"Invalid tilde escape in token: {token}")
            i += 2
        else:
            i += 1
    # Now decode
    result = token.replace('~1', '/').replace('~0', '~')
    return result


def _parse_pointer(pointer: str) -> list:
    """Parse and validate a JSON Pointer string, returning a list of decoded tokens."""
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"Pointer must start with '/' or be empty: {pointer}")
    # Split by "/" - the first element will be empty string before the first "/"
    parts = pointer.split("/")
    # parts[0] should be "" because pointer starts with "/"
    if parts[0] != "":
        raise ValueError(f"Pointer must start with '/' or be empty: {pointer}")
    # The rest are the tokens
    tokens = parts[1:]
    # Decode each token
    decoded = []
    for token in tokens:
        decoded.append(_decode_token(token))
    return decoded


def _validate_list_token(token: str) -> None:
    """Validate that a token is a valid list index or '-'."""
    if token == "-":
        return
    if not token:
        raise ValueError(f"Empty token is not a valid list index: {token}")
    # Must be digits without leading zero
    if not token.isdigit():
        raise ValueError(f"Token is not a valid list index: {token}")
    # Check for leading zero: "0" is ok, "01" is not
    if len(token) > 1 and token[0] == '0':
        raise ValueError(f"Token has leading zero: {token}")


def _walk_to_parent(doc, tokens: list):
    """Walk to the parent of the final token. Returns (parent, last_token)."""
    if not tokens:
        raise ValueError("Cannot get parent of root pointer")
    parent = doc
    for token in tokens[:-1]:
        if isinstance(parent, dict):
            if token not in parent:
                raise KeyError(f"Key not found: {token}")
            parent = parent[token]
        elif isinstance(parent, list):
            _validate_list_token(token)
            if token == "-":
                raise IndexError("Cannot walk to parent using '-' on a list")
            idx = int(token)
            if idx >= len(parent):
                raise IndexError(f"Index {idx} out of range for list of length {len(parent)}")
            parent = parent[idx]
        else:
            raise TypeError(f"Cannot navigate into {type(parent).__name__}")
    last_token = tokens[-1]
    return parent, last_token


def pointer_get(doc, pointer: str):
    """Return the value the pointer refers to."""
    tokens = _parse_pointer(pointer)
    if not tokens:
        return doc
    current = doc
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise KeyError(f"Key not found: {token}")
            current = current[token]
        elif isinstance(current, list):
            _validate_list_token(token)
            if token == "-":
                raise IndexError("Cannot access element using '-' in pointer_get")
            idx = int(token)
            if idx >= len(current):
                raise IndexError(f"Index {idx} out of range for list of length {len(current)}")
            current = current[idx]
        else:
            raise TypeError(f"Cannot navigate into {type(current).__name__}")
    return current


def pointer_set(doc, pointer: str, value):
    """Store value at the pointer, modifying doc in place. Returns doc."""
    if pointer == "":
        return value
    tokens = _parse_pointer(pointer)
    if not tokens:
        return value
    parent, last_token = _walk_to_parent(doc, tokens)
    if isinstance(parent, dict):
        parent[last_token] = value
    elif isinstance(parent, list):
        _validate_list_token(last_token)
        if last_token == "-":
            parent.append(value)
        else:
            idx = int(last_token)
            if idx > len(parent):
                raise IndexError(f"Index {idx} out of range for list of length {len(parent)}")
            if idx == len(parent):
                parent.append(value)
            else:
                parent[idx] = value
    else:
        raise TypeError(f"Cannot set on {type(parent).__name__}")
    return doc


def pointer_remove(doc, pointer: str):
    """Delete the value from its parent and return it. Raises ValueError if pointer is empty."""
    if pointer == "":
        raise ValueError("Cannot remove root pointer")
    tokens = _parse_pointer(pointer)
    if not tokens:
        raise ValueError("Cannot remove root pointer")
    parent, last_token = _walk_to_parent(doc, tokens)
    if isinstance(parent, dict):
        if last_token not in parent:
            raise KeyError(f"Key not found: {last_token}")
        return parent.pop(last_token)
    elif isinstance(parent, list):
        _validate_list_token(last_token)
        if last_token == "-":
            raise IndexError("Cannot remove using '-' on a list")
        idx = int(last_token)
        if idx >= len(parent):
            raise IndexError(f"Index {idx} out of range for list of length {len(parent)}")
        return parent.pop(idx)
    else:
        raise TypeError(f"Cannot remove from {type(parent).__name__}")
```