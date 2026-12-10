```python
def windows(iterable, size: int, step: int = 1):
    if size < 1:
        raise ValueError("size must be >= 1")
    if step < 1:
        raise ValueError("step must be >= 1")
    
    it = iter(iterable)
    
    def _window_generator():
        # We need to collect items for the first window
        # Read exactly 'size' items for the first window
        first_window = []
        for _ in range(size):
            try:
                item = next(it)
                first_window.append(item)
            except StopIteration:
                # Not enough items for even one window
                return
        
        yield tuple(first_window)
        
        # Now for subsequent windows, we need to skip 'step - size' items
        # and then read 'size' more items
        skip = step - size
        
        while True:
            # Skip 'skip' items
            for _ in range(skip):
                try:
                    next(it)
                except StopIteration:
                    # Ran out of items while skipping, no more complete windows
                    return
            
            # Read 'size' items for the next window
            window = []
            for _ in range(size):
                try:
                    item = next(it)
                    window.append(item)
                except StopIteration:
                    # Not enough items for a complete window
                    return
            
            yield tuple(window)
    
    return _window_generator()
```