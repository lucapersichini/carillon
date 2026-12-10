```python
def longest_ones_after_flip(n: int, width: int) -> int:
    """
    Given a non-negative integer n represented as a binary word of exactly width bits,
    return the length of the longest run of consecutive 1 bits after flipping at most one 0 bit to 1.
    
    Args:
        n: A non-negative integer representing the binary word.
        width: The number of bits in the binary word.
    
    Returns:
        The length of the longest run of consecutive 1 bits after at most one flip.
    
    Raises:
        ValueError: If width < 1, n < 0, or n >= 2**width.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    if n < 0:
        raise ValueError("n must be non-negative")
    if n >= (1 << width):
        raise ValueError("n does not fit in width bits")
    
    # Extract the bits of n as a list, where index 0 is the least significant bit
    bits = []
    for i in range(width):
        bits.append((n >> i) & 1)
    
    # Now we have bits[0] (LSB) to bits[width-1] (MSB)
    # We want to find the longest run of consecutive 1s after flipping at most one 0.
    
    # Approach: Find all groups of consecutive 1s separated by 0s.
    # Then consider merging two adjacent groups by flipping the single 0 between them.
    # Also consider flipping a 0 that is adjacent to only one group (extending that group by 1).
    # Also consider the case where there are no 0s (all 1s).
    
    # Let's collect the lengths of consecutive 1-segments and their positions.
    # We'll iterate through the bits and identify segments of 1s and 0s.
    
    # Build a list of (start_index, length) for each segment of 1s, where start_index is the position of the first bit in the segment.
    # Also track the positions of 0s.
    
    # Actually, let's think differently. We can use a sliding window approach or precompute prefix/suffix information.
    
    # Alternative approach: For each position, compute the length of consecutive 1s ending at that position (going left) and starting at that position (going right).
    # Then for each 0 bit, the potential longest run through that bit would be left_run[i-1] + 1 + right_run[i+1] (if i is a 0).
    # For a 1 bit, the longest run containing it is just the total run it belongs to, but we don't need to flip.
    
    # Let's compute left[i] = number of consecutive 1s ending at position i (going towards lower indices)
    # and right[i] = number of consecutive 1s starting at position i (going towards higher indices).
    
    left = [0] * width
    right = [0] * width
    
    # Compute left array
    if bits[0] == 1:
        left[0] = 1
    else:
        left[0] = 0
    
    for i in range(1, width):
        if bits[i] == 1:
            left[i] = left[i - 1] + 1
        else:
            left[i] = 0
    
    # Compute right array
    if bits[width - 1] == 1:
        right[width - 1] = 1
    else:
        right[width - 1] = 0
    
    for i in range(width - 2, -1, -1):
        if bits[i] == 1:
            right[i] = right[i + 1] + 1
        else:
            right[i] = 0
    
    # Now, the longest run without any flip is max(right[i]) for all i where bits[i] == 1, or 0 if no 1s exist.
    # With one flip, for each position i where bits[i] == 0, we can potentially get left[i-1] + 1 + right[i+1] if i-1 and i+1 are valid.
    # But we need to handle boundary conditions.
    
    # Initialize answer with the best run without flipping (or if no 0s exist, we can't flip anything useful, but we can still return the max run)
    # Actually, if all bits are 1, we return width.
    
    # Let's compute the max run without flipping
    max_run_no_flip = 0
    for i in range(width):
        if bits[i] == 1:
            # The run containing position i has length right[i] (if we look at the start of the run)
            # Actually, right[i] gives the length of the run starting at i going right.
            # The total run length for the segment containing i is not directly right[i] unless i is the start.
            # Let's just use right[i] for positions where bits[i]==1 and bits[i-1]==0 (or i==0), i.e., the start of a run.
            pass
    
    # Better: max_run_no_flip = max(right[i] for i in range(width) if bits[i] == 1 and (i == 0 or bits[i-1] == 0))
    # Or simply: max_run_no_flip = max(right[i] for i in range(width) if bits[i] == 1) if any bits are 1, else 0
    # Wait, right[i] for a 1-bit gives the length of the run starting at i. The maximum such value over all i where bits[i]==1 and it's the start of a run gives the longest run.
    # But right[i] for a non-start position is smaller. So max(right[i] for i where bits[i]==1) might not give the right answer if we pick a non-start.
    # Actually, right[i] is the length of consecutive 1s starting at i. So if i is in the middle of a run, right[i] is smaller than the full run length.
    # The full run length is right[j] where j is the start of the run. So we need to find max right[j] for j being the start of a run.
    
    # Let's just compute it properly:
    max_run_no_flip = 0
    i = 0
    while i < width:
        if bits[i] == 1:
            # Find the end of this run
            j = i
            while j < width and bits[j] == 1:
                j += 1
            run_len = j - i
            max_run_no_flip = max(max_run_no_flip, run_len)
            i = j
        else:
            i += 1
    
    # If there are no 1s, max_run_no_flip is 0.
    
    # Now consider flipping one 0.
    # For each 0 at position k, the potential run through k is:
    # left_part = left[k-1] if k > 0 else 0
    # right_part = right[k+1] if k < width - 1 else 0
    # total = left_part + 1 + right_part
    
    # But we need to be careful: if k=0, left_part=0. If k=width-1, right_part=0.
    
    max_run_with_flip = 0
    
    for k in range(width):
        if bits[k] == 0:
            left_part = left[k - 1] if k > 0 else 0
            right_part = right[k + 1] if k < width - 1 else 0
            total = left_part + 1 + right_part
            max_run_with_flip = max(max_run_with_flip, total)
    
    # The answer is the maximum of max_run_no_flip and max_run_with_flip.
    # But wait: if max_run_no_flip is already the full width (all 1s), we can't flip anything to make it longer, so we return width.
    # If there are no 0s, max_run_with_flip would be 0 (since no k has bits[k]==0), so we return max_run_no_flip.
    # If there are 0s, we take the max.
    
    # However, there's a subtlety: if the entire word is 0s, max_run_no_flip=0, and flipping one 0 gives 1.
    
    return max(max_run_no_flip, max_run_with_flip)
```