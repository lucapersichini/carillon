The problem asks us to find the length of the longest consecutive sequence of 1s in a binary representation of a non-negative integer `n`, where the binary representation is constrained to have exactly `width` bits. We are allowed to flip at most one '0' bit to a '1' bit within the range of bits 0 to `width`-1. If `n` is larger than what can fit in `width` bits, or if `width` is less than 1, we should raise a `ValueError`.

Let's break down the requirements:
1.  **Input validation**:
    *   `width < 1`: Raise `ValueError`.
    *   `n < 0`: Raise `ValueError`.
    *   `n >= 2**width`: Raise `ValueError`.
    *   Note: `n` is treated as a binary word of exactly `width` bits. If `n` has fewer bits, higher bits are 0. If `n` has more bits (impossible by constraint check, but conceptually), we only care about the lower `width` bits. Wait, the constraint check `n >= 2**width` ensures `n` fits.
    *   The problem statement says "Positions width and above do not belong to the word". This implies we strictly work within the range $[0, width-1]$.

2.  **Logic**:
    *   We need to represent `n` as a sequence of bits of length `width`.
    *   We want to find the longest run of 1s after flipping at most one 0 to 1.
    *   This is a classic variation of the "longest consecutive 1s with at most one flip" problem, but with a fixed length constraint and specific input format.

    Let's visualize the bits.
    Example: `n = 0b1011100111`, `width = 10`.
    Bits (LSB at index 0):
    Index: 0 1 2 3 4 5 6 7 8 9
    Value: 1 1 0 0 1 1 1 0 1 0
    Wait, let's re-read carefully. "bit 0 being the least significant".
    $n = 0b1011100111_2$?
    Let's parse the example input `0b1011100111`.
    Binary string: `1011100111`.
    Usually, `0b...` notation writes MSB on left.
    So, index 9 is 1, index 8 is 0, index 7 is 1, index 6 is 1, index 5 is 1, index 4 is 0, index 3 is 0, index 2 is 1, index 1 is 1, index 0 is 1.
    Let's check the example description: "flip bit 8".
    If bit 8 is flipped, it becomes 1.
    Original bits (LSB 0):
    0: 1
    1: 1
    2: 1
    3: 0
    4: 0
    5: 1
    6: 1
    7: 1
    8: 0  <-- flip this
    9: 1
    Wait, the example says `0b1011100111`.
    Let's convert that integer to binary.
    $1 \cdot 2^9 + 0 \cdot 2^8 + 1 \cdot 2^7 + 1 \cdot 2^6 + 1 \cdot 2^5 + 0 \cdot 2^4 + 0 \cdot 2^3 + 1 \cdot 2^2 + 1 \cdot 2^1 + 1 \cdot 2^0$
    $512 + 0 + 128 + 64 + 32 + 0 + 0 + 4 + 2 + 1 = 743$.
    Binary: `1011100111`.
    Indices (from right, 0-indexed):
    0: 1
    1: 1
    2: 1
    3: 0
    4: 0
    5: 1
    6: 1
    7: 1
    8: 0
    9: 1
    If we flip bit 8 (which is 0), it becomes 1.
    Sequence of bits: 1, 1, 0, 0, 1, 1, 1, 1, 1, 1 (indices 0 to 9).
    Wait, bit 8 is at index 8.
    Bits:
    0: 1
    1: 1
    2: 1
    3: 0
    4: 0
    5: 1
    6: 1
    7: 1
    8: 0 -> 1
    9: 1
    Sequence: 1, 1, 1, 0, 0, 1, 1, 1, 1, 1.
    Longest run of 1s:
    Indices 0-2: length 3.
    Indices 5-9: length 5.
    Wait, index 8 is now 1. Index 9 is 1. Index 7 is 1. Index 6 is 1. Index 5 is 1.
    So indices 5, 6, 7, 8, 9 are all 1. That is a run of length 5.
    Indices 0, 1, 2 are 1. Length 3.
    Max is 5.
    Example output says 5. Correct.

    Another example: `longest_ones_after_flip(0b0111, 4)`.
    $n = 7$ (binary 0111).
    Bits:
    0: 1
    1: 1
    2: 1
    3: 0
    Flip bit 3 -> 1.
    Bits: 1, 1, 1, 1.
    Run length 4.
    Output 4. Correct.

    Another example: `longest_ones_after_flip(0b1111, 4)`.
    $n = 15$.
    Bits: 1, 1, 1, 1.
    No 0s to flip.
    Max run 4.
    Output 4. Correct.

    Another example: `longest_ones_after_flip(0, 3)`.
    $n = 0$.
    Bits: 0, 0, 0.
    Flip any bit to 1.
    Result: 1, 0, 0 or 0, 1, 0 or 0, 0, 1.
    Max run 1.
    Output 1. Correct.

3.  **Algorithm Design**:
    Since `width` can be large (hundreds of bits), we cannot iterate bit by bit if `width` was extremely large (like $10^9$), but for "hundreds of bits", iterating is fine. Wait, "hundreds of bits" usually means $O(width)$ is acceptable. If `width` was $10^{18}$, we would need a different approach, but typically "hundreds" implies something small enough to process linearly or logarithmically. However, `n` is an integer, so extracting bits takes time proportional to number of bits.
    
    Actually, Python handles large integers automatically.
    We can iterate through the bits.
    
    A standard approach for "Longest consecutive 1s with at most one 0 flip" is:
    Maintain a window of bits. Expand right, shrink left when we encounter more than one 0.
    However, the bits are fixed in a range $[0, width-1]$.
    We can iterate from bit 0 to bit `width`-1.
    
    Let's store the bits in a list or just process them.
    Actually, we don't need to store them. We can process `n` bit by bit.
    But `n` is given as an integer.
    We can extract bits using `(n >> i) & 1`.
    Since `width` is up to maybe a few hundred, doing this in a loop is perfectly fine. $O(width)$.
    
    Let's refine the sliding window approach.
    We are looking for a sub-segment of bits within indices $[0, width-1]$ such that the number of zeros in that segment is $\le 1$, and we maximize the length of the segment.
    Wait, if we flip a 0, it becomes 1. So a segment with 1 zero becomes a segment of all 1s. A segment with 0 zeros is already all 1s.
    So yes, we need to find the longest sub-segment of bits in the range $[0, width-1]$ that contains at most 1 zero.
    
    Wait, strictly speaking, the bits are indexed $0$ to $width-1$.
    If `n` has bits set at positions $\ge width$, that's an error (checked).
    If `n` has bits 0 at positions $\ge width$ (which are implicit), we don't care because they are outside the word.
    
    So the problem reduces to:
    Given a bit sequence $b_0, b_1, \dots, b_{width-1}$ where $b_i = (n >> i) \& 1$, find the maximum length of a contiguous subarray containing at most one 0.
    
    Let's verify this logic.
    If we find a subarray of length $L$ with 0 zeros, it's a run of 1s of length $L$.
    If we find a subarray of length $L$ with 1 zero, we can flip that zero to get a run of 1s of length $L$.
    If we find a subarray with > 1 zeros, we can't make it all 1s with 1 flip.
    So yes, "longest subarray with at most 1 zero" is the correct interpretation.
    
    Wait, there's a boundary condition.
    If the whole word is 0s (e.g., `n=0`, `width=3`), the subarray with at most 1 zero could be length 1 (just a single bit, which is 0, flip it to 1).
    Wait, if the subarray is all 0s, length $L$, it has $L$ zeros. We can only flip 1. So max length is 1.
    The logic holds: a subarray of length $L$ with $k$ zeros is valid if $k \le 1$.
    If the subarray is all zeros, $k=L$. So valid only if $L \le 1$.
    So for `n=0`, `width=3`, bits are 0,0,0.
    Subarrays:
    [0] -> 1 zero -> valid, length 1.
    [0, 0] -> 2 zeros -> invalid.
    So max length 1. Correct.
    
    Wait, what if `width` is large but `n` is small?
    e.g., `n=1`, `width=10`.
    Bits: 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 (LSB at 0).
    Wait, bit 0 is 1. Others are 0.
    Subarray [0] (index 0): bits {1}, 0 zeros -> length 1.
    Subarray [0, 1] (indices 0,1): bits {1, 0}, 1 zero -> length 2.
    Subarray [0, 1, 2]: bits {1, 0, 0}, 2 zeros -> invalid.
    So max length 2.
    Is this correct?
    Original: ...000000001.
    Flip bit 1 (which is 0) -> ...000000011.
    Run of 1s is 2.
    Flip bit 2 -> ...000000101. Run of 1s is 1.
    So yes, max length 2.
    
    Wait, what if `n` is large, say `width=10`, `n` has bits 1 at 0 and 9?
    Bits: 1, 0, 0, 0, 0, 0, 0, 0, 0, 1.
    Subarray covering 0 to 9 has 8 zeros. Invalid.
    Subarray covering 0 to 1 (bits 1,0) -> length 2.
    Subarray covering 8 to 9 (bits 0,1) -> length 2.
    Max length 2.
    Wait, if we flip bit 1, we get 1,1,0...0,1. Run at start is 2.
    If we flip bit 8, we get 1...0,1,1. Run at end is 2.
    Is it possible to connect them? No, too many zeros in between.
    
    So the sliding window approach works perfectly.
    
    **Algorithm**:
    1. Validate inputs.
    2. Initialize `left = 0`, `zero_count = 0`, `max_len = 0`.
    3. Iterate `right` from 0 to `width - 1`.
    4. Get bit at `right`: `bit = (n >> right) & 1`.
    5. If `bit == 0`, increment `zero_count`.
    6. While `zero_count > 1`:
        a. Get bit at `left`: `left_bit = (n >> left) & 1`.
        b. If `left_bit == 0`, decrement `zero_count`.
        c. `left += 1`.
    7. `current_len = right - left + 1`.
    8. `max_len = max(max_len, current_len)`.
    9. Return `max_len`.
    
    Wait, edge case: `width` could be large, but `n` might be 0.
    If `n=0`, `width=100`.
    Loop runs 100 times.
    `right` goes 0..99.
    At `right=0`, bit=0, `zero_count`=1. `max_len`=1.
    At `right=1`, bit=0, `zero_count`=2.
    Shrink window: `left` moves to 1. `zero_count` becomes 1.
    Window size 1.
    ...
    Result 1. Correct.
    
    Wait, efficiency.
    Extracting bits using `(n >> i) & 1` is efficient?
    In Python, large integers are arrays of digits. Shifting right by `i` might take time proportional to size?
    Actually, `(n >> i)` creates a new integer. Doing this inside a loop `width` times might be $O(width^2)$ or worse depending on implementation, because shifting a large number takes time.
    However, `width` is "hundreds of bits". That's small.
    But if `width` was $10^5$, $O(width^2)$ is too slow.
    Is there a way to avoid shifting?
    We can iterate over the bits of `n` directly?
    But `n` might have fewer bits than `width`.
    The bits from `len(bin(n))` to `width` are 0.
    
    Let's optimize bit access.
    We can convert `n` to a binary string?
    `bin(n)` gives '0b...'.
    But `bin(n)` produces bits from MSB to LSB.
    We need LSB to MSB order (0 to width-1).
    Also `bin(n)` doesn't pad to `width`.
    
    Maybe just iterate?
    If `width` is huge (like $10^6$), we need a faster way. But problem says "hundreds of bits". So $O(width)$ or even slightly worse is acceptable.
    But let's check Python's integer shifting cost.
    Shifting a large integer by 1 bit is fast?
    Actually, `(n >> right)` creates a copy.
    If `n` has $W$ bits, shifting takes $O(W)$ or $O(W/word\_size)$.
    Doing this $W$ times is $O(W^2)$.
    For $W=1000$, $10^6$ ops is fine.
    For $W=10^5$, $10^{10}$ is too slow.
    But "hundreds of bits" suggests $W \approx 100-1000$.
    So simple shifting is fine.
    
    However, we can do better.
    We can process `n` bit by bit without re-shifting the whole number?
    Or just extract bits once.
    But extracting bits from a large int is also not free.
    Actually, we can just iterate `right` from 0 to `width-1`.
    To check bit `right`, we can maintain a mask or just use `n & (1 << right)`.
    `1 << right` creates a large int.
    Maybe `(n >> right) & 1` is the standard way.
    
    Alternative:
    Convert `n` to a list of bits?
    `bits = [(n >> i) & 1 for i in range(width)]`
    This does $W$ shifts. $O(W^2)$.
    But maybe acceptable.
    
    Wait, is there a property of Python integers?
    They are stored in base $2^{30}$ (usually).
    Accessing specific bits is not $O(1)$.
    However, since we only need to iterate, maybe we can process chunks?
    But given the constraint "hundreds of bits", optimization is likely unnecessary.
    Let's stick to the simple sliding window with bit extraction.
    
    Wait, there is a potential issue.
    If `width` is very large, but `n` is small (e.g. 0), the loop runs `width` times.
    Inside the loop, we do `(n >> right) & 1`.
    If `right` is large, `n >> right` is 0.
    Checking `n >> right` might be costly if done repeatedly?
    Actually, if `right` exceeds the bit length of `n`, `n >> right` is 0.
    Python handles this efficiently?
    Probably.
    But we can optimize:
    If `right` >= `n.bit_length()`, the bit is 0.
    `n.bit_length()` gives the number of bits required to represent `n`.
    Let `bit_len = n.bit_length()`.
    For `right` in `0` to `width-1`:
      If `right < bit_len`: check bit.
      Else: bit is 0.
    
    Wait, `n` is up to $2^{width}-1$.
    So `bit_length` can be up to `width`.
    
    Let's refine the loop.
    We need to iterate indices $0, 1, \dots, width-1$.
    We can split the range into two parts:
    1. $0 \dots \min(width, bit\_len) - 1$: bits might be 0 or 1.
    2. $\min(width, bit\_len) \dots width-1$: bits are definitely 0.
    
    Actually, if `width` is huge and `n` is small, we have a long sequence of 0s.
    In the sliding window, if we encounter a 0, `zero_count` increases.
    If we have a long run of 0s, `zero_count` will hit 2 quickly, and the window will shrink.
    Specifically, if we are in a region of all 0s (indices $\ge bit\_len$), every step `right` increases, `zero_count` increases by 1.
    When `zero_count` becomes 2, we increment `left` until `zero_count` is 1.
    Since all bits in this region are 0, incrementing `left` just moves the window over 0s, reducing `zero_count` by 1 each time.
    So the window size stays small (at most 1 or 2).
    Wait, if we have a sequence of 0s, say indices 10, 11, 12 are 0.
    At 10: window [10], count 1. Len 1.
    At 11: window [10, 11], count 2. Shrink left.
    Left was 10. Bit at 10 is 0. Decrement count to 1. Left becomes 11.
    Window [11], count 1. Len 1.
    So yes, the window slides and size remains small.
    The complexity is linear in `width` if bit extraction is $O(1)$ or fast enough.
    But `(n >> right)` is not $O(1)$.
    However, we can optimize the check.
    Instead of `n >> right`, we can just check if `right < bit_len`.
    If `right < bit_len`, we need the bit value.
    If `right >= bit_len`, bit is 0.
    
    How to get bit value at `right` efficiently?
    `(n >> right) & 1`.
    Is there a faster way?
    Maybe `n & (1 << right)`? No, creating `1 << right` is also costly.
    
    Actually, we can iterate `right` from 0.
    But we can process the bits of `n` directly?
    `n` is an integer. We can't iterate bits of `n` easily without shifting.
    But we can convert `n` to a string?
    `s = bin(n)[2:]`
    This gives bits from MSB to LSB.
    We need LSB to MSB.
    So reverse string?
    `s = bin(n)[2:][::-1]`
    This gives bits 0, 1, 2...
    But `bin(n)` might not cover up to `width`.
    If `width > len(s)`, the remaining bits are 0.
    
    Let's check the cost of `bin(n)`.
    It converts integer to string. $O(W^2)$ or $O(W^{1.58})$?
    For $W=1000$, it's instant.
    For $W=10^6$, it might be slow.
    But again, "hundreds of bits".
    
    Let's assume standard operations are fast enough.
    However, to be safe and clean, maybe we shouldn't rely on `bin(n)` if `width` is large, but `bin` is usually optimized.
    Actually, `bin(n)` is quite fast.
    But constructing the full bit list might be memory heavy if `width` is huge? No, hundreds of bits is tiny.
    
    Let's stick to the sliding window on indices.
    To avoid expensive shifts inside the loop:
    We can check `if right < n.bit_length():`
    If true, check bit.
    If false, bit is 0.
    Wait, checking bit at `right` when `right < bit_length` still requires shift or mask.
    But maybe we can just iterate?
    Actually, `(n >> right) & 1` is the most Pythonic way.
    Let's verify performance.
    If `width` = 1000.
    Loop 1000 times.
    Each time shift `n` (1000 bits) by `right` (up to 1000).
    This is $O(width^2)$ bit operations.
    $1000^2 = 1,000,000$ bits operations. Very fast.
    Even for `width` = 10,000, it's $10^8$ ops, might be slow (seconds).
    But problem says "hundreds". So we are safe.
    
    Wait, "Widths can be large (hundreds of bits)".
    This phrasing usually implies that we should handle it efficiently, but maybe not $O(1)$ per bit.
    But maybe there's a trick.
    
    Actually, we can process `n` by chunks?
    Or just use the bit string approach.
    `s = format(n, 'b')` or `bin(n)[2:]`.
    This gives MSB first.
    Let's reverse it to get LSB first.
    `bits = [int(c) for c in bin(n)[2:][::-1]]`
    This list contains bits 0, 1, ... up to `bit_length-1`.
    If `width > len(bits)`, we append 0s.
    Then run sliding window on this list.
    
    Wait, creating the list takes $O(width)$ memory and time.
    `bin(n)` takes time.
    Is it faster than shifting in a loop?
    Probably.
    But shifting in a loop is simple code.
    
    Let's consider the constraints again.
    `n` is non-negative.
    `width` >= 1.
    `n` fits in `width` bits.
    
    Let's write the solution using the sliding window on indices, but optimizing bit access.
    Actually, we don't need to access bits randomly. We just scan from 0 to `width-1`.
    We can maintain the current bit value?
    No, bits are not sequential in memory for integers.
    
    Let's check if `n` has a method to iterate bits? No.
    
    Let's reconsider the bit string approach.
    `s = bin(n)[2:]`
    Length of `s` is `bit_len`.
    `s[0]` is MSB (bit `bit_len-1`).
    `s[-1]` is LSB (bit 0).
    We want to access bit `i` (where 0 is LSB).
    Bit `i` corresponds to `s[bit_len - 1 - i]`.
    If `i >= bit_len`, bit is 0.
    
    So we can iterate `i` from 0 to `width-1`.
    If `i < bit_len`:
       bit = int(s[bit_len - 1 - i])
    Else:
       bit = 0
    
    This avoids shifting `n` repeatedly. `bin(n)` is done once.
    String indexing is $O(1)$.
    This makes the loop $O(width)$.
    This is much better than $O(width^2)$.
    
    Wait, `bin(n)` creates a string.
    Memory usage: proportional to `width`.
    For "hundreds of bits", this is negligible.
    
    Let's refine this.
    1. Check constraints.
    2. Get binary string of `n`. `s = bin(n)[2:]`.
    3. `bit_len = len(s)`.
    4. We need to simulate bits from index 0 to `width-1`.
       Index 0 is LSB. In `s`, LSB is at index `bit_len - 1`.
       Index 1 is at `bit_len - 2`.
       ...
       Index `k` is at `bit_len - 1 - k`.
    5. If `k >= bit_len`, bit is 0.
    
    Wait, `s` is a string of '0' and '1'.
    Accessing `s[bit_len - 1 - k]` gives '0' or '1'.
    We can convert to int or just compare with '0'.
    
    Wait, `width` can be larger than `bit_len`.
    If `width` is huge, we iterate up to `width`.
    But if `width` is huge, say $10^5$, and `n` is small, we iterate $10^5$ times doing string access.
    Wait, if `k >= bit_len`, we know bit is 0. We don't need string access.
    So:
    If `k < bit_len`:
       bit = (s[bit_len - 1 - k] == '1')
    Else:
       bit = False (0)
    
    This is $O(1)$ per step. Total time $O(width)$.
    This is optimal.
    
    Wait, `bin(n)` for very large `n`?
    If `n` has $10^6$ bits, `bin(n)` might take some time, but acceptable.
    However, the problem statement says "Widths can be large (hundreds of bits)".
    "Hundreds" usually means $< 1000$ or maybe $< 10000$.
    So $O(width)$ is perfectly fine. Even $O(width^2)$ might pass, but $O(width)$ is safer.
    
    Let's double check the constraints.
    `n` fits in `width` bits.
    If `width` is 1000, `n` can be $2^{1000}$.
    `bin(n)` will produce a string of length 1000.
    Very fast.
    
    Let's implement the sliding window logic with this optimization.
    
    Wait, `n` can be 0. `bin(0)` is `'0b0'`. `[2:]` is `'0'`.
    `bit_len` = 1.
    Bits: index 0 is '0'.
    Indices $\ge 1$ are 0.
    Correct.
    
    Wait, `bin(0)` -> `'0b0'`.
    Wait, `bin(0)` is `'0b0'`.
    `bin(0)[2:]` is `'0'`.
    Is bit 0 of 0 a 0? Yes.
    Is bit 1 of 0 a 0? Yes.
    So `bit_len` logic works?
    If `n=0`, `bit_len`=1.
    Loop `k=0`: `0 < 1` -> check `s[0]` ('0'). Bit 0.
    Loop `k=1`: `1 >= 1` -> bit 0.
    Correct.
    
    Wait, `bin(0)` behavior.
    Actually `bin(0)` is `'0b0'`.
    But usually we treat 0 as having no bits set?
    The problem says "positions above the highest set bit ... are 0".
    For 0, highest set bit is undefined? Or effectively -1?
    But 0 is represented as 0.
    So bit 0 is 0.
    `bin(0)` string is '0'.
    If we treat it as length 1, we get bit 0 as 0.
    Seems consistent.
    However, strictly speaking, 0 has no bits set.
    But the representation of 0 in binary is 0.
    If `width`=5, `n`=0.
    Bits: 0, 0, 0, 0, 0.
    `bin(0)` -> '0'. Length 1.
    Index 0: '0' -> 0.
    Index 1: >= 1 -> 0.
    Works.
    
    What about `n=1`? `bin(1)` -> '0b1' -> '1'. Length 1.
    Index 0: '1' -> 1.
    Index 1: >= 1 -> 0.
    Correct.
    
    What about `n=2` (10)? `bin(2)` -> '0b10' -> '10'. Length 2.
    Index 0 (LSB): `s[1]` -> '0'.
    Index 1: `s[0]` -> '1'.
    Index 2: >= 2 -> 0.
    Correct.
    
    Wait, `s` is reversed?
    `s` = '10'. `s[0]`='1', `s[1]`='0'.
    LSB is at end of string.
    Index 0 corresponds to `s[len-1]`.
    Index 1 corresponds to `s[len-2]`.
    Formula: index `k` -> `s[bit_len - 1 - k]`.
    For `k=0`, `s[1]`='0'. Correct.
    For `k=1`, `s[0]`='1'. Correct.
    
    So logic holds.
    
    **Edge Case**: `n` is very large, close to `2**width`.
    `bit_len` will be close to `width`.
    String access is fast.
    
    **Implementation Details**:
    - Input validation.
    - Convert `n` to binary string `s`.
    - `bit_len = len(s)`.
    - Sliding window variables.
    - Loop `right` from 0 to `width - 1`.
    - Determine bit value.
    - Update window.
    
    Wait, `width` can be very large?
    "Widths can be large (hundreds of bits)".
    This implies `width` is an integer, and the value of `width` is in the hundreds.
    It does NOT mean `width` is a large integer like $10^{100}$ (which would be impossible to iterate).
    It means the number of bits is in the hundreds.
    So `width` is small enough to iterate.
    
    Wait, what if `width` is huge but `n` is small?
    e.g. `n=1`, `width=1000000`.
    Loop runs 1,000,000 times.
    Inside loop:
    If `right < 1`: check bit.
    Else: bit is 0.
    So for `right` from 1 to 999999, bit is 0.
    Window logic:
    `zero_count` increments.
    When `zero_count` > 1, shrink.
    Since bits are 0, shrinking just moves `left` forward.
    Window size stays small (1 or 2).
    Operations are cheap.
    Total time $O(width)$.
    If `width` is $10^6$, $10^6$ ops is fast (approx 0.1-0.2 seconds in Python).
    If `width` is $10^7$, might be slow.
    But "hundreds of bits" suggests `width` ~ 100-1000.
    So we are very safe.
    
    Wait, is there any case where `n` doesn't fit in `width` bits but passes check?
    Check: `if n >= 2**width: raise ValueError`.
    Computing `2**width` for large `width` might be expensive?
    If `width` is 1000, `2**1000` is computed once. Fast.
    If `width` is $10^6$, `2**width` is a huge number.
    Computing it takes time.
    But we only need to check if `n` fits.
    Actually, if `width` is very large, `n` (which is an input integer)