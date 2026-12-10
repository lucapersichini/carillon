ID = "t04-flip-one-bit"
TIER = 1
ENTRY = ["longest_ones_after_flip"]
PROMPT = """Write a Python function `longest_ones_after_flip(n: int, width: int) -> int`.

`n` is a non-negative integer seen as a binary word of exactly `width` bits, bit 0 being the least significant; the positions above the highest set bit of n, up to position width-1, are 0 bits of the word. You may change at most one 0 bit of the word into a 1, or change nothing. Return the length of the longest run of consecutive 1 bits that the word can then contain. Positions width and above do not belong to the word: they can never be flipped or counted.
Examples: longest_ones_after_flip(0b1011100111, 10) == 5 (flip bit 8); longest_ones_after_flip(0b0111, 4) == 4 (flip bit 3); longest_ones_after_flip(0b1111, 4) == 4 (nothing to flip); longest_ones_after_flip(0, 3) == 1.
Raise ValueError if width < 1, if n < 0, or if n does not fit in width bits (n >= 2**width). Widths can be large (hundreds of bits)."""

REFERENCE = '''
def longest_ones_after_flip(n, width):
    if width < 1:
        raise ValueError("width must be at least 1")
    if n < 0 or n >= 1 << width:
        raise ValueError("n does not fit in the word")
    best = 0
    plain = 0    # ones ending at this bit, nothing flipped
    flipped = 0  # ones ending at this bit, at most one 0 flipped
    for i in range(width):
        if n >> i & 1:
            plain += 1
            flipped += 1
        else:
            flipped = plain + 1
            plain = 0
        best = max(best, plain, flipped)
    return best
'''

_BODY = '''
    best = plain = flipped = 0
    for i in range(BITS):
        if n >> i & 1:
            plain += 1
            flipped += 1
        else:
            flipped = plain + 1
            plain = 0
        best = max(best, plain, flipped)
    return best
'''

_CHECKS = '''
def longest_ones_after_flip(n, width):
    if width < 1:
        raise ValueError("width")
    if n < 0 or n >= 1 << width:
        raise ValueError("n")
'''

MUTANTS = [
    # the classic answer: one zero above the highest set bit may always be flipped, whatever the width
    _CHECKS + _BODY.replace("BITS", "n.bit_length() + 1"),
    # the zeros above the highest set bit are forgotten
    _CHECKS + _BODY.replace("BITS", "n.bit_length()"),
    # n too large for the word is not rejected
    '''
def longest_ones_after_flip(n, width):
    if width < 1 or n < 0:
        raise ValueError("bad")
''' + _BODY.replace("BITS", "width"),
    # a zero must be flipped: a word of all ones gives 0
    _CHECKS + '''
    best = 0
    for k in range(width):
        if not n >> k & 1:
            m = n | (1 << k)
            run = 0
            for i in range(width):
                run = run + 1 if m >> i & 1 else 0
                best = max(best, run)
    return best
''',
]


def check(ns):
    f = ns["longest_ones_after_flip"]
    full = (1 << 64) - 1
    cases = [
        (0b1011100111, 10, 5),
        (0b0111, 4, 4),
        (0b1111, 4, 4),
        (0, 3, 1),
        (0, 1, 1),
        (1, 1, 1),
        (0b10, 2, 2),
        (0b01, 2, 2),
        (0b101, 3, 3),
        (0b1001, 4, 2),
        (0b0011, 4, 3),
        (0b110110, 6, 5),
        (0b11100111, 8, 4),
        (0b100000001, 9, 2),
        (0b1, 5, 2),
        (0b11011101111, 11, 8),
        (0b11011101111, 12, 8),
        (0b11110, 5, 5),
        (full, 64, 64),
        (full, 65, 65),
        (full - (1 << 40), 64, 64),
        (full - (1 << 40) - (1 << 20), 64, 43),
        (1 << 299, 300, 2),
        ((1 << 300) - 1 - (1 << 150), 300, 300),
        ((1 << 299) - 1, 301, 300),
    ]
    for n, width, want in cases:
        got = f(n, width)
        assert got == want, "longest_ones_after_flip(%s, %d) must be %d, not %r" % (bin(n), width, want, got)
    for n, width in [(-1, 4), (16, 4), (0, 0), (1, 0), (0, -3), (1 << 64, 64), (2, 1), (-8, 64)]:
        try:
            f(n, width)
        except ValueError:
            pass
        else:
            raise AssertionError("longest_ones_after_flip(%d, %d) must raise ValueError" % (n, width))
