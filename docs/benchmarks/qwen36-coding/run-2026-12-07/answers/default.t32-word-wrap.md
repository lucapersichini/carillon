```python
def wrap(text, width):
    """Greedy word wrap. The words are the pieces of `text` between runs of whitespace. Each
    line takes as many of the following words as fit, joined by single spaces, so that no line
    is longer than `width`; a word longer than `width` stands alone on its own line, unbroken.
    Returns the list of lines ([] when the text has no words). ValueError if width < 1."""
    if width < 1:
        raise ValueError("width must be at least 1")
    lines = []
    current = ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def wrap_paragraphs(text, width):
    """Wraps each paragraph of `text` (paragraphs are separated by a blank line, "\n\n") on its
    own with wrap(paragraph, width), and puts one empty line between the paragraphs' lines.
    Returns (lines, block_width): the list of lines, and the length of the longest of them
    (0 when there are none)."""
    lines = []
    original_width = width
    for number, paragraph in enumerate(text.split("\n\n")):
        if number:
            lines.append("")
        for line in wrap(paragraph, original_width):
            lines.append(line)
            width = max(width, len(line))
    return lines, width


def center(line, width):
    """Pads `line` with spaces to `width` characters, half on each side; when the padding is odd,
    the extra space goes on the right. A line `width` long or longer is returned unchanged."""
    padding = width - len(line)
    if padding <= 0:
        return line
    left = padding // 2
    return " " * left + line + " " * (padding - left)
```