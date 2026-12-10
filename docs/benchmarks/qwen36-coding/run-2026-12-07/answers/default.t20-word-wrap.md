```python
def wrap(text: str, width: int) -> list[str]:
    if width < 1:
        raise ValueError("width must be at least 1")
    
    # Split text into paragraphs separated by blank lines
    # A blank line is a line that is empty or holds only whitespace
    lines = text.split('\n')
    
    # Group lines into paragraphs
    paragraphs = []
    current_paragraph = []
    
    for line in lines:
        if line.strip() == '':
            # Blank line - end current paragraph if it has content
            if current_paragraph:
                paragraphs.append(current_paragraph)
                current_paragraph = []
            # If current_paragraph is empty, we just skip consecutive blank lines
            # But we need to track that there was a blank line between paragraphs
        else:
            current_paragraph.append(line)
    
    if current_paragraph:
        paragraphs.append(current_paragraph)
    
    # Now process each paragraph
    result = []
    
    for i, paragraph_lines in enumerate(paragraphs):
        # Join paragraph lines with spaces (since line breaks inside a paragraph are just whitespace)
        paragraph_text = ' '.join(paragraph_lines)
        
        # Split into words
        words = paragraph_text.split()
        
        if not words:
            continue
        
        # Fill words into lines greedily
        filled_lines = []
        current_line = ""
        
        for word in words:
            if len(word) > width:
                # Word longer than width: finish current line if not empty
                if current_line:
                    filled_lines.append(current_line)
                    current_line = ""
                
                # Cut word into pieces of exactly width characters
                # Every piece except the last has exactly width characters
                # The last piece has 1 to width characters
                pos = 0
                while pos < len(word):
                    if pos + width <= len(word):
                        # Take exactly width characters
                        piece = word[pos:pos+width]
                        filled_lines.append(piece)
                        pos += width
                    else:
                        # Last piece
                        piece = word[pos:]
                        current_line = piece
                        pos = len(word)
            else:
                # Word fits within width consideration
                if current_line == "":
                    # Start new line with this word
                    current_line = word
                else:
                    # Try to add word to current line with a space
                    if len(current_line) + 1 + len(word) <= width:
                        current_line = current_line + " " + word
                    else:
                        # Current line is full, start new line
                        filled_lines.append(current_line)
                        current_line = word
        
        # Don't forget the last line
        if current_line:
            filled_lines.append(current_line)
        
        # Add paragraph result to overall result
        if result and filled_lines:
            # Insert empty string between paragraphs
            result.append("")
        
        result.extend(filled_lines)
    
    return result
```