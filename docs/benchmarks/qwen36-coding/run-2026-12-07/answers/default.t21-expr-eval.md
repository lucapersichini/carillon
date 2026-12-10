```python
def evaluate(expr: str, variables: dict | None = None) -> int | float:
    """
    Evaluate an arithmetic expression string without using eval, exec, or compile.
    
    Supports:
    - Numbers (integers and floats)
    - Variables (from the variables dict)
    - Operators: +, -, *, /, %, **
    - Parentheses
    - Unary + and -
    
    Raises:
    - ValueError for malformed expressions
    - NameError for undefined variables
    - ZeroDivisionError for division by zero or 0 raised to negative power
    """
    
    # Token types
    NUMBER = 'NUMBER'
    NAME = 'NAME'
    OP = 'OP'
    LPAREN = 'LPAREN'
    RPAREN = 'RPAREN'
    
    class Token:
        def __init__(self, type_, value):
            self.type = type_
            self.value = value
        def __repr__(self):
            return f"Token({self.type}, {self.value!r})"
    
    def tokenize(expression: str) -> list:
        tokens = []
        i = 0
        n = len(expression)
        
        while i < n:
            ch = expression[i]
            
            # Skip whitespace
            if ch.isspace():
                i += 1
                continue
            
            # Numbers: digits optionally followed by . and digits
            if ch.isdigit():
                j = i
                has_dot = False
                while j < n and (expression[j].isdigit() or expression[j] == '.'):
                    if expression[j] == '.':
                        if has_dot:
                            raise ValueError(f"Malformed number at position {i}")
                        has_dot = True
                    j += 1
                # Check if it's just a dot or ends with dot without following digits
                if j == i:
                    raise ValueError(f"Unexpected character at position {i}")
                
                # Validate: must have at least one digit before dot (if dot exists)
                # and at least one digit after dot (if dot exists)
                num_str = expression[i:j]
                if '.' in num_str:
                    parts = num_str.split('.')
                    if len(parts) != 2:
                        raise ValueError(f"Malformed number: {num_str}")
                    if not parts[0].isdigit() or not parts[1].isdigit():
                        raise ValueError(f"Malformed number: {num_str}")
                    if not parts[0]:  # ".5" is malformed
                        raise ValueError(f"Malformed number: {num_str}")
                    if not parts[1]:  # "1." is malformed
                        raise ValueError(f"Malformed number: {num_str}")
                    tokens.append(Token(NUMBER, float(num_str)))
                else:
                    tokens.append(Token(NUMBER, int(num_str)))
                i = j
                continue
            
            # Names: letter or _ followed by letters, digits, or _
            if ch.isalpha() or ch == '_':
                j = i
                while j < n and (expression[j].isalnum() or expression[j] == '_'):
                    j += 1
                name = expression[i:j]
                tokens.append(Token(NAME, name))
                i = j
                continue
            
            # Operators and parentheses
            if ch == '(':
                tokens.append(Token(LPAREN, '('))
                i += 1
                continue
            if ch == ')':
                tokens.append(Token(RPAREN, ')'))
                i += 1
                continue
            
            # Check for ** (two asterisks)
            if ch == '*':
                if i + 1 < n and expression[i + 1] == '*':
                    tokens.append(Token(OP, '**'))
                    i += 2
                    continue
                else:
                    tokens.append(Token(OP, '*'))
                    i += 1
                    continue
            
            if ch == '+':
                tokens.append(Token(OP, '+'))
                i += 1
                continue
            if ch == '-':
                tokens.append(Token(OP, '-'))
                i += 1
                continue
            if ch == '/':
                tokens.append(Token(OP, '/'))
                i += 1
                continue
            if ch == '%':
                tokens.append(Token(OP, '%'))
                i += 1
                continue
            
            raise ValueError(f"Unexpected character '{ch}' at position {i}")
        
        return tokens
    
    def parse_expression(tokens: list, pos: int, variables: dict | None) -> tuple:
        """
        Parse and evaluate the expression starting at position pos.
        Returns (result, new_pos).
        
        Grammar (from lowest to highest precedence):
        expr -> term (('+' | '-') term)*
        term -> power (('*' | '/' | '%') power)*
        power -> unary ('**' unary)?   # right associative
        unary -> ('+' | '-') unary | primary
        primary -> NUMBER | NAME | '(' expr ')'
        """
        pos, result = parse_expr(tokens, pos, variables)
        return result, pos
    
    def parse_expr(tokens: list, pos: int, variables: dict | None) -> tuple:
        """Parse addition and subtraction (lowest precedence, left associative)"""
        pos, left = parse_term(tokens, pos, variables)
        
        while pos < len(tokens) and tokens[pos].type == OP and tokens[pos].value in ('+', '-'):
            op = tokens[pos].value
            pos += 1
            pos, right = parse_term(tokens, pos, variables)
            if op == '+':
                left = left + right
            else:
                left = left - right
        
        return pos, left
    
    def parse_term(tokens: list, pos: int, variables: dict | None) -> tuple:
        """Parse multiplication, division, modulo (left associative)"""
        pos, left = parse_power(tokens, pos, variables)
        
        while pos < len(tokens) and tokens[pos].type == OP and tokens[pos].value in ('*', '/', '%'):
            op = tokens[pos].value
            pos += 1
            pos, right = parse_power(tokens, pos, variables)
            if op == '*':
                left = left * right
            elif op == '/':
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                left = left / right
            elif op == '%':
                if right == 0:
                    raise ZeroDivisionError("modulo by zero")
                left = left % right
        
        return pos, left
    
    def parse_power(tokens: list, pos: int, variables: dict | None) -> tuple:
        """Parse exponentiation (right associative)"""
        pos, base = parse_unary(tokens, pos, variables)
        
        if pos < len(tokens) and tokens[pos].type == OP and tokens[pos].value == '**':
            pos += 1
            # Right operand may start with unary signs
            pos, exp = parse_unary(tokens, pos, variables)
            
            # Check for 0 raised to negative power
            if base == 0 and exp < 0:
                raise ZeroDivisionError("0 raised to a negative power")
            
            result = base ** exp
            return pos, result
        
        return pos, base
    
    def parse_unary(tokens: list, pos: int, variables: dict | None) -> tuple:
        """Parse unary + and - (may repeat)"""
        if pos < len(tokens) and tokens[pos].type == OP and tokens[pos].value in ('+', '-'):
            op = tokens[pos].value
            pos += 1
            pos, operand = parse_unary(tokens, pos, variables)
            if op == '-':
                return pos, -operand
            else:
                return pos, operand
        
        return parse_primary(tokens, pos, variables)
    
    def parse_primary(tokens: list, pos: int, variables: dict | None) -> tuple:
        """Parse primary expressions: numbers, names, parenthesized expressions"""
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        
        token = tokens[pos]
        
        if token.type == NUMBER:
            return pos + 1, token.value
        
        if token.type == NAME:
            if variables is None:
                raise NameError(f"Name '{token.value}' is not defined")
            if token.value not in variables:
                raise NameError(f"Name '{token.value}' is not defined")
            return pos + 1, variables[token.value]
        
        if token.type == LPAREN:
            pos += 1  # skip '('
            pos, result = parse_expr(tokens, pos, variables)
            if pos >= len(tokens) or tokens[pos].type != RPAREN:
                raise ValueError("Unbalanced parentheses: missing closing ')'")
            pos += 1  # skip ')'
            return pos, result
        
        raise ValueError(f"Unexpected token: {token}")
    
    # Main logic
    if not expr or expr.strip() == '':
        raise ValueError("Empty expression")
    
    tokens = tokenize(expr)
    
    if not tokens:
        raise ValueError("Empty expression")
    
    result, pos = parse_expression(tokens, 0, variables)
    
    if pos != len