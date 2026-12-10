```python
class Rational:
    def __init__(self, num: int, den: int = 1):
        if den == 0:
            raise ZeroDivisionError("Rational denominator cannot be zero")
        if num == 0:
            self.num = 0
            self.den = 1
        else:
            # Ensure denominator is positive
            if den < 0:
                num = -num
                den = -den
            # Reduce to lowest terms
            g = self._gcd(abs(num), den)
            self.num = num // g
            self.den = den // g

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _normalize(self):
        """Ensure the rational is in lowest terms with positive denominator."""
        if self.num == 0:
            self.den = 1
            return
        if self.den < 0:
            self.num = -self.num
            self.den = -self.den
        g = self._gcd(abs(self.num), self.den)
        self.num //= g
        self.den //= g

    def __add__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for +")
        new_num = self.num * other.den + other.num * self.den
        new_den = self.den * other.den
        return Rational(new_num, new_den)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for -")
        new_num = self.num * other.den - other.num * self.den
        new_den = self.den * other.den
        return Rational(new_num, new_den)

    def __rsub__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for -")
        return other.__sub__(self)

    def __mul__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for *")
        new_num = self.num * other.num
        new_den = self.den * other.den
        return Rational(new_num, new_den)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, int):
            if other == 0:
                raise ZeroDivisionError("Rational division by zero")
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for /")
        if other.num == 0:
            raise ZeroDivisionError("Rational division by zero")
        new_num = self.num * other.den
        new_den = self.den * other.num
        return Rational(new_num, new_den)

    def __rtruediv__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for /")
        return other.__truediv__(self)

    def __eq__(self, other):
        if isinstance(other, int):
            return self.num == other and self.den == 1
        if isinstance(other, Rational):
            return self.num == other.num and self.den == other.den
        return NotImplemented

    def __lt__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for <")
        # Compare self.num/self.den < other.num/other.den
        # self.num * other.den < other.num * self.den
        return self.num * other.den < other.num * self.den

    def __le__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for <=")
        return self.num * other.den <= other.num * self.den

    def __gt__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for >")
        return self.num * other.den > other.num * self.den

    def __ge__(self, other):
        if isinstance(other, int):
            other = Rational(other)
        if not isinstance(other, Rational):
            raise TypeError("Unsupported operand type for >=")
        return self.num * other.den >= other.num * self.den

    def __str__(self):
        if self.den == 1:
            return str(self.num)
        return f"{self.num}/{self.den}"

    def decimal(self) -> str:
        # Handle zero
        if self.num == 0:
            return "0"
        
        # Handle negative
        negative = self.num < 0
        num = abs(self.num)
        den = abs(self.den)
        
        # Integer part
        int_part = num // den
        remainder = num % den
        
        if remainder == 0:
            result = str(int_part)
        else:
            # Fractional part
            # We need to find the repeating cycle
            # Track remainders to detect cycles
            seen = {}  # remainder -> position in fractional digits
            fractional_digits = []
            pos = 0
            current_rem = remainder
            
            while current_rem not in seen:
                seen[current_rem] = pos
                current_rem *= 10
                digit = current_rem // den
                fractional_digits.append(str(digit))
                current_rem = current_rem % den
                pos += 1
                if current_rem == 0:
                    # Terminating decimal
                    break
            
            if current_rem == 0:
                # Terminating decimal
                frac_str = ''.join(fractional_digits)
                result = f"{int_part}.{frac_str}"
            else:
                # Repeating decimal
                cycle_start = seen[current_rem]
                non_repeating = ''.join(fractional_digits[:cycle_start])
                repeating = ''.join(fractional_digits[cycle_start:])
                if non_repeating:
                    result = f"{int_part}.{non_repeating}({repeating})"
                else:
                    result = f"{int_part}.({repeating})"
        
        if negative:
            result = "-" + result
        
        return result
```