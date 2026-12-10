The user wants a Python function `evaluate(expr: str, variables: dict | None = None) -> int | float` that parses and evaluates arithmetic expressions.
Constraints:
- No `eval`, `exec`, or `compile`.
- Standard library only.
- Specific token definitions (numbers, names, operators).
- Specific precedence and associativity rules.
- Specific error handling (ValueError, NameError, ZeroDivisionError).
- Return type is `int` or `float`.

Let's break down the requirements.

**1. Tokenization**
The input string needs to be split into tokens.
Tokens:
- Numbers: `[0-9]+(\.[0-9]+)?` or `[0-9]+\.` (Wait, "1." is malformed).
  - "12" -> 12
  - "1.5" -> 1.5
  - "1." -> malformed
  - ".5" -> malformed
  - Regex: `r'\d+(\.\d+)?'`
- Names: `[a-zA-Z_][a-zA-Z0-9_]*`
- Operators: `+`, `-`, `*`, `/`, `%`, `**`, `(`, `)`
  - Note: `**` is two asterisks.
  - Unary operators: `-`, `+` (prefix).
  - Binary operators: `+`, `-`, `*`, `/`, `%`, `**` (though `**` is right associative, it's binary).
- Whitespace is ignored.

**2. Parsing Strategy**
Since we cannot use `eval`, we need to implement a parser. A recursive descent parser or a shunting-yard algorithm is suitable. Given the specific precedence and associativity rules, a recursive descent parser is often easier to implement correctly for custom rules.

**Precedence & Associativity:**
1. `+`, `-` (binary), Left
2. `*`, `/`, `%`, Left
3. Unary `+`, `-` (prefix), Right (implied by nature of unary, but usually handled in a specific level). Note: "repeating unary signs" like `--3` suggests we need to handle a chain of unary operators.
4. `**`, Right. Right operand can start with unary signs.

Wait, the prompt says:
"3. unary - and unary + (prefix, may repeat: "--3" is 3, "2*-3" is -6);"
"4. ** (power), right associative; its right operand may itself start with unary signs. So "-2 ** 2" is -4, "2 ** 3 ** 2" is 512, "2 ** -1" is 0.5, "2 ** -3 ** 2" is 2 ** -9."

Let's refine the grammar.
Usually, expressions are parsed as:
`Expr` -> `Term` { (`+` | `-`) `Term` }
`Term` -> `Factor` { (`*` | `/` | `%`) `Factor` }
`Factor` -> `Unary` { `**` `Unary` }  <-- Wait, `**` is right associative.
`Unary` -> `+` `Unary` | `-` `Unary` | `Primary`
`Primary` -> `Number` | `Name` | `(` `Expr` `)`

Let's check the associativity of `**`.
"2 ** 3 ** 2" is 512. This means `2 ** (3 ** 2)`. Right associative.
"-2 ** 2" is -4. This means `-(2 ** 2)`. So unary minus has higher precedence than binary `**`?
Wait, standard Python: `-2 ** 2` is `-(2**2)` = -4.
But the prompt says: "3. unary - and unary + ... 4. **".
This implies Unary is higher precedence than `**`.
Let's check "2 ** -1". This is `2 ** (-1)`. So the right operand of `**` can be a unary expression.
"2 ** -3 ** 2" is `2 ** (-3 ** 2)` = `2 ** -9`.
Wait, if `**` is right associative, `2 ** -3 ** 2` parses as `2 ** (-3 ** 2)`.
If `-3` is parsed as a unary expression, then yes.
But wait, if `-` is unary, `-3` is a unary expression.
So the hierarchy seems to be:
Level 1 (Lowest): Binary `+`, `-`
Level 2: Binary `*`, `/`, `%`
Level 3: Unary `+`, `-`
Level 4 (Highest): `**`?
Wait, if Unary is higher than `**`, then `-2` is a unit.
If `**` is higher than Unary, then `-2` would be `-(2)`.
Actually, in Python, `-2 ** 2` is `-(2**2)`. This means `**` binds tighter than unary `-`.
But the prompt lists precedence "from lowest to highest":
1. binary +, -
2. *, /, %
3. unary -, +
4. **

If the list is lowest to highest, then `**` is highest.
If `**` is highest, then `-2 ** 2` should be `(-2) ** 2` = 4.
But the prompt explicitly says: "So "-2 ** 2" is -4".
This contradicts the list order if the list implies standard precedence hierarchy where higher number = higher binding power.
Let's re-read carefully.
"Precedence, from lowest to highest: ... 3. unary ... 4. ** ... So "-2 ** 2" is -4".
If `**` is higher precedence (binds tighter) than unary, then `2` binds to `**` first, then unary applies.
Wait, if `**` is higher precedence, it means `2 ** 2` happens before unary `-` is applied?
No. In `A op B`, if `op` has high precedence, it grabs operands tightly.
If `**` is higher than unary `-`, then in `- 2 ** 2`, the `**` would try to grab `2` and `2`. But the left operand of `**` is `2`. The `-` is to the left of `2`.
Actually, unary operators are prefix.
Expression: `- 2 ** 2`.
Tokens: `-`, `2`, `**`, `2`.
If `**` is higher precedence than unary `-`, does it mean `**` is evaluated before `-`?
In an expression tree, higher precedence nodes are lower in the tree (closer to leaves).
If `**` is higher precedence, it binds `2` and `2` together. The `-` is outside. So `-(2**2)`.
If unary `-` is higher precedence, it binds to `2` first. So `(-2) ** 2`.
The prompt says `-2 ** 2` is -4. This implies `-(2**2)`.
This implies `**` has higher precedence than unary `-`.
But the list says:
3. unary
4. **
If 4 is higher than 3, then `**` > unary.
So the list order (lowest to highest) is consistent with the example `-2 ** 2` = -4.
Wait, let's check "2 ** -1".
If `**` > unary, then `2 ** -1` parses as `2 ** (-1)`.
Wait, if `**` is higher precedence, it binds operands.
Left operand of `**` is `2`. Right operand is `-1`.
If unary `-` is lower precedence, it would be `(2 ** -) 1`? No, that doesn't make sense.
Unary operators are prefix.
If `**` is higher precedence, it grabs the immediate operands.
In `2 ** -1`, the token after `**` is `-`.
If `**` is higher precedence, it consumes `2` and... what?
Usually, in parsing, if an operator is higher precedence, it is processed deeper.
But for prefix unary, it's a bit different.
Let's look at the grammar structure implied by the precedence list.
If 4 (`**`) is higher than 3 (unary), then `**` is evaluated before unary?
No, precedence determines binding strength.
If `**` is higher, it binds tighter.
In `2 ** -1`, `**` is between `2` and `-1`.
If `**` is higher, it binds `2` and `1`? No, `-` is an operator.
Actually, unary `-` is an operator.
If `**` is higher precedence than unary `-`, then `**` binds tighter.
But `**` is binary. Unary `-` is unary.
In `2 ** -1`, we have `2`, `**`, `-`, `1`.
If `**` is higher precedence, it might try to bind `2` and `1`? No, `-` is in between.
Actually, standard parsing logic:
When parsing `2 ** -1`:
We see `2`. Next is `**`.
We look for right operand.
Next token is `-`.
Is `-` a start of a right operand?
If unary `-` is lower precedence than `**`, maybe it's not?
Wait, if unary `-` is lower precedence, it means it's a "looser" binding.
But unary `-` is prefix.
Let's look at the example "2 ** -3 ** 2" is `2 ** -9`.
`-3 ** 2` is `-9` (since `3**2=9`, unary minus makes it -9).
So `2 ** (-9)`.
This implies that in the right operand of `**`, unary operators are applied.
So the right operand of `**` is a "unary expression".
This suggests the hierarchy:
`Expr` (binary +/-)
  `Term` (binary */%/)
    `Power` (binary **)
      `Unary` (unary +/-)
        `Primary` (numbers, names, parens)

Wait, if `Power` is higher precedence than `Unary` (level 4 vs 3), then `Power` binds tighter?
No, usually higher precedence means it is evaluated *later* or binds *tighter*?
Actually, higher precedence means it is evaluated *later* in terms of order of operations? No.
Higher precedence means it binds operands more tightly.
Example: `2 + 3 * 4`. `*` is higher precedence. It binds 3 and 4. `2 + (3*4)`.
So `*` is evaluated before `+`? No, `*` is done first to get the value, then added.
Wait, if `**` is higher precedence than unary `-`, then in `-2`, does `**` bind? No `**` is not there.
In `-2 ** 2`.
Tokens: `-`, `2`, `**`, `2`.
If `**` is higher precedence, it binds `2` and `2`.
But `-` is to the left.
Is `-` a binary operator here? No, it's unary.
Unary operators are usually handled at a specific level.
If `**` is higher precedence than unary, then `**` is "stronger".
But `**` is binary.
In `- 2 ** 2`, the `**` is between `2` and `2`.
The `-` is before `2`.
If `**` is stronger, it grabs `2` and `2`.
So we have `- (2 ** 2)`.
This matches the example `-2 ** 2` = -4.
So `**` > unary `-`.
Wait, but the list says:
3. unary
4. **
If 4 is higher than 3, then `**` > unary.
This matches.

Now check "2 ** -1".
Tokens: `2`, `**`, `-`, `1`.
If `**` > unary, `**` binds `2` and... what?
The right operand of `**` must be parsed.
If `**` is higher precedence, it might consume the `1`?
But `-` is in the way.
Actually, if `**` is higher precedence, it means it is processed *before* lower precedence operators?
No, precedence determines the tree structure.
If `**` is higher precedence, it is lower in the tree (closer to leaves).
Wait, `2 + 3 * 4`. `*` is higher. Tree: `+` at root, `*` as child.
So `*` is evaluated first.
If `**` is higher than unary, `**` is lower in tree.
But unary is prefix.
In `2 ** -1`, `**` is binary.
Left child: `2`.
Right child: `-1`?
If `**` is higher precedence, it should bind tighter.
But `-` is an operator.
If `**` is higher precedence than unary, does it mean `**` binds `2` and `1`?
No, because `-` is between them.
Actually, unary operators are usually considered to have very high precedence (like function calls).
But here, the prompt explicitly puts unary at level 3 and `**` at level 4.
Wait, if `**` is level 4 (highest), it should bind tighter than level 3.
But in `2 ** -1`, `**` is between `2` and `-`.
If `**` binds tighter, it would try to grab `2` and `1`?
But `-` is an operator.
Maybe the grammar is:
`Power` -> `Unary` `**` `Power` (Right associative)
`Unary` -> `+` `Unary` | `-` `Unary` | `Primary`
If `Power` calls `Unary` for its operands, then `Unary` is lower precedence?
Wait, if `Power` is the rule for `**`, and it calls `Unary` to get operands, then `Unary` is a sub-component.
If `Unary` is lower precedence (level 3) and `Power` is higher (level 4), then `Power` is evaluated *after* `Unary`?
No, usually higher precedence operators are deeper in the parse tree.
Wait, if `Power` is higher precedence, it means it binds tighter.
But `Power` is defined in terms of `Unary`.
If `Power` calls `Unary`, then `Unary` is parsed first?
Actually, in recursive descent:
`parse_power()` calls `parse_unary()` to get left operand.
Then checks for `**`.
If found, calls `parse_power()` (for right operand, right associative) or `parse_unary()`?
If right operand can start with unary signs ("2 ** -1"), then right operand must be parsed as a `Unary` expression (or higher).
If `**` is higher precedence than unary, then `**` should be able to "see through" unary?
No.
Let's look at the example "2 ** -1" = 0.5.
This means `2 ** (-1)`.
So the right operand of `**` is `-1`.
`-1` is a unary expression.
So the right operand of `**` is a `Unary` expression.
This implies that `Unary` is a component of `Power`.
If `Unary` is a component, it is "inside" `Power`.
In terms of precedence, if `Power` contains `Unary`, `Power` is higher precedence?
Wait, `2 + 3 * 4`. `*` is higher. `Term` contains `Factor`.
`Term` (for `*`) calls `Factor` (for numbers).
So `Factor` is lower precedence (or base level).
Here, `Power` (for `**`) calls `Unary` (for `-`).
So `Unary` is lower precedence than `Power`?
Wait, if `Unary` is lower precedence, it means it binds looser.
But `-` is a prefix operator.
Actually, the precedence list says:
3. unary
4. **
If 4 > 3, then `**` is higher precedence.
But if `Power` calls `Unary`, then `Unary` is parsed first?
Actually, in `2 ** -1`, we parse `2` (Primary), then see `**`.
We need to parse the right operand.
The right operand starts with `-`.
If `**` is higher precedence, maybe it means `**` binds the operands of `**` more tightly?
But `-` is an operator.
Maybe the precedence list is about *binding strength* of operators.
If `**` is higher precedence than unary, then `**` binds tighter.
But unary is prefix.
Maybe the list is just defining the order of evaluation or parsing levels.
Let's assume the standard interpretation:
Level 1: Binary `+`, `-`
Level 2: Binary `*`, `/`, `%`
Level 3: Unary `+`, `-`
Level 4: `**`

Wait, if `**` is Level 4 (highest), it should be parsed last?
No, highest precedence means it is evaluated first (or binds tightest).
But in `2 ** -1`, `**` is between `2` and `-`.
If `**` is highest, it should bind `2` and `1`?
But `-` is in between.
Maybe the precedence list is actually:
1. Binary +/-
2. Binary */%
3. **
4. Unary +/-
Wait, if Unary is highest, then `-2` is a unit.
Then `-2 ** 2` would be `(-2) ** 2` = 4.
But prompt says `-2 ** 2` is -4.
So `**` must be higher precedence than Unary.
So the list order (1 lowest, 4 highest) is correct: `**` > Unary.
But how does `**` bind in `2 ** -1`?
If `**` is higher precedence, it binds `2` and `1`?
No, `-` is an operator.
Maybe the grammar is:
`Expr` -> `Term` { `+` `Term` | `-` `Term` }
`Term` -> `Power` { `*` `Power` | `/` `Power` | `%` `Power` }
`Power` -> `Unary` { `**` `Unary` }  <-- Wait, right associative.
If `Power` is right associative, it should be `Unary` `**` `Power`.
But if `Power` calls `Unary` for operands, then `Unary` is lower precedence?
Wait, if `Power` is defined as `Unary` `**` `Power`, then `Power` is higher precedence than `Unary`?
No, `Power` is the rule for `**`. `Unary` is the rule for `-`.
If `Power` calls `Unary`, then `Unary` is a sub-expression.
Sub-expressions are evaluated before the operator combining them?
No, in `2 + 3`, `+` combines `2` and `3`.
If `+` is lower precedence, it is higher in the tree.
If `*` is higher precedence, it is lower in the tree.
So if `**` is higher precedence than unary, `**` should be lower in the tree than unary?
But unary is prefix.
In `2 ** -1`, the tree would be:
   **
  /  \
 2    -
      1
Here `**` is root, `-` is child.
So `**` is higher in the tree (closer to root) than `-`?
Wait, root is top.
If `**` is root, it is higher precedence?
No, usually root is lowest precedence (evaluated last).
Leaves are highest precedence (evaluated first).
Wait, `2 + 3 * 4`.
Tree:
   +
  / \
 2   *
    / \
   3   4
`*` is lower in tree (closer to leaves). `*` has higher precedence.
So if `**` has higher precedence than unary, `**` should be lower in tree than unary.
But in `2 ** -1`, `**` is the operator.
If `**` is higher precedence, it should be lower in tree.
But `**` is the main operator here.
Wait, if `**` is higher precedence, it binds tighter.
In `2 ** -1`, `**` binds `2` and `-1`.
If `-` was higher precedence, it would bind `2` and `1`? No.
If `-` was higher precedence, it would bind to `1` first?
`-1` is a unit.
If `-` is higher precedence, `2 ** -1` is `2 ** (-1)`.
If `**` is higher precedence, `2 ** -1` is `(2 ** -) 1`? No.
Actually, if `**` is higher precedence, it grabs operands.
But `-` is an operator.
Maybe the issue is that unary operators are not "operators" in the binary sense, but modifiers.
Let's look at the grammar again.
If `**` is higher precedence, it means it is evaluated before unary?
No, that doesn't make sense for prefix.
Maybe the precedence list is just defining the parsing levels.
Level 1: Binary +/-
Level 2: Binary */%
Level 3: Unary +/-
Level 4: **

Wait, if Level 4 is highest, it is parsed last?
No, usually parsing goes from lowest precedence to highest?
Or highest to lowest?
In recursive descent, we usually write functions for each level.
`parse_expr` (Level 1) calls `parse_term` (Level 2).
`parse_term` calls `parse_power` (Level 4? or 3?).
If `**` is Level 4 (highest), it should be called by `parse_term`?
Wait, if `**` is highest, it binds tightest.
So `2 ** 3` is a unit.
So `parse_term` (Level 2) should handle `**`?
But `**` is higher than `*` (Level 2).
So `**` should be inside `parse_term`?
No, `**` is higher precedence than `*`.
So `2 * 3 ** 4` should be `2 * (3 ** 4)`.
So `**` binds tighter.
So `**` should be parsed *before* `*`?
In recursive descent, lower precedence functions call higher precedence functions.
`parse_expr` (low) calls `parse_term` (high).
`parse_term` (high) calls `parse_factor` (higher).
So if `**` is highest, it should be at the bottom of the call stack (called by others).
But `**` is an operator.
Wait, if `**` is highest precedence, it is like a factor.
But `**` is binary.
Usually, factors are numbers/parens.
But here, `**` is an operator.
Maybe the hierarchy is:
`Expr` -> `Term` { `+` `Term` | `-` `Term` }
`Term` -> `Power` { `*` `Power` | `/` `Power` | `%` `Power` }
`Power` -> `Unary` { `**` `Power` }  <-- Right associative
`Unary` -> `+` `Unary` | `-` `Unary` | `Primary`
`Primary` -> `Number` | `Name` | `(` `Expr` `)`

Let's check this grammar against examples.
1. `-2 ** 2`
   - `Expr` calls `Term`
   - `Term` calls `Power`
   - `Power` calls `Unary`
   - `Unary` sees `-`, calls `Unary` recursively.
   - Inner `Unary` sees `2` (Primary). Returns 2.
   - Outer `Unary` returns -2.
   - `Power` has left operand -2.
   - `Power` sees `**`.
   - `Power` calls `Power` (right operand).
   - Right `Power` calls `Unary`.
   - `Unary` sees `2` (Primary). Returns 2.
   - Right `Power` returns 2.
   - `Power` computes (-2) ** 2 = 4.
   - Result 4.
   - **Contradiction**: Prompt says `-2 ** 2` is -4.
   - My grammar gives 4.
   - So `**` must be higher precedence than unary?
   - Wait, if `**` is higher precedence, it should bind tighter.
   - In `-2 ** 2`, if `**` is higher, it binds `2` and `2`.
   - So `-(2 ** 2)`.
   - This requires `**` to be parsed *before* unary `-` is applied?
   - Or rather, `**` should be at a level *below* unary in the call stack?
   - No, if `**` is higher precedence, it is evaluated later?
   - Wait, precedence means binding strength.
   - High precedence = binds tight = evaluated first (usually).
   - If `**` binds tight, it grabs `2` and `2`.
   - But `-` is to the left.
   - If `**` is higher precedence, it is "stronger".
   - But `-` is unary.
   - Maybe unary is lower precedence?
   - If unary is lower precedence, it is applied *after* `**`?
   - If unary is lower precedence, it means it's a looser binding.
   - But unary is prefix.
   - Maybe the grammar should be:
     `Power` -> `Unary` `**` `Power` ? No.
     `Power` -> `Primary` `**` `Power` ?
     And `Unary` wraps `Power`?
     `Unary` -> `+` `Unary` | `-` `Unary` | `Power`
     If `Unary` wraps `Power`, then `Power` is higher precedence.
     Let's trace `-2 ** 2` with `Unary` wrapping `Power`.
     - `Expr` -> `Term` -> `Power`
     - `Power` parses `2` (Primary).
     - `Power` sees `**`.
     - `Power` calls `Power` (right).
     - Right `Power` calls `Unary`.
     - `Unary` sees `-`.
     - `Unary` calls `Unary` (recursive).
     - Inner `Unary` calls `Power`.
     - Inner `Power` parses `2`.
     - Inner `Power` returns 2.
     - Inner `Unary` returns -2.
     - Right `Power` returns -2.
     - Left `Power` computes 2 ** (-2) = 0.25.
     - **Contradiction**: Prompt says `-2 ** 2` is -4.
     - Wait, `-2 ** 2` is -4.
     - My trace gave 0.25.
     - Why? Because I put `**` inside `Power` which calls `Unary` for right operand?
     - Wait, if `Power` calls `Unary` for right operand, then `-` is applied to `2` (right operand).
     - So `2 ** (-2)`.
     - But we want `-(2 ** 2)`.
     - This means the `-` should be applied to the result of `2 ** 2`.
     - So `-` must be *outside* `**`.
     - So `**` must be higher precedence than `-`.
     - If `**` is higher precedence, it binds `2` and `2` first.
     - Then `-` applies to the result.
     - But `-` is prefix.
     - How can a prefix operator apply to the result of a binary operator to its right?
     - It can't, unless the prefix operator is at a higher level in the parse tree (lower precedence).
     - Wait, if `-` is at a higher level (lower precedence), it wraps the `**` expression.
     - So `Unary` (for `-`) should call `Power` (for `**`).
     - Let's re-evaluate:
       `Unary` -> `+` `Unary` | `-` `Unary` | `Power`
       `Power` -> `Primary` `**` `Power` (Right associative)
       Wait, if `Power` calls `Primary` for left operand, and `Power` for right operand.
       And `Unary` wraps `Power`.
       Trace `-2 ** 2`:
       - `Expr` -> `Term` -> `Power`
       - `Power` calls `Unary` (for left operand? No, `Power` usually calls lower precedence).
       - Wait, if `Unary` is higher precedence (level 3) and `Power` is lower (level 4)?
       - No, list says 3 < 4. So `Power` (4) is higher precedence.
       - If `Power` is higher precedence, it should be called by `Unary`?
       - No, higher precedence operators are deeper in the tree.
       - So `Unary` (lower precedence) should call `Power` (higher precedence).
       - Let's check:
         `Unary` -> `+` `Unary` | `-` `Unary` | `Power`
         `Power` -> `Primary` `**` `Power`
         Trace `-2 ** 2`:
         - `Expr` -> `Term` -> `Power`
         - `Power` calls `Unary` (for left operand).
         - `Unary` sees `-`.
         - `Unary` calls `Unary` (recursive).
         - Inner `Unary` calls `Power`.
         - Inner `Power` calls `Unary` (for left operand).
         - Inner `Unary` calls `Power`.
         - Inner `Power` calls `Primary` -> `2`.
         - Inner `Power` sees `**`.
         - Inner `Power` calls `Power` (right operand).
         - Right `Power` calls `Unary`.
         - Right `Unary` calls `Power`.
         - Right `Power` calls `Primary` -> `2`.
         - Right `Power` returns 2.
         - Inner `Power` computes 2 ** 2 = 4.
         - Inner `Unary` returns 4.
         - Outer `Unary` (the first `-`) sees result 4.
         - Outer `Unary` returns -4.
         - Result -4.
         - **Matches example!**

       Let's check "2 ** -1".
       - `Expr` -> `Term` -> `Power`
       - `Power` calls `Unary` (left).
       - `Unary` calls `Power`.
       - `Power` calls `Primary` -> `2`.
       - `Power` sees `**`.
       - `Power` calls `Power` (right).
       - Right `Power` calls `Unary`.
       - `Unary` sees `-`.
       - `Unary` calls `Unary` (recursive).
       - Inner `Unary` calls `Power`.
       - Inner `Power` calls `Primary` -> `1`.
       - Inner `Power` returns 1.
       - Inner `Unary` returns -1.
       - Right `Power` returns -1.
       - `Power` computes 2 ** (-1) = 0.5.
       - **Matches example!**

       Let's check "2 ** 3 ** 2".
       - `Power` (left) calls `Unary` -> `Power` -> `2`.
       - `Power` sees `**`.
       - `Power` calls `Power` (right).
       - Right `Power` calls `Unary` -> `Power` -> `3`.
       - Right `Power` sees `**`.
       - Right `Power` calls `Power` (right-right).
       - Right-right `Power` calls `Unary` -> `Power` -> `2`.
       - Right-right returns 2.
       - Right `Power` computes 3 ** 2 = 9.
       - Left `Power` computes 2 ** 9 = 512.
       - **Matches example!**

       Let's check "2 ** -3 ** 2".
       - Left `Power` (2) sees `**`.
       - Right `Power` calls `Unary`.
       - `Unary` sees `-`.
       - `Unary` calls `Unary` (recursive).
       - Inner `Unary` calls `Power`.
       - Inner `Power` calls `Unary` -> `Power` -> `3`.
       - Inner `Power` sees `**`.
       - Inner `Power` calls `Power` (right).
       - Right `Power` calls `Unary` -> `Power` -> `2`.
       - Right `Power` returns 2.
       - Inner `Power` computes 3 ** 2 = 9.
       - Inner `Unary` returns -9.
       - Right `Power` returns -9.
       - Left `Power` computes 2 ** (-9).
       - **Matches example!**

       Let's check "2*-3".
       - `Expr` -> `Term`
       - `Term` calls `Power` (left).
       - `Power` calls `Unary` -> `Power` -> `2`.
       - `Term` sees `*`.
       - `Term` calls `Power` (right).
       - Right `Power` calls `Unary`.
       - `Unary` sees `-`.
       - `Unary` calls `Unary` (recursive).
       - Inner `Unary` calls `Power`.
       - Inner `Power` calls `Primary` -> `3`.
       - Inner `Power` returns 3.
       - Inner `Unary` returns -3.
       - Right `Power` returns -3.
       - `Term` computes 2 * (-3) = -6.
       - **Matches example!**

       Let's check "--3".
       - `Unary` sees `-`.
       - Calls `Unary`.
       - Inner `Unary` sees `-`.
       - Calls `Unary`.
       - Innermost `Unary` calls `Power`.
       - `Power` calls `Primary` -> `3`.
       - Returns 3.
       - Inner `Unary` returns -3.
       - Outer `Unary` returns -(-3) = 3.
       - **Matches example!**

       Let's check precedence order.
       1. Binary +/-
       2. Binary */%
       3. Unary +/-
       4. **
       Wait, in my grammar:
       `Expr` (binary +/-) calls `Term` (binary */%).
       `Term` calls `Power` (**).
       `Power` calls `Unary` (unary +/-).
       `Unary` calls `Power` (**).
       Wait, `Unary` calls `Power`?
       If `Unary` calls `Power`, then `Power` is lower precedence?
       No, if `Unary` calls `Power`, `Power` is evaluated first (deeper).
       So `Power` is higher precedence.
       But `Power` is `**`.
       So `**` is higher precedence than unary.
       This matches the list (4 > 3).
       Wait, but `Unary` is level 3, `Power` is level 4.
       If `Power` is higher precedence, it should be called by `Unary`.
       Yes.
       But wait, `Power` is defined as `Primary` `**` `Power`.
       And `Unary` is defined as `-` `Unary` | `Power`.
       So `Unary` can be a `Power` expression.
       This means `**` is a component of `Unary`.
       So `**` is "inside" unary.
       So `**` is higher precedence.
       Correct.

       Wait, what about `2 * 3 ** 4`?
       `Term` (for `*`) calls `Power` (for `**`).
       `Power` parses `3 ** 4`.
       Then `Term`