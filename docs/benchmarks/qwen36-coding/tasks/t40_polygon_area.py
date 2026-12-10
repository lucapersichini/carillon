ID = "t40-polygon-area"
TIER = 4
ENTRY = ["doubled_area", "boundary_points", "interior_points", "bounding_box", "all_inside"]

BUGGY = '''
from math import gcd


def doubled_area(points):
    """Twice the signed area of the simple polygon whose vertices, a list of at least three
    integer (x, y) points, are given in order (the last one connects back to the first), by the
    shoelace formula: positive for counter-clockwise order, negative for clockwise."""
    total = 0
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        total += x1 * y2 - x2 * y1
    return total


def boundary_points(points):
    """Number of integer points on the polygon's edges, vertices included."""
    count = 0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        count += gcd(abs(x2 - x1), abs(y2 - y1))
    return count


def interior_points(points):
    """Number of integer points strictly inside the polygon (Pick's theorem), for either
    vertex order."""
    return (abs(doubled_area(points)) - boundary_points(points) + 2) // 2


def bounding_box(points):
    """(min_x, min_y, max_x, max_y) of a non-empty list of points."""
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return (min(xs), min(ys), max(xs), max(ys))


def all_inside(box, points):
    """True when every point lies in the box (min_x, min_y, max_x, max_y), borders included;
    True for an empty list of points."""
    min_x, min_y, max_x, max_y = box
    for x, y in points:
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            return False
        return True
    return True
'''

REPORT = ("doubled_area gives 10 for the square (1, 1), (3, 1), (3, 3), (1, 3) instead of 8, so "
          "interior_points is wrong too; it only looks right for shapes with a corner at (0, 0). And "
          "all_inside((0, 0, 10, 10), [(1, 1), (50, 50)]) returns True.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


AREA_OLD = ("    for i in range(len(points) - 1):\n"
            "        x1, y1 = points[i]\n"
            "        x2, y2 = points[i + 1]\n")
AREA = (AREA_OLD, "    for i in range(len(points)):\n"
                  "        x1, y1 = points[i]\n"
                  "        x2, y2 = points[(i + 1) % len(points)]\n")
EARLY = ("            return False\n        return True\n    return True\n",
         "            return False\n    return True\n")

REFERENCE = _edit(BUGGY, AREA, EARLY)

MUTANTS = [
    BUGGY,
    # only the closing edge fixed
    _edit(BUGGY, AREA),
    # only the early return fixed
    _edit(BUGGY, EARLY),
    # both fixed, but the sign of the area dropped
    _edit(BUGGY, AREA, EARLY, ("        total += x1 * y2 - x2 * y1\n    return total\n",
                               "        total += x1 * y2 - x2 * y1\n    return abs(total)\n")),
]


def check(ns):
    da, bp, ip = ns["doubled_area"], ns["boundary_points"], ns["interior_points"]
    bb, all_inside = ns["bounding_box"], ns["all_inside"]
    square = [(1, 1), (3, 1), (3, 3), (1, 3)]
    assert da(square) == 8, "the closing edge counts"
    assert da(square[::-1]) == -8, "clockwise is negative"
    triangle = [(0, 0), (4, 0), (0, 3)]
    moved = [(2, 1), (6, 1), (2, 4)]
    assert da(triangle) == 12 and da(moved) == 12 and da(moved[::-1]) == -12
    ell = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
    assert da(ell) == 24 and da([(x + 5, y - 3) for x, y in ell]) == 24
    assert da([(x - 7, y + 2) for x, y in ell][::-1]) == -24
    assert bp(square) == 8 and ip(square) == 1 and ip(square[::-1]) == 1
    assert bp(triangle) == 8 and ip(triangle) == 3 and ip(moved) == 3 and ip(moved[::-1]) == 3
    assert bp(ell) == 16 and ip(ell) == 5 and ip([(x + 5, y - 3) for x, y in ell]) == 5
    assert bb(ell) == (0, 0, 4, 4) and bb([(3, -2)]) == (3, -2, 3, -2)
    assert bb([(5, -1), (-2, 7), (0, 0)]) == (-2, -1, 5, 7)
    assert all_inside((0, 0, 10, 10), [(1, 1), (50, 50)]) is False, "every point must be checked"
    assert all_inside((0, 0, 10, 10), []) is True
    assert all_inside((0, 0, 10, 10), [(0, 0), (10, 10), (0, 10), (5, 5)]) is True
    assert all_inside((0, 0, 10, 10), [(-1, 5)]) is False
    assert all_inside((0, 0, 10, 10), [(5, 5), (5, 5), (11, 5)]) is False
    assert all_inside(bb(ell), ell) is True
