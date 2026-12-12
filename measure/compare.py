"""Identify every changed stress path and enforce the partition contract."""
import sys
import re
from array import array
from pathlib import Path

a = Path("old-edge.txt").read_text().splitlines()
b = Path("edge.txt").read_text().splitlines()
assert len(a) == len(b), (len(a), len(b))
changes = []
for left, right in zip(a, b):
    if left == right:
        continue
    print("DIFFERENT", left, right)
    changes.append((left, right))
    assert left.startswith(("HOLD ", "GRID ", "MIX ")), left
    assert left.split(" hash ")[0] == right.split(" hash ")[0]
    assert " table 0 " not in left
for row in b:
    if row.startswith(("HOLD ", "GRID ", "MIX ")):
        assert not re.search(r"(differences|states|nonfinite) [1-9]", row), row
    assert not row.startswith(("DIFF ", "SWITCH ")), row
old = array("d", Path("original.bin").read_bytes())
now = array("d", Path("held.bin").read_bytes())
assert len(now) == len(old) and len(old) in (1179648, 2359296)
peak = max(abs(x - y) for x, y in zip(now, old))
print("changes", sys.argv[1], len(changes), "peak", peak)
if sys.argv[1] == ".":
    Path("first-edge.txt").write_text("\n".join(b))
    Path("first.bin").write_bytes(now.tobytes())
else:
    assert b == Path("first-edge.txt").read_text().splitlines()
    assert now.tobytes() == Path("first.bin").read_bytes()
