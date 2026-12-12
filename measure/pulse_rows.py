"""Independently verify the input controls used during timing."""
from pathlib import Path
import math

pitches = {110, 220, 375, 880, 1500, 3000, 5280, 6000, 7040}
labels = {"old", "tgt", "vcold", "vgate", "vwhole"}
rows = {}
for line in Path("sweep.txt").read_text().splitlines():
    p = line.split()
    assert p[0] == "PW" and len(p) == 9
    key = p[1], int(p[2]), int(p[3]), int(p[4])
    assert p[1] in labels and key[1] in pitches and key[2] in (1, 16, 64, 512) and key[3] in (0, 1)
    assert key not in rows
    rows[key] = (p[6], float(p[8]))
assert len(rows) == len(labels) * 72
changed = 0
for key, (h, e) in rows.items():
    label, f, block, first = key
    original = rows["old", f, block, 0][0]
    assert math.isfinite(e)
    if label == "old" and first == 1:
        changed += original != h
    else:
        assert original == h, key
        assert e < 1.2e-7, (key, e)
assert changed > 0
for label in sorted(labels):
    print("ORDER", label, "worst", max(v[1] for k, v in rows.items() if k[0] == label))
print("CHECKED", len(rows), "fixed", changed)
