"""Preserve each reference sample stream and compare both interfaces."""
import sys
from pathlib import Path

def read(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p or p[0] != "CURVE":
            continue
        key = tuple(p[1:4])
        assert key not in out
        assert p[5] == "294912" and p[7] == "0" and p[13] == "0", p
        assert p[3] in ("0", "1", "2", "3") and p[1] in ("4", "8")
        out[key] = p
    assert len(out) in (8, 16)
    return out

old, candidate = [read(p) for p in sys.argv[1:]]
assert set(old) == set(candidate)
assert any(int(v[9]) > 0 for v in old.values())
for key, line in candidate.items():
    expected = old[key]
    if line[16] != expected[16] or line[17] != expected[16] or line[9] != "0":
        print("PREVIOUS", *expected)
        print("CURRENT", *line)
    assert line[16] == expected[16] and line[17] == expected[16], key
    assert line[9] == "0" and line[11] == "0" and float(line[15]) == 0.0, key
print("CHECKED", len(old), sum(int(v[5]) for v in old.values()), "different before", sum(int(v[9]) for v in old.values()))
