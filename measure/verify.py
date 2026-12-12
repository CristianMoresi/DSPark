"""Check every pass, including the fixed control, before using any timing."""
from collections import Counter
import math
from pathlib import Path
import sys

kind = sys.argv[1]
passes, layouts = map(int, sys.argv[2:])
one = kind == "one"
assert kind in ("one", "census") and passes >= 2 and layouts >= 2
source = Path("ones.txt" if one else "rows.txt")
families = ("main", "mainc", "tgt", "cold", "gate", "whole")
expected = {f + suffix for f in families for suffix in ("", "2", "3", "4")[:layouts]}
pitch = {110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080, 375, 750, 1500, 3000, 6000, 12000}
end = Counter()
rows = Counter()
ref_count = Counter()
ref_hash = {}
low = Counter()
low_hash = {}
size = {}
hashes = {}
for line in source.read_text().splitlines():
    p = line.split()
    if not p:
        continue
    name = p[1]
    assert name in expected, name
    family = name.rstrip("234")
    if p[0] == "WREF":
        assert len(p) == 5 and int(p[2]) in range(3, 9)
        assert 0 < float(p[3]) < 1.e6 and len(p[4]) == 16
        ref_count[name, p[2]] += 1
        assert ref_hash.setdefault(p[2], p[4]) == p[4], p
        continue
    if p[0] == "LOW":
        assert len(p) == 6 and int(p[2]) in range(9) and int(p[3]) in (1, 16, 64, 512)
        assert 0 < float(p[4]) < 1.e6 and len(p[5]) == 16
        low[name, p[2], p[3]] += 1
        assert low_hash.setdefault(p[2], p[5]) == p[5], p
        continue
    if p[0] == "SZ":
        obj = tuple(map(int, p[2:4]))
        assert size.setdefault(family, obj) == obj
        continue
    if p[0] == ("ONEND" if one else "CEND"):
        end[tuple(p[1:4])] += 1
        continue
    assert (len(p), p[0]) == ((16, "ON") if one else (20, "CE")), p
    offset = 5 if one else 6
    width = 2 if one else 4
    at = 13 if one else 15
    assert p[at] == "hash" and p[offset + width] == ("|" if one else "ref"), p
    assert p[2] in ("poly", "table") and p[3] in ("tri", "saw", "sq", "sin", "lin")
    assert one or p[4] in ("held", "moving", "moving1", "ramp")
    assert float(p[offset - 1]) in pitch
    values = list(map(float, p[offset:offset + width]))
    if p[3] != "sin":
        values.extend(map(float, p[offset + width + 1:at]))
    assert all(math.isfinite(x) and x > 0.0 for x in values), p
    rows[tuple(p[1:offset])] += 1
    key = tuple(p[2:offset])
    group = hashes.setdefault(key, {})
    assert group.setdefault(family, p[at + 1:]) == p[at + 1:], (key, family, name)
assert set(size) == set(families) and size["main"] == size["mainc"]
assert all(v == size["main"] for v in size.values()), size
count = 170 if one else 680
assert len(end) == 10 * len(expected) and set(end.values()) == {passes}
assert len(rows) == count * len(expected) and set(rows.values()) == {passes}
assert len(hashes) == count
changes = Counter()
for key, stream in hashes.items():
    assert set(stream) == set(families)
    assert stream["main"] == stream["mainc"], key
    assert len({tuple(v) for v in stream.values()}) == 1, (key, stream)
    if key[2] == "moving1":
        assert stream == hashes[(key[0], key[1], "moving", key[3])]
assert len(low) == 36*len(expected) and set(low.values()) == {passes}
assert len(ref_count) == 6*len(expected) and set(ref_count.values()) == {passes}
print("width steps", len(low), len(low_hash), len(ref_count))
print("verified", kind, sum(rows.values()), "rows", count, "profiles", size)
print("changes", dict(changes))

alt = {}
times = Counter()
for line in Path("poles.txt").read_text().splitlines():
    p = line.split()
    if p[0] == "INIT":
        continue
    assert len(p) == 7 and p[0] == "BR" and p[1] in ("lin", "saw"), p
    assert int(p[2]) in pitch and int(p[4]) in (1, 16, 64, 512)
    assert p[3] in ("held", "moving", "ramp") and 0 < float(p[5]) < 1.e6
    key = tuple(p[1:5])
    times[key] += 1
    assert alt.setdefault(key, p[6]) == p[6], key
    if p[3] != "ramp":
        assert alt.setdefault(key[:3], p[6]) == p[6], key
assert len(times) == 408 and set(times.values()) == {passes}
print("pole bank", len(times), "profiles")
