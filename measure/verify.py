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
families = ("main", "mainc", "prev", "tgt", "p", "mw", "gain", "decay", "weight", "shape", "raw", "none", "flat", "fused", "fshare")
expected = {f + suffix for f in families for suffix in ("", "2", "3", "4")[:layouts]}
pitch = {110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080}
end = Counter()
rows = Counter()
size = {}
hashes = {}
integrated = Counter()
proof = {}
answers = []
for line in source.read_text().splitlines():
    p = line.split()
    if not p:
        continue
    name = p[1]
    assert name in expected, name
    family = name.rstrip("234")
    if p[0] == "INT":
        assert len(p) == 9 and p[2] in ("poly", "table") and float(p[4]) in pitch
        assert p[3] in (("held", "heldLocal", "heldMemory", "movingLocal", "movingMemory") if one
                        else ("held", "moving1", "ramp"))
        assert int(p[5]) in ((1,) if one or p[3] == "moving1" else (1, 16, 64, 512))
        assert 0 < float(p[6]) < 1.e6 and p[7] != p[8]
        key = tuple(p[3:6])
        assert proof.setdefault(key, p[7:]) == p[7:], (name, key)
        integrated[tuple(p[1:6])] += 1
        answers.append(line)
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
assert all(x <= y for item in size.values() for x, y in zip(item, size["main"])), size
count = 110 if one else 440
assert len(end) == 10 * len(expected) and set(end.values()) == {passes}
assert len(rows) == count * len(expected) and set(rows.values()) == {passes}
assert len(hashes) == count
changes = Counter()
for key, stream in hashes.items():
    assert set(stream) == set(families)
    assert stream["main"] == stream["mainc"], key
    for f in families[2:]:
        if stream["main"] != stream[f]:
            assert key[1] == "tri", (key, f)
            changes[(key[0], f)] += 1
    for first, second in (("tgt", "p"), ("fused", "fshare")):
        assert stream[first] == stream[second], (key, first, second)
    # The ablations can affect only the moving block of the smoothed triangle.
    for family in ("gain", "decay", "weight", "shape", "raw", "none", "flat"):
        if one or key[:2] != ("poly", "tri") or key[2] == "held":
            assert stream[family] == stream["p"], (key, family)
        else:
            assert stream[family][-1] == stream["p"][-1], (key, family, "sample")
    if not one and key[2] == "moving1":
        assert stream == hashes[(key[0], key[1], "moving", key[3])]
print("verified", kind, sum(rows.values()), "rows", count, "cells", size)
print("analog triangle changes", dict(changes))
nref = 55 if one else 99
assert len(integrated) == 2 * len(expected) * nref and set(integrated.values()) == {passes}
assert len(proof) == nref
print("integrated rows", len(answers), "profiles", len(proof))
Path("integrated-" + kind + ".txt").write_text("\n".join(answers) + "\n")
