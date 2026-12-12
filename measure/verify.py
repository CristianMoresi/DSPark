"""Check every pass, including the fixed control, before using any timing."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

kind = sys.argv[1]
passes, layouts = map(int, sys.argv[2:])
one = kind == "one"
assert kind in ("one", "census") and passes >= 2 and layouts >= 2
source = Path("ones.txt" if one else "rows.txt")
families = ("main", "mainc", "tgt", "cold", "gate", "whole", "prior")
expected = {f + suffix for f in families for suffix in ("", "2", "3", "4")[:layouts]}
pitch = {110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080, 375, 750, 1500, 3000, 6000, 12000}
end = Counter()
rows = Counter()
size = {}
hashes = {}
for line in source.read_text().splitlines():
    p = line.split()
    if not p:
        continue
    name = p[1]
    assert name in expected, name
    family = name.rstrip("234")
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
proof = json.loads(Path('changes.json').read_text())
for key, stream in hashes.items():
    assert set(stream) == set(families)
    assert stream["main"] == stream["mainc"], key
    claim = {"saw": "1", "sq": "2", "lin": "4"}.get(key[1], "") + " " + str(int(float(key[3])))
    expected = list(stream["main"])
    if key[0] == "table" and key[2] == "ramp" and claim in proof:
        pair = proof.pop(claim)
        assert expected[0] == pair[0] and pair[0] != pair[1], (key, pair, expected)
        expected[0] = pair[1]
        changes[claim] += 1
    assert all(stream[f] == expected for f in families[2:]), (key, stream, expected)
    if key[2] == "moving1":
        assert stream == hashes[(key[0], key[1], "moving", key[3])]
assert not proof, proof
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
