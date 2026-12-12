"""Identify the changed samples by comparison with an uninterrupted table."""
from array import array
import json
from pathlib import Path
import math
import sys

def load(which):
    rows = [s.split() for s in Path(which + "-ramp.txt").read_text().splitlines() if s.startswith("RAMP ")]
    samples = array("f", Path(which + "-ramp.bin").read_bytes())
    assert len(rows) == 3 and len(samples) == 3 * 65536
    result = {}
    for i, row in enumerate(rows):
        _, wave, f, stamp, calls, single, at, flags = row
        key = (wave, f)
        assert calls == single and flags == "0" and key not in result, row
        result[key] = (stamp, int(calls), int(at), samples[65536*i:65536*(i+1)])
    return result

def profiles(name):
    result = {}
    for line in Path(name).read_text().splitlines():
        p = line.split()
        assert len(p) == 8 and p[0] == "PROFILE" and p[-1] == "0"
        result[tuple(p[1:6])] = p[6]
    assert len(result) == 2040
    return result

if len(sys.argv) > 1:
    a, b = profiles("old-profiles.txt"), profiles("profiles.txt")
    assert a.keys() == b.keys()
    check = json.loads(Path("changes.json").read_text())
    for key in a:
        if a[key] == b[key]:
            continue
        assert key[0] == "1" and key[2] == "2" and key[-1] == "16", key
        pair = check.pop(key[1] + " " + key[3])
        assert pair == [a[key], b[key]], (key, pair, a[key], b[key])
    assert not check, check
    print("verified profiles", sys.argv[1], len(a))
    raise SystemExit(0)

old, ref, now = map(load, ("trace", "table", "target"))
assert old.keys() == ref.keys() == now.keys() == {("1", "3000"), ("2", "1500"), ("4", "1500")}
changes = {}
for key, (stamp, calls, at, before) in old.items():
    exact, c, first, after = now[key]
    assert c == 0 and first == -1 and ref[key][1:3] == (0, -1), (key, calls, at, c, first)
    assert exact == ref[key][0] and after.tobytes() == ref[key][3].tobytes(), key
    assert all(map(math.isfinite, before)) and all(map(math.isfinite, after))
    changed = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
    if not changed:
        assert calls == 0 and at == -1 and stamp == exact
        print("stable ramp", *key, stamp)
        continue
    peak = max(abs(x - y) for x, y in zip(before, after))
    print("proved ramp", *key, stamp, exact, calls, at, len(changed), min(changed), max(changed), peak)
    assert calls == 1 and at == 15 and min(changed) > at and stamp != exact
    changes[" ".join(key)] = [stamp, exact]
Path("changes.json").write_text(json.dumps(changes))
