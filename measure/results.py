from pathlib import Path
import math

def read(name):
    result = {}
    for line in Path(name + ".txt").read_text().splitlines():
        p = line.split()
        if not p or p[0] != "WATCH":
            continue
        assert len(p) == 19, p
        key = tuple(map(int, p[1:5]))
        assert key not in result, key
        result[key] = p
    assert len(result) in (94, 188), len(result)
    return result

old = read("old")
trace = read("trace")
table = read("table")
target = read("target")
fixed = read("fixed")
assert fixed.keys() == target.keys() == old.keys()
assert old.keys() == trace.keys() == table.keys()
identical = 0
for key, natural in old.items():
    probe, plain = trace[key], table[key]
    assert natural[8:] == probe[8:], (key, natural, probe)
    assert int(plain[5]) == 0 and int(plain[7]) == 0, (key, plain)
    assert all(math.isfinite(float(x)) for p in (natural, probe, plain) for x in p[9:12])
    same = natural[16] == plain[16]
    identical += same
    print("PAIR", *key, *probe[5:12], *plain[9:12], int(same), int(natural[17] == plain[17]))
    new = target[key]
    assert new[8:] == fixed[key][8:], (key, new, fixed[key])
    assert new[17] == plain[17] and int(new[7]) == 0, (key, new, plain)
    event = key[-1]
    if event == 0:
        assert new[5:] == probe[5:], (key, new, probe)
    else:
        assert new[18] == plain[18] and float(new[9]) <= (1.e-10 if key[0] == 8 else 1.e-5), (key, new, plain)
        if event in (1, 3, 7, 8, 10, 12):
            assert int(new[5]) == 1 and int(new[6]) >= 4096, (key, new)
        else:
            assert new[16] == plain[16] and int(new[5]) == 0, (key, new, plain)
    print("FIX", *key, *new[5:16], int(new[18] == plain[18]), int(new[16] == plain[16]))
print("verified watch", len(old), identical)
