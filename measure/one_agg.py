# The oscillator one sample at a time against reference A from the ON rows
# of measure/one.cpp: the least of each cell over the passes and over the
# layouts of a family (main, mainc, tgt and the same names with 2, 3 or 4
# after them; any other set is a family of its own), the reference's the
# least over every build's rows.
# 1. Hashes: every set's held and moving samples against main's.
# 2. For each correction and waveform: the ten pitches, held and moving, of
#    every family, and the reference (held local, held in memory, moving
#    local, moving in memory).
# 3. Each family against main: the cells behind beyond the spread of mainc
#    and 1 %, and the rows with five pitches or more behind.
# 4. Each family against the reference in memory, moving and held: the
#    cells behind and the mean excess (the mean over the cells of
#    max(0, ours / reference - 1)).
import sys

FAMILIES = ('main', 'mainc', 'tgt')
WAVES = ['tri', 'lin', 'saw', 'sq', 'sin']

cells = {}
refs = {}
hashes = {}
sizes = set()
for text in open(sys.argv[1], encoding='utf-8', errors='replace'):
    p = text.split()
    if len(p) >= 4 and p[0] == 'SZ':
        sizes.add(' '.join(p[1:4]))
        continue
    if len(p) < 16 or p[0] != 'ON' or p[7] != '|' or p[13] != 'hash':
        continue
    s, mode, wave, f = p[1], p[2], p[3], float(p[4])
    ours = [float(p[5]), float(p[6])]
    ra = [float(x) for x in p[8:13]]
    fam = s.rstrip('234')
    if fam not in FAMILIES:
        fam = s
    k = (mode, wave, f)
    old = cells.setdefault(k, {}).get(fam)
    cells[k][fam] = ours if old is None else [min(a, b) for a, b in zip(old, ours)]
    hashes.setdefault(k, {}).setdefault(s, set()).add((p[14], p[15]))
    if ra[1] > 0:
        r = refs.get(k)
        refs[k] = ra if r is None else [min(a, b) for a, b in zip(r, ra)]

for z in sorted(sizes):
    print('SIZE', z)

# 1. Hashes.
bad = 0
same = 0
for k in sorted(hashes):
    h = hashes[k]
    base = h.get('main')
    if base is None or len(base) != 1:
        print('HASH no single main for', k, base)
        bad += 1
        continue
    for s, v in sorted(h.items()):
        if v != base:
            print('HASH differs', k, s, sorted(v), 'main', sorted(base))
            bad += 1
        else:
            same += 1
print('HASHES %d sets x cells the same as main, %d differ' % (same, bad))

fams = sorted(set(f for c in cells.values() for f in c), key=lambda x: (x not in FAMILIES, FAMILIES.index(x) if x in FAMILIES else 0, x))
keys = sorted(cells, key=lambda k: (k[0], WAVES.index(k[1]) if k[1] in WAVES else 9, k[2]))

# 2. Tables.
for mode in ('poly', 'table'):
    for wave in WAVES:
        ks = [k for k in keys if k[0] == mode and k[1] == wave]
        if not ks:
            continue
        print('== %s %s: held / moving by family | reference held local, held memory, moving local, moving memory' % (mode, wave))
        print('%8s ' % 'Hz' + ' '.join('%15s' % f for f in fams) + ' | ref')
        for k in ks:
            c = cells[k]
            row = ' '.join('%7.3f/%7.3f' % tuple(c[f]) if f in c else '%15s' % '-' for f in fams)
            r = refs.get(k)
            rs = '%.3f %.3f %.3f %.3f' % (r[1], r[2], r[3], r[4]) if r else '-'
            print('%8.0f %s | %s' % (k[2], row, rs))

# 3. Against main.
for fam in fams:
    if fam == 'main':
        continue
    behind = []
    rows = {}
    for k in keys:
        c = cells[k]
        if fam not in c or 'main' not in c:
            continue
        for way, j in (('held', 0), ('moving', 1)):
            m = c['main'][j]
            spread = c['mainc'][j] / m if 'mainc' in c and fam != 'mainc' else 1.0
            ratio = c[fam][j] / m
            if ratio > max(spread, 1.01):
                behind.append((k, way, ratio, spread))
                rows[(k[0], k[1], way)] = rows.get((k[0], k[1], way), 0) + 1
    print('== %s against main: %d cells behind beyond mainc and 1 %%' % (fam, len(behind)))
    for k, way, ratio, spread in behind:
        print('   %s %s %s %.0f: %.3f (mainc %.3f)' % (k[0], k[1], way, k[2], ratio, spread))
    for r, n in sorted(rows.items()):
        if n >= 5:
            print('   ROW %s %s %s: %d pitches behind' % (r[0], r[1], r[2], n))

# 4. Against the reference in memory.
for fam in fams:
    for way, j, rj in (('moving', 1, 4), ('held', 0, 2)):
        n = 0
        total = 0
        excess = 0.0
        per = {}
        for k in keys:
            c = cells[k]
            r = refs.get(k)
            if fam not in c or r is None or r[rj] <= 0:
                continue
            total += 1
            x = c[fam][j] / r[rj] - 1.0
            if x > 0:
                n += 1
                excess += x
                per.setdefault((k[0], k[1]), []).append(k[2])
        mean = excess / total if total else 0.0
        print('REF %s %s: %d of %d cells behind the reference in memory, mean excess %.4f' % (fam, way, n, total, mean))
        for (mode, wave), fs in sorted(per.items()):
            print('   %s %s: %s' % (mode, wave, ' '.join('%.0f' % f for f in fs)))
