# The oscillator against reference A from the CE rows of measure/census.cpp,
# second measurement of the line of pitch (the least of each cell over the
# passes and over the four layouts of a family: main, mainc, tgt and the
# same names with 2, 3 or 4 after them; the reference's the least over every
# build's rows). Ways: held, moving,
# moving1 (moving's figures against the reference one sample at a time with
# the same frequencies) and ramp (the same signal for both).
# 1. For each correction, waveform and way: main / reference at the ten
#    pitches, and the cells behind it.
# 2. Each pair (set against base, the spread of the base's second layout):
#    mean and least ratio by column, the cells behind beyond the spread and
#    1 %, and whether the samples are the base's.
# 3. Per set, the cells behind the reference by way (above 1 by more than
#    the spread of the set's own second layout and 1 %).
import sys

COLS = ['b16', 'b64', 'b512', 'b1']
WAVES = ['tri', 'lin', 'saw', 'sq', 'sin']
WAYS = ['held', 'moving', 'moving1', 'ramp']
# Each family is read at its best layout, so no pair has a spread of its own.
SECOND = {}
PAIRS = [('mainc', 'main', ''), ('tgt', 'main', ''), ('xk', 'tgt', ''), ('xr', 'tgt', ''), ('xh', 'tgt', ''),
         ('pz', 'tgt', ''), ('pk', 'tgt', ''), ('pu', 'tgt', '')]
FAMILIES = ('main', 'mainc', 'tgt')

cells = {}
refs = {}
hashes = {}
sizes = set()
for text in open(sys.argv[1], encoding='utf-8', errors='replace'):
    p = text.split()
    if len(p) >= 4 and p[0] == 'SZ':
        sizes.add(' '.join(p[1:4]))
        continue
    if len(p) < 15 or p[0] != 'CE' or p[10] != 'ref':
        continue
    s, mode, wave, way, f = p[1], p[2], p[3], p[4], float(p[5])
    ns = [float(x) for x in p[6:10]]
    ra = [float(x) for x in p[11:15]]
    k = (mode, wave, way, f)
    old = cells.setdefault(k, {}).get(s)
    cells[k][s] = ns if old is None else [min(a, b) for a, b in zip(old, ns)]
    if len(p) >= 20 and p[15] == 'hash':
        hashes.setdefault(k, {})[s] = p[16:20]
    if ra[0] > 0:
        r = refs.get(k)
        refs[k] = ra if r is None else [min(a, b) for a, b in zip(r, ra)]

for z in sorted(sizes):
    print('SIZE', z)
layouts = {}
for k, c in cells.items():
    for s, ns in c.items():
        f = s.rstrip('234')
        if f not in FAMILIES:
            f = s
        layouts.setdefault(k, {}).setdefault(f, []).append(ns)
cells = {k: {f: [min(x) for x in zip(*v)] for f, v in c.items()} for k, c in layouts.items()}
sets = sorted(set(s for c in cells.values() for s in c))


def spread(c, s, j):
    t = SECOND.get(s)
    if not t or t not in c or s not in c or c[s][j] <= 0:
        return 0.0
    return abs(c[t][j] / c[s][j] - 1.0)


print('=== 1. main against the reference: pitch | main ns b16 b64 b512 b1 | ref ns | main/ref')
for mode in ('poly', 'table'):
    for wave in WAVES:
        for way in WAYS:
            keys = sorted(k for k in cells if k[:3] == (mode, wave, way) and 'main' in cells[k])
            if not keys or not any(k in refs for k in keys):
                continue
            print('--- %s %s %s' % (mode, wave, way))
            for k in keys:
                m = cells[k]['main']
                r = refs.get(k, [0] * 4)
                print('%8.1f | %s | %s | %s' % (k[3], ' '.join('%5.2f' % x for x in m), ' '.join('%5.2f' % x for x in r),
                                                ' '.join('%4.2f' % (x / y) if y > 0 else '  - ' for x, y in zip(m, r))))

print('=== 2. pairs: set/base mean and least by column, cells behind beyond the spread of the base and 1 %')
for s, base, ctl in PAIRS:
    if s not in sets or base not in sets:
        continue
    total = 0
    for mode in ('poly', 'table'):
        for wave in WAVES:
            for way in WAYS:
                if way == 'moving1':
                    continue
                keys = sorted(k for k in cells if k[:3] == (mode, wave, way) and s in cells[k] and base in cells[k])
                if not keys:
                    continue
                rs = [[] for _ in COLS]
                late = []
                same = True
                for k in keys:
                    c = cells[k]
                    for j in range(4):
                        b = c[base][j]
                        r = c[s][j] / b if b > 0 else 1.0
                        rs[j].append(r)
                        spr = abs(c[ctl][j] / b - 1.0) if ctl in c and b > 0 and ctl != s else 0.0
                        if r > 1.0 + max(spr, 0.01):
                            late.append('%g %s %.3f' % (k[3], COLS[j], r))
                    h = hashes.get(k, {})
                    if s in h and base in h and h[s] != h[base]:
                        same = False
                total += len(late)
                print('PAIR %-5s/%-4s %-5s %-3s %-6s mean %s  least %s  behind %2d%s  samples %s' % (
                    s, base, mode, wave, way, ' '.join('%.3f' % (sum(x) / len(x)) for x in rs),
                    ' '.join('%.3f' % min(x) for x in rs), len(late), (' (' + '; '.join(late[:6]) + ')') if late else '',
                    'same' if same else 'OTHER'))
    print('PAIRTOTAL %s/%s %d cells behind' % (s, base, total))

print('=== 3. cells behind the reference (of 10 pitches) b16 b64 b512 b1 by set')
for s in sets:
    grand = {}
    for mode in ('poly', 'table'):
        for wave in WAVES:
            for way in WAYS:
                keys = sorted(k for k in cells if k[:3] == (mode, wave, way) and s in cells[k] and k in refs)
                if not keys:
                    continue
                n = [0] * 4
                worst = [0.0] * 4
                for k in keys:
                    c = cells[k]
                    for j in range(4):
                        r = c[s][j] / refs[k][j] if refs[k][j] > 0 else 0.0
                        worst[j] = max(worst[j], r)
                        if r > 1.0 + max(spread(c, s, j), 0.01):
                            n[j] += 1
                grand[way] = grand.get(way, 0) + sum(n)
                print('REF %-5s %-5s %-3s %-7s %2d %2d %2d %2d   worst %s' % (s, mode, wave, way, n[0], n[1], n[2], n[3],
                                                                         ' '.join('%.2f' % x for x in worst)))
    print('REFTOTAL %-5s %s' % (s, '  '.join('%s %d' % (w, grand.get(w, 0)) for w in WAYS)))
