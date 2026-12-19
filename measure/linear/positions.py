"""Place timed functions at the same offsets in each build of a layout."""
from pathlib import Path
import subprocess
import re


def addresses(name):
    lines = Path("x_" + name + ".map").read_text(errors="replace").splitlines()
    result = {}
    for line in lines:
        bits = line.split()
        if len(bits) >= 4 and bits[0].startswith("0001:") and bits[3] == "f" and bits[1] in available:
            result[bits[1]] = int(bits[2], 16)
    return result


def rebuild(name, lengths):
    sequence = order[:]
    pads = []
    code = ['#include <intrin.h>']
    for i, size in enumerate(lengths):
        if not size:
            continue
        if size < 64 or size % 16 or size > 32768:
            raise ValueError(size)
        # Keep distinct bodies, even when two slots have the same size.
        fn = "spaceBefore" + str(i)
        pads.append("-INCLUDE:" + fn)
        code.append('extern "C" __declspec(noinline) void ' + fn + '(unsigned* value) {')
        code.append('    *value = ' + str(117440512 + i) + 'u;')
        code.extend(['    __nop();'] * (size - 12))
        code.append('}')
        sequence.insert(sequence.index(targets[i]), fn)
    if not pads:
        return
    Path("space.cpp").write_text("\n".join(code) + "\n")
    Path("padded.txt").write_text("\n".join(sequence) + "\n")
    base = "x_" + name
    lib = ["first.obj", "second.obj", "third.obj", "fourth.obj"] if name.startswith("ref-") else []
    run = ["cl", "-nologo", "-O2", "-Gy", "-EHsc", "-std:c++20", "space.cpp",
           base + ".obj", *lib, "-Fe" + base + ".exe", "-link", *pads,
           "-ORDER:@padded.txt", "-MAP:" + base + ".map"]
    with open("spaces.log", "a") as out:
        subprocess.run(run, stdout=out, stderr=subprocess.STDOUT, check=True)


order = Path("order.txt").read_text().splitlines()
targets = [name for name in order if re.match(r"^\?render\w+@bench@@", name)]
if not 5 <= len(targets) <= 8:
    raise ValueError(targets)
all_names = Path("built.txt").read_text().splitlines()
available = set(order)
maps = {name: addresses(name) for name in all_names}
common = set.intersection(*(set(data) for data in maps.values()))
if not set(targets) <= common:
    raise ValueError("A timed entry is absent")
# Record all candidate addresses before imposing any order. Keep
# anchors in their original places even when an earlier definition
# was folded into a definition beyond the last table entry.
anchors = [n for n in order if n.startswith("??$renderMovingTable@") and
           "Oscillator@M@dspark@@" in n]
with Path("order-census/input-positions.txt").open("w") as maps_out:
    print("Binaries", *all_names, file=maps_out)
    for symbol in order:
        if "@dspark@@" in symbol or "@bench@@" in symbol:
            print("Symbol", symbol, *(info.get(symbol, 0) for info in maps.values()), file=maps_out)
if len(anchors) != 3 or not set(anchors) <= common:
    raise ValueError(["Missing entry", [a for a in anchors if a not in common]])
ends = {name: data[targets[-1]] for name, data in maps.items()}
index = 0
for item in order:
    if item not in common or "@dspark@@" not in item or "<lambda" in item:
        continue
    values = {name: data[item] for name, data in maps.items()}
    if not all(value % 16 == 0 and value > ends[name] for name, value in values.items()):
        continue
    if index < len(anchors):
        if item == anchors[index]:
            index += 1
        elif any(value >= maps[name][anchors[index]] for name, value in values.items()):
            continue
    targets.append(item)
    ends = values

# Keep the three separate single precision moving table kernels covered.
table = [n for n in targets if n.startswith("??$renderMovingTable@") and
         "Oscillator@M@dspark@@" in n]
if len(table) != 3:
    raise ValueError(["Moving table", table])


def select(data):
    return [data[t] for t in targets]


report = Path("order-census/positions.txt").open("w")
for i, item in enumerate(targets):
    print("Entry", i, item, file=report)
original = {name: select(data) for name, data in maps.items()}
for index in sorted({name.split("-")[-1] for name in all_names}):
    group = [name for name in all_names if name.endswith("-" + index)]
    spaces = {}
    for name in group:
        values = original[name]
        # Include the bytes up to the first timed entry. The independent
        # interface can shift the whole group even with identical gaps.
        spaces[name] = [values[0]] + [b - a for a, b in zip(values, values[1:])]
        print("Original", name, *values, file=report)
    widths = [max(col) + (64 if min(col) != max(col) else 0)
              for col in zip(*spaces.values())]
    for name in group:
        rebuild(name, [w - s for w, s in zip(widths, spaces[name])])
    linked = {name: select(addresses(name)) for name in group}
    for name in group:
        print("Aligned", name, *linked[name], file=report)
    after = {tuple(values) for values in linked.values()}
    print("Matched internal entries", index, len(group), len(targets), len(after))
    if len(after) != 1:
        raise ValueError("Timed entries differ")
report.close()
