"""Place timed functions at the same offsets in each build of a layout."""
from pathlib import Path
import subprocess
import re


def addresses(name):
    lines = Path("x_" + name + ".map").read_text(errors="replace").splitlines()
    result = {}
    for line in lines:
        bits = line.split()
        if len(bits) >= 4 and bits[0].startswith("0001:") and bits[1] in targets:
            result[bits[1]] = int(bits[2], 16)
    if list(result) != targets:
        raise ValueError([name, list(result)])
    return list(result.values())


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
        fn = "spaceAfter" + str(i)
        pads.append("-INCLUDE:" + fn)
        code.append('extern "C" __declspec(noinline) void ' + fn + '() {')
        code.extend(['    __nop();'] * (size - 3 - i))
        code.append('}')
        sequence.insert(sequence.index(targets[i]) + 1, fn)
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
original = {name: addresses(name) for name in all_names}
for index in sorted({name.split("-")[-1] for name in all_names}):
    group = [name for name in all_names if name.endswith("-" + index)]
    spaces = {}
    for name in group:
        values = original[name]
        spaces[name] = [b - a for a, b in zip(values, values[1:])]
    widths = [max(col) + (64 if min(col) != max(col) else 0)
              for col in zip(*spaces.values())]
    for name in group:
        rebuild(name, [w - s for w, s in zip(widths, spaces[name])])
    after = {tuple(addresses(name)) for name in group}
    print("Linked offsets", index, len(group), sorted(after))
    if len(after) != 1:
        raise ValueError("Timed entries differ")
