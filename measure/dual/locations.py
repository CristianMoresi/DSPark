"""Preserve the relative locations of all measured loops within a layout."""
from pathlib import Path
import os
import subprocess
import re


def addresses(name):
    lines = subprocess.check_output(["nm", "-n", "x_" + name], text=True)
    found = {}
    for line in lines.splitlines():
        bits = line.split()
        if len(bits) == 3 and bits[2] in targets:
            found[bits[2]] = int(bits[0], 16)
    if list(found) != targets:
        raise ValueError([name, list(found)])
    return list(found.values())


def rebuild(name, lengths, first=0):
    sequence = order[:]
    code = [".text", ".subsections_via_symbols"]
    if first:
        if first < 64 or first % 64 or first > 32768:
            raise ValueError(first)
        code.extend([".p2align 2", ".globl _spaceBefore", "_spaceBefore:",
                     ".long 117", ".space " + str(first - 4)])
        sequence.insert(sequence.index(targets[0]), "_spaceBefore")
    for i, size in enumerate(lengths):
        if not size:
            continue
        if size < 64 or size % 64 or size > 32768:
            raise ValueError(size)
        fn = "_spaceAfter" + str(i)
        code.extend([".p2align 2", ".globl " + fn, fn + ":",
                     ".long " + str(i), ".space " + str(size - 4)])
        sequence.insert(sequence.index(targets[i]) + 1, fn)
    if len(code) == 2:
        return
    Path("space.s").write_text("\n".join(code) + "\n")
    Path("padded.txt").write_text("\n".join(sequence) + "\n")
    base = "x_" + name
    lib = ["first.o", "second.o", "third.o", "fourth.o", "fifth.o"] if name.startswith("ref-") else []
    run = [os.environ["CXX"], base + ".o", *lib, "space.s",
           "-Wl,-order_file,padded.txt", "-o", base]
    with open("spaces.log", "a") as out:
        subprocess.run(run, stdout=out, stderr=subprocess.STDOUT, check=True)


order = Path("order.txt").read_text().splitlines()
targets = [name for name in order if re.match(r"^__ZN5bench[0-9]+render", name)]
if len(targets) != 6:
    raise ValueError(targets)
names = Path("built.txt").read_text().splitlines()
original = {name: addresses(name) for name in names}
for index in sorted({name.split("-")[-1] for name in names}):
    group = [name for name in names if name.endswith("-" + index)]
    strides = {}
    for name in group:
        values = original[name]
        strides[name] = [b - a for a, b in zip(values, values[1:])]
    widths = [max(col) + (128 if min(col) != max(col) else 0)
              for col in zip(*strides.values())]
    gaps = {name: [w - s for w, s in zip(widths, strides[name])] for name in group}
    for name in group:
        rebuild(name, gaps[name])
    # Even with identical distances, the first loop can be one alignment
    # unit later. Relink the same object with a leading section in every
    # executable, checking the actual addresses after each adjustment.
    front = dict.fromkeys(group, 0)
    for iteration in range(6):
        actual = {name: addresses(name) for name in group}
        for name, points in actual.items():
            print("Placement", index, iteration, name, *points)
            if [b - a for a, b in zip(points, points[1:])] != widths:
                raise ValueError("Relative locations changed")
        after = {tuple(v) for v in actual.values()}
        if len(after) == 1:
            break
        if iteration == 5:
            raise ValueError("Timed entries differ")
        start = max(v[0] for v in after) + (128 if iteration == 0 else 0)
        for name in group:
            front[name] += start - actual[name][0]
            rebuild(name, gaps[name], front[name])
    print("Linked offsets", index, len(group), sorted(after))
