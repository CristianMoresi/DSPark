"""Give each section a common space in all the executables of a layout."""
from pathlib import Path
import os
import re
import subprocess


def sections(name):
    result = {}
    report = subprocess.check_output(["objdump", "-h", "-w", "x_" + name + ".o"], text=True)
    for line in report.splitlines():
        bits = line.split()
        if len(bits) < 7 or not bits[0].isdigit() or not bits[1].startswith(".text."):
            continue
        token = bits[1][6:]
        if not re.fullmatch(r"[a-zA-Z0-9_$.]+", token):
            raise ValueError("Unexpected section")
        size = int(bits[2], 16)
        alignment = 1 << int(bits[6].split("**")[1])
        if size and token in result:
            raise ValueError("Repeated section")
        if size:
            result[token] = (size, alignment)
    return result


def addresses(name):
    result = {}
    report = subprocess.check_output(["nm", "-n", "x_" + name], text=True)
    for line in report.splitlines():
        bits = line.split()
        if len(bits) == 3 and bits[1] in ("t", "T", "W"):
            result[bits[2]] = int(bits[0], 16)
    return result


def adjust(index, group, out):
    original = {name: addresses(name) for name in group}
    data = {name: sections(name) for name in group}
    symbols = set.union(*(set(d) for d in data.values()))
    ordered = [s for s in order if s in symbols]
    ordered.extend(sorted(symbols - set(ordered)))
    shared = set.intersection(*(set(d) for d in data.values()),
                              *(set(d) for d in original.values()))
    tracked = [n for n in ordered if n in shared and
               ("dspark" in n or ("bench" in n and "render" in n))]
    table = [s for s in tracked if "OscillatorIfE17renderMovingTable" in s]
    if len(table) != 3 or not set(entries) <= shared:
        raise ValueError(["Expected symbols", len(table), len(set(entries) - shared)])
    script = "fixed-" + index + ".lds"
    path = Path("order-" + index + ".lds").read_text()
    # The entry points already have common offsets. Keep that exact
    # prefix and arrange the internal symbols in the original order.
    offsets = re.findall(r"^  \. = (\d+);$", path, re.M)
    if len(offsets) != 1 + len(entries):
        raise ValueError("Expected entry offsets")
    end = int(offsets[-1])
    with open(script, "w") as ld:
        ld.write(path[:path.rindex("  . = ")])
        for token in ordered:
            if token in entries:
                continue
            sizes = [d[token] for d in data.values() if token in d]
            align = max(s[1] for s in sizes)
            start = (end + align - 1) & -align
            end = start + max(s[0] for s in sizes)
            print("  . = " + str(start) + ";", file=ld)
            print("  *(.text." + token + ")", file=ld)
        print("} } INSERT BEFORE .text;", file=ld)
    with open("relink-" + index + ".log", "w") as log:
        for name in group:
            link = [os.environ["CXX"], "x_" + name + ".o"]
            if name.startswith("ref-"):
                link.extend(["first.o", "second.o", "third.o", "fourth.o"])
            link.extend(["-Wl,-T," + script, "-o", "x_" + name])
            subprocess.run(link, check=True, stdout=log, stderr=subprocess.STDOUT)
    linked = {name: addresses(name) for name in group}
    changes = 0
    mismatch = 0
    for token in tracked:
        before = [original[name][token] for name in group]
        after = [linked[name][token] for name in group]
        changes += len(set(before)) != 1
        print("Entry", index, token, *before, *after, file=out)
        if len(set(after)) != 1 or (token in entries and before != after):
            mismatch += 1
    if mismatch:
        raise ValueError(["Internal addresses differ", mismatch])
    print("Matched internal entries", index, len(group), len(tracked), changes)


order = Path("order.txt").read_text().splitlines()
entries = [n for n in order if "bench" in n and re.search(
    r"render(HeldBlocks|MovingBlocks|RampBlocks|Pulse64|HeldSamples|MovingSamples)", n)]
if len(entries) != 6:
    raise ValueError(["Entry count", len(entries)])
all_names = Path("built.txt").read_text().splitlines()
with open("order-census/positions.txt", "w") as report:
    for number in sorted({name.split("-")[-1] for name in all_names}):
        adjust(number, [name for name in all_names if name.endswith("-" + number)], report)
