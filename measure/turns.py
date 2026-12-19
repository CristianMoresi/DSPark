"""Alternate binaries within each matched request, outside the clock."""
from pathlib import Path
import subprocess
import sys


def receive(process, dest):
    for line in process.stdout:
        if line.startswith(b"READY "):
            return line
        dest.write(line)
    code = process.wait()
    if code != 0:
        raise RuntimeError((process.args, code))
    return None


def one(labels, layout, rotation):
    children = {}
    files = {}
    waiting = {}
    seen = set()
    try:
        for label in labels:
            path = f"{label}-{layout}"
            files[label] = Path(f"rows-{path}-{rotation}.txt").open("wb")
            child = subprocess.Popen(["./x_" + path], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            children[label] = child
            waiting[label] = receive(child, files[label])
        while any(waiting.values()):
            if len(set(waiting.values())) != 1:
                raise RuntimeError(waiting)
            signal = waiting[labels[0]]
            if signal in seen:
                raise RuntimeError(signal)
            offset = (len(seen) + layout - 1 + rotation // 2) % len(labels)
            order = labels[offset:] + labels[:offset]
            if rotation % 2:
                order.reverse()
            seen.add(signal)
            for label in order:
                child = children[label]
                child.stdin.write(b"r")
                child.stdin.flush()
                waiting[label] = receive(child, files[label])
        assert len(seen) == 3060 + 132, len(seen)
        print("Matched turns", layout, rotation, len(seen), len(labels), flush=True)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.kill()
                child.wait()
            child.stdin.close()
            child.stdout.close()
        for dest in files.values():
            dest.close()


labels, layouts, rotations = Path("groups.txt").read_text().splitlines()
sets = labels.split()
if len(sets) != len(set(sets)):
    sys.exit("Duplicate label")
for turn in range(int(rotations)):
    for number in range(1, int(layouts) + 1):
        one(sets, number, turn)
