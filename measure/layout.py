"""Group identical paths before distinct paths and retain linked addresses."""
from pathlib import Path
import subprocess
import sys
import re

kind, mode, action = sys.argv[1:4]
dest = Path("order-" + mode)
dest.mkdir(exist_ok=True)
if action == "setup":
    symbols = Path("order_base.txt").read_text().splitlines()
    priority = ("layoutPad", "renderHeldSamples", "fastSin", "renderHeldBlocks", "renderLinePoly", "renderMovingSamples")
    names = [name for name in symbols if "layoutPad" not in name]
    names.sort(key=lambda name: next((i for i, part in enumerate(priority) if part in name), len(priority)))
    with open("order.txt", "w") as order:
        if kind == "msvc":
            print("layoutPad", file=order)
        for sym in names:
            print(sym, file=order)
    if kind == "gcc":
        with open("order.lds", "w") as ld:
            print("SECTIONS { .osc : {", file=ld)
            for sym in names:
                if not re.fullmatch(r"[a-zA-Z0-9_$.]+", sym):
                    raise ValueError(sym)
                print('  *(".text.' + sym + '")', file=ld)
            print("} } INSERT BEFORE .text;", file=ld)
    print("order entries", len(names))
else:
    prefix = "x_" if mode == "census" else "y_"
    with (dest / "linked.txt").open("w") as out:
        for name in Path("built.txt" if mode == "census" else "built_one.txt").read_text().splitlines():
            if kind == "msvc":
                listing = Path(prefix + name + ".map").read_text(errors="replace").splitlines()
            else:
                listing = subprocess.check_output(["nm", "-n", prefix + name], text=True).splitlines()
            for line in listing:
                if any(key in line for key in ("layoutPad", "renderHeldSamples", "renderHeldBlocks",
                                               "renderMovingSamples", "fastSin", "renderPoly", "renderLinePoly", "polyLoopUnits",
                                               "renderMovingTable", "movingPrepare", "movingPiece", "renderMovingLine", "Harmonic", "harmonicGroupKernel")):
                    print(name, line.strip(), file=out)
    print("saved linked paths", mode)
