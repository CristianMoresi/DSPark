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
    # The pitch setter changes the size of the per-sample loop.
    # Place the block loops first. Only the bench entry points get
    # priority over the shared functions.
    priority = ("renderHeldBlocks", "renderMovingBlocks", "renderRampBlocks", "renderPulse64", "renderHeldSamples", "renderMovingSamples")
    names = [name for name in symbols if "layoutPad" not in name]
    names.sort(key=lambda name: next((i for i, part in enumerate(priority) if part in name and "bench" in name), len(priority)))
    with open("order.txt", "w") as order:
        if kind == "msvc":
            print("layoutPad", file=order)
        for sym in names:
            print(sym, file=order)
    if kind == "gcc":
        # Set the offset of every timed entry within the output section.
        # Leave space for different inlining choices between two entries.
        for layout, offset in enumerate((0, 128, 32, 256), 1):
            with open("order-" + str(layout) + ".lds", "w") as ld:
                print("SECTIONS { .osc ALIGN(4096) : {", file=ld)
                slot = 0
                for sym in names:
                    if not re.fullmatch(r"[a-zA-Z0-9_$.]+", sym):
                        raise ValueError(sym)
                    if "bench" in sym and any(part in sym for part in priority):
                        print("  . = " + str(slot * 17152 + offset) + ";", file=ld)
                        slot += 1
                    elif slot:
                        print("  . = " + str(slot * 17152 + offset) + ";", file=ld)
                        slot = 0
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
                if any(key in line for key in ("layoutPad", "renderPulse64", "renderHeldSamples", "renderHeldBlocks",
                                               "renderMovingSamples", "renderMovingBlocks", "renderRampBlocks", "fastSin", "renderPoly", "polyLoopUnits",
                                               "renderMovingTable", "movingPrepare", "movingPiece", "renderMovingLine", "Harmonic", "harmonicGroupKernel")):
                    print(name, line.strip(), file=out)
    print("saved linked paths", mode)
