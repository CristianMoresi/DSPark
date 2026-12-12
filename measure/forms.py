"""Write the selected, independently checked paths into separate include trees."""
from pathlib import Path
import shutil

groups = ("k", "w", "g")
labels = "abcdefgh"
cells = (0, 1, 2, 6, 5, 8, 12, 16)
names = ("ARC_MODE", "SERIES", "STEP_KEY", "FOLD", "ANCHOR",
         "DRIVE", "PIECE", "EDGES", "TEST_WINDOW", "TEST_GRID",
         "TEST_KEEP", "TEST_MOVE", "MESH", "CURVE_FMA", "PROFILE")
common = (1, 3, 1, 1, 0)
assert Path("vprev/Core/Oscillator.h").exists()


def prefix(target, values):
    header = target / "Oscillator.h"
    data = header.read_text(encoding="utf-8")
    assert len(values) == len(names)
    text = "".join(f"#define DSPARK_{key} {v}\n" for key, v in zip(names, values))
    header.write_text(text + data, encoding="utf-8")
    print("prepared", target.parent.name, *values)


prefix(Path("vtgt/Core"), common + (0, 2, 0, 0, 0, 0, 0, 0, 1, 0))
for group in groups:
    for index, suffix in enumerate(labels):
        target = Path("v" + group + suffix) / "Core"
        shutil.copytree("Core", target)
        grid = int(group == "g")
        drive = int(group == "w")
        keep = int(grid or index >= 4)
        move = 3 if grid else index % 4
        if not grid:
            shutil.copyfile("measure/coefficients.inl", target / "detail/TriangleCurve.inl")
        prefix(target, common + (drive, 2 * (drive + grid), 4 * drive,
                                 keep, keep, keep, move, cells[index] if grid else 0,
                                 grid, 0))
