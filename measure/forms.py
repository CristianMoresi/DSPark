from pathlib import Path
import shutil

# The first three forms use complete formulas, followed by diagnostics
# of the shared block, then two full evaluations with native multiply-add.
variants = [
    ("tgt", 0, 0, 0, 0),
    ("p", 0, 2, 0, 0),
    ("mw", 1, 2, 0, 0),
    ("gain", 0, 2, 1, 0),
    ("decay", 0, 2, 2, 0),
    ("weight", 0, 2, 3, 0),
    ("shape", 0, 2, 4, 0),
    ("raw", 0, 2, 5, 0),
    ("none", 0, 2, 6, 0),
    ("flat", 0, 2, 7, 0),
    ("fused", 0, 0, 0, 1),
    ("fshare", 0, 2, 0, 1),
]
names = ("ARC_MODE", "SERIES", "DRIVE", "PIECE", "STEP_KEY", "FOLD", "ANCHOR", "PROFILE", "CURVE_FMA")
master = Path("Core/Oscillator.h").read_text()
assert Path("vprev/Core/Oscillator.h").exists()
for label, drive, piece, profile, fused in variants:
    target = Path("v" + label) / "Core"
    shutil.copytree("Core", target)
    values = (1, 3, drive, piece, 1, 1, 0, profile, fused)
    prefix = "".join(f"#define DSPARK_{name} {value}\n" for name, value in zip(names, values))
    (target / "Oscillator.h").write_text(prefix + master)
    print("prepared", label, *values)
