from pathlib import Path
import shutil

# Full copies are used during both assembly ordering and final compilation.
variants = [
    ("tgt", 1, 3, 0, 0),
    ("p", 1, 3, 0, 2),
    ("m", 1, 3, 1, 0),
    ("mp", 1, 3, 1, 1),
    ("mw", 1, 3, 1, 2),
    ("d", 3, 8, 0, 0),
    ("dp", 3, 8, 0, 2),
    ("dm", 3, 8, 1, 0),
    ("dmp", 3, 8, 1, 1),
    ("dmw", 3, 8, 1, 2),
]
names = ("ARC_MODE", "SERIES", "DRIVE", "PIECE", "STEP_KEY", "FOLD", "ANCHOR")
master = Path("Core/Oscillator.h").read_text()
assert Path("vprev/Core/Oscillator.h").exists()
for label, arc, series, drive, piece in variants:
    target = Path("v" + label) / "Core"
    shutil.copytree("Core", target)
    values = (arc, series, drive, piece, 1, 1, 0)
    prefix = "".join(f"#define DSPARK_{name} {value}\n" for name, value in zip(names, values))
    (target / "Oscillator.h").write_text(prefix + master)
    print("prepared", label, *values)
for label, arc, series in (("ab", 1, 3), ("ad", 3, 8)):
    target = Path("v" + label) / "Core"
    shutil.copytree("interval/Core", target)
    source = (target / "Oscillator.h").read_text()
    values = (arc, series, 0, 0, 1, 1, 0)
    prefix = "".join(f"#define DSPARK_{name} {value}\n" for name, value in zip(names, values))
    (target / "Oscillator.h").write_text("#define PRIOR_INTERVALS 1\n" + prefix + source)
    print("prepared", label, *values)
