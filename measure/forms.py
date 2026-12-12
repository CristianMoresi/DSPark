"""Check the pulse side test and the placement of the falling edge."""
import json
from pathlib import Path
import shutil

for label, edits in json.loads(Path("measure/forms.json").read_text()).items():
    path = Path("v" + label)
    shutil.copytree("Core", path / "Core")
    shutil.copytree("tests", path / "tests")
    header = path / "Core/Oscillator.h"
    data = header.read_text(encoding="utf-8")
    for previous, candidate in edits:
        assert data.count(previous) == 1, label
        data = data.replace(previous, candidate)
    header.write_text(data, encoding="utf-8")
    print("prepared", label)
