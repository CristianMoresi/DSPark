"""Compare separately measured sources with the production headers."""
import json
from pathlib import Path
import sys

edits = json.loads(Path("measure/forms.json").read_text())
for label, folder in [(sys.argv[1], "matched")]:
    for name, original, replacement, *count in edits[label]:
        file = Path(folder) / "Core" / name
        body = file.read_text(encoding="utf-8")
        assert body.count(original) == (count[0] if count else 1), name
        file.write_text(body.replace(original, replacement), encoding="utf-8")
    print("selected", label)
