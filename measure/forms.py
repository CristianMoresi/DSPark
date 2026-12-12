"""Recreate each measured source on the shared control commit."""
import json
from pathlib import Path
import sys

edits = json.loads(Path("measure/forms.json").read_text())
for name, original, replacement, *count in edits[sys.argv[1]]:
    file = Path("matched/Core") / name
    body = file.read_text(encoding="utf-8")
    assert body.count(original) == (count[0] if count else 1), name
    file.write_text(body.replace(original, replacement), encoding="utf-8")
print("selected", sys.argv[1])
