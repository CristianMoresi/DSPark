from pathlib import Path
import shutil

original = Path("old/Core/Oscillator.h").read_text()
mark = "    DSPARK_NOINLINE void enterHarmonic() noexcept\n    {"
test = "    [[nodiscard]] bool steadyAfterCrossing() noexcept\n    {"
assert original.count(mark) == 1 and original.count(test) == 1
for path in ("trace", "table", "target"):
    folder = Path("Core" if path == "target" else "old/Core")
    copy = Path(path) / "Core"
    shutil.copytree(folder, copy)
    body = (folder / "Oscillator.h").read_text()
    assert body.count(mark) == 1
    body = body.replace(mark, mark + "\n        ++::steadyTrialEntries;")
    if path == "table":
        start = body.index(test) + len(test)
        end = body.index("\n    }", start)
        body = body[:start] + "\n        return false;" + body[end:]
    (copy / "Oscillator.h").write_text(body)
