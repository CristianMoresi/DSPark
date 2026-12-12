from pathlib import Path
import shutil

original = Path("Core/Oscillator.h").read_text()
mark = "    DSPARK_NOINLINE void enterHarmonic() noexcept\n    {"
test = "    [[nodiscard]] bool steadyAfterCrossing() noexcept\n    {"
assert original.count(mark) == 1 and original.count(test) == 1
for path in ("trace", "table"):
    copy = Path(path) / "Core"
    shutil.copytree("Core", copy)
    body = original.replace(mark, mark + "\n        ++::steadyTrialEntries;")
    if path == "table":
        body = body.replace(test, test + "\n        return false;")
    (copy / "Oscillator.h").write_text(body)
