"""Report the kind and location of any interface build error."""
from pathlib import Path
import re
for name in ("first","second","third","fourth","fifth"):
    f = Path(name + ".log")
    if not f.exists():
        continue
    for ln in f.read_text(encoding="utf-8",errors="replace").splitlines():
        if "error" not in ln.lower():
            continue
        category = next((w for w in ("no matching","ambiguous","private","unknown type",
            "expected","not found","cannot open","no such file","undeclared","incomplete",
            "not a member","does not name","no member","not declared","include","conversion",
            "cannot convert","not allowed","unresolved","undefined reference") if w in ln.lower()),"unclassified")
        print("Diagnostic",name,category,re.findall(r"\d+",ln)[:4])
