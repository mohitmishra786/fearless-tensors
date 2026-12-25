"""List every use of unsafe in the library, with its reason.

Usage: python3 tools/unsafe_list.py [--check]

Writes results/unsafe.md. With --check it fails when that file is out of
date. It also fails when unsafe code is in a file that is not in ALLOWED,
when a block has no SAFETY comment, or when a module neither forbids
unsafe code nor is in ALLOWED.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "crates/tensor/src"
BORDER = ROOT / "crates/capi/src"  # the C interface is all about pointers
OUT = ROOT / "results/unsafe.md"
ALLOWED = set((ROOT / "tools/unsafe_modules.txt").read_text().split())
USE = re.compile(r"\bunsafe\s*(\{|fn\b|impl\b|extern\b|trait\b)|#\[unsafe\(")
NAME = re.compile(r"\bfn (\w+)|\bimpl\b.*\bfor (\w+)")
errors, rows = [], []


def reason(lines, i):
    """The SAFETY comment, or the Safety section, above or inside line i."""
    j, text = i - 1, []
    while j >= 0 and re.match(r"\s*(//|#\[|let .*=$|[\w.]+ =$|return$)", lines[j]):
        if re.match(r"\s*(//|#\[)", lines[j]):
            text.insert(0, re.sub(r"^\s*//[/!]?\s?", "", lines[j]))
        j -= 1
    found = re.search(r"(?:SAFETY:|# Safety)\s*(.*)", " ".join(text))
    return re.sub(r"\s*#\[.*", "", found[1]).strip() if found else ""


for file in [*sorted(SRC.rglob("*.rs")), *sorted(BORDER.rglob("*.rs"))]:
    border = file.is_relative_to(BORDER)
    name = f"capi/{file.name}" if border else str(file.relative_to(SRC))
    lines = file.read_text().splitlines()
    if name not in ALLOWED and name != "lib.rs" and \
            not any(s.startswith("#![forbid(unsafe_code)]") for s in lines):
        errors.append(f"{name}: does not forbid unsafe code")
    function = ""
    for i, s in enumerate(lines):
        code = re.sub(r"//.*|\"[^\"]*\"", "", s)
        # An attribute stands before the function that it belongs to.
        ahead = lines[i:] if "#[unsafe(" in code else [code]
        named = next(filter(None, map(NAME.search, ahead)), None)
        if named:
            function = named[1] or named[2]
        if not USE.search(code):
            continue
        if name not in ALLOWED:
            errors.append(f"{name}:{i + 1}: unsafe code is not allowed here")
        why = reason(lines, i)
        kind = USE.search(code)[1] or "attribute"
        kind = {"{": "block"}.get(kind, kind)
        if not why and kind != "attribute":
            errors.append(f"{name}:{i + 1}: no reason given")
        rows.append((name, function, kind, why))

text = "# Every use of unsafe in the library\n\n"
text += "Written by `tools/unsafe_list.py`.\n\n"
text += f"{len(rows)} uses in {len({r[0] for r in rows})} files.\n"
last = None
for name, function, kind, why in rows:
    if name != last:
        text += f"\n## {name}\n\n"
        last = name
    text += f"- `{function}`, {kind}: {why}\n"
if "--check" in sys.argv:
    if not OUT.exists() or OUT.read_text() != text:
        errors.append(f"{OUT.relative_to(ROOT)} is out of date")
else:
    OUT.write_text(text)
print("\n".join(errors))
print(f"{len(rows)} uses of unsafe, {len(errors)} problems")
sys.exit(bool(errors))
