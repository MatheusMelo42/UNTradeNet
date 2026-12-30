#!/usr/bin/env python3
"""Mechanical checks against the chair's guidelines. Run: python3 check_thesis.py [limit]"""
import re, sys
from pathlib import Path

root = Path(__file__).resolve().parent
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 70000


def read(p):
    return re.sub(r"(?<!\\)%.*", "", p.read_text(encoding="utf-8"))


def plain(t):
    t = re.sub(r"\\begin\{(figure|table|landscape|equation|align)(\*?)\}.*?\\end\{\1\2\}", " ", t, flags=re.S)
    t = re.sub(r"\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\\cite\w*\*?(\[[^\]]*\])*\{[^}]*\}", "(Author 2000)", t)
    t = re.sub(r"\\(auto|eq|c|C)?ref\{[^}]*\}", "1", t)
    t = re.sub(r"\\(label|input|include)\{[^}]*\}", "", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t).replace("\\", "")
    t = re.sub(r"[{}$]", "", t).replace("~", " ")
    return re.sub(r"\s+", " ", t).strip()


chapters = sorted((root / "chapters").glob("*.tex"))
total = 0
for p in chapters:
    n = len(plain(read(p)))
    total += n
    print(f"{p.name:28s}{n:>8,}")
print(f"{'TOTAL (approx., with spaces)':28s}{total:>8,}  target {limit:,} +/-10% "
      f"({int(limit*.9):,}-{int(limit*1.1):,})")

body = "\n".join(read(p) for p in chapters + sorted((root / "backmatter").glob("*.tex")))
cited = {k.strip() for m in re.finditer(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", body) for k in m.group(1).split(",")}
keys = set(re.findall(r"^@\w+\{([^,]+),", (root / "references.bib").read_text(encoding="utf-8"), re.M))
print("Cited but missing from .bib:", sorted(cited - keys) or "none")
print("In .bib, not cited (left out of the PDF):", len(keys - cited))
for p in chapters:
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        code = re.sub(r"(?<!\\)%.*", "", line)
        if "TODO" in code:
            print(f"TODO in {p.name}:{i}")
        if re.search(r"et al\.?(?!\})", code):
            print(f"Hand-typed 'et al.' in {p.name}:{i} (use \\citet/\\citep)")
