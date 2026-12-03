"""Replace local absolute paths in result files before publishing.

The lab root becomes "." and the home directory becomes "~". Run: python3 lab/sanitize.py
"""
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
HOME = str(Path.home())
n = 0
for f in (LAB / "results").rglob("*"):
    if f.is_file() and f.suffix in {".json", ".jsonl", ".md", ".log", ".csv"}:
        s = f.read_text(errors="ignore")
        t = s.replace(str(LAB), ".").replace(HOME, "~")
        if t != s:
            f.write_text(t)
            n += 1
print(f"sanitized {n} files")
