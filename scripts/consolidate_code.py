"""Concatenates all project .py files into a single consolidated_code.txt.

Run from the project root:
    python scripts/consolidate_code.py
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "consolidated_code.txt")

EXCLUDE_DIRS = {"build", "__pycache__", ".git", ".venv", "venv", "scripts"}

SEP = "=" * 80


def collect_py_files():
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, ROOT)
                files.append((rel, full))
    files.sort(key=lambda x: x[0])
    return files


def main():
    files = collect_py_files()
    with open(OUTPUT, "w", encoding="utf-8") as out:
        for rel, full in files:
            out.write(f"{SEP}\n{rel}\n{SEP}\n\n")
            with open(full, encoding="utf-8") as f:
                out.write(f.read())
            out.write("\n\n")
    print(f"Wrote {len(files)} files to {OUTPUT}")


if __name__ == "__main__":
    main()
