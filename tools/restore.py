"""Restore files that are kept outside Git (checkpoints, dataset, archive) or were damaged.

    python tools/restore.py                              # report only
    python tools/restore.py --write                      # restore what is missing
    python tools/restore.py --write --adapt "E:/ADAPT"   # ADAPT repository moved

Sources, in order: the ADAPT Git repository, then the recorded original path.
Every restored file is checked against its SHA-256 before it is written.
"""
import argparse
import csv
import hashlib
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPT = r"D:\TXU\2026 Fall\ADAPT"
ADAPT_COMMIT = "fec7cde"  # HEAD of ADAPT when the files were moved


def digest(data):
    return hashlib.sha256(data).hexdigest()


def candidates(row, adapt):
    def git(*args):
        r = subprocess.run(["git", "-C", adapt, *args], capture_output=True)
        return r.stdout if r.returncode == 0 else None

    if row["git_blob"]:
        yield git("cat-file", "blob", row["git_blob"])
    original = row["original"].replace("\\", "/")
    if "/ADAPT/" in original and not original.startswith("git:"):
        yield git("show", f"{ADAPT_COMMIT}:{original.split('/ADAPT/', 1)[1]}")
    if os.path.isfile(original):
        with open(original, "rb") as f:
            yield f.read()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--adapt", default=ADAPT)
    a = ap.parse_args()
    with open(os.path.join(ROOT, "provenance", "migration_manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = restored = 0
    for r in rows:
        path = os.path.join(ROOT, r["new"])
        if os.path.exists(path):
            with open(path, "rb") as f:
                if digest(f.read()) == r["sha256"]:
                    continue
        missing += 1
        data = next((d for d in candidates(r, a.adapt) if d is not None and digest(d) == r["sha256"]), None)
        print(("ok   " if data is not None else "LOST ") + r["new"])
        if a.write and data is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            restored += 1
    print(f"{missing} missing or changed, {restored} restored, of {len(rows)} recorded files")
