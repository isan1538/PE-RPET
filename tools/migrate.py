"""One-time migration that built this repository (2026-12-17). Kept as provenance.

    python tools/migrate.py copy     # copy + checksum + recover Git-only runs
    python tools/migrate.py remove   # delete moved sources after re-checking checksums

`copy` never deletes anything. `remove` deletes a source only when the source and
the destination still have the recorded SHA-256. All moved sources are tracked and
clean in the ADAPT Git repository, so `git -C <ADAPT> checkout -- RPET` restores them.
The absolute source paths below are records of where things came from.
"""
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPT = r"D:\TXU\2026 Fall\ADAPT"
SRC = os.path.join(ADAPT, "RPET")
SUMMER = r"D:\TXU\2026 Summer"
MANIFEST = os.path.join(ROOT, "provenance", "migration_manifest.csv")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", ADAPT, *args], capture_output=True, check=True).stdout


def destination(rel):
    """Map a path relative to ADAPT/RPET to a path inside this repository."""
    top = rel.split("/")[0]
    if "/" not in rel:
        if rel.endswith((".py", ".sh")):
            return "code/" + rel
        if rel.endswith(".svg") or rel == "RPET Diagram.txt":
            return "docs/" + rel
        if rel == "results_table.tex":
            return "results/tables/" + rel
        if rel.startswith("re_estimation_curve_"):
            return "results/inverse/loose_figures/" + rel
        if rel == "RPET.rar":
            return "archive/RPET_figures_metrics.rar"
        raise ValueError("unmapped " + rel)
    if top.startswith(("PE_", "EstTest1_")) or top in ("outputs_rpet", "plotTest"):
        return "results/inverse/" + rel
    if top.startswith("Test"):
        return "results/forward_early/" + rel
    if top == "results":
        return "results/forward/" + rel[len("results/"):]
    if top == "results_multiseed":
        return "results/multiseed/" + rel[len("results_multiseed/"):]
    raise ValueError("unmapped " + rel)


def walk(root, skip=("__pycache__", ".git")):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip]
        for f in fn:
            p = os.path.join(dp, f)
            yield p, os.path.relpath(p, root).replace("\\", "/")


def put(src, dst_rel, action, rows, **extra):
    dst = os.path.join(ROOT, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    before = sha(src)
    shutil.copy2(src, dst)
    if sha(dst) != before:
        raise RuntimeError("checksum mismatch " + dst)
    rows.append(dict(action=action, original=src, new=dst_rel, bytes=os.path.getsize(dst),
                     sha256=before, **extra))


def blob_bytes(blob):
    return git("cat-file", "blob", blob)


def write_blob(blob, dst_rel, rows, origin):
    dst = os.path.join(ROOT, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = blob_bytes(blob)
    with open(dst, "wb") as f:
        f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    if sha(dst) != digest:
        raise RuntimeError("checksum mismatch " + dst)
    rows.append(dict(action="recovered", original=origin, new=dst_rel, bytes=len(data),
                     sha256=digest, git_blob=blob))


def history():
    """Every (commit, date, subject, {path: blob}) that touched RPET/, oldest first."""
    log = git("log", "--all", "--raw", "--no-abbrev", "--no-renames", "--date=iso-strict",
              "--pretty=C\t%h\t%ad\t%s", "--reverse", "--", "RPET").decode("utf-8", "replace")
    commits = []
    for line in log.splitlines():
        if line.startswith("C\t"):
            _, h, d, s = line.split("\t", 3)
            commits.append((h[:7], d, s, {}))
        elif line.startswith(":"):
            meta, path = line.split("\t", 1)
            m = meta.split()
            if m[4] != "D" and "__pycache__" not in path:
                commits[-1][3][path] = m[3]
    return commits


def recover(rows):
    import torch  # only needed to name the recovered folders
    import warnings
    warnings.filterwarnings("ignore")

    commits = history()
    tree = git("ls-tree", "-r", "HEAD", "--", "RPET").decode().splitlines()
    head_blobs = {line.split()[2] for line in tree}
    head_paths = {line.split("\t", 1)[1].strip('"') for line in tree}

    # 1. Every distinct version of the default checkpoint: each early run overwrote it.
    seen, used = {}, set()
    for h, date, subject, files in commits:
        blob = files.get("RPET/checkpoints/rpet_ns_default.pt")
        if not blob or blob in seen:
            continue
        ck = torch.load(io.BytesIO(blob_bytes(blob)), map_location="cpu", weights_only=False)
        out = os.path.basename(os.path.normpath(ck.get("args", {}).get("out_dir", "unknown")))
        folder = f"results/recovered_from_git/runs/{date[:10]}_{h}_{out}"
        seen[blob] = folder
        origin = f"git:{h}:RPET/checkpoints/rpet_ns_default.pt"
        write_blob(blob, folder + "/ckpt.pt", rows, origin)
        used.add(blob)
        m = files.get("RPET/checkpoints/rpet_ns_default_metrics.npy")
        if m:
            write_blob(m, folder + "/ckpt_metrics.npy", rows,
                       f"git:{h}:RPET/checkpoints/rpet_ns_default_metrics.npy")
        for path, b in files.items():
            if path.startswith(f"RPET/{out}/") and path.endswith(".png"):
                write_blob(b, folder + "/" + os.path.basename(path), rows, f"git:{h}:{path}")
                used.add(b)

    # 2. Paths that were deleted or renamed before HEAD and are not stored elsewhere.
    last = {}
    for h, date, subject, files in commits:
        for path, b in files.items():
            last[path] = (h, b)
    for path, (h, b) in sorted(last.items()):
        if path in head_paths or path.startswith("RPET/checkpoints/"):
            continue
        if b in head_blobs or b in used:
            continue
        if path.endswith(("_best.pt", "_final.pt")):
            continue  # the periodic checkpoint beside it carries args and history
        write_blob(b, "results/recovered_from_git/deleted_paths/" + path[len("RPET/"):], rows,
                   f"git:{h}:{path}")

    # 3. The training scripts as they were at each commit, to match runs to code.
    scripts = {}
    index = []
    for h, date, subject, files in commits:
        for path, b in files.items():
            if path.endswith((".py", ".sh")) and path.count("/") == 1:
                scripts[path[5:]] = b
                name, ext = os.path.splitext(path[5:])
                dst = f"provenance/code_versions/{name}@{b[:8]}{ext}"
                if not os.path.exists(os.path.join(ROOT, dst)):
                    write_blob(b, dst, rows, f"git:{h}:{path}")
        index.append(dict(commit=h, date=date, subject=subject,
                          scripts={k: v[:8] for k, v in scripts.items()},
                          changed=[p[5:] for p in files]))
    with open(os.path.join(ROOT, "provenance", "adapt_history_RPET.json"), "w") as f:
        json.dump(index, f, indent=1)


def copy():
    rows = []
    os.makedirs(os.path.join(ROOT, "provenance"), exist_ok=True)
    for path, rel in walk(SRC):
        put(path, destination(rel), "move", rows)
    put(os.path.join(ADAPT, "cylinder_nektar_wake.mat"), "data/cylinder_nektar_wake.mat",
        "copy-shared", rows)
    release = os.path.join(SUMMER, "RPET-GitHub-ready", "new", "main")
    for path, rel in walk(release, skip=("__pycache__", ".git", "Dataset")):
        put(path, "reference/packaged_release_2026-07-31/" + rel, "copy", rows)
    for path, rel in walk(os.path.join(ADAPT, "adapt_paramest")):
        put(path, "reference/adapt_paramest/" + rel, "copy", rows)
    put(os.path.join(SUMMER, "Dissertation", "Residual PET.docx"),
        "docs/notes/Residual PET (draft).docx", "copy", rows)
    put(os.path.join(SUMMER, "Dissertation", "RPET_presentation.pptx"),
        "docs/notes/RPET_presentation_summer2026.pptx", "copy", rows)
    recover(rows)
    fields = ["action", "original", "new", "bytes", "sha256", "git_blob"]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "files;", round(sum(r["bytes"] for r in rows) / 1e9, 3), "GB")


def remove():
    with open(MANIFEST, encoding="utf-8") as f:
        moves = [r for r in csv.DictReader(f) if r["action"] == "move"]
    for r in moves:  # check everything before deleting anything
        dst = os.path.join(ROOT, r["new"])
        if sha(dst) != r["sha256"] or sha(r["original"]) != r["sha256"]:
            raise SystemExit("checksum mismatch, nothing removed: " + r["original"])
    for r in moves:
        os.remove(r["original"])
    for dp, dn, fn in os.walk(SRC, topdown=False):
        if not os.listdir(dp):
            os.rmdir(dp)
    print("removed", len(moves), "moved sources after checksum verification")


if __name__ == "__main__":
    {"copy": copy, "remove": remove}[sys.argv[1]]()
