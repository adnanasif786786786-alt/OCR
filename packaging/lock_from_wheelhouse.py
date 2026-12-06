"""Write a hash-locked requirements file from the wheels in a wheelhouse.

    python packaging/lock_from_wheelhouse.py wheelhouse requirements-runtime.lock

Then install fully offline with:
    pip install --no-index --find-links wheelhouse --require-hashes -r requirements-runtime.lock
"""
import hashlib
import re
import sys
from pathlib import Path


def main(wheelhouse, out):
    rows = {}
    for f in sorted(Path(wheelhouse).glob("*")):
        if f.suffix not in (".whl",) and not f.name.endswith(".tar.gz"):
            continue
        m = re.match(r"^([A-Za-z0-9_.]+?)-(\d[^-]*)-", f.name) or re.match(r"^([A-Za-z0-9_.-]+?)-(\d[^-]*)\.tar\.gz$", f.name)
        if not m:
            continue
        name, ver = m.group(1).replace("_", "-").lower(), m.group(2)
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        rows.setdefault((name, ver), []).append(h)
    lines = [f"{n}=={v} " + " ".join(f"--hash=sha256:{h}" for h in hs) for (n, v), hs in sorted(rows.items())]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"locked {len(lines)} packages → {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
