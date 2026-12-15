"""Download a llama.cpp release build into vendor/ so the installer can bundle it.

    python -I tools/fetch_backend.py [variant] [dest]      e.g.  vulkan vendor/llama-vulkan

Uses the same release lookup and asset patterns as the app (talos/backend.py), verifies the
sha256 digest GitHub publishes for the asset, and keeps only what Talos needs
(llama-server.exe, its DLLs, license files).
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from talos import backend, net  # noqa: E402

KEEP = re.compile(r"^(llama-server\.exe|[^/]+\.dll|LICENSE[^/]*)$", re.I)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    update = "--update" in sys.argv
    variant = args[0] if args else "vulkan"
    dest = Path(args[1]) if len(args) > 1 else ROOT / "vendor" / f"llama-{variant}"
    have = (dest / "VERSION").read_text().strip() if (dest / "VERSION").exists() else ""
    if have and not update and (dest / "llama-server.exe").exists():
        print(f"{dest} has {have}; keeping it (pass --update to bundle the newest build)")
        return 0
    rel = backend.latest_release(force=True)
    pat, extra, _ = backend.VARIANTS[variant]
    assets = [a for a in rel["assets"] if re.search(pat, a["name"]) and not a["name"].startswith("cudart")]
    if not assets:
        print(f"no {variant} asset in {rel['tag']}", file=sys.stderr)
        return 1
    picks = [assets[0]] + ([a for a in rel["assets"] if extra and re.search(extra, a["name"])][:1])
    if (dest / "VERSION").exists() and (dest / "VERSION").read_text().strip() == rel["tag"]:
        print(f"{dest} already has {rel['tag']}")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="talos-backend-"))
    staging = tmp / "out"
    staging.mkdir()
    try:
        for a in picks:
            zp = tmp / a["name"]
            print(f"downloading {a['name']} ({a['size'] / 1e6:.1f} MB) from {rel['tag']}")
            h = hashlib.sha256()
            with net.open_url(a["url"], timeout=60) as r, open(zp, "wb") as f:
                while chunk := r.read(1 << 20):
                    h.update(chunk)
                    f.write(chunk)
            want = (a.get("digest") or "").removeprefix("sha256:")
            if want and h.hexdigest() != want:
                print(f"checksum mismatch for {a['name']}", file=sys.stderr)
                return 1
            print("  sha256 ok" if want else "  (no published digest)")
            with zipfile.ZipFile(zp) as z:
                for info in z.infolist():
                    name = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                    if info.is_dir() or not KEEP.match(name):
                        continue
                    target = (staging / name).resolve()
                    if staging.resolve() not in target.parents:
                        continue  # never write outside the staging folder
                    with z.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
        if not (staging / "llama-server.exe").exists():
            print("llama-server.exe not found in the archive", file=sys.stderr)
            return 1
        (staging / "VERSION").write_text(rel["tag"])
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(dest))
        print(f"bundled llama.cpp {rel['tag']} ({variant}) -> {dest}")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
