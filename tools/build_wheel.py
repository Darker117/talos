"""Build Talos's Linux release: a pure-Python wheel (talos-<version>-py3-none-any.whl).

No build tools needed: a wheel is a zip with a .dist-info folder. Run from the project root:
    python tools/build_wheel.py [--out dist]
It packs talos/ (code, web UI, and talos/_build.json when build.ps1 wrote one) and LICENSE.md.
Talos's version "0.2.5-dev.8" becomes the Python version "0.2.5.dev8" (PEP 440) in the file name.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "talos"
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIX = {".pyc", ".pyo", ".part"}


def pep440(v: str) -> str:
    m = re.match(r"^(\d+\.\d+\.\d+)(?:-dev\.(\d+))?$", v.strip())
    if not m:
        raise SystemExit(f"can't turn version {v!r} into a Python version")
    return m.group(1) + (f".dev{m.group(2)}" if m.group(2) else "")


def requirements() -> list[str]:
    out = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def version() -> str:
    b = ROOT / "talos" / "_build.json"
    if b.exists():
        return json.loads(b.read_text(encoding="utf-8"))["version"]
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "talos" / "__init__.py").read_text(encoding="utf-8"))
    return m.group(1)


def _hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def build(out_dir: Path) -> Path:
    ver = pep440(version())
    dist_info = f"{NAME}-{ver}.dist-info"
    files: list[tuple[str, bytes]] = []
    for p in sorted((ROOT / "talos").rglob("*")):
        if p.is_dir() or SKIP_DIRS & set(p.parts) or p.suffix in SKIP_SUFFIX:
            continue
        files.append((p.relative_to(ROOT).as_posix(), p.read_bytes()))
    meta = "\n".join([
        "Metadata-Version: 2.1", f"Name: {NAME}", f"Version: {ver}",
        "Summary: Run giant mixture-of-experts LLMs on the hardware you have (llama.cpp and vLLM)",
        "Home-page: https://github.com/Darker117/talos", "License: PolyForm-Noncommercial-1.0.0",
        "Requires-Python: >=3.11", *[f"Requires-Dist: {r}" for r in requirements()], "", ""])
    wheel = "Wheel-Version: 1.0\nGenerator: talos tools/build_wheel.py\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    entry = "[console_scripts]\ntalos-cli = talos.cli:main\n\n[gui_scripts]\ntalos = talos.desktop:main\n"
    files += [(f"{dist_info}/METADATA", meta.encode()), (f"{dist_info}/WHEEL", wheel.encode()),
              (f"{dist_info}/entry_points.txt", entry.encode()), (f"{dist_info}/top_level.txt", b"talos\n")]
    lic = ROOT / "LICENSE.md"
    if lic.exists():
        files.append((f"{dist_info}/licenses/LICENSE.md", lic.read_bytes()))
    record = "".join(f"{name},{_hash(data)},{len(data)}\n" for name, data in files) + f"{dist_info}/RECORD,,\n"
    files.append((f"{dist_info}/RECORD", record.encode()))
    out_dir.mkdir(parents=True, exist_ok=True)
    whl = out_dir / f"{NAME}-{ver}-py3-none-any.whl"
    for old in out_dir.glob(f"{NAME}-*-py3-none-any.whl"):
        old.unlink()
    with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # reproducible
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    return whl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    a = ap.parse_args()
    w = build(Path(a.out))
    print(f"{w} ({w.stat().st_size / 1e6:.1f} MB)")
    sys.exit(0)
