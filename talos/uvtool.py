"""uv, Astral's Python installer: Talos uses it to set up vLLM in a folder of its own.

uv brings its own Python (no system Python needed) and installs PyTorch builds that match the GPU driver.
It is downloaded from github.com/astral-sh/uv releases and checked against the sha256 GitHub publishes.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

from . import net, paths

RELEASE = "https://api.github.com/repos/astral-sh/uv/releases/latest"


def asset_name(os_name: str | None = None, machine: str | None = None) -> str:
    """The uv build for an OS ("linux" / "win32") and CPU ("x86_64" / "aarch64")."""
    os_name = os_name or sys.platform
    m = (machine or platform.machine()).lower()
    arch = "aarch64" if m in ("aarch64", "arm64") else "x86_64"
    if os_name.startswith("linux"):
        return f"uv-{arch}-unknown-linux-gnu.tar.gz"
    if os_name == "win32":
        return f"uv-{arch}-pc-windows-msvc.zip"
    raise RuntimeError(f"no uv build for {os_name}")


def tools_dir() -> Path:
    d = paths.app_dir() / "tools"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find() -> str | None:
    """uv on this computer: Talos's own copy, the one next to a Linux install of Talos, or one on PATH."""
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    for p in (tools_dir() / exe, Path(sys.prefix).parent / "bin" / exe):
        if p.is_file():
            return str(p)
    return shutil.which("uv")


def download(os_name: str | None = None, machine: str | None = None, on_progress=None) -> Path:
    """Fetch uv for an OS (default: this one) into Talos's tools folder and return its path.

    For WSL, Windows fetches the Linux build (os_name="linux") and hands it to the distro."""
    name = asset_name(os_name, machine)
    linux = name.endswith(".tar.gz")
    dest_dir = tools_dir() / ("uv-" + name.split("-", 1)[1].split(".")[0]) if (os_name or sys.platform) != sys.platform \
        else tools_dir()
    exe = dest_dir / ("uv" if linux else "uv.exe")
    if exe.is_file():
        return exe
    rel = net.get_json(RELEASE, ttl=3600)
    a = next((x for x in rel.get("assets", []) if x.get("name") == name), None)
    if not a:
        raise RuntimeError(f"uv {rel.get('tag_name')} has no {name}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / (name + ".part")
    h, done = hashlib.sha256(), 0
    with net.open_url(a["browser_download_url"], timeout=60) as r, open(tmp, "wb") as f:
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            h.update(buf)
            done += len(buf)
            if on_progress:
                on_progress(done, int(a.get("size") or 0))
    digest = (a.get("digest") or "").removeprefix("sha256:")
    if digest and h.hexdigest() != digest:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("the uv download doesn't match the checksum GitHub published for it")
    want = {"uv", "uvx"} if linux else {"uv.exe", "uvx.exe"}
    if linux:
        with tarfile.open(tmp) as t:
            for m in t.getmembers():
                base = m.name.rsplit("/", 1)[-1]
                if m.isfile() and base in want:
                    with t.extractfile(m) as src, open(dest_dir / base, "wb") as out:  # type: ignore[union-attr]
                        shutil.copyfileobj(src, out)
                    if os.name != "nt":
                        os.chmod(dest_dir / base, 0o755)
    else:
        with zipfile.ZipFile(tmp) as z:
            for i in z.infolist():
                base = i.filename.replace("\\", "/").rsplit("/", 1)[-1]
                if base in want:
                    with z.open(i) as src, open(dest_dir / base, "wb") as out:
                        shutil.copyfileobj(src, out)
    tmp.unlink(missing_ok=True)
    if not exe.is_file():
        raise RuntimeError("uv wasn't in the download")
    return exe


def ensure(on_progress=None) -> str:
    return find() or str(download(on_progress=on_progress))
