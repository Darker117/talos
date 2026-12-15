"""Filesystem locations used by Talos."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def app_dir() -> Path:
    """Per-user data folder (config, logs, downloaded backends, default models dir).

    TALOS_HOME overrides it, which is handy for portable installs and tests.
    """
    override = os.environ.get("TALOS_HOME")
    if override:
        d = Path(override)
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        d = Path(base) / "Talos"
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Application Support" / "Talos"
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        d = Path(base) / "talos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def install_dir() -> Path:
    """Folder holding the executable (frozen) or the project root (source)."""
    if frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_dir() -> Path:
    """Root that contains the `talos/web` assets."""
    if frozen():
        return Path(getattr(sys, "_MEIPASS", install_dir()))
    return Path(__file__).resolve().parent.parent


def web_dir() -> Path:
    return resource_dir() / "talos" / "web"


def sub(name: str) -> Path:
    d = app_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def logs_dir() -> Path:
    return sub("logs")


def backends_dir() -> Path:
    return sub("backends")


def cache_dir() -> Path:
    return sub("cache")
