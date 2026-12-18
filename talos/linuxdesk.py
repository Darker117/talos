"""Linux desktop niceties: notifications, Hyprland and Waybar.

Notifications go through notify-send (libnotify), so mako, dunst, swaync and the GNOME/KDE daemons all show them.
On Hyprland, Talos finds its own window with hyprctl and writes a small config file of its own (rules for the
window, keybinds) plus a Waybar module; it never edits your hyprland.conf or Waybar config, it tells you the one
line to add.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import config, paths

_last: dict[str, float] = {}
_lock = threading.Lock()


def _xdg(name: str, default: str) -> Path:
    return Path(os.environ.get(name) or (Path.home() / default))


def has_display() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY"))


def icon_path() -> str:
    for p in (_xdg("XDG_DATA_HOME", ".local/share") / "icons/hicolor/256x256/apps/talos.png",
              Path(__file__).parent / "web" / "icon-256.png", Path(__file__).parent / "web" / "logo.png"):
        if p.exists():
            return str(p)
    return "talos"


def notify(title: str, body: str = "", urgency: str = "normal", key: str | None = None, every: float = 0) -> bool:
    """A desktop notification (Linux only; the window shows its own toasts everywhere)."""
    if not sys.platform.startswith("linux") or not config.get("notify") or not has_display():
        return False
    exe = shutil.which("notify-send")
    if not exe:
        return False
    k = key or title
    with _lock:
        if every and time.time() - _last.get(k, 0) < every:
            return False
        _last[k] = time.time()
    try:
        subprocess.Popen([exe, "-a", "Talos", "-i", icon_path(), "-u", urgency, "-h", "string:desktop-entry:talos",
                          "-h", f"string:x-canonical-private-synchronous:talos-{re.sub(r'[^a-z0-9]+', '-', k.lower())[:40]}",
                          title, body[:300]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except OSError:
        return False


def on_engine_event(kind: str, text: str) -> None:
    """Engine events worth a notification: the model is ready, a load failed, an app connected."""
    if kind == "ready":
        notify("Talos · model ready", text, key="load")
    elif kind == "error":
        notify("Talos · something went wrong", text, urgency="critical", key="load")
    elif kind == "connect":
        notify("Talos · app connected", text, urgency="low", key="connect:" + text[:40], every=60)
    elif kind == "fix":
        notify("Talos · fixed a problem", text, urgency="low", key="fix", every=10)


# --------------------------------------------------------------------------- Hyprland

def hyprland() -> dict[str, Any] | None:
    """Hyprland's version and Talos's window, when running under Hyprland."""
    if not os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") or not shutil.which("hyprctl"):
        return None
    out: dict[str, Any] = {"version": "", "window": None}
    try:
        v = json.loads(subprocess.run(["hyprctl", "version", "-j"], capture_output=True, text=True, timeout=5).stdout or "{}")
        out["version"] = str(v.get("tag") or v.get("version") or "")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    try:
        clients = json.loads(subprocess.run(["hyprctl", "clients", "-j"], capture_output=True, text=True, timeout=5).stdout or "[]")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        clients = []
    for c in clients if isinstance(clients, list) else []:
        cls, title = str(c.get("class") or ""), str(c.get("title") or "")
        if title == "Talos" or cls.lower() == "talos" or re.search(r"(127\.0\.0\.1|localhost)[_:.-]*\d*.*__", cls):
            out["window"] = {k: c.get(k) for k in ("class", "initialClass", "title", "initialTitle", "pid", "workspace", "floating")}
            break
    return out


def _ver(tag: str) -> tuple[int, int]:
    m = re.search(r"(\d+)\.(\d+)", tag or "")
    return (int(m.group(1)), int(m.group(2))) if m else (0, 99)


# Chromium names an --app window's Wayland app_id after the browser and the page's address
CLASS_RX = r"^(talos|Talos|.*(127\.0\.0\.1|localhost).*)$"


def hypr_snippet(version: str = "", window_class: str | None = None) -> str:
    cls = f"^({re.escape(window_class)})$" if window_class else CLASS_RX
    major, minor = _ver(version)
    new = (major, minor) >= (0, 53)
    head = [f"# Talos · Hyprland {version or '(version unknown)'} · made by `talos-cli hyprland`",
            "# Talos only writes this file. Remove the `source` line from hyprland.conf to undo it.", ""]
    if new:
        rules = [f"windowrule = opacity 0.97 0.92, match:class {cls}",
                 "# open Talos floating and centred instead of tiled (uncomment):",
                 f"# windowrule = float on, match:class {cls}",
                 f"# windowrule = size 1280 820, match:class {cls}",
                 f"# windowrule = center on, match:class {cls}",
                 "# keep Talos on a scratchpad you toggle with Super+Shift+T (uncomment):",
                 f"# windowrule = workspace special:talos silent, match:class {cls}"]
    else:
        rules = [f"windowrulev2 = opacity 0.97 0.92, class:{cls}",
                 "# open Talos floating and centred instead of tiled (uncomment):",
                 f"# windowrulev2 = float, class:{cls}",
                 f"# windowrulev2 = size 1280 820, class:{cls}",
                 f"# windowrulev2 = center, class:{cls}",
                 "# keep Talos on a scratchpad you toggle with Super+Shift+T (uncomment):",
                 f"# windowrulev2 = workspace special:talos silent, class:{cls}"]
    binds = ["bind = SUPER, T, exec, talos",
             "bind = SUPER SHIFT, T, togglespecialworkspace, talos",
             "# live users and resources in a terminal ($terminal is set in the default hyprland.conf)",
             "bind = SUPER ALT, T, exec, $terminal -e talos-cli top"]
    return "\n".join(head + ["# the Talos window"] + rules + ["", "# keys"] + binds) + "\n"


WAYBAR_MODULE = {
    "custom/talos": {
        "exec": "talos-cli waybar --follow",
        "return-type": "json",
        "restart-interval": 10,
        "on-click": "talos",
        "on-click-right": "talos-cli unload",
        "on-click-middle": "sh -c '${TERMINAL:-kitty} -e talos-cli top'",
        "tooltip": True,
    }
}
WAYBAR_CSS = """/* Talos · add to your waybar style.css: @import "talos.css"; */
#custom-talos { color: #c4b5fd; padding: 0 10px; }
#custom-talos.ready { color: #8ab4ff; }
#custom-talos.loading { color: #fcd38d; }
#custom-talos.error { color: #fb7185; }
#custom-talos.off, #custom-talos.idle { color: #7d79ad; }
"""


def install_snippets() -> dict[str, Any]:
    """Write ~/.config/hypr/talos.conf and the Waybar module files. Returns what to add to the user's own configs."""
    h = hyprland() or {}
    cfg_home = _xdg("XDG_CONFIG_HOME", ".config")
    out: dict[str, Any] = {"files": [], "add": [], "hyprland": h}
    hypr_dir = cfg_home / "hypr"
    hypr_dir.mkdir(parents=True, exist_ok=True)
    conf = hypr_dir / "talos.conf"
    conf.write_text(hypr_snippet(h.get("version", ""), (h.get("window") or {}).get("class")), encoding="utf-8")
    out["files"].append(str(conf))
    main_conf = hypr_dir / "hyprland.conf"
    line = f"source = {conf}"
    if main_conf.exists() and str(conf) in main_conf.read_text(encoding="utf-8", errors="replace"):
        out["hypr_sourced"] = True
    else:
        out["add"].append((str(main_conf), line))
    wb = cfg_home / "waybar"
    wb.mkdir(parents=True, exist_ok=True)
    (wb / "talos.jsonc").write_text("// Talos · put \"custom/talos\" in modules-left/center/right of your config,\n"
                                    "// and add this file to its \"include\" list (or paste the block in)\n"
                                    + json.dumps(WAYBAR_MODULE, indent=2) + "\n", encoding="utf-8")
    (wb / "talos.css").write_text(WAYBAR_CSS, encoding="utf-8")
    out["files"] += [str(wb / "talos.jsonc"), str(wb / "talos.css")]
    out["add"].append((str(wb / "config.jsonc"), '"include": ["~/.config/waybar/talos.jsonc"]  and  "custom/talos" in a modules list'))
    out["add"].append((str(wb / "style.css"), '@import "talos.css";'))
    return out


def status() -> dict[str, Any]:
    return {"linux": sys.platform.startswith("linux"), "wayland": bool(os.environ.get("WAYLAND_DISPLAY")),
            "desktop": os.environ.get("XDG_CURRENT_DESKTOP", ""), "hyprland": hyprland(),
            "notify_send": bool(shutil.which("notify-send")), "data_dir": str(paths.app_dir())}
