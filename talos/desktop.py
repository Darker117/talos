"""Desktop launcher: start the Talos server and open the UI in its own app window.

The window is an Edge/Chrome "app mode" window (no tabs or address bar) using
a private profile. Talos shuts down (and stops the model) when the window closes.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from . import config, paths, server, update
from .runtime import ENGINE


# Chromium-family browsers that can open an "app mode" window (no tabs or address bar), best first.
LINUX_BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge",
                  "microsoft-edge-stable", "brave-browser", "brave", "vivaldi", "vivaldi-stable", "opera")
FLATPAK_BROWSERS = ("com.google.Chrome", "org.chromium.Chromium", "com.microsoft.Edge", "com.brave.Browser",
                    "com.vivaldi.Vivaldi", "io.github.ungoogled_software.ungoogled_chromium")


def _flatpak_browser() -> list[str] | None:
    """A browser installed as a Flatpak (Fedora Silverblue, Steam Deck, Mint...): ["flatpak", "run", id]."""
    fp = shutil.which("flatpak")
    if not fp:
        return None
    roots = [Path.home() / ".local/share/flatpak/app", Path("/var/lib/flatpak/app")]
    for app in FLATPAK_BROWSERS:
        if any((r / app).is_dir() for r in roots):
            return [fp, "run", app]
    return None


def _browser() -> str | list[str] | None:
    cands = []
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
            if base:
                cands += [Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                          Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"]
    else:
        for n in LINUX_BROWSERS:
            w = shutil.which(n)
            if w:
                cands.append(Path(w))
        cands += [Path("/snap/bin/chromium"), Path("/opt/google/chrome/google-chrome"),
                  Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for c in cands:
        if c.exists():
            return str(c)
    if sys.platform.startswith("linux"):
        return _flatpak_browser()
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def open_window(url: str) -> subprocess.Popen | None:
    exe = _browser()
    if not exe:
        return None
    profile = paths.app_dir() / "window"
    if isinstance(exe, list):  # Flatpak: the sandbox can only write inside its own folder
        profile = Path.home() / ".var" / "app" / exe[-1] / "talos-window"
    elif os.path.realpath(exe).startswith("/snap/") or exe.startswith("/snap/"):
        # Snap: no access to hidden folders such as ~/.local, only to the snap's own
        profile = Path.home() / "snap" / Path(exe).name / "common" / "talos-window"
    args = [*(exe if isinstance(exe, list) else [exe]), f"--app={url}", f"--user-data-dir={profile}",
            "--no-first-run", "--no-default-browser-check",
            "--window-size=1440,920", "--disable-background-mode", "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding", "--disable-features=Translate,msEdgeSidebarV2,msUndersideButton"]
    if sys.platform.startswith("linux"):
        args.append("--class=talos")  # matches StartupWMClass in talos.desktop: the dock shows Talos's icon
        if os.environ.get("WAYLAND_DISPLAY"):
            # a native Wayland window (sharp on scaled screens, Hyprland rules apply), not XWayland
            args += ["--ozone-platform-hint=auto", "--enable-wayland-ime"]
    try:
        return subprocess.Popen(args, creationflags=0x08000000 if sys.platform == "win32" else 0,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=sys.platform != "win32")
    except OSError:
        return None


def _fallback_window(url: str) -> None:
    """No Chromium browser: open the default browser and show a tiny control window."""
    webbrowser.open(url)
    try:
        import tkinter as tk
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ImportError("no display")
    except ImportError:
        print(f"Talos is running at {url}  (Ctrl+C to quit)")
        while not update.EXIT.wait(3600):
            pass
        return
    root = tk.Tk()
    root.title("Talos")
    root.configure(bg="#0e0e17")
    root.geometry("380x150")
    try:
        root.iconphoto(True, tk.PhotoImage(file=str(paths.web_dir() / "icon-256.png")))
    except Exception:
        pass
    tk.Label(root, text="Talos is running", fg="#FFD700", bg="#0e0e17", font=("Consolas", 14, "bold")).pack(pady=(18, 4))
    tk.Label(root, text=url, fg="#B8860B", bg="#0e0e17", font=("Consolas", 10)).pack()
    row = tk.Frame(root, bg="#0e0e17")
    row.pack(pady=14)
    tk.Button(row, text="Open", command=lambda: webbrowser.open(url), width=10).pack(side="left", padx=6)
    tk.Button(row, text="Quit", command=root.destroy, width=10).pack(side="left", padx=6)
    root.mainloop()


def _file_arg() -> str | None:
    """Talos.exe "C:\\models\\x.gguf": what Windows runs when a .gguf is double-clicked."""
    for a in sys.argv[1:]:
        if not a.startswith("-") and Path(a).is_file():
            return str(Path(a).resolve())
    return None


def _call(port: int, method: str, path: str, body: dict | None = None, timeout: float = 60) -> dict:
    import http.client
    import json
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, body=json.dumps(body or {}) if method == "POST" else None,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        return json.loads(data or b"{}")
    finally:
        c.close()


def _open_file(port: int, path: str) -> None:
    """Hand a model file to the running server: it adds it to the list and loads it."""
    try:
        _call(port, "POST", "/api/get", {"q": path})
    except (OSError, ValueError):
        pass


def main() -> None:
    port = int(config.get("port"))
    target = _file_arg()
    if server.running(port=port):
        if target:
            _open_file(port, target)
            try:
                age = _call(port, "GET", "/api/ui", timeout=5).get("age")
            except (OSError, ValueError):
                age = None
            if age is not None and age < 10:
                return  # the open window shows the load
        open_window(f"http://127.0.0.1:{port}/") or webbrowser.open(f"http://127.0.0.1:{port}/")
        return
    host = config.get("host") or "127.0.0.1"
    try:
        srv = server.start(host, port)
    except OSError:
        port = _free_port()
        srv = server.start("127.0.0.1", port)
    url = f"http://127.0.0.1:{port}/"
    if target:
        import threading
        threading.Thread(target=_open_file, args=(port, target), daemon=True, name="talos-open").start()
    proc = open_window(url)
    try:
        if proc is None:
            _fallback_window(url)
        else:
            started = time.time()
            while True:
                if update.EXIT.wait(1):
                    break  # an update is waiting for Talos to quit
                seen, bye = server.UI_SEEN["last"], server.UI_SEEN["bye"]
                if proc.poll() is not None and (not seen or time.time() - seen > 4):
                    break  # window process gone and no UI polling us
                if bye and bye > seen and time.time() - bye > 4:
                    break  # window closed (page sent goodbye and never came back)
                if seen and time.time() - seen > 45:
                    break  # UI silent for a long time: window was closed some other way
                if not seen and time.time() - started > 120:
                    webbrowser.open(url)  # app window never connected: try the default browser
                    started = time.time() + 10 ** 9
    except KeyboardInterrupt:
        pass
    finally:
        if update.EXIT.is_set() and proc is not None and proc.poll() is None:
            try:
                proc.terminate()  # close the window: the new version opens its own
            except OSError:
                pass
        ENGINE.unload()
        srv.shutdown()
    if update.EXIT.is_set():
        os._exit(0)  # let the installer in now, whatever threads are still winding down


if __name__ == "__main__":
    main()
