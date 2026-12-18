"""Talos updates, through two release channels on GitHub.

  main  github.com/Darker117/talos      public   releases tagged vX.Y.Z           anyone, no sign-in
  dev   github.com/Darker117/talos-dev  private  prereleases tagged vX.Y.Z-dev.N  needs read access to that repo

The dev channel needs a GitHub token. Talos looks for one in this order, and never saves one it borrows:
  1. Settings -> Updates -> GitHub token (testers added as collaborators: a classic token with the repo scope;
     fine-grained tokens can't reach another user's personal repo)
  2. TALOS_GITHUB_TOKEN, GH_TOKEN or GITHUB_TOKEN in the environment
  3. the GitHub CLI's sign-in on this PC (gh auth token)
  4. Git's saved GitHub credential (git credential fill, never prompting)
A token is only ever sent to api.github.com. The download redirect to GitHub's file host goes without it.

Installing: the setup .exe is downloaded, checked against the sha256 GitHub publishes for it, and run
silently by a small helper once Talos has exited (same folder and choices as last time); then Talos starts again.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import USER_AGENT, __version__, config, net, paths

API = "https://api.github.com"
CHANNELS: dict[str, dict[str, Any]] = {
    "main": {"repo": "Darker117/talos", "private": False, "label": "Main",
             "about": "stable releases from the main branch · public, no sign-in"},
    "dev": {"repo": "Darker117/talos-dev", "private": True, "label": "Dev",
            "about": "preview builds of the dev branch · private, needs a GitHub token with access"},
}
ASSET_RE = re.compile(r"^TalosSetup-[\w.\-]+\.exe$", re.I)
WHEEL_RE = re.compile(r"^talos-[\w.\-+]+-py3-none-any\.whl$", re.I)   # Linux: install.sh installs this
LINUX = sys.platform.startswith("linux")
VER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?$")
CHECK_EVERY = 6 * 3600
TOKEN_TTL = 600
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

EXIT = threading.Event()   # set when the installer is waiting for Talos to quit
_lock = threading.RLock()
_tok: dict[str, Any] = {"at": 0.0, "token": None, "source": None}
STATE: dict[str, Any] = {"state": "idle", "error": None, "checked": 0.0, "channel": None,
                         "latest": None, "available": False, "progress": None}


class UpdateError(Exception):
    pass


# ----------------------------------------------------------------------------------------- what we are
def build_info() -> dict[str, Any]:
    """This copy of Talos: build.ps1 writes talos/_build.json (version, channel, build number, commit)."""
    try:
        b = json.loads(Path(__file__).with_name("_build.json").read_text(encoding="utf-8"))
        if not isinstance(b, dict):
            b = {}
    except (OSError, ValueError):
        b = {}
    b.setdefault("version", __version__)
    b.setdefault("channel", "main" if paths.installed() else "source")
    b.setdefault("build", 0)
    b.setdefault("commit", "")
    return b


def channel() -> str:
    """The channel to follow: the setting, else the one this build came from, else main."""
    c = config.get("update_channel") or ""
    if c in CHANNELS:
        return c
    b = build_info()["channel"]
    return b if b in CHANNELS else "main"


def vkey(v: str) -> tuple[int, ...]:
    """Order versions: 0.2.0-dev.3 < 0.2.0-dev.12 < 0.2.0 < 0.2.1-dev.1."""
    m = VER_RE.match((v or "").strip())
    if not m:
        return (0, 0, 0, 0, 0)
    a, b, c, dev = m.groups()
    return (int(a), int(b), int(c), 0 if dev else 1, int(dev or 0))


# ----------------------------------------------------------------------------------------- token
def _run(args: list[str], env: dict | None = None, inp: str | None = None, timeout: float = 10) -> str:
    try:
        r = subprocess.run(args, input=inp, capture_output=True, text=True, timeout=timeout, env=env,
                           creationflags=NO_WINDOW)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


def _gh_exe() -> str | None:
    w = shutil.which("gh")
    if w:
        return w
    for base in (os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            for p in (Path(base) / "GitHub CLI" / "gh.exe", Path(base) / "Programs" / "GitHub CLI" / "gh.exe"):
                if p.exists():
                    return str(p)
    return None


def token(force: bool = False) -> tuple[str | None, str | None]:
    """(token, where it came from). A borrowed token (gh, git) lives in memory only, for 10 minutes."""
    t = str(config.get("github_token") or "").strip()
    if t:
        return t, "settings"
    for k in ("TALOS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return os.environ[k].strip(), "environment"
    with _lock:
        if not force and time.time() - _tok["at"] < TOKEN_TTL:
            return _tok["token"], _tok["source"]
    tok = src = None
    gh = _gh_exe()
    if gh:
        out = _run([gh, "auth", "token", "--hostname", "github.com"]).strip()
        if out and "\n" not in out:
            tok, src = out, "gh"
    if not tok and shutil.which("git"):
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", GIT_ASKPASS="", SSH_ASKPASS="")
        out = _run(["git", "-c", "credential.interactive=false", "credential", "fill"], env=env,
                   inp="protocol=https\nhost=github.com\n\n")
        m = re.search(r"^password=(\S+)$", out, re.M)
        if m:
            tok, src = m.group(1), "git"
    with _lock:
        _tok.update(at=time.time(), token=tok, source=src)
    return tok, src


TOKEN_SOURCES = {"settings": "the token in Settings", "environment": "a token from the environment",
                 "gh": "your GitHub CLI sign-in on this PC", "git": "Git's saved GitHub sign-in on this PC"}


# ----------------------------------------------------------------------------------------- GitHub
def _open(url: str, tok: str | None = None, accept: str = "application/vnd.github+json", timeout: float = 20):
    h = {"User-Agent": USER_AGENT, "Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
    if tok and urllib.parse.urlsplit(url).hostname == "api.github.com":
        h["Authorization"] = f"Bearer {tok}"
    return net._opener.open(urllib.request.Request(url, headers=h), timeout=timeout)  # drops auth on redirect


def _json(url: str, tok: str | None, private: bool, repo: str) -> Any:
    try:
        with _open(url, tok) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise UpdateError("GitHub turned the token down (expired or revoked?). Paste a new one in Settings → Updates") from None
        if e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0":
            reset = int(e.headers.get("X-RateLimit-Reset") or 0)
            mins = max(1, round((reset - time.time()) / 60)) if reset else 60
            raise UpdateError(f"GitHub's hourly limit for update checks is used up; try again in {mins} min") from None
        if e.code in (403, 404) and private:
            raise UpdateError(f"no access to the dev channel: this GitHub sign-in can't see {repo}. "
                              "Ask the owner for access, or paste a token that has it in Settings → Updates") from None
        if e.code == 404:
            return None
        raise UpdateError(f"GitHub answered {e.code} {e.reason}") from None
    except (urllib.error.URLError, OSError) as e:
        raise UpdateError(f"can't reach GitHub ({getattr(e, 'reason', e)}); check the internet connection") from None


def latest_release(chan: str, tok: str | None) -> dict[str, Any] | None:
    info = CHANNELS[chan]
    repo = info["repo"]
    if chan == "main":
        rel = _json(f"{API}/repos/{repo}/releases/latest", tok, False, repo)
    else:
        rels = _json(f"{API}/repos/{repo}/releases?per_page=30", tok, True, repo) or []
        rels = [r for r in rels if r.get("prerelease") and not r.get("draft") and vkey(r.get("tag_name", ""))[0:3] != (0, 0, 0)]
        rel = max(rels, key=lambda r: vkey(r["tag_name"])) if rels else None
    if not rel:
        return None
    want = WHEEL_RE if LINUX else ASSET_RE
    asset = next((a for a in rel.get("assets", []) if want.match(a.get("name", ""))), None)
    return {
        "version": rel["tag_name"].lstrip("v"), "tag": rel["tag_name"], "name": rel.get("name") or rel["tag_name"],
        "notes": (rel.get("body") or "")[:4000], "published": rel.get("published_at"), "url": rel.get("html_url"),
        "asset": None if not asset else {
            "name": asset["name"], "size": int(asset.get("size") or 0), "digest": asset.get("digest") or "",
            "api_url": asset["url"], "browser_url": asset.get("browser_download_url"),
        },
    }


# ----------------------------------------------------------------------------------------- check
def check(chan: str | None = None) -> dict[str, Any]:
    """Ask GitHub for the newest build on the channel. Raises UpdateError with a plain-language reason."""
    chan = chan or channel()
    info = CHANNELS[chan]
    with _lock:
        STATE.update(state="checking", error=None, channel=chan)
    try:
        tok = None
        if info["private"]:
            tok, _src = token()
            if not tok:
                raise UpdateError(f"the dev channel is private. Paste a GitHub token with read access to {info['repo']} "
                                  "in Settings → Updates (or sign in with the GitHub CLI: gh auth login)")
        rel = latest_release(chan, tok)
        cur = build_info()
        newer = bool(rel) and vkey(rel["version"]) > vkey(cur["version"])
        switching = bool(rel) and cur["channel"] in CHANNELS and cur["channel"] != chan and rel["version"] != cur["version"]
        with _lock:
            STATE.update(state="idle", checked=time.time(), latest=rel,
                         available=bool(rel and rel["asset"] and (newer or switching)))
        return status()
    except UpdateError as e:
        with _lock:
            STATE.update(state="idle", error=str(e), checked=time.time(), latest=None, available=False)
        raise


def status() -> dict[str, Any]:
    b = build_info()
    chan = channel()
    with _lock:
        st = dict(STATE)
    if st.get("channel") and st["channel"] != chan:  # the channel changed since the last check
        st.update(latest=None, available=False, error=None, checked=0.0)
    src = None
    if CHANNELS[chan]["private"]:
        if str(config.get("github_token") or "").strip():
            src = "settings"
        elif any(os.environ.get(k, "").strip() for k in ("TALOS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")):
            src = "environment"
        else:
            with _lock:
                src = _tok["source"] if _tok["at"] else None
    return {
        "current": b["version"], "build": b, "channel": chan, "follows_build": not config.get("update_channel"),
        "repo": CHANNELS[chan]["repo"],
        "channels": [{"id": k, **{kk: v[kk] for kk in ("label", "about", "repo", "private")}} for k, v in CHANNELS.items()],
        "state": st["state"], "error": st["error"], "checked": st["checked"], "available": st["available"],
        "latest": st["latest"], "progress": st["progress"],
        "downgrade": bool(st["latest"] and vkey(st["latest"]["version"]) < vkey(b["version"])),
        "can_install": (paths.frozen() and sys.platform == "win32") or bool(paths.linux_install()),
        "token_source": src, "token_source_text": TOKEN_SOURCES.get(src or "", ""),
    }


def summary() -> dict[str, Any]:
    """What the status bar needs."""
    with _lock:
        lat = STATE["latest"] or {}
        return {"available": STATE["available"] and STATE.get("channel") == channel(), "version": lat.get("version"),
                "state": STATE["state"], "progress": STATE["progress"], "error": STATE["error"]}


# ----------------------------------------------------------------------------------------- download + install
def _sha_ok(p: Path, digest: str) -> bool:
    if not digest.startswith("sha256:"):
        return True  # older releases have no digest; the size and the MZ header are still checked
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest[7:].lower()


def updates_dir() -> Path:
    d = paths.cache_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(rel: dict[str, Any], tok: str | None) -> Path:
    a = rel["asset"]
    dest = updates_dir() / a["name"]
    if dest.exists() and dest.stat().st_size == a["size"] and _sha_ok(dest, a["digest"]):
        return dest
    part = dest.with_name(dest.name + ".part")
    url = a["api_url"] if tok else a["browser_url"]
    h, done = hashlib.sha256(), 0
    with _lock:
        STATE["progress"] = {"done": 0, "total": a["size"]}
    try:
        with _open(url, tok, accept="application/octet-stream", timeout=60) as r, open(part, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                with _lock:
                    STATE["progress"] = {"done": done, "total": a["size"]}
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        raise UpdateError(f"the download failed: GitHub answered {e.code} {e.reason}") from None
    except (urllib.error.URLError, OSError) as e:
        part.unlink(missing_ok=True)
        raise UpdateError(f"the download stopped ({getattr(e, 'reason', e)}); try again") from None
    if a["size"] and done != a["size"]:
        part.unlink(missing_ok=True)
        raise UpdateError("the download was cut short; try again")
    dg = a["digest"]
    if dg.startswith("sha256:") and h.hexdigest() != dg[7:].lower():
        part.unlink(missing_ok=True)
        raise UpdateError("the download doesn't match the checksum GitHub published for it, so nothing was installed")
    wheel = dest.suffix == ".whl"
    with open(part, "rb") as f:
        if f.read(2) != (b"PK" if wheel else b"MZ"):
            part.unlink(missing_ok=True)
            raise UpdateError(f"the download isn't a {'Talos package' if wheel else 'Windows installer'}, so nothing was installed")
    part.replace(dest)
    for old in [*updates_dir().glob("TalosSetup-*.exe"), *updates_dir().glob("talos-*.whl")]:
        if old != dest:
            old.unlink(missing_ok=True)
    return dest


def _ps(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def install(setup: Path, relaunch: bool = True, wait_pid: int | None = None) -> Path:
    """Start a hidden helper that waits for this process to exit, runs the installer silently and
    (optionally) starts Talos again. Returns the helper script's path."""
    if LINUX and paths.linux_install():
        return install_linux(setup, relaunch, wait_pid)
    if not paths.frozen():
        raise UpdateError("this copy of Talos runs from source: update it with git pull")
    if sys.platform != "win32":
        raise UpdateError("automatic install is Windows-only; run the downloaded installer yourself")
    app = paths.install_dir() / "Talos.exe"
    log = paths.logs_dir() / "update.log"
    script = updates_dir() / "apply-update.ps1"
    started = updates_dir() / "apply-update.started"
    started.unlink(missing_ok=True)
    args = f'/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CLOSEAPPLICATIONS /LOG="{log}"'
    script.write_text("\n".join([
        "# Written by Talos: finish an update once Talos has exited.",
        "$ErrorActionPreference = 'SilentlyContinue'",
        f"Set-Content -LiteralPath {_ps(started)} -Value $PID",  # tells Talos the helper is running
        f"$waitFor = {int(wait_pid or os.getpid())}",
        "for ($i = 0; $i -lt 240; $i++) { if (-not (Get-Process -Id $waitFor)) { break }; Start-Sleep -Milliseconds 500 }",
        "Start-Sleep -Seconds 1",
        f"$p = Start-Process -FilePath {_ps(setup)} -ArgumentList {_ps(args)} -Wait -PassThru",
        f"if ({'$true' if relaunch else '$false'} -and $p.ExitCode -eq 0) {{ Start-Process -FilePath {_ps(app)} }}",
        f"if ($p.ExitCode -ne 0) {{ Start-Process -FilePath {_ps(setup)} }}  # silent install failed: show the wizard",
        "",
    ]), encoding="utf-8")
    # Its own hidden console (CREATE_NO_WINDOW) in its own process group. Not DETACHED_PROCESS: Windows
    # PowerShell exits at once without a console, and the update would never run.
    flags = 0x00000200 | NO_WINDOW
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
           "-WindowStyle", "Hidden", "-File", str(script)]
    try:  # leave any job object a terminal put us in, so closing that terminal can't kill the install
        subprocess.Popen(cmd, creationflags=flags | 0x01000000, close_fds=True, cwd=str(updates_dir()))
    except OSError:  # the job doesn't allow breakaway: the helper still outlives Talos itself
        subprocess.Popen(cmd, creationflags=flags, close_fds=True, cwd=str(updates_dir()))
    for _ in range(100):  # Talos only closes once the helper is really running
        if started.exists():
            return script
        time.sleep(0.15)
    raise UpdateError("the installer helper didn't start, so Talos stays open. Run the downloaded installer "
                      f"yourself: {setup}")


def _relaunch_cmd(root: Path) -> list[str] | None:
    """What to start again after an update on Linux: the window, or the server, as it was running."""
    me = Path(sys.argv[0]).name if sys.argv else ""
    if me == "talos" or (len(sys.argv) > 1 and sys.argv[1] == "desktop"):
        return [str(root / "venv" / "bin" / "talos")]
    if "serve" in sys.argv[1:]:
        return [str(root / "venv" / "bin" / "talos-cli"), *sys.argv[sys.argv.index("serve"):]]
    return None   # a chat in a terminal: the user starts it again


def install_linux(wheel: Path, relaunch: bool = True, wait_pid: int | None = None) -> Path:
    """Like the Windows helper: wait for Talos to exit, reinstall it into its own venv with uv, start it again."""
    import shlex
    li = paths.linux_install()
    if not li:
        raise UpdateError("this copy of Talos wasn't installed with install.sh: update it the way you installed it")
    root = Path(li["root"])
    uv, py = root / "bin" / "uv", root / "venv" / "bin" / "python"
    if not uv.exists() or not py.exists():
        raise UpdateError(f"Talos's install folder {root} is incomplete: run install.sh again")
    log = paths.logs_dir() / "update.log"
    script = updates_dir() / "apply-update.sh"
    started = updates_dir() / "apply-update.started"
    started.unlink(missing_ok=True)
    again = _relaunch_cmd(root) if relaunch else None
    q = shlex.quote
    env = (f"UV_PYTHON_INSTALL_DIR={q(str(root / 'python'))} UV_CACHE_DIR={q(str(root / 'cache'))} "
           "UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1")
    record = ("import json,sys; from talos.update import build_info; p=sys.argv[1]; d=json.load(open(p)); "
              "d['version']=build_info()['version']; json.dump(d, open(p,'w'))")
    script.write_text("\n".join([
        "#!/bin/sh",
        "# Written by Talos: finish an update once Talos has exited.",
        f"echo $$ > {q(str(started))}",
        f"i=0; while kill -0 {int(wait_pid or os.getpid())} 2>/dev/null && [ $i -lt 240 ]; do sleep 0.5; i=$((i+1)); done",
        "sleep 1",
        f"if env {env} {q(str(uv))} pip install --quiet --python {q(str(py))} --reinstall-package talos {q(str(wheel))} >> {q(str(log))} 2>&1; then",
        f"  {q(str(py))} -I -c {q(record)} {q(str(root / 'talos-install.json'))} >> {q(str(log))} 2>&1",
        "else",
        f"  command -v notify-send >/dev/null && notify-send -a Talos 'Talos update failed' 'Details: {log}'",
        "fi",
        f"{' '.join(q(c) for c in again)} > /dev/null 2>&1 &" if again else ":",
        "",
    ]), encoding="utf-8")
    subprocess.Popen(["sh", str(script)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True, cwd=str(updates_dir()))
    for _ in range(100):  # Talos only closes once the helper is really running
        if started.exists():
            return script
        time.sleep(0.15)
    raise UpdateError(f"the update helper didn't start, so Talos stays open. Install it yourself: {uv} pip install "
                      f"--python {py} {wheel}")


def _apply(relaunch: bool) -> None:
    try:
        st = check()
        if not st["available"]:
            return
        rel = st["latest"]
        tok = token()[0] if CHANNELS[st["channel"]]["private"] else None
        with _lock:
            STATE.update(state="downloading", error=None)
        setup = download(rel, tok)
        with _lock:
            STATE.update(state="installing", progress=None)
        install(setup, relaunch=relaunch)
        EXIT.set()   # the app's main loop sees this, closes the window, stops the model and exits
    except UpdateError as e:
        with _lock:
            STATE.update(state="idle", error=str(e), progress=None)
    except Exception as e:  # keep the app alive whatever happens here
        with _lock:
            STATE.update(state="idle", error=f"update failed: {e}", progress=None)


def start_install(relaunch: bool = True) -> dict[str, Any]:
    if not paths.installed():
        raise UpdateError("this copy of Talos runs from source: update it with git pull")
    with _lock:
        if STATE["state"] in ("checking", "downloading", "installing"):
            return status()
        STATE.update(state="checking", error=None)
    threading.Thread(target=_apply, args=(relaunch,), daemon=True, name="talos-update").start()
    return status()


def start_background() -> None:
    """Check once shortly after start, then every 6 hours. Never installs by itself."""
    if not config.get("update_check") or not (paths.installed() or os.environ.get("TALOS_UPDATE_CHECK")):
        return

    def loop() -> None:
        time.sleep(15)
        while True:
            if config.get("update_check"):
                try:
                    check()
                except Exception:
                    pass
            time.sleep(CHECK_EVERY)
    threading.Thread(target=loop, daemon=True, name="talos-update-check").start()
