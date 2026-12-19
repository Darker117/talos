"""`talos-cli`: terminal interface and command-line tools.

  talos-cli                       interactive chat (terminal UI)
  talos-cli serve                 run the API server only (OpenAI-compatible /v1)
  talos-cli desktop               open the desktop window
  talos-cli list                  installed models
  talos-cli search <query>        search Hugging Face
  talos-cli pull <repo> [quant]   download a model
  talos-cli plan <model|repo quant>   show the memory plan
  talos-cli run <model>           load a model and chat
  talos-cli gpu                   GPU vendor check
  talos-cli requests              apps using the API and their request log (never the prompts)
  talos-cli backend [install <variant>|update]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from . import RELEASE_DATE, __version__, config

# twilight: lavender titles, periwinkle-blue accents, violet borders
TITLE, ACCENT, BORDER, DIM, TEXT, LABEL = "#c4b5fd", "#8ab4ff", "#7c6cf0", "#8a86c8", "#ece9ff", "#a5b4fc"
OK, WARN, ERR, MUTED = "#5eead4", "#fcd38d", "#fb7185", "#7d79ad"
LOGO_COLORS = ["#ede9fe", "#c4b5fd", "#a78bfa", "#818cf8", "#60a5fa", "#7dd3fc"]
LOGO = [
    "████████╗ █████╗ ██╗      ██████╗ ███████╗",
    "╚══██╔══╝██╔══██╗██║     ██╔═══██╗██╔════╝",
    "   ██║   ███████║██║     ██║   ██║███████╗",
    "   ██║   ██╔══██║██║     ██║   ██║╚════██║",
    "   ██║   ██║  ██║███████╗╚██████╔╝███████║",
    "   ╚═╝   ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝",
]
ANVIL = [
    "        ✦",
    " ▄▄▄██████████████",
    "  ▀▀▀█████████████",
    "        ▐██████▌",
    "     ▄██████████▄",
    "     ▀▀▀▀▀▀▀▀▀▀▀▀",
]
FACES = ["(•̀ᴗ•́)و", "(ง •̀_•́)ง", "ᕦ(ò_óˇ)ᕤ", "(⌐■_■)", "(｡•̀ᴗ-)✧", "ʕ•ᴥ•ʔ"]
VERBS = ["forging", "smelting", "hammering", "tempering", "casting", "annealing"]
SLASH = ["/help", "/get", "/open", "/info", "/rescan", "/image", "/update", "/token", "/doctor", "/guide", "/models", "/abliterated", "/search", "/download", "/load", "/serve", "/server", "/unload", "/plan", "/status", "/gpu",
         "/backend", "/downloads", "/top", "/users", "/ctx", "/new", "/system", "/retry", "/undo", "/clear", "/quit"]


# =========================================================================== client

class Client:
    def __init__(self, port: int):
        self.port = port
        self.local = False

    def call(self, method: str, path: str, body: Any = None, timeout: float = 120) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        out = json.loads(raw) if raw else {}
        if r.status >= 400:
            err = out.get("error")
            raise RuntimeError(err.get("message") if isinstance(err, dict) else err or f"HTTP {r.status}")
        return out

    def stream_chat(self, messages: list[dict], on_delta) -> dict:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
        body = json.dumps({"messages": messages, "stream": True}).encode()
        c.request("POST", "/v1/chat/completions", body=body,
                  headers={"Content-Type": "application/json", "X-Talos-Client": "cli"})  # not an outside app
        r = c.getresponse()
        if r.status >= 400:
            raise RuntimeError(json.loads(r.read() or b"{}").get("error", {}).get("message", f"HTTP {r.status}"))
        final: dict = {}
        buf = b""
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                try:
                    j = json.loads(line[5:])
                except ValueError:
                    continue
                if j.get("timings"):
                    final["timings"] = j["timings"]
                if j.get("usage"):
                    final["usage"] = j["usage"]
                d = (j.get("choices") or [{}])[0].get("delta") or {}
                on_delta(d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or "")
        c.close()
        return final


def ensure_server(quiet: bool = False) -> Client:
    from . import server
    port = int(config.get("port"))
    local = False
    if not server.running(port=port):
        local = True
        try:
            server.start("127.0.0.1", port)
        except OSError:
            import socket
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            server.start("127.0.0.1", port)
        for _ in range(50):
            if server.running(port=port):
                break
            time.sleep(0.1)
    c = Client(port)
    c.local = local  # this process hosts the server (no Talos window was running)
    return c


# =========================================================================== rendering

def _console():
    from rich.console import Console
    return Console(highlight=False)


def gb(b: float | None) -> str:
    return "–" if b is None else f"{b / 1e9:.1f}G"


def header(con, animate: bool = False) -> None:
    """The TALOS logo over an ASCII spiral galaxy. At start-up the galaxy turns for a moment, then settles."""
    from .galaxy import Galaxy, render
    cols = min(con.width, 120)
    g = Galaxy(cols, 14, center=0.68)
    at = (2, 4)
    if not (animate and con.is_terminal and not os.environ.get("TALOS_NO_ANIM")):
        con.print(render(g, 20.0, LOGO, LOGO_COLORS, at, spin=60.0))
        return
    from rich.live import Live
    t0, span = time.monotonic(), 2.4
    with Live(render(g, 0.0, LOGO, LOGO_COLORS, at, spin=0.0), console=con, refresh_per_second=20, transient=False) as live:
        while (p := (time.monotonic() - t0) / span) < 1:
            time.sleep(0.05)
            spin = 60.0 * (1 - (1 - min(p, 1.0)) ** 3)        # spin up, then ease to a stop
            live.update(render(g, time.monotonic() - t0, LOGO, LOGO_COLORS, at, spin=spin))
        live.update(render(g, time.monotonic() - t0, LOGO, LOGO_COLORS, at, spin=60.0))


def banner(con, cl: Client, animate: bool = False) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    st = cl.call("GET", "/api/status")
    if con.width >= 60:
        header(con, animate)
        con.print()
    hw = st["hardware"]
    eng = st["engine"]
    left = Text()
    for i, line in enumerate(ANVIL):
        left.append(line + "\n", style=TEXT if i == 0 else TITLE if i < 3 else ACCENT if i == 3 else BORDER)
    left.append("\n")
    if eng.get("model"):
        left.append(f"{eng['model']['name']}\n", style=ACCENT)
        left.append(f"{eng['state']}" + (f" · {eng['plan']['ctx'] // 1000}K context" if eng.get("plan") else "") + "\n", style=DIM)
    else:
        left.append("No model loaded\n", style=ACCENT)
        left.append("/models to pick one\n", style=DIM)
    left.append(st["models_dir"], style=DIM)
    right = Text()
    right.append("Hardware\n", style=f"bold {ACCENT}")
    for g in hw["gpus"] or [{"name": "no GPU", "vram_total": 0, "vendor": "cpu"}]:
        right.append("gpu  ", style=DIM)
        right.append(f"{g['name']} · {g['vram_total'] / 2**30:.0f}G · {g.get('vendor', '')}\n", style=TEXT)
    right.append("cpu  ", style=DIM)
    right.append(f"{hw['cpu']} · {hw['cores']}c\n", style=TEXT)
    right.append("ram  ", style=DIM)
    right.append(f"{hw['ram_total'] / 2**30:.0f}G   ", style=TEXT)
    right.append("disk ", style=DIM)
    right.append(f"{hw['disk_free'] / 1e9:.0f}G free · {hw['disk_kind']}\n", style=TEXT)
    right.append("\nInstalled models\n", style=f"bold {ACCENT}")
    ms = [m for m in cl.call("GET", "/api/models")["models"] if m["complete"]]
    for m in ms[:5]:
        right.append(f"{m['name']}", style=TEXT)
        right.append(f"  {m['quant']} · {m['size'] / 1e9:.1f} GB\n", style=DIM)
    other = [m for m in ms if m.get("source") not in (None, "talos", "added")]
    if other:
        right.append(f"({len(other)} found in {', '.join(sorted({m['source'] for m in other}))}, run in place)\n", style=DIM)
    if not ms:
        right.append("none yet · paste a Hugging Face link below,\n", style=DIM)
        right.append("or /get bartowski/granite-3.1-1b-a400m-instruct-GGUF\n", style=ACCENT)
        right.append("(0.8 GB starter) · /guide for the 4 steps\n", style=DIM)
    be = st.get("backend")
    right.append("\nBackend  ", style=f"bold {ACCENT}")
    right.append(f"llama.cpp {be['variant']} {be.get('version', '')}\n" if be else "not installed · /backend install\n",
                 style=TEXT if be else WARN)
    right.append(f"\n{len(ms)} models · {st['downloads_active']} downloads · /help for commands", style=DIM)
    grid = Table.grid(padding=(0, 4))
    grid.add_column(width=34)
    grid.add_column()
    grid.add_row(left, right)
    con.print(Panel(grid, title=Text(f"Talos v{__version__} ({RELEASE_DATE})", style=TITLE), title_align="left",
                    border_style=BORDER, padding=(1, 2)))
    con.print(Text("Welcome to Talos! Type your message or /help for commands.", style=DIM))
    con.print()


def feed(con, icon: str, text: str, style: str = DIM) -> None:
    from rich.text import Text
    t = Text("  ┊ ", style=DIM)
    t.append(icon + " ", style=LABEL)
    t.append(text, style=style)
    con.print(t)


def request_line(r: dict) -> str:
    """One request from the API log, without its prompt: who, what, how it went."""
    where = "this PC" if r.get("local") else r.get("client", "?")
    ms = r.get("ms") or 0
    took = f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms}ms"
    parts = [time.strftime("%H:%M:%S", time.localtime(r["t"])), f"{r.get('app')} ({where})",
             f"{r['method']} {r['path']}" + (" stream" if r.get("stream") else ""), r.get("model") or "-",
             str(r.get("status") or "-")]
    if r.get("tokens") is not None or r.get("prompt_tokens") is not None:
        parts.append(f"{r.get('prompt_tokens') if r.get('prompt_tokens') is not None else '-'} -> "
                     f"{r.get('tokens') if r.get('tokens') is not None else '-'} tok")
    if r.get("tok_s"):
        parts.append(f"{r['tok_s']} tok/s")
    if r.get("ttft_ms") is not None:
        parts.append(f"first token {r['ttft_ms']}ms")
    parts.append(took)
    if (r.get("count") or 1) > 1:
        parts.append(f"x{r['count']}")
    line = " · ".join(parts)
    return line + (f"  ({r['error']})" if r.get("error") else "")


def show_update(con, st: dict) -> None:
    """One update status block: what you run, what's out, where it comes from."""
    from rich.text import Text
    chan = next((c for c in st.get("channels", []) if c["id"] == st.get("channel")), {})
    cur = st.get("current")
    lat = st.get("latest")
    t = Text("  ┊ ", style=DIM)
    if st.get("error"):
        t.append("✗ ", style=ERR)
        t.append(st["error"], style=TEXT)
    elif st.get("available") and lat:
        t.append("⇡ ", style=OK)
        t.append(f"Talos {lat['version']} is out", style=TITLE)
        t.append(f" (you have {cur})" + ("  · an older build: switching channel" if st.get("downgrade") else ""), style=DIM)
    elif lat:
        t.append("✓ ", style=OK)
        t.append(f"Talos {cur} is up to date", style=TEXT)
    else:
        t.append("· ", style=DIM)
        t.append(f"no {chan.get('label', '').lower()} release published yet · you have {cur}", style=TEXT)
    con.print(t)
    src = st.get("token_source_text")
    con.print(Text(f"  ┊   {chan.get('label', '?')} channel · github.com/{st.get('repo')}"
                   + (f" · using {src}" if src else ""), style=DIM))
    if st.get("available") and lat:
        when = (lat.get("published") or "")[:10]
        con.print(Text(f"  ┊   published {when} · {lat.get('url')}", style=DIM))
        notes = [ln for ln in (lat.get("notes") or "").splitlines() if ln.strip()][:6]
        for ln in notes:
            con.print(Text("  ┊     " + ln[:110], style=MUTED))


def update_cli(con, check_only: bool, chan: str | None) -> int:
    """talos-cli update: talks to a running Talos if there is one (it restarts itself), else updates from here."""
    from . import server, update
    port = int(config.get("port"))
    if server.running(port=port):
        if chan:  # a running Talos keeps its settings in memory: switch through it, not behind its back
            Client(port).call("POST", "/api/update", {"action": "channel", "channel": "" if chan == "auto" else chan})
        chat = Chat(con, Client(port))
        chat.update("" if check_only else "now")
        return 0
    if chan:
        config.update({"update_channel": "" if chan == "auto" else chan})
    try:
        st = update.check()
    except update.UpdateError:
        st = update.status()
    show_update(con, st)
    if check_only or not st.get("available"):
        return 0 if not st.get("error") else 1
    if not st.get("can_install"):
        feed(con, "ℹ", "this copy runs from source: git pull updates it", WARN)
        return 0
    from rich.live import Live
    from rich.text import Text
    rel = st["latest"]
    tok = update.token()[0] if update.CHANNELS[st["channel"]]["private"] else None
    box: dict = {}

    def work():
        try:
            box["setup"] = update.download(rel, tok)
        except update.UpdateError as e:
            box["error"] = str(e)
    th = threading.Thread(target=work, daemon=True)
    th.start()

    def view():
        pr = update.STATE.get("progress") or {}
        pct = pr.get("done", 0) / max(1, pr.get("total") or rel["asset"]["size"] or 1)
        return Text("  ┊ ⇣ ", style=LABEL) + _bar(pct, 30, ACCENT) + Text(
            f" {pct * 100:5.1f}%  {rel['asset']['name']}", style=TEXT)
    with Live(view(), console=con, refresh_per_second=4) as live:
        while th.is_alive():
            th.join(0.25)
            live.update(view())
    if box.get("error"):
        feed(con, "✗", box["error"], ERR)
        return 1
    update.install(box["setup"], relaunch=False)
    feed(con, "⇡", f"installing Talos {rel['version']} in the background; open Talos again in a minute", OK)
    return 0


def token_cli(con, clear: bool, stay: bool) -> int:
    """talos-cli token: save a GitHub token for the dev channel (typed hidden), switch to Dev and check."""
    import getpass
    from . import server, update
    if clear:
        tok = ""
    else:
        feed(con, "ℹ", "paste a GitHub token with access to Darker117/talos-dev (classic, repo scope). "
                       "It won't show as you paste; press Enter after.", DIM)
        try:
            tok = getpass.getpass("  ┊ token: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 1
        if not tok:
            feed(con, "✗", "nothing pasted: no change", ERR)
            return 1
    port = int(config.get("port"))
    if server.running(port=port):  # a running Talos keeps its settings in memory: go through it
        cl = Client(port)
        cl.call("POST", "/api/update", {"action": "token", "token": tok})
        st = cl.call("POST", "/api/update", {"action": "channel", "channel": "dev"}) if tok and not stay else \
            cl.call("GET", "/api/update")
    else:
        config.update({"github_token": tok, **({"update_channel": "dev"} if tok and not stay else {})})
        update.token(force=True)
        try:
            st = update.check()
        except update.UpdateError:
            st = update.status()
    feed(con, "✓", "token forgotten" if not tok else f"token saved (ends …{tok[-4:]})", OK)
    show_update(con, st)
    if tok and st.get("error"):
        return 1
    if st.get("available"):
        feed(con, "⇡", "get it with: talos-cli update", OK)
    return 0


def plan_text(con, p: dict) -> None:
    from rich.text import Text
    t = p["tiers"]
    e = p["estimate"]
    if p.get("verdict"):
        how = {"cache": "experts stream through a VRAM cache (Strata-style)", "static": "fixed expert split"}
        feed(con, "◆", f"{p['verdict']} · {how.get(p.get('strategy'), p.get('strategy', ''))}"
                       + (f" · MoE cache {gb(p['moe_cache_mib'] * 1024 ** 2)}" if p.get("moe_cache_mib") else ""), TITLE)
    feed(con, "⛭", f"mode {p['mode']} · ctx {p['ctx']} · KV {p['kv_type']} {gb(p['kv_bytes'])}")
    bar = Text("  ┊   ")
    total = max(1, t["vram"] + t["ram"] + t["ssd"])
    for k, col in (("vram", TITLE), ("ram", ACCENT), ("ssd", BORDER)):
        bar.append("█" * round(40 * t[k] / total), style=col)
    con.print(bar)
    feed(con, " ", f"VRAM {gb(t['vram'])} · RAM {gb(t['ram'])} · SSD {gb(t['ssd'])} · sparse {gb(t['sparse'])}")
    feed(con, "⚡", f"~{e['tok_s']} tok/s (range {e['tok_s_low']}–{e['tok_s_high']}, bottleneck {e['bottleneck']})", TITLE)
    for w in p.get("warnings", []):
        feed(con, "⚠", w, WARN)


SPIN = "◐◓◑◒"


def _bar(f: float, n: int, color: str) -> "Text":
    from rich.text import Text
    k = max(0, min(n, round(f * n)))
    return Text("█" * k, style=color) + Text("░" * (n - k), style=MUTED)


def load_view(eng: dict):
    """The load checklist: overall bar, then each step with a tick, a spinner and its own bar, or the fix Talos made."""
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text
    spin = SPIN[int(time.time() * 4) % 4]
    name = (eng.get("model") or {}).get("name", "model")
    started = eng.get("load_started") or time.time()
    pct = round(100 * (eng.get("progress") or 0))
    rows = []
    if eng["state"] == "ready":
        t = Text("✓ ", style=OK) + Text(name, style=TITLE) + Text(f" is ready · loaded in "
                                                                     f"{(eng.get('loaded_at') or time.time()) - started:.0f}s · type a message", style=DIM)
    elif eng["state"] == "error":
        t = Text("✗ ", style=ERR) + Text(f"Couldn't load {name}", style=TITLE)
    else:
        t = Text(f"{spin} ", style=ACCENT) + Text(f"Loading {name}", style=TITLE) + Text(f"  {pct}% · {time.time() - started:.0f}s", style=DIM)
    rows.append(t)
    if eng["state"] == "loading":
        rows.append(_bar(eng.get("progress") or 0, 44, ACCENT) + Text(f" {pct}%", style=TITLE))
    for st in eng.get("steps") or []:
        if st.get("kind") == "fix":
            line = Text("⚕ ", style=WARN) + Text("Fixed: " + st["label"], style=WARN)
        else:
            icon, col = {"done": ("✓", OK), "active": (spin, ACCENT), "error": ("✗", ERR)}.get(st["state"], ("○", MUTED))
            line = Text(f"{icon} ", style=col) + Text(st["label"], style=TEXT if st["state"] != "pending" else MUTED)
            if st["state"] == "active" and st.get("progress") is not None:
                line += Text(" ") + _bar(st["progress"], 18, LABEL) + Text(f" {round(st['progress'] * 100)}%", style=DIM)
        if st.get("detail"):
            line += Text(f" · {st['detail']}", style=DIM)
        rows.append(line)
    if eng["state"] == "error" and eng.get("error"):
        rows.append(Text(eng["error"].splitlines()[0], style=ERR))
    return Panel(Group(*rows), border_style=BORDER, padding=(0, 1), expand=False)


def models_list(con, ms: list) -> None:
    """Every model Talos can run, with where it lives (Talos, LM Studio, Ollama, ...)."""
    other = [m for m in ms if m.get("external") and m.get("source") not in (None, "added")]
    for m in ms:
        state = "" if m["complete"] else f" [{DIM}](downloading)[/]" if m.get("downloading") else f" [{WARN}](parts missing)[/]"
        src = m.get("source", "talos")
        tag = "" if src == "talos" else f" [{ACCENT}]{src}[/]"
        if m.get("engine") == "vllm":
            tag += f" [{ACCENT}]vLLM[/]"
        con.print(f"  [{TITLE}]{m['name']}[/]{tag} [{DIM}]{m['quant']} · {m['size'] / 1e9:.1f} GB[/]{state}")
    if other:
        apps = sorted({m["source"] for m in other})
        con.print(f"  [{DIM}]{len(other)} found in {', '.join(apps)}: they run where they are, nothing is copied[/]")
    if not ms:
        con.print(f"  [{DIM}]no models yet · /open a .gguf you have · /get <Hugging Face link or name> · /models featured[/]")
    else:
        con.print(f"  [{DIM}]/load <name> · /info <name> · /open another .gguf[/]")


def guide(con) -> None:
    from rich.panel import Panel
    from rich.text import Text
    t = Text()
    steps = [
        ("Get a model.", "Paste a Hugging Face link or a model name at the ❯\n"
                         "     prompt and press Enter. To start small, type:\n"
                         "     /get bartowski/granite-3.1-1b-a400m-instruct-GGUF\n"
                         "     Talos picks the version that fits your PC."),
        ("Wait for it.", "A progress bar shows the download. The model loads\n"
                         "     by itself when it finishes, step by step."),
        ("Chat.", "Type a message and press Enter."),
        ("Something wrong?", "Type /doctor. Talos checks the engine, GPU,\n"
                             "     disk, downloads and model, and fixes what it can."),
    ]
    for i, (head, body) in enumerate(steps, 1):
        t.append(f" {i}  ", style=ACCENT)
        t.append(head + " ", style=TITLE)
        t.append(body + "\n\n", style=TEXT)
    t.append(" Have .gguf files? LM Studio, Ollama and Downloads ones are\n listed already (/models). Any other: /open or paste its path.\n Other apps: /server · every command: /help", style=DIM)
    con.print(Panel(t, title=f"[{TITLE}]Talos in 4 steps[/]", border_style=BORDER, padding=(1, 2), expand=False))


# =========================================================================== interactive

class Chat:
    def __init__(self, con, cl: Client):
        self.con, self.cl = con, cl
        self.messages: list[dict] = []
        self.system = config.get("system_prompt") or ""
        self.last_status: dict = {}

    def toolbar(self):
        from prompt_toolkit.formatted_text import HTML
        st = self.last_status
        eng = st.get("engine") or {}
        name = (eng.get("model") or {}).get("name") or "no model"
        parts = [f'<b><style fg="{TITLE}">◆ {name[:28]}</style></b>']
        plan = eng.get("plan") or {}
        if eng.get("state") == "ready":
            ctx = plan.get("ctx") or config.get("ctx")
            used = (eng.get("stats") or {}).get("ctx_used") or 0
            pct = 100 * used / max(1, ctx)
            col = "#5eead4" if pct < 50 else TITLE if pct < 80 else "#f9a8d4" if pct < 95 else "#fb7185"
            f = round(pct / 10)
            parts.append(f"{used / 1000:.1f}K/{ctx // 1000}K")
            parts.append(f'<style fg="{col}">[{"█" * f}{"░" * (10 - f)}] {pct:.0f}%</style>')
            tok = (eng.get("stats") or {}).get("tok_s")
            if tok:
                parts.append(f'<style fg="{TITLE}">{tok}</style> tok/s')
        elif eng.get("state"):
            parts.append(f'<style fg="{TITLE}">{eng.get("phase") or eng.get("state")}</style>')
        t = plan.get("tiers")
        if t:
            parts.append(f"VRAM {gb(t['vram'])} RAM {gb(t['ram'])} SSD {gb(t['ssd'] + t['sparse'])}")
        ac = st.get("api_clients") or {}
        if ac.get("apps"):
            busy = f" · {ac['active']} working" if ac.get("active") else ""
            parts.append(f'<style fg="{ACCENT}">⇄ {ac["apps"]} app{"s" if ac["apps"] > 1 else ""}{busy}</style>')
        be = st.get("backend") or {}
        parts.append(f'<style fg="#5d5896">{"vLLM" if eng.get("kind") == "vllm" else "llama.cpp·" + be.get("variant", "?")}</style>')
        return HTML(f'<style bg="#120f2e" fg="#b9b5e0"> {" │ ".join(parts)} </style>')

    def _refresh(self) -> None:
        while True:
            try:
                self.last_status = self.cl.call("GET", "/api/status", timeout=5)
            except Exception:
                pass
            time.sleep(1)

    def run(self) -> None:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.styles import Style
        from . import paths
        banner(self.con, self.cl, animate=True)
        self._ev_since = time.time()
        threading.Thread(target=self._refresh, daemon=True).start()
        style = Style.from_dict({"prompt": f"bold {ACCENT}", "bottom-toolbar": "noreverse",
                                 "completion-menu.completion.current": "bg:#2b2560 #c4b5fd"})
        sess = PromptSession(history=FileHistory(str(paths.app_dir() / "cli_history")),
                             completer=WordCompleter(SLASH, sentence=True), style=style,
                             bottom_toolbar=self.toolbar, refresh_interval=1.0)
        while True:
            try:
                self._show_connects()
                self.con.print(f"[{BORDER}]" + "─" * min(self.con.width, 120) + "[/]")
                line = sess.prompt([("class:prompt", "❯ ")]).strip()
            except (EOFError, KeyboardInterrupt):
                self.con.print(f"[{DIM}]Goodbye! ◆[/]")
                return
            if not line:
                continue
            if not line.startswith("/") and self.maybe_get(line):
                continue
            if line.startswith("/"):
                if self.command(line) == "quit":
                    self.con.print(f"[{DIM}]Goodbye! ◆[/]")
                    return
                continue
            self.messages.append(self.user_message(line))
            self.generate()

    def generate(self) -> None:
        from rich.live import Live
        from rich.markdown import Markdown
        from rich.panel import Panel
        from rich.text import Text
        st = self.cl.call("GET", "/api/status")
        if st["engine"]["state"] != "ready":
            feed(self.con, "⚠", "no model ready · /load <model> or /models", WARN)
            self.messages.pop()
            return
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + self.messages
        acc = {"r": "", "c": ""}
        t0 = time.time()
        face, verb = random.choice(FACES), random.choice(VERBS)
        name = st["engine"]["model"]["name"]

        def render():
            if not acc["c"] and not acc["r"]:
                return Text(f"  ◐ {face} {verb}... ({time.time() - t0:.1f}s)", style=LABEL)
            body: Any = Markdown(acc["c"]) if acc["c"] else Text("")
            if acc["r"] and not acc["c"]:
                body = Text("∴ thinking… " + acc["r"][-400:].replace("\n", " "), style="italic #7d79ad")
            return Panel(body, title=Text(f" ◆ Talos · {name} ", style=TITLE), title_align="left",
                         border_style=TITLE, padding=(0, 1))

        final: dict = {}
        try:
            with Live(render(), console=self.con, refresh_per_second=10, transient=False) as live:
                def on_delta(r: str, c: str) -> None:
                    acc["r"] += r
                    acc["c"] += c
                    live.update(render())
                stop = threading.Event()

                def ticker():
                    while not stop.is_set():
                        live.update(render())
                        time.sleep(0.12)
                tk = threading.Thread(target=ticker, daemon=True)
                tk.start()
                try:
                    final = self.cl.stream_chat(msgs, on_delta)
                finally:
                    stop.set()
                    live.update(render())
        except KeyboardInterrupt:
            feed(self.con, "■", "stopped")
        except Exception as e:
            feed(self.con, "✗", str(e), ERR)
            self.messages.pop()
            return
        if acc["r"]:
            feed(self.con, "∴", f"thought {len(acc['r'].split())} words")
        tm = final.get("timings") or {}
        u = final.get("usage") or {}
        info = []
        if tm.get("predicted_per_second"):
            info.append(f"{tm['predicted_per_second']:.1f} tok/s")
        if u.get("completion_tokens"):
            info.append(f"{u['completion_tokens']} tokens")
        info.append(f"{time.time() - t0:.1f}s")
        self.con.print(Text("  " + " · ".join(info), style=MUTED))
        self.messages.append({"role": "assistant", "content": acc["c"]})

    # ------------------------------------------------------------------ commands
    def command(self, line: str) -> str | None:
        con, cl = self.con, self.cl
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        try:
            if cmd in ("/quit", "/exit", "/q"):
                return "quit"
            if cmd == "/help":
                from rich.table import Table
                from rich.text import Text
                t = Table(show_header=False, box=None, padding=(0, 2))
                for c, d in [("/get <link | name | file.gguf>", "get a model in one step: download, pick the right size, load"),
                             ("/open [file.gguf]", "run a .gguf on this PC (no path: Windows' Open window)"),
                             ("/info [model]", "what's inside a GGUF: architecture, experts, quant mix"),
                             ("/rescan", "look again for GGUFs from LM Studio, Ollama, Downloads…"),
                             ("/image <file> [question]", "show an image to a vision model (sends now with a question)"),
                             ("/doctor", "check everything and fix what Talos can"), ("/guide", "the 4-step setup guide"),
                             ("/update [now|main|dev]", "check for a new Talos, install it, or switch channel"),
                             ("/token [clear]", "add a GitHub token for the dev channel (typed hidden)"),
                             ("/models [featured]", "installed / curated MoE models"), ("/abliterated", "abliterated (uncensored) builds"), ("/search <q>", "search Hugging Face"),
                             ("/download <repo> <quant>", "download a model"), ("/load <model>", "load with llama.cpp"),
                             ("/serve <repo>", "serve with vLLM (multi-user)"), ("/unload", "stop the model"),
                             ("/plan <model>", "memory plan"), ("/status", "engine status"), ("/gpu", "GPU vendor check"),
                             ("/backend [install <variant>]", "llama.cpp builds"), ("/downloads", "download queue"),
                             ("/users <n>", "concurrent users"), ("/ctx <n>", "context length"), ("/new", "new chat"),
                             ("/system <prompt>", "system prompt"), ("/retry", "regenerate"), ("/undo", "drop last turn"),
                             ("/server [start|stop|lan|key|cors|jit|port]", "local API server for other apps"),
                             ("/server log", "apps using the API and their requests (never the prompts)"),
                             ("/clear", "clear screen"), ("/quit", "exit")]:
                    t.add_row(Text(c, style=TITLE), Text(d, style=DIM))
                con.print(f"[{ACCENT}](•̀ᴗ•́)و Available Commands[/]")
                con.print(t)
            elif cmd == "/models":
                if arg.startswith("feat"):
                    for m in cl.call("GET", "/api/catalog")["models"]:
                        new = f" [{TITLE}]NEW[/]" if m.get("new") else ""
                        con.print(f"  [{TITLE}]{m['name']}[/]{new} [{DIM}]{m['repo']} · {m.get('params', '?')}B[/]")
                    con.print(f"  [{DIM}]download: /download <repo> <quant>  (e.g. /download unsloth/DeepSeek-V4.1-Flash-1214-GGUF UD-IQ1_S)[/]")
                else:
                    models_list(con, cl.call("GET", "/api/models")["models"])
            elif cmd in ("/abliterated", "/uncensored"):
                d = cl.call("GET", "/api/abliterated")
                con.print(f"[{ACCENT}]Abliterated builds of the featured models[/] [{DIM}](community fine-tunes with refusals removed)[/]")
                for m in d["curated"]:
                    con.print(f"  [{TITLE}]{m['repo']}[/] [{DIM}]· {m['of']}[/]")
                con.print(f"[{ACCENT}]Newest on Hugging Face[/]")
                for m in [x for x in d["live"] if x["moe"]][:12]:
                    new = f" [{TITLE}]NEW[/]" if m.get("new") else ""
                    of = f" · {m['of']}" if m.get("of") else ""
                    con.print(f"  [{TITLE}]{m['id']}[/]{new} [{DIM}]{m['downloads']:,} dl{of}[/]")
                con.print(f"  [{DIM}]download: /download <repo>  to see its quants[/]")
            elif cmd == "/search":
                for r in cl.call("GET", "/api/search?q=" + arg.replace(" ", "+"))["results"][:20]:
                    moe = f" [{BORDER}]MoE[/]" if r["moe"] else ""
                    con.print(f"  [{TITLE}]{r['id']}[/]{moe} [{DIM}]{r['downloads']:,} dl[/]")
            elif cmd == "/download":
                parts = arg.split()
                if len(parts) == 1:
                    d = cl.call("GET", "/api/repo?id=" + parts[0])
                    for v in d["variants"]:
                        con.print(f"  [{TITLE}]{v['label']:14}[/] {v['size'] / 1e9:7.1f} GB  [{DIM}]{v['fit']['label']}[/]")
                    con.print(f"  [{DIM}]then: /download {parts[0]} <quant>[/]")
                else:
                    j = cl.call("POST", "/api/download", {"repo": parts[0], "variant": parts[1]})
                    feed(con, "⇣", f"queued {j['repo']} {j['label']} ({j['total'] / 1e9:.1f} GB) · /downloads to watch")
            elif cmd == "/downloads":
                for j in cl.call("GET", "/api/downloads")["downloads"]:
                    pct = 100 * j["done"] / max(1, j["total"])
                    f = round(pct / 4)
                    con.print(f"  [{TITLE}]{'█' * f}{'░' * (25 - f)}[/] {pct:5.1f}% {j['repo']} {j['label']} [{DIM}]{_dl_status(j)}[/]")
            elif cmd == "/load":
                cl.call("POST", "/api/load", {"model": arg, "engine": "llamacpp"})
                self.wait_ready()
            elif cmd in ("/open", "/browse") and not arg:
                feed(con, "┊", "pick a .gguf file in the Open window…")
                path = cl.call("POST", "/api/models/pick", {}).get("path")
                if path:
                    self.get(path)
                else:
                    feed(con, "┊", "no file picked")
            elif cmd in ("/info", "/gguf"):
                self.info(arg)
            elif cmd in ("/image", "/img"):
                self.image(arg)
            elif cmd == "/rescan":
                ms = cl.call("POST", "/api/models/rescan", {"unhide": arg == "all"})["models"]
                models_list(con, ms)
            elif cmd in ("/get", "/pull", "/open", "/add"):
                if not arg:
                    feed(con, "?", "paste a Hugging Face link, a model name, or a .gguf path: /get <it>")
                else:
                    self.get(arg)
            elif cmd in ("/doctor", "/fix"):
                self.doctor(arg != "check")
            elif cmd in ("/guide", "/setup", "/start"):
                guide(con)
            elif cmd in ("/update", "/upgrade"):
                if self.update(arg) == "quit":
                    return "quit"
            elif cmd == "/token":
                token_cli(con, arg == "clear", False)
            elif cmd == "/serve":
                cl.call("POST", "/api/load", {"model": arg, "engine": "vllm"})
                self.wait_ready()
            elif cmd in ("/server", "/api"):
                self.server_cmd(arg)
            elif cmd == "/unload":
                cl.call("POST", "/api/unload", {})
                feed(con, "■", "unloaded")
            elif cmd == "/plan":
                body = {"model": arg} if " " not in arg else {"repo": arg.split()[0], "variant": arg.split()[1]}
                d = cl.call("POST", "/api/plan", body, timeout=600)
                plan_text(con, d["plan"])
            elif cmd == "/status":
                eng = cl.call("GET", "/api/status")["engine"]
                feed(con, "◆", f"{eng['state']} {eng.get('phase', '')} {(eng.get('model') or {}).get('name', '')}")
                if eng.get("plan"):
                    plan_text(con, eng["plan"])
                if eng.get("error"):
                    feed(con, "✗", eng["error"], ERR)
            elif cmd == "/gpu":
                hw = cl.call("GET", "/api/hardware")
                for g in hw["report"]:
                    con.print(f"  [{TITLE}]{g['vendor'].upper():7}[/] {g['name']} · {g['vram_gb']} GB"
                              f"{' (integrated)' if g.get('integrated') else ''}")
                    con.print(f"          [{DIM}]llama.cpp: {g['llamacpp']} · vLLM: {g['vllm']}[/]")
            elif cmd == "/backend":
                parts = arg.split()
                if parts[:1] == ["install"]:
                    st = cl.call("GET", "/api/backend")["install"]
                    if not st.get("active"):
                        st = cl.call("POST", "/api/backend/install", {"variant": parts[1] if len(parts) > 1 else None})
                    self.wait_backend(st)
                else:
                    b = cl.call("GET", "/api/backend?check=1")
                    a = b.get("active")
                    feed(con, "◆", f"active: {a['variant']} {a.get('version', '')}" if a else "none installed")
                    feed(con, " ", f"recommended for this GPU: {b['recommended']} · variants: {', '.join(b['variants'])}")
                    u = b.get("update") or {}
                    if u.get("update"):
                        feed(con, "⇡", f"update available: {u['latest']} · /backend install", TITLE)
            elif cmd in ("/top", "/monitor"):
                from .clitools import top
                top(con, cl)
            elif cmd == "/users" and not arg:
                from .clitools import users_cli
                users_cli(con, cl, "list", [])
            elif cmd == "/users":
                config.update({"users": max(1, int(arg or 1))})
                feed(con, "◆", f"{arg} concurrent users on next load")
            elif cmd == "/ctx":
                config.update({"ctx": int(arg)})
                feed(con, "◆", f"context {arg} on next load")
            elif cmd == "/new":
                self.messages = []
                feed(con, "◆", "new chat")
            elif cmd == "/system":
                self.system = arg
                feed(con, "◆", "system prompt set")
            elif cmd == "/retry":
                if self.messages and self.messages[-1]["role"] == "assistant":
                    self.messages.pop()
                    self.generate()
            elif cmd == "/undo":
                while self.messages and self.messages[-1]["role"] == "assistant":
                    self.messages.pop()
                if self.messages:
                    self.messages.pop()
                feed(con, "◆", "removed last exchange")
            elif cmd == "/clear":
                con.clear()
                banner(con, cl)
            else:
                feed(con, "?", f"unknown command {cmd} · /help")
        except Exception as e:
            feed(con, "✗", str(e), ERR)
        return None

    def server_cmd(self, arg: str) -> None:
        """/server                 status, URLs and model ids
           /server start | stop
           /server log             connected apps and their requests (never the prompts)
           /server lan on|off · key on|off|new · cors on|off · jit on|off · port <n>"""
        con, cl = self.con, self.cl
        words = arg.split()
        if words[:1] in (["log"], ["apps"], ["requests"]):
            return self.server_log()
        flags = {"lan": "server_lan", "key": "server_auth", "auth": "server_auth", "cors": "server_cors", "jit": "server_jit"}
        body: dict = {}
        if words[:1] in (["start"], ["stop"], ["restart"]):
            body["action"] = words[0]
        elif len(words) == 2 and words[0] == "key" and words[1] == "new":
            body["action"] = "new_key"
        elif len(words) == 2 and words[0] in flags and words[1] in ("on", "off"):
            body["settings"] = {flags[words[0]]: words[1] == "on"}
        elif len(words) == 2 and words[0] == "port":
            body["settings"] = {"server_port": words[1]}
        elif words:
            feed(con, "?", "usage: /server [start|stop|log] · lan on|off · key on|off|new · cors on|off · jit on|off · port <n>")
            return
        s = cl.call("POST", "/api/server", body) if body else cl.call("GET", "/api/server")
        cfg = s["settings"]
        if s["running"]:
            feed(con, "●", f"local server running at {s['url']}", OK)
            for u in s["lan_urls"]:
                feed(con, "●", f"on your network at {u}", OK)
        else:
            feed(con, "○", "local server stopped · /server start", WARN)
        if s.get("error"):
            feed(con, "!", s["error"], WARN)
        onoff = lambda v: "on" if v else "off"
        feed(con, "◆", f"network {onoff(cfg['server_lan'])} · api key {onoff(cfg['server_auth'])} · cors {onoff(cfg['server_cors'])}"
                       f" · jit {onoff(cfg['server_jit'])} · port {cfg['server_port']}")
        if cfg["server_auth"]:
            feed(con, "◆", f"key: {cfg['server_key']}", TITLE)
        if s["running"] and cfg["server_lan"] and not cfg["server_auth"]:
            feed(con, "!", "anyone on your network can use it · /server key on", WARN)
        for m in s["models"][:8]:
            feed(con, "·", f"{m['id']}" + ("  (loaded)" if m["loaded"] else ""), TEXT if m["loaded"] else DIM)
        if s["running"]:
            mid = (s["models"][0]["id"] if s["models"] else "your-model")
            feed(con, "›", f'any OpenAI client: base_url="{s["url"]}", model="{mid}"', ACCENT)

    def server_log(self, n: int = 15) -> None:
        con = self.con
        s = self.cl.call("GET", f"/api/server?n={n}")
        apps = s.get("clients") or []
        if not apps:
            feed(con, "⇄", "no app has used the API yet · /server shows the URL to give them", DIM)
        for c in apps[:10]:
            where = "this PC" if c.get("local") else c.get("client")
            ago = int(time.time() - c["last"])
            when = "working now" if c.get("active") else ("just now" if ago < 60 else f"{ago // 60} min ago")
            feed(con, "⇄", f"{c['app']} from {where} via {', '.join(c['via'])} · {c['requests']} requests · "
                           f"{c['tokens']:,} tokens out · last {when}", OK if c.get("active") else TEXT)
        reqs = s.get("requests") or []
        if reqs:
            t = s["totals"]
            feed(con, "◆", f"last {len(reqs)} of {t['requests']} requests · {t.get('prompt_tokens', 0):,} tokens in · "
                           f"{t['tokens']:,} out" + (f" · {t['errors']} failed" if t.get("errors") else ""), TITLE)
            for r in reversed(reqs):
                feed(con, "·", request_line(r), ERR if (r.get("status") or 0) >= 400 else DIM)
            feed(con, "›", f"never the prompts or answers · full log: {s.get('log_file')}", DIM)

    def _show_connects(self) -> None:
        """Apps that connected since the last prompt (the window shows these live)."""
        evs = ((self.last_status or {}).get("engine") or {}).get("events") or []
        for ev in evs:
            if ev.get("kind") == "connect" and ev["t"] > self._ev_since:
                feed(self.con, "⇄", ev["text"], ACCENT)
                self._ev_since = ev["t"]

    def wait_ready(self) -> None:
        """Show the load as a live checklist with progress bars until the model is ready or fails."""
        from rich.live import Live
        eng = self.cl.call("GET", "/api/status")["engine"]
        if eng.get("kind") == "vllm" or not eng.get("steps"):
            return self._wait_plain()
        try:
            with Live(load_view(eng), console=self.con, refresh_per_second=8, transient=False) as live:
                while True:
                    eng = self.cl.call("GET", "/api/status")["engine"]
                    live.update(load_view(eng))
                    if eng["state"] != "loading":
                        break
                    for _ in range(4):
                        time.sleep(0.12)
                        live.update(load_view(eng))
        except KeyboardInterrupt:
            feed(self.con, "■", "stopped watching · the model keeps loading in the background")
            return
        if eng["state"] == "ready" and eng.get("plan"):
            plan_text(self.con, eng["plan"])
        elif eng["state"] == "error":
            feed(self.con, "›", "/doctor checks everything and fixes what it can", ACCENT)

    def _wait_plain(self) -> None:
        last = ""
        try:
            while True:
                eng = self.cl.call("GET", "/api/status")["engine"]
                for ev in eng.get("events", [])[-3:]:
                    if ev["text"] != last and time.time() - ev["t"] < 60:
                        feed(self.con, "⛭", ev["text"])
                        last = ev["text"]
                if eng["state"] == "ready":
                    feed(self.con, "✓", f"{eng['model']['name']} ready", OK)
                    return
                if eng["state"] in ("error", "idle"):
                    feed(self.con, "✗", eng.get("error") or "load failed", ERR)
                    return
                self.con.print(f"\r  ┊ ◐ {eng.get('phase', 'loading')}…            ", end="", style=LABEL)
                time.sleep(0.5)
        except KeyboardInterrupt:
            self.con.print()

    # ------------------------------------------------------------------ one-step get, doctor
    def update(self, arg: str) -> str | None:
        """/update: check · /update now: install · /update main|dev: switch channel and check."""
        con, cl = self.con, self.cl
        arg = arg.strip().lower()
        if arg in ("main", "dev", "auto"):
            st = cl.call("POST", "/api/update", {"action": "channel", "channel": "" if arg == "auto" else arg})
        else:
            st = cl.call("POST", "/api/update", {"action": "check"})
        show_update(con, st)
        if arg not in ("now", "install", "yes") or not st.get("available"):
            if st.get("available"):
                feed(con, "⇡", "/update now installs it (Talos restarts on the new version)", DIM)
            return None
        if not st.get("can_install"):
            feed(con, "ℹ", "this copy runs from source: git pull updates it", WARN)
            return None
        st = cl.call("POST", "/api/update", {"action": "install"})
        from rich.live import Live
        from rich.text import Text

        def view(st):
            pr = st.get("progress") or {}
            if st["state"] == "downloading" and pr.get("total"):
                pct = pr["done"] / max(1, pr["total"])
                return Text("  ┊ ⇣ ", style=LABEL) + _bar(pct, 30, ACCENT) + Text(
                    f" {pct * 100:5.1f}%  {pr['done'] / 1e6:.0f}/{pr['total'] / 1e6:.0f} MB", style=TEXT)
            return Text(f"  ┊ ⇡ {st['state']}…", style=LABEL)
        with Live(view(st), console=con, refresh_per_second=4) as live:
            while st["state"] in ("checking", "downloading"):
                time.sleep(0.4)
                try:
                    st = cl.call("GET", "/api/update")
                except (OSError, RuntimeError, ValueError):
                    break
                live.update(view(st))
        if st.get("error"):
            feed(con, "✗", st["error"], ERR)
            return None
        ver = (st.get("latest") or {}).get("version", "")
        if getattr(cl, "local", False):
            feed(con, "⇡", f"installing Talos {ver}: this terminal closes now; open Talos again in a minute", OK)
            from .runtime import ENGINE
            ENGINE.unload()
            os._exit(0)
        feed(con, "⇡", f"installing Talos {ver}: the Talos window closes and reopens on the new version", OK)
        return "quit"

    def user_message(self, text: str) -> dict:
        """A user turn: plain text, or OpenAI-style parts when images are attached."""
        imgs, self.images = getattr(self, "images", []), []
        if not imgs:
            return {"role": "user", "content": text}
        return {"role": "user", "content": [{"type": "text", "text": text}] +
                [{"type": "image_url", "image_url": {"url": u}} for u in imgs]}

    def image(self, arg: str) -> None:
        """/image <file> [question]: attach an image; with a question, ask right away."""
        import base64
        import mimetypes
        import shlex
        con = self.con
        try:
            parts = shlex.split(arg, posix=False)
        except ValueError:
            parts = arg.split()
        if not parts:
            feed(con, "?", "/image C:\\path\\photo.png [question]  (attaches it to your next message)")
            return
        path = Path(parts[0].strip('"')).expanduser()
        if not path.is_file():
            feed(con, "✗", f"no image at {path}", ERR)
            return
        mime = mimetypes.guess_type(path.name)[0] or ""
        if not mime.startswith("image/"):
            feed(con, "✗", f"{path.name} isn't an image (png, jpg, webp, gif, bmp)", ERR)
            return
        if path.stat().st_size > 20 * 2**20:
            feed(con, "✗", f"{path.name} is over 20 MB: save a smaller copy first", ERR)
            return
        eng = self.cl.call("GET", "/api/status")["engine"]
        if eng.get("state") == "ready" and not eng.get("vision"):
            hint = ("it has a vision projector: reload it (/load) to turn images on" if eng.get("mmproj")
                    else "it has no vision projector (mmproj); models tagged vision in /models can see images")
            feed(con, "⚠", f"the loaded model can't see images: {hint}", WARN)
            return
        url = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()
        self.images = getattr(self, "images", []) + [url]
        question = arg[len(parts[0]):].strip()
        if question:
            self.messages.append(self.user_message(question))
            self.generate()
        else:
            feed(con, "◉", f"attached {path.name} ({len(self.images)} image(s)) · it goes with your next message")

    def info(self, arg: str) -> None:
        """What is inside a GGUF, read from its header."""
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        con, cl = self.con, self.cl
        mid = arg or ((cl.call("GET", "/api/status")["engine"].get("model") or {}).get("id") or "")
        if not mid:
            feed(con, "?", "load a model first, or name one: /info <model>  (/models lists them)")
            return
        try:
            d = cl.call("GET", "/api/models/info?id=" + urllib.parse.quote(mid))
        except Exception as e:  # noqa: BLE001
            feed(con, "✗", str(e), ERR)
            return
        m, i = d["model"], d["info"]
        fp = lambda n: f"{n / 1e9:.1f}B" if n and n >= 1e9 else f"{(n or 0) / 1e6:.0f}M"  # noqa: E731
        exp = (f"{i['experts']} experts, {i['experts_used']} used per token · ~{fp(i.get('active_params'))} active"
               if i.get("experts") else "dense (no experts)")
        t = Table(show_header=False, box=None, padding=(0, 2))
        rows = [("file", m["path"]), ("from", m.get("source", "talos")),
                ("format", f"GGUF v{i.get('gguf_version')} · {i['files']} file(s) · {m['size'] / 1e9:.1f} GB"),
                ("model", f"{i['name']}" + (f" · {i['size_label']}" if i.get("size_label") else "")),
                ("arch", i["arch"]), ("params", f"{fp(i.get('params'))} · {exp}"),
                ("quant", f"{i.get('quant') or m['quant']} · {i.get('bpw')} bits per weight"),
                ("layers", str(i["layers"])), ("context", f"{i['ctx_train']:,} tokens trained"),
                ("template", "built in" if i.get("chat_template") else "none (llama.cpp falls back to ChatML)"),
                ("vision", f"yes · {Path(m['mmproj']).name} (/image <file>)" if m.get("mmproj") else "no (text only)"),
                ("weights", " · ".join(f"{x['type']} {x['share'] * 100:.0f}%" for x in i.get("mix", [])[:4]))]
        for k, v in rows:
            t.add_row(Text(k, style=DIM), Text(str(v), style=TEXT))
        con.print(Panel(t, title=Text(f" {m['name']} ", style=f"bold {TITLE}"), border_style=BORDER, expand=False))

    def maybe_get(self, line: str) -> bool:
        """A pasted Hugging Face link, owner/repo or .gguf path gets the model instead of chatting."""
        from . import getter
        if not getter.looks_like_ref(line):
            return False
        p = getter.parse(line)
        if p["kind"] == "repo" and not (getter.HF_URL.match(line.strip()) or p.get("quant") or "gguf" in line.lower()):
            try:  # a bare owner/name: only if it exists on Hugging Face, else it's a chat message
                self.cl.call("POST", "/api/get", {"q": line, "dry": True})
            except Exception:
                return False
        self.get(line)
        return True

    def get(self, text: str) -> None:
        con = self.con
        feed(con, "⇣", f"looking up {text}…")
        try:
            r = self.cl.call("POST", "/api/get", {"q": text})
        except Exception as e:
            feed(con, "✗", str(e), ERR)
            return
        if r.get("note"):
            feed(con, "·", r["note"])
        if r["action"] == "load":
            feed(con, "✓", f"{(r.get('model') or {}).get('name') or r['variant']} is on this PC already: loading it", OK)
        else:
            feed(con, "⇣", f"{r['repo']} · {r['variant']} · {r['size'] / 1e9:.1f} GB · {r['fit']['label']}", TITLE)
            feed(con, "·", f"Talos picked {r['reason']}. It loads by itself when the download finishes.")
            if len(r.get("results") or []) > 1:
                feed(con, "·", "other matches: " + ", ".join(x["id"] for x in r["results"][1:5]))
            if not _watch_downloads(con, self.cl, r["repo"], r["variant"]):
                return
            time.sleep(1.2)  # the server starts the load when the download completes
        self.wait_ready()

    def wait_backend(self, st: dict | None = None) -> None:
        """Show a llama.cpp download until it finishes (the CLI may be the process doing it)."""
        con, cl = self.con, self.cl
        st = st or cl.call("GET", "/api/backend")["install"]
        if not st.get("active"):
            return
        while st.get("active"):
            con.print(f"\r  ┊ {st['phase']} {100 * st['done'] / max(1, st['total']):.0f}%   ", end="")
            time.sleep(0.5)
            st = cl.call("GET", "/api/backend")["install"]
        con.print()
        feed(con, "✓" if not st.get("error") else "✗", st.get("error") or f"llama.cpp {st.get('variant') or ''} is ready",
             OK if not st.get("error") else ERR)

    def doctor(self, fix: bool = True) -> None:
        con = self.con
        feed(con, "⚕", "checking everything and fixing what Talos can…" if fix else "checking everything…", LABEL)
        try:
            r = self.cl.call("POST" if fix else "GET", "/api/doctor", {} if fix else None)
        except Exception as e:
            feed(con, "✗", str(e), ERR)
            return
        for c in r["checks"]:
            icon, style = ("✓", OK) if c["ok"] else ("⚕", WARN) if c["fixed"] else ("✗", ERR)
            feed(con, icon, f"{c['name']}: {c['detail']}" + (f" → {c['fixed']}" if c["fixed"] else ""), style)
        bad = sum(1 for c in r["checks"] if not c["ok"] and not c["fixed"])
        feed(con, "✓" if not bad else "!", "all good" if not bad else f"{bad} thing(s) need you: see the ✗ lines", OK if not bad else WARN)
        if getattr(self.cl, "local", False):
            self.wait_backend()   # this process runs the server: leaving now would stop the download


# =========================================================================== entry

def main(argv: list[str] | None = None) -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
            os.system("")  # enable ANSI on old consoles
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="talos-cli", description="Talos: run giant MoE models on the hardware you have.")
    from .update import build_info
    _b = build_info()
    ap.add_argument("--version", action="version",
                    version=f"talos {_b['version']} ({_b['channel']} channel)" + (f" · {_b['commit'][:7]}" if _b.get("commit") else ""))
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="run the API server (OpenAI-compatible /v1)")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--model", default=None, help="load this model at start")
    s.add_argument("--engine", choices=["llamacpp", "vllm"], default=None)
    sub.add_parser("desktop", help="open the desktop window")
    sub.add_parser("list", help="every model Talos can run, including GGUFs found in LM Studio, Ollama, Downloads...")
    s = sub.add_parser("search", help="search Hugging Face")
    s.add_argument("query", nargs="*")
    s = sub.add_parser("pull", help="download a model")
    s.add_argument("repo")
    s.add_argument("quant", nargs="?")
    s = sub.add_parser("plan", help="memory plan for a model")
    s.add_argument("target", nargs="+")
    s = sub.add_parser("run", help="load a model and chat: an installed name, a .gguf path or a Hugging Face link")
    s.add_argument("model")
    s = sub.add_parser("info", help="what's inside a GGUF: architecture, experts, quant mix")
    s.add_argument("model", nargs="?", default="")
    sub.add_parser("gpu", help="GPU vendor check")
    s = sub.add_parser("get", help="get a model in one step: a Hugging Face link, a name, or a .gguf path")
    s.add_argument("ref", nargs="+")
    sub.add_parser("doctor", help="check everything and fix what Talos can")
    sub.add_parser("guide", help="the 4-step setup guide")
    sub.add_parser("requests", help="apps using the API, and their request log (never the prompts)")
    s = sub.add_parser("update", help="get the newest Talos from the main (public) or dev (private) channel")
    s.add_argument("--check", action="store_true", help="only say whether there is one")
    s.add_argument("--channel", choices=["main", "dev", "auto"], default=None,
                   help="switch channel first (auto = the one this build came from)")
    s = sub.add_parser("token", help="add a GitHub token for the dev channel (typed hidden), then switch to Dev")
    s.add_argument("--clear", action="store_true", help="forget the saved token")
    s.add_argument("--stay", action="store_true", help="save it but stay on the current channel")
    s = sub.add_parser("backend", help="llama.cpp backends")
    s.add_argument("action", nargs="*")
    sub.add_parser("top", help="live dashboard: who is using Talos and where GPU, RAM and disk go")
    s = sub.add_parser("users", help="people using the API: list, or give someone their own key (add/off/on/remove NAME)")
    s.add_argument("action", nargs="?")
    s.add_argument("name", nargs="*")
    s = sub.add_parser("vllm", help="vLLM for serving many people: status, setup, remove")
    s.add_argument("action", nargs="?", choices=["status", "setup", "remove"])
    s.add_argument("--target", choices=["cuda13", "cuda12", "rocm", "xpu", "cpu"])
    s.add_argument("--nightly", action="store_true", default=None,
                   help="set up the newest nightly build (CUDA 13, ROCm): for models newer than the last vLLM release")
    s.add_argument("--release", dest="nightly", action="store_false", help="set up the newest release (the default)")
    s = sub.add_parser("waybar", help="a line of JSON for a Waybar custom module (never starts Talos)")
    s.add_argument("--follow", action="store_true", help="keep printing a line every 2 seconds")
    sub.add_parser("hyprland", help="write Hyprland window rules, keybinds and a Waybar module")
    sub.add_parser("unload", help="unload the model (if Talos is running)")
    a = ap.parse_args(argv)
    con = _console()

    if a.cmd == "desktop":
        from .desktop import main as dmain
        return dmain()
    if a.cmd == "serve":
        from . import server
        from .runtime import ENGINE
        srv = server.start(a.host, a.port)
        host, port = srv.server_address[:2]
        con.print(f"[{TITLE}]Talos {__version__}[/] serving on [{ACCENT}]http://{host}:{port}[/]  "
                  f"[{DIM}](UI at / · Ctrl+C to stop)[/]")
        from . import apiserver
        if not apiserver.is_running():
            apiserver.start(fallback=True)
        sv = apiserver.status()
        if sv["running"]:
            con.print(f"[{TITLE}]local server[/] [{ACCENT}]{sv['url']}[/]  [{DIM}](OpenAI-compatible · just-in-time loading)[/]")
            for u in sv["lan_urls"]:
                con.print(f"[{TITLE}]on your network[/] [{ACCENT}]{u}[/]")
        if sv.get("error"):
            con.print(f"[{WARN}]{sv['error']}[/]")
        from rich.markup import escape

        from . import apilog
        to_feed = apilog.on_connect

        def connected(text, c):
            if to_feed:
                to_feed(text, c)
            con.print(f"[{ACCENT}]⇄ {escape(text)}[/]")

        apilog.on_connect = connected
        apilog.on_request = lambda r: con.print(
            f"[{ERR if (r.get('status') or 0) >= 400 else DIM}]  {escape(request_line(r))}[/]")
        con.print(f"[{DIM}]apps that connect and their requests show here (never the prompts)[/]")
        if a.model:
            if (a.engine or config.get("engine")) == "vllm":
                ENGINE.load_vllm(a.model)
            else:
                ENGINE.load(a.model)
        from . import update
        try:
            while not update.EXIT.wait(2):
                pass
            con.print(f"[{TITLE}]Talos is updating[/] · the installer takes over now")
            ENGINE.unload()
            os._exit(0)
        except KeyboardInterrupt:
            ENGINE.unload()
            return
    if a.cmd == "guide":
        return guide(con)
    if a.cmd == "update":
        return update_cli(con, a.check, a.channel)
    if a.cmd == "token":
        return token_cli(con, a.clear, a.stay)
    if a.cmd == "waybar":
        from .clitools import waybar
        return waybar(a.follow)
    if a.cmd == "hyprland":
        from .clitools import hyprland_cli
        return hyprland_cli(con)
    if a.cmd == "unload":
        from . import server
        if server.running(port=int(config.get("port"))):
            Client(int(config.get("port"))).call("POST", "/api/unload", {})
            con.print(f"[{OK}]✓[/] unloaded")
        else:
            con.print(f"[{MUTED}]Talos isn't running[/]")
        return
    cl = ensure_server()
    chat = Chat(con, cl)
    if a.cmd is None:
        return chat.run()
    if a.cmd == "requests":
        return chat.server_log(40)
    if a.cmd == "top":
        from .clitools import top
        return top(con, cl)
    if a.cmd == "users":
        from .clitools import users_cli
        return users_cli(con, cl, a.action, a.name)
    if a.cmd == "vllm":
        from .clitools import vllm_cli
        return vllm_cli(con, cl, a.action, a.target,
                        None if a.nightly is None else "nightly" if a.nightly else "release")
    if a.cmd == "list":
        chat.command("/models")
    elif a.cmd == "search":
        chat.command("/search " + " ".join(a.query))
    elif a.cmd == "pull":
        chat.command(f"/download {a.repo} {a.quant or ''}".strip())
        if a.quant:
            _watch_downloads(con, cl)
    elif a.cmd == "plan":
        chat.command("/plan " + " ".join(a.target))
    elif a.cmd == "run":
        ref = a.model
        if Path(ref.strip('"')).expanduser().exists() or "/" in ref or "\\" in ref:
            chat.get(ref)  # a .gguf path or a Hugging Face link/repo
        else:
            chat.command(f"/load {ref}")
        if cl.call("GET", "/api/status")["engine"]["state"] == "ready":
            chat.run()
    elif a.cmd == "info":
        chat.info(a.model)
    elif a.cmd == "gpu":
        chat.command("/gpu")
    elif a.cmd == "get":
        chat.get(" ".join(a.ref))
        if cl.call("GET", "/api/status")["engine"]["state"] == "ready":
            chat.run()
    elif a.cmd == "doctor":
        chat.doctor()
    elif a.cmd == "backend":
        chat.command("/backend " + " ".join(a.action))


def _dl_status(j: dict) -> str:
    """One line on what a download is doing: speed, connections and time left, or why it is waiting."""
    if j.get("state") != "downloading":
        return j.get("state") or ""
    files = f"file {j.get('file_index') or 1} of {j['file_count']} · " if (j.get("file_count") or 0) > 1 else ""
    phase = j.get("phase") or "starting"
    if phase == "verifying":
        return f"{files}checking {round((j.get('verify') or 0) * 100)}%"
    if phase != "downloading":
        return f"{files}{phase}…"
    eta = j.get("eta")
    left = f" · {int(eta // 3600)}h {int(eta % 3600 // 60):02d}m left" if eta and eta >= 3600 else \
        f" · {int(eta // 60)}m {int(eta % 60):02d}s left" if eta else ""
    n = j.get("connections") or 0
    return f"{files}{(j.get('speed') or 0) / 1e6:.0f} MB/s · {n} connection{'' if n == 1 else 's'}{left}"


def _watch_downloads(con, cl: Client, repo: str | None = None, label: str | None = None) -> bool:
    """Live progress bar for one download (or the first active one). True when it finished."""
    from rich.live import Live
    from rich.text import Text

    def pick():
        jobs = cl.call("GET", "/api/downloads")["downloads"]
        mine = [j for j in jobs if (repo is None or j["repo"] == repo) and (label is None or j["label"] == label)]
        active = [j for j in mine if j["state"] in ("queued", "downloading", "verifying", "waiting")]
        return (active or mine or [None])[0]

    def view(j):
        pct = j["done"] / max(1, j["total"])
        t = Text("  ┊ ⇣ ", style=LABEL) + _bar(pct, 30, ACCENT)
        t += Text(f" {pct * 100:5.1f}%  {j['done'] / 1e9:.2f}/{j['total'] / 1e9:.2f} GB", style=TEXT)
        t += Text("  " + _dl_status(j) + (f" · {j['error']}" if j.get("error") else ""), style=DIM)
        return t
    try:
        j = pick()
        if not j:
            return False
        with Live(view(j), console=con, refresh_per_second=4) as live:
            while j and j["state"] in ("queued", "downloading", "verifying", "waiting"):
                time.sleep(0.5)
                j = pick() or j
                live.update(view(j))
        if j["state"] == "done":
            feed(con, "✓", f"downloaded {j['repo']} {j['label']}", OK)
            return True
        feed(con, "✗", f"{j['repo']} {j['label']}: {j['state']} {j.get('error') or ''}", ERR)
        feed(con, "›", "/doctor resumes stopped downloads", ACCENT)
        return False
    except KeyboardInterrupt:
        con.print(f"  [{DIM}]stopped watching · the download keeps going, and resumes next time if Talos closes[/]")
        return False


if __name__ == "__main__":
    main()
