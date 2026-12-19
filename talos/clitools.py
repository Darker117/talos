"""Terminal tools: `talos-cli top` (live users and resources), `users`, `vllm`, `waybar`, `hyprland`.

top is made for a terminal tile (Hyprland, a tmux pane, Windows Terminal): it redraws in place every second.
waybar never starts Talos: when Talos isn't running it prints an "off" line, so the bar stays quiet.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from . import config
from .cli import ACCENT, BORDER, DIM, ERR, LABEL, MUTED, OK, TEXT, TITLE, WARN, Client

GB = 1024 ** 3
# the window's colours: weights violet, RAM blue, disk sky, MoE cache pink, KV cyan, compute teal
C_W, C_RAM, C_SSD, C_MOE, C_KV, C_CMP, C_OTH = "#a78bfa", "#60a5fa", "#38bdf8", "#f0abfc", "#7dd3fc", "#5eead4", "#4b4680"
USER_COLORS = ["#a78bfa", "#60a5fa", "#f0abfc", "#5eead4", "#fcd38d", "#93c5fd"]


def human(b: float | None) -> str:
    if b is None:
        return "–"
    return f"{b / GB:.1f} GB" if b >= GB else f"{b / 1e6:.0f} MB" if b >= 1e6 else f"{b / 1e3:.0f} KB"


def _num(n: Any) -> str:
    return "–" if n is None else f"{int(n):,}"


def _ago(ts: float | None) -> str:
    if not ts:
        return "never"
    s = time.time() - ts
    return "just now" if s < 60 else f"{int(s // 60)} min ago" if s < 3600 else f"{int(s // 3600)} h ago"


def bar(parts: list[tuple[str, float, str]], total: float, width: int):
    """A stacked bar of coloured blocks, and its legend."""
    from rich.text import Text
    t, legend = Text(), Text()
    used = 0
    segs = [(l, v, c) for l, v, c in parts if v and v > 0 and total > 0]
    for i, (label, v, color) in enumerate(segs):
        n = max(1, round(width * v / total)) if v / total > 0.002 else 0
        n = min(n, width - used)
        t.append("█" * n, style=color)
        used += n
        legend.append("■ ", style=color).append(f"{label} ", style=MUTED).append(human(v), style=TEXT)
        if i < len(segs) - 1:
            legend.append("   ")
    t.append("░" * max(0, width - used), style="#2b2558")
    return t, legend


# --------------------------------------------------------------------------- top

def _render(d: dict[str, Any], status: dict[str, Any], width: int):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    u, r = d["users"], d["resources"]
    e = status.get("engine") or {}
    act, eng = u.get("active") or [], u.get("engine") or {}
    head = Text()
    head.append("✦ Talos ", style=f"bold {TITLE}")
    state = e.get("state") or "idle"
    head.append(f"{state} ", style=OK if state == "ready" else WARN if state == "loading" else ERR if state == "error" else MUTED)
    if r.get("model"):
        head.append(r["model"], style=ACCENT).append(f"  {r.get('engine') or ''}", style=DIM)
    if state == "loading":
        head.append(f"  {int((e.get('progress') or 0) * 100)}% · {e.get('phase') or ''}", style=WARN)
    head.append(f"   {time.strftime('%H:%M:%S')}", style=MUTED)
    pills = Text()
    pills.append(f"● {len(act)} running" if act else "○ nothing running", style=OK if act else MUTED)
    if eng.get("waiting"):
        pills.append(f"  ·  {int(eng['waiting'])} waiting", style=WARN)
    online = sum(1 for p in u["people"] if p.get("online"))
    t = u["totals"]
    pills.append(f"  ·  {online} online, {len(u['people'])} seen  ·  {_num(t['requests'])} requests  ·  "
                 f"{_num(t['prompt_tokens'])} in → {_num(t['tokens'])} out", style=DIM)
    if eng.get("kv_used_frac") is not None:
        pills.append(f"  ·  KV {round(eng['kv_used_frac'] * 100)}%", style=TITLE)

    run = Table(box=None, expand=True, header_style=ACCENT, pad_edge=False)
    for col in ("who", "app", "from", "doing", "for", "prompt", "tokens", "speed"):
        run.add_column(col, no_wrap=True)
    for a in act:
        prompt = _num(a.get("prompt_tokens")) if a.get("prompt_tokens") is not None else \
            ("≈" + _num(a["est_prompt_tokens"]) if a.get("est_prompt_tokens") else "–")
        run.add_row(Text(a.get("user") or a.get("app") or "?", style=TITLE), a.get("app") if a.get("user") else "",
                    "this PC" if a.get("local") else a.get("client", ""), Text("● " + a.get("phase", ""), style=ACCENT),
                    f"{a.get('running_s', 0):.0f}s", prompt, _num(a.get("live_tokens")),
                    f"{a['live_tok_s']} tok/s" if a.get("live_tok_s") else "–")
    if not act:
        run.add_row(Text("nothing running right now", style=MUTED), "", "", "", "", "", "", "")
    everyone = Table(box=None, expand=True, header_style=ACCENT, pad_edge=False)
    for col in ("", "name", "key", "from", "last seen", "requests", "in → out", "failed", "last model"):
        everyone.add_column(col, no_wrap=True)
    for p in u["people"][:12]:
        dot = Text("●", style=ACCENT) if p.get("active") else Text("●", style=OK) if p.get("online") else Text("○", style=MUTED)
        key = ("removed" if p.get("removed") else (p.get("hint") or "own key") + (" (off)" if p.get("enabled") is False else "")) \
            if p.get("user_id") else "shared"
        addrs = ", ".join("this PC" if a in ("127.0.0.1", "::1") else a for a in (p.get("addresses") or [])) or "–"
        everyone.add_row(dot, Text(p.get("name") or "?", style=TITLE), Text(key, style=DIM), addrs,
                         "now" if p.get("active") else _ago(p.get("last")), _num(p.get("requests")),
                         f"{_num(p.get('prompt_tokens') or 0)} → {_num(p.get('tokens') or 0)}",
                         Text(str(p.get("errors") or 0), style=ERR if p.get("errors") else MUTED), p.get("last_model") or "–")
    users_panel = Panel(Group(pills, Text(""), Text("Running now", style=f"bold {LABEL}"), run, Text(""),
                              Text("Everyone", style=f"bold {LABEL}"), everyone),
                        title=f"[{TITLE}]Users[/]", border_style=BORDER, padding=(0, 1))

    w = max(20, width - 8)
    res: list[Any] = []
    for g in r["gpus"]:
        tl = g.get("talos") or {}
        parts = [("weights", tl.get("weights") or 0, C_W), ("MoE cache", tl.get("moe_cache") or 0, C_MOE),
                 ("KV", tl.get("kv") or 0, C_KV), ("compute", (tl.get("compute") or 0) + (tl.get("recurrent") or 0), C_CMP),
                 ("other programs", g.get("other") or 0, C_OTH)]
        line = Text()
        line.append(g["name"], style=f"bold {TEXT}").append(f"  {g.get('device') or g.get('vendor')}", style=DIM)
        if g.get("util") is not None:
            line.append(f"  GPU {round(g['util'])}%", style=TITLE if g["util"] > 80 else ACCENT)
        if g.get("temp"):
            line.append(f"  {round(g['temp'])}°C", style=DIM)
        if g.get("power"):
            line.append(f"  {round(g['power'])} W", style=DIM)
        line.append(f"  {human(g.get('used') or 0)} of {human(g['total'])}", style=MUTED)
        b, legend = bar(parts, g["total"], w)
        res += [line, b, legend, Text("")]
    ram, rt = r["ram"], r["ram"].get("talos") or {}
    mine = (rt.get("weights") or 0) + (rt.get("kv") or 0) + (rt.get("compute") or 0)
    line = Text("System RAM", style=f"bold {TEXT}")
    line.append(f"  {human(ram['used'])} of {human(ram['total'])}", style=MUTED)
    if ram.get("engine_resident"):
        line.append(f"  · engine holds {human(ram['engine_resident'])}", style=DIM)
    b, legend = bar([("weights", rt.get("weights") or 0, C_RAM), ("KV", rt.get("kv") or 0, C_KV),
                     ("compute", rt.get("compute") or 0, C_CMP), ("other programs", max(0, ram["used"] - mine), C_OTH)],
                    ram["total"], w)
    res += [line, b, legend, Text("")]
    dk = r["disk"]
    line = Text("Disk", style=f"bold {TEXT}")
    line.append(f"  {dk.get('kind') or ''}  reading {human(dk.get('read_bps') or 0)}/s  ·  {human(dk.get('free'))} free", style=MUTED)
    if dk.get("streamed"):
        line.append(f"  ·  {human(dk['streamed'])} of the model streams from here", style=C_SSD)
    res += [line]
    layers = r.get("layers") or []
    if layers:
        col = {"vram": C_W, "ram": C_RAM, "ssd": C_SSD, "sparse": C_SSD, "mixed": "#c084fc"}
        lm = Text()
        for L in layers:   # one cell per layer: top half attention, bottom half experts
            lm.append("▀", style=f"{col.get(L.get('core'), MUTED)} on {col.get(L.get('experts') or L.get('core'), MUTED)}")
        res += [Text(""), Text("Layers ", style=f"bold {TEXT}").append("top: attention · bottom: experts   ", style=DIM)
                .append("■ GPU ", style=C_W).append("■ RAM ", style=C_RAM).append("■ disk ", style=C_SSD).append("■ split", style="#c084fc"), lm]
    shares = r.get("kv_shares") or []
    if shares and r.get("kv_total"):
        b, legend = bar([(s["who"] + (" ≈" if s.get("estimated") else ""), s["bytes"], USER_COLORS[i % 6]) for i, s in enumerate(shares)],
                        max(r["kv_total"], sum(s["bytes"] for s in shares)), w)
        res += [Text(""), Text("KV cache by user", style=f"bold {TEXT}").append(f"  {human(r['kv_total'])} reserved", style=MUTED), b, legend]
    res_panel = Panel(Group(*res), title=f"[{TITLE}]Resources[/]", border_style=BORDER, padding=(0, 1))
    foot = Text("Ctrl+C to quit · never shows prompts or answers · the window's F9 has the same view", style=MUTED)
    return Group(head, users_panel, res_panel, foot)


def top(con, cl: Client, every: float = 1.0) -> None:
    from rich.live import Live
    from rich.text import Text
    try:
        with Live(Text("…", style=DIM), console=con, screen=True, auto_refresh=False, transient=True) as live:
            while True:
                try:
                    d = cl.call("GET", "/api/monitor?what=all", timeout=20)
                    st = cl.call("GET", "/api/status", timeout=10)
                    live.update(_render(d, st, con.size.width), refresh=True)
                except Exception as e:  # Talos restarting or busy: keep the last view and say why
                    live.update(Text(f"waiting for Talos… ({e})", style=WARN), refresh=True)
                time.sleep(every)
    except KeyboardInterrupt:
        return


# --------------------------------------------------------------------------- users

def users_cli(con, cl: Client, action: str | None, rest: list[str]) -> None:
    from rich.markup import escape
    name = " ".join(rest).strip()
    if action in (None, "list", "ls"):
        d = cl.call("GET", "/api/monitor?what=users")["users"]
        if not d["people"]:
            con.print(f"[{MUTED}]no one has used the API yet · give someone a key: talos-cli users add \"Sam's laptop\"[/]")
        for p in d["people"]:
            dot = f"[{ACCENT}]●[/]" if p.get("active") else f"[{OK}]●[/]" if p.get("online") else f"[{MUTED}]○[/]"
            key = (f"key {p.get('hint')}" + (" [off]" if p.get("enabled") is False else "")) if p.get("user_id") and not p.get("removed") else \
                ("key removed" if p.get("removed") else "shared key / none")
            con.print(f"{dot} [{TITLE}]{escape(p.get('name') or '?')}[/]  [{DIM}]{escape(key)} · {_num(p.get('requests'))} requests · "
                      f"{_num(p.get('tokens') or 0)} tokens out · last seen {_ago(p.get('last'))}[/]")
        if not d["auth"] and d["keys"]:
            con.print(f"[{WARN}]the local server doesn't ask for keys right now: turn on Require API key (F8) so keys matter[/]")
        return
    if action in ("add", "new", "create"):
        if not name:
            con.print(f"[{ERR}]give a name: talos-cli users add \"Sam's laptop\"[/]")
            return
        r = cl.call("POST", "/api/users", {"action": "create", "name": name})
        con.print(f"[{OK}]✓[/] key for [{TITLE}]{escape(r['user']['name'])}[/]:")
        con.print(f"  [{ACCENT}]{r['key']}[/]")
        con.print(f"[{DIM}]shown once: Talos keeps only a fingerprint. Give it to them with the server URL "
                  f"(talos-cli serve prints it). The local server now asks for a key.[/]")
        return
    if action in ("off", "on", "remove", "rm", "delete", "disable", "enable"):
        keys = cl.call("GET", "/api/users")["users"]
        hit = next((k for k in keys if k["id"] == name or k["name"].lower() == name.lower()), None)
        if not hit:
            con.print(f"[{ERR}]no key called {escape(name)!r}[/] · talos-cli users lists them")
            return
        act = {"off": "disable", "disable": "disable", "on": "enable", "enable": "enable"}.get(action, "delete")
        cl.call("POST", "/api/users", {"action": act, "id": hit["id"]})
        con.print(f"[{OK}]✓[/] {escape(hit['name'])}: {'turned off' if act == 'disable' else 'turned on' if act == 'enable' else 'key removed'}")
        return
    con.print(f"[{ERR}]talos-cli users [list | add NAME | off NAME | on NAME | remove NAME][/]")


# --------------------------------------------------------------------------- vLLM

def vllm_cli(con, cl: Client, action: str | None, target: str | None, channel: str | None = None) -> None:
    from rich.live import Live
    from rich.markup import escape
    from rich.text import Text
    if action in (None, "status"):
        d = cl.call("GET", "/api/vllm?refresh=1", timeout=300)
        m = d.get("managed")
        con.print(f"[{TITLE}]vLLM[/] [{DIM}]multi-user serving with continuous batching[/]")
        if m:
            con.print(f"  [{OK}]✓[/] Talos's own vLLM {escape(m.get('version', ''))}"
                      f"{' (nightly)' if m.get('channel') == 'nightly' else ''} · {escape(m.get('target', ''))} · "
                      f"{escape(m.get('gpu') or 'CPU')} · {escape(m.get('where', ''))}")
        for k, label in (("native", "vllm on PATH"), ("wsl", "WSL"), ("docker", "Docker")):
            v = d.get(k)
            if v:
                con.print(f"  [{DIM}]{label}: {escape(json.dumps(v))[:140]}[/]")
        for g in d.get("gpus") or []:
            con.print(f"  [{OK if g.get('vllm_ok') else WARN}]{'✓' if g.get('vllm_ok') else '·'}[/] {escape(g['name'])}: {escape(g.get('vllm') or '')}")
        con.print(f"  launcher: [{ACCENT}]{d.get('launcher') or 'none yet'}[/]" +
                  ("" if m else f"   [{DIM}]set it up: talos-cli vllm setup[/]"))
        return
    if action == "remove":
        cl.call("POST", "/api/vllm/setup", {"action": "remove"})
        con.print(f"[{OK}]✓[/] removed Talos's own vLLM")
        return
    if action != "setup":
        con.print(f"[{ERR}]talos-cli vllm [status | setup [--target cuda13|cuda12|rocm|xpu|cpu] [--nightly] | remove][/]")
        return
    st = cl.call("POST", "/api/vllm/setup", {k: v for k, v in (("target", target), ("channel", channel)) if v})
    marks = {"done": ("✓", OK), "active": ("●", ACCENT), "error": ("✗", ERR), "skipped": ("–", MUTED), "pending": ("·", MUTED)}

    def view(s: dict[str, Any]):
        t = Text()
        t.append("Setting up vLLM", style=f"bold {TITLE}")
        if s.get("target"):
            t.append(f"  {s['target']}", style=DIM)
        t.append("\n")
        for step in s.get("steps") or []:
            mk, col = marks.get(step["state"], ("·", MUTED))
            t.append(f"  {mk} ", style=col).append(step["label"], style=TEXT if step["state"] != "pending" else MUTED)
            if step.get("detail"):
                t.append(f"  {step['detail']}", style=DIM)
            t.append("\n")
        if s.get("need"):
            t.append(f"  downloaded {human(s.get('bytes'))} of {human(s['need'])}\n", style=ACCENT)
        for f in s.get("fixes") or []:
            t.append(f"  ⚕ Fixed: {f}\n", style=OK)
        if s.get("active") and s.get("log"):
            t.append(f"  {s['log'][-1][:110]}\n", style=MUTED)
        return t

    with Live(view(st), console=con, auto_refresh=False) as live:
        while True:
            time.sleep(1)
            try:
                st = cl.call("GET", "/api/vllm/setup")
            except Exception:
                continue
            live.update(view(st), refresh=True)
            if not st.get("active"):
                break
    if st.get("error"):
        con.print(f"[{ERR}]{escape(st['error'])}[/]")
    elif st.get("done"):
        con.print(f"[{OK}]✓ vLLM is ready.[/] Serve a model to several people at once: "
                  f"[{ACCENT}]talos-cli serve --engine vllm --model owner/model[/]")


# --------------------------------------------------------------------------- Waybar / Hyprland

def waybar(follow: bool) -> None:
    """One JSON line per refresh for a Waybar custom module. Never starts Talos."""
    from . import server
    port = int(config.get("port"))
    while True:
        try:
            if server.running(port=port):
                out = Client(port).call("GET", "/api/waybar", timeout=5)
            else:
                out = {"text": "✧ off", "tooltip": "Talos isn't running · click to start it", "class": "off", "alt": "off"}
        except Exception as e:
            out = {"text": "✧ …", "tooltip": f"Talos is busy: {e}", "class": "busy", "alt": "busy"}
        try:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            return
        if not follow:
            return
        time.sleep(2)


def hyprland_cli(con) -> None:
    from rich.markup import escape

    from . import linuxdesk
    if not sys.platform.startswith("linux"):
        con.print(f"[{MUTED}]Hyprland runs on Linux; on this PC there's nothing to set up.[/]")
        return
    out = linuxdesk.install_snippets()
    h = out.get("hyprland")
    if h:
        con.print(f"[{TITLE}]Hyprland {escape(h.get('version') or '')}[/]" + (
            f" · Talos's window is [{ACCENT}]{escape(str(h['window'].get('class')))}[/]" if h.get("window") else
            f" [{DIM}]· open Talos and run this again to match its window exactly[/]"))
    else:
        con.print(f"[{DIM}]Hyprland isn't running in this session; the files are written for when it is.[/]")
    con.print(f"[{OK}]✓[/] wrote:")
    for f in out["files"]:
        con.print(f"  [{ACCENT}]{escape(f)}[/]")
    if out.get("hypr_sourced"):
        con.print(f"[{OK}]✓[/] hyprland.conf already sources talos.conf (reload with: hyprctl reload)")
    con.print(f"[{TITLE}]Add these lines yourself[/] [{DIM}](Talos doesn't edit your own configs):[/]")
    for where, line in out["add"]:
        con.print(f"  [{DIM}]{escape(where)}:[/] [{TEXT}]{escape(line)}[/]")
    con.print(f"[{DIM}]Keys: Super+T opens Talos · Super+Shift+T toggles its scratchpad · Super+Alt+T opens talos-cli top. "
              f"Notifications go through notify-send (mako, dunst, swaync).[/]")
