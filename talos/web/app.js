/* Talos desktop UI. Plain JS, no build step. Talks to the local Talos API. */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const GB = 1e9, GIB = 2 ** 30;
const fmtB = (b) => (b >= 1000 ? (b / 1000).toFixed(1) + "T" : (b >= 10 ? Math.round(b) : +b.toFixed(1)) + "B");
// memory (VRAM/RAM/tiers) in binary GiB like the OS reports; file sizes in decimal GB like Hugging Face
const gb = (b, d = 1) => (b == null ? "–" : (b / GIB).toFixed(b >= 100 * GIB ? 0 : d) + "G");
const human = (b) => b == null ? "–" : b >= GB ? (b / GB).toFixed(1) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(0) + " MB" : (b / 1e3).toFixed(0) + " KB";
const ktok = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "K" : String(n || 0));
const dur = (s) => s == null ? "–" : s < 60 ? Math.round(s) + "s" : s < 3600 ? Math.round(s / 60) + "m" : (s / 3600).toFixed(1) + "h";

const LOGO = `<span class="g1">████████╗ █████╗ ██╗      ██████╗ ███████╗</span>
<span class="g1">╚══██╔══╝██╔══██╗██║     ██╔═══██╗██╔════╝</span>
<span class="g2">   ██║   ███████║██║     ██║   ██║███████╗</span>
<span class="g2">   ██║   ██╔══██║██║     ██║   ██║╚════██║</span>
<span class="g3">   ██║   ██║  ██║███████╗╚██████╔╝███████║</span>
<span class="g3">   ╚═╝   ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝</span>`;

const FACES = ["(•̀ᴗ•́)و", "(ง •̀_•́)ง", "ᕦ(ò_óˇ)ᕤ", "(⌐■_■)", "(｡•̀ᴗ-)✧", "(ノ°▽°)ノ", "(=^･ω･^=)", "ʕ•ᴥ•ʔ"];
const VERBS = ["forging", "smelting", "hammering", "tempering", "casting", "annealing", "quenching", "polishing"];
const SPIN = ["◐", "◓", "◑", "◒"];
const SKINS = ["twilight", "bronze", "ember", "aegean", "graphite", "parchment"];

const COMMANDS = [
  ["/help", "show commands"], ["/get", "<link, name or .gguf path> get a model in one step"], ["/open", "open a .gguf file on this PC (file picker)"], ["/info", "[model] what's inside a GGUF: architecture, experts, quant mix"], ["/rescan", "look again for GGUFs from LM Studio, Ollama, Downloads…"], ["/image", "attach an image for a vision model (or paste / drop one)"], ["/update", "[now|main|dev] check for a new Talos, install it, or switch channel"], ["/doctor", "check everything and fix what Talos can"], ["/guide", "the 4-step setup guide"], ["/models", "installed, featured, discover, search"], ["/search", "<query> search Hugging Face"],
  ["/discover", "newest and trending MoE models"], ["/abliterated", "abliterated (uncensored) builds of the models"], ["/download", "<owner/repo> [quant] download a model"],
  ["/load", "<model> load a model (llama.cpp)"], ["/serve", "<owner/repo> serve with vLLM (multi-user)"],
  ["/unload", "stop the loaded model"], ["/plan", "[model] load settings (every option, saved per model) and memory plan"], ["/engine", "engine, plan and logs"],
  ["/downloads", "download queue"], ["/server", "[start|stop] local API server for other apps (like LM Studio)"], ["/monitor", "[users|resources] who is using Talos, and where memory and GPU go (F9)"],
  ["/gpu", "GPU vendor check and backends"], ["/settings", "settings"], ["/token", "add a GitHub token for the dev channel"],
  ["/logs", "backend log"], ["/new", "new chat"], ["/history", "saved chats"], ["/title", "<text> rename chat"],
  ["/retry", "regenerate last answer"], ["/undo", "remove last exchange"], ["/clear", "clear the screen"],
  ["/system", "<prompt> set system prompt for this chat"], ["/ctx", "<tokens> default context length"],
  ["/users", "who is using Talos · /users <n>: concurrent users to serve"], ["/skin", "<" + SKINS.join("|") + ">"], ["/copy", "copy last answer"],
  ["/export", "save chat as markdown"],
];

const S = {
  status: null, settings: null, models: [], sessions: [], cur: null, abort: null, busy: false,
  seenEvents: new Set(), ov: null, ovTimer: null, slashIdx: 0, lastModelsAt: 0, pending: [],
};

// ------------------------------------------------------------------------------------------- api
async function api(path, opts = {}) {
  const { timeout, ...rest } = opts;
  const o = { headers: { "Content-Type": "application/json" }, ...rest };
  if (o.body && typeof o.body !== "string") o.body = JSON.stringify(o.body);
  let timer = null;
  if (timeout && !o.signal) {
    const ctl = new AbortController();
    o.signal = ctl.signal;
    timer = setTimeout(() => ctl.abort(), timeout);
  }
  let r;
  try { r = await fetch(path, o); }
  catch (e) { throw e.name === "AbortError" ? new Error("Talos took too long to answer") : e; }
  finally { clearTimeout(timer); }
  let data = null;
  try { data = await r.json(); } catch { /* empty */ }
  if (!r.ok) throw new Error((data && (data.error?.message || data.error)) || r.statusText);
  return data;
}
function toast(msg, err = false) {
  const d = document.createElement("div");
  d.className = err ? "err" : "";
  d.textContent = msg;
  $("#toast").appendChild(d);
  setTimeout(() => d.remove(), err ? 7000 : 3500);
}

// ------------------------------------------------------------------------------------------- sessions
function loadSessions() {
  try { S.sessions = JSON.parse(localStorage.getItem("talos.sessions") || "[]"); } catch { S.sessions = []; }
  const id = localStorage.getItem("talos.current");
  S.cur = S.sessions.find((s) => s.id === id) || null;
  if (!S.cur) newSession(false);
}
function saveSessions() {
  S.sessions = S.sessions.filter((s) => s.messages.length || s === S.cur).slice(0, 200);
  const slim = (k, v) => (k === "url" && typeof v === "string" && v.startsWith("data:") ? undefined : v);
  try { localStorage.setItem("talos.sessions", JSON.stringify(S.sessions, slim)); }
  catch { localStorage.setItem("talos.sessions", JSON.stringify(S.sessions.slice(0, 20), slim)); }
  localStorage.setItem("talos.current", S.cur?.id || "");
}
function newSession(render = true) {
  S.cur = { id: Math.random().toString(36).slice(2, 10), title: "", created: Date.now(), messages: [], system: "" };
  S.sessions.unshift(S.cur);
  saveSessions();
  if (render) { $("#transcript").innerHTML = ""; renderBanner(); }
}

// ------------------------------------------------------------------------------------------- markdown
function md(src) {
  const blocks = [];
  src = String(src || "").replace(/```([\w+-]*)\n?([\s\S]*?)(```|$)/g, (_, lang, code) => {
    blocks.push(`<pre><span class="lang">${esc(lang)}</span><button class="copy">copy</button><code>${esc(code.replace(/\n$/, ""))}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });
  const inline = (t) => esc(t)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  const out = [];
  const lines = src.split("\n");
  let list = null, para = [];
  const flushPara = () => { if (para.length) { out.push("<p>" + para.map(inline).join("<br>") + "</p>"); para = []; } };
  const flushList = () => { if (list) { out.push(`<${list.t}>` + list.items.map((i) => `<li>${inline(i)}</li>`).join("") + `</${list.t}>`); list = null; } };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (/^\u0000\d+\u0000$/.test(l.trim())) { flushPara(); flushList(); out.push(l.trim()); continue; }
    if ((m = l.match(/^(#{1,4})\s+(.*)/))) { flushPara(); flushList(); out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if (l.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (s) => s.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      let h = "<table><tr>" + cells(l).map((c) => `<th>${inline(c)}</th>`).join("") + "</tr>";
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) { h += "<tr>" + cells(lines[i]).map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>"; i++; }
      i--; out.push(h + "</table>"); continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)/))) {
      flushPara();
      const t = m[1] ? "ol" : "ul";
      if (!list || list.t !== t) { flushList(); list = { t, items: [] }; }
      list.items.push(m[2]); continue;
    }
    if ((m = l.match(/^>\s?(.*)/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (!l.trim()) { flushPara(); flushList(); continue; }
    flushList(); para.push(l);
  }
  flushPara(); flushList();
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, n) => blocks[+n]);
}

// ------------------------------------------------------------------------------------------- banner
function tierBars(t, b) {
  if (!t) return `<div class="dimtxt">no model loaded</div>`;
  const row = (name, used, cap, cls) => {
    const pct = cap ? Math.min(100, (used / cap) * 100) : used ? 100 : 0;
    return `<span class="lbl">${name}</span><div class="bar"><i class="${cls}" style="width:${pct}%"></i></div><span class="dimtxt">${gb(used)}${cap ? " / " + gb(cap) : ""}</span>`;
  };
  return `<div class="tiers">${row("VRAM", t.vram, b?.vram ? b.vram + 0 : 0, "t-vram")}${row("RAM", t.ram, b?.ram, "t-ram")}${row("SSD", t.ssd, 0, "t-ssd")}${t.sparse ? row("sparse", t.sparse, 0, "t-sparse") : ""}</div>`;
}

function renderBanner() {
  const st = S.status, hw = st?.hardware, eng = st?.engine;
  const wide = window.innerWidth >= 900;
  const model = eng?.model;
  const plan = eng?.plan;
  let left = `<div class="hero"><img src="logo.svg" alt="">`;
  if (model && eng.state !== "idle") {
    left += `<div class="model">${esc(model.name)}</div><div class="dimtxt">${eng.kind === "vllm" ? "vLLM · " + esc(eng.launcher || "") : esc(model.quant || "")}${plan ? " · " + ktok(plan.ctx) + " context" : ""} · ${esc(eng.state)}</div>`;
  } else {
    left += `<div class="model">No model loaded</div><div class="dimtxt">type <span class="cmd" data-cmd="/models">/models</span> to pick one</div>`;
  }
  left += `<div class="dimtxt" style="font-size:12px">${esc(st?.models_dir || "")}</div><div class="muted" style="font-size:12px">Session: ${esc(S.cur?.id || "")}</div></div>`;

  let right = "";
  if (hw) {
    const gpus = (hw.gpus?.length ? hw.gpus.map((g) => `${esc(g.name.replace(/\(TM\)|\(R\)/g, ""))} · ${gb(g.vram_total, 0)}${g.device ? " · " + esc(g.device) : ""}`).join("<br>") : hw.probing ? "" : "none (CPU only)")
      + (hw.probing ? `${hw.gpus?.length ? "<br>" : ""}<span class="c-mid">looking for GPUs…</span>` : "");
    right += `<div class="sec">Hardware</div><div class="kv"><span class="k">gpu</span><span>${gpus}</span>
      <span class="k">cpu</span><span>${esc((hw.cpu || "").replace(/\s+/g, " "))} · ${hw.cores}c/${hw.threads}t</span>
      <span class="k">ram</span><span>${gb(hw.ram_total, 0)} · ~${Math.round(hw.ram_gbs)} GB/s</span>
      <span class="k">disk</span><span>${gb(hw.disk_free, 0)} free · ${esc(hw.disk_kind)} ~${hw.ssd_gbs} GB/s</span></div>`;
  }
  right += `<div class="sec">Memory tiers</div>${tierBars(plan?.tiers, plan?.budgets)}`;
  const inst = S.models.filter((m) => m.complete);
  right += `<div class="sec">Installed models</div>`;
  right += inst.length ? inst.slice(0, 5).map((m) => `<div><span class="cmd" data-cmd="/load ${esc(m.id)}">${esc(m.name)}</span> <span class="dimtxt">${esc(m.quant)} · ${human(m.size)}${m.source !== "talos" ? " · " + esc(srcLabel(m)) : ""}</span></div>`).join("") + (inst.length > 5 ? `<div class="dimtxt">… ${inst.length - 5} more</div>` : "")
    : `<div class="qs"><b>Get started</b><br>
        1 · <a data-cmd="/get bartowski/granite-3.1-1b-a400m-instruct-GGUF">get the 0.8 GB starter model</a>, or paste any Hugging Face link in the message box<br>
        2 · it downloads and loads by itself<br>
        3 · type a message · <a data-cmd="/guide">guide</a> · <a data-cmd="/models featured">big MoE models</a><br>
        have a .gguf already? <a data-cmd="/open">open it</a> or drop it on this window</div>`;
  if (st && !st.backend) {
    right += `<div class="note warn">No llama.cpp backend found. <span class="cmd" data-cmd="/gpu">Install the recommended build</span> (one click).</div>`;
  }
  const dls = st?.downloads_active || 0;
  right += `<div class="dimtxt" style="margin-top:10px">${inst.length} model${inst.length === 1 ? "" : "s"} · ${dls} download${dls === 1 ? "" : "s"} · ${S.settings?.engine === "vllm" ? "vLLM" : "llama.cpp"} engine · <span class="cmd" data-cmd="/help">/help</span> for commands</div>`;

  $("#banner").innerHTML = (wide ? `<pre class="logo">${LOGO}</pre>` : "") +
    `<div class="panel"><span class="ptitle">Talos v${esc(st?.version || "")} (${esc(st?.release_date || "")})</span><div class="welcome"><div>${left}</div><div>${right}</div></div></div>` +
    `<div class="dimtxt">Welcome to Talos! Run giant mixture-of-experts models on the hardware you have. Type a message, or <span class="cmd" data-cmd="/help">/help</span>.</div>`;
}

// ------------------------------------------------------------------------------------------- status bar
function ctxBar(pct) {
  const n = 10, f = Math.round((pct / 100) * n);
  const cls = pct < 50 ? "c-good" : pct < 80 ? "c-mid" : pct < 95 ? "c-bad" : "c-crit";
  return `<span class="${cls} tbar">[${"█".repeat(f)}${"░".repeat(n - f)}]</span> <span class="${cls}">${Math.round(pct)}%</span>`;
}
function renderStatus() {
  const st = S.status, eng = st?.engine || {}, plan = eng.plan;
  const segs = [];
  const name = eng.model?.name || "no model";
  segs.push(`<span class="strong">◆ ${esc(name.length > 30 ? name.slice(0, 29) + "…" : name)}</span>`);
  if (eng.vision && eng.state === "ready") segs.push(`<span class="acc" title="this model can see images: + image, Ctrl+V or drop one">◉ vision</span>`);
  if (eng.state === "ready") {
    const ctx = (plan?.ctx || S.settings?.ctx || 0);
    const used = eng.stats?.ctx_used || 0;
    segs.push(`${ktok(used)}/${ktok(ctx)}`);
    segs.push(ctxBar(ctx ? (used / ctx) * 100 : 0));
    if (eng.stats?.tok_s) segs.push(`<span class="strong">${eng.stats.tok_s}</span> tok/s`);
    else if (plan?.estimate) segs.push(`<span class="dim">~${plan.estimate.tok_s} tok/s est.</span>`);
  } else if (eng.state === "loading") {
    segs.push(`<span class="c-mid">${SPIN[Math.floor(Date.now() / 250) % 4]} ${esc(eng.phase || "loading")}</span>`);
  } else if (eng.state === "error") {
    segs.push(`<span class="c-crit">error · /engine for details</span>`);
  }
  if (plan?.tiers) segs.push(`<span class="dim">VRAM</span> ${gb(plan.tiers.vram)} <span class="dim">RAM</span> ${gb(plan.tiers.ram)} <span class="dim">SSD</span> ${gb(plan.tiers.ssd + (plan.tiers.sparse || 0))}`);
  if (eng.warm?.active) segs.push(`<span class="dim">warming</span> ${Math.round((eng.warm.done / Math.max(1, eng.warm.total)) * 100)}%`);
  if (st?.api_server?.running) segs.push(`<span class="dim">api</span> :${st.api_server.port}${st.api_server.lan ? ' <span class="dim">lan</span>' : ""}`);
  const ac = st?.api_clients;
  if (ac?.apps) segs.push(`<span class="seg-apps" data-open="server" title="apps using Talos's API in the last 10 minutes: ${esc(ac.names.join(", "))} · F8 for the log"><span class="${ac.active ? "live-dot" : "dim"}">⇄</span> ${ac.apps} app${ac.apps > 1 ? "s" : ""}${ac.active ? ` <span class="acc">· ${ac.active} working</span>` : ""}</span>`);
  const be = eng.kind === "vllm" ? `vLLM·${eng.launcher || ""}` : st?.backend ? `llama.cpp·${st.backend.variant}` : "no backend";
  segs.push(`<span class="dim">${esc(be)}</span>`);
  if ((eng.plan?.users || 1) > 1) segs.push(`<span class="dim">${eng.plan.users} users</span>`);
  if (eng.loaded_at) segs.push(dur(Date.now() / 1000 - eng.loaded_at));
  const title = S.cur?.title;
  $("#statusbar").innerHTML = segs.map((s) => `<span class="seg">${s}</span>`).join("") + (title ? `<span class="badge">${esc(title.slice(0, 28))}</span>` : "");
  const appsSeg = $("#statusbar .seg-apps");
  if (appsSeg) appsSeg.onclick = () => openOverlay("server");

  const pill = $("#engine-pill");
  pill.className = "pill " + ({ ready: "ok", loading: "warn", error: "err" }[eng.state] || "");
  pill.textContent = eng.state === "ready" ? `● ${eng.kind === "vllm" ? "vLLM" : "llama.cpp"} ready` : eng.state || "idle";
  const dl = st?.downloads_active || 0;
  const dp = $("#dl-pill");
  dp.hidden = !dl;
  if (dl) {
    const d = (st.downloads || []).find((x) => x.state === "downloading" || x.state === "verifying");
    dp.className = "pill gold";
    dp.textContent = d ? `⇣ ${Math.round((d.done / Math.max(1, d.total)) * 100)}% ${d.repo.split("/")[1]}${d.phase === "verifying" ? " · checking" : d.speed ? ` · ${human(d.speed)}/s` : ""}` : `⇣ ${dl} queued`;
    dp.onclick = () => openOverlay("downloads");
  }
  const up = st?.update || {};
  const upp = $("#up-pill");
  const busy = up.state === "downloading" || up.state === "installing";
  upp.hidden = !(up.available || busy);
  if (!upp.hidden) {
    const pr = up.progress;
    upp.textContent = up.state === "installing" ? "⇡ installing…" : up.state === "downloading" && pr?.total
      ? `⇡ ${Math.round((pr.done / pr.total) * 100)}% Talos ${up.version || ""}` : `⇡ Talos ${up.version} is out`;
    upp.onclick = () => openOverlay("settings", { focus: "updates" });
  }
  if (up.available && up.version && S.toldUpdate !== up.version) {
    S.toldUpdate = up.version;
    feed("info", `Talos ${up.version} is out · /update to see what's new, /update now to install it`);
  }
}

// ------------------------------------------------------------------------------------------- polling
let polling = false;
async function poll() {
  // One at a time: the window polls every second, and stacked polls used to use up the browser's six
  // connections to Talos, so Settings and everything else waited behind them.
  if (polling) return;
  polling = true;
  try {
    const st = await api("/api/status", { timeout: 15000 });
    const prevState = S.status?.engine?.state;
    S.status = st;
    const carded = st.engine?.steps?.length && st.engine.kind !== "vllm";
    for (const ev of st.engine?.events || []) {
      const key = ev.t + ev.text;
      if (S.seenEvents.has(key)) continue;
      S.seenEvents.add(key);
      // the load card already shows plan / repairs / ready / errors as steps
      if (carded && ["plan", "repair", "retry", "ready", "warm", "error"].includes(ev.kind)) continue;
      if (Date.now() / 1000 - ev.t < 30) {
        feed(ev.kind, ev.text);
        if (ev.kind === "connect") toast("⇄ " + ev.text);
      }
    }
    renderLoad(st.engine);
    if (prevState !== st.engine?.state || Date.now() - S.lastModelsAt > 15000) await refreshModels();
    renderStatus();
    const gpuKey = (st.hardware?.gpus || []).map((g) => g.name + g.device + g.vram_total).join() + st.hardware?.probing;
    if (prevState !== st.engine?.state || gpuKey !== S.gpuKey) { S.gpuKey = gpuKey; renderBanner(); }
    $("#ver").textContent = "v" + st.version;
  } catch (e) {
    $("#statusbar").innerHTML = `<span class="seg c-crit">Talos server not reachable: ${esc(e.message)}</span>`;
  } finally {
    polling = false;
  }
}
async function refreshModels() {
  try { S.models = (await api("/api/models", { timeout: 30000 })).models; S.lastModelsAt = Date.now(); renderBanner(); } catch { /* ignore */ }
}

// ------------------------------------------------------------------------------------------- transcript
function scrollEnd() { const t = $("#term"); t.scrollTop = t.scrollHeight; }
function feed(kind, text) {
  const icons = { plan: "⛭", ready: "✓", error: "✗", retry: "↻", warn: "⚠", warm: "♨", dl: "⇣", info: "┊", fix: "⚕", repair: "⚕", ok: "✓", connect: "⇄" };
  const d = document.createElement("div");
  d.className = "feed" + (kind === "error" ? " err" : kind === "ready" || kind === "ok" ? " ok" : kind === "fix" || kind === "repair" ? " fix" : "");
  d.innerHTML = `  ┊ <span class="ico">${icons[kind] || "•"}</span> ${esc(text)}`;
  $("#transcript").appendChild(d);
  scrollEnd();
}
function userLine(text, images) {
  const d = document.createElement("div");
  d.className = "msg user";
  d.textContent = text;
  if (images?.length) {
    const g = document.createElement("div");
    g.className = "imgs";
    for (const im of images) { const i = document.createElement("img"); i.src = im.url || im.thumb; i.alt = im.name || "image"; g.appendChild(i); }
    d.appendChild(g);
  }
  $("#transcript").appendChild(d);
}

// ------------------------------------------------------------------------------------------- images (vision)
function shrink(img, max, type, q) {
  const k = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(img.naturalWidth * k)); c.height = Math.max(1, Math.round(img.naturalHeight * k));
  const g = c.getContext("2d");
  g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);  // transparent PNGs on white, not black
  g.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL(type, q);
}
function readImage(file) {
  return new Promise((resolve, reject) => {
    const u = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try { resolve({ name: file.name || "pasted image", url: shrink(img, 1568, "image/jpeg", 0.9), thumb: shrink(img, 160, "image/jpeg", 0.7) }); }
      catch (e) { reject(e); } finally { URL.revokeObjectURL(u); }
    };
    img.onerror = () => { URL.revokeObjectURL(u); reject(new Error(`${file.name || "that file"} isn't an image Talos can read`)); };
    img.src = u;
  });
}
async function attachImages(files) {
  const imgs = [...files].filter((f) => f.type.startsWith("image/"));
  if (!imgs.length) return false;
  for (const f of imgs.slice(0, 8)) {
    try { S.pending.push(await readImage(f)); } catch (e) { feed("warn", e.message); }
  }
  renderAttach();
  const eng = S.status?.engine;
  if (eng?.state === "ready" && !eng.vision) feed("warn", visionHint());
  $("#input").focus();
  return true;
}
function visionHint() {
  const eng = S.status?.engine;
  if (eng?.mmproj && S.settings?.vision === false) return "this model can see images, but vision is off in Settings (Use vision projectors). Turn it on and reload the model";
  if (eng?.mmproj) return "this model has a vision projector, but it isn't loaded. Reload the model (/load) to turn images on";
  const v = S.models.filter((m) => m.mmproj && m.complete);
  return "the loaded model can't see images: it has no vision projector (mmproj)." +
    (v.length ? ` Models tagged vision can: ${v.slice(0, 3).map((m) => m.name).join(", ")}` : " Get a model whose repo has an mmproj file (Talos downloads it with the model)");
}
function renderAttach() {
  const box = $("#attach");
  box.innerHTML = S.pending.map((p, i) => `<span class="att" title="${esc(p.name)}"><img src="${p.thumb}" alt=""><b data-rm="${i}" title="remove">✕</b></span>`).join("");
  box.hidden = !S.pending.length;
  $("#clip").classList.toggle("on", S.pending.length > 0);
  box.querySelectorAll("[data-rm]").forEach((b) => (b.onclick = () => { S.pending.splice(+b.dataset.rm, 1); renderAttach(); }));
}
function bindImages() {
  $("#clip").onclick = () => $("#imgpick").click();
  $("#imgpick").onchange = async (e) => { await attachImages(e.target.files); e.target.value = ""; };
  $("#input").addEventListener("paste", async (e) => {
    const files = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file" && i.type.startsWith("image/")).map((i) => i.getAsFile()).filter(Boolean);
    if (files.length) { e.preventDefault(); await attachImages(files); }
  });
}
function respBox(msg) {
  const box = document.createElement("div");
  box.className = "resp";
  box.innerHTML = `<span class="rlabel"><img src="logo.svg" alt="">Talos · ${esc(msg.model || "")}</span><div class="think-wrap"></div><div class="md"></div><div class="rfoot"></div>`;
  $("#transcript").appendChild(box);
  fillResp(box, msg);
  return box;
}
function fillResp(box, msg, live = false) {
  const tw = box.querySelector(".think-wrap");
  if (msg.reasoning) {
    const open = tw.querySelector("details")?.open ?? live;
    const secs = msg.think_s ? ` for ${msg.think_s.toFixed(1)}s` : "";
    tw.innerHTML = `<details class="think" ${open ? "open" : ""}><summary>∴ ${live && !msg.content ? "Thinking…" : "Thought" + secs} <span class="muted">(click)</span></summary><div class="tb-body">${esc(msg.reasoning)}</div></details>`;
  } else tw.innerHTML = "";
  box.querySelector(".md").innerHTML = md(msg.content || "");
  const f = [];
  if (msg.stats?.tok_s) f.push(`${msg.stats.tok_s} tok/s`);
  if (msg.stats?.tokens) f.push(`${msg.stats.tokens} tokens`);
  if (msg.stats?.secs) f.push(`${msg.stats.secs.toFixed(1)}s`);
  if (!live) f.push(`<span class="act" data-act="copy">copy</span>`, `<span class="act" data-act="retry">retry</span>`);
  box.querySelector(".rfoot").innerHTML = f.join(" · ");
}
function renderTranscript() {
  $("#transcript").innerHTML = "";
  for (const m of S.cur.messages) {
    if (m.role === "user") userLine(m.content, m.images);
    else if (m.role === "assistant") respBox(m);
  }
  scrollEnd();
}

// ------------------------------------------------------------------------------------------- load progress
const LSPIN = ["◐", "◓", "◑", "◒"];
function lbar(f, n) { const k = Math.max(0, Math.min(n, Math.round(f * n))); return `<span class="tbar lc-bar">${"█".repeat(k)}${"░".repeat(n - k)}</span>`; }
function fmtSecs(s) { s = Math.max(0, Math.round(s || 0)); return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`; }
function renderLoad(eng) {
  if (!eng?.steps?.length || eng.kind === "vllm" || !eng.load_started) return;
  const id = "load-" + Math.round(eng.load_started * 1000);
  let card = document.getElementById(id);
  const busy = eng.state === "loading" || eng.steps.some((x) => x.id === "prefetch" && x.state === "active");
  if (!card) {
    // also show loads that finished or failed between two polls, but not old ones after a page reload
    const fresh = Date.now() / 1000 - eng.load_started < 30 && (eng.state === "error" || eng.state === "ready");
    if (!busy && !fresh) return;
    card = document.createElement("div");
    card.id = id;
    card.className = "loadcard";
    $("#transcript").appendChild(card);
  } else if (card.dataset.final === "1") return;
  const pct = Math.round((eng.progress || 0) * 100);
  const name = esc(eng.model?.name || "model");
  const spin = LSPIN[Math.floor(Date.now() / 250) % 4];
  let title;
  if (eng.state === "ready") title = `<span class="okc">✓</span> ${name} is ready <span class="dimtxt">· loaded in ${fmtSecs(eng.loaded_at - eng.load_started)} · type a message</span>`;
  else if (eng.state === "error") title = `<span class="errc">✗</span> Couldn't load ${name}`;
  else if (eng.state === "loading") title = `${spin} Loading ${name} <span class="dimtxt">${pct}% · ${fmtSecs(Date.now() / 1000 - eng.load_started)}</span>`;
  else title = `■ ${name} <span class="dimtxt">stopped</span>`;
  let h = `<div class="lc-title">${title}</div>`;
  if (eng.state === "loading") h += `<div class="lc-total">${lbar(eng.progress || 0, 44)} <span class="gold">${pct}%</span></div>`;
  h += eng.steps.map((x) => {
    const ico = x.kind === "fix" ? "⚕" : x.state === "done" ? "✓" : x.state === "active" ? spin : x.state === "error" ? "✗" : "○";
    const prog = x.state === "active" && x.progress != null ? ` ${lbar(x.progress, 18)} <span class="dimtxt">${Math.round(x.progress * 100)}%</span>` : "";
    return `<div class="lc-step ${x.state} ${x.kind || ""}"><span class="ico">${ico}</span> <span class="lbl">${x.kind === "fix" ? "Fixed: " : ""}${esc(x.label)}</span>${prog}${x.detail ? ` <span class="dimtxt">· ${esc(x.detail)}</span>` : ""}</div>`;
  }).join("");
  if (eng.state === "error") {
    h += `<div class="lc-err">${esc((eng.error || "").split("\n")[0])}</div>
      <div class="lc-acts"><span class="cmd" data-cmd="/doctor">/doctor</span> checks everything and fixes what it can ·
      <span class="cmd" data-cmd="/logs">/logs</span> shows the engine log</div>`;
  }
  card.innerHTML = h;
  if (!busy) card.dataset.final = "1";
  scrollEnd();
}

// ------------------------------------------------------------------------------------------- get a model in one step
const HF_RE = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/[\w.-]+\/[\w.-]+/i;
const REPO_RE = /^(?:hf\.co\/)?[A-Za-z0-9][\w.-]*\/[\w.-]+(?::[\w.-]+)?$/;
const WINPATH_RE = /^(?:[a-zA-Z]:\\|\\\\)/;
function looksLikeRef(t) {
  t = t.trim().replace(/^["']|["']$/g, "");
  if (!t || t.includes("\n")) return false;
  if (HF_RE.test(t) || /\.gguf$/i.test(t) || WINPATH_RE.test(t)) return true;
  return !/\s/.test(t) && REPO_RE.test(t);
}
async function getOrChat(text) {
  const t = text.trim().replace(/^["']|["']$/g, "");
  const sure = HF_RE.test(t) || /\.gguf$/i.test(t) || WINPATH_RE.test(t) || /gguf/i.test(t) || /:[\w.-]+$/.test(t);
  if (!sure) {  // a bare owner/name: only treat it as a model if it exists on Hugging Face
    try { await api("/api/get", { method: "POST", body: { q: t, dry: true } }); }
    catch { return send(text); }
  }
  return getModel(t);
}
async function getModel(text) {
  feed("dl", `looking up ${text}…`);
  try {
    const r = await api("/api/get", { method: "POST", body: { q: text } });
    if (r.note) feed("info", r.note);
    if (r.action === "load") feed("plan", `${r.model?.name || r.variant} is on this PC already: loading it`);
    else feed("dl", `downloading ${r.repo} · ${r.variant} (${human(r.size)}), ${r.reason}. It loads by itself when the download finishes · /downloads shows progress`);
    if (r.results?.length > 1) feed("info", "other matches: " + r.results.slice(1, 5).map((x) => x.id).join(", ") + " · /get <name> picks one");
    closeOverlay();
    poll();
    return r;
  } catch (e) { feed("error", e.message); return null; }
}
const SRC = { talos: "", added: "added", "Hugging Face cache": "HF cache" };
const srcLabel = (m) => (m.source in SRC ? SRC[m.source] : m.source);
function sourceSummary(ms) {
  const n = {};
  for (const m of ms) n[m.source] = (n[m.source] || 0) + 1;
  return Object.entries(n).map(([k, v]) => `${v} in ${k}`).join(", ");
}
const fmtParams = (n) => (!n ? "–" : n >= 1e9 ? (n / 1e9).toFixed(n >= 1e11 ? 0 : 1) + "B" : (n / 1e6).toFixed(0) + "M");
async function pickGguf() {
  feed("info", "pick a .gguf file in the Open window…");
  try {
    const r = await api("/api/models/pick", { method: "POST", body: {} });
    if (!r.path) { feed("info", "no file picked"); return null; }
    return getModel(r.path);
  } catch (e) { feed("error", e.message); return null; }
}
async function rescan(unhide = false) {
  try {
    const r = await api("/api/models/rescan", { method: "POST", body: { unhide } });
    S.models = r.models; S.lastModelsAt = Date.now(); renderBanner();
    const other = r.models.filter((m) => m.external && m.source !== "added" && m.engine !== "vllm");
    feed(other.length ? "ok" : "info", other.length
      ? `found ${other.length} GGUF model${other.length === 1 ? "" : "s"} from other apps (${sourceSummary(other)}). They run where they are: nothing is copied · /models`
      : "no GGUF models in LM Studio, Ollama, the Hugging Face cache, Jan, GPT4All or Downloads. Drop a .gguf on this window or type /open");
    if (S.ov?.kind === "models") ovModels({ tab: "installed" });
  } catch (e) { feed("error", e.message); }
}
function bindDrop() {
  let depth = 0;
  const show = (on) => document.body.classList.toggle("dropping", on);
  window.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; show(true); });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) show(false); });
  window.addEventListener("dragover", (e) => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "copy"; });
  window.addEventListener("drop", async (e) => {
    e.preventDefault(); depth = 0; show(false);
    const files = [...(e.dataTransfer?.files || [])];
    if (!files.length) {  // a link dragged from a browser tab
      const t = (e.dataTransfer?.getData("text/uri-list") || e.dataTransfer?.getData("text/plain") || "").split("\n")[0].trim();
      if (t && looksLikeRef(t)) getModel(t);
      return;
    }
    const f = files.find((x) => /\.gguf$/i.test(x.name));
    if (!f && await attachImages(files)) return;
    if (!f) { feed("warn", `${files[0].name} isn't a .gguf model or an image. Talos runs GGUF models: paste a Hugging Face link to get one`); return; }
    feed("info", `finding ${f.name} on this PC…`);
    try {
      const r = await api("/api/models/locate", { method: "POST", body: { name: f.name, size: f.size } });
      if (r.path) return getModel(r.path);
      feed("warn", `Talos couldn't tell where ${f.name} is (the window isn't told file locations). Pick it once in the Open window`);
      pickGguf();
    } catch (err) { feed("error", err.message); }
  });
}
async function showInfo(id) {
  body().innerHTML = `<div class="dimtxt">reading the GGUF header…</div>`;
  let r;
  try { r = await api("/api/models/info?id=" + encodeURIComponent(id)); }
  catch (e) { body().innerHTML = `<div class="note err">${esc(e.message)}</div>`; return; }
  const m = r.model, i = r.info;
  const base = (p) => esc(String(p).split(/[\\/]/).pop());
  const exp = i.experts ? `${i.experts} experts, ${i.experts_used} used per token · about ${fmtParams(i.active_params)} active` : "dense (no experts)";
  const mix = (i.mix || []).map((x) => `<span class="lbl">${esc(x.type)}</span><div class="bar"><i class="t-vram" style="width:${(x.share * 100).toFixed(1)}%"></i></div><span class="dimtxt">${(x.share * 100).toFixed(x.share < 0.01 ? 1 : 0)}% · ${human(x.bytes)}</span>`).join("");
  const row = (k, v) => `<span class="k">${k}</span><span>${v}</span>`;
  body().innerHTML = `<div class="ginfo">
    <div class="name" style="font-size:16px">${esc(m.name)} <span class="tag">${esc(m.quant)}</span>${m.source !== "talos" ? `<span class="tag src">${esc(srcLabel(m))}</span>` : ""}</div>
    <div class="dimtxt" style="word-break:break-all">${esc(m.path)}</div>
    <div class="kv wide" style="margin-top:10px">
      ${row("format", `GGUF v${i.gguf_version} · ${i.files} file${i.files === 1 ? "" : "s"} · ${human(m.size)}`)}
      ${row("model", `${esc(i.name)}${i.size_label ? " · " + esc(i.size_label) : ""}`)}
      ${row("arch", esc(i.arch))}
      ${row("params", `${fmtParams(i.params)}${i.lookup_params ? ` (${fmtParams(i.lookup_params)} of it is a per-layer lookup table, kept off the GPU)` : ""} · ${exp}`)}
      ${row("quant", `${esc(i.quant || m.quant)} · ${i.bpw ?? "–"} bits per weight`)}
      ${row("layers", i.layers || "–")}
      ${row("context", `${ktok(i.ctx_train)} tokens trained`)}
      ${row("vocab", (i.vocab || 0).toLocaleString() + " tokens")}
      ${row("template", i.chat_template ? "built in" : "none in the file (llama.cpp falls back to ChatML)")}
      ${row("vision", m.mmproj ? "yes · " + base(m.mmproj) + " (send images with + image, Ctrl+V or drag and drop)" : "no (text only)")}
      ${row("drafter", m.drafter ? base(m.drafter) + " (speculative decoding)" : "none")}
      ${i.license ? row("license", esc(i.license)) : ""}${i.quantized_by ? row("quantized", esc(i.quantized_by)) : ""}
    </div>
    <div class="sec" style="margin-top:12px">Weight types</div><div class="tiers">${mix}</div>
    <div class="toolbar" style="margin-top:14px"><button class="btn big" id="gi-load">Load</button><button class="btn sec2" id="gi-plan">⚙ Load settings</button><button class="btn sec2" id="gi-reveal">Show in folder</button><button class="btn sec2" id="gi-back">Back</button></div>
  </div>`;
  $("#gi-load").onclick = () => loadModel(m.id);
  $("#gi-plan").onclick = () => openOverlay("engine", { planFor: m.id });
  $("#gi-back").onclick = () => ovModels({ tab: "installed" });
  $("#gi-reveal").onclick = () => api("/api/models/reveal", { method: "POST", body: { id: m.id } }).catch((e) => toast(e.message, true));
}
// ------------------------------------------------------------------------------------------- updates
function updateLine(u) {
  const ch = (u.channels || []).find((c) => c.id === u.channel) || {};
  const src = u.token_source_text ? ` · using ${u.token_source_text}` : "";
  return `${ch.label || u.channel} channel · github.com/${u.repo}${src}`;
}
async function updateCmd(arg) {
  let u;
  try {
    if (["main", "dev", "auto"].includes(arg)) u = await api("/api/update", { method: "POST", body: { action: "channel", channel: arg === "auto" ? "" : arg } });
    else { feed("info", "asking GitHub for the newest Talos…"); u = await api("/api/update", { method: "POST", body: { action: "check" } }); }
  } catch (e) { return feed("error", e.message); }
  if (u.error) feed("error", u.error);
  else if (u.available) {
    feed("ok", `Talos ${u.latest.version} is out (you have ${u.current})${u.downgrade ? " · an older build: you're switching channel" : ""}`);
    const notes = (u.latest.notes || "").split("\n").filter((l) => l.trim()).slice(0, 6);
    for (const l of notes) feed("info", "  " + l.slice(0, 140));
  } else if (u.latest) feed("ok", `Talos ${u.current} is up to date`);
  else feed("info", `no release on this channel yet · you have Talos ${u.current}`);
  feed("info", updateLine(u));
  if (!u.available) return;
  if (!["now", "install", "yes"].includes(arg)) {
    const d = document.createElement("div");
    d.className = "feed";
    d.innerHTML = `  ┊ <span class="ico">⇡</span> <span class="cmd" data-cmd="/update now">install it now</span> <span class="dimtxt">· Talos closes, installs it and opens again (about a minute)</span>`;
    $("#transcript").appendChild(d); scrollEnd();
    return;
  }
  if (!u.can_install) return feed("warn", "this copy runs from source: git pull updates it");
  try { await api("/api/update", { method: "POST", body: { action: "install" } }); }
  catch (e) { return feed("error", e.message); }
  feed("dl", `downloading Talos ${u.latest.version}… (progress in the top bar)`);
  for (let i = 0; i < 1800; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    let s;
    try { s = await api("/api/update"); } catch { return; }  // Talos is closing for the installer
    if (s.error) return feed("error", s.error);
    if (s.state === "installing") return feed("ok", `installing Talos ${u.latest.version}: this window closes and Talos opens again on the new version`);
    if (s.state === "idle" && !s.available) return;
  }
}

async function doctor(fix = true) {
  feed("info", fix ? "checking everything and fixing what Talos can…" : "checking everything…");
  try {
    const r = await api("/api/doctor", { method: fix ? "POST" : "GET" });
    for (const c of r.checks) feed(c.ok ? "ok" : c.fixed ? "fix" : "error", `${c.name}: ${c.detail}${c.fixed ? " → " + c.fixed : ""}`);
    const bad = r.checks.filter((c) => !c.ok && !c.fixed).length;
    feed(bad ? "warn" : "ok", bad ? `${bad} thing(s) need you: see the ✗ lines above` : "all good");
    poll();
  } catch (e) { feed("error", e.message); }
}
function showGuide() {
  const d = document.createElement("div");
  d.className = "loadcard guide";
  d.innerHTML = `<div class="lc-title">Talos in 4 steps</div>
    <div class="lc-step"><span class="ico">1</span> <b>Get a model.</b> Paste a Hugging Face link or a model name into the message box and press Enter,
      or click <span class="cmd" data-cmd="/get bartowski/granite-3.1-1b-a400m-instruct-GGUF">the 0.8 GB starter model</span>.
      Talos picks the version that fits your PC.</div>
    <div class="lc-step"><span class="ico">2</span> <b>Wait for it.</b> The download shows at the bottom right; the model loads by itself
      when it finishes, with each loading step ticked off here.</div>
    <div class="lc-step"><span class="ico">3</span> <b>Chat.</b> Type a message and press Enter. Shift+Enter adds a new line.</div>
    <div class="lc-step"><span class="ico">4</span> <b>Something wrong?</b> Type <span class="cmd" data-cmd="/doctor">/doctor</span>. Talos checks the engine,
      GPU, disk, downloads and model, and fixes what it can.</div>
    <div class="lc-step dimtxt">Have .gguf files already? Talos lists the ones in LM Studio, Ollama, the Hugging Face cache, Jan, GPT4All and Downloads
      by itself (<span class="cmd" data-cmd="/models">/models</span>). For any other one: drop it on this window, type <span class="cmd" data-cmd="/open">/open</span>, or paste its path.
      Want other apps to use it? <span class="cmd" data-cmd="/server">/server</span>. Every command: <span class="cmd" data-cmd="/help">/help</span>.</div>
    <div class="lc-step"><a href="/guide.html" target="_blank" rel="noopener">Open the full setup guide ↗</a> <span class="dimtxt">install, giant models, other apps, troubleshooting</span></div>`;
  $("#transcript").appendChild(d);
  scrollEnd();
}

// ------------------------------------------------------------------------------------------- chat
async function send(text) {
  const eng = S.status?.engine;
  if (!eng || eng.state !== "ready") {
    feed("warn", eng?.state === "loading" ? "the model is still loading…" : "no model loaded. Use /models to download or /load to start one.");
    return;
  }
  if (S.busy) return;
  const images = S.pending.splice(0);
  if (images.length && !eng.vision) {
    S.pending = images;
    feed("warn", visionHint());
    return;
  }
  renderAttach();
  if (!text && images.length) text = images.length > 1 ? "Describe these images." : "Describe this image.";
  const m = { role: "user", content: text };
  if (images.length) m.images = images;
  S.cur.messages.push(m);
  if (!S.cur.title) S.cur.title = text.slice(0, 48).replace(/\s+/g, " ");
  saveSessions();
  userLine(text, images);
  await generate();
}

async function generate() {
  S.busy = true;
  const msgs = [];
  const sys = S.cur.system || S.settings?.system_prompt;
  if (sys) msgs.push({ role: "system", content: sys });
  for (const m of S.cur.messages) {
    if (m.images?.length) {  // OpenAI-style parts; llama.cpp's server feeds them to the vision projector
      msgs.push({ role: m.role, content: [{ type: "text", text: m.content }, ...m.images.map((im) => ({ type: "image_url", image_url: { url: im.url || im.thumb } }))] });
    } else msgs.push({ role: m.role, content: m.content });
  }
  const msg = { role: "assistant", content: "", reasoning: "", model: S.status?.engine?.model?.name || "" };
  const spin = document.createElement("div");
  spin.className = "feed spin";
  $("#transcript").appendChild(spin);
  const face = FACES[Math.floor(Math.random() * FACES.length)], verb = VERBS[Math.floor(Math.random() * VERBS.length)];
  const t0 = performance.now();
  let tFirst = null, tThinkEnd = null, box = null, n = 0;
  const tick = setInterval(() => {
    if (!box) spin.innerHTML = `  ${SPIN[n++ % 4]} <span class="lbl">${face}</span> ${verb}... <span class="muted">(${((performance.now() - t0) / 1000).toFixed(1)}s)</span>`;
  }, 120);
  S.abort = new AbortController();
  const body = { messages: msgs, stream: true };
  if (S.settings?.temperature != null && S.settings.temperature !== "") body.temperature = Number(S.settings.temperature);
  let usage = null, timings = null;
  try {
    const r = await fetch("/v1/chat/completions", { method: "POST", headers: { "Content-Type": "application/json", "X-Talos-Client": "window" }, body: JSON.stringify(body), signal: S.abort.signal });
    if (!r.ok) { const e = await r.json().catch(() => ({})); throw new Error(e.error?.message || r.statusText); }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "", lastPaint = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch { continue; }
        if (j.usage) usage = j.usage;
        if (j.timings) timings = j.timings;
        const d = j.choices?.[0]?.delta || {};
        const rc = d.reasoning_content ?? d.reasoning;
        if (rc) { msg.reasoning += rc; if (!tFirst) tFirst = performance.now(); }
        if (d.content) {
          if (!tThinkEnd && msg.reasoning) { tThinkEnd = performance.now(); msg.think_s = (tThinkEnd - t0) / 1000; }
          msg.content += d.content;
          if (!tFirst) tFirst = performance.now();
        }
        if ((rc || d.content) && !box) { spin.remove(); box = respBox(msg); }
      }
      if (box && performance.now() - lastPaint > 60) { fillResp(box, msg, true); lastPaint = performance.now(); scrollEnd(); }
    }
  } catch (e) {
    if (e.name !== "AbortError") feed("error", e.message);
    else feed("info", "stopped");
  } finally {
    clearInterval(tick);
    spin.remove();
    S.busy = false;
    S.abort = null;
  }
  const secs = (performance.now() - t0) / 1000;
  msg.stats = {
    tok_s: timings?.predicted_per_second ? +timings.predicted_per_second.toFixed(2) : (usage?.completion_tokens && tFirst ? +((usage.completion_tokens) / ((performance.now() - tFirst) / 1000)).toFixed(2) : null),
    tokens: usage?.completion_tokens || timings?.predicted_n || null, secs,
  };
  if (msg.content || msg.reasoning) {
    S.cur.messages.push(msg);
    saveSessions();
    if (!box) box = respBox(msg);
    fillResp(box, msg, false);
  }
  scrollEnd();
  poll();
}

// ------------------------------------------------------------------------------------------- commands
async function runCommand(line) {
  const [cmd, ...rest] = line.trim().split(/\s+/);
  const arg = rest.join(" ");
  switch (cmd) {
    case "/help": return openOverlay("help");
    case "/models": return openOverlay("models", { tab: arg || "installed" });
    case "/search": return openOverlay("models", { tab: "search", q: arg });
    case "/discover": return openOverlay("models", { tab: "discover" });
    case "/abliterated": case "/uncensored": return openOverlay("models", { tab: "abliterated" });
    case "/download": {
      if (!arg) return openOverlay("models", { tab: "featured" });
      const [repo, quant] = rest;
      if (!quant) return openOverlay("models", { tab: "repo", repo });
      try { await api("/api/download", { method: "POST", body: { repo, variant: quant } }); feed("dl", `queued ${repo} · ${quant}`); poll(); }
      catch (e) { feed("error", e.message); }
      return;
    }
    case "/load": return loadModel(arg);
    case "/get": case "/pull": case "/add": return arg ? getModel(arg) : openOverlay("models", { tab: "get" });
    case "/open": case "/browse": return arg ? getModel(arg) : pickGguf();
    case "/info": case "/gguf": {
      const m = arg ? S.models.find((x) => x.id === arg || x.name === arg || x.id.toLowerCase().includes(arg.toLowerCase())) : S.status?.engine?.model;
      if (!m) { feed("warn", arg ? `no model matches ${arg} · /models lists them` : "load a model first, or give a name: /info <model>"); return; }
      return openOverlay("models", { tab: "info", id: m.id });
    }
    case "/rescan": return rescan(arg === "all");
    case "/image": case "/img": return $("#imgpick").click();
    case "/doctor": case "/fix": return doctor(arg !== "check");
    case "/update": case "/upgrade": return updateCmd(arg.trim().toLowerCase());
    case "/guide": case "/setup": case "/start": return showGuide();
    case "/serve": return serveVllm(arg);
    case "/unload": await api("/api/unload", { method: "POST" }); feed("info", "model unloaded"); return poll();
    case "/plan": return openOverlay("engine", { planFor: arg || null });
    case "/engine": return openOverlay("engine");
    case "/downloads": return openOverlay("downloads");
    case "/monitor": case "/top": case "/resources": {
      openOverlay("monitor", { tab: cmd === "/resources" || arg === "resources" ? "resources" : "users" });
      return;
    }
    case "/server": case "/api": {
      if (arg === "start" || arg === "stop") {
        try { const s = await api("/api/server", { method: "POST", body: { action: arg } }); feed(s.running ? "ok" : "info", s.running ? `local server running at ${s.url}` : s.error || "local server stopped"); }
        catch (e) { feed("error", e.message); }
        return poll();
      }
      return openOverlay("server");
    }
    case "/gpu": case "/backend": case "/hw": return openOverlay("gpu");
    case "/settings": case "/config": return openOverlay("settings");
    case "/token": return openOverlay("settings", { focus: "token" });
    case "/logs": return openOverlay("logs");
    case "/new": case "/reset": newSession(); renderTranscript(); return feed("info", "new chat");
    case "/history": return openOverlay("history");
    case "/title": S.cur.title = arg; saveSessions(); return renderStatus();
    case "/clear": $("#transcript").innerHTML = ""; return;
    case "/undo": {
      while (S.cur.messages.length && S.cur.messages[S.cur.messages.length - 1].role === "assistant") S.cur.messages.pop();
      if (S.cur.messages.length) S.cur.messages.pop();
      saveSessions(); return renderTranscript();
    }
    case "/retry": {
      if (S.cur.messages.at(-1)?.role === "assistant") S.cur.messages.pop();
      saveSessions(); renderTranscript(); return generate();
    }
    case "/system": S.cur.system = arg; saveSessions(); return feed("info", arg ? "system prompt set for this chat" : "system prompt cleared");
    case "/ctx": await saveSetting({ ctx: parseInt(arg, 10) || 16384 }); return feed("info", `default context ${arg}; reload the model to apply`);
    case "/users": if (!arg) return openOverlay("monitor", { tab: "users" }); await saveSetting({ users: Math.max(1, parseInt(arg, 10) || 1) }); return feed("info", `serving ${arg} concurrent user(s) on next load`);
    case "/skin": {
      const s = SKINS.includes(arg) ? arg : SKINS[(SKINS.indexOf(S.settings?.skin) + 1) % SKINS.length];
      document.documentElement.dataset.skin = s; await saveSetting({ skin: s }); return feed("info", `skin: ${s}`);
    }
    case "/copy": {
      const last = [...S.cur.messages].reverse().find((m) => m.role === "assistant");
      if (last) { await navigator.clipboard.writeText(last.content); toast("copied"); }
      return;
    }
    case "/export": {
      const text = S.cur.messages.map((m) => (m.role === "user" ? "## You\n\n" : "## Talos\n\n") + m.content).join("\n\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
      a.download = (S.cur.title || "talos-chat").replace(/[^\w-]+/g, "_") + ".md";
      a.click(); return;
    }
    default: return feed("warn", `unknown command ${cmd} · /help lists them`);
  }
}

async function saveSetting(obj) {
  S.settings = await api("/api/settings", { method: "POST", body: obj });
}

async function loadModel(id, options, extra = {}) {
  if (!id) return openOverlay("models", { tab: "installed" });
  if (S.models.some((m) => m.id === id && m.engine === "vllm")) return serveVllm(id);
  try {
    await api("/api/load", { method: "POST", body: { model: id, engine: "llamacpp", options, ...extra } });
    feed("plan", `loading ${id}…`);
    closeOverlay();
    poll();
  } catch (e) { feed("error", e.message); toast(e.message, true); }
}
async function serveVllm(repo, options) {
  if (!repo) return openOverlay("gpu");
  try {
    await api("/api/load", { method: "POST", body: { model: repo, engine: "vllm", options } });
    feed("plan", `starting vLLM for ${repo}…`);
    closeOverlay();
    poll();
  } catch (e) { feed("error", e.message); toast(e.message, true); }
}

// ------------------------------------------------------------------------------------------- overlays
function openOverlay(kind, opts = {}) {
  S.ov = { kind, ...opts };
  clearInterval(S.ovTimer);
  $("#overlay").hidden = false;
  $("#ov-tabs").innerHTML = "";
  const titles = { models: "Models", engine: "Engine", downloads: "Downloads", gpu: "GPUs & backends", settings: "Settings", logs: "Backend log", help: "(•̀ᴗ•́)و Commands", history: "Chats", server: "Local server · OpenAI-compatible API", monitor: "Monitor · users and resources" };
  $("#ov-title").textContent = titles[kind] || kind;
  ({ models: ovModels, engine: ovEngine, downloads: ovDownloads, gpu: ovGpu, settings: ovSettings, logs: ovLogs, help: ovHelp, history: ovHistory, server: ovServer, monitor: ovMonitor }[kind])(opts);
}
function closeOverlay() { $("#overlay").hidden = true; clearInterval(S.ovTimer); S.ov = null; $("#input").focus(); }
function tabs(list, cur, onPick) {
  $("#ov-tabs").innerHTML = list.map(([k, l]) => `<button data-tab="${k}" class="${k === cur ? "on" : ""}">${l}</button>`).join("");
  $$("#ov-tabs button").forEach((b) => (b.onclick = () => onPick(b.dataset.tab)));
}
const body = () => $("#ov-body");

// ---- models
async function ovModels(o) {
  const tab = o.tab || (S.models.some((m) => m.complete) ? "installed" : "get");
  tabs([["get", "Get any model"], ["installed", "On this PC"], ["featured", "Featured MoE"], ["abliterated", "Abliterated"], ["discover", "Discover"], ["search", "Search HF"]], tab === "repo" ? "" : tab === "info" ? "installed" : tab, (t) => ovModels({ tab: t }));
  if (tab === "repo") return showRepo(o.repo);
  if (tab === "get") return showGet(o.q);
  if (tab === "info") return showInfo(o.id);
  body().innerHTML = `<div class="dimtxt">loading…</div>`;
  if (tab === "installed") {
    await refreshModels();
    const ms = S.models;
    const other = ms.filter((m) => m.external && m.source !== "added" && m.engine !== "vllm");
    const isV = (m) => m.engine === "vllm";
    let h = `<div class="toolbar"><button class="btn" id="pickb">Open a .gguf…</button><input class="in" id="imp" placeholder="…or paste the path of a .gguf file or folder" style="flex:1"><button class="btn sec2" id="impb">Add</button><button class="btn sec2" id="rescanb" title="look again in LM Studio, Ollama, the Hugging Face cache, Jan, GPT4All and Downloads">Rescan</button></div>`;
    h += `<div class="dimtxt" style="margin:-4px 0 8px">Tip: drop a .gguf file anywhere on this window, or double-click one in File Explorer.</div>`;
    if (other.length) h += `<div class="note">Found ${other.length} GGUF model${other.length === 1 ? "" : "s"} from other apps (${esc(sourceSummary(other))}). Talos runs them where they are: nothing is copied or downloaded again, and Hide only takes them off this list.</div>`;
    if (S.status?.hidden_models) h += `<div class="dimtxt">${S.status.hidden_models} hidden · <span class="cmd" id="unhideb">show them again</span></div>`;
    h += ms.length ? `<div class="rows">` + ms.map((m) => `<div class="row mrow">
      <div><div class="name" data-meta="${esc(m.quant)} · ${human(m.size)}">${esc(m.name)}${m.source !== "talos" ? `<span class="tag src">${esc(srcLabel(m))}</span>` : ""}${isV(m) ? '<span class="tag" title="a safetensors model: Load serves it with vLLM">vLLM</span>' : ""}${m.mmproj ? '<span class="tag">vision</span>' : ""}${m.drafter ? '<span class="tag">drafter</span>' : ""}</div><div class="sub" title="${esc(m.path)}">${esc(m.repo || m.path)}</div></div>
      <div class="lbl">${esc(m.quant)}</div><div class="dimtxt">${human(m.size)}${m.parts > 1 ? ` · ${m.parts} parts` : ""}</div>
      <div class="acts">${isV(m) ? `<button class="btn" data-serve="${esc(m.id)}" title="serve it with vLLM">Load</button>` : m.complete ? `<button class="btn" data-load="${esc(m.id)}">Load</button><button class="btn sec2" data-plan="${esc(m.id)}" title="every load option, like LM Studio, saved for this model">⚙ Settings</button><button class="btn sec2" data-info="${esc(m.id)}">Info</button>` : `<span class="warntxt">${m.downloading ? "downloading…" : "parts missing"}</span>`}${m.external ? `<button class="btn sec2" data-hide="${esc(m.id)}" data-name="${esc(m.name)}" data-src="${esc(m.source)}">Hide</button>` : `<button class="btn danger" data-del="${esc(m.id)}">Delete</button>`}</div></div>`).join("") + `</div>`
      : `<div class="note">No models on this PC yet. Click <b>Open a .gguf…</b> if you have one, or open <span class="cmd" data-tab-go="get">Get any model</span> to download one (DeepSeek-V4.1-Flash-1214 is under <span class="cmd" data-tab-go="featured">Featured MoE</span>).</div>`;
    body().innerHTML = h;
    $("#pickb").onclick = () => pickGguf();
    $("#rescanb").onclick = () => rescan(false);
    if ($("#unhideb")) $("#unhideb").onclick = () => rescan(true);
    $("#impb").onclick = async () => {
      try { const m = await api("/api/models/import", { method: "POST", body: { path: $("#imp").value } }); toast(`added ${m.name}`); ovModels({ tab: "installed" }); }
      catch (e) { toast(e.message, true); }
    };
    $("#imp").onkeydown = (e) => { if (e.key === "Enter") $("#impb").click(); };
    $$("[data-info]").forEach((b) => (b.onclick = () => ovModels({ tab: "info", id: b.dataset.info })));
    $$("[data-hide]").forEach((b) => (b.onclick = async () => {
      const from = b.dataset.src === "added" ? "" : ` (it belongs to ${b.dataset.src})`;
      if (!confirm(`Hide ${b.dataset.name} from Talos? The file stays where it is${from}. Talos never deletes files outside its own folder.`)) return;
      try { await api("/api/models/delete", { method: "POST", body: { id: b.dataset.hide } }); toast("hidden"); await poll(); ovModels({ tab: "installed" }); }
      catch (e) { toast(e.message, true); }
    }));
    $$("[data-load]").forEach((b) => (b.onclick = () => loadModel(b.dataset.load)));
    $$("[data-serve]").forEach((b) => (b.onclick = () => serveVllm(b.dataset.serve)));
    $$("[data-plan]").forEach((b) => (b.onclick = () => openOverlay("engine", { planFor: b.dataset.plan })));
    $$("[data-del]").forEach((b) => (b.onclick = async () => {
      if (!confirm(`Delete ${b.dataset.del} from disk? This cannot be undone.`)) return;
      try { await api("/api/models/delete", { method: "POST", body: { id: b.dataset.del } }); toast("deleted"); ovModels({ tab: "installed" }); }
      catch (e) { toast(e.message, true); }
    }));
    $$("[data-tab-go]").forEach((b) => (b.onclick = () => ovModels({ tab: b.dataset.tabGo })));
  } else if (tab === "featured") {
    const d = await api("/api/catalog");
    body().innerHTML = `<div class="dimtxt" style="margin-bottom:10px">Curated large mixture-of-experts models · this machine: ${esc(d.hardware)}</div><div class="cards">` +
      d.models.map((m) => `<div class="card ${m.featured ? "feat" : ""}" data-repo="${esc(m.repo)}"><h3>${esc(m.name)}${m.new ? '<span class="tag new">NEW</span>' : ""}<span class="tag moe">MoE</span></h3>
      <div class="dimtxt">${m.params ? fmtB(m.params) + " params" : ""}${m.active ? " · " + m.active + "B active" : ""}${m.released ? " · " + esc(m.released) : ""} · ${esc(m.license || "")}</div>
      <p>${esc(m.blurb || "")}</p><p class="lbl">${esc(m.repo)}</p>
      ${(m.abliterated || []).length ? `<p><span class="chip abl" data-abl="${esc(m.abliterated[0])}" title="${esc(m.abliterated[0])}">⊘ abliterated version</span></p>` : ""}</div>`).join("") + `</div>`;
    $$(".card[data-repo]").forEach((c) => (c.onclick = () => ovModels({ tab: "repo", repo: c.dataset.repo })));
    $$("[data-abl]").forEach((c) => (c.onclick = (e) => { e.stopPropagation(); ovModels({ tab: "repo", repo: c.dataset.abl }); }));
  } else if (tab === "abliterated") {
    const d = await api("/api/abliterated" + (o.refresh ? "?refresh=1" : ""));
    const ago = (m) => (m.age_days < 1 ? "today" : Math.round(m.age_days) + "d ago");
    let h = `<div class="note">Abliterated models are community fine-tunes with the model's refusal behaviour removed. They are not
      made by the original labs: answers can be less careful and quality varies by uploader. Each keeps its base model's license.</div>`;
    h += `<div class="sec">Abliterated builds of the featured models <span class="dimtxt">· ${esc(d.hardware)}</span></div><div class="cards">` +
      d.curated.map((m) => `<div class="card" data-repo="${esc(m.repo)}"><h3>${esc(m.of)}<span class="tag abl">abliterated</span><span class="tag moe">MoE</span></h3>
        <div class="dimtxt">${m.params ? fmtB(m.params) + " params" : ""}${m.active ? " · " + m.active + "B active" : ""}</div>
        <p class="lbl">${esc(m.repo)}</p><p class="dimtxt">original: ${esc(m.of_repo)}</p></div>`).join("") + `</div>`;
    h += `<div class="toolbar" style="margin-top:16px"><span class="sec" style="margin:0">Live from Hugging Face</span>
      <span class="dimtxt">abliterated / uncensored / heretic GGUF builds, newest builds of featured models first${d.error ? " · offline: " + esc(d.error) : ""}</span>
      <label class="dimtxt" style="margin-left:auto"><input type="checkbox" id="moeonly" ${o.all ? "" : "checked"}> MoE only</label>
      <button class="btn sec2" id="rf">Refresh</button></div><div class="rows">` +
      d.live.filter((m) => o.all || m.moe).map((m) => `<div class="row" style="grid-template-columns: 1fr 120px 90px 80px" data-repo="${esc(m.id)}">
        <div><div class="name">${esc(m.id)}${m.new ? '<span class="tag new">NEW</span>' : ""}${m.moe ? '<span class="tag moe">MoE</span>' : ""}</div>
        <div class="sub">${m.of ? "of " + esc(m.of) : esc(m.base || "")}${(m.downloads || 0) < 100 ? ' · <span class="warntxt">brand new, few downloads yet</span>' : ""}</div></div>
        <div class="dimtxt">${(m.downloads || 0).toLocaleString()} dl</div><div class="dimtxt">♥ ${m.likes || 0}</div><div class="dimtxt">${ago(m)}</div></div>`).join("") + `</div>`;
    body().innerHTML = h;
    $("#rf").onclick = () => ovModels({ tab: "abliterated", refresh: true, all: o.all });
    $("#moeonly").onchange = (e) => ovModels({ tab: "abliterated", all: !e.target.checked });
    $$("#ov-body [data-repo]").forEach((r) => (r.onclick = () => ovModels({ tab: "repo", repo: r.dataset.repo })));
  } else if (tab === "discover") {
    const d = await api("/api/discover" + (o.refresh ? "?refresh=1" : ""));
    body().innerHTML = `<div class="toolbar"><span class="dimtxt">Live from Hugging Face: trending and newly published GGUF MoE models${d.error ? " · offline: " + esc(d.error) : ""}</span><button class="btn sec2" id="rf">Refresh</button></div><div class="rows">` +
      d.items.map((m) => `<div class="row" style="grid-template-columns: 1fr 130px 110px 90px" data-repo="${esc(m.id)}">
        <div><div class="name">${esc(m.id)}${m.new ? '<span class="tag new">NEW</span>' : ""}</div><div class="sub">${esc(m.base || "")}</div></div>
        <div class="dimtxt">${(m.downloads || 0).toLocaleString()} dl</div><div class="dimtxt">♥ ${m.likes || 0}</div><div class="dimtxt">${m.age_days < 1 ? "today" : Math.round(m.age_days) + "d ago"}</div></div>`).join("") + `</div>`;
    $("#rf").onclick = () => ovModels({ tab: "discover", refresh: true });
    $$(".row[data-repo]").forEach((r) => (r.onclick = () => ovModels({ tab: "repo", repo: r.dataset.repo })));
  } else if (tab === "search") {
    body().innerHTML = `<div class="toolbar"><input class="in" id="q" placeholder="Search Hugging Face GGUF models (e.g. deepseek, glm, qwen4)" style="flex:1" value="${esc(o.q || "")}"><button class="btn" id="go">Search</button></div><div id="res"></div>`;
    const run = async () => {
      $("#res").innerHTML = `<div class="dimtxt">searching…</div>`;
      try {
        const d = await api("/api/search?q=" + encodeURIComponent($("#q").value));
        $("#res").innerHTML = `<div class="rows">` + d.results.map((m) => `<div class="row" style="grid-template-columns: 1fr 130px 90px" data-repo="${esc(m.id)}">
          <div><div class="name">${esc(m.id)}${m.moe ? '<span class="tag moe">MoE</span>' : ""}</div><div class="sub">${esc(m.base || "")}</div></div>
          <div class="dimtxt">${(m.downloads || 0).toLocaleString()} dl</div><div class="dimtxt">♥ ${m.likes || 0}</div></div>`).join("") + `</div>`;
        $$("#res .row[data-repo]").forEach((r) => (r.onclick = () => ovModels({ tab: "repo", repo: r.dataset.repo })));
      } catch (e) { $("#res").innerHTML = `<div class="note err">${esc(e.message)}</div>`; }
    };
    $("#go").onclick = run;
    $("#q").onkeydown = (e) => { if (e.key === "Enter") run(); };
    $("#q").focus();
    if (o.q) run();
  }
}

async function showGet(q) {
  const ex = ["unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "qwen 30b a3b", "https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF", "C:\\models\\my-model.gguf"];
  body().innerHTML = `<div class="getbox">
    <div class="sec" style="margin-top:0">Get any model in one step</div>
    <div class="toolbar"><input class="in" id="getq" style="flex:1" placeholder="Paste a Hugging Face link, type a model name, or the path of a .gguf file"><button class="btn" id="getb">Find it</button></div>
    <div class="dimtxt">Talos finds the model, picks the version that fits your PC, downloads it, and loads it when it's done.
      Repos without GGUF files are matched to a GGUF version automatically.</div>
    <div class="chips">${ex.map((x) => `<span class="chip" data-ex="${esc(x)}">${esc(x)}</span>`).join("")}</div>
    <div id="getprev"></div></div>`;
  const inp = $("#getq");
  const preview = async () => {
    const v = inp.value.trim();
    if (!v) return;
    $("#getprev").innerHTML = `<div class="dimtxt">looking up ${esc(v)}…</div>`;
    try {
      const r = await api("/api/get", { method: "POST", body: { q: v, dry: true } });
      if (r.action === "load" && !r.repo) { $("#getprev").innerHTML = ""; return getModel(v); }
      $("#getprev").innerHTML = `<div class="note">${r.note ? esc(r.note) + "<br>" : ""}<b class="gold">${esc(r.repo)}</b> · <b>${esc(r.variant)}</b> · ${human(r.size)}
          · <span class="fit ${r.fit.verdict}">● ${esc(r.fit.label)}${r.fit.tok_s ? " · ~" + r.fit.tok_s + " tok/s" : ""}</span><br>
          <span class="dimtxt">Talos picked ${esc(r.reason)}.</span></div>
        <div class="toolbar"><button class="btn" id="getgo">${r.action === "load" ? "Load it" : "Download &amp; run"}</button>
          <span class="dimtxt">or choose a version:</span>
          ${r.others.map((o) => `<span class="chip" data-q="${esc(r.repo + ":" + o.label)}" title="${esc(o.fit)}">${esc(o.label)} · ${human(o.size)}</span>`).join("")}</div>
        ${r.results?.length > 1 ? `<div class="dimtxt">Other matches: ${r.results.slice(1, 6).map((x) => `<span class="cmd" data-q="${esc(x.id)}">${esc(x.id)}</span>`).join(" · ")}</div>` : ""}`;
      $("#getgo").onclick = () => getModel(r.repo + ":" + r.variant);
      $$("#getprev [data-q]").forEach((c) => (c.onclick = () => { inp.value = c.dataset.q; preview(); }));
    } catch (e) { $("#getprev").innerHTML = `<div class="note err">${esc(e.message)}</div>`; }
  };
  $("#getb").onclick = preview;
  inp.onkeydown = (e) => { if (e.key === "Enter") preview(); };
  $$(".chips [data-ex]").forEach((c) => (c.onclick = () => { inp.value = c.dataset.ex; inp.focus(); }));
  if (q) { inp.value = q; preview(); } else inp.focus();
}

async function showRepo(repo) {
  body().innerHTML = `<div class="dimtxt">reading ${esc(repo)} from Hugging Face…</div>`;
  let d;
  try { d = await api("/api/repo?id=" + encodeURIComponent(repo)); } catch (e) { body().innerHTML = `<div class="note err">${esc(e.message)}</div>`; return; }
  const info = d.info || {}, cat = d.catalog || {};
  const base = cat.base || (info.tags || []).find((t) => t.startsWith("base_model:quantized:"))?.split(":").slice(2).join(":");
  let h = `<div class="toolbar"><button class="btn sec2" id="back">← back</button><span class="gold" style="font-size:15px">${esc(repo)}</span>
    <a class="dimtxt" href="https://huggingface.co/${esc(repo)}" target="_blank" rel="noopener">open on huggingface.co ↗</a>
    <button class="btn" id="getbest" style="margin-left:auto">Get the best version for my PC</button></div>`;
  h += `<div class="dimtxt">${info.params ? fmtB(info.params / 1e9) + " params · " : cat.params ? fmtB(cat.params) + " params · " : ""}${esc(info.license || cat.license || "")}${info.created ? " · published " + esc(info.created.slice(0, 10)) : ""}${info.gated ? ' · <span class="warntxt">gated: add your HF token in Settings</span>' : ""}</div>`;
  if (cat.blurb) h += `<div class="note">${esc(cat.blurb)}</div>`;
  const abl = d.abliterated || {};
  setTimeout(() => { const b = $("#getbest"); if (b) b.onclick = () => getModel(repo); }, 0);
  if (abl.is) h += `<div class="note">⊘ Abliterated build${abl.of ? ` of <span class="cmd" data-go-repo="${esc(abl.of.repo)}">${esc(abl.of.name)}</span>` : ""}: a community fine-tune with refusals removed, not from the original lab.</div>`;
  if (abl.versions?.length) h += `<div class="note">Also available abliterated (refusals removed): ${abl.versions.map((r) => `<span class="cmd" data-go-repo="${esc(r)}">${esc(r)}</span>`).join(", ")}</div>`;
  if (d.engram?.length) h += `<div class="note">This model ships an Engram n-gram table (inside the last split file). It is a sparse lookup: Talos keeps it memory-mapped on the SSD, so it costs disk space but almost no RAM.</div>`;
  if (d.drafters?.length) h += `<div class="note">A speculative-decoding drafter is available and is downloaded alongside (${human(d.drafters[0].size)}); Talos uses it automatically.</div>`;
  h += `<div class="rows" style="margin-top:10px">` + (d.variants.length ? d.variants.map((v) => `<div class="row" style="grid-template-columns: 150px 110px 1fr 210px">
      <div class="name">${esc(v.label)}${cat.recommend === v.label ? '<span class="tag new">PICK</span>' : ""}${v.installed ? '<span class="tag">installed</span>' : ""}</div>
      <div class="dimtxt">${human(v.size)}${v.parts > 1 ? ` · ${v.parts}p` : ""}</div>
      <div class="fit ${v.fit.verdict}">● ${esc(v.fit.label)}${v.fit.tok_s ? ` · ~${v.fit.tok_s} tok/s` : ""}</div>
      <div class="acts"><button class="btn sec2" data-rplan="${esc(v.key)}">Plan</button><button class="btn" data-dl="${esc(v.key)}" ${v.fit.verdict === "nodisk" ? "disabled" : ""}>Download</button></div></div>`).join("")
    : `<div class="note">No GGUF files in this repo.${base ? "" : ""}</div>`) + `</div>`;
  if (base || !d.variants.length) {
    const target = base || repo;
    h += `<div class="note" style="margin-top:14px">Multi-user serving: run <b class="gold">${esc(target)}</b> with vLLM (needs an NVIDIA GPU on Windows via WSL2/Docker, or AMD/Intel on Linux). <button class="btn sec2" id="vplan">Check fit for vLLM</button> <button class="btn" id="vserve">Serve with vLLM</button><div id="vres"></div></div>`;
  }
  body().innerHTML = h;
  $("#back").onclick = () => ovModels({ tab: abl.is ? "abliterated" : "featured" });
  $$("[data-go-repo]").forEach((b) => (b.onclick = () => ovModels({ tab: "repo", repo: b.dataset.goRepo })));
  $$("[data-dl]").forEach((b) => (b.onclick = async () => {
    b.disabled = true;
    try { const j = await api("/api/download", { method: "POST", body: { repo, variant: b.dataset.dl } }); toast(`downloading ${j.label}`); feed("dl", `queued ${repo} · ${j.label} (${human(j.total)})`); poll(); }
    catch (e) { toast(e.message, true); b.disabled = false; }
  }));
  $$("[data-rplan]").forEach((b) => (b.onclick = () => openOverlay("engine", { remote: { repo, variant: b.dataset.rplan } })));
  const target = base || repo;
  if ($("#vplan")) $("#vplan").onclick = async () => {
    $("#vres").innerHTML = `<div class="dimtxt">checking…</div>`;
    try {
      const p = await api("/api/vllm/plan", { method: "POST", body: { repo: target } });
      $("#vres").innerHTML = `<div class="${p.ok ? "oktxt" : "warntxt"}">${p.ok ? "✓ fits" : "✗ does not fit"} · weights ${human(p.weights)} · tensor parallel ${p.tp} · CPU offload ${p.cpu_offload_gb} GB · ~${p.max_full_seqs} full-length requests in KV</div>` + p.problems.map((x) => `<div class="muted">· ${esc(x)}</div>`).join("");
    } catch (e) { $("#vres").innerHTML = `<div class="errtxt">${esc(e.message)}</div>`; }
  };
  if ($("#vserve")) $("#vserve").onclick = () => serveVllm(target);
}

// ---- engine / plan
function layerMap(plan) {
  if (!plan.layers?.length) return "";
  const col = (t) => `var(--t-${t === "cpu" ? "ram" : t})`;
  return `<div class="layermap">` + plan.layers.map((L) => {
    const ex = Object.entries(L.experts || {});
    return `<div class="L" title="layer ${L.layer}: core ${L.core}${ex.map(([k, v]) => `, ${k.replace(/^ffn_|_exps$/g, "")} ${v}`).join("")}">
      <i style="background:${col(L.core)}"></i>${ex.map(([, v]) => `<i style="background:${col(v)};opacity:.85"></i>`).join("")}<span>${L.layer}</span></div>`;
  }).join("") + `</div><div class="legend"><span><i class="t-vram"></i>VRAM</span><span><i class="t-ram"></i>RAM</span><span><i class="t-ssd"></i>SSD stream</span><span class="muted">top cell = attention/dense, below = routed experts</span></div>`;
}
function planView(plan, args, summary) {
  const e = plan.estimate || {};
  const modeTxt = { gpu: "all on GPU", hybrid: "GPU + RAM experts", stream: "GPU + RAM + SSD streaming", cpu: "CPU only" }[plan.mode] || plan.mode;
  let h = `<div class="grid2"><div>`;
  h += `<div class="sec">Estimate</div><div><span class="big-est">~${e.tok_s}</span> <span class="dimtxt">tok/s decode</span></div>`;
  if (e.tok_s_low !== e.tok_s_high) h += `<div class="dimtxt">range ${e.tok_s_low} – ${e.tok_s_high} tok/s depending on how many experts hit the RAM cache</div>`;
  h += `<div class="dimtxt">mode: <span class="gold">${esc(modeTxt)}</span> · bottleneck: ${esc(e.bottleneck)} · ${ktok(plan.ctx)} ctx${plan.users > 1 ? " × " + plan.users + " users" : ""} · KV ${esc(plan.kv_type)} ${gb(plan.kv_bytes)}</div>`;
  if (plan.verdict) {
    const how = plan.strategy === "cache"
      ? `routed experts live in RAM; a <span class="gold">${gb(plan.moe_cache_mib * 1048576)}</span> VRAM cache keeps the hot ones on the GPU (Strata-style)${e.hit_rate ? ` · ~${Math.round(e.hit_rate * 100)}% cache hits` : ""}`
      : plan.mode === "gpu" ? "everything on the GPU" : "a fixed split: some experts on the GPU, the rest in RAM";
    const alt = Object.entries(plan.alternatives || {}).map(([k, v]) => `${k === "cache" ? "VRAM expert cache" : "fixed split"} ~${v} tok/s`).join(" · ");
    h += `<div class="note">${esc(plan.verdict)} · ${how}${alt ? `<br><span class="dimtxt">Talos compared: ${alt}, and picked the faster one.</span>` : ""}</div>`;
  }
  if (summary) h += `<div class="sec">Model</div><div class="kv"><span class="k">arch</span><span>${esc(summary.arch)} ${summary.size_label ? "· " + esc(summary.size_label) : ""}</span><span class="k">layers</span><span>${summary.layers}</span><span class="k">experts</span><span>${summary.experts ? `${summary.experts_used} of ${summary.experts} per token` : "dense"}</span><span class="k">size</span><span>${human(summary.bytes)} in ${summary.files} file(s)</span></div>`;
  h += `</div><div><div class="sec">Memory tiers</div>${tierBars(plan.tiers, plan.budgets)}`;
  h += `<div class="dimtxt" style="margin-top:6px">active weights per token ≈ ${human(e.active_bytes)}${plan.tiers.sparse ? ` · sparse table ${gb(plan.tiers.sparse)} stays on SSD` : ""}</div></div></div>`;
  h += `<div class="sec" style="margin-top:12px">Layer map</div>${layerMap(plan)}`;
  for (const w of plan.warnings || []) h += `<div class="note warn">${esc(w)}</div>`;
  if (args?.length) h += `<div class="sec" style="margin-top:12px">llama.cpp command</div><pre class="cmdline">llama-server ${esc(args.map((a) => (/[\s|()\\]/.test(a) ? `"${a}"` : a)).join(" "))}</pre>`;
  return h;
}
function planOptsForm(o = {}) {
  const s = S.settings || {};
  return `<div class="toolbar" style="margin-top:12px"><span class="lbl">context</span><input class="in" id="po-ctx" style="width:90px" value="${o.ctx || s.ctx}">
    <span class="lbl">KV cache</span><select class="in" id="po-kv">${["auto", "f16", "q8_0", "q4_0"].map((k) => `<option ${k === (o.kv_type || s.kv_type) ? "selected" : ""}>${k}</option>`).join("")}</select>
    <span class="lbl">users</span><input class="in" id="po-users" style="width:50px" value="${o.users || s.users || 1}">
    <label class="lbl"><input type="checkbox" id="po-gpu" ${o.use_gpu === false ? "" : "checked"}> use GPU</label>
    <button class="btn sec2" id="po-re">Re-plan</button><span id="po-extra"></span></div>`;
}
const readPlanOpts = () => ({ ctx: parseInt($("#po-ctx").value, 10), kv_type: $("#po-kv").value, users: parseInt($("#po-users").value, 10) || 1, use_gpu: $("#po-gpu").checked });

// ---- load settings (LM Studio style): every llama.cpp load option, remembered per model
function msField(f, desc, val) {
  const d = desc.defaults || {}, facts = desc.facts || {};
  const saved = Object.prototype.hasOwnProperty.call(desc.saved || {}, f.key);
  const dv = d[f.key];
  let input;
  if (f.kind === "select" || f.kind === "bool") {
    const choices = f.kind === "bool" ? ["on", "off"] : f.choices.filter((c) => c !== "auto");
    const cur = f.kind === "bool" ? (val === true ? "on" : val === false ? "off" : "") : (val ?? "");
    const defTxt = f.kind === "bool" ? `default (${(dv ?? f.default) ? "on" : "off"})`
      : dv && dv !== "auto" && f.key !== "kv_type_v" ? `default (${dv})` : "auto";
    input = `<select class="in ms-f" data-k="${f.key}" data-kind="${f.kind}"><option value="">${esc(defTxt)}</option>${choices.map((c) => `<option ${c === cur ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
  } else {
    let ph = "auto";
    if (f.key === "experts_used" && facts.n_expert_used) ph = `auto (${facts.n_expert_used})`;
    else if (dv !== undefined && dv !== null && dv !== 0 && dv !== "" && f.key !== "gpu_layers") ph = `default (${dv})`;
    const max = f.max_fact ? facts[f.max_fact] : f.max;
    input = `<input class="in ms-f" data-k="${f.key}" data-kind="${f.kind}" type="number" step="${f.kind === "float" ? "any" : "1"}"${f.min !== undefined ? ` min="${f.min}"` : ""}${max ? ` max="${max}"` : ""} placeholder="${esc(ph)}" value="${val ?? ""}">`;
    if (f.max_fact && max) input += `<span class="dimtxt ms-of">/ ${max}</span>`;
    if (f.key === "ctx" && facts.n_ctx_train) input += `<span class="dimtxt ms-of">/ ${ktok(facts.n_ctx_train)}</span>`;
  }
  return `<label class="ms-row" data-help="${esc(f.help || "")}"><span class="lbl${saved ? " ms-saved" : ""}" title="${esc(f.help || "")}">${esc(f.label)}</span><span class="ms-in">${input}</span></label>`;
}
function msRead() {
  const v = {};
  $$(".ms-f").forEach((el) => {
    const raw = el.value.trim();
    if (raw === "") return;
    const kind = el.dataset.kind;
    v[el.dataset.k] = kind === "bool" ? raw === "on" : kind === "int" ? parseInt(raw, 10) : kind === "float" ? parseFloat(raw) : raw;
  });
  return v;
}
async function ovModelSettings(o) {
  const id = o.planFor;
  body().innerHTML = `<div class="dimtxt">reading the model…</div>`;
  let desc;
  try { desc = await api(`/api/load-settings?model=${encodeURIComponent(id)}`, { timeout: 30000 }); }
  catch (e) { body().innerHTML = `<div class="note err">${esc(e.message)}</div>`; return; }
  const vals = o.values || desc.saved || {};
  const nSaved = Object.keys(desc.saved || {}).length;
  const groups = [];
  for (const f of desc.schema) {
    let g = groups.find((x) => x.name === f.group);
    if (!g) groups.push((g = { name: f.group, fields: [] }));
    g.fields.push(f);
  }
  body().innerHTML = `<div class="toolbar"><span class="gold">Load settings · ${esc(desc.name)}</span>
      <span class="dimtxt">${nSaved ? `${nSaved} saved setting${nSaved > 1 ? "s" : ""} for this model <span class="ms-saved"></span>` : "Talos's defaults (nothing saved for this model)"}</span></div>
    <div class="dimtxt" style="margin-bottom:8px">Empty fields are <b>auto</b>: Talos plans them for this PC. Anything you set is used as-is, and the estimate below updates as you type.</div>
    <div class="msgrid">${groups.map((g) => `<div class="msgroup"><div class="sec">${esc(g.name)}</div>${g.fields.map((f) => msField(f, desc, vals[f.key])).join("")}</div>`).join("")}</div>
    <div class="dimtxt" id="ms-hint">&nbsp;</div>
    <div class="toolbar" style="margin-top:8px"><button class="btn big" id="ms-load">Load</button>
      <label class="lbl"><input type="checkbox" id="ms-remember" checked> remember for this model</label>
      <button class="btn sec2" id="ms-save">Save without loading</button><button class="btn sec2" id="ms-reset">Reset to auto</button>
      <span class="dimtxt" id="ms-state"></span></div>
    <div id="ms-plan"><div class="dimtxt">planning…</div></div>`;
  let timer = null, seq = 0;
  const replan = async () => {
    const my = ++seq;
    $("#ms-state").textContent = "re-planning…";
    try {
      const d = await api("/api/plan", { method: "POST", body: { model: id, options: msRead(), ignore_saved: true }, timeout: 60000 });
      if (my !== seq || !$("#ms-plan")) return;
      $("#ms-plan").innerHTML = planView(d.plan, d.args, d.model);
      $("#ms-state").textContent = "";
    } catch (e) {
      if (my !== seq || !$("#ms-plan")) return;
      $("#ms-state").textContent = "";
      $("#ms-plan").innerHTML = `<div class="note err">${esc(e.message)}</div>`;
    }
  };
  $$(".ms-f").forEach((el) => {
    el.addEventListener(el.tagName === "SELECT" ? "change" : "input", () => { clearTimeout(timer); timer = setTimeout(replan, 500); });
  });
  $$(".ms-row").forEach((r) => {
    const show = () => ($("#ms-hint").textContent = r.dataset.help || "\u00a0");
    r.addEventListener("mouseenter", show);
    r.addEventListener("focusin", show);
  });
  const save = async () => {
    const r = await api("/api/load-settings", { method: "POST", body: { model: id, settings: msRead() } });
    return Object.keys(r.saved || {}).length;
  };
  $("#ms-load").onclick = async () => {
    const v = msRead();
    try { if ($("#ms-remember").checked) await save(); } catch (e) { return toast(e.message, true); }
    loadModel(id, v, { ignore_saved: true });
  };
  $("#ms-save").onclick = async () => {
    try { const n = await save(); toast(n ? `saved ${n} setting${n > 1 ? "s" : ""} for this model` : "this model is back on Talos's defaults"); ovModelSettings({ planFor: id }); }
    catch (e) { toast(e.message, true); }
  };
  $("#ms-reset").onclick = () => { $$(".ms-f").forEach((el) => (el.value = "")); replan(); toast("all fields on auto · Save or Load to keep it"); };
  replan();
}

async function ovEngine(o) {
  if (o.planFor) return ovModelSettings(o);
  if (o.remote) {
    const target = o.remote;
    body().innerHTML = `<div class="dimtxt">reading GGUF headers from Hugging Face (no weights are downloaded)…</div>`;
    try {
      const d = await api("/api/plan", { method: "POST", body: { ...target, options: o.options } });
      body().innerHTML = `<div class="gold" style="margin-bottom:8px">Plan for ${esc(d.plan.model)}</div>` + planOptsForm(o.options) + planView(d.plan, d.args, d.model);
      $("#po-re").onclick = () => ovEngine({ ...o, options: readPlanOpts() });
      $("#po-extra").innerHTML = `<button class="btn" id="po-dl">Download this variant</button>`;
      $("#po-dl").onclick = async () => {
        try { const j = await api("/api/download", { method: "POST", body: o.remote }); toast(`downloading ${j.label}`); closeOverlay(); poll(); }
        catch (e) { toast(e.message, true); }
      };
    } catch (e) { body().innerHTML = `<div class="note err">${esc(e.message)}</div>`; }
    return;
  }
  const draw = () => {
    const eng = S.status?.engine || {};
    let h = `<div class="toolbar"><span class="pill ${eng.state === "ready" ? "ok" : eng.state === "error" ? "err" : eng.state === "loading" ? "warn" : ""}">${esc(eng.state || "idle")}</span>
      <span class="gold">${esc(eng.model?.name || "no model")}</span><span class="dimtxt">${esc(eng.phase || "")}</span><div class="spacer" style="flex:1"></div>
      ${eng.state !== "idle" ? `<button class="btn danger" id="unload">Unload</button>` : ""}<button class="btn sec2" id="tologs">Logs</button></div>`;
    if (eng.error) h += `<pre class="logs" style="color:var(--err)">${esc(eng.error)}</pre>`;
    if (eng.kind === "vllm" && eng.vllm_plan) {
      const p = eng.vllm_plan;
      h += `<div class="sec">vLLM</div><div class="kv"><span class="k">launcher</span><span>${esc(eng.launcher)}</span><span class="k">weights</span><span>${human(p.weights)}</span><span class="k">tp</span><span>${p.tp}</span><span class="k">offload</span><span>${p.cpu_offload_gb} GB</span><span class="k">users</span><span>${p.users} (KV holds ~${p.max_full_seqs} full-length)</span></div>`;
      if (eng.args?.length) h += `<pre class="cmdline">${esc(eng.args.join(" "))}</pre>`;
    } else if (eng.plan) {
      if (eng.warm?.total) h += `<div class="dimtxt">RAM tier warm-up: ${gb(eng.warm.done)} / ${gb(eng.warm.total)}${eng.warm.active ? " …" : " ✓"}</div>`;
      if (eng.stats?.tok_s) h += `<div class="dimtxt">measured: <span class="gold">${eng.stats.tok_s} tok/s</span> decode${eng.stats.prompt_tok_s ? ` · ${eng.stats.prompt_tok_s} tok/s prompt` : ""}${eng.stats.draft_accept != null ? ` · drafter acceptance ${Math.round(eng.stats.draft_accept * 100)}%` : ""}</div>`;
      h += planView(eng.plan, eng.args.slice(), null);
    } else if (eng.state === "idle") {
      h += `<div class="note">No model loaded. <span class="cmd" data-go="installed">Pick an installed model</span> or <span class="cmd" data-go="featured">download one</span>.</div>`;
    }
    body().innerHTML = h;
    if ($("#unload")) $("#unload").onclick = () => runCommand("/unload");
    $("#tologs").onclick = () => openOverlay("logs");
    $$("[data-go]").forEach((b) => (b.onclick = () => openOverlay("models", { tab: b.dataset.go })));
  };
  draw();
  S.ovTimer = setInterval(draw, 1500);
}

// ---- downloads
async function ovDownloads() {
  const draw = async () => {
    let d;
    try { d = await api("/api/downloads"); } catch { return; }
    body().innerHTML = d.downloads.length ? `<div class="rows">` + d.downloads.map((j) => {
      const pct = j.total ? (j.done / j.total) * 100 : 0;
      const n = 30, f = Math.round((pct / 100) * n);
      const run = j.state === "downloading";
      const files = j.file_count > 1 ? `file ${j.file_index || 1} of ${j.file_count}` : "";
      let live = "";
      if (run && j.phase === "verifying") live = ` · <span class="dimtxt">checking ${files || "the file"} ${Math.round((j.verify || 0) * 100)}%</span>`;
      else if (run && j.phase === "downloading") live = ` · <span class="nw">${human(j.speed)}/s</span> · <span class="nw">${j.connections} connection${j.connections === 1 ? "" : "s"}</span>${j.eta != null ? ` · <span class="nw">${dur(j.eta)} left</span>` : ""}`;
      else if (run) live = ` · <span class="dimtxt">${esc(j.phase || "starting")}…</span>`;
      const where = run && files ? `${files} · ` : "";
      const fname = (j.current || "").split("/").pop();
      return `<div class="row" style="grid-template-columns: 1fr 250px">
        <div><div class="name">${esc(j.repo)} <span class="lbl">${esc(j.label)}</span></div>
        <div><span class="gold tbar">[${"█".repeat(f)}${"░".repeat(n - f)}]</span> ${pct.toFixed(1)}%</div>
        <div>${human(j.done)} / ${human(j.total)}${live}${run ? "" : ` · <span class="${j.state === "error" ? "errtxt" : j.state === "done" ? "oktxt" : "dimtxt"}">${esc(j.state)}</span>`}</div>
        ${j.error ? `<div class="errtxt">${esc(j.error)}</div>` : ""}<div class="sub">${esc(where + fname)}</div></div>
        <div class="acts">${j.state === "downloading" || j.state === "queued" ? `<button class="btn sec2" data-a="pause" data-id="${j.id}">Pause</button>` : ""}
        ${j.state === "paused" || j.state === "error" ? `<button class="btn" data-a="resume" data-id="${j.id}">Resume</button>` : ""}
        ${j.state === "done" ? `<button class="btn" data-loadrepo="${esc(j.repo)}">Load</button>` : ""}
        ${j.state !== "done" ? `<button class="btn danger" data-a="cancel" data-id="${j.id}">Cancel</button>` : ""}</div></div>`;
    }).join("") + `</div>` : `<div class="note">No downloads. Find models under <span class="cmd" data-cmd="/models featured">Featured MoE</span>.</div>`;
    $$("[data-a]").forEach((b) => (b.onclick = async () => { await api(`/api/downloads/${b.dataset.id}/${b.dataset.a}`, { method: "POST" }); draw(); }));
    $$("[data-loadrepo]").forEach((b) => (b.onclick = async () => {
      await refreshModels();
      const m = S.models.find((x) => x.repo === b.dataset.loadrepo && x.complete);
      if (m) loadModel(m.id); else toast("model not found on disk", true);
    }));
  };
  await draw();
  S.ovTimer = setInterval(draw, 1000);
}

// ---- GPU check, backends, vLLM
async function ovGpu() {
  body().innerHTML = `<div class="dimtxt">checking GPUs…</div>`;
  const [hw, be] = await Promise.all([api("/api/hardware"), api("/api/backend")]);
  let h = `<div class="sec">GPU check</div><div class="rows">` + hw.report.map((g) => `<div class="row" style="grid-template-columns: 1.4fr 90px 1fr 1.3fr">
      <div><span class="vendor ${esc(g.vendor)}">${esc((g.vendor || "").toUpperCase())}</span> <span class="name">${esc(g.name)}</span><div class="sub">${g.integrated ? "integrated (unified memory)" : "discrete"} · ${esc(g.driver || "")}${g.device ? " · " + esc(g.device) : ""}</div></div>
      <div>${g.vram_gb} GB</div>
      <div><span class="lbl">llama.cpp:</span> ${esc(g.llamacpp)}${g.llamacpp_alt ? ` <span class="muted">(or ${esc(g.llamacpp_alt)})</span>` : ""}</div>
      <div><span class="lbl">vLLM:</span> <span class="${g.vllm_ok ? "oktxt" : "muted"}">${esc(g.vllm)}</span></div></div>`).join("") + `</div>`;
  h += `<div class="sec" style="margin-top:16px">llama.cpp backend <span class="muted">(low-memory tiered engine, default)</span></div>`;
  h += be.active ? `<div>active: <span class="gold">${esc(be.active.variant)}</span> ${esc(be.active.version || "")} <span class="muted">${esc(be.active.exe)}</span></div>` : `<div class="warntxt">no backend installed</div>`;
  h += `<div class="toolbar" style="margin-top:8px"><select class="in" id="bv" style="max-width:100%;min-width:0;flex:1 1 220px">${Object.entries(be.variants).map(([k, v]) => `<option value="${k}" ${k === be.recommended ? "selected" : ""}>${k}${k === be.recommended ? " (recommended)" : ""} - ${esc(v)}</option>`).join("")}</select>
    <button class="btn" id="bi">Install / update</button><button class="btn sec2" id="bu">Check for update</button><span id="bstat" class="dimtxt"></span></div>`;
  if (be.installed?.length) h += `<div class="dimtxt">installed: ${be.installed.map((c) => `${esc(c.variant)} ${esc(c.version || "")} (${esc(c.source)})`).join(" · ")}</div>`;
  h += `<div class="dimtxt">New MoE architectures land in llama.cpp first; updating the backend is how Talos runs brand-new models.</div>`;
  h += `<div class="sec" style="margin-top:16px">vLLM <span class="muted">(multi-user serving)</span></div><div id="vl" class="dimtxt">detecting launchers (native, WSL2, Docker)…</div>`;
  body().innerHTML = h;
  const showInstall = (st) => {
    if (!st) return;
    $("#bstat").innerHTML = st.active ? `${esc(st.phase)} ${st.total ? Math.round((st.done / st.total) * 100) + "%" : ""}` : st.error ? `<span class="errtxt">${esc(st.error)}</span>` : esc(st.phase || "");
  };
  showInstall(be.install);
  $("#bi").onclick = async () => {
    try { showInstall(await api("/api/backend/install", { method: "POST", body: { variant: $("#bv").value } })); }
    catch (e) { toast(e.message, true); return; }
    clearInterval(S.ovTimer);
    S.ovTimer = setInterval(async () => {
      const b = await api("/api/backend");
      showInstall(b.install);
      if (!b.install.active) { clearInterval(S.ovTimer); if (!b.install.error) { toast("backend installed"); ovGpu(); } }
    }, 700);
  };
  $("#bu").onclick = async () => {
    const b = await api("/api/backend?check=1");
    const u = b.update || {};
    $("#bstat").innerHTML = u.error ? `<span class="errtxt">${esc(u.error)}</span>` : u.update ? `<span class="gold">update available: ${esc(u.latest)}</span> (you have ${esc(u.current || "none")})` : `up to date (${esc(u.current)})`;
  };
  try {
    const v = await api("/api/vllm");
    const yes = (x) => `<span class="oktxt">✓ ${x}</span>`, no = (x) => `<span class="muted">✗ ${x}</span>`;
    let t = `<div class="kv" style="grid-template-columns:90px 1fr">`;
    t += `<span class="k">Talos's</span><span>${v.managed ? yes(`vLLM ${esc(v.managed.version || "")}${v.managed.channel === "nightly" ? " (nightly)" : ""} · ${esc(v.targets?.[v.managed.target] || v.managed.target || "")} · ${esc(v.managed.where || "")}`) : no(v.target ? "not set up yet · <b>Set up vLLM</b> below installs it" : "no GPU here that vLLM supports")}</span>`;
    t += `<span class="k">native</span><span>${v.native ? yes("vllm " + esc(v.native.version)) : no("not on PATH")}</span>`;
    if (v.platform === "win32") t += `<span class="k">WSL2</span><span>${v.wsl ? (v.wsl.vllm ? yes(`vLLM ${esc(v.wsl.vllm)} in ${esc(v.wsl.distro)}`) : no(`${esc(v.wsl.distro)} found · no vLLM of your own in it (Set up vLLM installs Talos's)`)) : no("no WSL distro · run <code>wsl --install</code>")}</span>`;
    t += `<span class="k">Docker</span><span>${v.docker?.running ? yes("running" + (v.docker.nvidia_runtime ? " · NVIDIA runtime" : "")) : no(v.docker ? "installed but not running" : "not installed")}</span>`;
    t += `<span class="k">external</span><span>${v.external ? yes(esc(v.external)) : no("none (Settings > Serving)")}</span></div>`;
    t += `<div style="margin-top:6px">${v.launcher ? `ready via <span class="gold">${esc(v.launcher)}</span>` : `<span class="warntxt">no vLLM launcher available</span>`} · ${v.supported_gpu ? '<span class="oktxt">this machine has a vLLM-capable GPU</span>' : '<span class="muted">no vLLM-capable GPU here; llama.cpp is the right engine for this machine</span>'}</div>`;
    const tsel = Object.entries(v.targets || {}).map(([k, l]) => `<option value="${esc(k)}" ${k === (v.managed?.target || v.target || "cpu") ? "selected" : ""}>${esc(l)}</option>`).join("");
    t += `<div class="toolbar" style="margin-top:8px"><select class="in" id="vtarget" style="max-width:100%;min-width:0;flex:0 1 260px">${tsel}</select><label class="dimtxt" title="The newest build of vLLM's main branch (NVIDIA CUDA 13 and AMD ROCm). Models that came out after the last vLLM release need it." style="white-space:nowrap"><input type="checkbox" id="vnightly" ${v.channel === "nightly" ? "checked" : ""}> nightly build</label><button class="btn" id="vsetup">${v.managed ? "Reinstall vLLM" : "Set up vLLM"}</button>${v.managed ? `<button class="btn sec2" id="vremove">Remove</button>` : ""}<span class="dimtxt">${v.place ? "installs into " + esc(v.place) : v.platform === "win32" ? "needs WSL2 (wsl --install -d Ubuntu-24.04)" : ""}</span></div><div id="vsetupout"></div>`;
    t += `<div class="toolbar" style="margin-top:8px"><input class="in" id="vrepo" placeholder="owner/model to serve, e.g. Qwen/Qwen4-35B-A3B-FP8" style="flex:1"><button class="btn sec2" id="vchk">Check fit</button><button class="btn" id="vgo" ${v.launcher ? "" : "disabled"}>Serve</button></div><div id="vout"></div>`;
    $("#vl").outerHTML = `<div>${t}</div>`;
    $("#vchk").onclick = async () => {
      $("#vout").innerHTML = `<div class="dimtxt">checking…</div>`;
      try {
        const p = await api("/api/vllm/plan", { method: "POST", body: { repo: $("#vrepo").value.trim() } });
        $("#vout").innerHTML = `<div class="${p.ok ? "oktxt" : "warntxt"}">${p.ok ? "✓ fits" : "✗ does not fit"} · ${human(p.weights)} weights · tp ${p.tp} · offload ${p.cpu_offload_gb} GB · ~${p.max_full_seqs} full-length requests</div>` + p.problems.map((x) => `<div class="muted">· ${esc(x)}</div>`).join("");
      } catch (e) { $("#vout").innerHTML = `<div class="errtxt">${esc(e.message)}</div>`; }
    };
    $("#vgo").onclick = () => serveVllm($("#vrepo").value.trim());
    const gen = S.ovGen = (S.ovGen || 0) + 1;
    const showSetup = (s) => {
      const box = $("#vsetupout");
      if (!box || !s || (!s.active && !s.done && !s.error)) return;
      const icon = { done: '<span class="oktxt">✓</span>', active: '<span class="gold">◌</span>', error: '<span class="errtxt">✗</span>', skipped: '<span class="muted">–</span>' };
      let h = `<div class="steps" style="margin-top:6px">` + (s.steps || []).map((x) => `<div>${icon[x.state] || '<span class="muted">·</span>'} ${esc(x.label)}${x.detail ? ` <span class="dimtxt">· ${esc(x.detail)}</span>` : ""}</div>`).join("") + `</div>`;
      if (s.need && s.active) h += `<div class="mbar" style="margin:6px 0"><i class="c-w" style="width:${Math.min(100, (100 * (s.bytes || 0)) / s.need).toFixed(1)}%"></i></div>`;
      for (const f of s.fixes || []) h += `<div class="oktxt">⚕ Fixed: ${esc(f)}</div>`;
      if (s.error) h += `<div class="note warn">${esc(s.error)}</div>`;
      else if (s.done) h += `<div class="note ok">vLLM is ready. Pick <b>vLLM</b> in Settings → Serving engine, or serve a model above.</div>`;
      box.innerHTML = h;
    };
    const pollSetup = async () => {
      if (gen !== S.ovGen || !$("#vsetupout")) return;
      try {
        const s = await api("/api/vllm/setup");
        showSetup(s);
        if (s.active) setTimeout(pollSetup, 1000);
        else if (s.done && $("#vsetup")?.textContent === "Set up vLLM") setTimeout(() => ovGpu && ovGpu(), 1500);
      } catch (e) { /* the panel was closed */ }
    };
    $("#vsetup").onclick = async () => {
      $("#vsetup").disabled = true;
      try { showSetup(await api("/api/vllm/setup", { method: "POST", body: { target: $("#vtarget").value, channel: $("#vnightly").checked ? "nightly" : "release" } })); pollSetup(); }
      catch (e) { $("#vsetupout").innerHTML = `<div class="errtxt">${esc(e.message)}</div>`; $("#vsetup").disabled = false; }
    };
    if ($("#vremove")) $("#vremove").onclick = async () => {
      if (!confirm("Remove Talos's vLLM install? Models stay; you can set it up again any time.")) return;
      try { await api("/api/vllm/setup", { method: "POST", body: { action: "remove" } }); ovGpu && ovGpu(); }
      catch (e) { $("#vsetupout").innerHTML = `<div class="errtxt">${esc(e.message)}</div>`; }
    };
    pollSetup();
  } catch (e) { $("#vl").innerHTML = `<span class="errtxt">${esc(e.message)}</span>`; }
}

// ---- settings
async function ovSettings(opts = {}) {
  body().innerHTML = `<div class="dimtxt">loading settings…</div>`;
  let s;
  try { s = S.settings = await api("/api/settings", { timeout: 10000 }); }
  catch (e) {
    body().innerHTML = `<div class="note warn">Settings didn't load: ${esc(e.message)}. <button class="btn" id="sretry">Try again</button></div>`;
    $("#sretry").onclick = () => ovSettings(opts);
    return;
  }
  let u = null;
  try { u = await api("/api/update", { timeout: 10000 }); } catch {}
  const f = (key, label, input, help = "") => `<label for="s-${key}">${label}</label>${input}${help ? `<div class="help">${help}</div>` : ""}`;
  const txt = (k, w = "100%") => `<input class="in" id="s-${k}" style="width:${w}" value="${esc(s[k] ?? "")}">`;
  const sel = (k, opts) => `<select class="in" id="s-${k}">${opts.map((o) => `<option value="${o}" ${String(s[k]) === String(o) ? "selected" : ""}>${o}</option>`).join("")}</select>`;
  const chk = (k) => `<input type="checkbox" id="s-${k}" ${s[k] ? "checked" : ""}>`;
  const chanPick = !u ? "" : `<div class="chan">${u.channels.map((c) => `<label class="${c.id === u.channel ? "on" : ""}"><input type="radio" name="uchan" value="${c.id}" ${c.id === u.channel ? "checked" : ""}><span><b>${esc(c.label)}</b>${c.private ? " 🔒" : ""}<small>${esc(c.about)}</small></span></label>`).join("")}</div>`;
  body().innerHTML = `<div class="form">
    <div class="h" id="upd-h">Updates</div>
    <div id="updbox" class="wide"></div>
    ${f("update_channel_pick", "Channel", chanPick, u ? `this build: Talos ${esc(u.current)} from the ${esc(u.build.channel)} channel${u.build.commit ? " · " + esc(u.build.commit.slice(0, 7)) : ""}` : "")}
    ${f("github_token", "GitHub token (dev channel)", `<span class="toolbar" style="margin:0"><input class="in" id="s-github_token" type="password" autocomplete="off" style="width:300px" placeholder="${s.github_token_set ? "saved: " + esc(s.github_token) : "ghp_… (only for the dev channel)"}" value=""><button class="btn" id="tok-use">Use token</button>${s.github_token_set ? `<button class="btn" id="tok-clear">Forget it</button>` : ""}</span>`,
      "Testers added to Darker117/talos-dev: a classic token with the <i>repo</i> scope. Paste it and press <b>Use token</b> (or Enter): Talos saves it, switches to the Dev channel and checks for a build. Stored on this PC, only sent to api.github.com. A PC signed in with the GitHub CLI (gh auth login) needs none.")}
    ${f("update_check", "Look for updates every few hours", chk("update_check"), "Talos never installs by itself: it tells you, and you choose")}
    <div class="h">Serving engine</div>
    ${f("engine", "Engine", sel("engine", ["llamacpp", "vllm"]), "llama.cpp runs anything on anything (VRAM + RAM + SSD tiers). vLLM serves many users at once on a GPU server.")}
    ${f("users", "Concurrent users", txt("users", "80px"), "llama.cpp: parallel slots, each with the full context. vLLM: max concurrent sequences.")}
    ${f("ctx", "Context length", txt("ctx", "120px"))}
    ${f("kv_type", "KV cache type", sel("kv_type", ["auto", "f16", "q8_0", "q4_0"]), "auto quantises to q8_0 only when that is what makes the model fit")}
    <div class="h">Memory tiers (llama.cpp)</div>
    ${f("gpu_reserve_gb", "Keep free per GPU (GB)", txt("gpu_reserve_gb", "80px"))}
    ${f("ram_reserve_gb", "Keep free RAM (GB)", txt("ram_reserve_gb", "80px"), "0 = automatic (max of 4 GB and 12% of RAM)")}
    ${f("threads", "CPU threads", txt("threads", "80px"), "0 = one per physical core")}
    ${f("mlock", "Lock RAM tier", sel("mlock", ["auto", "on", "off"]))}
    ${f("warm_ram", "Pre-read RAM tier after load", chk("warm_ram"))}
    ${f("vision", "Use vision projectors", chk("vision"), "load the mmproj file next to a model so it can see images (needs a reload)")}
    ${f("speculative", "Use drafter models", chk("speculative"), "speculative decoding when a drafter (e.g. DeepSeek DSpark) sits next to the weights")}
    ${f("max_retries", "Auto re-plan on out-of-memory", txt("max_retries", "80px"))}
    ${f("moe_cache", "MoE expert cache in VRAM", sel("moe_cache", ["auto", "on", "off"]))}
    ${f("self_repair", "Fix load problems automatically", chk("self_repair"))}
    ${f("resume_downloads", "Resume downloads when Talos starts", chk("resume_downloads"))}
    ${f("download_connections", "Connections per download", txt("download_connections", "80px"), "1–16. 8 is fastest on Hugging Face; fewer leaves more of a slow line for everything else")}
    <div class="h">vLLM</div>
    ${f("vllm_launcher", "Launcher", sel("vllm_launcher", ["auto", "managed", "native", "wsl", "docker", "external"]), "managed = the vLLM Talos sets up (F5 → Set up vLLM); auto picks the best one available")}
    ${f("vllm_url", "External vLLM URL", txt("vllm_url"), "e.g. http://gpu-server:8000 (Talos proxies it)")}
    ${f("vllm_wsl_distro", "WSL distro", txt("vllm_wsl_distro", "200px"), "empty = default distro")}
    ${f("vllm_image", "Docker image", txt("vllm_image"), "empty = vllm/vllm-openai (NVIDIA) or rocm/vllm (AMD)")}
    ${f("vllm_gpu_util", "GPU memory utilisation", txt("vllm_gpu_util", "80px"))}
    ${f("vllm_max_seqs", "Most requests at once", txt("vllm_max_seqs", "80px"), "0 = vLLM decides from the memory it has (it batches every request that fits)")}
    ${f("vllm_kv_fp8", "FP8 KV cache", chk("vllm_kv_fp8"))}
    ${f("vllm_trust_remote_code", "Trust remote code", chk("vllm_trust_remote_code"), "only for repos you trust: runs Python from the model repo")}
    ${f("vllm_extra_args", "Extra vllm serve flags", txt("vllm_extra_args"), "e.g. --tool-call-parser hermes --enable-auto-tool-choice")}
    <div class="h">Models & Hugging Face</div>
    ${f("models_dir", "Models folder", txt("models_dir"), "now: " + esc(s.models_dir_resolved) + " · put it on your fastest NVMe drive")}
    ${f("find_other_apps", "Use GGUFs from other apps", chk("find_other_apps"), "lists models from LM Studio, Ollama, the Hugging Face cache, Jan, GPT4All and Downloads, run in place (never copied, moved or deleted)")}
    ${f("hf_token", "Hugging Face token", `<input class="in" id="s-hf_token" type="password" placeholder="${s.hf_token_set ? esc(s.hf_token) : "hf_… (only for gated repos)"}" value="">`, "stored locally; only ever sent to huggingface.co")}
    ${f("check_updates", "Check for new models & backends", chk("check_updates"))}
    ${f("auto_backend", "Set up llama.cpp for this GPU automatically", chk("auto_backend"), "first run: CUDA for NVIDIA, SYCL for Intel Arc, Vulkan for AMD")}
    ${f("autoload_last", "Load last model on start", chk("autoload_last"))}
    <div class="h">Server & look</div>
    ${f("host", "Listen address", txt("host", "200px"), "127.0.0.1 = this PC only. 0.0.0.0 shares the API on your network (set an API key). Restart to apply.")}
    ${f("port", "Port", txt("port", "100px"))}
    ${f("api_key", "API key", txt("api_key", "300px"), "required for network access: Authorization: Bearer &lt;key&gt;")}
    ${f("system_prompt", "Default system prompt", `<textarea class="in" id="s-system_prompt" rows="2" style="width:100%">${esc(s.system_prompt || "")}</textarea>`)}
    ${f("temperature", "Temperature", txt("temperature", "80px"), "empty = model default")}
    ${f("skin", "Skin", sel("skin", SKINS))}
    ${f("notify", "Desktop notifications", chk("notify"), "Linux: model ready, a load failed, an app connected (mako, dunst, swaync)")}
  </div><div class="toolbar" style="margin-top:14px"><button class="btn big" id="ssave">Save</button><span class="dimtxt">OpenAI-compatible API: http://${esc(s.host)}:${esc(s.port)}/v1</span></div>`;
  $("#ssave").onclick = async () => {
    const out = {};
    for (const el of $$("[id^=s-]")) {
      const k = el.id.slice(2);
      if (el.type === "checkbox") out[k] = el.checked;
      else if (k === "hf_token" || k === "github_token") { if (el.value) out[k] = el.value.trim(); }
      else if (k === "update_channel_pick") continue;
      else out[k] = el.value;
    }
    for (const k of ["users", "ctx", "threads", "port", "max_retries", "download_connections"]) out[k] = parseInt(out[k], 10) || 0;
    out.download_connections = Math.min(16, Math.max(1, out.download_connections || 8));
    out.users = Math.max(1, out.users); out.ctx = Math.max(512, out.ctx || 16384); out.port = out.port || 8420;
    for (const k of ["gpu_reserve_gb", "ram_reserve_gb", "vllm_gpu_util"]) out[k] = parseFloat(out[k]) || 0;
    out.vllm_max_seqs = Math.max(0, parseInt(out.vllm_max_seqs, 10) || 0);
    out.temperature = out.temperature === "" ? null : parseFloat(out.temperature);
    try { await saveSetting(out); document.documentElement.dataset.skin = S.settings.skin; toast("saved"); closeOverlay(); }
    catch (e) { toast(e.message, true); }
  };
  if (!u) return;
  const box = $("#updbox");
  const draw = (u) => {
    const lat = u.latest;
    const pr = u.progress;
    const pct = pr?.total ? Math.round((pr.done / pr.total) * 100) : 0;
    let head;
    if (u.state === "checking") head = `<span class="dimtxt">asking GitHub…</span>`;
    else if (u.error) head = `<span class="c-crit">✗ ${esc(u.error)}</span>`;
    else if (u.available) head = `<span class="uver">⇡ Talos ${esc(lat.version)} is out</span><span class="dimtxt">you have ${esc(u.current)}${u.downgrade ? " · older build: switching channel" : ""} · ${esc((lat.published || "").slice(0, 10))}</span>`;
    else if (lat) head = `<span class="c-ok">✓ Talos ${esc(u.current)} is up to date</span>`;
    else if (u.checked) head = `<span class="dimtxt">no release on this channel yet · you have ${esc(u.current)}</span>`;
    else head = `<span class="dimtxt">Talos ${esc(u.current)}</span>`;
    const btns = [`<button class="btn" id="ucheck">Check now</button>`];
    if (u.available && u.can_install && !["downloading", "installing"].includes(u.state)) btns.unshift(`<button class="btn big" id="uinstall">Install ${esc(lat.version)}</button>`);
    if (u.available && !u.can_install) btns.push(`<span class="dimtxt">source checkout: git pull updates it</span>`);
    if (lat?.url) btns.push(`<a href="${esc(lat.url)}" target="_blank" rel="noopener">release page ↗</a>`);
    box.innerHTML = `<div class="upd"><div class="uline">${head}</div>
      <div class="dimtxt" style="margin-top:4px">${esc(updateLine(u))}</div>
      ${u.available && lat.notes ? `<div class="notes">${esc(lat.notes)}</div>` : ""}
      ${u.state === "downloading" ? `<div class="ubar"><i style="width:${pct}%"></i></div><div class="dimtxt">downloading ${pct}%</div>` : ""}
      ${u.state === "installing" ? `<div class="dimtxt" style="margin-top:6px">installing: Talos closes and opens again on the new version</div>` : ""}
      <div class="toolbar" style="margin-top:8px">${btns.join("")}</div></div>`;
    $("#ucheck").onclick = async () => { draw({ ...u, state: "checking", error: null }); draw(await api("/api/update", { method: "POST", body: { action: "check" } })); };
    const ib = $("#uinstall");
    if (ib) ib.onclick = async () => {
      try { draw(await api("/api/update", { method: "POST", body: { action: "install" } })); } catch (e) { toast(e.message, true); }
      const tick = setInterval(async () => {
        if (!box.isConnected) return clearInterval(tick);
        try { const s = await api("/api/update"); draw(s); if (!["checking", "downloading"].includes(s.state)) clearInterval(tick); }
        catch { clearInterval(tick); }
      }, 700);
    };
  };
  draw(u);
  const tokIn = $("#s-github_token");
  const pickChan = (c) => $$("input[name=uchan]").forEach((r) => { r.checked = r.value === c; r.closest("label").classList.toggle("on", r.checked); });
  const useToken = async () => {
    const t = tokIn.value.trim();
    if (!t) { toast("paste the token first", true); tokIn.focus(); return; }
    draw({ ...u, state: "checking", error: null });
    try {
      await api("/api/update", { method: "POST", body: { action: "token", token: t }, timeout: 30000 });
      u = await api("/api/update", { method: "POST", body: { action: "channel", channel: "dev" }, timeout: 30000 });
      tokIn.value = "";
      tokIn.placeholder = "saved: …" + t.slice(-4);
      pickChan("dev");
      draw(u);
      toast(u.error ? "token saved, but: " + u.error : "token saved · dev channel", !!u.error);
    } catch (e) { draw(u); toast(e.message, true); }
  };
  $("#tok-use").onclick = useToken;
  tokIn.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); useToken(); } };
  const tc = $("#tok-clear");
  if (tc) tc.onclick = async () => {
    try {
      await api("/api/update", { method: "POST", body: { action: "token", token: "" }, timeout: 30000 });
      tokIn.placeholder = "ghp_… (only for the dev channel)";
      tc.hidden = true;
      toast("token forgotten");
      draw(await api("/api/update", { timeout: 10000 }));
    } catch (e) { toast(e.message, true); }
  };
  for (const r of $$("input[name=uchan]")) r.onchange = async () => {
    $$(".chan label").forEach((l) => l.classList.toggle("on", l.querySelector("input").checked));
    draw({ ...u, state: "checking", error: null });
    try {
      // a token pasted but not saved yet goes with the switch, so Dev doesn't fail for lack of it
      if (r.value === "dev" && tokIn.value.trim()) {
        await api("/api/update", { method: "POST", body: { action: "token", token: tokIn.value.trim() }, timeout: 30000 });
        tokIn.value = "";
      }
      u = await api("/api/update", { method: "POST", body: { action: "channel", channel: r.value }, timeout: 30000 });
      draw(u);
    } catch (e) { draw(u); toast(e.message, true); }
  };
  if (!u.checked && u.state !== "checking") $("#ucheck").click();
  if (opts.focus === "updates") $("#upd-h").scrollIntoView({ block: "start" });
  if (opts.focus === "token") { tokIn.scrollIntoView({ block: "center" }); tokIn.focus(); }
}

// ---- logs, help, history
async function ovLogs() {
  const draw = async () => {
    const d = await api("/api/logs?n=500");
    const pre = $("#ov-body pre");
    const atEnd = !pre || pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
    body().innerHTML = `<pre class="logs">${esc(d.lines.join("\n")) || "(empty)"}</pre>`;
    const p2 = $("#ov-body pre");
    if (atEnd) p2.scrollTop = p2.scrollHeight;
  };
  await draw();
  S.ovTimer = setInterval(draw, 1500);
}
function ovHelp() {
  body().innerHTML = `<div class="rows">` + COMMANDS.map(([c, d]) => `<div class="row" style="grid-template-columns: 160px 1fr"><span class="gold">${esc(c)}</span><span class="dimtxt">${esc(d)}</span></div>`).join("") +
    `</div><div class="note" style="margin-top:12px">Keys: <b>Enter</b> send · <b>Shift+Enter</b> newline · <b>Esc</b> stop generation / close panel · <b>Ctrl+P</b> command palette · <b>F2</b>–<b>F9</b> panels · <b>↑</b> edit last message · drop a <b>.gguf</b> on the window to run it · <b>Ctrl+V</b> or drop an image to show it to a vision model.<br>API: any OpenAI client works against the local server at <span class="gold">http://127.0.0.1:${esc(S.status?.api_server?.port || S.settings?.server_port || 1234)}/v1</span> (<span class="cmd" data-cmd="/server">/server</span>).</div>`;
}
function ovHistory() {
  body().innerHTML = `<div class="toolbar"><button class="btn" id="hnew">New chat</button></div><div class="rows">` + S.sessions.filter((s) => s.messages.length).map((s) => `<div class="row" style="grid-template-columns: 1fr 160px 80px" data-sid="${s.id}">
    <div><div class="name">${esc(s.title || "(untitled)")}</div><div class="sub">${s.messages.length} messages</div></div><div class="dimtxt">${new Date(s.created).toLocaleString()}</div>
    <div class="acts"><button class="btn danger" data-sdel="${s.id}">✕</button></div></div>`).join("") + `</div>`;
  $("#hnew").onclick = () => { runCommand("/new"); closeOverlay(); };
  $$(".row[data-sid]").forEach((r) => (r.onclick = (e) => {
    if (e.target.dataset.sdel) return;
    S.cur = S.sessions.find((s) => s.id === r.dataset.sid); saveSessions(); renderBanner(); renderTranscript(); renderStatus(); closeOverlay();
  }));
  $$("[data-sdel]").forEach((b) => (b.onclick = () => { S.sessions = S.sessions.filter((s) => s.id !== b.dataset.sdel); if (S.cur.id === b.dataset.sdel) newSession(false); saveSessions(); ovHistory(); }));
}

// ------------------------------------------------------------------------------------------- input
function slashMatches(v) {
  const word = v.split(/\s/)[0];
  return COMMANDS.filter(([c]) => c.startsWith(word));
}
function updateSlash() {
  const v = $("#input").value;
  const box = $("#slash");
  if (!v.startsWith("/") || v.includes(" ")) { box.hidden = true; return; }
  const m = slashMatches(v);
  if (!m.length) { box.hidden = true; return; }
  S.slashIdx = Math.min(S.slashIdx, m.length - 1);
  box.innerHTML = m.map(([c, d], i) => `<div class="${i === S.slashIdx ? "on" : ""}" data-c="${c}"><span class="c">${c}</span><span class="d">${esc(d)}</span></div>`).join("");
  box.hidden = false;
  $$("#slash div").forEach((d) => (d.onmousedown = (e) => { e.preventDefault(); $("#input").value = d.dataset.c + " "; box.hidden = true; $("#input").focus(); }));
}
function autosize() { const t = $("#input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, window.innerHeight * 0.4) + "px"; }

function bindInput() {
  const inp = $("#input");
  inp.addEventListener("input", () => { S.slashIdx = 0; autosize(); updateSlash(); });
  inp.addEventListener("keydown", async (e) => {
    const box = $("#slash");
    if (!box.hidden) {
      const m = slashMatches(inp.value);
      if (e.key === "ArrowDown") { S.slashIdx = (S.slashIdx + 1) % m.length; updateSlash(); e.preventDefault(); return; }
      if (e.key === "ArrowUp") { S.slashIdx = (S.slashIdx - 1 + m.length) % m.length; updateSlash(); e.preventDefault(); return; }
      if (e.key === "Tab") { inp.value = m[S.slashIdx][0] + " "; box.hidden = true; e.preventDefault(); return; }
    }
    if (e.key === "ArrowUp" && !inp.value) {
      const last = [...S.cur.messages].reverse().find((m) => m.role === "user");
      if (last) { inp.value = last.content; autosize(); e.preventDefault(); }
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && !e.altKey) {
      e.preventDefault();
      let v = inp.value.trim();
      if (!box.hidden && v.startsWith("/") && !v.includes(" ")) v = slashMatches(v)[S.slashIdx]?.[0] || v;
      if (!v && !S.pending.length) return;
      inp.value = ""; autosize(); box.hidden = true;
      if (v.startsWith("/")) await runCommand(v); else if (v && !S.pending.length && looksLikeRef(v)) await getOrChat(v); else await send(v);
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!$("#overlay").hidden) closeOverlay();
      else if (S.abort) S.abort.abort();
      else $("#slash").hidden = true;
    }
    const fk = { F2: "/models", F3: "/engine", F4: "/downloads", F5: "/gpu", F6: "/settings", F7: "/history", F8: "/server", F9: "/monitor" }[e.key];
    if (fk) { e.preventDefault(); runCommand(fk); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "p") { e.preventDefault(); palette(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") { e.preventDefault(); runCommand("/new"); }
  });
  document.addEventListener("click", (e) => {
    const c = e.target.closest("[data-cmd]");
    if (c) { e.preventDefault(); runCommand(c.dataset.cmd); return; }
    const cp = e.target.closest("pre .copy");
    if (cp) { navigator.clipboard.writeText(cp.parentElement.querySelector("code").textContent); cp.textContent = "copied"; setTimeout(() => (cp.textContent = "copy"), 1200); return; }
    const act = e.target.closest(".rfoot .act");
    if (act) {
      if (act.dataset.act === "retry") runCommand("/retry");
      if (act.dataset.act === "copy") { const box = act.closest(".resp"); navigator.clipboard.writeText(box.querySelector(".md").innerText); toast("copied"); }
    }
  });
  $("#overlay").addEventListener("mousedown", (e) => { if (e.target.id === "overlay") closeOverlay(); });
  $("#ov-close").onclick = closeOverlay;
}

function palette() {
  openOverlay("help");
  $("#ov-title").textContent = "Command palette";
  body().innerHTML = `<input class="in" id="pq" placeholder="type a command…" style="width:100%;margin-bottom:8px"><div id="pl"></div>`;
  let idx = 0;
  const draw = () => {
    const q = $("#pq").value.toLowerCase();
    const items = COMMANDS.filter(([c, d]) => (c + d).toLowerCase().includes(q));
    idx = Math.min(idx, Math.max(0, items.length - 1));
    $("#pl").innerHTML = items.map(([c, d], i) => `<div class="item ${i === idx ? "on" : ""}" data-c="${c}"><span class="gold">${c}</span><span class="dimtxt">${esc(d)}</span></div>`).join("");
    $$("#pl .item").forEach((el) => (el.onclick = () => pick(el.dataset.c)));
    return items;
  };
  const pick = (c) => {
    const needsArg = /</.test(COMMANDS.find((x) => x[0] === c)?.[1] || "");
    closeOverlay();
    if (needsArg) { $("#input").value = c + " "; $("#input").focus(); } else runCommand(c);
  };
  $("#pq").oninput = () => { idx = 0; draw(); };
  $("#pq").onkeydown = (e) => {
    const items = draw();
    if (e.key === "ArrowDown") { idx = (idx + 1) % items.length; draw(); e.preventDefault(); }
    if (e.key === "ArrowUp") { idx = (idx - 1 + items.length) % items.length; draw(); e.preventDefault(); }
    if (e.key === "Enter" && items[idx]) pick(items[idx][0]);
  };
  draw();
  $("#pq").focus();
}

// ------------------------------------------------------------------------------------------- ASCII galaxy (twilight skin)
// A spiral galaxy made of characters, slowly turning behind the terminal. Stars are projected into a
// character grid each frame; the density of a cell picks its glyph, its distance from the core its colour.
function galaxy() {
  const cv = $("#galaxy"), ctx = cv.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const RAMP = [".", ",", ":", ";", "-", "~", "=", "+", "*", "x", "%", "#", "@"];
  const COLORS = ["#f5f3ff", "#ddd6fe", "#c4b5fd", "#a78bfa", "#818cf8", "#60a5fa", "#38bdf8"];
  const ALPHA = [0, 0.3, 0.48, 0.66, 0.86];
  const TW = [".", ".", ".", "+", "*", "+", ".", "."];
  const ARMS = 3, TILT = -0.42, FLAT = 0.42, OMEGA = (2 * Math.PI) / 150;   // one turn every 2.5 minutes
  const gauss = () => (Math.random() + Math.random() + Math.random() + Math.random()) / 2 - 1;
  const stars = [];
  for (let i = 0; i < 3800; i++) {
    const r = Math.pow(Math.random(), 0.7);
    stars.push({ r: Math.abs(r + gauss() * 0.03), th: (i % ARMS) * ((2 * Math.PI) / ARMS) + r * 4.6 + gauss() * (0.1 + 0.16 * r), w: 0.6 + Math.random() * 0.6 });
  }
  for (let i = 0; i < 700; i++) stars.push({ r: Math.abs(gauss()) * 0.16, th: Math.random() * Math.PI * 2, w: 1.4 });   // bulge
  for (let i = 0; i < 900; i++) stars.push({ r: Math.pow(Math.random(), 0.6) * 0.95, th: Math.random() * Math.PI * 2, w: 0.55 });  // faint disk dust
  const field = [];
  let W = 0, H = 0, cw = 7, ch = 14, cols = 0, rows = 0, dens, rad, cx = 0, cy = 0, R = 1, last = 0;

  function size() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    W = innerWidth; H = innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const fs = W < 700 ? 10 : 12;
    ctx.font = `${fs}px "Cascadia Mono", "Cascadia Code", Consolas, "DejaVu Sans Mono", monospace`;
    ctx.textBaseline = "top";
    cw = ctx.measureText("M").width; ch = Math.round(fs * 1.2);
    cols = Math.ceil(W / cw); rows = Math.ceil(H / ch);
    dens = new Float32Array(cols * rows); rad = new Float32Array(cols * rows);
    cx = W * 0.6; cy = H * 0.5; R = Math.min(W * 0.46, H * 0.95);
    field.length = 0;
    for (let i = 0, n = Math.round((W * H) / 8000); i < n; i++) {
      field.push({ x: (Math.random() * cols) | 0, y: (Math.random() * rows) | 0, ph: Math.random(), sp: 0.12 + Math.random() * 0.45, ci: (Math.random() * COLORS.length) | 0 });
    }
    draw(performance.now());
  }

  function draw(t) {
    ctx.clearRect(0, 0, W, H);
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(TILT); ctx.scale(1, FLAT);      // soft glow under the core
    const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, R);
    glow.addColorStop(0, "rgba(196,181,253,.16)"); glow.addColorStop(0.3, "rgba(129,140,248,.07)"); glow.addColorStop(1, "rgba(96,165,250,0)");
    ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(0, 0, R, 0, Math.PI * 2); ctx.fill(); ctx.restore();

    dens.fill(0); rad.fill(0);
    const rot = (t / 1000) * OMEGA, cT = Math.cos(TILT), sT = Math.sin(TILT);
    for (const s of stars) {
      const a = s.th + rot, rr = s.r * R;
      const x0 = Math.cos(a) * rr, y0 = Math.sin(a) * rr * FLAT;
      const c = ((cx + x0 * cT - y0 * sT) / cw) | 0, r = ((cy + x0 * sT + y0 * cT) / ch) | 0;
      if (c < 0 || r < 0 || c >= cols || r >= rows) continue;
      dens[r * cols + c] += s.w; rad[r * cols + c] += s.r * s.w;
    }
    const buckets = new Map();
    const put = (key, x, y, chr) => { let b = buckets.get(key); if (!b) buckets.set(key, (b = [])); b.push(x, y, chr); };
    for (let k = 0; k < dens.length; k++) {
      const d = dens[k];
      if (d < 0.5) continue;
      const lvl = Math.min(RAMP.length - 1, Math.floor(Math.log2(1 + d) * 2.6));
      const col = Math.min(COLORS.length - 1, Math.floor((rad[k] / d) * 7.5));
      put(col * 8 + Math.min(4, 1 + (lvl >> 2)), (k % cols) * cw, ((k / cols) | 0) * ch, RAMP[lvl]);
    }
    for (const f of field) {
      const chr = TW[((((t / 1000) * f.sp + f.ph) % 1) * TW.length) | 0];
      if (dens[f.y * cols + f.x] >= 0.5) continue;
      put(f.ci * 8 + (chr === "*" ? 4 : chr === "+" ? 3 : 1), f.x * cw, f.y * ch, chr);
    }
    for (const [key, b] of buckets) {
      ctx.fillStyle = COLORS[key >> 3];
      ctx.globalAlpha = ALPHA[key & 7];
      for (let i = 0; i < b.length; i += 3) ctx.fillText(b[i + 2], b[i], b[i + 1]);
    }
    ctx.globalAlpha = 1;
  }

  function frame(t) {
    requestAnimationFrame(frame);
    if (still || document.hidden || document.documentElement.dataset.skin !== "twilight" || t - last < 90) return;
    last = t;
    draw(t);
  }
  let rs;
  addEventListener("resize", () => { clearTimeout(rs); rs = setTimeout(size, 120); });
  size();
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------------------------------- local API server
// LM Studio style: its own port, inference endpoints only, for other apps on this PC or the network.
async function ovServer() {
  let st, snip = "powershell";
  try { st = await api("/api/server"); } catch (e) { body().innerHTML = `<div class="note err">${esc(e.message)}</div>`; return; }
  const cfg = () => st.settings;
  const chk = (k) => `<input type="checkbox" data-sk="${k}" ${cfg()[k] ? "checked" : ""}>`;
  const ttl = [[0, "never"], [15, "after 15 minutes"], [30, "after 30 minutes"], [60, "after 1 hour"], [120, "after 2 hours"], [480, "after 8 hours"]];
  body().innerHTML = `<div id="sv-status"></div>
    <div class="grid2" style="margin-top:6px"><div class="form" style="grid-template-columns:190px 1fr">
      <div class="h">Settings</div>
      <label for="sv-port">Port</label><div><input class="in" id="sv-port" style="width:90px" value="${esc(cfg().server_port)}"> <span class="muted">Enter to apply</span></div>
      <label>Local network</label><div>${chk("server_lan")} <span class="muted">let phones and other PCs on your network use it</span></div>
      <label>Require API key</label><div>${chk("server_auth")} <span class="muted">recommended on a network</span></div>
      <label>API key</label><div id="sv-key"></div>
      <label>CORS</label><div>${chk("server_cors")} <span class="muted">for browser and Electron apps (web UIs, Obsidian)</span></div>
      <label>Just-in-time loading</label><div>${chk("server_jit")} <span class="muted">a request that names an installed model loads it</span></div>
      <label for="sv-ttl">Unload idle JIT model</label><div><select class="in" id="sv-ttl" data-sk="server_idle_ttl">${ttl.map(([v, l]) => `<option value="${v}" ${+cfg().server_idle_ttl === v ? "selected" : ""}>${l}</option>`).join("")}</select></div>
      <label>Start with Talos</label><div>${chk("server_autostart")}</div>
    </div><div>
      <div class="sec">Models <span class="muted" style="font-weight:400">· put the id in "model" · one runs at a time</span></div><div id="sv-models" class="rows"></div>
      <div class="sec">Endpoints</div><div class="kv" style="grid-template-columns:200px 1fr">${[
        ["GET  /v1/models", "installed models"], ["POST /v1/chat/completions", "chat, streaming, tools"], ["POST /v1/completions", "raw text completion"],
        ["POST /v1/responses", "OpenAI Responses API"], ["POST /v1/messages", "Anthropic Messages API"], ["GET  /health", "is it up"],
      ].map(([p, d]) => `<span class="acc" style="white-space:pre">${p}</span><span class="muted">${d}</span>`).join("")}</div>
    </div></div>
    <div class="toolbar" style="margin:16px 0 6px"><span class="sec" style="margin:0">Quick start</span><div class="tabs" id="sv-snips">${["powershell", "curl", "python", "javascript"].map((k) => `<button data-snip="${k}" class="${k === snip ? "on" : ""}">${k}</button>`).join("")}</div>
      <span class="muted">apps with an OpenAI or LM Studio option work too: give them the URL above</span></div>
    <div class="md"><pre><span class="lang" id="sv-lang"></span><button class="copy">copy</button><code id="sv-code"></code></pre></div>
    <div class="toolbar" style="margin:14px 0 4px"><span class="sec" style="margin:0">Connected apps</span><span class="muted">apps that used the API (this server, or /v1 on Talos's own port) · your Talos window and terminal aren't listed</span></div>
    <div id="sv-apps" style="overflow-x:auto"></div>
    <div class="toolbar" style="margin:14px 0 4px"><span class="sec" style="margin:0">Request log</span><span class="muted" id="sv-totals"></span><span style="flex:1"></span>
      <label class="lbl"><input type="checkbox" id="sv-errs"> errors only</label><button class="btn sec2" id="sv-clear">clear</button></div>
    <div class="muted" style="font-size:12px;margin-bottom:4px">Never the prompts or the answers: only who asked, for what, and how it went. Also kept in <span class="acc" id="sv-file"></span> <button class="btn sec2" id="sv-copyfile">copy path</button></div>
    <div id="sv-log" style="overflow-x:auto"></div>`;

  const send = async (payload) => {
    try { st = await api("/api/server", { method: "POST", body: payload }); draw(); poll(); return true; }
    catch (e) { toast(e.message, true); return false; }
  };
  const snippet = () => {
    const base = st.url, key = cfg().server_auth ? cfg().server_key : "";
    const mid = (st.models.find((m) => m.loaded) || st.models[0])?.id || "your-model";
    $("#sv-lang").textContent = snip;
    $("#sv-code").textContent = {
      powershell: `$body = @{\n  model    = "${mid}"\n  messages = @(@{ role = "user"; content = "Hello!" })\n} | ConvertTo-Json -Depth 5\n\n$r = Invoke-RestMethod -Uri ${base}/chat/completions -Method Post \`\n  -ContentType "application/json" -Body $body${key ? ` \`\n  -Headers @{ Authorization = "Bearer ${key}" }` : ""}\n$r.choices[0].message.content`,
      curl: `curl ${base}/chat/completions \\\n  -H "Content-Type: application/json" \\\n${key ? `  -H "Authorization: Bearer ${key}" \\\n` : ""}  -d '{"model": "${mid}", "messages": [{"role": "user", "content": "Hello!"}]}'`,
      python: `# pip install openai\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key="${key || "talos"}")\nstream = client.chat.completions.create(\n    model="${mid}",\n    messages=[{"role": "user", "content": "Hello!"}],\n    stream=True,\n)\nfor chunk in stream:\n    print(chunk.choices[0].delta.content or "", end="", flush=True)`,
      javascript: `// in a browser, turn CORS on first\nconst r = await fetch("${base}/chat/completions", {\n  method: "POST",\n  headers: { "Content-Type": "application/json"${key ? `, Authorization: "Bearer ${key}"` : ""} },\n  body: JSON.stringify({ model: "${mid}", messages: [{ role: "user", content: "Hello!" }] }),\n});\nconsole.log((await r.json()).choices[0].message.content);`,
    }[snip];
  };
  const draw = () => {
    if (!$("#sv-status")) return;
    const s = st, urls = [s.url, ...s.lan_urls];
    $("#sv-status").innerHTML = `<div class="toolbar" style="margin:0"><span class="pill ${s.running ? "ok" : ""}">${s.running ? "● running" : "○ stopped"}</span>
        ${s.running ? urls.map((u) => `<span class="gold">${esc(u)}</span><button class="btn sec2" data-copytext="${esc(u)}">copy</button>`).join("") : `<span class="muted">start it to let other apps use your models</span>`}
        <span style="flex:1"></span>${s.running ? `<span class="muted">${s.totals.requests} served</span>` : ""}<button class="btn ${s.running ? "danger" : ""}" id="sv-toggle">${s.running ? "Stop" : "Start"}</button></div>
      ${s.error ? `<div class="note ${s.running ? "" : "err"}">${esc(s.error)}</div>` : ""}
      ${s.running && s.lan && !cfg().server_auth ? `<div class="note warn">Anyone on your network can use this server. Turn on "Require API key" unless you trust everyone on it.</div>` : ""}
      ${s.running && s.lan ? `<div class="muted" style="font-size:12px">Windows may ask whether Talos can use the network the first time: allow it on private networks.</div>` : ""}`;
    $("#sv-toggle").onclick = () => send({ action: s.running ? "stop" : "start" });
    $("#sv-key").innerHTML = cfg().server_auth ? `<span class="gold">${esc(cfg().server_key)}</span> <button class="btn sec2" data-copytext="${esc(cfg().server_key)}">copy</button> <button class="btn sec2" id="sv-newkey">new key</button>` : `<span class="muted">off</span>`;
    if ($("#sv-newkey")) $("#sv-newkey").onclick = () => { if (confirm("Make a new key? Apps using the old one stop working until you update them.")) send({ action: "new_key" }); };
    $("#sv-models").innerHTML = s.models.length ? s.models.map((m) => `<div class="row" style="grid-template-columns:1fr auto;padding:4px 6px">
        <div><span class="name">${esc(m.id)}</span>${m.loaded ? `<span class="tag">${esc(m.state)}</span>` : ""}<div class="sub">${esc(m.quant || "")} · ${human(m.size)}</div></div>
        <div class="acts"><button class="btn sec2" data-copytext="${esc(m.id)}">copy id</button>${m.loaded ? "" : `<button class="btn" data-svload="${esc(m.model_id)}">load</button>`}</div></div>`).join("")
      : `<div class="note">No models yet. <span class="cmd" data-cmd="/models featured">Download one</span>.</div>`;
    $$("[data-svload]").forEach((b) => (b.onclick = () => loadModel(b.dataset.svload)));
    const t = s.totals;
    $("#sv-totals").textContent = `${t.requests} requests · ${(t.prompt_tokens || 0).toLocaleString()} tokens in · ${t.tokens.toLocaleString()} out${t.errors ? ` · ${t.errors} failed` : ""}`;
    $("#sv-file").textContent = s.log_file || "";
    $("#sv-copyfile").dataset.copytext = s.log_file || "";
    const ms = (v) => (v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(1) + "s" : v + "ms");
    const ago = (ts) => { const d = Date.now() / 1000 - ts; return d < 60 ? "just now" : d < 3600 ? Math.floor(d / 60) + " min ago" : new Date(ts * 1000).toLocaleTimeString(); };
    const from = (c) => (c.local ? "this PC" : esc(c.client));
    $("#sv-apps").innerHTML = (s.clients || []).length ? `<table class="reqs"><tr><th></th><th>app</th><th>from</th><th>via</th><th>connected</th><th>last request</th><th>requests</th><th>tokens out</th><th>last model</th></tr>${s.clients.map((c) => `<tr title="${esc(c.agent || "")}">
        <td>${c.active ? '<span class="live-dot">●</span>' : '<span class="muted">○</span>'}</td><td class="gold">${esc(c.app)}</td><td>${from(c)}</td><td class="muted">${esc(c.via.join(", "))}</td>
        <td>${ago(c.since || c.first)}</td><td>${c.active ? '<span class="acc">working…</span>' : ago(c.last)}${c.last_status >= 400 ? ` <span class="errtxt">${c.last_status}</span>` : ""}</td><td>${c.requests}</td><td>${(c.tokens || 0).toLocaleString()}</td><td>${esc(c.last_model || "–")}</td></tr>`).join("")}</table>`
      : `<div class="muted">no app has connected yet. Point one at the URL above${s.running ? "" : " once the server is running"}, or at /v1 on Talos's own port.</div>`;
    const errsOnly = $("#sv-errs")?.checked;
    const reqs = s.requests.filter((r) => !errsOnly || (r.status || 0) >= 400);
    $("#sv-log").innerHTML = reqs.length ? `<table class="reqs"><tr><th>time</th><th>app</th><th>from</th><th>request</th><th>model</th><th>status</th><th>tokens in → out</th><th>first token</th><th>speed</th><th>took</th></tr>${reqs.map((r) => `<tr>
        <td>${new Date(r.t * 1000).toLocaleTimeString()}${r.count > 1 ? ` <span class="muted">×${r.count}</span>` : ""}</td><td>${esc(r.app || "–")}</td><td>${r.local ? "this PC" : esc(r.client)}<span class="muted"> · ${esc((r.via || "").replace(/^.*:/, ":"))}</span></td>
        <td>${esc(r.method)} ${esc(r.path)}${r.stream ? ' <span class="muted">stream</span>' : ""}</td><td>${esc(r.model || "–")}</td>
        <td class="${(r.status || 0) < 300 ? "oktxt" : r.status < 500 ? "warntxt" : "errtxt"}" title="${esc(r.error || "")}">${r.status ?? "–"}${r.finish && r.finish !== "stop" ? ` <span class="muted">${esc(r.finish)}</span>` : ""}${r.error ? `<div class="reqerr">${esc(r.error)}</div>` : ""}</td>
        <td>${r.prompt_tokens ?? "–"} → ${r.tokens ?? "–"}</td><td>${ms(r.ttft_ms)}</td><td>${r.tok_s ? r.tok_s + " tok/s" : "–"}</td><td>${ms(r.ms)}</td></tr>`).join("")}</table>`
      : `<div class="muted">${errsOnly ? "no failed requests" : "no requests yet: try the quick start above"}</div>`;
    snippet();
  };
  draw();
  $$("[data-sk]", body()).forEach((i) => (i.onchange = async () => {
    const v = i.type === "checkbox" ? i.checked : i.value;
    if (!(await send({ settings: { [i.dataset.sk]: v } })) && i.type === "checkbox") i.checked = !v;
  }));
  const port = $("#sv-port");
  port.onkeydown = (e) => { if (e.key === "Enter" && port.value !== String(cfg().server_port)) send({ settings: { server_port: port.value } }).then((ok) => { if (!ok) port.value = cfg().server_port; }); };
  $("#sv-clear").onclick = () => send({ action: "clear" });
  $("#sv-errs").onchange = () => draw();
  $$("#sv-snips button").forEach((b) => (b.onclick = () => { snip = b.dataset.snip; $$("#sv-snips button").forEach((x) => x.classList.toggle("on", x === b)); snippet(); }));
  body().onclick = (e) => {
    const c = e.target.closest("[data-copytext]");
    if (c) { navigator.clipboard.writeText(c.dataset.copytext); toast("copied"); }
  };
  S.ovTimer = setInterval(async () => {
    if (document.activeElement === port) return;
    try { st = await api("/api/server"); draw(); } catch { /* keep the last view */ }
  }, 1500);
}

// ------------------------------------------------------------------------------------------- monitor (F9)
// Users: everyone using the API and what they're running right now. Resources: where memory, GPU and disk go.
async function ovMonitor(o = {}) {
  clearInterval(S.ovTimer);   // switching tabs calls this again: only the newest tab may redraw
  const gen = (S.monGen = (S.monGen || 0) + 1);
  const tab = o.tab || "users";
  tabs([["users", "Users"], ["resources", "Resources"]], tab, (t) => ovMonitor({ tab: t }));
  let d = null, newKey = null;
  const pct = (x) => (x == null ? "–" : Math.round(x * 100) + "%");
  const ago = (ts) => { if (!ts) return "never"; const s = Date.now() / 1000 - ts; return s < 60 ? "just now" : s < 3600 ? Math.floor(s / 60) + " min ago" : s < 86400 ? Math.floor(s / 3600) + " h ago" : new Date(ts * 1000).toLocaleDateString(); };
  const secs = (s) => (s < 60 ? s.toFixed(0) + "s" : Math.floor(s / 60) + "m " + Math.round(s % 60) + "s");
  const num = (n) => (n == null ? "–" : Number(n).toLocaleString());
  // a stacked bar: [[label, bytes, cssClass], ...] out of total
  const bar = (parts, total) => {
    const segs = parts.filter((p) => p[1] > 0 && total > 0);
    return `<div class="mbar">${segs.map(([l, v, c]) => `<span class="${c}" style="width:${Math.max(0.4, (100 * v) / total).toFixed(2)}%" title="${esc(l)}: ${human(v)}"></span>`).join("")}</div>
      <div class="mlegend">${segs.map(([l, v, c]) => `<span><i class="${c}"></i>${esc(l)} <b>${human(v)}</b></span>`).join("")}</div>`;
  };
  body().innerHTML = `<div class="dimtxt">loading…</div>`;

  const drawUsers = () => {
    const u = d.users, e = u.engine || {}, act = u.active || [];
    const online = u.people.filter((p) => p.online).length;
    let h = `<div class="toolbar" style="margin:0 0 8px">
      <span class="pill ${act.length ? "ok" : ""}">${act.length ? '<span class="live-dot">●</span>' : "○"} ${act.length} running</span>
      ${e.waiting ? `<span class="pill warn">${e.waiting} waiting in the queue</span>` : ""}
      <span class="pill">${online} online · ${u.people.length} seen</span>
      <span class="pill">${num(u.totals.requests)} requests · ${num(u.totals.prompt_tokens)} tokens in · ${num(u.totals.tokens)} out${u.totals.errors ? ` · ${u.totals.errors} failed` : ""}</span>
      ${e.kv_used_frac != null ? `<span class="pill gold" title="share of the KV cache the engine is using right now">KV cache ${pct(e.kv_used_frac)}</span>` : ""}
      ${e.prefix_hit_rate != null ? `<span class="pill" title="vLLM prefix cache hits">prefix hits ${pct(e.prefix_hit_rate)}</span>` : ""}
      <span style="flex:1"></span><span class="muted" style="font-size:12px">never the prompts or answers</span></div>`;
    if ((e.slots || []).length) {
      h += `<div class="slots" title="llama.cpp's parallel slots: each serves one request at a time">${e.slots.map((s) => `<span class="${s.busy ? "busy" : ""}">slot ${s.id}${s.busy ? ` · ${num(s.decoded)} tok` : ""}</span>`).join("")}</div>`;
    }
    h += `<div class="sec">Running now</div>`;
    h += act.length ? `<div class="tscroll"><table class="reqs"><tr><th>who</th><th>app</th><th>from</th><th>model</th><th>doing</th><th>for</th><th>prompt</th><th>tokens so far</th><th>speed</th></tr>${act.map((a) => `<tr>
        <td class="gold">${esc(a.user || a.app)}</td><td>${esc(a.user ? a.app : "")}</td><td>${a.local ? "this PC" : esc(a.client)}</td><td>${esc(a.model || "–")}</td>
        <td><span class="live-dot">●</span> ${esc(a.phase)}</td><td>${secs(a.running_s)}</td>
        <td>${a.prompt_tokens != null ? num(a.prompt_tokens) : a.est_prompt_tokens ? "≈" + num(a.est_prompt_tokens) : "–"}</td><td>${num(a.live_tokens)}</td><td>${a.live_tok_s ? a.live_tok_s + " tok/s" : "–"}</td></tr>`).join("")}</table></div>`
      : `<div class="muted">nothing running right now</div>`;
    h += `<div class="sec" style="margin-top:14px">Everyone</div>`;
    h += u.people.length ? `<div class="tscroll"><table class="reqs"><tr><th></th><th>name</th><th>key</th><th>apps</th><th>from</th><th>first seen</th><th>last seen</th><th>requests</th><th>tokens in → out</th><th>failed</th><th>last model</th><th></th></tr>${u.people.map((p) => `<tr class="${p.user_id && p.enabled === false ? "off" : ""}">
        <td>${p.active ? '<span class="live-dot">●</span>' : p.online ? '<span class="oktxt">●</span>' : '<span class="muted">○</span>'}</td>
        <td class="gold">${esc(p.name || "–")}</td><td>${p.user_id ? (p.removed ? '<span class="muted">key removed</span>' : `<span class="tag">${esc(p.hint || "own key")}</span>${p.enabled === false ? ' <span class="errtxt">off</span>' : ""}`) : '<span class="muted">shared / none</span>'}</td>
        <td class="muted">${esc((p.apps || [p.app]).filter(Boolean).join(", ") || "–")}</td><td>${(p.addresses || []).map((a) => (["127.0.0.1", "::1"].includes(a) ? "this PC" : esc(a))).join(", ") || "–"}</td>
        <td>${ago(p.first)}</td><td>${p.active ? '<span class="acc">now</span>' : ago(p.last)}</td><td>${num(p.requests)}</td>
        <td>${num(p.prompt_tokens || 0)} → ${num(p.tokens || 0)}</td><td>${p.errors ? `<span class="errtxt">${p.errors}</span>` : "0"}</td><td>${esc(p.last_model || "–")}</td>
        <td class="acts">${p.user_id && !p.removed ? `<button class="btn sec2" data-uact="${p.enabled === false ? "enable" : "disable"}" data-uid="${esc(p.user_id)}">${p.enabled === false ? "turn on" : "turn off"}</button><button class="btn danger" data-uact="delete" data-uid="${esc(p.user_id)}" data-uname="${esc(p.name)}">remove</button>` : ""}</td></tr>`).join("")}</table></div>`
      : `<div class="muted">no one has used the API yet. Start the local server (F8) and point an app at it.</div>`;
    h += `<div class="sec" style="margin-top:14px">Give someone their own key</div>
      <div class="muted" style="font-size:12px;margin-bottom:6px">Their requests show under their name here. Turning a key off locks just that person out. ${u.auth ? "" : "Making a key turns on <b>Require API key</b> for the local server."}</div>
      <div class="toolbar" style="margin:0"><input class="in" id="mu-name" placeholder="name, e.g. Sam's laptop" style="width:240px"><button class="btn" id="mu-add">Create key</button></div>
      ${newKey ? `<div class="note ok" style="margin-top:8px">Key for <b>${esc(newKey.name)}</b>: <span class="gold">${esc(newKey.key)}</span> <button class="btn sec2" data-copytext="${esc(newKey.key)}">copy</button><br><span class="muted">Shown once: Talos keeps only a fingerprint of it. Give it to them with the server URL (F8).</span></div>` : ""}`;
    body().innerHTML = h;
    $("#mu-add").onclick = async () => {
      const name = $("#mu-name").value.trim();
      if (!name) return $("#mu-name").focus();
      try { const r = await api("/api/users", { method: "POST", body: { action: "create", name } }); newKey = { name: r.user.name, key: r.key }; await refresh(); }
      catch (err) { toast(err.message, true); }
    };
    $("#mu-name").onkeydown = (ev) => { if (ev.key === "Enter") $("#mu-add").click(); };
    $$("[data-uact]").forEach((b) => (b.onclick = async () => {
      if (b.dataset.uact === "delete" && !confirm(`Remove ${b.dataset.uname}'s key? Apps using it stop working.`)) return;
      try { await api("/api/users", { method: "POST", body: { action: b.dataset.uact, id: b.dataset.uid } }); await refresh(); } catch (err) { toast(err.message, true); }
    }));
  };

  const drawResources = () => {
    const r = d.resources, m = r.metrics || {};
    let h = `<div class="toolbar" style="margin:0 0 8px"><span class="pill ${r.state === "ready" ? "ok" : r.state === "loading" ? "warn" : ""}">${esc(r.state || "idle")}</span>
      ${r.model ? `<span class="gold">${esc(r.model)}</span><span class="muted">${esc(r.engine || "")}${r.mode ? " · " + esc(r.mode) : ""}${r.strategy === "cache" ? " · MoE cache" : ""}</span>` : `<span class="muted">no model loaded: the bars show what other programs use</span>`}
      <span style="flex:1"></span>${r.ctx ? `<span class="muted">${num(r.ctx)} tokens of context${r.users_slots > 1 ? ` · ${r.users_slots} slots` : ""}</span>` : ""}</div>`;
    for (const g of r.gpus) {
      const t = g.talos || {}, used = g.used;
      const parts = [["model weights", t.weights, "c-w"], ["MoE cache", t.moe_cache, "c-moe"], ["KV cache", t.kv, "c-kv"],
        ["compute", (t.compute || 0) + (t.recurrent || 0), "c-cmp"], ["other programs", g.other, "c-oth"]];
      const free = Math.max(0, g.total - parts.reduce((s, p) => s + (p[1] || 0), 0));
      parts.push(["free", free, "c-free"]);
      h += `<div class="mcard"><div class="mhead"><span class="name">${esc(g.name)}</span><span class="muted">${esc(g.device || g.vendor)}${g.integrated ? " · shares system RAM" : ""}${g.arch ? " · " + esc(g.arch) : ""}</span><span style="flex:1"></span>
        ${g.util != null ? `<span class="pill ${g.util > 80 ? "gold" : ""}">GPU ${Math.round(g.util)}%</span>` : ""}${g.temp ? `<span class="pill">${Math.round(g.temp)}°C</span>` : ""}${g.power ? `<span class="pill">${Math.round(g.power)} W</span>` : ""}
        <span class="muted">${human(used ?? 0)} of ${human(g.total)} in use${t.estimated ? " · Talos's share is the plan's estimate" : ""}</span></div>${bar(parts, g.total)}</div>`;
    }
    const ram = r.ram, rt = ram.talos || {};
    const ramTalos = (rt.weights || 0) + (rt.kv || 0) + (rt.compute || 0);
    h += `<div class="mcard"><div class="mhead"><span class="name">System RAM</span><span style="flex:1"></span>${ram.engine_resident ? `<span class="muted" title="pages of the engine actually in RAM right now (mapped weights count once read)">engine holds ${human(ram.engine_resident)}</span>` : ""}
      <span class="muted">${human(ram.used)} of ${human(ram.total)} in use</span></div>${bar([["model weights", rt.weights, "c-w2"], ["KV cache", rt.kv, "c-kv"], ["compute", rt.compute, "c-cmp"],
        ["other programs", Math.max(0, ram.used - ramTalos), "c-oth"], ["free", ram.available, "c-free"]], ram.total)}</div>`;
    const dk = r.disk;
    h += `<div class="mcard"><div class="mhead"><span class="name">Disk</span><span class="muted">${esc(dk.kind || "")}</span><span style="flex:1"></span>
      <span class="pill ${dk.read_bps > 50e6 ? "gold" : ""}">reading ${human(dk.read_bps)}/s</span><span class="muted">${human(dk.free)} free</span></div>
      ${dk.streamed ? `<div class="muted" style="font-size:12.5px">${human(dk.streamed)} of the model stays on disk and is read as it's needed (the experts no token has asked for yet).</div>` : `<div class="muted" style="font-size:12.5px">${dk.model_bytes ? "the whole model fits in memory: nothing is read from disk while it runs" : "nothing streamed from disk"}</div>`}</div>`;
    if ((r.layers || []).length) {
      const cls = (t) => ({ vram: "c-w", ram: "c-w2", ssd: "c-ssd", sparse: "c-ssd", mixed: "c-mix" }[t] || "c-free");
      h += `<div class="mcard"><div class="mhead"><span class="name">Where each layer lives</span><span class="muted">top: attention and shared weights · bottom: experts</span></div>
        <div class="lmap">${r.layers.map((L) => `<span title="layer ${L.i}: core on ${L.core} (${human(L.core_bytes)})${L.experts ? `, experts on ${L.experts} (${human(L.expert_bytes)})` : ""}"><i class="${cls(L.core)}"></i><i class="${L.experts ? cls(L.experts) : cls(L.core)}"></i></span>`).join("")}</div>
        <div class="mlegend"><span><i class="c-w"></i>GPU</span><span><i class="c-w2"></i>RAM</span><span><i class="c-ssd"></i>disk (streamed)</span><span><i class="c-mix"></i>split</span></div></div>`;
    }
    const shares = r.kv_shares || [];
    if (r.kv_total || shares.length || m.kv_used_frac != null) {
      const used = shares.reduce((s, x) => s + x.bytes, 0);
      h += `<div class="mcard"><div class="mhead"><span class="name">KV cache by user</span><span style="flex:1"></span>${m.kv_used_frac != null ? `<span class="pill gold">engine reports ${pct(m.kv_used_frac)} in use</span>` : ""}<span class="muted">${human(r.kv_total)} reserved</span></div>
        ${shares.length ? bar([...shares.map((x, i) => [`${x.who}${x.estimated ? " (≈)" : ""}`, x.bytes, "c-u" + (i % 6)]), ["free", Math.max(0, r.kv_total - used), "c-free"]], Math.max(r.kv_total, used))
          : `<div class="muted" style="font-size:12.5px">no requests running · each one takes about ${human(r.kv_per_token * 1000)} per 1,000 tokens of conversation</div>`}</div>`;
    }
    if (r.vllm) {
      const v = r.vllm;
      h += `<div class="mcard"><div class="mhead"><span class="name">vLLM</span></div><div class="kv" style="grid-template-columns:220px 1fr">
        <span class="lbl">weights</span><span>${human(v.weights)}</span><span class="lbl">GPUs (tensor parallel)</span><span>${v.tp || 1}</span>
        <span class="lbl">offloaded to RAM</span><span>${v.cpu_offload_gb ? v.cpu_offload_gb + " GB" : "none"}</span><span class="lbl">full-length requests that fit</span><span>${num(v.max_full_seqs)}</span>
        ${m.running != null ? `<span class="lbl">running · waiting</span><span>${num(m.running)} · ${num(m.waiting)}</span>` : ""}</div></div>`;
    }
    body().innerHTML = h;
  };

  const refresh = async () => {
    try { d = await api(`/api/monitor?what=${tab}`); } catch (err) { if (!d) body().innerHTML = `<div class="note err">${esc(err.message)}</div>`; return; }
    if (S.ov?.kind !== "monitor" || gen !== S.monGen) return;
    if (tab === "users") { if (document.activeElement?.id === "mu-name") return; drawUsers(); } else drawResources();
  };
  body().onclick = (ev) => { const c = ev.target.closest("[data-copytext]"); if (c) { navigator.clipboard.writeText(c.dataset.copytext); toast("copied"); } };
  await refresh();
  if (gen === S.monGen) S.ovTimer = setInterval(refresh, 1500);
}

// ------------------------------------------------------------------------------------------- boot
(async function boot() {
  loadSessions();
  bindInput();
  bindDrop();
  bindImages();
  try {
    S.settings = await api("/api/settings");
    document.documentElement.dataset.skin = S.settings.skin || "twilight";
  } catch { /* server not up yet */ }
  galaxy();
  await poll();
  renderBanner();
  renderTranscript();
  setInterval(poll, 1000);
  setInterval(() => { if (S.status?.engine?.state === "loading") renderStatus(); }, 250);
  window.addEventListener("resize", renderBanner);
  window.addEventListener("pagehide", () => navigator.sendBeacon("/api/bye", "{}"));
  $("#input").focus();
})();
