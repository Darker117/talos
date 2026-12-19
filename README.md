# Talos

Run giant mixture-of-experts LLMs on the hardware you have.

Talos is a desktop inference engine for Windows and Linux. It takes models far bigger than your GPU, such as **DeepSeek-V4.1-Flash-1214** (763B), GLM-5.3, Kimi-K3 and Qwen4, and spreads their weights across three memory tiers: **VRAM → RAM → SSD**. The hot path stays on the GPU. Cold routed experts live in RAM, and whatever is left streams from your NVMe drive. The UI is a terminal-styled chat in violet and blue over a slowly turning ASCII galaxy, with slash commands and a live status bar. Other apps can use your models through a built-in local server, the way they would with LM Studio.

## Install

Run `TalosSetup-0.1.0.exe`. It installs for your user, so there is no admin prompt. Open **Talos** from the Start menu. That's all.

**Linux** (any distro, x86-64 or ARM, no root needed):

```sh
curl -fsSL https://github.com/Darker117/talos/releases/latest/download/install.sh | sh
```

It sets up its own Python with [uv](https://github.com/astral-sh/uv) in `~/.local/share/talos-app`, adds `talos` (the window) and `talos-cli` to `~/.local/bin`, a menu entry, the icon and double-click for `.gguf` files, and checks what the GPU needs (Vulkan loader, render group). Updates work like on Windows. `~/.local/share/talos-app/uninstall.sh` removes it and keeps your models.

New to this? **[SETUP.md](SETUP.md)** walks you through it in 5 steps (the same guide is in the Start menu as *Talos Setup Guide*, and `/guide` shows it in the app).

On first start, Talos checks your GPUs and sets up the matching engine:

| GPU | llama.cpp build | vLLM (multi-user) |
|---|---|---|
| NVIDIA | CUDA 13 (or CUDA 12 on older drivers) | yes: on Linux, or inside WSL2 on Windows |
| AMD Radeon | Vulkan (bundled); ROCm for RX 7000/9000 and Ryzen AI Max on Linux | Linux (ROCm): RX 7900, RX 9000, Ryzen AI Max, Instinct |
| Intel Arc | SYCL on Windows, Vulkan on Linux | Linux (XPU) |
| Integrated / none | Vulkan / CPU, with shared RAM as VRAM | no (a CPU build exists for trying it out) |

**vLLM** is set up by Talos: Settings → Serving → **Set up vLLM** (or `talos-cli vllm setup`) installs the right build for your card into Talos's own folder (CUDA 13, CUDA 12, ROCm, Intel XPU or CPU), downloads FlashInfer's kernels on NVIDIA, and checks that PyTorch sees the GPU before calling it done. A model that came out after the last vLLM release needs vLLM's nightly build: tick **nightly build** next to *Set up vLLM* (or `talos-cli vllm setup --nightly`; NVIDIA CUDA 13 and AMD ROCm), and Talos says so when a model fails for that reason. On Windows it does this inside WSL2 (`wsl --install -d Ubuntu-24.04` once). Your own vLLM (on PATH, in WSL, or Docker's `vllm/vllm-openai`) and an external vLLM server by URL work too.

## Use it

* **Get a model in one step**: paste a Hugging Face link, `owner/repo`, `owner/repo:Q4_K_M`, a model name (`qwen3 30b a3b`) or the path of a `.gguf` file into the message box and press Enter (or `/get <it>`, or **F2 → Get any model**). Talos picks the version that fits your PC and says why, finds a GGUF conversion when a repo only has full-size weights, downloads it, and loads it when the download finishes.
* **GGUF files you already have**: Talos lists the GGUFs that LM Studio (including a moved models folder), Ollama (its extension-less blobs, named by tag), the Hugging Face cache, Jan, GPT4All and your Downloads folder already hold, tagged by app, and runs them in place: nothing is copied, re-downloaded or deleted (Hide only takes one off the list). Any other `.gguf`: drag it onto the window, double-click it in File Explorer (the installer registers *Run in Talos* for `.gguf`), `/open` for the Windows file picker, or paste its path. Any part of a split model works. **Info** reads the header: architecture, total and active parameters (experts a token skips and per-layer lookup tables don't count), quant and bits per weight, weight-type mix, trained context, chat template, vision projector, drafter.
* **Vision**: models that come with a vision projector (an `mmproj-*.gguf` file next to the model, as in many LM Studio and Hugging Face repos) can see images. Talos loads the projector with the model (and downloads it with the model), and the status bar shows **◉ vision**. Attach an image with **+ image**, paste one with **Ctrl+V**, or drop it on the window; in the terminal, `/image <file> [question]`. Other apps send images through the local server the OpenAI way (`image_url` content parts). If a projector won't load with the current llama.cpp build, Talos runs the model text-only and says so. Settings → *Use vision projectors* turns it off.
* **Load progress**: every load shows a live checklist (engine, memory plan, start, weights with a progress bar, KV cache, warm-up), with the expected speed.
* **Self-repair**: if a load fails, Talos reads the engine's log and fixes what it says, then tries again. That covers out of memory (less GPU, then shorter context, then q8_0 KV), a model the engine tried to copy into too little RAM (memory-map it instead), a GPU buffer over the driver's limit (smaller MoE cache, then a fixed split), an engine build that can't see the GPU or won't start (switch build, reinstall, CPU as last resort), an architecture the engine doesn't know yet (update llama.cpp), an unsupported flag (drop it), and a damaged model file (re-download only the bad file). Downloads replace slow or silent connections, renew expired links, retry with backoff and resume after a restart. `/doctor` checks the whole setup and fixes what it can; each fix shows as a "Fixed:" line. Turn it off in Settings if you'd rather see raw failures.
* **F2 Models**: Featured MoE (curated, with release dates), Discover (live trending and new GGUF MoE releases on Hugging Face), Search HF, and Installed. Each quant shows a fit badge for *your* machine: fits in VRAM, GPU + RAM, streams from SSD, or not enough disk.
* **Plan**: before downloading anything, Talos reads the GGUF header remotely and shows the exact tier split, a layer map and a tok/s estimate.
* **Download**: 8 kept-alive connections pull 32 MiB pieces from one queue across every file of a model, so there's no slow tail at the end of each file and no pause between files; at the very end, idle connections split the last pieces. Files are sparse, so even a 200 GB file starts in about a second. A connection far slower than the rest, or one that goes silent for 20 s, is reopened; Hugging Face's hour-long CDN links are renewed before they expire. The sha256 is computed while the file downloads, and everything resumes after a pause, crash or restart. Settings → *Connections per download* (1–16). Split GGUFs, drafters (DeepSeek DSpark) and Engram tables are fetched together.
* **Load settings (like LM Studio)**: **⚙ Settings** next to a model (or `/plan <model>`) opens every load option, grouped as LM Studio groups them: context length, max concurrent predictions, unified KV cache, GPU offload (layers), force expert weights onto the CPU (first N layers, like `--n-cpu-moe`), MoE expert cache, offload KV cache to GPU memory, flash attention, multi-GPU split and main GPU, separate K and V cache quantization, CPU threads and prompt threads, evaluation and physical batch size, keep model in memory (mlock), try mmap(), memory to keep free, number of experts, RoPE frequency base, scale and scaling, seed, thinking, full-size sliding-window cache, vision and speculative decoding. Empty fields stay **auto** (Talos plans them); anything you set is used as-is. The memory plan, layer map, speed estimate and exact llama.cpp command update as you type, with a warning when your choice won't fit. **Remember for this model** saves the settings (marked ●), and every later load uses them, including just-in-time loads from other apps; Settings keeps the defaults for models you haven't customised. If a load with your own GPU layers runs out of memory, the self-repair moves layers for that one load and leaves your saved settings alone. Options a llama.cpp build doesn't know are left out.
* **F3 Engine**: load or unload, see the plan and the exact llama.cpp command, and view logs.
* **F8 Server**: the local API server for other apps (see below).
* **F9 Monitor** (`/monitor`, `/users`, or `talos-cli top` in a terminal): **Users** lists every app and person using the API, what each is running right now (live token count and speed, or *waiting for a free slot*), the engine's queue, and everyone's totals. Give someone **their own key** and their requests show under their name; turn a key off to lock just them out (Talos keeps only a fingerprint of each key). **Resources** shows where everything sits: per GPU, the model's weights, the MoE cache, the KV cache, compute buffers, what other programs use and what's free, with live GPU load, temperature and power; the same for RAM; how much of the model streams from disk and how fast it's being read; a map of where each layer's attention and experts live; and each user's share of the KV cache. Never the prompts or the answers.
* **F5 GPU**: vendor check, backend install and update (new MoE architectures land in llama.cpp first, so updating the backend keeps Talos current), and vLLM launcher detection.
* Type `/` in the chat for every command (`/models`, `/download`, `/load`, `/serve`, `/server`, `/plan`, `/users`, `/ctx`, `/gpu`, `/backend`, `/skin`, …). `/skin` switches between twilight (the default) and the bronze, ember, aegean, graphite and parchment looks.

### Terminal

`Talos Terminal` in the Start menu, or `talos-cli` if you ticked *Add to PATH*:

```
talos-cli                         interactive chat (terminal UI, ASCII galaxy header)
talos-cli get <link | name | .gguf>   get a model in one step, then chat
talos-cli doctor                  check the setup and fix what Talos can
talos-cli update [--check] [--channel main|dev]   get the newest Talos
talos-cli token [--clear]         add a GitHub token for the dev channel (typed hidden), then switch to Dev
talos-cli guide                   the 4-step guide
talos-cli search deepseek         search Hugging Face
talos-cli pull unsloth/DeepSeek-V4.1-Flash-1214-GGUF UD-IQ1_S
talos-cli plan unsloth/DeepSeek-V4.1-Flash-1214-GGUF UD-IQ1_S
talos-cli run <model | file.gguf> load and chat (an installed name, a .gguf path or a link)
talos-cli list                    every model Talos can run, incl. GGUFs from LM Studio, Ollama, ...
talos-cli info <model>            what's inside a GGUF
talos-cli serve                   headless: app server + local API server, no window
talos-cli gpu                     GPU vendor check
```

## How the big models fit

* **Expert cache in VRAM (the Strata method).** Strata keeps a resident "spine" on the GPU (attention, routers, norms, shared experts, KV) and streams routed experts, caching the hot ones in VRAM. Talos does the same through llama.cpp's MoE cache: all routed experts live in host memory (RAM, paging from the SSD), and the VRAM left after the spine becomes an LRFU expert cache (`--moe-cache-mib`). Talos models both this and a fixed expert split for your exact GPU, RAM and SSD, and picks whichever it predicts is faster (you can force it in Settings → MoE expert cache).
  * **NVIDIA**: the CUDA build looks experts up inside the GPU graph and pins host experts for fast uploads, so the cache helps most here.
  * **AMD**: the Vulkan build runs the same cache. Measured on a Radeon 8060S with half the experts off-GPU: fixed split 69.9 tok/s, MoE cache 100.4 tok/s. AMD's Windows driver allows at most 2 GiB in one GPU buffer, and the cache keeps one buffer per expert tensor, so for giant models Talos reads that limit from the driver, keeps whole layers' experts on the GPU and gives the cache only what the driver can allocate. ROCm builds are used where ROCm supports the GPU; if a ROCm build can't see your GPU (common on APUs), Talos falls back to Vulkan and says so.
* **Experts by tier.** Attention, shared experts and norms (the "dense core") always go to the GPU. Routed experts fill the remaining VRAM layer by layer. The rest are pinned to CPU memory through llama.cpp tensor buffer overrides (`-ot blk.N.ffn_*_exps=CPU`), and memory-mapped files let anything that doesn't fit in RAM page in from the SSD. Newer llama.cpp builds would copy CPU-side weights into RAM when tensors are overridden to the CPU (`--load-mode` auto), so Talos asks for `--load-mode mmap` whenever the host side is large, and passes all overrides as one comma-separated `-ot` list (repeated `-ot` flags now keep only the last).
* **Sparse tables stay on disk.** DeepSeek-V4.1's Engram n-gram table (110–393 GB) is a lookup that touches a few rows per token, so Talos leaves it memory-mapped on the SSD (`--ple`). It costs disk space but almost no RAM.
* **Speculative decoding.** When a drafter ships with the model (DeepSeek DSpark), Talos runs it on the GPU (`--spec-type draft-dflash`).
* **Self-calibrating.** After the first load Talos measures the real KV and compute buffers and plans tighter next time. If a load runs out of memory, it retries with a smaller GPU share.
* **KV cache.** MLA-aware sizing. It drops to `q8_0` only when that is what makes the model fit.

Expect a DeepSeek-V4.1-Flash UD-IQ1_S (233 GB) to run at a few tokens/s up to about 20 tokens/s, depending on how much of it fits in VRAM + RAM and on your SSD's speed. The Plan view shows the estimate for your machine.

## Local server (like LM Studio)

Talos runs an OpenAI-compatible server for your other apps on its own port, **1234** by default (if LM Studio already has 1234, Talos takes the next free port and says so). Open it with **F8** or `/server` in the window, or `/server` in `talos-cli`.

* **Endpoints:** `GET /v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses` (OpenAI), `/v1/messages` (Anthropic) and `GET /health`. Streaming, tools and JSON schema work as they do with llama.cpp.
* **Just-in-time loading:** a request whose `model` names an installed model loads it, and a model loaded this way unloads after an idle time you choose. `/v1/models` lists every installed model. One model runs at a time.
* **Local network:** off by default. Turn it on to use your models from a phone or another PC, and turn on **Require API key** with it (`Authorization: Bearer <key>`). This key only works on the local server: it cannot change Talos settings.
* **CORS:** off by default. Turn it on for browser and Electron apps (web chat UIs, Obsidian plugins). With it off, web pages cannot use the server.
* The server only answers inference requests. The management API (models, downloads, settings) stays on the app's own port, on this PC only.
* **Who's connected:** when an app connects for the first time (or comes back after 10 quiet minutes), Talos says so in the window ("⇄ Open WebUI connected from this PC · local server :1234"), the status bar counts the apps using it, and **F8 → Connected apps** lists each one: where it connects from, which port, requests, tokens and the last model. Apps are named from what they send (Open WebUI, Continue, Cline, the OpenAI SDKs, curl, a web page's address…); an app can name itself with an `X-Client-Name` or `X-Title` header. `/v1` calls to Talos's own port are included; the Talos window and terminal are not.
* **Request log:** **F8 → Request log** (or `/server log`, or `talos-cli requests`) shows every request: time, app, address, endpoint, model, status and why it failed, tokens in and out, time to the first token, speed and duration. `talos-cli serve` prints the same lines live. The log never holds the prompts or the answers: Talos reads a request only for its model name, the stream flag and the token counts, and it filters request and response text out of the engine's own log too. It is also kept in `%LOCALAPPDATA%\Talos\logs\api-requests.jsonl` (5 MB, then rolled over).

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="talos")
print(client.chat.completions.create(model="<id from /server>", messages=[{"role": "user", "content": "Hello!"}]).choices[0].message.content)
```

## Linux and Hyprland

Everything works the same on Linux: the window (a native Wayland window in Chromium, Chrome, Brave or Edge; your default browser otherwise), the terminal version, the local server, downloads and updates. Talos reads the GPUs from sysfs (including AMD's VRAM and GTT, so a Ryzen AI Max shows its full shared memory) and picks the matching llama.cpp build: CUDA for NVIDIA, Vulkan for AMD and Intel, ROCm on request. On a Ryzen AI Max, if the kernel limits how much RAM the GPU may use, the load plan says which `ttm.pages_limit` / `amdgpu.gttsize` values would let it use more.

On **Hyprland** (or any tiling setup):
* `talos-cli hyprland` writes `~/.config/hypr/talos.conf` (window rules matched to Talos's real window class, plus keys: **Super+T** opens Talos, **Super+Shift+T** toggles a Talos scratchpad, **Super+Alt+T** opens `talos-cli top`) and a Waybar module (`~/.config/waybar/talos.jsonc` and `talos.css`). It never edits your own configs; it prints the `source =` and `include` lines to add. It writes hyprlang (0.53+ `windowrule = … match:class …`, older `windowrulev2`), which Hyprland 0.55 still reads; if your config is Lua, copy the same rules into it.
* The Waybar module shows the model and live speed (`✦ granite-3.1 · 2 running · 325 tok/s · ⇄ 2`), with who's generating in the tooltip; click opens Talos, right-click unloads, middle-click opens `talos-cli top`. `talos-cli waybar` never starts Talos by itself.
* `talos-cli top` is a full-screen live dashboard for a terminal tile.
* Notifications (model ready, a load failed, an app connected, a repair) go through `notify-send`, so mako, dunst and swaync show them. Settings → *notify* turns them off.

## App API

The window's own address, `http://127.0.0.1:8420/v1`, also serves `chat/completions`, `completions` and `models` for the loaded model. With llama.cpp, `-np <users>` gives each concurrent user their own slot. For heavy multi-user serving, choose **vLLM** in Settings → Serving engine: continuous batching and paged attention serve many people far more efficiently. Talos starts it (its own install, your own, Docker, or an external server), gives it a random API key so only Talos can reach it, shows its start-up phases (downloading weights, measuring memory, capturing GPU graphs), explains failures in plain words (out of memory, context too long, gated model, unsupported architecture), and proxies it on the same `/v1` URL. Settings → *vLLM extra args* passes more `vllm serve` flags (for example `--tool-call-parser hermes --enable-auto-tool-choice`). The safetensors models vLLM has downloaded (it keeps them in the Hugging Face cache) are listed with your GGUFs under **On this PC**, tagged *vLLM*: **Load** serves one with vLLM, whichever engine Settings names.

Network access requires an API key (`Authorization: Bearer <key>`). Without one, Talos answers only this PC and only its own pages; other websites in your browser cannot drive the local API.

## Updates

Talos updates itself from GitHub Releases, on one of two channels (Settings → **Updates**, `/update`, or `talos-cli update`):

| Channel | Where | Who |
|---|---|---|
| **Main** | releases of [Darker117/talos](https://github.com/Darker117/talos) (public), built from the `main` branch | everyone, no sign-in |
| **Dev** | prereleases of Darker117/talos-dev (private), built from every push to `dev` | people with access to that repo |

Talos looks for a new version every few hours and tells you; it never installs by itself. **Install** (or `/update now`) downloads the installer, checks it against the sha256 GitHub publishes, closes Talos, installs silently into the same folder with your previous choices, and opens Talos again. A build follows the channel it was built for until you pick one; switching to main from a newer dev build installs the latest main release.

The dev channel needs a GitHub token that can read Darker117/talos-dev. Talos looks for one in this order and never saves one it borrows:

1. Settings → Updates → *GitHub token* (or `/token`, or `talos-cli token` in a terminal): for testers who have been added to Darker117/talos-dev as collaborators. Paste it and press **Use token**: Talos saves it, switches to Dev and checks. Use a [classic token](https://github.com/settings/tokens/new) with the `repo` scope (GitHub's fine-grained tokens can't reach someone else's personal repo), or skip the token and sign in with `gh auth login` instead.
2. `TALOS_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN` in the environment.
3. The GitHub CLI's sign-in on this PC (`gh auth token`): on a PC signed in with `gh auth login`, the dev channel just works.
4. Git's saved GitHub sign-in (`git credential fill`, never prompting).

The token is only sent to api.github.com (the download redirect to GitHub's file host goes without it).

### Releasing

The source lives in the private Darker117/talos-dev repo with `main` and `dev` branches. `main` is also pushed to the public Darker117/talos repo. [`.github/workflows/release.yml`](.github/workflows/release.yml) builds the installer on GitHub:

* `git push origin dev`: builds a prerelease `v<version>-dev.<n>` in talos-dev (the dev channel). The 10 newest are kept.
* Merge dev into main, then `git push origin main` and `git push public main`: builds release `v<version>` in the public repo (the main channel), once per version, so bump `__version__` in `talos/__init__.py` first.

Windows build minutes in a private repo count double against the GitHub Actions allowance (a dev build takes about 10).

Without Actions (or to ship by hand), `.\tools\release.ps1 -Channel dev` or `-Channel main` does the same from your PC: it pushes the branch, builds the installer and publishes the release with the GitHub CLI.

## Build from source

```powershell
.\build.ps1             # icons, bundled llama.cpp, Talos.exe + talos-cli.exe, installer wizard
.\build.ps1 -NoBackend  # smaller installer; the app downloads the right llama.cpp on first start
```

Requires Python 3.11+. The script installs PyInstaller and Pillow into `.venv`, and Inno Setup through winget if it is missing. For development: `.venv\Scripts\python tools\dev_server.py` serves the UI from `.talos-dev\`.

## License

Talos is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). You may use, change and share it for any noncommercial purpose: personal use, hobby projects, study, research, and use by charities, schools, public research bodies and government. Any commercial use needs separate permission from the copyright holder ([Darker117](https://github.com/Darker117)). If you pass Talos on, include `LICENSE.md` with it, including its `Required Notice:` line.

Bundled third-party components (llama.cpp and others) keep their own licenses: see `THIRD-PARTY-NOTICES.txt`. The models you run come with their own licenses too.

## Credits

Talos uses [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) as its compute kernel. The tiered expert placement follows ideas from [Project Maya](https://github.com/mw00/project-maya) and [Strata](https://github.com/ro99/strata). The terminal layout was inspired by [Hermes Agent](https://github.com/NousResearch/hermes-agent). Talos is not affiliated with any of these projects. See `THIRD-PARTY-NOTICES.txt`.
