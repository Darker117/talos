# Set up Talos

Run big AI models on your own PC. About 5 minutes, plus the time a model takes to download.

## What you need

- Windows 10 or 11 (64-bit), or Linux (any distro, 64-bit Intel/AMD or ARM).
- A graphics card helps a lot: **NVIDIA**, **AMD** or **Intel** all work. No graphics card also works, just slower.
- Disk space for models. The starter model is 0.8 GB; big models are 20 to 400 GB. An NVMe SSD makes giant models much faster.
- Internet to download models. After that, Talos works offline.

## 1. Install

1. Double-click `TalosSetup-0.1.0.exe`.
2. If Windows says **"Windows protected your PC"**: click **More info**, then **Run anyway**. Windows shows this for new apps that aren't code-signed yet.
3. Click **Next**, then **Install**. You don't need to be an administrator. Tick **Add talos-cli to PATH** if you want Talos in any terminal.
4. Leave **Launch Talos** ticked and click **Finish**.

### On Linux

Open a terminal and paste:

```sh
curl -fsSL https://github.com/Darker117/talos/releases/latest/download/install.sh | sh
```

No `sudo`. When it's done, open **Talos** from your app menu or type `talos`. The installer ends with a short check of your PC; if it says something is missing (for example the Vulkan loader for AMD or Intel graphics), it prints the one command that installs it for your distro. On Hyprland, run `talos-cli hyprland` once for window rules, keys and a Waybar module.

## 2. First start

Talos opens and checks your graphics card. You don't install drivers or Python.

- **AMD** or **Intel** graphics built into the processor: ready straight away.
- **NVIDIA** or **Intel Arc**: Talos downloads the engine made for that card once, in the background. You can watch it under **F5** (GPUs & backends) and start getting a model meanwhile.

## 3. Get a model

The easiest way: type this in the message box at the bottom and press **Enter**.

```
/get bartowski/granite-3.1-1b-a400m-instruct-GGUF
```

That's a small 0.8 GB starter model. For any other model, use one of these in the same box:

- **Paste a Hugging Face link**: copy the address from your browser while you're on the model's page.
- **Type a name**, like `qwen3 30b a3b`. Talos searches Hugging Face and takes the best match.
- **Use a .gguf file** you already have: see the next section.

Prefer clicking? Press **F2**, open **Get any model**, paste, click **Find it**, then **Download & run**. Every model page also has a **Get the best version for my PC** button.

> **What Talos does for you:** picks the version that fits your PC and tells you why, finds a GGUF version when a repo only has full-size weights, downloads it, and **loads it by itself** when the download finishes. If the download stops (internet drops, PC sleeps, Talos closes), it carries on where it left off.

## GGUF files you already have

GGUF is the model file format Talos runs (the same one LM Studio, Ollama and llama.cpp use). If you already downloaded models, you don't need to download them again:

- **From LM Studio, Ollama, Jan, GPT4All or the Hugging Face cache, or in your Downloads folder:** do nothing. Talos finds them by itself and lists them under **F2 → On this PC**, tagged with the app they came from. Click **Load**. They run where they are: Talos never copies, moves or deletes them.
- **Anywhere else:** drag the `.gguf` file onto the Talos window, or double-click it in File Explorer (right-click → **Run in Talos** also works), or type `/open` and pick it.
- **Models split into parts** (`…-00001-of-00003.gguf`): open any part. Talos uses the whole set.

Click **Info** next to a model to see what's inside the file: architecture, parameters, how many experts it has and how many each word uses, the quant and bits per weight, the trained context, and whether it has a vision projector or a drafter next to it. **Hide** takes a model off the list without touching the file; **Rescan** looks again; Settings → *Use GGUFs from other apps* turns the search off.

## Show it a picture

Models with a vision projector (an `mmproj-…gguf` file next to the model) can look at images. They're tagged **vision** in **F2**, and when one is loaded the bar at the bottom shows **◉ vision**.

- Click **+ image** next to the message box, or press **Ctrl+V** to paste a screenshot, or drag a picture onto the window.
- Type your question (or just press Enter: Talos asks it to describe the picture).
- In the terminal version: `/image C:\path\photo.png what's in this?`

If you get a model from Hugging Face, Talos downloads its vision projector with it. If the projector won't load, Talos runs the model without images and tells you.

## 4. Watch it load

A card shows each loading step with a progress bar:

```
✓ Check the engine   · which engine and graphics card
✓ Plan memory        · what goes on the GPU, in RAM and on the SSD, and the expected speed
✓ Start llama.cpp
◐ Load weights       ██████████░░░░░ 62%
○ Set up the KV cache
○ Warm up
⚕ Fixed: …           a line like this means Talos hit a problem and fixed it
```

To choose the settings yourself, like in LM Studio, click **⚙ Settings** next to the model (F2). Every option is there: context length, GPU layers, experts on the CPU, KV cache types, flash attention, batch sizes, mmap, number of experts, RoPE, seed and more. Leave a field empty and Talos picks it. The speed estimate updates as you change things. Keep **remember for this model** ticked and Talos uses those settings every time it loads that model.

## 5. Chat

Type a message and press **Enter**. **Shift+Enter** starts a new line, **Esc** stops the answer. Type `/` to see every command, or `/help` for the list.

## Giant models (DeepSeek-V4.1-Flash and friends)

Press **F2** and open **Featured MoE**. These "mixture-of-experts" models are huge, but each word only uses a small part of them. Talos keeps the parts every word needs on the graphics card, and streams the rest from RAM and the SSD, keeping the most-used parts cached on the graphics card. Before you download, each version shows how it will run:

| Label | Meaning |
|---|---|
| fits in VRAM | All on the graphics card: fastest. |
| fits with RAM | Part in RAM: good speed. |
| streams from SSD | Works, but slower. A faster SSD means faster answers. |

The expected speed (tokens per second) is shown next to each version, so you know before you download hundreds of gigabytes.

The first load of a giant model takes a few minutes: around 4 minutes for DeepSeek-V4.1-Flash on a fast laptop SSD. The **Load weights** bar counts what's been read from the disk.

### AMD Ryzen AI Max laptops and mini PCs (ROG Flow Z13 and others)

The graphics chip uses part of the main memory, and you choose how much: in **Armoury Crate** on ASUS machines, or **Variable Graphics Memory** in AMD Software: Adrenalin Edition on others. Windows needs a restart after a change.

- **For giant models, give the graphics chip the most it allows**: 96 GB on a 128 GB machine. Talos puts the model's busiest parts there.
- Talos reads the split at every load, so there's nothing to set in Talos.
- On battery, Windows and Armoury Crate slow the chip down. Plug in and pick a performance mode for the best speed.
- **Give Windows a big page file.** On these chips the memory a model takes on the graphics side also counts against Windows' memory limit, which is your RAM plus the page file. A 90 GB model needs a page file of about 100 GB on a 128 GB machine. The page file is rarely written to; it only raises the limit. Talos warns you before loading when the page file is too small.
  1. Open **Settings → System → About → Advanced system settings**.
  2. Under **Performance**, click **Settings…**, open the **Advanced** tab, and under **Virtual memory** click **Change…**.
  3. Untick **Automatically manage paging file size for all drives**, pick **C:**, choose **Custom size**, and enter **Initial 98304** and **Maximum 131072** (MB).
  4. Click **Set**, then **OK**, and restart Windows.

## Use Talos from other apps

Press **F8** (or type `/server`). Talos runs a local server that works like OpenAI's API, like LM Studio does. In the other app, set the OpenAI base URL to the address shown there, usually:

```
http://127.0.0.1:1234/v1
```

If LM Studio is already using port 1234, Talos uses 1235 and tells you. Models load by themselves when an app asks for one.

When an app connects, Talos shows a line like **⇄ Open WebUI connected from this PC**. F8 lists the connected apps and a log of their requests: which model, whether it worked, how many tokens and how fast. The log never contains what was asked or answered.

**Sharing with other people:** press **F9** (or type `/users`) to see everyone using Talos and what each is running right now. Under *Give someone their own key*, type their name and click **Create key**: copy the key and send it to them with the address from F8. Their requests then show under their name, and **turn off** locks just them out. The **Resources** tab shows where your GPU, RAM and disk go, and how much of the memory each person's conversation takes.

## The terminal version

Start menu → **Talos Terminal**, or run `talos-cli` in any terminal if you ticked "Add to PATH". Everything above works there too: paste a link at the `❯` prompt, `/get`, `/doctor`, `/guide`.

```
talos-cli get https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF
talos-cli run "C:\models\my-model-Q4_K_M.gguf"
talos-cli list
talos-cli info my-model-Q4_K_M
talos-cli doctor
talos-cli update
```

## Updates

Talos checks for a new version every few hours. When there is one, a **⇡ Talos x.y.z is out** button shows at the top: click it, then **Install**. Talos closes, installs the update and opens again in about a minute. Your models, chats and settings stay.

Settings → **Updates** picks the channel: **Main** (stable, for everyone) or **Dev** (preview builds, for people with access to the private Darker117/talos-dev repo). For Dev:

1. Type `/token` in the message box (or open Settings with **F6** and find *GitHub token*).
2. Paste your GitHub token and press **Use token**. Talos saves it, switches to Dev and checks for a build.

A PC signed in once with the GitHub CLI (`gh auth login`) needs no token: Talos uses that sign-in.

In the terminal: `talos-cli update` installs the newest version, `talos-cli update --check` only looks, `talos-cli update --channel dev` switches channel, and `talos-cli token` asks for a token (it doesn't show as you paste) and switches to Dev.

## If something goes wrong

Talos fixes most problems by itself while it loads, and shows each fix as a **⚕ Fixed** line:

| Problem | What Talos does |
|---|---|
| The model doesn't fit in memory | Uses less of the graphics card, then a shorter context, then a smaller cache, and tries again. |
| The model is bigger than your RAM | Makes the engine read it from the SSD as it's needed, instead of copying all of it into RAM. |
| The graphics driver won't make a memory block that big (AMD on Windows: 2 GB) | Plans around the limit: whole layers on the graphics card and a smaller expert cache, or no cache. |
| Windows' page file is too small for the model (AMD Ryzen AI chips) | Warns before loading and tells you what size to set; see *AMD Ryzen AI Max laptops* above. |
| The engine can't use your graphics card | Switches to another engine build, reinstalls it, or as a last resort runs on the processor. |
| The model is newer than the engine | Downloads the newest engine and tries again. |
| An engine setting isn't supported | Leaves it out and tries again. |
| A download fails | Retries with growing pauses, and resumes after a restart. |
| A download is slow or uneven | Drops connections that lag far behind the others and reopens them, and gets fresh download links if everything goes quiet. Fewer connections (Settings → *Connections per download*) leave more of a slow line for the rest of your PC. |
| A model file is damaged | Finds the broken file, downloads just that file again, then loads. |
| The graphics card check is slow, or the engine build can't list your GPU | Keeps the window working while it looks ("looking for GPUs…"), shows the card as soon as Windows or nvidia-smi names it, and asks the engine build again only every 10 minutes. |
| An engine build is missing a file and would show an error box | Talos turns those boxes off for the engine, so it fails fast and Talos reads the error instead of waiting on a window you can't see. |
| Linux: the system is missing a library the engine needs (often `libgomp.so.1` on minimal installs) | Says which one, and the exact command for your distro (for example `sudo apt install libgomp1`). The installer and `/doctor` check for it too. |
| vLLM won't start | Explains why in plain words (not enough GPU memory, context too long, a gated model, an architecture vLLM doesn't support yet) instead of a wall of log. |

Still stuck? Type `/doctor` in the message box. It checks the engine, graphics card, disk space, downloads, model files and internet, and fixes what it can. If something needs you, it says so in plain words. The usual ones:

- **Update your graphics driver**: NVIDIA app, AMD Software: Adrenalin Edition, or Intel Graphics Software.
- **Free up disk space**, or choose another models folder in Settings (**F6**).
- **Gated models** (some Llama and Gemma models): accept the license on huggingface.co, then paste your Hugging Face token in Settings (**F6**). Talos only ever sends it to huggingface.co.

For the technical details, `/logs` shows the engine's log.

## Uninstall

Windows Settings → Apps → Installed apps → **Talos** → Uninstall. Talos asks whether to also delete your downloaded models and chats; choose **No** to keep them for a later reinstall. Models you saved in another folder are never touched.

On Linux: `~/.local/share/talos-app/uninstall.sh`. It removes Talos, its menu entries and its private Python, and keeps your models and settings in `~/.local/share/talos` (delete that folder yourself if you want them gone).
