#!/bin/sh
# Talos for Linux: one line, no root needed.
#
#   curl -fsSL https://github.com/Darker117/talos/releases/latest/download/install.sh | sh
#
#   dev channel (private; needs access):   sh install.sh --dev        (uses `gh auth login` or $GH_TOKEN)
#   from a wheel you already have:         sh install.sh --wheel ./talos-0.2.5-py3-none-any.whl
#   remove (keeps models and settings):    ~/.local/share/talos-app/uninstall.sh
#
# What it does: gets uv (Astral's Python installer) and a private Python into ~/.local/share/talos-app,
# installs Talos there, adds `talos` and `talos-cli` to ~/.local/bin, and a menu entry, icon and .gguf
# double-click. Your models and settings live in ~/.local/share/talos and are never touched by it.
set -eu

CHANNEL=main
WHEEL=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dev) CHANNEL=dev ;;
        --main) CHANNEL=main ;;
        --wheel) WHEEL="${2:?--wheel needs a file}"; shift ;;
        -h|--help) sed -n '2,14p' "$0" 2>/dev/null || true; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

if [ -t 1 ]; then
    T=$(printf '\033[38;2;196;181;253m'); A=$(printf '\033[38;2;138;180;255m'); D=$(printf '\033[38;2;138;134;200m')
    G=$(printf '\033[38;2;94;234;212m'); W=$(printf '\033[38;2;252;211;141m'); R=$(printf '\033[38;2;251;113;133m'); N=$(printf '\033[0m')
else
    T=""; A=""; D=""; G=""; W=""; R=""; N=""
fi
say()  { printf '%s\n' "$*"; }
step() { printf '%s✦%s %s\n' "$T" "$N" "$*"; }
ok()   { printf '  %s✓%s %s\n' "$G" "$N" "$*"; }
warn() { printf '  %s!%s %s\n' "$W" "$N" "$*"; }
die()  { printf '%s✗ %s%s\n' "$R" "$*" "$N" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1; }

[ "$(uname -s)" = Linux ] || die "this installer is for Linux (Windows: TalosSetup.exe from the releases page)"
[ "$(id -u)" -ne 0 ] || warn "running as root: Talos will be installed for root only. Run it as your own user instead."

DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
ROOT="$DATA/talos-app"
BIN="$HOME/.local/bin"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/talos-install.XXXXXX")
trap 'rm -rf "$TMP"' EXIT INT TERM

say ""
say "${T}  ████████╗ █████╗ ██╗      ██████╗ ███████╗${N}   ${D}✦${N}"
say "${T}  ╚══██╔══╝██╔══██╗██║     ██╔═══██╗██╔════╝${N}"
say "${A}     ██║   ███████║██║     ██║   ██║███████╗${N}        ${T}·${N}"
say "${A}     ██║   ██╔══██║██║     ██║   ██║╚════██║${N}"
say "${D}     ██║   ██║  ██║███████╗╚██████╔╝███████║${N}   ${A}✧${N}"
say "${D}     ╚═╝   ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝${N}   ${D}${CHANNEL} channel${N}"
say ""

# ------------------------------------------------------------------ downloads
fetch() {  # fetch URL DEST [TOKEN] [ACCEPT]
    if need curl; then
        if [ -n "${3:-}" ]; then
            curl -fsSL --retry 3 -H "Authorization: Bearer $3" -H "Accept: ${4:-*/*}" -o "$2" "$1"
        else
            curl -fsSL --retry 3 -o "$2" "$1"
        fi
    elif need wget; then
        if [ -n "${3:-}" ]; then
            wget -q --header="Authorization: Bearer $3" --header="Accept: ${4:-*/*}" -O "$2" "$1"
        else
            wget -q -O "$2" "$1"
        fi
    else
        die "Talos's installer needs curl or wget"
    fi
}
sha_ok() {  # sha_ok FILE HEX
    if need sha256sum; then [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]
    elif need shasum; then [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ]
    else warn "no sha256sum: skipping the checksum"; return 0; fi
}

# ------------------------------------------------------------------ 1. uv
step "Getting uv (Python installer)"
case "$(uname -m)" in
    x86_64|amd64) ARCH=x86_64 ;;
    aarch64|arm64) ARCH=aarch64 ;;
    *) die "Talos runs on 64-bit Intel/AMD or ARM; this machine is $(uname -m)" ;;
esac
LIBC=gnu
if ldd --version 2>&1 | grep -qi musl; then LIBC=musl; fi
mkdir -p "$ROOT/bin"
UV="$ROOT/bin/uv"
if [ ! -x "$UV" ]; then
    NAME="uv-$ARCH-unknown-linux-$LIBC.tar.gz"
    URL="https://github.com/astral-sh/uv/releases/latest/download/$NAME"
    fetch "$URL" "$TMP/$NAME" || die "couldn't download uv from GitHub (is the internet reachable?)"
    if fetch "$URL.sha256" "$TMP/uv.sha256" 2>/dev/null; then
        sha_ok "$TMP/$NAME" "$(cut -d' ' -f1 < "$TMP/uv.sha256")" || die "uv's download doesn't match its checksum; nothing was installed"
    fi
    tar -xzf "$TMP/$NAME" -C "$TMP"
    cp "$TMP/uv-$ARCH-unknown-linux-$LIBC/uv" "$UV"
    chmod +x "$UV"
fi
ok "$("$UV" --version)"

# ------------------------------------------------------------------ 2. Python
step "Getting Python"
export UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_CACHE_DIR="$ROOT/cache" UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1
"$UV" venv --quiet --clear --python 3.12 "$ROOT/venv" || die "uv couldn't set up Python"
PY="$ROOT/venv/bin/python"
ok "$("$PY" --version) in $ROOT/venv"

# ------------------------------------------------------------------ 3. Talos
TOKEN=""   # only the private dev channel needs one, and it only ever goes to api.github.com
if [ "$CHANNEL" = dev ]; then
    TOKEN="${TALOS_GITHUB_TOKEN:-${GH_TOKEN:-${GITHUB_TOKEN:-}}}"
    if [ -z "$TOKEN" ] && need gh; then TOKEN=$(gh auth token 2>/dev/null || true); fi
fi
if [ -z "$WHEEL" ]; then
    step "Downloading Talos ($CHANNEL)"
    [ "$CHANNEL" = main ] || [ -n "$TOKEN" ] || die "the dev channel is private: sign in with  gh auth login  (or set GH_TOKEN) and run this again"
    WHEEL=$(TALOS_TOKEN="$TOKEN" "$PY" -I - "$CHANNEL" "$TMP" <<'PY'
import hashlib, json, os, re, sys, urllib.error, urllib.parse, urllib.request
chan, tmp = sys.argv[1], sys.argv[2]
repo = "Darker117/talos" if chan == "main" else "Darker117/talos-dev"
tok = os.environ.get("TALOS_TOKEN") or ""
class KeepTokenOnGitHub(urllib.request.HTTPRedirectHandler):
    # private downloads redirect to GitHub's file host: the token must not follow
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        new = super().redirect_request(req, fp, code, msg, hdrs, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != "api.github.com":
            new.remove_header("Authorization")
        return new
opener = urllib.request.build_opener(KeepTokenOnGitHub)
def get(url, accept="application/vnd.github+json"):
    h = {"Accept": accept, "User-Agent": "talos-installer"}
    if tok and urllib.parse.urlsplit(url).hostname == "api.github.com":
        h["Authorization"] = "Bearer " + tok
    return opener.open(urllib.request.Request(url, headers=h), timeout=60)
def key(tag):
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)(?:-dev\.(\d+))?$", tag)
    return (0,) if not m else (int(m[1]), int(m[2]), int(m[3]), 0 if m[4] else 1, int(m[4] or 0))
try:
    if chan == "main":
        rels = [json.load(get(f"https://api.github.com/repos/{repo}/releases/latest"))]
    else:
        rels = [r for r in json.load(get(f"https://api.github.com/repos/{repo}/releases?per_page=30")) if not r.get("draft")]
except urllib.error.HTTPError as e:
    sys.exit(f"GitHub answered {e.code}: " + ("no access to the dev channel with this sign-in" if e.code in (401, 403, 404) and chan == "dev" else e.reason))
rels = [r for r in rels if any(a["name"].endswith("-py3-none-any.whl") for a in r.get("assets", []))]
if not rels:
    sys.exit("no Linux build has been published on this channel yet")
rel = max(rels, key=lambda r: key(r["tag_name"]))
a = next(a for a in rel["assets"] if a["name"].endswith("-py3-none-any.whl"))
dest = os.path.join(tmp, a["name"])
with get(a["url"], "application/octet-stream") as r, open(dest, "wb") as f:
    f.write(r.read())
dg = a.get("digest") or ""
if dg.startswith("sha256:") and hashlib.sha256(open(dest, "rb").read()).hexdigest() != dg[7:]:
    sys.exit("the download doesn't match the checksum GitHub published; nothing was installed")
print(dest)
PY
) || die "couldn't download Talos"
fi
[ -f "$WHEEL" ] || die "no such file: $WHEEL"
step "Installing Talos"
"$UV" pip install --quiet --python "$PY" --reinstall-package talos "$WHEEL" || die "installing Talos failed"
# -I: never import a talos/ folder (or anything else) from the directory this script was started in
VERSION=$("$PY" -I -c "from talos.update import build_info; print(build_info()['version'])")
PKG=$("$PY" -I -c "import os, talos; print(os.path.dirname(talos.__file__))")
ok "Talos $VERSION"

# ------------------------------------------------------------------ 4. launchers, menu, icon, .gguf
step "Adding Talos to your apps"
mkdir -p "$BIN"
ln -sf "$ROOT/venv/bin/talos" "$BIN/talos"
ln -sf "$ROOT/venv/bin/talos-cli" "$BIN/talos-cli"
mkdir -p "$DATA/icons/hicolor/256x256/apps" "$DATA/icons/hicolor/scalable/apps" "$DATA/applications" "$DATA/mime/packages"
cp "$PKG/web/icon-256.png" "$DATA/icons/hicolor/256x256/apps/talos.png"
[ -f "$PKG/web/logo-twilight.svg" ] && cp "$PKG/web/logo-twilight.svg" "$DATA/icons/hicolor/scalable/apps/talos.svg"
cat > "$DATA/applications/talos.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Talos
GenericName=Local AI models
Comment=Run giant mixture-of-experts language models on the hardware you have
Exec=$BIN/talos %f
TryExec=$BIN/talos
Icon=talos
Terminal=false
Categories=Development;Science;
Keywords=llm;ai;gguf;llama;vllm;moe;chat;
MimeType=application/x-gguf;
StartupWMClass=talos
StartupNotify=true
EOF
cat > "$DATA/applications/talos-terminal.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Talos Terminal
Comment=Talos in your terminal
Exec=$BIN/talos-cli
Icon=talos
Terminal=true
Categories=Development;Science;
EOF
cat > "$DATA/mime/packages/talos-gguf.xml" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<mime-info xmlns="http://www.freedesktop.org/standards/shared-mime-info">
  <mime-type type="application/x-gguf">
    <comment>GGUF language model</comment>
    <glob pattern="*.gguf"/>
    <magic priority="60"><match type="string" offset="0" value="GGUF"/></magic>
    <icon name="talos"/>
  </mime-type>
</mime-info>
EOF
need update-mime-database && update-mime-database "$DATA/mime" >/dev/null 2>&1 || true
need update-desktop-database && update-desktop-database "$DATA/applications" >/dev/null 2>&1 || true
need gtk-update-icon-cache && gtk-update-icon-cache -q -t "$DATA/icons/hicolor" >/dev/null 2>&1 || true
if need xdg-mime && [ -z "$(xdg-mime query default application/x-gguf 2>/dev/null || true)" ]; then
    xdg-mime default talos.desktop application/x-gguf >/dev/null 2>&1 || true   # only if no other app owns .gguf
fi
ok "menu entries, icon, and double-click for .gguf files"

cat > "$ROOT/talos-install.json" <<EOF
{"version": "$VERSION", "channel": "$CHANNEL", "root": "$ROOT", "installed": $(date +%s)}
EOF
cat > "$ROOT/uninstall.sh" <<EOF
#!/bin/sh
# Remove Talos. Your models and settings in ${DATA}/talos stay (delete that folder yourself if you want).
pkill -f "$ROOT/venv/bin/" 2>/dev/null || true
rm -f "$BIN/talos" "$BIN/talos-cli" "$DATA/applications/talos.desktop" "$DATA/applications/talos-terminal.desktop" \\
      "$DATA/icons/hicolor/256x256/apps/talos.png" "$DATA/icons/hicolor/scalable/apps/talos.svg" "$DATA/mime/packages/talos-gguf.xml"
command -v update-mime-database >/dev/null && update-mime-database "$DATA/mime" >/dev/null 2>&1
command -v update-desktop-database >/dev/null && update-desktop-database "$DATA/applications" >/dev/null 2>&1
rm -rf "$ROOT"
echo "Talos is removed. Your models and settings are still in ${DATA}/talos"
EOF
chmod +x "$ROOT/uninstall.sh"

# ------------------------------------------------------------------ 5. what this PC still needs
step "Checking this PC"
DISTRO=$( [ -r /etc/os-release ] && . /etc/os-release; echo "${ID:-} ${ID_LIKE:-}")   # subshell: os-release sets VERSION
pkg() {  # pkg DEBIAN FEDORA ARCH
    case "$DISTRO" in
        *arch*|*manjaro*|*endeavour*|*cachy*) echo "sudo pacman -S --needed $3" ;;
        *fedora*|*rhel*|*centos*|*nobara*) echo "sudo dnf install $2" ;;
        *suse*) echo "sudo zypper install $2" ;;
        *) echo "sudo apt install $1" ;;
    esac
}
haslib() { { ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null; } | grep -q "$1"; }
if haslib 'libgomp\.so\.1'; then
    ok "OpenMP runtime found (llama.cpp needs it)"
else
    warn "llama.cpp needs the OpenMP runtime, which this PC doesn't have. Install it:  $(pkg libgomp1 libgomp gcc-libs)"
fi
if haslib 'libvulkan\.so\.1' || ls /usr/lib*/libvulkan.so.1 /usr/lib/*/libvulkan.so.1 >/dev/null 2>&1; then
    ok "Vulkan loader found (AMD, Intel and NVIDIA GPUs)"
else
    warn "no Vulkan loader: GPUs other than NVIDIA need it.  $(pkg 'libvulkan1 mesa-vulkan-drivers' 'vulkan-loader mesa-vulkan-drivers' 'vulkan-icd-loader vulkan-radeon vulkan-intel')"
fi
if need nvidia-smi; then
    ok "NVIDIA driver found: Talos uses its CUDA build of llama.cpp"
fi
if [ -e /dev/kfd ] && ! id -nG | grep -qw render; then
    warn "AMD: add yourself to the render group for ROCm and vLLM:  sudo usermod -aG render,video \$USER  (then log out and in)"
fi
BROWSER_OK=""
for b in google-chrome google-chrome-stable chromium chromium-browser brave-browser brave microsoft-edge vivaldi; do
    need "$b" && BROWSER_OK="$b" && break
done
[ -z "$BROWSER_OK" ] && need flatpak && flatpak info org.chromium.Chromium >/dev/null 2>&1 && BROWSER_OK=flatpak
if [ -n "$BROWSER_OK" ]; then
    ok "Talos opens in its own window ($BROWSER_OK)"
else
    warn "no Chromium-based browser: Talos opens in your default browser instead. For its own window: $(pkg chromium chromium chromium)"
fi
case ":$PATH:" in
    *":$BIN:"*) ;;
    *) if grep -qs '\.local/bin' "$HOME/.profile" "$HOME/.bash_profile" "$HOME/.zprofile" "$HOME/.config/fish/config.fish"; then
           warn "open a new terminal (or log out and in) to use the talos commands; until then: $BIN/talos-cli"
       else
           warn "$BIN isn't on your PATH: add  export PATH=\"\$HOME/.local/bin:\$PATH\"  to ~/.profile (fish: fish_add_path ~/.local/bin)"
       fi ;;
esac

say ""
say "${G}Talos $VERSION is installed.${N}"
say "  ${A}talos${N}          open the window (or find Talos in your app menu)"
say "  ${A}talos-cli${N}      chat in the terminal · ${A}talos-cli top${N} live users and resources · ${A}talos-cli doctor${N}"
say "  ${A}talos-cli serve${N} OpenAI-compatible server for other apps"
if [ -n "${HYPRLAND_INSTANCE_SIGNATURE:-}" ]; then
    say "  ${T}Hyprland:${N} ${A}talos-cli hyprland${N} writes window rules, keybinds and a Waybar module"
fi
say "  ${D}remove: $ROOT/uninstall.sh (keeps your models)${N}"
say ""
