# PyInstaller spec: one folder (dist/Talos) holding two executables that share one runtime.
#   Talos.exe      windowed desktop app (server + app window)
#   talos-cli.exe  console: Hermes-style terminal chat, `talos-cli serve`, `pull`, `plan`, ...
# Build with:  pyinstaller packaging/talos.spec --noconfirm   (build.ps1 does this for you)
from pathlib import Path

ROOT = Path(SPECPATH).parent
ICON = str(ROOT / "assets" / "talos.ico")
VERSION = str(ROOT / "build" / "version_info.txt")  # build.ps1 stamps this copy of packaging/version_info.txt
if not Path(VERSION).exists():
    VERSION = str(ROOT / "packaging" / "version_info.txt")
datas = [(str(ROOT / "talos" / "web"), "talos/web")]
if (ROOT / "talos" / "_build.json").exists():  # version, channel and commit, written by build.ps1
    datas.append((str(ROOT / "talos" / "_build.json"), "talos"))
# talos imports these lazily in a few places; list them so the analysis never misses one
hidden = ["talos.desktop", "talos.cli", "talos.server", "talos.vllm_engine", "talos.apiserver", "talos.getter",
          "talos.doctor", "talos.galaxy", "talos.finder", "talos.update", "prompt_toolkit", "rich"]
excludes = ["PIL", "numpy", "PyInstaller", "pytest", "setuptools", "pip"]


def analysis(script):
    return Analysis([str(ROOT / "packaging" / script)], pathex=[str(ROOT)], datas=datas,
                    hiddenimports=hidden, excludes=excludes, noarchive=False, optimize=1)


gui = analysis("talos_desktop.py")
cli = analysis("talos_cli.py")

gui_exe = EXE(PYZ(gui.pure), gui.scripts, [], exclude_binaries=True, name="Talos", icon=ICON,
              version=VERSION, console=False, upx=False, disable_windowed_traceback=False)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, [], exclude_binaries=True, name="talos-cli", icon=ICON,
              version=VERSION, console=True, upx=False)

COLLECT(gui_exe, cli_exe,
        gui.binaries, gui.datas, cli.binaries, cli.datas,
        name="Talos", upx=False, contents_directory="_internal")
