"""Entry point for Talos.exe (windowed): server + app window, quits when the window closes."""
import sys

from talos import paths

if sys.stdout is None or sys.stderr is None:  # windowed build has no console: keep a log instead
    _log = open(paths.logs_dir() / "talos-desktop.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

from pathlib import Path

# "Talos.exe serve ...", "Talos.exe pull ..." behave like talos-cli; "Talos.exe C:\models\x.gguf"
# (a double-clicked model file) opens the window and loads that file.
if len(sys.argv) > 1 and not Path(sys.argv[1]).is_file():
    from talos.cli import main as cli_main
    cli_main(sys.argv[1:])
else:
    from talos.desktop import main
    main()
