"""Run the Talos server against a project-local data folder (for development)."""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
os.environ.setdefault("TALOS_HOME", str(root / ".talos-dev"))
os.environ.setdefault("TALOS_DEV", "1")  # dev runs never auto-install a backend
sys.path.insert(0, str(root))
from talos.cli import main  # noqa: E402

main(["serve", "--port", sys.argv[1] if len(sys.argv) > 1 else "8420"])
