"""Runs against the Theta-IDE checkout beside theta-plugins, or the one ``THETA_IDE_ROOT`` names."""
import os
import sys
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
THETA = Path(os.environ.get("THETA_IDE_ROOT") or REPO.parent / "Theta-IDE").resolve()
if not (THETA / "src/app/api").is_dir():
    raise RuntimeError(f"No Theta-IDE checkout at {THETA}; set THETA_IDE_ROOT")
sys.path[:0] = [str(THETA), str(PACKAGE.parent)]
# Tests never read or write the application's installed packages.
os.environ["THETA_STORE"] = tempfile.mkdtemp(prefix="theta-wandb-store-")
os.environ["WANDB_SILENT"] = "true"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
