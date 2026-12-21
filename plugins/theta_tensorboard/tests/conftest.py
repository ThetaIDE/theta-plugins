"""Runs against the Theta-IDE checkout beside theta-plugins, or the one ``THETA_IDE_ROOT`` names, with its Python:
``$THETA_IDE_ROOT/venv/bin/python -m pytest plugins/theta_tensorboard/tests``."""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
THETA = Path(os.environ.get("THETA_IDE_ROOT") or REPO.parent / "Theta-IDE").resolve()
if not (THETA / "src/app/api").is_dir():
    raise RuntimeError(f"No Theta-IDE checkout at {THETA}; set THETA_IDE_ROOT")
sys.path[:0] = [str(THETA), str(PACKAGE.parent)]
# Tests never read or write the application's installed packages.
os.environ["THETA_STORE"] = tempfile.mkdtemp(prefix="theta-tensorboard-store-")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")



def _empty_workspace():
    from src.app.workspace import create_identity
    root = Path(tempfile.mkdtemp(prefix="theta-package-test-workspace-"))
    create_identity(root)
    return root


# The workspace a test runs in unless it builds its own; never the developer's.
os.environ["THETA_WORKSPACE"] = str(_empty_workspace())
os.environ.pop("THETA_DATA_DIR", None)
try:
    from PyQt6 import QtWebEngineWidgets  # noqa: F401  before any QApplication exists
except ImportError:
    pass


@pytest.fixture
def linked_workspace(tmp_path, monkeypatch):
    """A workspace that links this package, as `theta component link` would, selected for the test."""
    from src.app.workspace import create_identity

    root = tmp_path / "workspace"
    create_identity(root)
    (root / ".thetaide" / "linked_packages.json").write_text(json.dumps({"packages": [str(PACKAGE)]}))
    monkeypatch.setenv("THETA_WORKSPACE", str(root))
    return root


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: starts a real TensorBoard server")
