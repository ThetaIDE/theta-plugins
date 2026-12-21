"""The TensorBoard package in a Theta window: its tab, Monitor footer button and command come and go with it."""
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])


def test_the_linked_package_mounts_and_unmounts_its_contributions(linked_workspace):
    from frontend.app import Window

    with tempfile.TemporaryDirectory() as temp:
        window = Window(data_dir=Path(temp), workspace=linked_workspace)
        try:
            manager = window.plugin_manager
            assert "tensorboard" in manager.manifests
            manifest = manager.manifests["tensorboard"]
            assert not manifest.is_core and manifest.default_enabled

            # Enabled by default, so already active, with its panel hidden until the user shows it.
            assert manager.is_plugin_enabled("tensorboard")
            assert "tensorboard" in window.tabs.tabs
            assert not window.tabs.tabs["tensorboard"].get("knowledge")

            monitor_slot = window.extension_slots.get_slot("monitor.footer")
            assert "open_tensorboard" in dict(monitor_slot.get_items())
            command = window.command_registry.get_command("tensorboard.open")
            assert command.title == "View: TensorBoard" and command.default_hotkey == "Action + 6"

            manager.disable_plugin("tensorboard")
            assert not manager.is_plugin_enabled("tensorboard")
            assert "tensorboard" not in window.tabs.tabs
            assert "open_tensorboard" not in dict(monitor_slot.get_items())
            assert window.command_registry.get_command("tensorboard.open") is None

            manager.enable_plugin("tensorboard")
            assert "tensorboard" in window.tabs.tabs
            assert "open_tensorboard" in dict(monitor_slot.get_items())
            assert window.command_registry.get_command("tensorboard.open") is not None
        finally:
            window.plugin_manager.shutdown()
            window._quitting = True
            window.close()
