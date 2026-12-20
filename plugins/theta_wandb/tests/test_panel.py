"""The panel offscreen: it follows the experiment, lists its group's runs and enables what applies."""
import json
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class Context:
    def __init__(self, results):
        self.paths = SimpleNamespace(results=results)
        self.logged = []

    def workspace_paths(self):
        return self.paths

    def log(self, text):
        self.logged.append(text)


def test_the_panel_lists_the_open_groups_runs(qapp, tmp_path):
    from theta_wandb.panel import WandbPanel
    for relative, mode, url in (("g/e/ppo/version_0", "offline", None),
                                ("g/e/sac/version_0", "online", "https://wandb.ai/me/p/runs/b")):
        version = tmp_path / "logs" / relative
        (version / "wandb" / "offline-run-1-a").mkdir(parents=True)
        (version / "wandb.json").write_text(json.dumps({"id": "a" if mode == "offline" else "b", "url": url,
                                                        "project": "p", "mode": mode}))
    panel = WandbPanel(Context(tmp_path))
    panel.follow("g/demo")
    assert panel.heading.text() == "RUNS IN G" and panel.tree.topLevelItemCount() == 2
    labels = {panel.tree.topLevelItem(i).text(0): panel.tree.topLevelItem(i) for i in range(2)}
    labels["e · ppo/version_0"].setSelected(True)
    assert panel.sync_button.isEnabled() and not panel.open_button.isEnabled()
    labels["e · ppo/version_0"].setSelected(False)
    labels["e · sac/version_0"].setSelected(True)
    assert panel.open_button.isEnabled() and not panel.sync_button.isEnabled()
    panel.follow("other/demo")
    assert panel.tree.topLevelItemCount() == 0 and not panel.empty.isHidden()
