"""The W&B panel: W&B's own site, with its own sign-in, inside Theta."""
from __future__ import annotations

import os
from pathlib import Path

from PyQt6 import sip
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from src.app.api.desktop import Plugin, PluginContext

ICON = str(Path(__file__).with_name("wandb.svg"))
TAB = "wandb"


def home_url() -> str:
    """W&B's home page, on the server the ``wandb`` library uses (its API host is ``api.`` + the site)."""
    server = os.environ.get("WANDB_BASE_URL") or "https://api.wandb.ai"
    return server.rstrip("/").replace("//api.", "//") + "/home"


class WebView(QWebEngineView):
    """A page of the site. What it opens in a new window (a link, a sign-in) gets one, with the same session."""

    def __init__(self, profile: QWebEngineProfile, parent: QWidget):
        super().__init__(parent)
        self.setPage(QWebEnginePage(profile, self))

    def createWindow(self, _kind):
        window = WebView(self.page().profile(), self)
        window.setWindowFlag(Qt.WindowType.Window)
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.titleChanged.connect(window.setWindowTitle)
        window.page().windowCloseRequested.connect(window.close)
        window.resize(1000, 760)
        window.show()
        return window


class WandbPanel(QWidget):
    """Loads the site when the panel is first shown, so starting Theta contacts nothing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view: WebView | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

    def showEvent(self, event):
        super().showEvent(event)
        if self.view is None:
            # A named profile is kept on disk, so the sign-in survives a restart.
            self.profile = QWebEngineProfile("wandb", self)
            self.profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.ForcePersistentCookies)
            self.profile.downloadRequested.connect(lambda download: download.accept())
            self.view = WebView(self.profile, self)
            self.layout().addWidget(self.view)
            self.view.load(QUrl(home_url()))

    def close_site(self):
        """Delete the pages now: Qt requires them gone before their profile."""
        if self.view is not None:
            sip.delete(self.view)
            self.view = None


class WandbPlugin(Plugin):
    def activate(self, context: PluginContext) -> None:
        self.panel = WandbPanel()
        context.add_sidebar_tab(tab_id=TAB, widget=self.panel, title="Weights & Biases", icon_name=ICON, short_label="W&B")
        context.register_command(command_id="wandb.open", title="View: Weights & Biases",
                                 callback=lambda: context.select_sidebar_tab(TAB),
                                 keywords=("wandb", "weights", "biases", "runs"), icon=ICON,
                                 detail="The Weights & Biases site")

    def deactivate(self) -> None:
        self.panel.close_site()
        self.panel.deleteLater()
