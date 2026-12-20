"""The W&B panel: your sign-in, and the open experiment's W&B runs to open or sync."""
from __future__ import annotations

import threading
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.app.api.desktop import Plugin, PluginContext, label

from .runs import find_runs, record_url, sign_in, signed_in, sync_command

ICON = str(Path(__file__).with_name("wandb.svg"))
TAB = "wandb"


class _Signals(QObject):
    signedIn = pyqtSignal(str)  # "" on success, else the reason


class WandbPanel(QWidget):
    def __init__(self, context: PluginContext, parent=None):
        super().__init__(parent)
        self.context = context
        self.group: str | None = None
        self._syncing: set[str] = set()
        self._signals = _Signals(self)
        self._signals.signedIn.connect(self._signed_in)

        layout = QVBoxLayout(self)
        layout.addWidget(label("ACCOUNT", "eyebrow"))
        account = QHBoxLayout()
        self.account = label("", "muted")
        self.sign_in_button = QPushButton("Sign in…")
        self.sign_in_button.clicked.connect(self._show_key)
        account.addWidget(self.account, 1)
        account.addWidget(self.sign_in_button)
        layout.addLayout(account)
        key_row = QHBoxLayout()
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("W&B API key (wandb.ai/authorize); W&B saves it, Theta does not")
        self.key.returnPressed.connect(self._save_key)
        self.save_key = QPushButton("Save key")
        self.save_key.clicked.connect(self._save_key)
        key_row.addWidget(self.key, 1)
        key_row.addWidget(self.save_key)
        self.key_row = QWidget()
        self.key_row.setLayout(key_row)
        self.key_row.hide()
        layout.addWidget(self.key_row)

        header = QHBoxLayout()
        self.heading = label("RUNS", "eyebrow")
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        header.addWidget(self.heading, 1)
        header.addWidget(refresh)
        layout.addLayout(header)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Run", "Mode"])
        self.tree.setRootIsDecorated(False)
        self.tree.itemSelectionChanged.connect(self._update_actions)
        self.tree.itemDoubleClicked.connect(lambda *_: self.open_selected())
        layout.addWidget(self.tree, 1)
        self.empty = label("", "muted")
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Open in W&&B")
        self.open_button.clicked.connect(self.open_selected)
        self.sync_button = QPushButton("Sync")
        self.sync_button.setToolTip("Upload this offline run to W&B")
        self.sync_button.clicked.connect(self.sync_selected)
        actions.addStretch(1)
        actions.addWidget(self.open_button)
        actions.addWidget(self.sync_button)
        layout.addLayout(actions)
        self._show_account()

    # ── account ──────────────────────────────────────────────────────────────

    def _show_account(self, problem: str = ""):
        known = signed_in()
        self.account.setText(problem or ("Signed in to W&B" if known else "Not signed in: online runs cannot upload"))
        self.sign_in_button.setText("Change key…" if known else "Sign in…")

    def _show_key(self):
        self.key_row.setVisible(not self.key_row.isVisible())
        if self.key_row.isVisible():
            self.key.setFocus()

    def _save_key(self):
        key = self.key.text().strip()
        if not key:
            return
        self.save_key.setEnabled(False)
        self.account.setText("Checking the key with W&B…")

        def check():
            try:
                sign_in(key)
            except Exception as exc:  # W&B raises its own error types
                self._signals.signedIn.emit(str(exc) or type(exc).__name__)
            else:
                self._signals.signedIn.emit("")

        threading.Thread(target=check, daemon=True).start()

    def _signed_in(self, problem: str):
        self.save_key.setEnabled(True)
        if not problem:
            self.key.clear()
            self.key_row.hide()
        self._show_account(f"Sign-in failed: {problem}" if problem else "")

    # ── runs ─────────────────────────────────────────────────────────────────

    def follow(self, experiment: str | None, _path=None):
        """Show the runs of the open experiment's group."""
        self.group = experiment.split("/", 1)[0] if experiment and "/" in experiment else None
        self.refresh()

    def refresh(self):
        selected = self.selected()
        self.tree.clear()
        runs = find_runs(self.context.workspace_paths().results, self.group)
        self.heading.setText(f"RUNS IN {self.group.upper()}" if self.group else "RUNS")
        for run in runs:
            item = QTreeWidgetItem([f"{run.experiment_id} · {run.label}", self._status(run)])
            item.setData(0, Qt.ItemDataRole.UserRole, run)
            item.setToolTip(0, str(run.version_dir))
            self.tree.addTopLevelItem(item)
            if selected is not None and run.record == selected.record:
                item.setSelected(True)
        self.tree.resizeColumnToContents(0)
        self.empty.setVisible(not runs)
        self.empty.setText("No W&B runs yet. Add “Log to Weights & Biases” under Add Overrides → Destinations, "
                           "or set telemetry.sinks.wandb in the experiment.")
        self._update_actions()

    def _status(self, run):
        return "syncing…" if str(run.record) in self._syncing else run.status

    def selected(self):
        items = self.tree.selectedItems()
        return items[0].data(0, Qt.ItemDataRole.UserRole) if items else None

    def _update_actions(self):
        run = self.selected()
        self.open_button.setEnabled(bool(run and run.url))
        self.open_button.setToolTip("" if run is None or run.url else "Offline runs get a W&B page when you sync them")
        self.sync_button.setEnabled(bool(run and run.can_sync and str(run.record) not in self._syncing))

    def open_selected(self):
        run = self.selected()
        if run and run.url:
            QDesktopServices.openUrl(QUrl(run.url))

    def sync_selected(self):
        run = self.selected()
        if run is None or not run.can_sync:
            return
        command = sync_command(run)
        process = self.context.spawn_process(command[0], command[1:], working_dir=run.version_dir, parent=self)
        output: list[str] = []
        process.readyReadStandardOutput.connect(lambda: output.append(bytes(process.readAllStandardOutput()).decode(errors="replace")))
        process.readyReadStandardError.connect(lambda: output.append(bytes(process.readAllStandardError()).decode(errors="replace")))

        def done(code, _status):
            self._syncing.discard(str(run.record))
            text = "".join(output)
            url = record_url(run, text) if code == 0 else None
            self.context.log(f"W&B sync of {run.label}: " + (f"uploaded {url or ''}".strip() if code == 0
                                                             else f"failed ({code}): {text.strip()[-300:]}"))
            self.refresh()

        process.finished.connect(done)
        self._syncing.add(str(run.record))
        self.refresh()
        process.start()


class WandbPlugin(Plugin):
    def activate(self, context: PluginContext) -> None:
        self.context = context
        self.panel = WandbPanel(context)
        context.add_sidebar_tab(tab_id=TAB, widget=self.panel, title="Weights & Biases", icon_name=ICON, short_label="W&B")
        context.register_command(command_id="wandb.open", title="View: Weights & Biases",
                                 callback=lambda: context.select_sidebar_tab(TAB),
                                 keywords=("wandb", "weights", "biases", "runs", "sync"), icon=ICON,
                                 detail="Your W&B sign-in and the open experiment's W&B runs")
        context.add_experiment_change_listener(self.panel.follow)
        self.panel.follow(context.get_current_experiment())

    def deactivate(self) -> None:
        self.context.remove_experiment_change_listener(self.panel.follow)
        self.panel.deleteLater()
